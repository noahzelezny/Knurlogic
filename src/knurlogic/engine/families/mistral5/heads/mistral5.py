"""Mistral 5's MTP head: one block, applied again on its own output for each
further draft (the maker's `mtp.depth`, 3).

    h -> the trunk's final norm -> pre_fc_norm_hidden      hidden at t
    e -> pre_fc_norm_embedding                             token t + 1
    [e | h] -> fc -> sparse MQA -> MoE -> norm             one stream
        -> the trunk's lm_head (a coarse copy of a large one:
           engine/mtp/coarse_projection)

The attention and the MoE are the trunk's own classes. With
`mtp.shortcut_moe` (Nano) the routed experts read the block's input, before
the attention; without it (Flash) they read what the shared expert reads.
A further draft takes the block's normed output in place of the trunk's.

Its routed experts may be VQ instead (engine/mtp/vq_experts): one stack each at
`mtp_layers.0.experts.fc1` and `.fc2`, run whole, with their geometry in the
sidecar's `vq_modules` metadata.

The maker ships the head in the trunk's shards as `mtp_*` tensors:
`module_tensors` lays those out for the module. A sidecar this class saved
(`PackedSidecar.save`) holds the module's own names and loads as it is.

Ported from mlx-vlm speculative/drafters/mistral5_mtp.py (MIT; the commit is
in architecture/PROVENANCE.md).
"""
from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
from mlx import nn

from knurlogic.engine.model.trunk import text_model
from knurlogic.engine.mtp.coarse_projection import CoarseProjection
from knurlogic.engine.mtp.head_base import DraftHead, PackedSidecar

#: the maker's top-level names -> the module's
_NAMES = {"mtp_norm_e": "pre_fc_norm_embedding",
          "mtp_norm_h": "pre_fc_norm_hidden",
          "mtp_linear": "fc",
          "mtp_norm": "norm"}
#: Flash's bf16 projections are 0.5 GiB read per draft: at 6 bits the head
#: took 1.2 ms for 1.8 (M4 Max) and changed 2% of 340 drafts, at 4 bits 10%
PACK_BITS = 6
#: ... and those narrower than this are left as shipped
PACK_FROM = 1024
#: what sits in the block beside its `ffn` (the maker keeps the MoE's
#: tensors directly under the layer)
_OUTSIDE_FFN = ("attention.", "attention_norm.", "ffn_norm.")


class _Block(nn.Module):
    """The head's block: sparse MQA, then the MoE, on a plain residual."""

    def __init__(self, cfg, arch):
        super().__init__()
        self.shortcut = bool(cfg.mtp.get("shortcut_moe", False))
        self.attention_norm = arch.RMSNorm(cfg.hidden_size,
                                           eps=cfg.rms_norm_eps)
        self.attention = arch.SparseAttention(replace(cfg,
                                                      dsa=cfg.mtp["dsa"]))
        self.ffn_norm = arch.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.ffn = arch.ShortcutMoE(cfg, use_shortcut=self.shortcut)

    def __call__(self, x, cache):
        h = x + self.attention(self.attention_norm(x), cache)
        normed = self.ffn_norm(h)
        routed = x if self.shortcut else normed
        return h + self.ffn(normed, routed).astype(x.dtype)


class _Module(nn.Module):
    """The head's own weights."""

    def __init__(self, cfg, arch):
        super().__init__()
        d, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.pre_fc_norm_embedding = arch.RMSNorm(d, eps=eps)
        self.pre_fc_norm_hidden = arch.RMSNorm(d, eps=eps)
        self.fc = nn.Linear(2 * d, d, bias=False)
        self.layers = [_Block(cfg, arch)]
        self.norm = arch.RMSNorm(d, eps=eps)

    def __call__(self, e, h, cache):
        x = self.fc(mx.concatenate([self.pre_fc_norm_embedding(e),
                                    self.pre_fc_norm_hidden(h)], axis=-1))
        return self.norm(self.layers[0](x, cache))


def _module_name(k: str) -> str:
    """A tensor's path in the module: the maker's `mtp_*` name mapped, the
    module's own as it is."""
    root, rest = k.split(".", 1)
    if root == "mtp_layers":
        layer, name = rest.split(".", 1)
        ffn = "" if name.startswith(_OUTSIDE_FFN) else "ffn."
        return f"layers.{layer}.{ffn}{name}"
    return f"{_NAMES.get(root, root)}.{rest}"


def module_tensors(w: dict, cfg) -> dict:
    """The maker's `mtp_*` tensors under the module's names: FP8 weights
    rounded at their `qscale_weight`, the experts stacked in MXFP4 (or, VQ,
    already one stack each). Tensors under the module's names pass through;
    Flash's second MXFP4 expert matrix is cut in the reference's four parts
    either way."""
    from mlx_lm.models.mistral5.weights import (
        apply_scales,
        pack_experts,
        partition_experts,
    )
    w = dict(w)
    if not any(k.startswith("mtp_") for k in w):
        return partition_experts(w, cfg.moe)
    apply_scales(w)
    out: dict = {}
    if "mtp_layers.0.experts.0.w1.weight" in w:
        pack_experts(w, "mtp_layers.0.", "layers.0.ffn.",
                     cfg.moe["num_experts"], out)
    out |= {_module_name(k): v for k, v in w.items()}
    return partition_experts(out, cfg.moe)


class Mistral5Head(DraftHead, PackedSidecar):
    """The drafting head bound to a loaded Mistral 5 trunk."""

    LABEL = "the Mistral 5 MTP head"

    def __init__(self, model, arch):
        self.model = model
        text = text_model(model)
        self.args = cfg = text.config
        layers = (cfg.mtp or {}).get("n_layers", 0)
        if layers != 1:
            raise ValueError(f"{self.LABEL} is one block; this config has "
                             f"mtp.n_layers {layers}")
        self.core = text.model
        # the module itself: during a generation `core.norm` is the capture
        # (engine/mtp/capture), and calling that would overwrite what it holds
        self.trunk_norm = text.model.norm
        self.lm_head = text.lm_head
        self.m = _Module(cfg, arch)
        self.m.eval()       # the trunk's inference kernels, not its training ops
        self.coarse: CoarseProjection | None = None

    # ----------------------------------------------------------- weights
    def to_module(self, k: str) -> str:
        return _module_name(k)

    def to_sidecar(self, k: str) -> str:
        return k

    def _prepare(self, mw: dict) -> None:
        moe = self.args.moe
        latent, hidden = moe["expert_latent_dim"], moe["expert_hidden_dim"]
        for path, g in self.vq_modules.items():
            want = ((hidden, latent) if path.endswith(".fc1")
                    else (latent, hidden))
            if (g["experts"], g["out"], g["in"]) != (moe["num_experts"],
                                                     *want):
                raise ValueError(f"{self.LABEL}: {path} is {g['experts']} "
                                 f"experts of {g['out']} x {g['in']}; this "
                                 f"trunk's are {moe['num_experts']} of "
                                 f"{want[0]} x {want[1]}")
        super()._prepare(mw)

    def load_weights(self, w: dict):
        """Fill from the maker's `mtp_*` tensors, or a saved sidecar's. The
        large bf16 matrices are packed to PACK_BITS: they only draft."""
        super().load_weights(module_tensors(w, self.args))
        nn.quantize(self.m, group_size=64, bits=PACK_BITS,
                    class_predicate=lambda _, x: isinstance(x, nn.Linear)
                    and min(x.weight.shape) >= PACK_FROM
                    and x.weight.shape[1] % 64 == 0)
        mx.eval(self.m.parameters())
        self.coarse = CoarseProjection.of(self.lm_head)
        return self

    # ------------------------------------------------------------- draft
    def project(self, out):
        return (self.coarse or self.lm_head)(out).astype(mx.float32)

    def _trunk(self, h_row, nxt_id, cache=None):
        """(the trunk's hidden before its final norm at t, token t + 1) ->
        the head's output."""
        return self.chain_hidden(self.trunk_norm(h_row), nxt_id, cache)

    def chain_hidden(self, out, nxt_id, cache):
        """(a normed hidden state, the token after it) -> the head's output:
        a further draft takes the head's own output (head_base.ChainHead)."""
        return self.m(self.core.embed_tokens(nxt_id), out, cache)
