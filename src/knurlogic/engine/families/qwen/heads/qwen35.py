"""The qwen3_5 / qwen3_5_moe multi-token-prediction head: build, quantize,
save, load.

A single residual stream, so no hyper-connections: the head is
RMSNorm(hidden) and RMSNorm(embedding of t+1), concatenated through `fc`
[D, 2D], ONE full-attention `DecoderLayer` (its own MoE on an MoE trunk),
the head's own final `norm`, then the shared lm_head.

Three details are not determined by the key set and each is a silent
zero-acceptance failure if guessed wrong, so all three are flags
(`vqlab mtp-probe35` sweeps them): `norm_shift` (gains stored as deltas;
default 1.0), `fc_order` (default "eh" = [embedding | hidden]) and
`h_source` (default "pre_norm"). Head precision cannot affect output
quality -- the trunk verifies every drafted token.
Design: docs/design/drafting.md (qwen3_5 head).
"""
from __future__ import annotations

import logging

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from knurlogic.engine.model.trunk import text_model
from knurlogic.engine.mtp.head_base import (
    GraftHead,
    save_sidecar,
)

logger = logging.getLogger(__name__)

# The MoE expert stack dominates the head's weight; the router and the
# shared-expert gate are tiny and stay full precision, because a router error
# changes which experts run, not just how precisely they run.
_KEEP_FP = ("mlp.gate", "shared_expert_gate")

# Which of the head's norms the +1.0 delta convention applies to. mlx-lm's
# own sanitize shifts exactly these suffixes on the trunk; the head's fc
# norms are shifted too because the convention is a property of how the
# checkpoint was written, not of which module reads the tensor.
_NORM_KEYS = (
    "norm.weight",
    "layers.0.input_layernorm.weight",
    "layers.0.post_attention_layernorm.weight",
    "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.k_norm.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)


class Qwen35Head(GraftHead):
    """One drafting head bound to a loaded qwen3_5 / qwen3_5_moe trunk."""

    def __init__(self, model, arch, *, fc_order="eh", h_source="pre_norm",
                 norm_shift=1.0):
        if fc_order not in ("he", "eh"):
            raise ValueError(f"fc_order must be 'he' or 'eh', got {fc_order!r}")
        if h_source not in ("pre_norm", "post_norm"):
            raise ValueError(f"h_source must be 'pre_norm' or 'post_norm', "
                             f"got {h_source!r}")
        text = text_model(model)
        self.model = model
        self.text = text
        self.core = text.model
        self.arch = arch
        self.args = args = text.args
        self.fc_order = fc_order
        self.h_source = h_source
        self.norm_shift = float(norm_shift)
        self.tie = bool(args.tie_word_embeddings)
        self.lm_head = None if self.tie else text.lm_head
        self.D = args.hidden_size
        self.eps = getattr(args, "rms_norm_eps", 1e-6)
        # A full-attention layer index: DecoderLayer reads is_linear from
        # args.layer_types[idx] (vendored edit 6), so this is the head's block.
        self.fa_idx = args.layer_types.index("full_attention")
        self.block = arch.DecoderLayer(args, self.fa_idx)
        if self.block.is_linear:      # cheap, but the whole head hangs on it
            raise RuntimeError(
                f"fa_idx {self.fa_idx} produced a linear-attention layer; the "
                f"MTP head must be full attention")
        self.norm_e = None
        self.norm_h = None
        self.norm_out = None
        self.fc = None

    # ---------------------------------------------------------------- build
    def _norm(self, w, shift):
        n = nn.RMSNorm(self.D, eps=self.eps)
        # Accumulate the delta shift in float32, then come back to the
        # weight's OWN dtype. Leaving the gain float32 promotes the block's
        # hidden states, hence q/k, to float32 — and at head_dim 256 MLX's
        # steel attention kernel then wants 53760 B of threadgroup memory
        # against a 32768 B cap, so it fails to LOAD (not to fit in RAM).
        # The trunk stores every norm gain as bf16; so must the head.
        n.weight = (w.astype(mx.float32) + shift).astype(w.dtype)
        return n

    def load_graft(self, g):
        """Fill from an upstream bf16 `mtp.*` graft (the `mtp.` prefix already
        stripped). The 397B checkpoint stores the head's experts UNFUSED, one
        tensor per expert per projection (512 x 3 = 1536 tensors), where the
        trunk stores them fused; stack them into the SwitchGLU layout."""
        shift = self.norm_shift
        layer_w = {}
        experts = {}
        for k, v in g.items():
            if not k.startswith("layers.0."):
                continue
            k = k[len("layers.0."):]
            if self.split_experts(k, v, layer_w):           # fused variant
                continue
            if k.startswith("mlp.experts."):                # unfused variant
                _, _, idx, proj, _ = k.split(".", 4)
                experts.setdefault(proj, {})[int(idx)] = v
            else:
                layer_w[k] = v
        for proj, byidx in experts.items():
            n = max(byidx) + 1
            if len(byidx) != n:
                raise ValueError(f"expert {proj} has {len(byidx)} "
                                 f"tensors but indices reach {n - 1}")
            layer_w[f"mlp.switch_mlp.{proj}.weight"] = mx.stack(
                [byidx[i] for i in range(n)], axis=0)

        for k in list(layer_w):
            if shift and any(("layers.0." + k).endswith(s) for s in _NORM_KEYS):
                # dtype-preserving for the same reason as _norm above
                layer_w[k] = (layer_w[k].astype(mx.float32)
                              + shift).astype(layer_w[k].dtype)

        missing = self.check_slots(self.slots(self.block), layer_w)
        if missing:
            logger.info("note: %d module params not in graft (left init), "
                        "e.g. %s", len(missing), missing[:4])
        self.block.load_weights(list(layer_w.items()), strict=False)

        self.norm_e = self._norm(g["pre_fc_norm_embedding.weight"], shift)
        self.norm_h = self._norm(g["pre_fc_norm_hidden.weight"], shift)
        self.norm_out = self._norm(g["norm.weight"], shift)
        self.fc = g["fc.weight"]
        if self.fc.shape != (self.D, 2 * self.D):
            raise ValueError(f"fc.weight is {self.fc.shape}, expected "
                             f"{(self.D, 2 * self.D)}")
        mx.eval(self.block.parameters())
        return self

    KEEP_FP = _KEEP_FP

    def _modules(self):
        return {"block": self.block}

    # ------------------------------------------------------------- sidecar
    def _config(self, bits, group_size, expert_bits):
        return {"bits": bits, "group_size": group_size,
                "expert_bits": expert_bits, "fa_idx": self.fa_idx,
                "fc_order": self.fc_order, "h_source": self.h_source,
                # Already applied to the stored tensors; recorded so a sidecar
                # says which convention produced it, never re-applied on load.
                "norm_shift": self.norm_shift}

    def save(self, path, bits, group_size=32, expert_bits=None):
        flat = {f"block.{k}": v
                for k, v in tree_flatten(self.block.parameters())}
        flat["norm_e.weight"] = self.norm_e.weight
        flat["norm_h.weight"] = self.norm_h.weight
        flat["norm_out.weight"] = self.norm_out.weight
        flat["fc.weight"] = self.fc
        return save_sidecar(path, flat,
                            self._config(bits, group_size, expert_bits))

    @classmethod
    def _from_recipe(cls, model, arch, recipe):
        return cls(model, arch,
                   fc_order=recipe.get("fc_order", "eh"),
                   h_source=recipe.get("h_source", "pre_norm"),
                   norm_shift=recipe.get("norm_shift", 1.0))

    def _sidecar_tensors(self, w):
        # Older sidecars store the shifted norm gains in
        # float32 (the accumulate dtype leaked into the file). Seven tensors
        # — the two layernorms, q_norm/k_norm, and the three pre-fc norms —
        # are enough to promote the head's attention to float32, which at
        # head_dim 256 exceeds Metal's 32 KB threadgroup cap and aborts the
        # runner with "Unable to load kernel steel_attention_float32_...".
        # Everything else in the head is bf16, so follow it.
        dt = w["fc.weight"].dtype
        if dt == mx.float32:
            return w
        return {k: (v.astype(dt) if v.dtype == mx.float32 else v)
                for k, v in w.items()}

    def _fill_rest(self, w):
        # The shift is baked into the stored tensors; pass 0.0 so loading a
        # sidecar can never double-count it.
        self.norm_e = self._norm(w["norm_e.weight"], 0.0)
        self.norm_h = self._norm(w["norm_h.weight"], 0.0)
        self.norm_out = self._norm(w["norm_out.weight"], 0.0)
        self.fc = w["fc.weight"]

    # --------------------------------------------------------------- draft
    def _trunk(self, h_row, nxt_id, cache=None):
        """(trunk hidden at t, token t+1) -> the head's output activation.

        T > 1 is a real case, not just prefill: aligning the head's cache to
        one row per COMMITTED token advances it two positions per speculative
        step. The mask must therefore be built the way the trunk builds its
        own; passing None is correct only at T == 1, and at T > 1 it silently
        lets each position attend forwards, which shows up as degraded
        acceptance rather than as an error.
        """
        if self.h_source == "post_norm":
            h_row = self.core.norm(h_row)
        hin = self._fuse(h_row, nxt_id)
        mask = (self.arch.create_attention_mask(hin, cache)
                if hin.shape[1] > 1 else None)
        return self.norm_out(self.block(hin, mask, cache))

    def _fuse(self, h, nxt_id):
        """(a hidden row, the token after it) -> the layer's input: each
        through its own norm, concatenated in `fc_order`, through `fc`."""
        e = self.norm_e(self.core.embed_tokens(nxt_id))
        h = self.norm_h(h)
        cat = mx.concatenate([h, e] if self.fc_order == "he" else [e, h],
                             axis=-1)
        return cat @ self.fc.T.astype(cat.dtype)

    def chain_hidden(self, out, nxt_id, cache):
        """A further draft from the head's own output: (what the head
        returned at p, the token drafted from it) -> the output that drafts
        the token after that, its row at p + 1. `out` is already through
        the head's `norm_out`, so the trunk's final norm (`h_source`
        "post_norm") is not applied: only `norm_h` is. One row, so no mask.
        The caller owns the cache: this row is a branch, not a committed
        position (head_base.ChainHead)."""
        return self.norm_out(self.block(self._fuse(out, nxt_id), None, cache))
