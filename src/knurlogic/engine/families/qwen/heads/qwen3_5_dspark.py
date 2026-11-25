"""DSpark on qwen3_5 / qwen3_5_moe: a block drafter VQ Lab trains
(`vqlab fit dspark`), bound to a loaded trunk from its sidecar. The spec is
docs/design/qwen-dspark.md (2); the contract is DeepSeek's
(families/deepseek/heads/deepseek_v4_dspark.py), with Qwen-shaped stages.

    main_h   the OUTPUT of each trunk layer in dspark_target_layer_ids
             (the last layer's: the final norm's input), concatenated:
             [B, S, n * D] per committed position
    main_x   main_norm(main_proj(main_h)), each target through its own
             target_norms gain first with dspark_target_norm; stage 0's,
             shared by every stage
    cache    per stage, main_x through the stage's k_proj + k_norm (roped
             at its position) and v_proj: a window of the last
             dspark_window committed positions, the same at every depth
    block    [t, noise, ..., noise] (dspark_block_size ids; t at p+1 when
             the last committed position is p), embedded with the trunk's
             table; each stage is the trunk's full-attention layer shape
             (gated q_proj, q/k norms before RoPE) with a dense SwiGLU,
             its queries the block (roped p+1..p+K) against the window AND
             the whole block (no causal mask inside it)
    logits   lm_head(norm(x))[k] + markov_w2(markov_w1(id_k)), chained
             (head_base.BlockHead)
    conf     confidence_head.proj([x, markov_w1(id_k)]): block_loop picks
             the verify width from it

THE SIDECAR (`mtp-head-dspark.safetensors` beside the trunk, outside its
index). Every key is under `mtp.<stage>.`, in the trunk's layer names:

    input_layernorm.weight, post_attention_layernorm.weight
    self_attn.{q_proj, k_proj, v_proj, o_proj}.weight,
    self_attn.{q_norm, k_norm}.weight
    mlp.{gate_proj, up_proj, down_proj}.weight
  stage 0:     main_proj.weight [D, D * n_targets], main_norm.weight,
               target_norms.<i>.weight (only with dspark_target_norm)
  last stage:  norm.weight, markov_head.markov_w1.weight,
               markov_head.markov_w2.weight, confidence_head.proj.weight

The config (text_config) says the block size, the target layers, the
Markov rank, the window, the stage count and whether targets are normed;
the stage MLP's width is read off the sidecar. A sidecar that disagrees
with the config is refused. Norm gains are plain gains (no +1). Any linear
(and the Markov embedding) may be packed; the recipe is read off the
tensors (engine/model/packed.recipe). The sidecar's metadata may name the
target layers it was trained on: it must then match the config's, and a
sidecar whose main_proj is packed must name them.
"""
from __future__ import annotations

import json

import mlx.core as mx
from mlx import nn

from knurlogic.engine.model import weight_files
from knurlogic.engine.mtp.block_cache import DSparkCache
from knurlogic.engine.mtp.head_base import BlockHead, Confidence, Markov

SIDECAR_NAME = "mtp-head-dspark.safetensors"
DEFAULT_STAGES = 2
#: the sidecar metadata key naming the target layers it was trained on
TARGETS_KEY = "dspark_target_layer_ids"


def _target_norm(value) -> bool:
    """The config's dspark_target_norm: absent or false is off, true (the
    JSON bool, or the string VQ Lab's metadata writes) is on; anything
    else is refused, never read as on."""
    if value is None or value is False:
        return False
    if value is True or value == "true":
        return True
    raise ValueError(f"qwen3_5 DSpark: dspark_target_norm must be true or "
                     f"absent, got {value!r}")


class _MLP(nn.Module):
    """A dense SwiGLU, in the trunk's projection names."""

    def __init__(self, D, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(D, hidden, bias=False)
        self.up_proj = nn.Linear(D, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, D, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def _heads(x, n):
    """[B, L, n * hd] -> [B, n, L, hd]."""
    B, L, _ = x.shape
    return x.reshape(B, L, n, -1).transpose(0, 2, 1, 3)


class _Stage(nn.Module):
    """One stage: the trunk's attention (its own class, so its projections,
    norms and rope are the trunk's) and a dense SwiGLU. Stage 0 also holds
    what turns main_h into main_x; the last what drafts."""

    def __init__(self, arch, args, spec: dict, stage: int):
        super().__init__()
        D, eps = args.hidden_size, args.rms_norm_eps
        self.input_layernorm = nn.RMSNorm(D, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(D, eps=eps)
        self.self_attn = arch.Attention(args)
        # the width is the sidecar's (QwenDSparkHead._prepare)
        self.mlp = _MLP(D, D)
        if stage == 0:
            n = len(spec["targets"])
            self.main_proj = nn.Linear(n * D, D, bias=False)
            self.main_norm = nn.RMSNorm(D, eps=eps)
            if spec["target_norm"]:
                self.target_norms = [nn.RMSNorm(D, eps=eps) for _ in range(n)]
        if stage == spec["stages"] - 1:
            R = spec["rank"]
            self.norm = nn.RMSNorm(D, eps=eps)
            self.markov_head = Markov(args.vocab_size, R)
            self.confidence_head = Confidence(D + R)

    def main_kv(self, main_x, pos):
        """main_x [B, S, D] at positions pos.. -> this stage's window
        entries [B, S, 2 * kv_heads * hd]: the roped keys, then the values,
        a position's heads side by side."""
        a = self.self_attn
        n = a.num_key_value_heads
        k = a.rope(a.k_norm(_heads(a.k_proj(main_x), n)), offset=pos)
        v = _heads(a.v_proj(main_x), n)
        B, _, S, _ = k.shape
        return mx.concatenate([k.transpose(0, 2, 1, 3).reshape(B, S, -1),
                               v.transpose(0, 2, 1, 3).reshape(B, S, -1)],
                              axis=-1)

    def _attend(self, x, window, mask, pos):
        """x [B, K, D] (the block at pos..pos+K-1) against the window
        [B, W, 2 * kv_heads * hd] and the block's own keys."""
        a = self.self_attn
        B, K, _ = x.shape
        H, n = a.num_attention_heads, a.num_key_value_heads
        q, gate = mx.split(a.q_proj(x).reshape(B, K, H, -1), 2, axis=-1)
        q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=pos)
        kb = a.rope(a.k_norm(_heads(a.k_proj(x), n)), offset=pos)
        vb = _heads(a.v_proj(x), n)
        kw, vw = mx.split(window.astype(kb.dtype), 2, axis=-1)
        keys = mx.concatenate([_heads(kw, n), kb], axis=2)
        values = mx.concatenate([_heads(vw, n), vb], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, keys, values,
                                                 scale=a.scale, mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(B, K, -1)
        return a.o_proj(o * mx.sigmoid(gate.reshape(B, K, -1)))

    def __call__(self, h, window, mask, pos):
        h = h + self._attend(self.input_layernorm(h), window, mask, pos)
        return h + self.mlp(self.post_attention_layernorm(h))


class _DSpark(nn.Module):
    def __init__(self, stages):
        super().__init__()
        self.stages = stages


class QwenDSparkHead(BlockHead):
    """The DSpark stages bound to a loaded qwen3_5 / qwen3_5_moe trunk.
    Drafts `block_size` tokens per pass (engine/mtp/block_loop.BlockBatch)."""

    LABEL = "qwen3_5 DSpark"

    def __init__(self, model, arch):
        args = self._bind_trunk(model, arch)
        self.window = int(args.dspark_window)
        self.n_stages = int(args.dspark_num_stages or DEFAULT_STAGES)
        if not self.targets or self.window <= 0 or self.n_stages < 1:
            raise ValueError(
                f"qwen3_5 DSpark: the config needs dspark_target_layer_ids "
                f"(got {self.targets}), dspark_window > 0 (got {self.window}) "
                f"and dspark_num_stages >= 1 (got {self.n_stages})")
        self.target_norm = _target_norm(args.dspark_target_norm)
        spec = {"targets": self.targets, "stages": self.n_stages,
                "rank": int(args.dspark_markov_rank),
                "target_norm": self.target_norm}
        self.tie = bool(args.tie_word_embeddings)
        self.m = _DSpark([_Stage(arch, args, spec, s)
                          for s in range(self.n_stages)])

    # ------------------------------------------------------------ capture
    def capture_paths(self) -> list[str]:
        """Where the target layers' OUTPUTS are captured: each is the next
        layer's input, the last layer's is the final norm's
        (engine/mtp/capture.py)."""
        n = self.args.num_hidden_layers
        return [f"layers.{i + 1}" if i + 1 < n else "norm"
                for i in self.targets]

    def main_hidden(self, captured: list) -> mx.array:
        """The captured [B, S, D] outputs -> [B, S, n * D]."""
        return mx.concatenate(captured, axis=-1)

    def make_draft_cache(self) -> DSparkCache:
        return DSparkCache(self.n_stages, self.window)

    # ------------------------------------------------------------ sidecar
    def to_module(self, k: str) -> str:
        """`mtp.<i>.<name>` -> `stages.<i>.<name>`."""
        return "stages." + k.split(".", 1)[1]

    def to_sidecar(self, k: str) -> str:
        return "mtp." + k.split(".", 1)[1]

    def _check_keys(self, w: dict) -> None:
        """The sidecar against the config, each refusal naming both sides:
        the stage count, the target count (main_proj's width) and whether
        targets are normed."""
        super()._check_keys(w)
        stages = sorted({int(k.split(".")[1]) for k in w})
        if stages != list(range(self.n_stages)):
            raise ValueError(
                f"{self.LABEL}: the sidecar holds stages {stages}, the "
                f"config's dspark_num_stages is {self.n_stages}")
        proj = w.get("mtp.0.main_proj.weight")
        D, n = self.args.hidden_size, len(self.targets)
        # a packed main_proj has no plain width: from_sidecar's metadata rule
        if proj is not None and "mtp.0.main_proj.scales" not in w and \
                tuple(proj.shape) != (D, n * D):
            raise ValueError(
                f"{self.LABEL}: the sidecar's main_proj is "
                f"{tuple(proj.shape)}, the config's "
                f"dspark_target_layer_ids {self.targets} need {(D, n * D)} "
                f"({n} targets x hidden_size {D})")
        normed = any(k.startswith("mtp.0.target_norms.") for k in w)
        if normed != self.target_norm:
            raise ValueError(
                f"{self.LABEL}: the sidecar "
                f"{'has' if normed else 'has no'} target_norms, the "
                f"config's dspark_target_norm is {self.target_norm}")

    @classmethod
    def from_sidecar(cls, model, arch, path):
        """A head for `model` filled from the sidecar at `path`. The
        config is the only source of the target layers; the sidecar's
        metadata (`dspark_target_layer_ids`, which VQ Lab's trainer
        writes) only checks it: one that differs is refused, and a packed
        main_proj, whose shapes cannot show its target count, must carry
        it."""
        head = cls(model, arch)
        said = weight_files.metadata(path).get(TARGETS_KEY)
        if said is not None and json.loads(said) != head.targets:
            raise ValueError(
                f"{cls.LABEL}: the sidecar was trained on {TARGETS_KEY} "
                f"{json.loads(said)}, the config says {head.targets}")
        w = weight_files.load(path)
        if said is None and "mtp.0.main_proj.scales" in w:
            raise ValueError(
                f"{cls.LABEL}: the sidecar's main_proj is packed and its "
                f"metadata has no {TARGETS_KEY}, so nothing shows it was "
                f"trained on the config's {head.targets}")
        return head.load_weights(w)

    def _prepare(self, mw: dict) -> None:
        """Each stage's MLP at the width its gate_proj has in the sidecar."""
        D = self.args.hidden_size
        for i, st in enumerate(self.m.stages):
            gate = mw.get(f"stages.{i}.mlp.gate_proj.weight")
            if gate is not None:
                st.mlp = _MLP(D, int(gate.shape[0]))

    # -------------------------------------------------------------- draft
    def advance(self, main_h, cache: DSparkCache) -> DSparkCache:
        """Commit positions: main_h [B, S, n * D] at the cache's next
        positions enter every stage's window."""
        s0 = self.m.stages[0]
        if self.target_norm:
            parts = mx.split(main_h, len(self.targets), axis=-1)
            main_h = mx.concatenate(
                [n(x) for n, x in zip(s0.target_norms, parts)], axis=-1)
        main_x = s0.main_norm(s0.main_proj(main_h))
        pos = cache.positions()
        cache.append([st.main_kv(main_x, pos) for st in self.m.stages],
                     int(main_h.shape[1]))
        return cache

    def block(self, t, cache: DSparkCache):
        """The block pass after the cache's last position p, with t ([B])
        the token at p+1 -> (x [B, K, D] the last stage's output, logits
        [B, K, V] before the Markov term)."""
        h = self.core.embed_tokens(self.block_ids(t))
        mask = cache.mask(self.block_size)
        pos = cache.positions()
        assert cache.keys is not None   # mask() holds the same
        for st, win in zip(self.m.stages, cache.keys):
            h = st(h, win, mask, pos)
        out = self.m.stages[-1].norm(h)
        return h, (self.core.embed_tokens.as_linear(out) if self.tie
                   else self.model.lm_head(out))
