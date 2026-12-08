# MLX port of Qwen3.8-Flash-Next (HF model_type: qwen4_exp; also
# Qwen4-35B-A3B, qwen4_moe: the same model released under a new name)
# New compared to qwen3_next: QSA sparse attention, gated residual
# (hyper-connections), sharded n-gram / PLE embedding, split deltanet projections.

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from .cache import ArraysCache, BatchKVCache, KVCache, _BaseCache, dynamic_roll
from .gated_delta import compute_g
from .switch_layers import SwitchGLU


# --- knurlogic vendored edit 8: the reference's rounding order ----------------
# (the same helpers as qwen3_5.py's; this file may not import it, see the
# MRoPE note there) torch computes a bf16 sigmoid / silu in float32 and
# rounds once; MLX's bf16 kernels round inside, a bf16 step off on ~1/3 of
# the elements. On float32 inputs the casts are no-ops.


def _sigmoid(x: mx.array) -> mx.array:
    return mx.sigmoid(x.astype(mx.float32)).astype(x.dtype)


def _silu(x: mx.array) -> mx.array:
    return nn.silu(x.astype(mx.float32)).astype(x.dtype)


# --- knurlogic vendored edit 9: GatedDeltaNet glue under mx.compile ---------
# The elementwise work around the recurrent scan -- depthwise causal conv +
# silu + q/k/v split + q/k l2 norm before it, the gated output norm after --
# runs as one compiled graph each (fewer kernel launches per decode step).
# Pure functions of arrays: the cache writes, the scan and the projections
# stay outside. One compiled fn per head layout (a tensor split's shard
# sizes are part of the key); mlx keys each on input shapes, so decode
# (T=1) compiles once and each prefill chunk length once. The same ops in
# the same order: logits identical to the plain path (tests/engine/
# test_gdn_compile.py). Off unless KNURLOGIC_GDN_COMPILE=on: measured on a
# VQ Flash-Next, decode was ~9% SLOWER compiled (28.4 vs 31.4 tok/s), while
# qwen3_5 gains (see qwen3_5.py), so this architecture keeps the plain path.
_GDN_COMPILE_ENV = "KNURLOGIC_GDN_COMPILE"


def _gdn_compile_on() -> bool:
    s = os.environ.get(_GDN_COMPILE_ENV, "").strip().lower()
    return s in ("on", "1", "true", "yes")


def _gdn_pre_plain(conv_input, conv_w, n_k, dk, n_v, dv):
    key_dim = n_k * dk
    conv_out = _silu(mx.conv1d(conv_input, conv_w, groups=conv_w.shape[0]))
    B, S = conv_out.shape[:2]
    q, k, v = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
    q = q.reshape(B, S, n_k, dk)
    k = k.reshape(B, S, n_k, dk)
    v = v.reshape(B, S, n_v, dv)
    inv_scale = dk**-0.5
    # knurlogic vendored edit 1: the reference's l2norm adds its eps
    # (1e-6) to sum(x^2); rms_norm adds it to mean(x^2), so scale it
    # by 1/dk (mlx-lm's own normalize_qk does the same).
    l2_eps = 1e-6 * inv_scale**2
    # knurlogic vendored edit 14: q/k normalized and kept in float32 into
    # the scan, as the reference (transformers >= 5.26) and FLA do
    q = (inv_scale**2) * mx.fast.rms_norm(q.astype(mx.float32), None, l2_eps)
    k = inv_scale * mx.fast.rms_norm(k.astype(mx.float32), None, l2_eps)
    return q, k, v


@functools.lru_cache(maxsize=None)
def _gdn_pre_compiled(n_k, dk, n_v, dv):
    return mx.compile(lambda x, w: _gdn_pre_plain(x, w, n_k, dk, n_v, dv))


def _gdn_pre(conv_input, conv_w, n_k, dk, n_v, dv):
    """conv + silu + split + q/k norm: (q, k, v)."""
    if _gdn_compile_on():
        return _gdn_pre_compiled(n_k, dk, n_v, dv)(conv_input, conv_w)
    return _gdn_pre_plain(conv_input, conv_w, n_k, dk, n_v, dv)


@functools.lru_cache(maxsize=None)
def _gdn_norm_compiled(eps, activation):
    act = mx.sigmoid if activation == "sigmoid" else nn.silu

    def f(out, z, w):
        x = mx.fast.rms_norm(out, w, eps)
        return (act(z.astype(mx.float32)) * x.astype(mx.float32)).astype(out.dtype)
    return mx.compile(f)


def _gdn_norm(norm, out, z):
    """RMSNormGated(out, z) (knurlogic vendored edit 9)."""
    if _gdn_compile_on():
        return _gdn_norm_compiled(norm.eps, norm.activation)(out, z, norm.weight)
    return norm(out, z)


class _SwiGLU(nn.Module):
    """act_fn(gate) * up, the activation rounded once (SwitchGLU's call order)."""

    def __call__(self, x, gate):
        return _silu(gate) * x


def gated_delta(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, *,
                use_kernel=True):
    """mlx-lm's gated_delta_update with the reference's rounding
    (modeling_qwen4_exp Qwen4ExpTextGatedDeltaNet.forward): beta =
    sigmoid(b) rounded once to b's dtype, g from `a.float() + dt_bias` in
    float32 (mlx-lm added a + dt_bias in bf16 before softplus)."""
    beta = _sigmoid(b)
    g = compute_g(A_log, a.astype(mx.float32), dt_bias)
    if state is None:
        B, _, Hk, Dk = q.shape
        Hv, Dv = v.shape[-2:]
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    # knurlogic vendored edit 10: the scan through engine/gated_delta, which
    # keeps mlx-lm's Metal kernel and adds CUDA and a bounded CPU path
    from knurlogic.engine.gated_delta import recurrence
    return recurrence(q, k, v, g, beta, state, mask, use_kernel=use_kernel)


@dataclass
class TextArgs(BaseModelArgs):
    # knurlogic vendored edit 5: every default is Qwen4ExpTextConfig's
    # (transformers 5.16.1 configuration_qwen4_exp.py), so a key a config
    # leaves out means what it means to the reference; where the reference
    # cannot build without a key (QSA's indexer_*, eos_token_id with PLE)
    # __post_init__ refuses the config. The taken file defaulted to the
    # released Flash-Next's values (hidden 2560, 48 layers, 24 heads, ...).
    model_type: str = "qwen4_exp_text"
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    layer_types: Optional[list] = None
    full_attention_interval: int = 4
    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True  # knurlogic vendored edit 3
    # gated deltanet
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    # knurlogic vendored edit 3: unset means hidden_act (silu), as the reference
    output_gate_type: Optional[str] = None
    hidden_act: str = "silu"
    # hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 320
    # QSA: the reference has no default, and cannot build without them
    indexer_n_heads: Optional[int] = None
    indexer_kv_heads: Optional[int] = None
    indexer_head_dim: Optional[int] = None
    indexer_budget: Optional[int] = None
    indexer_compress_ratio: Optional[int] = None
    # n-gram / PLE
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 512
    ple_embed_dim: Optional[int] = None  # None: hidden_size
    ple_layer_ids: Optional[list] = None  # None: no PLE layer
    ple_conv_kernel_size: int = 4
    # knurlogic vendored edit 2: the reference config's default (Qwen4ExpTextConfig.seed);
    # no released config.json names a seed, and the checkpoints' layer_multipliers are 1234's
    seed: int = 1234
    eos_token_id: Any = None
    # with neither in rope_parameters: the reference's default_theta and a
    # full rotary dim (modeling_rope_utils)
    partial_rotary_factor: float = 1.0
    rope_parameters: dict = field(default_factory=dict)
    rope_theta: float = 10_000.0
    tie_word_embeddings: bool = False

    def __post_init__(self):
        # knurlogic vendored edit 5: Qwen4ExpTextConfig.__post_init__ and
        # validate_architecture
        self.ple_layer_ids = sorted(set(self.ple_layer_ids or []))
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size
        if self.layer_types is None:
            k = self.full_attention_interval
            self.layer_types = [
                "full_attention" if (i + 1) % k == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            # the reference calls a QSA layer "qwen_sparse_attention"
            # (qwen4_exp) or "indexed_attention" (qwen4_moe) and reads a
            # checkpoint's "full_attention" as one; this file calls it
            # "full_attention" (its Attention always runs the indexer)
            self.layer_types = [
                "full_attention"
                if t in ("qwen_sparse_attention", "indexed_attention")
                else t
                for t in self.layer_types
            ]
        bad = sorted(set(self.layer_types)
                     - {"linear_attention", "full_attention"})
        if bad:
            raise ValueError(f"unsupported qwen4_exp layer types: {bad}")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"qwen4_exp config has {len(self.layer_types)} layer_types "
                f"for {self.num_hidden_layers} layers")
        # qwen4_moe's reference has defaults for the indexer where
        # qwen4_exp's has none (configuration_qwen4_moe.py)
        if self.model_type.startswith("qwen4_moe"):
            for k, v in QWEN4_MOE_INDEXER_DEFAULTS.items():
                if getattr(self, k) is None:
                    setattr(self, k, v)
        missing = [k for k in ("indexer_n_heads", "indexer_kv_heads",
                               "indexer_head_dim", "indexer_budget",
                               "indexer_compress_ratio")
                   if getattr(self, k) is None]
        if missing and "full_attention" in self.layer_types:
            raise ValueError(
                f"qwen4_exp config has attention layers but no {missing}: "
                "the reference has no default for them and cannot build its "
                "QSA indexer without them")
        if self.ple_layer_ids and self.eos_token_id in (None, []):
            raise ValueError(
                "qwen4_exp config has ple_layer_ids but no eos_token_id: the "
                "reference requires one (the n-gram context resets on it)")
        gate = self.output_gate_type or self.hidden_act
        if gate not in ("sigmoid", "silu"):
            raise ValueError(f"unsupported qwen4_exp output gate {gate!r}")


#: Qwen4MoeTextConfig's indexer defaults (knurlogic vendored edit 5)
QWEN4_MOE_INDEXER_DEFAULTS = {
    "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 256,
    "indexer_budget": 2048, "indexer_compress_ratio": 4,
}


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "qwen4_exp"
    text_config: dict = field(default_factory=dict)
    vision_config: dict = field(default_factory=dict)
    quantization: Any = None

    def __post_init__(self):
        self.text = TextArgs.from_dict(self.text_config)
        rp = self.text.rope_parameters or {}
        self.text.rope_theta = float(rp.get("rope_theta", self.text.rope_theta))
        self.text.partial_rotary_factor = float(
            rp.get("partial_rotary_factor", self.text.partial_rotary_factor)
        )


# --------------------------------------------------------------------------- norms


class RMSNorm(nn.Module):
    """Zero-centered RMSNorm: y = norm(x) * (1 + weight).

    The checkpoint stores zero-centered weights, so `Qwen4ExpTextRMSNorm` scales
    by `1 + weight` and initializes the weight to 0. Only the gated variant used
    by the delta net is conventional, see `RMSNormGated`.

    Hyper-connections normalize each of the hc_count streams separately, hence the
    reshape: one weight of size hc_count*hidden, but one statistic per stream. The
    scale applies to the flat vector, after the reshape, like the reference.
    """

    def __init__(self, dim: int, group_size: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.zeros(dim)
        self.eps = eps
        self.group_size = group_size
        if group_size is not None and dim % group_size:
            raise ValueError(f"dim {dim} is not divisible by group_size {group_size}")

    def __call__(self, x: mx.array) -> mx.array:
        # knurlogic vendored edit 8: norm and `1 + weight` in float32,
        # rounded once (Qwen4ExpTextRMSNorm); `1.0 + weight` in bf16
        # rounded every scale first
        scale = 1.0 + self.weight.astype(mx.float32)
        xf = x.astype(mx.float32)
        if self.group_size is None:
            return mx.fast.rms_norm(xf, scale, self.eps).astype(x.dtype)
        shape = x.shape
        xf = xf.reshape(*shape[:-1], -1, self.group_size)
        xf = mx.fast.rms_norm(xf, None, self.eps).reshape(shape)
        return (xf * scale).astype(x.dtype)


class RMSNormGated(nn.Module):
    """Conventional RMSNorm: `Qwen4ExpTextRMSNormGated` scales by `weight` alone
    and initializes it to 1, unlike the non-gated norm above."""

    def __init__(self, dim: int, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.weight = mx.ones(dim)
        self.eps = eps
        self.activation = activation

    def __call__(self, x: mx.array, gate: Optional[mx.array] = None) -> mx.array:
        out = mx.fast.rms_norm(x, self.weight, self.eps)
        if gate is None:
            return out.astype(x.dtype)
        act = mx.sigmoid if self.activation == "sigmoid" else nn.silu
        g = act(gate.astype(mx.float32))
        return (g * out.astype(mx.float32)).astype(x.dtype)


# ------------------------------------------------------------------- rope / helpers


def _rope_partial(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply rope to the first `rotary_dim` dimensions only."""
    d = cos.shape[-1]
    # cos/sin are computed in float32: without this cast they promote x and the
    # whole attention falls back to float32.
    cos, sin = cos.astype(x.dtype), sin.astype(x.dtype)
    xr, xp = x[..., :d], x[..., d:]
    half = d // 2
    x1, x2 = xr[..., :half], xr[..., half:]
    rot = mx.concatenate([-x2, x1], axis=-1)
    xr = xr * cos + rot * sin
    return mx.concatenate([xr, xp], axis=-1) if xp.shape[-1] else xr


def yarn_inv_freq(dim: int, base: float, scaling: dict):
    """(inv_freq, attention_factor) of YaRN (arXiv 2309.00071), as
    transformers' `_compute_yarn_parameters` (truncate=True) and mlx-lm's
    YarnRoPE compute them: frequencies interpolated by `factor` below the
    beta_slow..beta_fast ramp over the ORIGINAL window, kept above it, and
    cos/sin scaled by 0.1 ln(factor) + 1 (both q and k: logits by its
    square). knurlogic: this file may not import mlx-lm's rope_utils
    (engine/arch.py gives it no such dependency), so it is here."""
    factor = float(scaling["factor"])
    orig = float(scaling["original_max_position_embeddings"])
    beta_fast = float(scaling.get("beta_fast") or 32)
    beta_slow = float(scaling.get("beta_slow") or 1)

    def corr(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(corr(beta_fast)), 0)
    high = min(math.ceil(corr(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = mx.clip((mx.arange(dim // 2, dtype=mx.float32) - low)
                   / (high - low), 0, 1)
    extra = base ** (-mx.arange(0, dim, 2, dtype=mx.float32) / dim)
    inv_freq = extra / factor * ramp + extra * (1 - ramp)

    def get_mscale(scale, m=1.0):
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0
    af = scaling.get("attention_factor")
    if af is None:
        ms, msa = scaling.get("mscale"), scaling.get("mscale_all_dim")
        af = (get_mscale(factor, ms) / get_mscale(factor, msa)
              if ms and msa else get_mscale(factor))
    return inv_freq, float(af)


def rope_scaling_of(rope_parameters) -> Optional[dict]:
    """The YaRN parameters in a config's rope_parameters, or None for the
    plain rope every released config ships (KNURLOGIC_LONG_CONTEXT=yarn
    adds them at load, tuning/settings.long_context_config)."""
    rp = rope_parameters or {}
    kind = str(rp.get("rope_type") or rp.get("type") or "default").lower()
    if kind == "default":
        return None
    if kind != "yarn":
        raise ValueError(f"qwen4_exp: rope type {kind!r} is not supported "
                         f"(default or yarn)")
    return rp


class RotaryEmbedding:
    def __init__(self, dim: int, base: float, mrope_section=(11, 11, 10),
                 scaling: Optional[dict] = None):
        self.dim = dim
        self.scaling = scaling
        self.mrope_section = tuple(mrope_section)
        self.attention_factor = 1.0
        if scaling:
            self.inv_freq, self.attention_factor = yarn_inv_freq(
                dim, base, scaling)
        else:
            self.inv_freq = base ** (
                -mx.arange(0, dim, 2, dtype=mx.float32) / dim)
        # knurlogic vision P1: which of (t, h, w) feeds each frequency under
        # MRoPE -- the interleave of mlx-vlm 0.6.17 rope_utils.py:512-517
        # (MIT), the same selector as qwen3_5.mrope_selector (this file may
        # not import that one; engine/arch.py gives it no such dependency).
        half = dim // 2
        sel = [0] * half
        for axis in (1, 2):
            for i in range(axis, min(mrope_section[axis] * 3, half), 3):
                sel[i] = axis
        self.mrope_sel = mx.array(sel, dtype=mx.int32)

    def __call__(self, positions: mx.array):
        # positions: (B, T) -> cos/sin (B, T, dim)
        # or (B, T, 3) MRoPE (t, h, w) -> each frequency from its axis
        if positions.ndim == 3:
            pos = mx.take(positions, self.mrope_sel, axis=-1)  # (B, T, half)
            freqs = pos.astype(mx.float32) * self.inv_freq
        else:
            freqs = positions.astype(mx.float32)[..., None] * self.inv_freq
        emb = mx.concatenate([freqs, freqs], axis=-1)
        if self.attention_factor != 1.0:
            return (mx.cos(emb) * self.attention_factor,
                    mx.sin(emb) * self.attention_factor)
        return mx.cos(emb), mx.sin(emb)


def _positions(offset: Union[int, mx.array], S: int) -> mx.array:
    """Positions of `S` tokens from `offset`, (1, S) or (B, S).

    `offset` is an int with the usual caches, and one position per slot with a
    batched cache (see `BatchKVCache.offset`).
    """
    if isinstance(offset, mx.array):
        return offset.reshape(-1, 1) + mx.arange(S)
    return mx.arange(offset, offset + S)[None]


def _as_axes(positions: mx.array, B: int) -> mx.array:
    """(B|1, S) or (B, S, 3) positions -> (B, S, 3) int32: 1-D text
    positions are the same on all three MRoPE axes."""
    p = positions.astype(mx.int32)
    if p.ndim == 2:
        p = mx.broadcast_to(p[..., None], (*p.shape, 3))
    if p.shape[0] != B:
        p = mx.broadcast_to(p, (B, *p.shape[1:]))
    return p


def _default_pos(n_rows: int, T: int, pad=None) -> mx.array:
    """(n_rows, T, 3) positions of T columns already cached WITHOUT stored
    positions (a text-only prefix): column c of a row with left padding p
    held logical position c - p, the same on every axis."""
    p = mx.arange(T)[None]
    if pad is not None:
        p = p - pad.reshape(-1, 1)
    return _as_axes(p, n_rows)


def _left_padding(cache) -> Optional[mx.array]:
    """Left padding of a batched cache, per row, or None if the rows align."""
    pad = getattr(cache, "left_padding", None)
    if pad is None or pad.max().item() == 0:
        return None
    return pad


# ------------------------------------------------------------------------ QSA


class QSAIndexer(nn.Module):
    """Select, per query, a budget of compressed key blocks.

    The reference PyTorch implementation loops over (batch, query); here everything
    is vectorized: pooled keys do not depend on the query, so they are computed once
    and followed by a per-row top-k.
    """

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.kv_heads = args.indexer_kv_heads
        self.head_dim = args.indexer_head_dim
        self.token_budget = args.indexer_budget
        self.compress_ratio = args.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = nn.Linear(
            args.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False
        )
        self.q_layernorm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)

    def __call__(
        self, x, rope, cache, offset, left_padding=None, positions=None
    ) -> Optional[mx.array]:
        B, S, _ = x.shape
        qk = self.index_qk_proj(x)
        split = self.n_heads * self.head_dim
        q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
        raw_k = qk[..., split:].reshape(B, S, self.head_dim)

        # knurlogic vision P1. `positions` (None | (B, S) | (B, S, 3)) are the
        # rope positions of these tokens when an image is in the row's key.
        # mlx-vlm's indexer (qwen4_exp/language.py:306-348) ropes the query
        # with them AND each pooled block with the position of the block's
        # first token, kept per token in its cache -- so a row that has seen
        # a vision position keeps (B, T, 3) positions beside its raw keys,
        # and block rope reads them. Without positions and without stored
        # ones this is the vendored path, unchanged.
        full_pos = None
        if positions is not None or (cache is not None and cache.pos is not None):
            cur = _as_axes(
                positions if positions is not None else _positions(offset, S), B
            )
            if cache is not None:
                raw_k, full_pos = cache.update(raw_k, cur, left_padding)
            else:
                full_pos = cur
        elif cache is not None:
            raw_k = cache.update(raw_k)
        kv_len = raw_k.shape[1]

        # No sparsification possible: every visible token fits in the budget, so the
        # top-k would keep them all. The usual causal mask is enough.
        if kv_len <= self.token_budget:
            return None

        n_blocks = kv_len // self.compress_ratio
        pad = left_padding
        if pad is None:
            pooled = raw_k[:, : n_blocks * self.compress_ratio].reshape(
                B, n_blocks, self.compress_ratio, self.head_dim
            )
        else:
            # A block groups the tokens of one row, so it starts at the first
            # real token of that row, not at column 0 of the shared buffer.
            # Credit: Blaizzy/mlx-vlm#2028.
            cols = (
                pad[:, None, None]
                + (mx.arange(n_blocks) * self.compress_ratio)[None, :, None]
                + mx.arange(self.compress_ratio)[None, None, :]
            ).reshape(B, -1)
            # A block that runs past the buffer is masked out below.
            cols = mx.minimum(cols, kv_len - 1)
            pooled = mx.take_along_axis(
                raw_k,
                mx.broadcast_to(cols[..., None], (*cols.shape, self.head_dim)),
                axis=1,
            ).reshape(B, n_blocks, self.compress_ratio, self.head_dim)
        pooled = self.k_layernorm(
            pooled.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
        )

        # Block n holds the logical positions n * compress_ratio and up in every
        # row, so the padding does not move the block rope.
        block_starts = mx.arange(n_blocks) * self.compress_ratio
        if full_pos is None:
            cos_k, sin_k = rope(block_starts[None, :])
        else:
            # the stored position of each block's first real token
            first = block_starts[None, :] + (0 if pad is None else pad[:, None])
            first = mx.minimum(first, kv_len - 1)
            bpos = mx.take_along_axis(
                full_pos, mx.broadcast_to(first[..., None], (B, n_blocks, 3)), axis=1
            )
            cos_k, sin_k = rope(bpos)
        pooled = _rope_partial(pooled, cos_k, sin_k)

        q_pos = _positions(offset, S)
        cos_q, sin_q = rope(q_pos if positions is None else positions)
        q = self.q_layernorm(q)
        q = _rope_partial(q, cos_q[:, :, None, :], sin_q[:, :, None, :])

        # scores: sum over heads of relu(q.k), per block
        scores = mx.einsum(
            "bshd,bnd->bsnh", q.astype(mx.float32), pooled.astype(mx.float32)
        )
        scores = mx.maximum(scores, 0).sum(axis=-1) / math.sqrt(self.head_dim)

        # A block is only a candidate if it lies entirely in the query's past.
        # Count real tokens: `q_pos` already excludes the left padding.
        n_complete = mx.maximum(q_pos + 1, 0) // self.compress_ratio
        visible = mx.arange(n_blocks)[None, None, :] < n_complete[..., None]
        scores = mx.where(visible, scores, -mx.inf)

        k = min(self.block_topk, n_blocks)
        # knurlogic vendored edit 11: indices carry no gradient (a backward
        # pass through take_along_axis refuses a VJP for its indices)
        top = mx.stop_gradient(
            mx.argpartition(-scores, k - 1, axis=-1)[..., :k])  # (B, S, k)
        picked = mx.take_along_axis(visible, top, axis=-1)

        # remap block -> tokens; the buffer's trailing partial block belongs to no
        # candidate block, so it is not selectable on its own
        if pad is None:
            keep_block = mx.put_along_axis(
                mx.zeros((B, S, n_blocks + 1), dtype=mx.bool_),
                mx.where(picked, top, n_blocks),
                mx.array(True),
                axis=-1,
            )[..., :n_blocks]
            keep = mx.repeat(keep_block, self.compress_ratio, axis=-1)
            rest = kv_len - n_blocks * self.compress_ratio
            if rest:
                keep = mx.concatenate(
                    [keep, mx.zeros((B, S, rest), dtype=mx.bool_)], axis=-1
                )
        else:
            # One block grid per row, so a repeat no longer expands it: scatter
            # the winners straight on the token axis.
            tok = (
                pad[:, None, None, None]
                + top[..., None] * self.compress_ratio
                + mx.arange(self.compress_ratio)[None, None, None, :]
            ).reshape(B, S, -1)
            flag = mx.broadcast_to(
                picked[..., None], (*picked.shape, self.compress_ratio)
            ).reshape(B, S, -1) & (tok < kv_len)
            keep = mx.put_along_axis(
                mx.zeros((B, S, kv_len + 1), dtype=mx.bool_),
                mx.where(flag, tok, kv_len),
                flag,
                axis=-1,
            )[..., :kv_len]

        # The reference appends the tail of each query's own visible list, i.e. the
        # partial block it sits in. Without it a query whose past holds fewer than
        # compress_ratio tokens gets an all-masked row, which softmax turns into a
        # uniform average over every key, future ones included.
        own_start = n_complete * self.compress_ratio
        if pad is not None:
            own_start = own_start + pad[:, None]
        tokens = mx.arange(kv_len)
        # Physical column of each query in the shared buffer.
        kv_pos = mx.arange(kv_len - S, kv_len)
        own = (tokens[None, None, :] >= own_start[..., None]) & (
            tokens[None, None, :] <= kv_pos[None, :, None]
        )
        return (keep | own)[:, None]  # (B, 1, S, kv_len)


class Attention(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        d = args.hidden_size
        # q_proj also carries the output gate: n_heads * head_dim * 2
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.indexer = QSAIndexer(args)

    def __call__(self, x, rope, mask, cache, idx_cache, positions=None) -> mx.array:
        B, S, _ = x.shape
        offset = cache.offset if cache is not None else 0

        if positions is None:
            sparse = self.indexer(x, rope, idx_cache, offset, _left_padding(cache))
        else:
            sparse = self.indexer(
                x, rope, idx_cache, offset, _left_padding(cache), positions
            )

        q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        cos, sin = rope(_positions(offset, S) if positions is None else positions)
        cos, sin = cos[:, None], sin[:, None]
        q, k = _rope_partial(q, cos, sin), _rope_partial(k, cos, sin)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        if sparse is not None:
            # `sparse` is a boolean keep mask. Keep the combination boolean:
            # adding it drops the causality held by the "causal" string.
            if mask is None:
                mask = sparse
            elif isinstance(mask, str):  # "causal"
                kv_len = k.shape[2]
                rinds = mx.arange(kv_len)
                linds = mx.arange(kv_len - S, kv_len)[:, None]
                mask = (linds >= rinds) & sparse
            elif mask.dtype == mx.bool_:
                mask = mask & sparse
            else:
                neg = mx.finfo(mask.dtype).min
                mask = mask + mx.where(sparse, mx.array(0, mask.dtype), neg)

        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * _sigmoid(gate))


# ------------------------------------------------------------------- gated deltanet


class GatedDeltaNet(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_v = args.linear_num_value_heads
        self.n_k = args.linear_num_key_heads
        self.dk = args.linear_key_head_dim
        self.dv = args.linear_value_head_dim
        self.key_dim = self.dk * self.n_k
        self.value_dim = self.dv * self.n_v
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        d = args.hidden_size

        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        # unlike qwen3-next, the projections are split
        self.in_proj_qkv = nn.Linear(d, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(d, self.n_v, bias=False)
        self.in_proj_a = nn.Linear(d, self.n_v, bias=False)
        self.dt_bias = mx.ones(self.n_v)
        self.A_log = mx.zeros(self.n_v)
        self.norm = RMSNormGated(
            self.dv, eps=args.rms_norm_eps,
            activation=args.output_gate_type or args.hidden_act,
        )
        self.out_proj = nn.Linear(self.value_dim, d, bias=False)

    def __call__(self, x, mask, cache) -> mx.array:
        B, S, _ = x.shape
        mixed_qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        conv_state = (
            cache[0]
            if (cache is not None and cache[0] is not None)
            else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
        )
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                # A right padded batch ends each row at its own length.
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        # knurlogic vendored edit 9: conv + silu + split + q/k norm, compiled
        # (edits 1, 8 and 14 inside _gdn_pre_plain)
        q, k, v = _gdn_pre(conv_input, self.conv1d.weight, self.n_k, self.dk,
                           self.n_v, self.dv)

        state = cache[1] if cache is not None else None
        out, state = gated_delta(  # knurlogic vendored edit 8
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            mask,
            use_kernel=not self.training,
        )
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        out = out.astype(v.dtype)  # knurlogic vendored edit 14 (float32 q/k)
        # knurlogic vendored edit 9
        return self.out_proj(_gdn_norm(self.norm, out, z).reshape(B, S, -1))


# ------------------------------------------------------------------------- MoE


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
        )
        self.shared_expert = MLP(args.hidden_size, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(args.hidden_size, 1, bias=False)
        self.switch_mlp.activation = _SwiGLU()  # knurlogic vendored edit 8

    def __call__(self, x: mx.array) -> mx.array:
        # knurlogic vendored edit 8: the reference router's order
        # (Qwen4ExpTextTopKRouter): logits in x's dtype, softmax over every
        # expert in float32, top-k, renormalized (edit 3: when
        # norm_topk_prob) in float32, then rounded to the logits' dtype.
        # The taken file took float32 logits of a float32 copy of x. (The
        # softmax over the top-k logits is the renormalized top-k.)
        logits = self.gate(x)
        lf = logits.astype(mx.float32)
        # knurlogic vendored edit 11: no gradient through the expert indices
        idx = mx.stop_gradient(
            mx.argpartition(-lf, self.top_k - 1, axis=-1)[..., : self.top_k])
        if self.norm_topk_prob:
            w = mx.softmax(mx.take_along_axis(lf, idx, axis=-1), axis=-1, precise=True)
        else:
            # knurlogic vendored edit 3: the reference's un-renormalized top-k
            # probabilities (softmax over every expert)
            w = mx.take_along_axis(mx.softmax(lf, axis=-1, precise=True), idx, axis=-1)
        w = w.astype(logits.dtype)
        out = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2)
        return out + _sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(_silu(self.gate_proj(x)) * self.up_proj(x))


# ------------------------------------------------------ hyper-connections (residual)


class GatedResidual(nn.Module):
    def __init__(self, args: TextArgs, use_combine: bool = True):
        super().__init__()
        self.hc = args.hc_count
        self.d = args.hidden_size
        hc_dim = self.hc * self.d
        self.hc_norm = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_dim, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, hc_dim, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_dim, self.hc, bias=False) if use_combine else None
        )

    def __call__(self, hyper: mx.array):
        normed = self.hc_norm(hyper)
        w = _silu(self.input_mix_weight_down(normed) / self.hc)
        w = _sigmoid(self.input_mix_weight_up(w))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        mixed = w * normed.reshape(*normed.shape[:-1], self.hc, self.d)
        # knurlogic vendored edit 14: the stream mean accumulates in float32
        # and rounds once, as torch's bf16 mean does
        mixed = mixed.astype(mx.float32).mean(axis=-2).astype(normed.dtype)
        if self.block_inject_weight is None:
            return mixed
        inject = 2 * _sigmoid(self.block_inject_weight(normed) / self.hc)
        return mixed, hyper, inject


# -------------------------------------------------------------- n-gram / PLE


_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1, _M2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


class NGramEmbedding(nn.Module):
    """N-gram hash table, sharded into `split_ngram_parts` pieces.

    ~51B parameters: a dense lookup is never performed. Indices are sorted by shard
    on the host side, as in the llama.cpp implementation.
    """

    def __init__(self, args: TextArgs, embed_dim: int, ple_layer_index: int = 0):
        super().__init__()
        self.ngram_size = args.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = (
            args.eos_token_id[0]
            if isinstance(args.eos_token_id, list)
            else args.eos_token_id
        )
        head_dim = embed_dim // self.ngram_heads

        sizes, offsets, total = [], [], 0
        for h in range(self.ngram_heads):
            g = ple_layer_index * self.ngram_heads + h
            s = _nth_prime_after(args.ngram_vocab_size_base - 1, g + 1)
            sizes.append(s)
            offsets.append(total)
            total += s
        self.head_vocab_sizes = sizes

        div = args.make_ngram_vocab_size_divisible_by
        padded = math.ceil(total / div) * div
        self.n_shards = args.split_ngram_parts
        self.rows_per_shard = math.ceil(padded / self.n_shards)
        self.ngram_embedding = _ShardedEmbedding(
            self.n_shards, self.rows_per_shard, head_dim
        )

        # buffers taken as-is from the checkpoint
        mults = []
        max_long = (1 << 63) - 1
        half = max(1, (max_long // max(args.vocab_size, 1)) // 2)
        base_seed = args.seed + _PRIME_1 * ple_layer_index
        for i in range(self.ngram_size):
            mults.append(
                2 * (_splitmix64((base_seed + _GAMMA * (i + 1)) & _MASK64) % half) + 1
            )
        # Public attributes: only there to absorb the checkpoint tensors. They live
        # in parameters(), so an astype(float16) would destroy them; the values
        # actually used live in the `_`-prefixed copies, outside parameters() and
        # rebuilt identically from the config.
        self.layer_multipliers = mx.array(mults, dtype=mx.int64)
        self.ngram_heads_vocab_sizes = mx.array(sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(offsets, dtype=mx.int64)
        self._mults = mx.array(mults, dtype=mx.int64)
        self._sizes = mx.array(sizes, dtype=mx.int64)
        self._offsets = mx.array(offsets, dtype=mx.int64)

    def _shift_right(self, ids: mx.array, shift: int) -> mx.array:
        """Shift right by `shift`, without crossing an EOS boundary."""
        if shift == 0:
            return ids
        B, T = ids.shape
        pos = mx.arange(T)
        eos_pos = mx.where(ids == self.eos_token_id, pos, -1)
        prev_incl = mx.cummax(eos_pos, axis=1)
        prev = mx.concatenate(
            [mx.full((B, 1), -1, dtype=prev_incl.dtype), prev_incl[:, :-1]], axis=1
        )
        in_segment = pos[None] - (prev + 1)
        src = pos - shift
        gathered = mx.take_along_axis(
            ids, mx.broadcast_to(mx.maximum(src, 0)[None], (B, T)), axis=1
        )
        ok = (in_segment >= shift) & (src[None] >= 0)
        return mx.where(ok, gathered, self.eos_token_id)

    def __call__(self, ids: mx.array, prev_context: mx.array) -> mx.array:
        n_new = ids.shape[1]
        history = mx.concatenate([prev_context, ids], axis=1).astype(mx.int64)
        shifted = [self._shift_right(history, s) for s in range(self.ngram_size)]

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            lo = (ngram - 2) * self.heads_per_ngram
            hi = lo + self.heads_per_ngram
            mixed = shifted[0] * self._mults[0]
            for p in range(1, ngram):
                mixed = mx.bitwise_xor(mixed, shifted[p] * self._mults[p])
            gid = mixed[..., None] % self._sizes[lo:hi].reshape(1, 1, -1)
            blocks.append(gid + self._offsets[lo:hi].reshape(1, 1, -1))

        gid = mx.concatenate(blocks, axis=-1)[:, -n_new:]
        return self.ngram_embedding(gid).reshape(*gid.shape[:2], -1)


class _ShardedEmbedding(nn.Module):
    """N embedding tables concatenated logically, addressed by global index."""

    def __init__(self, n_shards: int, rows: int, dim: int):
        super().__init__()
        self.n_shards = n_shards
        self.rows = rows
        self.dim = dim
        for i in range(n_shards):
            setattr(self, f"shard_{i}", nn.Embedding(rows, dim))

    def __call__(self, gid: mx.array) -> mx.array:
        flat = gid.reshape(-1)
        shard_of = flat // self.rows
        row_of = flat % self.rows

        # which shards are actually touched: decided host-side, as llama.cpp does
        host = np.array(shard_of, copy=False)
        # knurlogic vendored edit 15: each shard's rows looked up in shard
        # order, then put back in place by ONE gather -- not scattered
        # (put_along_axis) into a zeros buffer. A tensor split sums that
        # buffer across the ranks, and under MLX_METAL_FAST_SYNCH (every
        # cluster rank) the scattered one summed differently run to run
        # (PROVENANCE.md, edit 15). Bit for bit the same rows.
        order = np.argsort(host, kind="stable")
        touched, starts = np.unique(host[order], return_index=True)
        ends = [*starts[1:].tolist(), order.size]
        parts = []
        for s, a, b in zip(touched.tolist(), starts.tolist(), ends):
            sel = mx.array(order[a:b])
            emb = getattr(self, f"shard_{s}")(mx.take(row_of, sel))
            parts.append(emb.astype(mx.float32))
        out = mx.take(mx.concatenate(parts), mx.array(np.argsort(order)), axis=0)
        return out.reshape(*gid.shape, self.dim)


class PLELayer(nn.Module):
    def __init__(self, args: TextArgs, ple_layer_index: int):
        super().__init__()
        self.d = args.hidden_size
        self.hc = args.hc_count
        hc_dim = self.d * self.hc
        self.ple_embedding = NGramEmbedding(args, args.ple_embed_dim, ple_layer_index)
        k = args.ple_conv_kernel_size
        self.dilation = args.ngram_size
        self.short_conv_state_len = (k - 1) * self.dilation
        self.key_proj = nn.Linear(args.ple_embed_dim, hc_dim, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, self.d, bias=False)
        self.norm_key = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.norm_query = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.norm_conv = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_dim,
            hc_dim,
            kernel_size=k,
            groups=hc_dim,
            dilation=self.dilation,
            bias=False,
        )

    def _short_conv(self, x: mx.array, cache) -> mx.array:
        S = x.shape[1]
        n = self.short_conv_state_len
        state = (
            cache[2]
            if (cache is not None and cache[2] is not None)
            else mx.zeros((x.shape[0], n, x.shape[-1]), dtype=x.dtype)
        )
        full = mx.concatenate([state, x], axis=1)
        if cache is not None:
            if cache.lengths is not None:
                # A right padded batch ends each row at its own length.
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n))[..., None]
                cache[2] = mx.take_along_axis(full, positions, axis=1)
            else:
                cache[2] = mx.contiguous(full[:, -n:, :])
        return _silu(self.conv1d(full[:, -(n + S) :, :]))

    def __call__(
        self, hidden: mx.array, ids: mx.array, prev_ctx: mx.array, cache
    ) -> mx.array:
        emb = self.ple_embedding(ids, prev_ctx).astype(hidden.dtype)
        key = self.norm_key(self.key_proj(emb))
        key = key.reshape(*key.shape[:-1], self.hc, self.d)
        value = self.value_proj(emb)
        query = self.norm_query(hidden)
        query = query.reshape(*query.shape[:-1], self.hc, self.d)

        # knurlogic vendored edit 14: the sum accumulates in float32 and
        # rounds once, as torch's bf16 sum does
        gate = (key * query).astype(mx.float32).sum(axis=-1, keepdims=True)
        gate = gate.astype(key.dtype) / math.sqrt(self.d)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = _sigmoid(gate) * value[..., None, :]
        gated = gated.reshape(*gated.shape[:-2], -1)
        return gated + self._short_conv(self.norm_conv(gated), cache)


# ------------------------------------------------------------------- decoder / model


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__()
        self.layer_type = args.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp = SparseMoeBlock(args)
        ple_idx = (
            args.ple_layer_ids.index(layer_idx + 1)
            if (layer_idx + 1) in args.ple_layer_ids
            else None
        )
        self.ple = PLELayer(args, ple_idx) if ple_idx is not None else None
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)

    def __call__(
        self, h, rope, mask, conv_mask, cache, idx_cache, ids, prev_ctx,
        positions=None,
    ):
        if self.ple is not None:
            h = h + self.ple(h, ids, prev_ctx, cache)

        x, hyper, inject = self.attn_hyper_connection(h)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, conv_mask, cache)
        elif positions is None:
            x = self.self_attn(x, rope, mask, cache, idx_cache)
        else:
            x = self.self_attn(x, rope, mask, cache, idx_cache, positions)
        h = hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)

        x, hyper, inject = self.mlp_hyper_connection(h)
        x = self.mlp(x)
        return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


class Qwen4ExpModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.hc = args.hc_count
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        # no final `norm` in this model: this mixer carries it
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        rotary_dim = int(args.head_dim * args.partial_rotary_factor)
        section = (args.rope_parameters or {}).get("mrope_section", [11, 11, 10])
        self.rope = RotaryEmbedding(rotary_dim, args.rope_theta, section,
                                    rope_scaling_of(args.rope_parameters))
        self.ple_layers = [
            i for i in range(args.num_hidden_layers) if (i + 1) in args.ple_layer_ids
        ]

    def __call__(
        self, ids: mx.array, cache=None, input_embeddings=None,
        position_ids=None, rope_delta=None,
    ):
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)

        full_idx = [
            i for i, l in enumerate(self.layers) if l.layer_type == "full_attention"
        ]
        # knurlogic vision P1 (see qwen3_5.py's MRoPE note): position_ids
        # [3, B, S] -> (B, S, 3) explicit MRoPE positions; rope_delta [B] | int
        # -> 1-D positions offset + arange + delta. Neither: None below, and
        # every layer runs the vendored path.
        positions = None
        if position_ids is not None:
            positions = position_ids.transpose(1, 2, 0)
        elif rope_delta is not None:
            c0 = cache[full_idx[0]] if full_idx else None
            off = c0.offset if c0 is not None else 0
            d = rope_delta if isinstance(rope_delta, mx.array) else mx.array(
                [rope_delta])
            positions = _positions(off, h.shape[1]) + d.reshape(-1, 1)
        lin_idx = [
            i for i, l in enumerate(self.layers) if l.layer_type == "linear_attention"
        ]
        mask = create_attention_mask(h, cache[full_idx[0]] if full_idx else None)
        # The deltanet reads the tokens in order, so it needs the padded ones
        # zeroed out. Its cache holds the padding, one value per row.
        conv_mask = create_ssm_mask(h, cache[lin_idx[0]]) if lin_idx else None

        prev_ctx = None
        # The n-gram hash reads `ids` in order, so it holds for the right padded
        # prompt of a batch, but not for one that is already left padded.
        if self.ple_layers:
            ctx_len = self.args.ngram_size - 1
            eos = self.args.eos_token_id
            eos = eos[0] if isinstance(eos, list) else eos
            pc = cache[self.ple_layers[0]]
            prev = pc[3] if pc is not None else None
            prev_ctx = (
                prev
                if prev is not None
                else mx.full((ids.shape[0], ctx_len), eos, ids.dtype)
            )
            if pc is not None:
                history = mx.concatenate([prev_ctx, ids], axis=1)
                if pc.lengths is not None:
                    ends = mx.clip(pc.lengths, 0, ids.shape[1])
                    pc[3] = mx.take_along_axis(
                        history, ends[:, None] + mx.arange(ctx_len), axis=1
                    )
                else:
                    pc[3] = history[:, -ctx_len:]

        h = mx.tile(h, (1, 1, self.hc))
        for layer, c in zip(self.layers, cache):
            idx_c = c.indexer if (c is not None and hasattr(c, "indexer")) else None
            if positions is None:
                h = layer(h, self.rope, mask, conv_mask, c, idx_c, ids, prev_ctx)
            else:
                h = layer(
                    h, self.rope, mask, conv_mask, c, idx_c, ids, prev_ctx, positions
                )
        return self.hyper_connection_mixer(h)


class _IndexerCache(_BaseCache):
    """Holds the indexer raw keys (one per token, not pooled).

    `pos` (knurlogic vision P1): (B, T, 3) rope positions beside the keys,
    None until the row first sees a vision position -- the block rope of a
    row with an image in its key reads them (QSAIndexer). A text-only row
    never grows one, so its state is exactly the vendored one."""

    def __init__(self):
        self.keys = None
        self.pos = None

    def update(self, k: mx.array, pos: Optional[mx.array] = None, pad=None):
        if pos is None:
            self.keys = (
                k if self.keys is None else mx.concatenate([self.keys, k], axis=1)
            )
            return self.keys
        if self.pos is None and self.keys is not None:
            # a text-only prefix, cached before any vision position
            self.pos = _default_pos(self.keys.shape[0], self.keys.shape[1], pad)
        self.keys = k if self.keys is None else mx.concatenate([self.keys, k], axis=1)
        self.pos = pos if self.pos is None else mx.concatenate([self.pos, pos], axis=1)
        return self.keys, self.pos

    def trim(self, size: int):
        if self.keys is not None:
            self.keys = self.keys[:, :size]
        if self.pos is not None:
            self.pos = self.pos[:, :size]

    @property
    def state(self):
        # `None` is not serializable, so an empty array stands for it.
        keys = mx.array([]) if self.keys is None else self.keys
        return keys if self.pos is None else (keys, self.pos)

    @state.setter
    def state(self, v):
        if isinstance(v, (tuple, list)):
            v, self.pos = v
        else:
            self.pos = None
        self.keys = v if v.size > 0 else None


class _AttnCache(KVCache):
    def __init__(self):
        super().__init__()
        self.indexer = _IndexerCache()

    def trim(self, n):
        # `KVCache.trim` only moves the offset, but the indexer keys are exact.
        n = super().trim(n)
        self.indexer.trim(self.offset)
        return n

    @property
    def state(self):
        return (*super().state, self.indexer.state)

    @state.setter
    def state(self, v):
        *kv, self.indexer.state = v
        KVCache.state.fset(self, tuple(kv))

    @classmethod
    def merge(cls, caches):
        return _BatchAttnCache.merge(caches)


class _BatchAttnCache(BatchKVCache):
    """Batched `_AttnCache`. The indexer keys follow the KV padding exactly,
    and so do the indexer positions (knurlogic vision P1) when any row has
    them: every column operation below is applied to both, and a row
    without positions gets its text positions (_default_pos) when it meets
    one that has them.

    Credit: mirrors BatchQSAKVCache from Blaizzy/mlx-vlm#2028 (MIT).
    """

    def __init__(self, left_padding):
        super().__init__(left_padding)
        self.indexer = _IndexerCache()

    def finalize(self):
        # The base class rolls a right padded prefill into left padding. The
        # indexer keys share those columns, so they take the same roll.
        padding = self._right_padding
        super().finalize()
        if padding is not None and self.indexer.keys is not None:
            self.indexer.keys = dynamic_roll(self.indexer.keys, padding, axis=1)
        if padding is not None and self.indexer.pos is not None:
            self.indexer.pos = dynamic_roll(self.indexer.pos, padding, axis=1)

    def trim(self, n):
        n = super().trim(n)
        self.indexer.trim(self._idx)
        return n

    def filter(self, batch_indices):
        min_pad = self.left_padding[batch_indices].min().item()
        super().filter(batch_indices)
        if self.indexer.keys is not None:
            keys = self.indexer.keys[batch_indices]
            self.indexer.keys = keys[:, min_pad:] if min_pad else keys
        if self.indexer.pos is not None:
            pos = self.indexer.pos[batch_indices]
            self.indexer.pos = pos[:, min_pad:] if min_pad else pos

    def extend(self, other):
        keys, other_keys = self.indexer.keys, other.indexer.keys
        pos, other_pos = self.indexer.pos, other.indexer.pos
        if pos is not None or other_pos is not None:
            if pos is None and keys is not None:
                pos = _default_pos(keys.shape[0], keys.shape[1], self.left_padding)
            if other_pos is None and other_keys is not None:
                other_pos = _default_pos(
                    other_keys.shape[0], other_keys.shape[1], other.left_padding
                )
        idx, other_idx = self._idx, other._idx
        super().extend(other)
        if keys is None and other_keys is None:
            return
        sample = keys if keys is not None else other_keys
        target = max(idx, other_idx)
        rows = self.offset.shape[0] - other.offset.shape[0]

        # Right-justify both sides on the shared index, like `BatchKVCache`.
        def pad(k, n_rows, used):
            if k is None:
                k = mx.zeros((n_rows, 0, sample.shape[-1]), dtype=sample.dtype)
            return mx.pad(k[:, :used], [(0, 0), (target - used, 0), (0, 0)])

        self.indexer.keys = mx.concatenate(
            [pad(keys, rows, idx), pad(other_keys, other.offset.shape[0], other_idx)],
            axis=0,
        )
        if pos is None and other_pos is None:
            return

        def pad_pos(p, n_rows, used):
            if p is None:
                p = mx.zeros((n_rows, 0, 3), dtype=mx.int32)
            return mx.pad(p[:, :used], [(0, 0), (target - used, 0), (0, 0)])

        self.indexer.pos = mx.concatenate(
            [pad_pos(pos, rows, idx), pad_pos(other_pos, other.offset.shape[0], other_idx)],
            axis=0,
        )

    def extract(self, idx):
        cache = _AttnCache()
        pad = self.left_padding[idx].item()
        if self.keys is not None:
            cache.keys = mx.contiguous(self.keys[idx : idx + 1, :, pad : self._idx])
            cache.values = mx.contiguous(self.values[idx : idx + 1, :, pad : self._idx])
            cache.offset = cache.keys.shape[2]
        if self.indexer.keys is not None:
            cache.indexer.keys = mx.contiguous(
                self.indexer.keys[idx : idx + 1, pad : self._idx]
            )
        if self.indexer.pos is not None:
            cache.indexer.pos = mx.contiguous(
                self.indexer.pos[idx : idx + 1, pad : self._idx]
            )
        return cache

    @classmethod
    def merge(cls, caches):
        # `BatchKVCache.merge` names its own class on the all-empty path, which
        # drops the indexer.
        if max(c.size() for c in caches) == 0:
            return cls([0] * len(caches))
        out = super().merge(caches)
        rows = [c.indexer.keys for c in caches]
        sample = next((k for k in rows if k is not None), None)
        if sample is None:
            return out
        out.indexer.keys = mx.concatenate(
            [
                (
                    mx.zeros((1, out._idx, sample.shape[-1]), dtype=sample.dtype)
                    if k is None
                    else mx.pad(
                        k[:, : c.offset],
                        [(0, 0), (out._idx - c.offset, 0), (0, 0)],
                    )
                )
                for k, c in zip(rows, caches)
            ],
            axis=0,
        )
        if all(c.indexer.pos is None for c in caches):
            return out
        out.indexer.pos = mx.concatenate(
            [
                mx.pad(
                    (
                        c.indexer.pos[:, : c.offset]
                        if c.indexer.pos is not None
                        else _default_pos(1, c.offset)
                    ),
                    [(0, 0), (out._idx - c.offset, 0), (0, 0)],
                )
                for c in caches
            ],
            axis=0,
        )
        return out

    @property
    def state(self):
        return (*super().state, self.indexer.state)

    @state.setter
    def state(self, v):
        *kv, self.indexer.state = v
        BatchKVCache.state.fset(self, tuple(kv))


class _LayerCache(ArraysCache):
    """`ArraysCache` whose slots can stay unused on every row.

    The PLE slots are only filled by the PLE layers, and `ArraysCache` raises
    `StopIteration` on a slot that is `None` everywhere.
    """

    @classmethod
    def merge(cls, caches):
        n_state = len(caches[0].cache)
        B = len(caches)
        cache = cls(n_state)
        if all(c.empty() for c in caches):
            cache.left_padding = mx.array([0] * B)
            return cache
        for e in range(n_state):
            c_init = next((c[e] for c in caches if c[e] is not None), None)
            if c_init is None:
                continue
            shape = list(c_init.shape)
            shape[0] = B
            cache[e] = mx.zeros(shape, c_init.dtype)
            for i in range(B):
                if caches[i][e] is not None:
                    cache[e][i : i + 1] = caches[i][e]
        return cache

    def extract(self, idx):
        cache = _LayerCache(len(self.cache))
        cache.cache = [None if c is None else c[idx : idx + 1] for c in self.cache]
        return cache

    def prepare(self, lengths=None, **kwargs):
        # An empty merge leaves a zero `left_padding`, which shadows `lengths`
        # in `make_mask` and lets the right padding into the deltanet.
        self.left_padding = None
        super().prepare(lengths=lengths, **kwargs)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args.text)
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )

    def __call__(
        self, inputs: mx.array, cache=None, input_embeddings=None,
        position_ids=None, rope_delta=None,
    ):
        """position_ids [3, B, L] and rope_delta ([B] array or int): the
        vision path's MRoPE inputs (Qwen4ExpModel); a text call passes
        neither. position_ids wins when both are given."""
        if position_ids is None and rope_delta is None:
            out = self.model(inputs, cache, input_embeddings)
        else:
            out = self.model(inputs, cache, input_embeddings, position_ids, rope_delta)
        if self.args.text.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        caches = []
        for i, t in enumerate(self.args.text.layer_types):
            if t == "full_attention":
                caches.append(_AttnCache())
            else:
                # 0: deltanet conv, 1: ssm state, 2: PLE conv, 3: n-gram context
                caches.append(_LayerCache(4))
        return caches

    def sanitize(self, weights):
        out = {}
        for k, v in weights.items():
            # Multi-token-prediction head and vision tower: not implemented by this
            # text-only port, and absent from the module tree -> drop them.
            if k.startswith(("mtp.", "model.mtp.")):
                continue
            if k.startswith(("model.visual.", "visual.", "vision_tower.")):
                continue

            # Prefix. The official checkpoint nests the text model under
            # `model.language_model.` while already-converted MLX checkpoints use
            # the flat `language_model.` form; both must land on `model.`.
            # `lm_head.weight` sits at the top level upstream and is left alone.
            if k.startswith("model.language_model."):
                k = "model." + k[len("model.language_model.") :]
            elif k.startswith("language_model."):
                k = k[len("language_model.") :]

            # Experts. Upstream stacks them as `experts.gate_up_proj`
            # (E, 2 * moe_intermediate, hidden) and `experts.down_proj`
            # (E, hidden, moe_intermediate), i.e. already the (E, out, in) layout
            # SwitchGLU wants. The reference splits the *output* of the fused
            # projection with chunk(2, dim=-1), so gate is the first half of
            # axis -2 of the weight and up the second.
            if k.endswith("mlp.experts.gate_up_proj"):
                base = k[: -len("experts.gate_up_proj")]
                mid = v.shape[-2] // 2
                out[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
                out[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
                continue
            if k.endswith("mlp.experts.down_proj"):
                base = k[: -len("experts.down_proj")]
                out[base + "switch_mlp.down_proj.weight"] = v
                continue

            # (C, 1, K) torch -> (C, K, 1) mlx. Idempotent: an already converted
            # weight has shape[1] == kernel_size != 1.
            if k.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
                v = v.transpose(0, 2, 1)

            # knurlogic vendored edit 4: the checkpoint's own int64 n-gram
            # multipliers are the ones used; the seed rebuild is only the
            # fallback for a checkpoint without them (or with them cast).
            if k.endswith("ple_embedding.layer_multipliers") and v.dtype == mx.int64:
                mod = self
                for part in k.split(".")[:-1]:
                    mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
                mod._mults = v

            out[k] = v
        return out

    @property
    def quant_predicate(self):
        def fn(path, module):
            # only the MoE router stays in full precision (norms and conv1d are
            # never quantized anyway)
            return not path.endswith("mlp.gate")

        return fn
