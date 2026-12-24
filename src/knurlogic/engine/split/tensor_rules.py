"""The tensor split's rules: which arrays of a qwen3_5 / qwen4_exp /
deepseek_v4 layer are cut, on which axis, in which segments -- one table
that engine/split/tensor.py
`shard` applies to loaded arrays and tuning/resolve checks against the
safetensors headers before anything loads, so the refusal and the loader
cannot disagree. No mlx here: the picker asks this of ~80 models.

A rule also names the parameter layouts it knows. A module holding any
other parameter is UNVERIFIED, not refused: the header arithmetic still
applies to it, and a launch runs that one module whole and split
(engine/split/viability.py) before the ring starts. VQ SKIPZERO is the
case that made this: `sz_codes` packs the live rows of every expert into
one [NLIVE, W] list, which a row cut does not respect.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import NamedTuple

A2S, S2A, ROWS = "all-to-sharded", "sharded-to-all", "rows"
#: a table stored in parts (`shard_0` .. `shard_{P-1}`): each rank keeps a
#: contiguous P/n of the parts whole and reads the others' rows as zeros;
#: the table's output is summed across the ranks (exact: one rank's rows
#: are non-zero). No axis of a part is cut, so any layout in it holds.
PARTS = "parts"

#: the parameter layouts the split knows: bf16 (weight, bias), mlx affine
#: quant (weight, scales, biases), VQ (codes, vq_scales, codebook -- the
#: codebook is replicated)
LAYOUTS = frozenset({"weight", "bias", "scales", "biases",
                     "codes", "vq_scales", "codebook", "row_table"})
#: kept whole on every rank: the VQ codebook (a lookup table the codes
#: index) and a SKIPZERO row table (rows stay whole under an input cut)
_WHOLE = ("codebook", "row_table")

#: a SKIPZERO module on disk -> the loaded module's names (the bundled
#: runtime's skipzero_weights); the mask and shape become its row_table
_SZ = {"sz_codes": "codes", "sz_scales": "vq_scales",
       "sz_rowmask": "row_table", "sz_shape": "row_table"}
_SZ_SPLIT = re.compile(r"^SKIPZERO_SHARD\s*=\s*1\b", re.M)


class Rule(NamedTuple):
    #: A2S: output axis; S2A: input axis; ROWS: axis 0; PARTS: whole parts
    kind: str
    #: "qkv": cut at [key_dim, 2 * key_dim] first (q, k, v each split);
    #: an int k: k equal parts
    segments: str | int = 1
    #: fewer KV heads than ranks: each rank gets a copy of its head
    repeat_kv: bool = False


#: module path under a decoder layer -> its rule. A path not here (norms,
#: the router `mlp.gate`, `shared_expert_gate`) is replicated whole.
RULES = {
    "linear_attn.conv1d": Rule(ROWS, "qkv"),
    "linear_attn.in_proj_qkv": Rule(A2S, "qkv"),
    "linear_attn.in_proj_z": Rule(A2S),
    "linear_attn.in_proj_b": Rule(A2S),
    "linear_attn.in_proj_a": Rule(A2S),
    "linear_attn.dt_bias": Rule(ROWS),          # bare arrays, not modules
    "linear_attn.A_log": Rule(ROWS),
    "linear_attn.out_proj": Rule(S2A),
    "self_attn.q_proj": Rule(A2S),
    "self_attn.k_proj": Rule(A2S, repeat_kv=True),
    "self_attn.v_proj": Rule(A2S, repeat_kv=True),
    "self_attn.o_proj": Rule(S2A),
    "mlp.shared_expert.gate_proj": Rule(A2S),
    "mlp.shared_expert.up_proj": Rule(A2S),
    "mlp.shared_expert.down_proj": Rule(S2A),
    "mlp.switch_mlp.gate_proj": Rule(A2S),
    "mlp.switch_mlp.up_proj": Rule(A2S),
    "mlp.switch_mlp.down_proj": Rule(S2A),
    "mlp.gate_proj": Rule(A2S),
    "mlp.up_proj": Rule(A2S),
    "mlp.down_proj": Rule(S2A),
    # qwen4_exp's n-gram table (layer 1 of Flash-Next, 128 parts, 9-54 GiB
    # by build): too big to hold whole on every rank, and its quantization
    # groups / VQ rows run along the 160-wide axis, which no cut respects
    "ple.ple_embedding.ngram_embedding": Rule(PARTS),
    # deepseek_v4 (DeepSeek-V4-Flash): the attention heads are cut --
    # wq_b's output, the per-head sink, wo_a's output (its o_groups each
    # read n_heads / o_groups whole heads, so a rank keeps whole groups:
    # tuning/resolve refuses o_groups that do not divide) and wo_b's input.
    # wqkv_a (the low-rank q and the ONE kv head every query head shares),
    # the norms, the compressor and the indexer run whole on every rank.
    "attn.wq_b": Rule(A2S),
    "attn.attn_sink": Rule(ROWS),               # a bare array
    "attn.wo_a": Rule(A2S),
    "attn.wo_b": Rule(S2A),
    # its routed experts and shared expert by intermediate size; the router
    # (ffn.gate, the hash layers' tid2eid too) is replicated
    "ffn.switch_mlp.gate_proj": Rule(A2S),
    "ffn.switch_mlp.up_proj": Rule(A2S),
    "ffn.switch_mlp.down_proj": Rule(S2A),
    "ffn.shared_experts.gate_proj": Rule(A2S),
    "ffn.shared_experts.up_proj": Rule(A2S),
    "ffn.shared_experts.down_proj": Rule(S2A),
}

#: Hugging Face spellings the qwen3_5_moe sanitize renames before shard
#: sees them (engine/families/qwen/architecture/qwen3_5_moe.py): the fused
#: [E, 2I, H] gate_up_proj is cut in half on its output axis into gate and
#: up, so its rule is gate_proj's in two segments.
_HF = {
    "mlp.experts.gate_up_proj": ("mlp.switch_mlp.gate_proj", "weight", 2),
    "mlp.experts.down_proj": ("mlp.switch_mlp.down_proj", "weight", None),
}
_HF_EXPERT = re.compile(r"mlp\.experts\.\d+\.(gate|up|down)_proj\.(\w+)$")
#: an array of one part of a PARTS table: (table path, part, leaf)
_PART = re.compile(r"^(.+)\.shard_(\d+)\.(\w+)$")
#: a decoder layer of the trunk (not mtp.layers, not the tower's blocks)
_LAYER = re.compile(r"^(?:model\.|language_model\.)*layers\.(\d+)\.(.+)$")


def owner(part: int, parts: int, n: int) -> int:
    """The rank holding part `part` of a PARTS table of `parts`."""
    return part * n // parts


def predicate(kind: str) -> Callable:
    """The split axis for a parameter of a layer split `kind`
    ("all-to-sharded": output axis; "sharded-to-all": input axis; "rows":
    axis 0), or None to keep it whole. A path ending in `codebook` is
    ALWAYS None. `w` needs only `.ndim`."""
    if kind not in (A2S, S2A, ROWS):
        raise ValueError(kind)

    def pred(path: str, w):
        if path.endswith(_WHOLE):
            return None
        if kind == ROWS:
            return 0
        if kind == A2S:
            return -1 if path.endswith("bias") else max(w.ndim - 2, 0)
        return None if path.endswith("bias") else -1
    return pred


def segment_points(rule: Rule, key_dim: int):
    """`segments` for split_params: an int, or the cut points."""
    return [key_dim, 2 * key_dim] if rule.segments == "qkv" else rule.segments


def unknown(leaves) -> list:
    """The parameters a rule has no layout for, sorted."""
    return sorted(k for k in leaves if k and k not in LAYOUTS)


def module_refusal(path: str, rule: Rule, leaves) -> str | None:
    """Why the module at `path` holding these parameters cannot be cut by
    `rule` whatever its numbers, or None."""
    if rule.kind == S2A and "bias" in leaves:
        # a split input axis gives each rank a partial sum; a bias added on
        # every rank would be summed N times
        return f"{path} has a bias: a sharded-to-all split of it is not built"
    return None


def locate(name: str):
    """A safetensors name -> (layer, rule path, leaf, extra segments) when
    it is under a rule, else None (replicated). `leaf` is None for a bare
    array (dt_bias, A_log); "shard_<i>.<leaf>" under a PARTS table."""
    m = _LAYER.match(name)
    if not m:
        return None
    layer, tail = int(m.group(1)), m.group(2)
    if tail in _HF:
        path, leaf, seg = _HF[tail]
        return layer, path, leaf, seg
    e = _HF_EXPERT.match(tail)
    if e:
        return layer, f"mlp.switch_mlp.{e.group(1)}_proj", e.group(2), None
    if tail in RULES:
        return layer, tail, None, None
    p = _PART.match(tail)
    if p and p.group(1) in RULES and RULES[p.group(1)].kind == PARTS:
        return layer, p.group(1), f"shard_{p.group(2)}.{p.group(3)}", None
    path, _, leaf = tail.rpartition(".")
    if path in RULES:
        return layer, path, leaf, None
    return None


def sharded(name: str) -> bool:
    """Is this weight split across ranks under tensor?"""
    at = locate(name)
    if at is None:
        return False
    _, path, leaf, _ = at
    if RULES[path].kind == PARTS:
        return True
    return predicate(RULES[path].kind)(leaf or path, _Nd(2)) is not None


class _Nd(NamedTuple):
    ndim: int


def modules_of(shapes: dict) -> dict:
    """{safetensors name: shape} -> {(layer, rule path): {leaf: (name,
    shape, extra segments)}} for every array under a rule."""
    out: dict = {}
    for name, shape in shapes.items():
        at = locate(name)
        if at is not None:
            layer, path, leaf, seg = at
            out.setdefault((layer, path), {})[leaf] = (name, list(shape), seg)
    return out


def skipzero_split(path) -> bool:
    """The artifact's bundled runtime splits its own SKIPZERO gate/up rows
    per rank (vqlab's skipzero_shard: model.py declares SKIPZERO_SHARD = 1
    and takes {"vq_skipzero": {..., "shard": {"rank", "n"}}} at load)."""
    from pathlib import Path
    try:
        return bool(_SZ_SPLIT.search((Path(path) / "model.py").read_text()))
    except OSError:
        return False


def _runtime_view(mods: dict, sz_split: bool) -> dict:
    """modules_of as the split meets them after a load whose runtime splits
    SKIPZERO itself: its gate/up arrive already per rank (not cut here);
    down_proj's compact codes/scales are cut on the input axis like any VQ
    module, its row table kept whole."""
    if not sz_split:
        return mods
    out = {}
    for key, leaves in mods.items():
        if not any(k in _SZ for k in leaves):
            out[key] = leaves
        elif RULES[key[1]].kind == S2A:
            out[key] = {_SZ.get(k, k): v for k, v in leaves.items()}
    return out


def unverified(shapes: dict, sz_split: bool = False) -> dict:
    """{(rule path, unknown leaves): first layer} -- one module per
    distinct layout no rule knows, for the launch to run. A PARTS table
    has none: its parts are never cut."""
    out: dict = {}
    for (layer, path), leaves in sorted(
            _runtime_view(modules_of(shapes), sz_split).items()):
        if RULES[path].kind == PARTS:
            continue
        u = tuple(unknown(leaves))
        if u and (path, u) not in out:
            out[(path, u)] = layer
    return out


def refusals(shapes: dict, n: int, key_dim: int, kv_heads: int,
             sz_split: bool = False) -> list:
    """{safetensors name: shape} -> why these arrays cannot be cut `n` ways
    by RULES, one line per (module, reason) with its numbers and how many
    layers repeat it; [] when they can. An unknown layout is not refused
    here (see `unverified`), but its arrays must still divide."""
    seen: dict = {}

    def say(key, line):
        if key in seen:
            seen[key][1] += 1
        else:
            seen[key] = [line, 0]

    for (layer, path), leaves in sorted(
            _runtime_view(modules_of(shapes), sz_split).items()):
        rule = RULES[path]
        where = f"layers.{layer}.{path}"
        if rule.kind == PARTS:
            n_parts = len({k.split(".")[0] for k in leaves})
            if n_parts % n:
                say((path, "parts"), f"{where}: {n_parts} parts do not "
                    f"divide by {n}")
            continue
        why = module_refusal(where, rule, {k for k in leaves if k})
        if why:
            say((path, "bias"), why)
            continue
        pred = predicate(rule.kind)
        for leaf, (_, shape, seg) in sorted(leaves.items(),
                                               key=lambda kv: kv[0] or ""):
            axis = pred(leaf or path, _Nd(len(shape)))
            if axis is None or not shape:
                continue
            size = shape[axis]
            if rule.repeat_kv and 0 < kv_heads < n:
                size = size * (n // kv_heads)
            pts = segment_points(rule, key_dim) if seg is None else seg
            if isinstance(pts, int):
                parts = [size // pts] * pts if size % pts == 0 else [size]
            else:
                edges = [0, *pts, size]
                parts = [b - a for a, b in zip(edges, edges[1:])]
            bad = [p for p in parts if p % n]
            if bad or (isinstance(pts, int) and size % pts):
                what = f"{where}.{leaf}" if leaf else where
                seg_s = "" if len(parts) == 1 else f" (in segments {parts})"
                unit = "rows" if axis == 0 else f"on axis {axis}"
                say((path, leaf, "div"),
                    f"{what}: {shape[axis]} {unit}{seg_s} do not divide "
                    f"by {n}")
    out = []
    for line, more in seen.values():
        out.append(line + (f" (and {more} more layer{'s' * (more > 1)})"
                           if more else ""))
    return out


# ------------------------------------------------- the prompt cache's cut
#
# FOR THE PROMPT CACHE ONLY: nothing that splits weights reads this; the
# saved-prompt format does (engine/prompt_cache/layers.py, slices.py). It
# lives here because it must agree with RULES above.
#
# Under tensor every rank holds every layer but only its share of each
# layer's cache. The prompt cache saves that share per head range
# (engine/prompt_cache/slices.py; docs/design/prompt-cache-shards.md,
# "Which axis is heads"), so it must know, per family, which layer module
# makes which cache and on which axis RULES cut it. A family not here keeps
# the per-split format under tensor.

KV, DELTANET, GDP, WHOLE = "kv", "deltanet", "gdp", "whole"

#: family (model_type) -> {the layer module RULES cuts: its cache kind, or
#: {a part of that module: kind} where one name holds different mixers}.
#: deepseek_v4's `attn` keeps its one shared kv head, compressors and
#: indexers whole on every rank (see RULES): its cache is replicated.
#: mistral5 has no tensor split yet (docs/design/mistral5-split.md). Its
#: `attention` is a gated delta product or a sparse MQA, whose one KV head
#: and indexer keys (joined to K) every query head reads: replicated.
CACHE_LAYERS: dict[str, dict] = {
    "qwen3_5": {"linear_attn": DELTANET, "self_attn": KV},
    "qwen3_5_moe": {"linear_attn": DELTANET, "self_attn": KV},
    "qwen4_exp": {"linear_attn": DELTANET, "self_attn": KV},
    "qwen4_moe": {"linear_attn": DELTANET, "self_attn": KV},
    "deepseek_v4": {"attn": WHOLE},
    "mistral5": {"attention": {"qkv": GDP, "indexer": WHOLE}},
}

#: cache kind -> (what one unit of a head range is, ((field, axis,
#: widths), ...) for every array field it cuts). A field is an attribute,
#: then list indexes ("cache.0"); every array under it (a quantized K/V's
#: tuple) is cut on `axis`. `widths`: the slots one unit takes on that
#: axis, per segment (a fused field holds its segments one after the
#: other, each cut like a whole: linear_attn.conv1d's "qkv" rule). Every
#: other field of a cache is replicated, carried whole in each slice
#: (qwen4_exp's QSA indexer keys, its PLE conv and n-gram context slots).
CACHE_KINDS = {
    # K/V [B, kv heads, T, D] (each array of a quantized one too). Fewer
    # kv heads than ranks: a rank holds a copy of one head
    # (Rule.repeat_kv), written by the first rank holding it.
    KV: ("kv head", (("keys", 1, "1"), ("values", 1, "1"))),
    # gated deltanet: one key head and the v/k value heads that read it.
    # conv state [B, k-1, q | k | v channels]; recurrent state
    # [B, value heads, Dv, Dk].
    DELTANET: ("key head", (("cache.0", -1, "qkv"),
                            ("cache.1", 1, "v_per_k"))),
    # Mistral 5's gated delta product, r updates a token: conv window
    # [B, k-1, q | k | v channels], each head's r keys (and values) side by
    # side in its group; float32 state [B, heads, Dv, Dk].
    GDP: ("head", (("cache.0", -1, "qkv"), ("cache.1", 1, "1"))),
}

_KV_HEADS = ("num_key_value_heads", "n_kv_heads")
_K_HEADS = ("num_k_heads", "n_k")
_V_HEADS = ("num_v_heads", "n_v")
_K_DIM = ("head_k_dim", "dk")
_V_DIM = ("head_v_dim", "dv")


def _attr(m, names) -> int:
    for k in names:
        v = getattr(m, k, None)
        if v is not None:
            return int(v)
    raise AttributeError(f"{type(m).__name__} has none of {names}")


def model_type_of(model) -> str | None:
    t = getattr(model, "model_type", None)
    if t is None:
        t = getattr(getattr(model, "args", None), "model_type", None)
    return t if isinstance(t, str) else None


def cache_cuts(model) -> list | None:
    """Per layer of a `model` whose layers are whole -- unsplit, or a
    pipeline stage -- in cache order: None for a replicated cache, else
    (kind, units, ((field, axis, widths), ...)) with the widths resolved
    from the layer's sizes. None for the whole model when its family is not
    in CACHE_LAYERS or a layer holds none of its modules."""
    spec = CACHE_LAYERS.get(model_type_of(model) or "")
    if spec is None:
        return None
    from knurlogic.engine.model.trunk import unwrap
    out: list[tuple | None] = []
    try:
        for layer in [unwrap(x) for x in model.layers]:
            mod = next((k for k in spec if k in layer), None)
            if mod is None:
                return None
            kind = spec[mod]
            if isinstance(kind, dict):
                kind = next(v for k, v in kind.items() if k in layer[mod])
            if kind == WHOLE:
                out.append(None)
                continue
            m = layer[mod]
            w: dict[str, tuple[int, ...]]
            if kind == KV:
                units, w = _attr(m, _KV_HEADS), {"1": (1,)}
            elif kind == GDP:
                units, w = m.h, {"qkv": (m.dk, m.r * m.dk, m.r * m.dv),
                                 "1": (1,)}
            else:
                hk, hv = _attr(m, _K_HEADS), _attr(m, _V_HEADS)
                if hv % hk:
                    return None
                g = hv // hk
                dk, dv = _attr(m, _K_DIM), _attr(m, _V_DIM)
                units, w = hk, {"qkv": (dk, dk, g * dv), "v_per_k": (g,)}
            out.append((kind, units, tuple(
                (f, ax, w[s]) for f, ax, s in CACHE_KINDS[kind][1])))
    except (AttributeError, TypeError, KeyError, StopIteration):
        return None
    return out


def head_range(units: int, n: int, rank: int, repeat: bool = False):
    """(a, b, writes): the units [a, b) rank `rank` of `n` holds of a cache
    of `units`, and whether it writes them. `repeat` (K/V, Rule.repeat_kv):
    fewer units than ranks, each rank holds a copy of one and the first of
    its holders writes it. None when the units do not split n ways."""
    if units >= n or not repeat:
        if units % n:
            return None
        k = units // n
        return rank * k, (rank + 1) * k, True
    if n % units:
        return None
    per = n // units
    return rank // per, rank // per + 1, rank % per == 0
