"""The pipeline split's arithmetic: which models pipeline, the bytes of
each layer, how many layers each rank holds, and what the leader holds
besides (engine/split/pipeline.py does the split).
"""

from __future__ import annotations

from collections.abc import Iterator

from knurlogic.machine import consolidated
from knurlogic.machine.artifact import Artifact, safetensors_header
from knurlogic.tuning import fit, measured

# ---------------------------------------------------------- pipeline split
#
# One model served by N ranks, each holding a contiguous run of layers
# (engine/split/pipeline.py). Rank 0 -- the leader, which samples -- holds
# the LAST layers, so the logits are born where they are used and nothing
# is gathered; rank N-1 holds the first layers and embeds. Pure arithmetic,
# so the split is said, with its reason, before anything loads.

#: model types engine/split/pipeline.py knows how to slice (each has its
#: own index fixups there); anything else is refused with a reason
PIPELINE_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen3_5_text",
                  "qwen3_5_moe_text", "glm5_next", "qwen4_exp",
                  "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text",
                  "deepseek_v4", "mistral5")

_PIPELINE_WHY_NOT = {
    "gemma4": "gemma4 shares KV across layers (a layer reads a cache another "
              "layer wrote), so a cut between them would need that cache on "
              "two ranks; not built",
}

def pipeline_refusals(cfg: dict, n: int) -> list:
    """Why this config cannot be pipelined `n` ways; [] when it can."""
    if n < 2:
        return []
    tc = cfg.get("text_config", cfg) or {}
    types = {cfg.get("model_type"), tc.get("model_type")}
    if not types & set(PIPELINE_TYPES):
        mt = cfg.get("model_type")
        why = next((w for k, w in _PIPELINE_WHY_NOT.items()
                    if any(str(t or "").startswith(k) for t in types)), None)
        return [f"{mt} is unknown to the pipeline split"
                + (f": {why}" if why else "")]
    L = tc.get("num_hidden_layers") or cfg.get("num_hidden_layers")
    if L is not None and int(L) < n:
        return [f"num_hidden_layers = {L} is fewer than {n} ranks: every "
                f"rank holds at least one layer"]
    return []


def layer_bytes_of(tensors: dict, n_layers: int) -> tuple:
    """{name: bytes} -> ([bytes of layer i for i < n_layers], bytes outside
    the layers). A tensor of layer i is one whose name holds `.layers.i.`;
    an index >= n_layers, or a name under `mtp.` (a grafted head), counts
    as outside."""
    import re
    per = [0] * n_layers
    other = 0
    rx = re.compile(r"\.layers\.(\d+)\.")
    for k, b in tensors.items():
        m = None if k.split(".")[0] == "mtp" else rx.search(k)
        i = int(m.group(1)) if m else -1
        if 0 <= i < n_layers:
            per[i] += int(b)
        else:
            other += int(b)
    return per, other


def _largest_remainder(n: int, weights: list, floor: list, cap: list) -> list:
    """n items shared by weight, each share within [floor, cap]; ties go
    to the lower index. Deterministic: plain arithmetic, no sort instability
    (keys carry the index)."""
    k = len(weights)
    out = list(floor)
    left = n - sum(out)
    free = [i for i in range(k) if out[i] < cap[i]]
    while left > 0 and free:
        tot = sum(weights[i] for i in free)
        if tot <= 0:
            want = {i: left / len(free) for i in free}
        else:
            want = {i: left * weights[i] / tot for i in free}
        give = {i: min(int(want[i]), cap[i] - out[i]) for i in free}
        if sum(give.values()) == 0:
            # remainders: the largest fractional part first, lower rank on a
            # tie
            order = sorted(free, key=lambda i: (-(want[i] - int(want[i])), i))
            give = dict.fromkeys(free, 0)
            for i in order[:left]:
                give[i] = 1
        for i, g in give.items():
            out[i] += g
            left -= g
        free = [i for i in range(k) if out[i] < cap[i]]
    return out


def _byte_bounds(layer_bytes: list, weights: list, cap: list):
    """Contiguous runs by the real bytes: rank n-1 takes the first layers,
    each rank's run as near its weight's share of the bytes still unplaced
    as whole layers allow, within what it can hold, leaving every later rank
    one layer; rank 0 takes the rest. [(start, end) per rank], or None when
    a rank would hold more than it can."""
    n, L = len(weights), len(layer_bytes)
    bounds: list = [None] * n
    at, left = 0, float(sum(layer_bytes))
    for r in range(n - 1, 0, -1):
        wsum = sum(weights[:r + 1])
        target = left * (weights[r] / wsum if wsum > 0 else 1.0 / (r + 1))
        end, acc = at, 0
        while end < L - r:            # leave ranks r-1 .. 0 a layer each
            nxt = acc + layer_bytes[end]
            if nxt > cap[r] or (end > at and
                                abs(nxt - target) >= abs(acc - target)):
                # a tie leaves the layer to the lower ranks (rank 0 last)
                break
            acc, end = nxt, end + 1
        if end == at:
            return None
        bounds[r] = (at, end)
        left -= acc
        at = end
    bounds[0] = (at, L)
    if any(sum(layer_bytes[a:b]) > cap[r] for r, (a, b) in enumerate(bounds)):
        return None
    return bounds


def pipeline_shares(layer_bytes: list, ranks: list, other_bytes: int = 0,
                    leader_bytes: int = 0, reserve: dict | None = None,
                    leader_from: int | None = None) -> dict:
    """Which layers each rank holds.

    `layer_bytes`: bytes of each layer, in order. `ranks`: in rank order,
    [{"name", "working_set_bytes", "memory_bandwidth_gbs" (None: unknown)}].
    `other_bytes`: what every rank holds besides its layers (embeddings,
    final norm, lm_head -- replicated). `leader_bytes`: what rank 0 alone
    holds besides (the MTP head and the vision tower:
    `leader_bytes`), so rank 0 takes fewer layers for them.

    A rank's weight is what it can hold (working set less the replicated
    bytes), times its memory bandwidth when EVERY rank's is known (decode
    reads each layer's weights once per step, so a faster rank should read
    more of them); a mix of known and unknown bandwidths weighs by capacity
    only, and says so. What a rank can hold leaves its step margin
    (step_margin) free; the reason says what each rank leaves. Every rank holds
    at least one layer and no rank more
    than fits; `reserve` (fit_reserve) is what each rank also keeps free:
    the first request's transient and a minimum context's KV, so an uneven
    split respects what the fit check does; rank 0 holds the LAST run of
    layers, rank N-1 the first. `leader_from`: the first layer rank 0
    must hold (the layers Thinking auto reads, engine/probe/store.
    layers_read): the cut moves down to it when rank 0 has the room and
    rank 1 keeps a layer, else stays and the reason says what auto loses
    (GLM-5.3-Flash's runaway gate reads layer 20; a 23/22 split left it
    on the M3 and the gate off, 2026-12-15).

    -> {"layers": [count per rank], "bounds": [(start, end) per rank],
        "bytes": [layer bytes per rank], "weights": [...], "reason": str}
    Raises ValueError, with the arithmetic, when it cannot be done."""
    n, L = len(ranks), len(layer_bytes)
    if n < 1:
        raise ValueError("no ranks")
    if L < n:
        raise ValueError(f"{L} layers cannot give each of {n} ranks one")
    names = [str(r.get("name", f"rank{i}")) for i, r in enumerate(ranks)]
    wss = [int(r.get("working_set_bytes") or 0) for r in ranks]
    # a rank's layers leave its step margin free, as a single machine's
    # weights do (the scheduler's floor: 5%, at least 4 GiB)
    held = [int(other_bytes) + (int(leader_bytes) if i == 0 else 0)
            for i in range(n)]
    cap = [w - held[i] - fit.rank_margin(w, reserve) for i, w in enumerate(wss)]
    for i, c in enumerate(cap):
        if c <= 0:
            raise ValueError(
                f"does not fit: {names[i]} has no room for any layers "
                f"({wss[i] / fit.GIB:.1f} GiB free, less "
                f"{held[i] / fit.GIB:.1f} GiB of "
                + ("embeddings, MTP head and vision tower"
                   if i == 0 and leader_bytes else "embeddings")
                + f" and {fit.rank_margin(wss[i], reserve) / fit.GIB:.1f} "
                f"GiB kept free)")
    bws = [r.get("memory_bandwidth_gbs") for r in ranks]
    known = all(b for b in bws)
    weights = [cap[i] * (float(bws[i]) if known else 1.0) for i in range(n)]
    avg = sum(layer_bytes) / L if L else 0
    # a rank's ceiling in layers, by the average layer; checked exactly below
    ceil = [max(1, min(L, int(cap[i] // avg))) if avg else L for i in range(n)]
    if sum(ceil) < L:
        raise ValueError(
            f"does not fit: the layers need {sum(layer_bytes) / fit.GIB:.1f} "
            f"GiB, the machines have room for {sum(cap) / fit.GIB:.1f} ("
            + ", ".join(f"{names[i]} {cap[i] / fit.GIB:.1f}" for i in range(n))
            + ")")
    counts = _largest_remainder(L, weights, [1] * n, ceil)
    # stage order: rank n-1 first ... rank 0 last
    bounds: list = [None] * n
    at = 0
    for r in range(n - 1, -1, -1):
        bounds[r] = (at, at + counts[r])
        at += counts[r]
    # Cut by the real bytes, not by counting layers: layers are not alike
    # (Qwen3.8 Flash's layer 1 carries a 42 GiB n-gram embedding). Counted,
    # an M3 Ultra rank took layers 0..18 -- 63.5 GiB of 110 -- and fit, but
    # with 13 GiB left for every prompt's KV while the M4 Max rank kept
    # 70 GiB free, and long prompts were refused. The count is the fallback,
    # not the rule.
    alt = _byte_bounds(layer_bytes, weights, cap)
    if alt is not None:
        bounds = alt
        counts = [b - a for a, b in bounds]
    moved = _hold_from(bounds, layer_bytes, cap, leader_from)
    note = ""
    if moved is not None:
        bounds = moved
        counts = [b - a for a, b in bounds]
    elif leader_from is not None and n > 1 and bounds[0][0] > leader_from:
        note = (f"; rank 0 has no room for layer {leader_from}, which "
                f"Thinking auto reads: its stop or runaway gate is off on "
                f"this split")
    got = [sum(layer_bytes[a:b]) for a, b in bounds]
    over = [i for i in range(n) if got[i] > cap[i]]
    if over:
        i = over[0]
        raise ValueError(
            f"{names[i]}: layers {bounds[i][0]}..{bounds[i][1] - 1} are "
            f"{got[i] / fit.GIB:.1f} GiB against {cap[i] / fit.GIB:.1f} GiB it can "
            f"hold")
    how = ("capacity x memory bandwidth" if known else
           "capacity only (memory bandwidth unknown on "
           + ", ".join(names[i] for i in range(n) if not bws[i]) + ")")
    reason = (f"{L} layers by {how}: " + "; ".join(
        f"rank {i} {names[i]} holds {counts[i]} (layers {bounds[i][0]}.."
        f"{bounds[i][1] - 1}, {got[i] / fit.GIB:.1f} of {cap[i] / fit.GIB:.1f} GiB"
        f", leaves {(wss[i] - held[i] - got[i]) / fit.GIB:.1f} GiB"
        + (f", {float(bws[i]):g} GB/s" if bws[i] else "") + ")"
        for i in range(n)) + "; rank 0 holds the last layers and samples"
        + note)
    return {"layers": counts, "bounds": [tuple(b) for b in bounds],
            "bytes": got, "weights": weights, "reason": reason}


def _hold_from(bounds: list, layer_bytes: list, cap: list,
               first: int | None) -> list | None:
    """`bounds` with rank 0's run starting at `first`, taken from rank 1's
    end; None when nothing moves (no layer named, rank 0 holds it already,
    rank 1 would be left empty, or rank 0 has no room for it)."""
    if first is None or len(bounds) < 2 or bounds[0][0] <= first:
        return None
    if first <= bounds[1][0] or sum(layer_bytes[first:bounds[0][1]]) > cap[0]:
        return None
    return [(first, bounds[0][1]), (bounds[1][0], first), *bounds[2:]]


def _tensor_bytes(artifact: Artifact, skip: tuple = ()) -> Iterator[tuple]:
    """(name, bytes, is it the MTP head's) of every tensor in the
    artifact's top-level safetensors headers, a consolidated release's
    names respelled by block (consolidated.tensor_namer). Files whose
    name starts with one of `skip` are left out."""
    name_of = consolidated.tensor_namer(artifact.raw_config or {})
    for f in sorted(artifact.path.glob("*.safetensors")):
        if f.name.startswith(skip):
            continue
        try:
            header = safetensors_header(f)
        except (OSError, ValueError):
            continue
        for k, v in header.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            name = name_of(k)
            a, b = v.get("data_offsets", (0, 0))
            yield (name, int(b) - int(a),
                   f.name.startswith("mtp") or name.split(".")[0] == "mtp")


def pipeline_layer_bytes(artifact: Artifact) -> tuple:
    """layer_bytes_of over the artifact's top-level safetensors headers.
    Neither the tower nor an MTP head is the trunk, and neither is on every
    rank: rank 0 alone holds them (`leader_bytes`)."""

    cfg = artifact.raw_config or {}
    tc = cfg.get("text_config", cfg) or {}
    L = int(tc.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 0)
    return layer_bytes_of(
        {k: n for k, n, head in _tensor_bytes(
            artifact, skip=("model-vision",))
         if not head and not k.startswith(measured.VISION_TOWER_PREFIXES)}, L)


def leader_bytes(artifact: Artifact, vision: bool = True,
                 mtp: bool = True) -> int:
    """What rank 0 of a split model (pipeline or tensor) holds and no other
    rank does: the MTP head when it drafts (`mtp`; the followers only run
    the verify rows) and the vision tower when it serves images (`vision`;
    it encodes at tokenize and ships the image rows, a follower binds the
    family without one). Read off the safetensors headers."""

    total = sum(n for _, n, head in _tensor_bytes(artifact)
                if head) if mtp else 0
    return total + (fit.tower_bytes(artifact)[0] if vision else 0)


def pipeline_share_bytes(per: list, other: int, rank: int, world: int,
                         counts=None, leader: int = 0) -> int:
    """What pipeline rank `rank` holds: its layers (rank 0 the LAST
    `counts[0]`, as preparing.prepare places them) plus what every rank
    holds, plus `leader` (the head and tower) on rank 0. Counts not given
    yet (the resolver's split is made once the ring is up): an even share
    of the layers."""
    own = int(other) + (int(leader) if rank == 0 else 0)
    if counts:
        start = sum(counts[rank + 1:])
        return sum(per[start:start + counts[rank]]) + own
    return -(-sum(per) // max(world, 1)) + own
