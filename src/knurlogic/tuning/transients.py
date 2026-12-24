"""A step's measured transient: the two lines the memory guard reads its
margin off (engine/runtime/memory_guard) and fit.context_room solves the
room against, and their file, so a reload starts from what this model
measured instead of extrapolating one warm-up sample.

A line is {bucket: (x, bytes)}: "decode" keyed by the context a step
spans, "prefill" by that context x chunk / UNIT_CHUNK (prefill_x). The
lines persist in <cache_dir>/transients.json (machine/disk_cache) keyed by
the model's folder and stamped with its identity (machine/artifact: the
weight files), one entry per variant -- the KV precision and this rank's
part of a split (tensor or pipeline, a pipeline stage's layer range
included), both of which change what a step holds. The model's prefill
span is saved beside them, so the room is read with the guard's key before
the model is loaded. The knurlogic version is not in the key: it changes
with every deploy, and the guard keeps the largest sample per bucket, so a
stale line errs high.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from pathlib import Path

from knurlogic.machine.disk_cache import DiskCache

logger = logging.getLogger(__name__)

#: a prefill step's transient is read off a line in context x chunk, in
#: units of this chunk (so x reads in tokens of context at chunk 512)
UNIT_CHUNK = 512

KINDS = ("decode", "prefill")

#: where a model's prefill span is sampled when saved: a line between powers
#: of two is the span itself for min(ctx, 2048) + ctx x a constant, the form
#: both families that name one have
SPAN_AT = tuple(2 ** k for k in range(9, 21))


def empty() -> dict:
    """Two lines with no samples."""
    return {k: {} for k in KINDS}


def prefill_x(ctx: int, chunk: int,
              span: Callable[[int], int] | None = None) -> int:
    """The prefill line's key: the context a chunk's temporaries span
    (the model's `prefill_span`, else all of it) x chunk / UNIT_CHUNK.
    GLM-5.3's latent prefill reads at most index_topk keys a query: keyed
    by the whole context, one 2.7k-token warm-up carried in proportion
    refused a 339k-token prompt even at chunk 128."""
    return _span_at(span, ctx) * int(chunk) // UNIT_CHUNK


def _span_at(span: Callable[[int], int] | None, ctx: int) -> int:
    """`span` at `ctx`; all of it with no span, or one that raises."""
    try:
        return int(span(ctx)) if span is not None else ctx
    except Exception:  # a model's hint must never fail the guard
        return ctx


def line(samples: dict, x: int) -> int:
    """The measured transients `samples` read at x: between two samples,
    the line between them; past the longest, the line through the
    shortest and longest carried on (once they are 8192 apart and
    rising, else in proportion to x); below the shortest, the larger
    of that first segment and the proportion. With one sample, in
    proportion to x -- the safe side; a shrinking chunk is what makes a
    long prompt fit then, not a guessed slope. Never under a sample
    at or below x. 0 until measured."""
    pts = sorted(samples.values())
    if not pts or x <= 0:
        return 0
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    if len(pts) == 1:
        est = y0 * x / x0
    elif x <= x0:
        xb, yb = pts[1]
        est = max(y0 * x / x0, y0 + (yb - y0) * (x - x0) / (xb - x0))
    elif x >= x1:
        slope = ((y1 - y0) / (x1 - x0) if x1 - x0 >= 8192 and y1 > y0
                 else y1 / x1)
        est = y1 + slope * (x - x1)
    else:
        k = next(i for i, (px, _) in enumerate(pts) if px >= x)
        (xa, ya), (xb, yb) = pts[k - 1], pts[k]
        est = ya + (yb - ya) * (x - xa) / (xb - xa)
    seen = max((py for px, py in pts if px <= x), default=0)
    return max(int(est), seen, 0)


def record(samples: dict, x: int, nbytes: int) -> bool:
    """Keep (x, nbytes) in its bucket -- one per eighth of a doubling of
    x, the largest kept. True when the line changed."""
    b = int(math.log2(x) * 8)
    if b in samples and nbytes <= samples[b][1]:
        return False
    samples[b] = (int(x), int(nbytes))
    return True


def variant(kv_bits=None, layout: dict | None = None) -> str:
    """The part of the key past the model: what else changes a step's
    transient on the same weights -- the KV precision and this rank's part
    of a split (the host's `cache_layout`, as the disk prompt cache keys
    it: split kind, world, rank, and a pipeline's layer bounds); None is
    the whole model."""
    import json
    part = json.dumps(layout or {"split": "none"}, sort_keys=True,
                      separators=(",", ":"))
    return f"kv{kv_bits or 'full'}/{part}"


def _valid(v) -> bool:
    return isinstance(v, dict) and all(isinstance(e, dict)
                                       for e in v.values())


_DISK = DiskCache("transients.json", valid=_valid)


def _parse(entry, kinds: tuple = KINDS) -> dict:
    """An entry's lines, {kind: [[x, bytes], ...]} -> a line per kind; a
    malformed entry is no lines, said once."""
    out: dict = {k: {} for k in kinds}
    try:
        for kind in kinds:
            for x, y in entry.get(kind, []):
                if int(x) > 0 and int(y) > 0:
                    record(out[kind], int(x), int(y))
    except (TypeError, ValueError, AttributeError):
        logger.warning("ignoring malformed transient lines in %s",
                       _DISK.name)
        return {k: {} for k in kinds}
    return out


def load(path, ident: str, var: str, kinds: tuple = KINDS) -> dict:
    """The lines saved for the model at `path` with identity `ident`, in
    variant `var`; empty when none (another identity's are not these)."""
    saved = (_DISK.get(str(Path(path)), ident) or {}) if ident else {}
    return _parse(saved.get(var, {}), kinds)


def save(path, ident: str, var: str, lines: dict,
         span: Callable[[int], int] | None = None) -> None:
    """Store `lines` for the model, and its prefill `span` when it has one;
    written after a short quiet spell (DiskCache), so a run of new samples
    is one write."""
    if not ident:
        return
    key = str(Path(path))
    entry = dict(_DISK.get(key, ident) or {})
    entry[var] = {k: sorted([x, y] for x, y in lines.get(k, {}).values())
                  for k in KINDS}
    if span is not None:
        entry[var]["span"] = [[c, _span_at(span, c)] for c in SPAN_AT]
    _DISK.put(key, ident, entry)


def flush() -> None:
    """Write what save() holds now (a model unloading)."""
    _DISK.flush()


def for_model(path, kv_bits=None) -> dict:
    """The lines saved for the model folder at `path`, served whole on
    one Mac at `kv_bits`, with its "span" line (saved_span)."""
    from knurlogic.machine.artifact import identity
    return load(path, identity(path), variant(kv_bits), (*KINDS, "span"))


def saved_span(lines: dict) -> Callable[[int], int] | None:
    """The prefill span saved with `lines` (for_model), None without one."""
    pts = lines.get("span")
    return (lambda ctx: line(pts, ctx)) if pts else None
