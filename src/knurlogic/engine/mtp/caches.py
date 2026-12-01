"""Snapshot and rollback for a speculative decode step.

Two cache kinds appear in one `model.make_cache()` list and roll back
differently:

  attention caches   expose keys/values and a `trim(n)`. They MUST be trimmed
                     by the offset DELTA, not by a fixed count: trimming a
                     hardcoded 1 leaves a stale key while the recurrent caches
                     roll back 2, and the streams drift silently.
  recurrent caches   expose a `cache` list of state arrays. Rollback is
                     whatever the snapshot held.

A third kind rolls back by state though it looks like attention: a cache
that answers `is_trimmable() == False` (deepseek_v4's DeepseekV4Cache, whose
compressed pools cannot be trimmed; its `trim` is a no-op). Trimming it
would silently keep the rejected positions, so its whole object state is
held instead (`_grab` / `_put`).

A cache that records its speculative forward (`spec_begin`, deepseek_v4's
DeepseekV4Cache, architecture edit 19) rolls back FORWARD too: `rollback`
leaves a list of them at the first `keep` positions the forward fed
without running the model again. Any other list is restored instead, and
the caller replays.

A family whose recurrent layers re-run their own state update
(cache_semantics "record": qwen3_5's GatedDeltaNet, architecture edit 13)
rolls forward the same way with stock caches: `snapshot(record=True)`
hangs a `Recording` on each state cache, the layer leaves on it how to
rebuild its state after any prefix of the forward, and the attention
caches beside it trim to that prefix (a causal forward's first rows are
the prefix's own).

Keeping old references is a free snapshot only for an architecture that
REASSIGNS its slots (mlx arrays are immutable); one that writes in place
would corrupt the saved reference. So the policy is a per-family field,
default "copy", and `check_snapshot_semantics` earns the "reassign" path.
"""
from __future__ import annotations

import mlx.core as mx

#: cache fields a forward writes and may never read: GLM's MLA latent
#: cache keeps a zero-width V (`values`, three arrays when quantized) and
#: an mx `offset` that no op consumes
_SIDE = ("values", "offset")


def side_state(caches) -> list:
    """The arrays of `caches` (lists, CacheLists, nested) that no forward
    reads. Left lazy, each is a graph that grows by a link a step, every
    link holding a scalar buffer alive: a 40-minute GLM generation reached
    Metal's limit on live buffers (`Resource limit (499000) exceeded`)."""
    out: list = []
    todo = list(caches or ())
    while todo:
        c = todo.pop()
        if c is None:
            continue
        if isinstance(c, (list, tuple)):
            todo += c
            continue
        sub = getattr(c, "caches", None)
        if isinstance(sub, (list, tuple)):
            todo += sub
            continue
        for name in _SIDE:
            try:
                v = getattr(c, name, None)
            except Exception:  # a property with nothing to read yet
                continue
            if isinstance(v, mx.array):
                out.append(v)
            elif isinstance(v, (list, tuple)):
                out += [x for x in v if isinstance(x, mx.array)]
    return out


def settle(caches) -> None:
    """Evaluate side_state(caches): zero-width or scalar, so it costs
    nothing, and the chains end every step."""
    arrays = side_state(caches)
    if arrays:
        mx.eval(arrays)


def is_untrimmable(c) -> bool:
    f = getattr(c, "is_trimmable", None)
    return callable(f) and hasattr(c, "keys") and not f()


class _Obj:
    """A held object's attributes (see _grab)."""
    __slots__ = ("obj", "attrs")

    def __init__(self, obj, attrs):
        self.obj, self.attrs = obj, attrs


def _fields(o) -> list:
    names = list(getattr(o, "__dict__", {}))
    for klass in type(o).__mro__:
        names += [n for n in getattr(klass, "__slots__", ())
                  if n not in names and hasattr(o, n)]
    return names


def _grab(o):
    """Everything `o` holds, arrays as new handles: mlx's `a[i] = v`
    rebinds the handle it is called on, so a held handle keeps the old
    value (and nothing is copied)."""
    if isinstance(o, mx.array):
        return mx.array(o)
    if isinstance(o, list):
        return [_grab(x) for x in o]
    if isinstance(o, tuple):
        return tuple(_grab(x) for x in o)
    if isinstance(o, dict):
        return {k: _grab(v) for k, v in o.items()}
    if o is None or isinstance(o, (bool, int, float, str, mx.Dtype)):
        return o
    if hasattr(o, "__dict__") or hasattr(type(o), "__slots__"):
        return _Obj(o, {n: _grab(getattr(o, n)) for n in _fields(o)})
    return o


def _put(s):
    """Back to what `_grab` held: the same objects, their old attributes."""
    if isinstance(s, _Obj):
        for n, v in s.attrs.items():
            setattr(s.obj, n, _put(v))
        return s.obj
    if isinstance(s, mx.array):
        return mx.array(s)
    if isinstance(s, list):
        return [_put(x) for x in s]
    if isinstance(s, tuple):
        return tuple(_put(x) for x in s)
    if isinstance(s, dict):
        return {k: _put(v) for k, v in s.items()}
    return s


def is_attention(c) -> bool:
    return hasattr(c, "keys") and hasattr(c, "trim") and not is_batch_attention(c)


def is_batch_attention(c) -> bool:
    """mlx-lm's BatchKVCache (and qwen4_exp's _BatchAttnCache over it): keys
    and a `trim`, but `offset` is one position PER ROW. Every row of a
    batched speculative step advances by the same count, so the rollback
    unit is the shared write index (`size()`), not a per-row offset —
    `trim(n)` there moves every row's offset together."""
    return (hasattr(c, "keys") and hasattr(c, "trim")
            and isinstance(getattr(c, "offset", None), mx.array))


def is_attention_composite(c) -> bool:
    """mlx_vlm's CacheList (glm5_next fa layers: main-KV + indexer-KV).
    No `keys` of its own, but every member is a plain attention cache, so
    the composite rolls back like one: trim each member by its offset
    delta. A CacheList holding anything non-attention falls through to
    the TypeError — its rollback is unproven.
    (Vendored from vqlab's mtp/caches.py, same provenance as
    families/glm5/heads/glm5.py.)"""
    subs = getattr(c, "caches", None)
    return (subs is not None and len(subs) > 0
            and all(is_attention(s) or is_batch_attention(s) for s in subs))


def position(c):
    """The position a single-row cache sits at, or None if it has none.

    A plain cache answers with `offset`; a composite (mlx's CacheList, GLM's
    head and full-attention layers) answers with its members' common
    offset -- it has no `offset` of its own, and reading one gave -1, which
    discarded every GLM prefix hit as "no aligned head cache". Recurrent
    caches carry state, not a position: None."""
    off = getattr(c, "offset", None)
    if off is not None and not isinstance(off, mx.array):
        return int(off)
    subs = getattr(c, "caches", None)
    if subs:
        offs = {position(m) for m in subs}
        if len(offs) == 1:
            return offs.pop()
    return None


def _pos(c):
    """A member's rollback unit: offset for one row, the shared write index
    for a batched cache (see is_batch_attention). In the batch engine a
    CacheList's members are BatchKVCaches."""
    return c.size() if is_batch_attention(c) else c.offset


class Recording:
    """A state cache's speculative forward, held on it (`c.spec`) from
    snapshot to rollback / restore / release: what the cache held before,
    and one (width, replay) per forward its layer ran since, where
    `replay(keep)` is the state list after only the forward's first `keep`
    positions (None: a forward no prefix can be rebuilt of). The layer
    that owns the state appends to `fed`; nothing else writes here."""
    __slots__ = ("state", "ahead", "fed")

    def __init__(self, c, state: list):
        self.state = state
        #: an mlx-lm ArraysCache's per-row counts, which `advance` moves in
        #: place: held as new handles (see _grab)
        self.ahead = {n: _grab(getattr(c, n))
                      for n in ("left_padding", "lengths") if hasattr(c, n)}
        self.fed: list = []

    def rewind(self, c) -> None:
        """The per-row counts as they were at the snapshot."""
        for n, v in self.ahead.items():
            setattr(c, n, _put(v))

    def can_rollback(self, keep: int) -> bool:
        """Exactly one forward since the snapshot, one its layer can
        rebuild a prefix of, and `keep` inside it."""
        return (len(self.fed) == 1 and self.fed[0][1] is not None
                and 0 <= keep <= self.fed[0][0])

    def rollback(self, c, keep: int) -> None:
        """Leave `c` as the forward's first `keep` positions leave it
        (`can_rollback(keep)` must hold)."""
        width, replay = self.fed[0]
        if keep == width:
            return
        self.rewind(c)
        if keep == 0:
            c.cache = list(self.state)
            return
        c.cache = list(replay(keep))
        c.advance(keep)


def can_record(c) -> bool:
    """A cache that records a speculative forward and rolls back to any
    position inside it (architecture edit 19)."""
    return callable(getattr(c, "spec_begin", None))


def _trim_to(c, at) -> None:
    """Trim an attention cache back to position `at`: a composite's
    members each to theirs (`at` a list, one per member)."""
    if isinstance(at, list):
        for sub, off in zip(c.caches, at):
            _trim_to(sub, off)
        return
    now = _pos(c)
    if now > at:
        c.trim(now - at)
    elif now < at:
        raise RuntimeError(
            f"attention cache went BACKWARDS since the snapshot "
            f"({now} < {at}); rollback would corrupt it")


#: the snapshot kinds of an attention cache: positions, no arrays
_ATTENTION = ("attn", "battn", "attn-list")


def snapshot(caches, *, copy: bool = True, record: bool = False) -> list:
    """`record`: the family's state caches record the forward (module
    docstring), so `rollback(trim=True)` can leave the list at a prefix."""
    snaps: list = []
    for c in caches:
        if can_record(c):
            c.spec_begin()
            snaps.append(("spec", None, None))
        elif is_untrimmable(c):
            snaps.append(("whole", None, _grab(c)))
        elif is_attention(c):
            snaps.append(("attn", c.offset, None))
        elif is_batch_attention(c):
            snaps.append(("battn", c.size(), None))
        elif is_attention_composite(c):
            snaps.append(("attn-list", [_pos(s) for s in c.caches], None))
        elif hasattr(c, "cache"):
            state = list(c.cache)
            if copy:
                state = [mx.array(x) if isinstance(x, mx.array) else x
                         for x in state]
            if record:
                c.spec = Recording(c, state)
            snaps.append(("state", getattr(c, "offset", None), state))
        else:
            raise TypeError(
                f"cache {type(c).__name__} is neither an attention cache "
                f"(keys/trim) nor a state cache (.cache); speculative "
                f"rollback cannot be proven correct for it")
    return snaps


def restore(caches, snaps) -> None:
    """Back to exactly where the snapshot was taken."""
    for c, s in zip(caches, snaps):
        kind, offset, state = s
        if kind == "spec":
            c.spec_rollback(0)
        elif kind == "whole":
            # a rollback may run twice from one snapshot (the replay)
            _put(state)
        elif kind in _ATTENTION:
            _trim_to(c, offset)
        else:
            rec = getattr(c, "spec", None)
            if rec is not None:
                c.spec = None
                rec.rewind(c)
            c.cache = list(state)
            if offset is not None:
                c.offset = offset


def _can_roll(c, s, keep: int, trim: bool) -> bool:
    """Can this cache be left `keep` positions past its snapshot `s`
    without a forward?"""
    if s[0] == "spec":
        return c.spec_can_rollback(keep)
    if not trim:
        return False
    if s[0] in _ATTENTION:
        return True
    rec = getattr(c, "spec", None)
    # a state cache with a position of its own is not one a Recording moves
    return s[0] == "state" and s[1] is None and rec is not None \
        and rec.can_rollback(keep)


def rollback(caches, snaps, keep: int, *, trim: bool = False) -> bool:
    """Leave every cache at `keep` positions past its snapshot -- the first
    `keep` tokens of the forward run since -- without running the model,
    by the recording caches' own bookkeeping (`can_record`). True when
    done; False when the list holds any other kind of cache, or a forward
    a recording cache cannot roll back: then every cache is restored to
    the snapshot and the caller replays the `keep` tokens.

    Only a list of recording caches rolls forward, never a mix with
    trimmed attention caches: a pipeline's stages hold different layers,
    and every rank must take the same path (the replay is a forward every
    rank runs), so the answer has to follow the family, not the stage.
    `trim` is that family-wide answer for a "record" family (taken with
    `snapshot(record=True)`): its attention caches trim to the prefix and
    its state caches rebuild theirs (`Recording`), whichever a stage
    holds."""
    ok = bool(snaps) and all(
        _can_roll(c, s, keep, trim) for c, s in zip(caches, snaps))
    if not ok:
        restore(caches, snaps)
        return False
    for c, s in zip(caches, snaps):
        kind, at, _ = s
        if kind == "spec":
            c.spec_rollback(keep)
        elif kind == "attn-list":
            _trim_to(c, [a + keep for a in at])
        elif kind in _ATTENTION:
            _trim_to(c, at + keep)
        else:
            rec, c.spec = c.spec, None
            rec.rollback(c, keep)
    return True


def forget(caches) -> None:
    """Drop any Recording still on these caches: a step that raised between
    its snapshot and its rollback / restore / release would leave them
    recording, and every later forward noted on them."""
    for c in caches:
        if getattr(c, "spec", None) is not None:
            c.spec = None


def release(caches, snaps) -> None:
    """Keep everything fed since the snapshot (every draft accepted): a
    recording cache stops recording."""
    for c, s in zip(caches, snaps):
        if s[0] == "spec":
            c.spec_end()
        elif s[0] == "state" and getattr(c, "spec", None) is not None:
            c.spec = None


def check_snapshot_semantics(caches, advance) -> bool:
    """Does `copy=False` snapshotting actually hold for these caches?

    Snapshot without copying, deep-copy the same arrays separately, run
    `advance()` (one forward through the model), and check the snapshot's
    arrays are still what they were. True means the family may use
    cache_semantics="reassign"; False means it writes state in place and must
    copy. Returns True for an all-attention cache list (nothing to alias):
    attention snapshots, batched ("battn") and composite ("attn-list") too,
    hold positions, not arrays.

    This is the gate that lets a new family claim the cheap path, and it fails
    on an in-place cache by construction — see tests/test_mtp_caches.py, where
    it is run against both a reassigning and a mutating cache.
    """
    snaps = snapshot(caches, copy=False)
    witness = [[mx.array(x) if isinstance(x, mx.array) else x for x in s[2]]
               for s in snaps if s[0] == "state"]
    for w in witness:
        mx.eval(*[x for x in w if isinstance(x, mx.array)])
    advance()
    release(caches, snaps)
    held = [s[2] for s in snaps if s[0] == "state"]
    for kept, ref in zip(held, witness):
        for a, b in zip(kept, ref):
            if not isinstance(a, mx.array) or not isinstance(b, mx.array):
                continue
            if a.shape != b.shape or not bool(mx.all(a == b).item()):
                return False
    return True
