"""The prompt cache in memory: PromptCache (mlx-lm's LRU plus the side map
of who owns each entry) and entry_owner, the owner a request's entry gets.

KNURLOGIC_PROMPT_CACHE_REUSE (a launch setting, on unless off; the
benchmark preset turns it off): off, no request is served from a cached
prefix -- fetch() misses, hit_length() is 0 -- and the scheduler restores
nothing at load and reads nothing back (`reuse_on`). Entries are still
made and saved."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

REUSE_ENV = "KNURLOGIC_PROMPT_CACHE_REUSE"


def reuse_on(env=None) -> bool:
    """KNURLOGIC_PROMPT_CACHE_REUSE as this launch set it (os.environ): on
    unless off; a bad value is on (the launch refuses it)."""
    from knurlogic.tuning.knobs import env_on
    return env_on(REUSE_ENV, True, env)


def _eviction_order(owners: dict):
    """mlx-lm's eviction order (one queue per entry type, oldest first,
    taken by its type rule), except that some entries go only when nothing
    else is left: each session's newest conversation checkpoint per step
    (two when a side question and the next step overlap), the system-prompt
    checkpoints (shared: mlx-lm took those last too), and the entry pushed
    last (the most recent: never its own insert's victim). mlx-lm takes the
    oldest "user" entry whenever those outnumber the "assistant" ones,
    which a busy server's other agents' checkpoints make routine: a
    keep-latest session's own checkpoint went while its superseded full
    entry stayed, and an untrimmable model (DeepSeek-V4, hybrid) can resume
    only from the checkpoint. Every eviction is logged. Decided from the
    entries and the side map alone, so a ring's ranks evict alike."""
    from mlx_lm.models.cache import LRUPromptCache

    class Order(LRUPromptCache.CacheOrder):
        last = None

        def push(self, model, tokens, cache_type="assistant"):
            super().push(model, tokens, cache_type)
            self.last = (model, tuple(tokens))

        def _protected(self) -> set:
            newest: dict = {}
            for m, t in self._lrus.get("user", ()):
                meta = owners.get(tuple(t)) or {}
                if meta.get("session"):
                    newest[meta["session"], meta.get("step")] = (m, tuple(t))
            system = {(m, tuple(t)) for m, t in self._lrus.get("system", ())}
            return {*newest.values(), *system, self.last}

        def pop(self):
            keep = self._protected()
            first = self._mlx_choice()
            for kind in [first, *(k for k in self._ordering if k != first)]:
                q = self._lrus[kind]
                for i, (m, t) in enumerate(q):
                    if (m, tuple(t)) not in keep:
                        del q[i]
                        _log_eviction(owners, t, kind)
                        return m, t
            m, t = super().pop()
            _log_eviction(owners, t, "protected")
            return m, t

        def _mlx_choice(self) -> str:
            from itertools import pairwise
            o = self._ordering
            for a, b in pairwise(o):
                if self._lrus[a] and len(self._lrus[a]) >= len(self._lrus[b]):
                    return a
            return o[-1]

    return Order()


def _log_eviction(owners: dict, tokens, kind: str) -> None:
    meta = owners.get(tuple(tokens)) or {}
    logger.info("prompt cache: evicted a %d-token %s entry (session %s)",
                len(tokens), kind, meta.get("session"))


class PromptCache:
    """mlx-lm's LRUPromptCache, with the rules it lacks: an exact hit is
    returned one token short (trimmed; a cache that cannot trim is a miss),
    so there is always a token to process -- an exact hit otherwise leaves
    nothing and kills the generation thread (seen with GLM, none then
    low effort); and each session's newest conversation checkpoint is
    evicted last (_eviction_order)."""

    def __init__(self, max_size: int = 10, max_bytes: int | None = None):
        from mlx_lm.models.cache import LRUPromptCache
        self.lru = LRUPromptCache(max_size=max_size,
                                  **({"max_bytes": max_bytes}
                                     if max_bytes else {}))
        #: the side map: {tuple(tokens): {session, role, run, pinned, file,
        #: saved_at}} of the entries a session made. mlx-lm's LRU evicts
        #: silently (and drops prefixes on insert): pruned against it lazily
        self.owners: dict = {}
        # who goes first when it must shrink (_eviction_order); empty yet
        self.lru._lru = _eviction_order(self.owners)
        #: sessions pinned (X-Cache-Retain: pin, or POST .../pin): sticky
        #: on this server, for their later entries too
        self.pinned: set = set()
        #: token tuples of the shared system-prompt checkpoints (a
        #: keep-latest session's, nobody's): saved and restored like a
        #: session's entries, so a reload's first worker skips that prefill
        self.shared: set = set()
        #: whether a request may be served from a cached prefix (reuse_on,
        #: read once per launch)
        self.reuse: bool = reuse_on()

    def fetch(self, key, tokens):
        from mlx_lm.models import cache as C
        if not self.reuse:
            return None, list(tokens)
        cache, rest = self.lru.fetch_nearest_cache(key, tokens)
        if cache is None or rest or not tokens:
            return cache, rest
        if C.can_trim_prompt_cache(cache):
            C.trim_prompt_cache(cache, 1)
            return cache, list(tokens[-1:])
        return None, list(tokens)

    def hit_length(self, key, tokens) -> int:
        """Tokens fetch() would hand back cached, without the copy fetch
        makes (the admission prices the checkpoints past the hit before it
        fetches). 0 if the trie cannot be asked: every boundary priced, the
        safe side."""
        if not self.reuse:
            return 0
        try:
            r = self.lru._trie.search(key, tokens)
        except (AttributeError, TypeError, ValueError, KeyError):
            return 0
        if r.exact is not None:
            return max(len(tokens) - 1, 0)
        short = len(r.shorter) if r.shorter is not None else 0
        if r.longer is not None and r.common_prefix > short:
            from mlx_lm.models import cache as C
            longer = self.lru._trie.get(r.model, r.longer)
            # fetch cuts a longer entry back only when it can be trimmed;
            # an untrimmable one (hybrid, DeepSeek-V4) serves nothing, and
            # counting its common prefix hid a shorter saved entry from
            # _read_back (Chuck's PM, 2026-12-07: every step from the pin)
            if C.can_trim_prompt_cache(longer.prompt_cache):
                return min(len(tokens) - 1, r.common_prefix)
        return short

    def insert(self, key, tokens, cache, kind: str, origin=None,
               owner: dict | None = None) -> list:
        """`origin`: (event, uid) the cache came from -- what a ring's
        journal names (engine/prompt_cache/ring.JournalPromptCache). `owner`:
        {session, role, run[, step, latest]} of the request that made it.
        Returns the files of the entries it superseded (owner["latest"]),
        for the caller to delete."""
        self.lru.insert_cache(key, list(tokens), cache, cache_type=kind)
        return self.own(tokens, owner, key)

    def own(self, tokens, owner: dict | None, key=None) -> list:
        """Record who an entry (just inserted) belongs to. A new insert of
        the same tokens is a new entry: not on disk until saved again.
        With owner["latest"] the session keeps only this step's entries
        (`step`: the row that made them) and those of the steps that ran
        alongside it (owner["overlap"]: a fork and the step it was asked
        from each continue their own line): every other one leaves
        memory, and its file is returned to be deleted."""
        t = tuple(tokens)
        s = (owner or {}).get("session")
        if owner is None or not s:
            self.owners.pop(t, None)
            if (owner or {}).get("shared"):
                self.shared.add(t)
            return []
        step = owner.get("step")
        self.owners[t] = {"session": s, "role": owner.get("role"),
                          "run": owner.get("run"),
                          "pinned": s in self.pinned, "file": None,
                          "saved_at": None, "step": step}
        if not owner.get("latest"):
            return []
        keep = {step, *owner.get("overlap", ())}
        old = [(u, m) for u, m in self.owners.items()
               if m["session"] == s and u != t and m.get("step") not in keep]
        files = []
        for u, m in old:
            if m.get("file"):
                files.append(m["file"])
            self.owners.pop(u, None)
            if key is not None:
                from knurlogic.engine.prompt_cache import disk as prompt_disk
                prompt_disk.remove_entry(self.lru, key, list(u))
        return files

    def live(self) -> list:
        """(model, tokens, CacheEntry, meta or None) of every entry in the
        LRU, least recent first; prunes the side map of what is gone."""
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        out = [(m, t, e, self.owners.get(tuple(t)))
               for m, t, e in prompt_disk.lru_entries(self.lru)]
        here = {tuple(t) for _, t, _, _ in out}
        for t in [t for t in self.owners if t not in here]:
            del self.owners[t]
        self.shared &= here
        return out

    def of_session(self, session: str) -> list:
        """(model, tokens) of the live entries `session` owns: the one
        selection a drop, a park and a save of a session share."""
        return [(m, t) for m, t, _, meta in self.live()
                if meta is not None and meta["session"] == session]

    def to_save(self, session: str) -> set:
        """The entries a save of `session` writes: its longest (where its
        own next turn continues) and its longest conversation checkpoint
        (kind "user": where its messages end, before a reply's header --
        where a fork of it continues; a hybrid model cannot trim the
        longer entry back to it)."""
        mine = [(tuple(t), e.cache_type) for _, t, e, meta in self.live()
                if meta is not None and meta["session"] == session]
        out = {max(mine, key=lambda x: len(x[0]))[0]} if mine else set()
        convs = [t for t, kind in mine if kind == "user"]
        if convs:
            out.add(max(convs, key=len))
        return out

    def take_over(self, tokens, owner: dict | None) -> bool:
        """`owner`'s step holds the conversation checkpoint of `tokens` it
        was served from. Its own session's: restamped to this step, so
        this step's answer (keep-latest) does not delete the checkpoint its
        next turn continues from -- a request re-sent after a park, served
        whole from the restored checkpoint, makes none of its own, and the
        next turn re-prefilled from the system prompt (50k tokens, 397B on
        the M4, 2026-12-03). Another session's: taken from a keep-latest
        session (one that never resumes from an earlier step, so it loses
        nothing): a fork served from the worker's conversation checkpoint
        holds it from then on, and the fork's save writes it, under the
        fork's name (not on disk under that name yet). Returns whether the
        owner record changed."""
        t = tuple(tokens)
        meta = self.owners.get(t)
        o = owner or {}
        s = o.get("session")
        if not s or meta is None:
            return False
        if meta["session"] == s:
            if meta.get("step") == o.get("step"):
                return False
            meta["step"] = o.get("step")
            return True
        if meta.get("step") is None:
            return False
        self.owners[t] = {"session": s, "role": o.get("role"),
                          "run": o.get("run"),
                          "pinned": s in self.pinned, "file": None,
                          "saved_at": None, "step": o.get("step")}
        return True

    def remove(self, model, tokens) -> bool:
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        self.owners.pop(tuple(tokens), None)
        return prompt_disk.remove_entry(self.lru, model, tokens)

    def drop(self, session: str) -> int:
        """Every entry of `session` out of memory; forgets its pin."""
        n = sum(self.remove(m, t) for m, t in self.of_session(session))
        self.pinned.discard(session)
        return n

    def drop_sessionless(self) -> int:
        """Every entry no session owns (requests that named none, the
        shared system-prompt checkpoints) out of memory."""
        n = sum(self.remove(m, t) for m, t, _e, meta in self.live()
                if meta is None)
        self.shared.clear()
        return n

    def set_pinned(self, session: str, pinned: bool) -> int:
        """Pin or unpin `session` here (its live entries and its later
        ones). Returns its live entries."""
        (self.pinned.add if pinned else self.pinned.discard)(session)
        n = 0
        for meta in self.owners.values():
            if meta["session"] == session:
                meta["pinned"] = bool(pinned)
                n += 1
        return n

    def trim_to(self, n_bytes: int) -> None:
        self.lru.trim_to(n_bytes=n_bytes)

    @property
    def nbytes(self) -> int:
        return int(self.lru.nbytes)


def entry_owner(job, uid=None, kind: str | None = None) -> dict | None:
    """{session, role, run} of the request a cache entry came from, or
    None when it named no session (it owns nothing). X-Cache-Keep: latest
    adds the step (`uid`, the row), `latest`: the entry replaces the
    session's earlier steps, and `overlap`: the steps that ran alongside
    it, which it spares. Its system-prompt checkpoint belongs to no
    session: one copy per distinct prefix, shared by every session that
    starts from it."""
    s = getattr(job, "session", None)
    if not s:
        return None
    latest = getattr(job, "keep", "") == "latest"
    if latest and kind == "system":
        return {"shared": True}
    out: dict = {"session": s, "role": getattr(job, "role", None),
                 "run": getattr(job, "run", None)}
    if latest:
        out.update(step=uid, latest=True)
        spare = getattr(job, "overlap", None)
        if spare:
            out["overlap"] = sorted(spare)
    return out
