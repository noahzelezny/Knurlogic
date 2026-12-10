"""The Scheduler's prompt-cache methods (PromptCacheCommands, a mixin
Scheduler inherits): the commands a client queues (save, drop, pin, park,
list) and what the scheduler thread does for them and for the cache on
disk (save, restore, read back). Command is what is queued."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from knurlogic.engine.prompt_cache import location as prompt_location

if TYPE_CHECKING:
    from knurlogic.engine.runtime.scheduler import Job

logger = logging.getLogger(__name__)


@dataclass
class Command:
    """A load or unload for the scheduler thread; `done` is set when it has
    run (or was refused: `error`)."""
    kind: str
    path: str | None = None
    force: bool = True
    executes: bool = False
    #: set when the scheduler has taken it on (or refused it: then `done`)
    started: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    error: str = ""
    #: what a "save" did (engine/prompt_cache/disk.save's counts)
    result: dict | None = None
    #: a "drop" or "pin"'s session, and a "pin"'s word
    session: str | None = None
    pinned: bool = True


class PromptCacheCommands:
    """Scheduler's prompt-cache methods (engine/runtime/scheduler)."""

    # the Scheduler state these methods read (set in Scheduler.__init__)
    tensor: Any
    host: Any
    cache: Any
    cache_bytes: int | None
    _prefill_tps: float | None
    _restored: dict
    _disk_key: dict | None
    _disk_index: dict
    _store: Any

    if TYPE_CHECKING:
        def _command(self, cmd: Command) -> Command: ...
        def _limit(self) -> int: ...        # MemoryGuard's (0: unguarded)
        def _active(self) -> int: ...

    def save_prompt_cache(self, session: str | None = None) -> Command:
        """Queue a save of the prompt cache to disk (prompt_disk.save), on
        the scheduler thread between steps; on a ring every rank saves its
        own part. `session`: only that session's longest entry and its
        longest conversation checkpoint (PromptCache.to_save), if not on
        disk yet -- what a client asks for right after its context compacts,
        or at a point it will fork from. Command.result has the counts."""
        return self._command(Command("save", None, session=session))

    def drop_prompt_cache(self, session: str) -> Command:
        """Queue a drop of `session`'s prompt-cache entries: out of memory
        (on a ring every rank's part, a `drop` op) and its files off disk
        under every model's key. Command.result: {"memory", "disk"}."""
        return self._command(Command("drop", None, session=session))

    def drop_sessionless(self, older_than_s: float | None = None) -> Command:
        """Queue a drop of the loaded model's entries no session owns: its
        files off disk (only those unused for `older_than_s`, when given)
        and, with no age given, its in-memory ones too (every rank's part
        on a ring). Command.result: {"memory", "disk"}."""
        c = Command("drop", None, session=None)
        c.result = {"older_than_s": older_than_s}
        return self._command(c)

    def pin_prompt_cache(self, session: str, pinned: bool) -> Command:
        """Queue a pin (or unpin) of `session`: its files are then never
        swept, only dropped. Command.result: {"session", "pinned",
        "entries"}."""
        return self._command(Command("pin", None, session=session,
                                     pinned=bool(pinned)))

    def park_prompt_cache(self, session: str) -> Command:
        """Queue a park of `session`: its entries saved to disk (what is not
        there yet), then freed from memory; its next request reads them
        back (_read_back). The client's call -- a coordinator parking an
        agent that waits on others. Command.result: {"session", "saved",
        "bytes", "freed", "in_memory"}."""
        return self._command(Command("park", None, session=session))

    def restore_prompt_cache(self, session: str) -> Command:
        """Queue a restore of `session`: its longest entry on disk read back
        into memory now, ahead of its next request -- the client's call (a
        load restores nothing; a request that continues an entry reads it
        back itself). Command.result: {"session", "restored", "tokens"}."""
        return self._command(Command("restore", None, session=session))

    def list_prompt_cache(self) -> Command:
        """Queue a listing of the in-memory entries (read between steps).
        Command.result: {"entries": [...], "key_id", "model"}."""
        return self._command(Command("list", None))

    # ------------------------------------------- the prompt cache on disk

    def _save_disk(self, only_new: bool = False,
                   select=None) -> dict | None:
        """The sessions' prompt-cache entries to disk under the loaded
        model's key (engine/prompt_cache/disk); anonymous entries are not
        saved, nor one quicker to recompute than to read back (the
        break-even rule; on a single server only: a ring's ranks must all
        keep the same entries, and each has its own bytes). `only_new`:
        only what is not on disk yet; `select`: these token tuples only.
        Never raises: a save that fails is logged and the unload goes
        on."""
        if self.cache is None:
            return None
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        try:
            store = self._store
            key = prompt_disk.host_key(self.host) if store is None else None
            if store is None and key is None:
                return None
            self.cache.live()               # prunes the side map
            removed: list = []
            common = dict(
                owners=self.cache.owners, shared=self.cache.shared,
                only_new=only_new, select=select,
                prefill_tps=self._prefill_tps if self.tensor is None
                else None,
                model=Path(self.host.path or "").name or None,
                removed=removed)
            if store is not None:
                # per layer: on a ring each entry.json waits for every
                # rank's part (the commit op, _journal_commit)
                got = store.save(self.cache.lru,
                                 commit=self.tensor is None, **common)
                store.outbox += got.pop("pending", [])
                mine = store.dir
            else:
                assert key is not None      # returned above when both are None
                got = prompt_disk.save(self.cache.lru, key, **common)
                mine = prompt_location.fallback() / prompt_disk.key_id(key)
            gone = sorted(f.name for f in removed if f.parent == mine)
            for t in [t for t, v in self._disk_index.items()
                      if Path(v.get("file", "")).name in gone]:
                del self._disk_index[t]
            if self.tensor is not None and gone:
                # the other ranks never sweep: they delete these, by name
                self.tensor.journal.add("drop_files", names=gone)
            for t, meta in self.cache.owners.items():
                if meta.get("file"):
                    self._disk_index[t] = {
                        "file": Path(meta["file"]),
                        "owner": {k: meta[k] for k in
                                  ("session", "role", "run")}}
            return got
        except Exception:  # never fails an unload or a stop (logged)
            logger.exception("saving the prompt cache to disk failed")
            return None

    def _journal_save(self, session: str | None) -> None:
        """A ring: every rank saves its part (save_cache), then the entries
        rank 0 saved are committed (_journal_commit)."""
        self.tensor.journal.add("save_cache", **({"session": session}
                                                 if session else {}))
        self._journal_commit()

    def _journal_commit(self) -> None:
        """The per-layer entries rank 0 saved since the last commit, in a
        `commit_entries` op after the save ops: every rank applies the
        saves, then votes and writes entry.json for the entries every rank
        holds whole (engine/prompt_cache/layers.commit). Rank 0's side of
        the vote runs once the op has shipped (_after_ops)."""
        st = self._store
        if self.tensor is None or st is None or not st.outbox:
            return
        entries, st.outbox = st.outbox, []
        self.tensor.after_ops = self._after_ops
        self.tensor.journal.add("commit_entries", entries=entries)

    def _after_ops(self, ops) -> None:
        """Rank 0, right after an exchange shipped `ops`: its side of each
        collective an op runs on every rank (the commit's vote)."""
        from knurlogic.engine.prompt_cache import layers
        for op in ops or ():
            if op.get("op") == "commit_entries":
                layers.commit(self.tensor.link, self._store, op["entries"])

    def _superseded(self, files) -> None:
        """The files of entries a keep-latest session's new step replaced:
        off disk, and out of the read-back index."""
        from knurlogic.engine.prompt_cache import layers
        for f in files or ():
            layers.discard(f)
        if files:
            gone = {str(f) for f in files}
            for t in [t for t, v in self._disk_index.items()
                      if str(v.get("file")) in gone]:
                del self._disk_index[t]

    def _save_session(self, session: str) -> dict | None:
        """POST /v1/prompt-cache/save {"session"}: that session's longest
        entry and its longest conversation checkpoint (PromptCache.to_save)
        to disk if they are not there yet."""
        mine = self.cache.to_save(session) if self.cache is not None \
            else set()
        if not mine:
            return {"saved": 0, "kept": 0, "skipped": 0, "bytes": 0,
                    "why": [], "entries": 0, "not_worth": 0}
        return self._save_disk(only_new=True, select=mine)

    def _park(self, session: str, why: str = "parked on request") -> dict:
        """`session`'s entries to disk (what is not there yet), then out of
        memory -- one the save did not write (not worth it, unsaveable)
        stays, and on a ring one whose commit has not shipped yet. Its next
        request reads them back (_read_back). Returns {"saved", "bytes",
        "freed", "in_memory"}: written now, their size, taken out of
        memory, still in it."""
        mine = {tuple(t) for _, t in self.cache.of_session(session)}
        got = self._save_disk(only_new=True, select=mine) if mine else None
        from knurlogic.engine.prompt_cache.ring import parked_on_disk
        n = 0
        for m, t in self.cache.of_session(session):
            # on a ring, one whose commit has not shipped stays: its next
            # request could not read it back yet (parked_on_disk)
            if parked_on_disk(self.cache.owners.get(tuple(t)) or {},
                              self._store):
                n += self.cache.remove(m, t)
        if n:
            logger.info("prompt cache: session %s %s; %d entr%s parked on "
                        "disk", session, why, n, "y" if n == 1 else "ies")
        return {"saved": int((got or {}).get("saved", 0)),
                "bytes": int((got or {}).get("bytes", 0)), "freed": n,
                "in_memory": len(self.cache.of_session(session))}

    def _diverged(self, job: Job, prompt: list, hit: int) -> None:
        """A session's prompt that does not extend its own longest entry:
        where the two part, with a few tokens of each side as text -- a
        client resuming a long-lived session can see what it rendered
        differently (a turn's reasoning dropped, a header changed) instead
        of an unexplained re-prefill. Logged, and in usage."""
        mine = [tuple(t) for _, t in self.cache.of_session(job.session)] \
            if hasattr(self.cache, "of_session") else []
        if not mine:
            return
        def common(e):
            n = min(len(e), len(prompt))
            return next((i for i in range(n) if e[i] != prompt[i]), n)
        # an entry the prompt extends is a hit (its answer's own entry
        # parting at the re-rendered answer is normal): only when none is
        # does the prompt say something the session did not
        if any(common(e) == len(e) for e in mine):
            return
        e = max(mine, key=lambda e: (common(e), len(e)))
        at = common(e)
        tok = getattr(self.host, "tokenizer", None)

        def text(ts):
            try:
                return tok.decode(list(ts))[:120] if tok is not None else ""
            except Exception:  # a text view only; never the request's failure
                return ""
        job.diverged = {"entry_tokens": len(e), "at": at, "hit": int(hit),
                        "prompt_text": text(prompt[at:at + 32]),
                        "entry_text": text(e[at:at + 32])}
        logger.info("prompt cache: session %s's prompt (%d tokens) leaves "
                    "its %d-token entry at token %d (hit %d): prompt %r vs "
                    "entry %r", job.session, len(prompt), len(e), at, hit,
                    job.diverged["prompt_text"], job.diverged["entry_text"])

    def _read_back(self, job: Job, prompt: list) -> None:
        """Before the admission's hit: when an entry of this model on disk
        is a prefix of `prompt` and longer than the best memory hit, read
        it back into the prompt cache (here, on the scheduler thread), so
        fetch() serves it -- and usage.knurlogic.cache.disk says so, like a
        restored hit. Any on-disk entry, pinned or not. On a ring rank 0
        picks the file and a `read_back` op names it, ahead of the admit:
        every rank reads its own part (the ranks keep the same files: only
        rank 0 sweeps, and names what it deletes)."""
        if not self._disk_index or self._disk_key is None:
            return
        hit = self.cache.hit_length(self.host.model_key, prompt)
        best = None
        for t in self._disk_index:
            n = len(t)
            if n > hit + 1 and n <= len(prompt) and \
                    (best is None or n > len(best)) and \
                    tuple(prompt[:n]) == t:
                best = t
        if best is not None and self._read_back_fits(best):
            self._read_entry(best)

    def _read_back_fits(self, best: tuple) -> bool:
        """Whether the saved entry `best` fits in the memory free now (the
        guard's limit less what is active; unguarded: yes). One that does
        not is a miss: the request prefills instead, and nothing is pushed
        to swap for it (Noah, 2026-12-09: loading a model read saved
        entries uncapped and froze the M3)."""
        from knurlogic.engine.prompt_cache import layers
        limit = self._limit()
        if not limit:
            return True
        need = layers.size_of(Path(self._disk_index[best]["file"]))
        room = limit - self._active()
        if need <= room:
            return True
        logger.info("prompt cache: a saved %d-token entry (%.1f GiB) is not "
                    "read back: %.1f GiB free", len(best), need / 2**30,
                    max(room, 0) / 2**30)
        return False

    def _read_entry(self, best: tuple) -> bool:
        """The saved entry `best` (a key of the disk index) into the prompt
        cache, from whichever format holds it; False when nothing could be
        read (gone or corrupt: a miss, dropped from the index)."""
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        if self._disk_key is None:
            return False        # nothing on disk is this model's
        f = Path(self._disk_index[best]["file"])
        st = self._store
        if f.is_dir() and st is not None and f.name in st.pending:
            return False    # its entry.json waits for the ring's commit
        if f.is_dir() and st is not None:
            # pieces another machine holds, fetched first (transfer.fill;
            # nothing on a ring, whose index holds only restored entries)
            from knurlogic.engine.prompt_cache import transfer
            st.prefill_tps = self._prefill_tps
            transfer.fill(st, dirs=[f], prefill_tps=self._prefill_tps)
        if "convert" in self._disk_index[best]:
            # another KV width's entry: converted, written under this
            # model's key, the old one deleted (prompt_cache/convert)
            from knurlogic.engine.prompt_cache import convert
            got = convert.read_back(st, f) if st is not None else []
        elif "borrow" in self._disk_index[best]:
            # another quant's entry of the same model: read, used in
            # memory, left where it is (prompt_cache/quants)
            from knurlogic.engine.prompt_cache import quants
            got = quants.read_back(st, f) if st is not None else []
        elif f.is_dir() and st is not None:
            got = st.read([f])
        else:
            got = prompt_disk.read(self._disk_key, [f])
        if not got:
            self._disk_index.pop(best, None)    # gone or corrupt: a miss
            return False
        back = prompt_disk.insert(self.cache.lru, self.host.model_key, got)
        prompt_disk.adopt(self.cache.owners, self.cache.pinned, back,
                          shared=self.cache.shared)
        self._restored.update(back)
        for t, v in back.items():
            if "convert" in self._disk_index.get(t, {}):
                # now under this model's key
                self._disk_index[t] = {"file": Path(v["file"]),
                                       "owner": v.get("owner")}
        if self.tensor is not None:
            self.tensor.journal.add("read_back", name=Path(f).name)
        return True

    def _restore_disk(self) -> None:
        """ModelHost.after_bind: index what was saved for this model. A
        load restores nothing (Noah, 2026-10-22: a 35B-8bit on the M4 sat
        at "loaded" for 36 s restoring 40 entries, 1.8M tokens, over the
        network share, for a request that used none): a saved entry is
        read back when a request continues it (`_read_back`). On a ring
        the restore's votes still run, over nothing, and a ring reads
        nothing back (its index held only what the load restored)."""
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        from knurlogic.engine.prompt_cache import layers, memory
        # KNURLOGIC_PROMPT_CACHE_REUSE off (benchmark): nothing to read
        # back either
        reuse = memory.reuse_on()
        try:
            key = prompt_disk.host_key(self.host)
        except Exception:  # a key that cannot be made is a miss (logged)
            logger.exception("prompt cache: no key for the loaded model")
            key = None
        link = self.tensor.link if self.tensor is not None else None
        # the per-split format, read under its exact key (what earlier
        # builds wrote, and a tensor split of a family with no cache spec
        # still writes)
        old = prompt_disk.restore(
            self.cache.lru, self.host.model_key, None,
            max_bytes=self.cache_bytes, link=link)
        self._store = None
        try:
            self._store = layers.Store.for_host(self.host)
        except Exception:  # no store is a miss, never a failed load (logged)
            logger.exception("prompt cache: no per-layer store")
        new = {}
        if layers.uses_layers(self.host):
            # every rank of a split votes here, whatever it holds
            got = layers.restore(0, self._store,
                                 max_bytes=self.cache_bytes, link=link)
            new = prompt_disk.insert(self.cache.lru, self.host.model_key,
                                     got) if got else {}
        self._restored = {**old, **new}
        prompt_disk.adopt(self.cache.owners, self.cache.pinned,
                          self._restored, shared=self.cache.shared)
        self._disk_key = key
        self._disk_index = {}
        if not reuse:
            pass
        elif key is not None and self.tensor is not None:
            # a ring: only what every rank agreed to and restored at this
            # load (their directories may differ from before), then what
            # they all write together -- a read_back of a file one rank
            # lacks would put the ranks out of step
            self._disk_index = {
                t: {"file": Path(v["file"]), "owner": v.get("owner")}
                for t, v in self._restored.items()
                if v.get("file") and not v.get("borrowed_from")}
        elif key is not None:
            try:
                self._disk_index = prompt_disk.index(
                    prompt_location.fallback() / prompt_disk.key_id(key))
                if self._store is not None:
                    self._disk_index.update(self._store.index())
                    # other KV widths' entries this model may convert at
                    # their read-back (prompt_cache/convert)
                    from knurlogic.engine.prompt_cache import convert
                    self._disk_index.update(convert.index(
                        self._store,
                        set(self._disk_index) | set(self._restored)))
                    # then other quants' entries of the same model, read
                    # back in place (prompt_cache/quants)
                    from knurlogic.engine.prompt_cache import quants
                    self._disk_index.update(quants.index(
                        self._store,
                        set(self._disk_index) | set(self._restored)))
            except OSError:
                logger.exception("prompt cache: indexing the saved entries")

    # ------------------------------------------ sessions' entries (commands)

    def _cmd_drop(self, c: Command) -> dict:
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        s = c.session
        if s is None:
            return self._drop_sessionless((c.result or {}).get("older_than_s"))
        mem = self.cache.drop(s) if self.cache is not None else 0
        disk = prompt_disk.drop_files(s)
        for t in [t for t, v in self._disk_index.items()
                  if (v.get("owner") or {}).get("session") == s]:
            del self._disk_index[t]
        for t in [t for t, v in self._restored.items()
                  if (v.get("owner") or {}).get("session") == s]:
            del self._restored[t]
        logger.info("prompt cache: session %s dropped (%d in memory, %d on "
                    "disk)", s, mem, disk)
        return {"session": s, "memory": mem, "disk": disk}

    def _drop_sessionless(self, older_than_s) -> dict:
        """The loaded model's session-less entries: on disk (by age when
        asked), and in memory when no age is given -- a live entry's age
        is not its file's."""
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        mem = 0
        if older_than_s is None and self.cache is not None:
            mem = self.cache.drop_sessionless()
        disk, gone = 0, set()
        if self._disk_key is not None:
            disk, gone = prompt_disk.drop_sessionless_files(
                prompt_location.fallback() / prompt_disk.key_id(self._disk_key),
                older_than_s)
        if self._store is not None:
            n, more = self._store.drop_sessionless(older_than_s)
            disk, gone = disk + n, gone | more
        for t in [t for t, v in self._disk_index.items()
                  if str(v.get("file")) in gone]:
            del self._disk_index[t]
        if self.tensor is not None and gone:
            # every rank deletes the same names: no rank keeps half an entry
            self.tensor.journal.add(
                "drop_files", names=sorted(Path(f).name for f in gone))
        logger.info("prompt cache: entries with no session dropped (%d in "
                    "memory, %d on disk)", mem, disk)
        return {"sessionless": True, "memory": mem, "disk": disk}

    def _cmd_park(self, c: Command) -> dict:
        assert c.session is not None    # park_prompt_cache sets it
        got = self._park(c.session, why="parked on request")
        if self.tensor is not None:
            # every rank saves and frees the same entries (park_session);
            # a request on the session reads them back in step (read_back)
            self.tensor.journal.add("park_session", session=c.session)
            self._journal_commit()
        return {"session": c.session, **got}

    def _cmd_restore(self, c: Command) -> dict:
        assert c.session is not None    # restore_prompt_cache sets it
        mine = [t for t, v in self._disk_index.items()
                if (v.get("owner") or {}).get("session") == c.session]
        best = max(mine, key=len, default=None)
        if best is None or not self._read_entry(best):
            return {"session": c.session, "restored": 0, "tokens": 0}
        return {"session": c.session, "restored": 1, "tokens": len(best)}

    def _cmd_pin(self, c: Command) -> dict:
        assert c.session is not None    # pin_prompt_cache sets it
        n = self._pin(c.session, c.pinned)
        return {"session": c.session, "pinned": c.pinned, "entries": n}

    def _pin(self, session: str, pinned: bool) -> int:
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        n = self.cache.set_pinned(session, pinned) \
            if self.cache is not None else 0
        prompt_disk.set_pin(session, pinned)
        return n

    def _cmd_list(self, c: Command) -> dict:
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        key = self._disk_key
        out = []
        for _m, t, e, meta in (self.cache.live() if self.cache else []):
            meta = meta or {}
            ints = all(isinstance(x, int) for x in t)
            f = meta.get("file")
            out.append({
                "session": meta.get("session"), "role": meta.get("role"),
                "run": meta.get("run"), "tokens": len(t),
                "bytes": int(e.nbytes), "in_memory": True,
                "on_disk": bool(f and Path(f).exists()),
                "saved_at": meta.get("saved_at"),
                "pinned": bool(meta.get("pinned")),
                "hash": prompt_disk.tokens_hash(t) if ints else None})
            lent = (self._restored.get(tuple(t)) or {}).get("borrowed_from")
            if lent:
                # read from another quant's entry (prompt_cache/quants)
                out[-1]["borrowed_from"] = lent
        st = self._store
        return {"entries": out,
                "key_id": st.key_id if st is not None
                else prompt_disk.key_id(key) if key else None,
                "model": Path(self.host.path or "").name or None,
                "location": st.location if st is not None
                else str(prompt_location.fallback()) if key else None}

    def _disk_hit(self, job: Job, prompt: list, used: int) -> None:
        """The entry fetch() handed `job` is one restored from disk: say so
        in its usage (usage.knurlogic.cache.disk). Once the session's next
        answer is cached, the entry it hits is that one, made in memory --
        a memory hit."""
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        src = prompt_disk.source_of(self.cache.lru, self.host.model_key,
                                    prompt, used)
        d = self._restored.get(src) if src is not None else None
        if d is not None:
            job.disk = {"tokens": min(int(d["tokens"]), used),
                        "read_ms": d["read_ms"]}
            if d.get("converted"):
                job.disk["converted"] = dict(d["converted"])
            if d.get("borrowed_from"):
                job.disk["borrowed_from"] = d["borrowed_from"]
