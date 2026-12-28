"""ModelHost: the one model this process serves, and its state.

    empty -> loading -> ready -> unloading -> empty
                     -> failed (error kept, the next load may try again)

Requests wait for `ready`; they never race a load. A load runs on the
scheduler's thread -- the one that owns the MLX stream -- and binds, in
order: the weights (knurlogic's VQ runtime for a verified rung, the
artifact's own loader otherwise), vision, the drafting head.

The host answers to mlx-lm's ModelProvider attribute names (`model`,
`tokenizer`, `model_key`, `is_batchable`) and registers itself as
`state.SERVED["provider"]`, so status, thinking, vision and drafting code
reads it unchanged.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

from knurlogic.engine.arrays import arrays_of
from knurlogic.engine.model import state
from knurlogic.engine.mtp import binding
from knurlogic.engine.split.marker import LOAD_STOP
from knurlogic.machine.artifact import weights_glob
from knurlogic.machine.memory.file_cache import Cached
from knurlogic.machine.memory.wired import read as read_memory
from knurlogic.machine.units import GIB

logger = logging.getLogger(__name__)


#: bytes evaluated per mx.eval during a load: the stop is checked between
#: batches, so a cancelled load leaves no GPU work half-done
LOAD_BATCH_BYTES = GIB


class LoadCancelled(RuntimeError):
    """The load was stopped between batches (LOAD_STOP)."""


#: a model holding more than this share of the machine's memory has its files
#: dropped from macOS's file cache as they are read: twice it would not fit
#: beside everything else. A smaller one's stay, and load again from memory.
DROP_FILES_ABOVE = 0.4


def evaluate_everything(model, files=()) -> int:
    """mx.eval every array the model holds (arrays_of), in ~1 GiB batches
    in the model's own order (a layer's arrays together); returns how many.
    The load pays for the whole read, so the first request does not.
    `files`: what they are read from (DROP_FILES_ABOVE).

    One mx.eval of everything could not be stopped: a rank killed inside it
    (a cluster load cancelled mid-read) left the GPU's utilization counter
    stuck at 100% until a reboot. Between batches LOAD_STOP is checked and
    the load raises LoadCancelled with nothing in flight."""
    import mlx.core as mx
    arrays = arrays_of(model, unique=True)
    total = sum(int(getattr(a, "nbytes", 0) or 0) for a in arrays)
    if total <= DROP_FILES_ABOVE * read_memory().total_bytes:
        files = ()
    batch, size = [], 0
    with Cached(files) as cached:
        for a in arrays:
            batch.append(a)
            size += int(getattr(a, "nbytes", 0) or 0)
            if size >= LOAD_BATCH_BYTES:
                if LOAD_STOP.is_set():
                    raise LoadCancelled("the load was stopped")
                mx.eval(batch)
                cached.drop()
                batch, size = [], 0
        if LOAD_STOP.is_set():
            raise LoadCancelled("the load was stopped")
        mx.eval(batch)
        cached.drop()
    return len(arrays)


def keep_resident() -> None:
    """Let MLX wire what it allocates, up to the GPU's working set, from
    before the first weight is read (the generator set it, after the load):
    macOS then takes other memory first, while the GPU has run lately."""
    import mlx.core as mx
    if mx.metal.is_available():
        mx.set_wired_limit(
            mx.device_info()["max_recommended_working_set_size"])


class ModelHost:
    is_batchable = True        # every request goes through the batch engine

    def __init__(self, *, draft: bool = True,
                 executes_artifact_code: bool = False,
                 image_store_bytes: int | None = None,
                 shard=None, shard_config=None, vision: bool = True,
                 load_wait_s: float = 0.0,
                 head_agree=None, kv_bits: int | None = None,
                 rounding: dict | None = None, tower: bool = True):
        """`shard(model)`: split the weights in place before they are read
        (a tensor ring: loaded lazily, split, then evaluated, so a rank
        never holds the whole model); `shard_config(path)`: config the
        split's load adds (a runtime that builds its own rank's rows), or
        None. `vision=False` binds no tower;
        `tower=False` binds the vision family without one (a follower rank
        of a split model: rank 0 encodes and ships the image rows).
        `load_wait_s`: how long to wait for the machine's load lock (ranks
        of one ring on one machine load one after another).
        `kv_bits`: store attention K/V at 8/6/4 bits (engine/kvquant.py);
        a model with no cache that can be is refused, not served bf16.
        `rounding`: engine/matmul_padding.resolve(...) of this job's per-chip
        rounding (KNURLOGIC_PER_CHIP_ROUNDING); None = on, nothing padded."""
        self.kv_bits = kv_bits
        #: engine/matmul_padding.resolve(...) for this job, None = per-chip
        #: rounding on (nothing padded)
        self.rounding = rounding
        self.shard = shard
        self.shard_config = shard_config
        #: head_agree(bound: bool, head) -> bool, called after the head binds
        #: (or does not) on every load of a split model's rank: rank 0's answer,
        #: told to every rank -- only rank 0 holds a head, and the others
        #: follow its drafting steps (engine/split/follower.HeadAgreement)
        self.head_agree = head_agree
        self.vision = vision
        self.tower = tower
        self.load_wait_s = load_wait_s
        self.draft = draft
        self.image_store_bytes = image_store_bytes
        self.executes_artifact_code = executes_artifact_code
        #: () -> None, run on the scheduler's thread between the weights
        #: loading and `ready`: one tiny generation through the real
        #: request path (Scheduler._warm_up), so the first user request
        #: does not pay for compiling kernels and filling buffers
        self.warm: Callable[[], None] | None = None
        #: () -> None, run on the loading thread once the weights, vision
        #: and head are bound and before the warm-up: the scheduler's
        #: prompt-cache restore from disk (engine/prompt_cache/disk). On
        #: a ring every rank runs its own here, at the same point (the
        #: restore agrees across ranks: a collective)
        self.after_bind: Callable[[], None] | None = None
        #: this rank's part of a split, for the disk prompt cache's key
        #: (prompt_disk.identity); None for a whole model
        self.cache_layout: dict | None = None
        self.state = "empty"
        self.path: str | None = None
        self.error = ""
        self.model = None
        self.tokenizer = None
        self.model_key: tuple | None = None
        self.loaded_at = 0.0
        self._ready = threading.Condition()

    # ---------------------------------------------------------- the machine

    def _set(self, st: str, error: str = "") -> None:
        with self._ready:
            self.state, self.error = st, error
            self._ready.notify_all()

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Block until ready (True) or failed/empty (False) or timeout."""
        end = None if timeout is None else time.time() + timeout
        with self._ready:
            while self.state in ("loading", "warming", "unloading"):
                left = None if end is None else end - time.time()
                if left is not None and left <= 0:
                    return False
                self._ready.wait(left)
            return self.state == "ready"

    def expect(self, path: str) -> None:
        """Say a load of `path` is coming (from the HTTP thread, before the
        scheduler picks the command up), so a request arriving now waits
        for it instead of finding the host empty."""
        with self._ready:
            if self.state != "ready" or self.path != path:
                self.path = path
                self.state = "loading"
                state.SERVED["path"] = path

    # ------------------------------------------- scheduler thread only below

    def load(self, path: str, *, executes_artifact_code: bool | None = None) -> None:
        """`executes_artifact_code`: this artifact ships a runtime that WILL
        run (its own `model_file`) -- stated per load, since each artifact
        answers for itself."""
        path = str(path)
        if executes_artifact_code is not None:
            self.executes_artifact_code = bool(executes_artifact_code)
        if self.state == "ready" and self.path == path:
            return
        if self.model is not None:
            self.unload()
        self.path = path
        state.SERVED.update(path=path, draft=self.draft, provider=self)
        self._set("loading")
        try:
            from knurlogic.machine import loadlock
            # A ring's collectives (the pipeline split's dtype gather, the
            # head agreement) run OUTSIDE the machine's load lock: ranks of
            # one ring on one machine take it in turn, and a rank holding
            # it inside a collective waits forever on a sibling waiting for
            # the lock. Split lazily (no weights read) before the lock.
            t0 = time.monotonic()
            lazy = self._split_lazily(path) if self.shard else None
            with loadlock.model_load(path, "runtime.model_host",
                                     wait_s=self.load_wait_s):
                t1 = time.monotonic()
                keep_resident()
                self.model, self.tokenizer = self._weights(path, lazy)
                t2 = time.monotonic()
                self._quantize_kv()
                self._pad_matmuls()
                self.model_key = (path, None, None)
                tb = time.monotonic()
                self._bind_vision(path)
                tv = time.monotonic()
                self._bind_head(path)
                self._bind_probe(path)
                self._start_early()
                logger.info("bound vision in %.1fs, the head in %.1fs",
                            tv - tb, time.monotonic() - tv)
                # a split rank's load is done: the ranks waiting their
                # turn read now (engine/split/weights.py)
                from knurlogic.engine.split import weights
                weights.done()
                t3 = time.monotonic()
            # each step's time, so a slow load says which step was slow
            # (the read itself, the lock, or vision and the drafting head)
            gib = _active_gib()
            logger.info("loaded %s: weights %.1f GiB in %.1fs (%.2f GiB/s), "
                        "lock + split %.1fs, vision + head %.1fs", path, gib,
                        t2 - t1, gib / max(t2 - t1, 1e-3), t1 - t0, t3 - t2)
            if self.head_agree is not None:
                bound = bool(binding.DRAFT.get("on"))
                if not self.head_agree(bound, binding.DRAFT.get("head")) \
                        and bound:
                    binding.DRAFT.update(head=None, on=False,
                                         why="not every rank of the pipeline "
                                             "bound a drafting head")
            if self.after_bind is not None:
                self.after_bind()
        except BaseException as e:
            logger.exception("loading %s failed", path)
            self.model = self.tokenizer = self.model_key = None
            self._set("failed", f"{type(e).__name__}: {e}")
            if not isinstance(e, Exception):
                raise
            return
        self._warm_up()
        self.loaded_at = time.time()
        self._set("ready")

    def _start_early(self) -> None:
        """engine/model/early_start, on a whole model or a pipeline stage.
        Not on a tensor split: its layers hold collectives, and a step cut
        into parts there has not been run on a ring."""
        if (self.cache_layout or {}).get("split") != "tensor":
            from knurlogic.engine.model.early_start import start_early
            start_early(self.model)

    def _warm_up(self) -> None:
        """Run `warm` once, in state "warming" (the page shows it so);
        KNURLOGIC_WARMUP=off skips it. A warm-up that fails is logged and
        the model is served anyway: it only makes the first request fast."""
        import os
        if self.warm is None or os.environ.get(
                "KNURLOGIC_WARMUP", "").strip().lower() in (
                "off", "0", "no", "false"):
            return
        self._set("warming")
        t0 = time.monotonic()
        try:
            self.warm()
        except Exception:
            logger.exception("warm-up failed; serving without it")
        else:
            logger.info("warm-up done in %.1fs", time.monotonic() - t0)

    def unload(self) -> None:
        had = self.model is not None
        self._set("unloading")
        from knurlogic.engine.model import vision
        vision.clear()
        binding.DRAFT.update(head=None, spec=None, on=False,
                             why="model unloaded")
        from knurlogic.engine.probe import binding as probe_binding
        probe_binding.unbind()
        self.model = self.tokenizer = self.model_key = None
        if had:
            gc.collect()
            try:
                import mlx.core as mx
                mx.clear_cache()
            except (ImportError, AttributeError, RuntimeError):
                pass    # best effort: freeing Metal's cache is only an optimisation
        self._set("empty")

    def _split_lazily(self, path: str):
        """A ring's model, loaded lazily and split in place: nothing read
        yet, and the split's collectives done."""
        from knurlogic.engine.model.loading import load_unlocked
        extra = self.shard_config(path) if self.shard_config else None
        model, tok = load_unlocked(path, self.executes_artifact_code,
                                   lazy=True, model_config=extra)
        self.shard(model)
        return model, tok

    def _weights(self, path: str, lazy=None):
        """`lazy`: _split_lazily's (model, tokenizer), evaluated here."""

        from knurlogic.engine.model.loading import load_unlocked
        evaluate = partial(evaluate_everything, files=sorted(
            Path(path).glob(weights_glob(path))))
        if lazy is None:
            model, tok = load_unlocked(path, self.executes_artifact_code,
                                       lazy=True)
            # Evaluate EVERY parameter here, inside the load. A model that
            # runs its own bundled model.py need not take mlx-lm's own
            # evaluation, and weights left lazy are read by the first
            # request instead (the page showed "ready" at 70% resident).
            # Already-evaluated arrays cost nothing. model.parameters()
            # is NOT everything a bundled model holds: it skips arrays in
            # "_"-named attributes and in plain (non-Module) containers, and
            # those are read from disk by the first request.
            evaluate(model)
            return model, tok
        model, tok = lazy
        # in its turn, and from a peer's disk when the job's plan says so
        from knurlogic.engine.split import weights
        weights.read_share(model, evaluate)
        return model, tok

    def _pad_matmuls(self) -> None:
        """Per-chip rounding off: pad 9-31-row quantized matmuls to 32
        (engine/matmul_padding.py) so a split across GPU architectures
        rounds identically everywhere. Process-wide and idempotent."""
        from knurlogic.engine import matmul_padding
        cc = dict(self.rounding or {"on": False, "setting": "off",
                                    "why": "not set"})
        if cc.get("on"):
            matmul_padding.install()
            logger.info("per-chip rounding: %s",
                        matmul_padding.describe(cc))
        cc["installed"] = matmul_padding.installed()
        state.SERVED["per_chip_rounding"] = matmul_padding.public(cc)

    def _quantize_kv(self) -> None:
        state.SERVED["kv_bits"] = self.kv_bits
        if self.kv_bits is None:
            return
        from knurlogic.engine import kvquant
        n = kvquant.install(self.model, self.kv_bits)
        if n == 0:
            raise RuntimeError(
                f"KV cache at {self.kv_bits} bits: this model has no "
                f"attention cache engine/kvquant.py can store quantized "
                f"(its family's own cache classes); launch it at bf16")
        logger.info("KV cache: %d attention layers at %d bits", n,
                    self.kv_bits)

    def _bind_vision(self, path: str) -> None:
        from knurlogic.engine.model import vision
        if not self.vision:
            state.VISION.update(serve=None, model=self.model,
                                error=vision.VISION_OFF)
            vision.set_spec(None)
            return
        try:
            vision.bind(path, self, store_bytes=self.image_store_bytes,
                        tower=self.tower)
        # a vision build must not take the text model with it (logged, on /status.json)
        except Exception as e:
            # A vision build that fails must not take the text model with
            # it; it is said on /status.json and images get a 400.
            logger.exception("vision did not bind")
            state.VISION.update(serve=None, model=self.model,
                                error=f"{type(e).__name__}: {e}")
            vision.set_spec(None)

    def _bind_head(self, path: str) -> None:
        binding.DRAFT.update(head=None, spec=None, on=False)
        if not self.draft:
            binding.DRAFT["why"] = "disabled (KNURLOGIC_MTP=off or --no-draft)"
            return
        binding.bind_head(path)

    # --------------------------------------------------------------- status

    def _bind_probe(self, path: str) -> None:
        """Thinking: auto's probe or onboarding tap (engine/probe/binding);
        a model that cannot be tapped is served without auto."""
        from knurlogic.engine.probe import binding as probe_binding
        from knurlogic.engine.probe import stop, store
        try:
            probe_binding.bind(self.model, path, split=self.shard is not None)
            if store.ACTIVE["state"] != "off":
                # the vocabulary's break tokens, decoded once here (about a
                # second for 250k ids), not on the scheduler thread at the
                # first auto request
                stop.break_ids(self.tokenizer)
        except (AttributeError, OSError, ValueError) as e:
            logger.warning("Thinking: auto unavailable: %s", e)

    def status(self) -> dict:
        out: dict = {"state": self.state, "model": self.path,
                     "error": self.error}
        if self.state == "ready":
            try:
                import mlx.core as mx
                out["memory_bytes"] = int(mx.get_active_memory())
            except (ImportError, AttributeError, RuntimeError):
                pass    # best effort: status still answers without the memory figure
        return out


def _active_gib() -> float:
    try:
        import mlx.core as mx
        return mx.get_active_memory() / GIB
    except (ImportError, AttributeError, RuntimeError):
        return 0.0
