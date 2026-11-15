"""A rank >= 1 of a split model, from start to stop: `serve_follower`
(join, load its shard or stage, follow), `follow` (apply rank 0's plans
and step), its memory limit (`Mark`), its SIGTERM handling, and
`HeadAgreement` (rank 0's drafting head told to every rank)."""

from __future__ import annotations

import logging

import mlx.core as mx

from knurlogic.engine.prompt_cache import location as prompt_location
from knurlogic.engine.prompt_cache.ring import apply_cache_op
from knurlogic.engine.runtime.executor import (
    Admission,
    Checkpoint,
    Finished,
    LocalExecutor,
)
from knurlogic.machine.units import GIB
from knurlogic.tuning import fit

from . import plan as P
from .link import Desync, Link, init
from .tensor import load_config, shard

logger = logging.getLogger(__name__)


# --------------------------------------------------------------- follower

class Mark:
    """A follower's memory limit: the working set less one DECODE step's
    measured transient (at least 5% of it, at least 4 GiB). A step that
    prefills a row is not counted: its transient grows with that prompt's
    context x chunk, and rank 0 prices it per admission against this
    rank's room (memory_guard._room) -- held here, one 59k-token prefill's
    17 GiB stayed the margin of every later step and the GLM-5.3-Flash
    pipeline's M3 read 1.4 GiB over its limit with nothing running."""

    def __init__(self, working_set: int):
        self.ws = int(working_set)
        self.spike = 0

    def limit(self) -> int:
        if not self.ws:
            return 0
        return self.ws - fit.rank_margin(self.ws,
                                         {"transient_bytes": self.spike})

    def over(self) -> int:
        lim = self.limit()
        return int(mx.get_active_memory()) - lim if lim else 0

    def around(self, fn, prefill: bool = False):
        mx.reset_peak_memory()
        before = int(mx.get_active_memory())
        out = fn()
        if not prefill:
            self.spike = max(self.spike, int(mx.get_peak_memory())
                             - max(before, int(mx.get_active_memory())))
        return out


def apply_set(op: dict, rank: int) -> str:
    """A follower applies a live knob rank 0 applied (the `set` op) to its
    own engine, exactly as rank 0's Settings apply did. -> what happened."""
    from knurlogic.engine.model.loading import apply_live
    said = apply_live({op["name"]: op["value"]}).get(op["name"], "")
    logger.info("rank %d: %s=%s: %s", rank, op["name"], op["value"], said)
    return said


def _stop_load_on_sigterm(rank: int) -> None:
    """Until it follows: a SIGTERM stops this rank's weight read at its next
    batch boundary (marker.LOAD_STOP; the load raises LoadCancelled and the
    rank exits) instead of killing it inside one, which left the GPU's
    utilization counter stuck at 100% until a reboot. follow() replaces it
    with _defer_sigterm."""
    import signal

    from .marker import LOAD_STOP

    def stop(_sig, _frame):
        logger.info("SIGTERM while loading: stopping at the next batch")
        LOAD_STOP.set()
    try:
        signal.signal(signal.SIGTERM, stop)
    except ValueError:              # not the main thread (a test's ring)
        pass


def _defer_sigterm(rank: int) -> None:
    """A following rank leaves on rank 0's `stop`, between steps, not on the
    page's SIGTERM: killed mid-step, it would leave rank 0's GPU waiting on
    a collective that never completes (pinned at 100%, holding the job's
    memory past every exit, until a reboot). Rank 0 stops the ring within
    seconds (http.watch_ring); if it is gone, the page's SIGKILL follows."""
    import signal

    def deferred(_sig, _frame):
        logger.info("rank %d: SIGTERM -- leaving on rank 0's stop, between "
                    "steps", rank)
    try:
        signal.signal(signal.SIGTERM, deferred)
    except ValueError:              # not the main thread (a test's ring)
        pass


def follow(model, tokenizer, model_key, link: Link, *, prompt_cache_size: int,
           completion_batch_size: int, prefill_step_size: int,
           working_set: int, split: str = "tensor", drafting: bool = False,
           why: str = "", vision=None, block: int = 0,
           outputs: tuple = (), disk=None) -> int:
    """Rank >= 1: apply rank 0's plans and step until told to stop. The
    return value is the number of steps taken.

    `split="pipeline"`: this rank holds a run of layers, not a slice of
    every layer. Its trunk returns zeros for logits (pipeline.Silent: its
    samples are never used, so they are not compared with rank 0's).
    `drafting`: rank 0 drafts with an MTP head (HeadAgreement). This rank
    holds none; it runs rank 0's drafting steps -- the verify forward with
    the drafted tokens, the rollback and replay -- as the Coord broadcasts
    say. `block`: rank 0's head drafts that many tokens a pass (DSpark),
    reading the outputs of the layers `outputs`: this rank runs the block
    loop's steps (MTPBatchGenerator.follow_block). `vision`:
    engine.vision.request.MirrorVision for a model with vision (rank 0
    encodes; the admit op carries each image's ref and the admission its
    rows), else None. `disk`: (key, entries read and agreed at load) of the
    prompt cache on disk (engine/prompt_cache/disk): inserted first, as
    rank 0 inserts its own; saved again at `save_cache` (a client's ask);
    a third item, when given, is this rank's per-layer store."""
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    from knurlogic.engine.prompt_cache.memory import PromptCache

    from . import marker
    stream = mx.default_stream(mx.default_device())
    _defer_sigterm(link.rank)
    marker.CURRENT["trace_chunks"] = split == "pipeline"
    watch = marker.CURRENT["watch"] = marker.StepWatch().start()
    cache = PromptCache(prompt_cache_size)
    from knurlogic.engine.prompt_cache import disk as prompt_disk
    disk_key, restored, store = [*disk, None][:3] \
        if disk is not None else (None, [], None)
    if restored:
        prompt_disk.adopt(cache.owners, cache.pinned, prompt_disk.insert(
            cache.lru, model_key, restored), shared=cache.shared)

    def save_disk(only_new: bool = False, select=None):
        if disk_key is None:
            return
        try:
            cache.live()                    # prunes the side map
            # no sweep of its own: rank 0's saves sweep and name what they
            # delete (a drop_files op), so every rank keeps the same files
            if store is not None:
                # its layers only; entry.json waits for the commit op
                store.save(cache.lru, owners=cache.owners,
                           shared=cache.shared, only_new=only_new,
                           select=select, commit=False, sweep_after=False)
                return
            prompt_disk.save(cache.lru, disk_key, owners=cache.owners,
                             shared=cache.shared,
                             only_new=only_new, select=select,
                             sweep_after=False)
        except Exception:  # never stops a rank (logged)
            logger.exception("rank %d: saving the prompt cache failed",
                             link.rank)
    mark = Mark(working_set)
    #: the prefill chunk rank 0 fitted each row not yet prefilled at (the
    #: admit and chunk ops): a rank prefilling in a different number of
    #: chunks deadlocks
    chunks: dict = {}
    ex: LocalExecutor | None = None
    last: dict = {}
    events: list = []
    steps = mismatches = 0

    def executor() -> LocalExecutor:
        nonlocal ex
        if ex is None:
            gen = MTPBatchGenerator(
                model, None, stats={}, vision=vision, why=why,
                completion_batch_size=completion_batch_size,
                prefill_step_size=prefill_step_size, stream=stream)
            from . import pipeline as PL
            if drafting and block:
                gen.follow_block(block, outputs)
            if split == "pipeline":
                PL.silence(gen)
            elif drafting:
                gen.mirror_hidden()
            PL.coordinate(gen, link.group, drafting=drafting)
            ex = LocalExecutor(gen)
        return ex

    from knurlogic.engine.runtime.cooling import Cooling
    cool = Cooling()
    while True:
        # the operator's temperature limit, before this step's exchange: a
        # pause here holds rank 0 (and any other follower) waiting on the
        # exchange, outside a step, so the page never reads it as a stall
        # (cluster/jobs.Watch counts only busy ranks)
        cool()
        _, data = link.exchange(mark.over(), None)
        plan = P.decode(data) if data else {"ops": []}
        halt = park = False
        for op in plan.get("ops", []):
            kind = op["op"]
            if kind == "park":
                park = halt = True
            elif kind == "admit":
                uid = _admit(op, cache, model_key, tokenizer, vision,
                             executor)
                chunks[uid] = int(op["chunk"])
            elif kind == "chunk":
                chunks[op["uid"]] = int(op["chunk"])
            elif kind == "remove":
                if ex is not None:
                    ex.remove(op["uids"])
                for u in op["uids"]:
                    chunks.pop(u, None)
            elif apply_cache_op(op, cache, model_key, last, save_disk,
                                prompt_location.fallback() / prompt_disk.key_id(
                                    disk_key) if disk_key else None,
                                disk_key, store=store, link=link):
                pass
            elif kind == "set":
                apply_set(op, link.rank)
            elif kind == "reset":
                if ex is not None:
                    ex.close()
                ex = None
                chunks.clear()
                if vision is not None:
                    vision.clear()
                halt = True
            elif kind == "stop":
                if ex is not None:
                    ex.close()
                logger.info("rank %d: stopped by rank 0 after %d steps "
                            "(%d token mismatches)", link.rank, steps,
                            mismatches)
                return steps
        # the last step's events hold its checkpoint and finished caches:
        # not kept through a removal or a park, which nothing steps past
        last, events = {}, []
        if park:
            # nothing runs: a transient measured under load is not the
            # margin an idle rank holds back (it pinned a pipeline's
            # over-limit above zero after one long prefill, refusing every
            # request, 16 tokens or 40k)
            mark.spike = 0
            link.sleep()
        if halt:
            continue
        e = executor()
        b = e.gen._batch
        mismatches += _take_rank_0_tokens(b, plan.get("tokens") or [],
                                          split, link.rank)
        nxt = e.next_admission()
        if nxt is not None:
            e.set_chunk(chunks.pop(nxt, prefill_step_size))
        watch.begin()
        events = mark.around(e.step, prefill=nxt is not None)
        steps += 1
        watch.end(steps)
        for ev in events:
            if isinstance(ev, Checkpoint):
                last[("checkpoint", ev.uid)] = (ev.tokens, ev.cache)
            elif isinstance(ev, Finished):
                last[("finished", ev.uid)] = (ev.tokens, ev.cache)


def _admit(op: dict, cache, model_key, tokenizer, vision, executor) -> int:
    """Admit rank 0's prompt here as rank 0 did -- the same prompt cache
    hit, the same uid -- and return the uid. A difference is a Desync."""
    from knurlogic.engine.runtime.control_tokens import control_machine
    prompt = op["prompt"]
    if op["images"]:
        if vision is None:
            raise Desync("rank 0 admitted a prompt with images; "
                         "this rank bound no vision family")
        vision.add_refs(op["refs"])
        prompt = P.key_from_wire(prompt, op["images"], op["refs"])
        at, segs = op["hit"], []
        for sg in op["segs"]:
            segs.append(prompt[at:at + len(sg)])
            at += len(sg)
        op = dict(op, segs=segs)
    c, rest = cache.fetch(model_key, prompt)
    if len(prompt) - len(rest) != op["hit"]:
        raise Desync(f"prompt cache hit {len(prompt) - len(rest)} "
                     f"here, {op['hit']} on rank 0")
    procs = []
    if op["penalties"]:
        from mlx_lm.sample_utils import make_logits_processors
        procs = make_logits_processors(**op["penalties"])
    if op.get("loop"):
        from knurlogic.engine.runtime.thinking_loop import processor
        procs.append(processor(tokenizer, op["initial"], op["loop"]))
    sm, _ = control_machine(tokenizer, op["initial"])
    uid = executor().insert(Admission(
        segments=op["segs"], max_tokens=op["max_tokens"],
        cache=c, prefix=prompt[:op["hit"]],
        sampling=op["sampling"], processors=procs,
        state_machine=sm))
    if uid != op["uid"]:
        raise Desync(f"admitted as {uid}, rank 0 has {op['uid']}")
    return uid


def _take_rank_0_tokens(b, toks: list, split: str, rank: int) -> int:
    """Set the batch's next tokens to rank 0's (`toks`: [(uid, token)]);
    the rows must be the same. Returns how many of this rank's own differed
    (a pipeline rank samples nothing of its own, so none)."""
    if [int(u) for u in b.uids] != [u for u, _ in toks]:
        raise Desync(f"batch rows {list(b.uids)} here, "
                     f"{[u for u, _ in toks]} on rank 0")
    if not toks:
        return 0
    theirs = [t for _, t in toks]
    differ = 0
    if split != "pipeline":
        mine = b.t1.tolist()
        differ = sum(a != c for a, c in zip(mine, theirs))
        if differ:
            logger.warning("rank %d: %d token(s) differ from rank 0's; "
                           "rank 0's are used", rank, differ)
    b.t1 = mx.array(theirs, dtype=mx.int32)
    return differ


def serve_follower(path: str, *, link_kind: str, working_set: int,
                   prompt_cache_size: int, completion_batch_size: int,
                   prefill_step_size: int,
                   executes_artifact_code: bool = False,
                   split: str = "tensor", pipeline: dict | None = None,
                   draft: bool = True, kv_bits: int | None = None,
                   rounding: dict | None = None) -> int:
    """A rank >= 1 from start to stop: join, load its shard, follow.
    `pipeline`: agree()'s keyword arguments for a pipeline split.
    `rounding`: engine/matmul_padding.resolve(...) for this job."""
    from knurlogic.engine.runtime.model_host import ModelHost
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    _stop_load_on_sigterm(0)
    link = init(link_kind)
    if split == "pipeline":
        from . import pipeline as PL
        shares = PL.agree(link.group, **(pipeline or {}))
        logger.info("pipeline  rank %s: %s", link.rank, shares["reason"])
        def cut(m):
            return PL.split(m, link.group, shares["bounds"])
        cut_config = None
    else:
        def cut(m):
            return shard(m, link.group)

        def cut_config(p):
            return load_config(p, link.group)
    # a follower never loads the MTP head: rank 0 drafts, and tells this
    # rank whether it does (HeadAgreement)
    heads = HeadAgreement(link)
    layout = {"split": split, "world": link.size, "rank": link.rank}
    if split == "pipeline":
        layout["bounds"] = [list(b) for b in shares["bounds"]]
    # nor the vision tower: rank 0 encodes; this rank embeds its rows with
    # the family's own code (engine.vision.request.MirrorVision)
    host = ModelHost(draft=False,
                     executes_artifact_code=executes_artifact_code,
                     shard=cut, shard_config=cut_config, vision=True,
                     tower=False, load_wait_s=3600.0,
                     head_agree=heads, kv_bits=kv_bits,
                     rounding=rounding)
    host.cache_layout = layout
    disk: list = [None, [], None]

    def restore_disk():
        # the same point as rank 0's Scheduler._restore_disk: collectives
        # in the same order (the per-split vote, then the per-layer one)
        from knurlogic.engine.prompt_cache import disk as prompt_disk
        from knurlogic.engine.prompt_cache import layers, memory
        # KNURLOGIC_PROMPT_CACHE_REUSE off: nothing read, the votes still
        # run (rank 0 decides the same: the setting is ring-wide)
        reuse = memory.reuse_on()
        try:
            key = prompt_disk.host_key(host)
            got = prompt_disk.read(key, prompt_disk.candidates(
                key, prompt_cache_size, sweep_first=False)) \
                if key is not None and reuse else []
        except Exception:  # a restore that fails is a miss (logged)
            logger.exception("rank %d: reading the saved prompt cache "
                             "failed", link.rank)
            key, got = None, []
        if not prompt_disk.agree(link, [g[0] for g in got]):
            got = []
        store = None
        try:
            store = layers.Store.for_host(host)
        except Exception:  # no store is a miss (logged)
            logger.exception("rank %d: no per-layer prompt cache store",
                             link.rank)
        if layers.uses_layers(host):
            got = got + layers.restore(prompt_cache_size if reuse else 0,
                                       store, link=link)
        disk[:] = [key, got, store]
    host.after_bind = restore_disk
    host.load(path)
    if host.state != "ready":
        raise RuntimeError(f"rank {link.rank} could not load {path}: "
                           f"{host.error}")
    logger.info("rank %d: %s loaded, %.1f GiB active", link.rank, path,
                mx.get_active_memory() / GIB)
    from .marker import after_load
    after_load()
    drafting = bool(heads and heads.leader)
    from knurlogic.engine.model import state
    try:
        return follow(host.model, host.tokenizer, host.model_key, link,
                      vision=state.VISION.get("serve"),
                      prompt_cache_size=prompt_cache_size,
                      completion_batch_size=completion_batch_size,
                      prefill_step_size=prefill_step_size,
                      working_set=working_set, split=split,
                      drafting=drafting,
                      block=heads.block if drafting else 0,
                      outputs=tuple(heads.outputs) if drafting else (),
                      disk=tuple(disk),
                      why=("rank 0 drafts; this rank runs its verify steps"
                           if drafting else "rank 0 does not draft"))
    except Exception as e:
        from knurlogic.engine.runtime.scheduler import ring_error
        if not ring_error(e):
            raise
        # rank 0 is gone (exited, killed, or its machine down): nothing
        # more can arrive. One error line and a non-zero exit, not a
        # traceback or an abort.
        logger.error("rank %d: lost the ring to rank 0 after step %d "
                     "(%s); leaving", link.rank, link.step, e)
        raise SystemExit(1) from None


class HeadAgreement:
    """ModelHost's `head_agree` on a split model, on every rank after its
    load: rank 0's answer (it bound a head, or not) told to every rank.
    Only rank 0 holds one; `leader` is what a follower's Coord needs
    (every rank makes B1 / BA, or none does). A block head (DSpark) also
    tells its `block` size and the layers whose outputs it reads
    (`outputs`): a follower runs the block loop's steps, and on a
    pipeline carries those outputs on to rank 0 (pipeline.carry)."""

    #: the most layer outputs a block head may read (a fixed broadcast)
    MAX_OUTPUTS = 16

    def __init__(self, link: Link):
        self.link = link
        self.leader = False
        self.block = 0
        self.outputs: list[int] = []

    def __call__(self, has: bool, head=None) -> bool:
        k = int(getattr(head, "block_size", 0) or 0) if has else 0
        outs = [int(i) for i in getattr(head, "targets", ())] if k else []
        if len(outs) > self.MAX_OUTPUTS:
            # told as no head (raising here would leave the other ranks
            # in the all_gather)
            logger.warning("a block head reading %d layer outputs; the "
                           "broadcast holds %d: not drafting on this split",
                           len(outs), self.MAX_OUTPUTS)
            has, k, outs = False, 0, []
        row = [int(bool(has)), k, len(outs)] + outs + \
            [0] * (self.MAX_OUTPUTS - len(outs))
        # each rank gets here when ITS load is done: line them up first
        got = self.link.gather_ints(row)[0]       # rank 0's
        self.leader = bool(got[0])
        self.block = int(got[1])
        self.outputs = [int(i) for i in got[3:3 + int(got[2])]]
        return self.leader
