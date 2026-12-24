"""The scheduler on the tiny model: requests in, deltas and usage out, on
its own thread. A stand-in tokenizer renders messages as token ids, so the
test is about scheduling, not templates."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

mx = pytest.importorskip("mlx.core")

from test_batch_drafting import _tiny

from knurlogic.engine.runtime import memory_guard as MG

EOT = 3


class Detok:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tokens, self.text, self.offset = [], "", 0

    def add_token(self, t):
        self.tokens.append(t)
        self.text += f"<{t}>"

    def finalize(self):
        pass

    @property
    def last_segment(self):
        seg, self.offset = self.text[self.offset:], len(self.text)
        return seg


class Tok:
    """Messages are strings of space-separated ids; the 'template' joins
    them. 'FAIL' in a message cannot render."""
    eos_token_ids = [EOT]
    has_thinking = False
    has_tool_calling = False
    has_chat_template = True
    tool_parser = None

    def __init__(self, prompts):
        self.prompts = prompts

    @property
    def detokenizer(self):
        return Detok()

    def convert_ids_to_tokens(self, t):
        return f"<{t}>"

    def encode(self, s, add_special_tokens=True):
        return [int(x) for x in s.split()]

    def apply_chat_template(self, messages, add_generation_prompt=True,
                            tokenize=True, **kw):
        out = []
        for m in messages:
            if "FAIL" in m["content"]:
                raise ValueError("cannot render")
            out += self.encode(m["content"])
        return out


class Host:
    state = "ready"
    error = ""

    def __init__(self, model, tok):
        self.model, self.tokenizer = model, tok
        self.model_key = ("tiny", None, None)

    def expect(self, path):
        pass


@pytest.fixture(scope="module")
def sched():
    """One scheduler for the module, never stopped: the test owns the tiny
    model, and arrays the scheduler thread made inside it (rope tables,
    caches) must not be freed after that thread has ended -- MLX segfaults.
    A real server's stop() unloads on the thread instead."""
    from knurlogic.engine.mtp import binding
    from knurlogic.engine.runtime.scheduler import Scheduler
    model, head, prompts = _tiny(512)
    # everything evaluated here: MLX streams are per thread, and a lazy
    # array made on this one cannot be evaluated on the scheduler's
    from mlx import nn
    mx.eval([v if isinstance(v, mx.array) else v.parameters()
             for v in vars(head).values()
             if isinstance(v, (mx.array, nn.Module))])
    binding.DRAFT.update(head=head, on=True)
    s = Scheduler(Host(model, Tok(prompts)), prefill_step_size=16).start()
    s.prompts = prompts
    yield s
    binding.DRAFT.update(head=None, on=False)


def _job(ids, **kw):
    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime.scheduler import Job
    msg = " ".join(str(i) for i in ids) if not isinstance(ids, str) else ids
    return Job(P.ChatRequest(messages=[{"role": "user", "content": msg}]),
               P.PromptArgs(), **kw)


def _collect(job, timeout=60):
    text, end = "", time.time() + timeout
    while time.time() < end:
        kind, val = job.outbox.get(timeout=timeout)
        if kind == "delta":
            text += val.content
        elif kind == "done":
            return text, val
        elif kind == "error":
            return None, val
    raise TimeoutError


def test_requests_run_concurrently_and_report_usage(sched):
    jobs = [sched.submit(_job(p, max_tokens=12)) for p in sched.prompts]
    for j, p in zip(jobs, sched.prompts):
        text, usage = _collect(j)
        assert text and usage["prompt_tokens"] == len(p)
        assert usage["completion_tokens"] <= 12
        assert usage["total_tokens"] == len(p) + usage["completion_tokens"]



def test_a_thinking_loop_breaker_rides_the_row(sched):
    """reasoning_loop builds the row's LoopNudge (runtime/thinking_loop),
    which writes its report; this template never thinks, so it acts on
    nothing and the text is what the row writes without it."""
    plain, _ = _collect(sched.submit(_job(sched.prompts[0], max_tokens=12)))
    report: dict = {}
    job = _job(sched.prompts[0], max_tokens=12,
               loop={"nudge": "7", "halt_after": 1, "report": report})
    text, _ = _collect(sched.submit(job))
    assert text == plain
    assert report == {"nudges": 0, "halted": False, "loops": []}

def test_a_seed_under_concurrent_load_equals_it_alone(sched):
    s = {"temp": 1.0, "seed": 11}
    alone, _ = _collect(sched.submit(_job(sched.prompts[0], max_tokens=16,
                                          sampling=s)))
    others = [sched.submit(_job(p, max_tokens=16, sampling={"temp": 1.0}))
              for p in sched.prompts[1:]]
    again = sched.submit(_job(sched.prompts[0], max_tokens=16, sampling=s))
    got, _ = _collect(again)
    for o in others:
        _collect(o)
    assert got == alone


def test_a_failing_request_beside_a_working_one(sched):
    bad = sched.submit(_job("FAIL"))
    good = sched.submit(_job(sched.prompts[1], max_tokens=6))
    _, err = _collect(bad)
    assert "render" in str(err)
    text, usage = _collect(good)
    assert text and usage["completion_tokens"] == 6


def test_a_stop_string_ends_the_answer_and_frees_the_row(sched):
    free, _ = _collect(sched.submit(_job(sched.prompts[0], max_tokens=10)))
    cut = free.index(">", free.index(">") + 1) + 1       # after 2 tokens
    stop = free[cut:cut + 4]
    text, usage = _collect(sched.submit(_job(sched.prompts[0], max_tokens=10,
                                             stops=[stop])))
    assert text == free[:cut] and stop not in text
    assert sched.width == 0


def test_a_cancelled_request_frees_its_row(sched):
    j = sched.submit(_job(sched.prompts[2], max_tokens=5000))
    kind, _ = j.outbox.get(timeout=60)
    j.cancel()
    for _ in range(100):
        if sched.width == 0:
            break
        time.sleep(0.05)
    assert sched.width == 0


def test_a_shared_prefix_is_reused_from_the_prompt_cache(sched):
    p = sched.prompts[2]
    first = sched.submit(_job(p, max_tokens=4))
    _collect(first)
    second = sched.submit(_job([*p, 5, 6, 7], max_tokens=4))
    _, usage = _collect(second)
    # the checkpoint at the prompt less its last token (fed as its own
    # segment) is the nearest entry
    assert usage["prompt_tokens_details"]["cached_tokens"] == len(p) - 1


def test_prompt_logprobs_cap_the_cache_hit_before_the_scored_tail(sched):
    """The same prompt again with prompt_logprobs N: the cache serves at
    most the tokens before the scoring forward (n-1-N), so the tail is
    recomputed; its scores arrive as one delta before the reply."""
    p, k = sched.prompts[2], 10
    _collect(sched.submit(_job(p, max_tokens=4)))
    job = sched.submit(_job(p, max_tokens=4, prompt_logprobs=k))
    first, scored = None, []
    while True:
        kind, val = job.outbox.get(timeout=60)
        if kind == "delta":
            if val.prompt_logprobs:
                assert first is None, "scores after the reply began"
                scored += val.prompt_logprobs
            elif first is None and (val.content or val.reasoning):
                first = val
        elif kind == "done":
            usage = val
            break
        else:
            assert kind == "progress", val
    assert [t for t, _, _ in scored] == p[-k:]
    assert all(lp <= 0 for _, lp, _ in scored)
    assert usage["prompt_tokens_details"]["cached_tokens"] <= len(p) - 1 - k


def test_prompt_logprobs_not_shorter_than_the_prompt_is_refused(sched):
    from knurlogic.engine.runtime import prompt as P
    p = sched.prompts[1]
    _, err = _collect(sched.submit(_job(p, max_tokens=2,
                                        prompt_logprobs=len(p))))
    assert isinstance(err, P.PromptError) and "prompt_logprobs" in str(err)


def test_prompt_logprobs_on_a_split_model_is_refused():
    from types import SimpleNamespace

    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime.scheduler import Scheduler
    split = SimpleNamespace(tensor=object())
    with pytest.raises(P.PromptError, match="split"):
        Scheduler._reusable(split, _job([1, 2, 3], prompt_logprobs=1),
                            [1, 2, 3])
    whole = SimpleNamespace(tensor=None)
    assert Scheduler._reusable(whole, _job([1], prompt_logprobs=2),
                               [1, 2, 3, 4]) == [1]


def test_memory_past_the_limit_empties_the_prompt_cache_then_stops_the_newest():
    """A step that outgrows the working set aborts the process in Metal, so
    the scheduler gives up the prompt cache first, then the newest rows,
    each with an OutOfMemory -- and keeps new requests waiting."""
    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime.memory_guard import OutOfMemory
    from knurlogic.engine.runtime.scheduler import Job, Scheduler, _Row
    from knurlogic.machine.units import GIB

    class Cache:
        nbytes = 6 * GIB

        def trim_to(self, n):
            freed = self.nbytes - n
            self.nbytes = n
            mem["active"] -= freed

    class Ex:
        removed = []

        def remove(self, uids):
            self.removed += uids
            mem["active"] -= 5 * GIB * len(uids)

    mem = {"active": 110 * GIB}
    s = Scheduler(Host(None, Tok({})), working_set_bytes=105 * GIB)
    s._margin = lambda *a, **k: 5 * GIB  # measured: margin 5, limit 100
    s.cache, s._ex = Cache(), Ex()
    s._active = lambda: mem["active"]
    s._release = lambda: None
    jobs = {uid: Job(P.ChatRequest(), P.PromptArgs()) for uid in (1, 2, 3)}
    s._rows = {uid: _Row(j, None, []) for uid, j in jobs.items()}
    assert not s._room_to_admit()
    s._guard_memory()
    # 10 GiB over: the whole 6 GiB cache goes (over + a margin), then the
    # newest row; the older two keep running
    assert s.cache.nbytes == 0
    assert s._ex.removed == [3] and sorted(s._rows) == [1, 2]
    kind, err = jobs[3].outbox.get_nowait()
    assert kind == "error" and isinstance(err, OutOfMemory)
    assert jobs[1].outbox.empty() and jobs[2].outbox.empty()
    assert mem["active"] <= 100 * GIB


def test_the_guard_trims_the_cache_by_the_overage_not_a_margin_more():
    """The limit already leaves a step's margin: 10 GiB over with a 20 GiB
    cache gives up 10, not 10 + the margin."""
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB

    class Cache:
        nbytes = 20 * GIB

        def trim_to(self, n):
            mem["active"] -= self.nbytes - n
            self.nbytes = n

    mem = {"active": 105 * GIB}
    s = Scheduler(Host(None, Tok({})), working_set_bytes=100 * GIB)
    s._margin = lambda *a, **k: 5 * GIB  # margin 5, limit 95
    s.cache = Cache()
    s._active = lambda: mem["active"]
    s._release = lambda: None
    s._guard_memory()
    assert s.cache.nbytes == 10 * GIB and mem["active"] == 95 * GIB


def test_out_of_memory_is_a_503_to_retry():
    from knurlogic.engine.runtime.memory_guard import OutOfMemory
    from knurlogic.interfaces.http.openai import status_of
    e = status_of(OutOfMemory("stopped"))
    assert e.status == 503 and e.code == "insufficient_memory"


def test_a_prompt_that_would_not_fit_waits_or_is_refused_not_admitted():
    """A row prefills whole inside one step, so a long prompt must fit
    before it is admitted: the prompt cache gives way; if only one copy of
    its cache fits it goes in lean (no checkpoints); else it waits for
    running rows, or with none running it is refused."""
    import pytest

    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB

    class Cache:
        nbytes = 4 * GIB

        def trim_to(self, n):
            mem["active"] -= self.nbytes - n
            self.nbytes = n

    mem = {"active": 95 * GIB}
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=105 * GIB)
    s._margin = lambda *a, **k: 5 * GIB  # measured: margin 5, limit 100
    s.cache = Cache()
    s._active = lambda: mem["active"]
    s._release = lambda: None

    def kv(n):   # 64 MiB of fixed state, 1 MiB per token
        return [type("KV", (), {"nbytes": 64 * 2**20 + n * 2**20})()]
    s._learn(list(range(512)), kv(512))
    s._learn(list(range(4096)), kv(4096))
    assert s._kv == (64 * 2**20, 2**20)          # fixed + slope, not a ratio
    # 5 GiB free under the limit; 1024 tokens x2 = ~2.1 GiB: full
    assert s._make_room(1024) == "full" and s.cache.nbytes == 4 * GIB
    # 3072 x2 = ~6.1 GiB: the cache gives up what it takes, still full
    assert s._make_room(3072) == "full" and s.cache.nbytes < 4 * GIB
    # 7000 tokens: twice (13.8) never fits, so nothing is evicted for it;
    # once (6.9) does with the cache giving up only what that takes: lean
    held = s.cache.nbytes
    assert s._make_room(7000) == "lean" and 0 < s.cache.nbytes < held
    # 16000 tokens do not fit at all: with a row running it waits ...
    s._rows = {1: S._Row(S.Job(P.ChatRequest(), P.PromptArgs()), None, [])}
    with pytest.raises(MG.Wait):
        s._make_room(16000)
    # ... with none it is refused, and says why
    s._rows = {}
    with pytest.raises(MG.OutOfMemory, match="16000 tokens"):
        s._make_room(16000)


def test_one_length_prices_a_hybrids_fixed_state_once():
    """Short runs alone: the recurrent layers (cannot trim) are fixed state,
    not bytes per token -- the ratio at one length priced a 24k prompt at
    4x its measured cache and refused it (GLM-5.3 Flash, drafting, M4)."""
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=105 * GIB)

    class Rec:                                     # deltanet: 512 MiB
        nbytes = 512 * 2**20
        def is_trimmable(self): return False

    class KV:
        def __init__(self, n): self.nbytes = n * 2**10
        def is_trimmable(self): return True

    s._learn(list(range(1000)), [Rec(), KV(1000)])
    assert s._kv == (512 * 2**20, 2**10)
    assert s._cost(24000, 1) == 512 * 2**20 + 24000 * 2**10


def test_a_cache_that_could_never_make_room_is_not_evicted():
    """Two copies that would not fit with the prompt cache empty evict
    nothing: the lean admission that follows keeps the entries it (or the
    next request) could hit."""
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB

    class Cache:
        nbytes = 1 * GIB

        def trim_to(self, n):
            mem["active"] -= self.nbytes - n
            self.nbytes = n

    mem = {"active": 97 * GIB}
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=105 * GIB)
    s._margin = lambda *a, **k: 5 * GIB  # limit 100: 3 GiB free
    s.cache = Cache()
    s._active = lambda: mem["active"]
    s._release = lambda: None
    s._kv = (0.0, float(2**20))                    # 1 MiB per token
    assert s._make_room(2500) == "lean"            # 2x5 > 3+1; 2.5 <= 3
    assert s.cache.nbytes == 1 * GIB


def test_the_step_margin_is_measured_not_published():
    """The decode step's measured transient at the context it spans, with
    a quarter again -- never below 5% of the working set."""
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    s = Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    assert s._margin() == 6 * GIB                 # the floor: 5%
    peak = {"v": 0}
    s._active = lambda: 100 * GIB
    _rows_of(s, 20_000)
    import mlx.core as mx
    real = mx.get_peak_memory
    try:
        mx.get_peak_memory = lambda: peak["v"]
        peak["v"] = 102 * GIB
        s._measure(100 * GIB, 20_000)
        assert s._margin() == 6 * GIB              # 2.5 GiB is under it
        peak["v"] = 108 * GIB
        s._measure(100 * GIB, 20_000)
        assert s._margin() == 10 * GIB             # 8 GiB spike x 1.25
        peak["v"] = 101 * GIB                      # a smaller one: kept max
        s._measure(100 * GIB, 20_000)
        assert s._limit() == 110 * GIB
    finally:
        mx.get_peak_memory = real
    s._rows = {}
    assert s._margin() == 6 * GIB                  # idle: no step to run


def _rows_of(s, *contexts):
    """Running rows spanning these contexts (the margin reads only them)."""
    from knurlogic.engine.runtime import scheduler as S
    job = lambda n: type("J", (), {"prompt_tokens": n})()
    s._rows = {i: S._Row(job(n), None, []) for i, n in enumerate(contexts)}


def _samples(**lines):
    """{"decode"/"prefill": [(x, bytes), ...]} as _measure keeps them."""
    import math
    return {k: {int(math.log2(x) * 8): (x, y) for x, y in pts}
            for k, pts in {"decode": [], "prefill": [], **lines}.items()}


def test_the_margin_follows_the_context_the_step_will_span():
    """The 27B on an M3 Ultra: the transient grew 1.58 -> 3.39 GiB as
    four agents' prompts grew, and the first step at a longer context than
    any measured ran past a margin the shorter ones had set."""
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    s = Scheduler(Host(None, Tok({})), working_set_bytes=80 * GIB)
    s._tx = _samples(decode=[(10_000, 1 * GIB), (50_000, 3 * GIB)])
    _rows_of(s, 50_000)
    assert s._margin() == 4 * GIB                 # 3.75 under the floor
    _rows_of(s, 60_000, 30_000)                  # 90k: 3 + 40k x 1/20k
    assert s._transient(90_000) == 5 * GIB
    assert s._margin() == int(6.25 * GIB)
    _rows_of(s, 20_000)                          # between the samples
    assert s._transient(20_000) == int(1.5 * GIB)
    assert s._margin() == 4 * GIB


def test_one_context_measured_scales_the_transient_in_proportion():
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    s = Scheduler(Host(None, Tok({})), working_set_bytes=200 * GIB)
    s._tx = _samples(decode=[(40_000, 2 * GIB)])
    assert s._transient(100_000) == 5 * GIB       # the safe side
    assert s._transient(20_000) == 1 * GIB        # and below it


def test_measure_records_the_transient_against_its_context():
    import mlx.core as mx

    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    s = Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    s._active = lambda: 100 * GIB
    real = mx.get_peak_memory
    try:
        mx.get_peak_memory = lambda: 101 * GIB
        s._measure(100 * GIB, 20_000, 2048)       # a prefill at 2048
        mx.get_peak_memory = lambda: 103 * GIB
        s._measure(100 * GIB, 60_000, 2048)
        mx.get_peak_memory = lambda: int(100.5 * GIB)
        s._measure(100 * GIB, 70_000)            # a decode step: small
    finally:
        mx.get_peak_memory = real
    assert s._tx == _samples(prefill=[(80_000, GIB), (240_000, 3 * GIB)],
                             decode=[(70_000, GIB // 2)])
    # a prefill at chunk 512 of the 60k context reads x = 60k: below
    # the samples, on the line through them (and the proportion)
    assert s._transient(60_000, 512) == int(0.75 * GIB)
    assert s._transient(60_000, 2048) == 3 * GIB
    assert s._transient(60_000) == GIB // 2 * 60 // 70     # decode


def test_other_processes_gpu_memory_comes_off_the_working_set():
    """iogpu.wired_limit_mb caps every process's GPU memory together."""
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    seen = {"v": 50 * GIB}
    s = Scheduler(Host(None, Tok({})), working_set_bytes=100 * GIB,
                  gpu_in_use=lambda: seen["v"])
    s._local_active = lambda: 45 * GIB
    s._cached = lambda: 2 * GIB
    assert s._limit() == 100 * GIB - 3 * GIB - 5 * GIB
    seen["v"] = 47 * GIB                         # they let go: the most
    s._others_at = 0.0                           # recent readings rule
    assert s._others_bytes() == 3 * GIB


def test_mlx_buffer_cache_is_cleared_before_a_step_it_would_crowd():
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    s = Scheduler(Host(None, Tok({})), working_set_bytes=100 * GIB)
    freed = []
    s._active = s._local_active = lambda: 94 * GIB
    s._cached = lambda: 0 if freed else 3 * GIB
    s._release = lambda: freed.append(1)
    _rows_of(s, 1000)
    s._guard_memory()                            # 94 + 3 over a 95 limit
    assert freed == [1]


def test_the_buffer_cache_is_capped_to_the_room_a_step_leaves():
    """mlx's freed-buffer cache refills while a step runs, on top of the
    active memory the limit counts: before each step it is capped to the
    working set less others, active memory and the step's margin. A 27B
    with 32 long-thinking rows at its limit, 4 GiB cached and 3 GiB of
    others' on an 84 GiB working set aborted Metal on the next step."""
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    s = Scheduler(Host(None, Tok({})), working_set_bytes=100 * GIB,
                  gpu_in_use=lambda: 93 * GIB)
    caps = []
    s._set_cache_cap = caps.append
    s._release = lambda: None
    s._cached = lambda: 0
    s._local_active = s._active = lambda: 90 * GIB
    _rows_of(s, 1000)
    s._guard_memory()            # 100 - 3 others - 90 active - 5 margin
    assert caps == [2 * GIB]
    s._local_active = s._active = lambda: 92 * GIB
    s._guard_memory()            # at the limit: no room left for a cache
    assert caps[-1] == 0


def test_the_cache_cap_holds_the_step_that_aborted_a_35b(monkeypatch):
    """2026-11-23, 0.1.8: the 35B q8 with MTP and ~8 long rows aborted
    Metal (kIOGPUCommandBufferCallbackErrorOutOfMemory) three times. The
    reconstruction: 84 GiB working set, 1.3 GiB others', a 5 GiB margin,
    74 GiB active and a 4 GiB buffer-cache limit. Capped to the room
    left (3.7 GiB) the step ends at the limit; a full 4 GiB cache would
    run it 0.3 GiB past."""
    from knurlogic.engine.model import loading
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    others, active, cache_limit = int(1.3 * GIB), 74 * GIB, 4 * GIB
    s = Scheduler(Host(None, Tok({})), working_set_bytes=84 * GIB,
                  gpu_in_use=lambda: others + active)
    s._local_active = s._active = lambda: active
    s._cached = lambda: 0
    s._release = lambda: None
    _rows_of(s, 1000)
    s._tx = _samples(decode=[(1000, 4 * GIB)])   # margin: 4 * 1.25 = 5
    assert s._margin() == 5 * GIB
    limit = s._limit()
    assert limit == 84 * GIB - others - 5 * GIB          # 77.7 GiB
    caps = []
    monkeypatch.setattr(loading, "_cache_setter", lambda: caps.append)
    monkeypatch.setitem(loading.CACHE_LIMIT, "bytes", cache_limit)
    s._guard_memory()
    assert caps == [limit - active]                      # 3.7 GiB
    assert active + caps[-1] <= limit                    # the step holds
    assert s._rows                                       # nothing stopped
    # without the cap the cache refills to its limit during the step
    assert active + cache_limit > limit                  # 78.0: aborts


def test_cap_cache_never_raises_the_limit_that_was_set(monkeypatch):
    from knurlogic.engine.model import loading
    got = []
    monkeypatch.setattr(loading, "_cache_setter", lambda: got.append)
    monkeypatch.setitem(loading.CACHE_LIMIT, "bytes", None)
    loading.cap_cache(1 << 30)
    assert got == []                     # never set: left as mlx has it
    loading.set_cache_limit(4)
    loading.cap_cache(1 << 30)
    loading.cap_cache(10 << 30)
    assert got == [4 << 30, 1 << 30, 4 << 30]
    assert loading.CACHE_LIMIT["bytes"] == 4 << 30


def test_an_admission_is_priced_as_the_copies_the_engine_makes():
    """Measured on the 27B (M3 Ultra; mlx active memory around each
    admission): 24.6k tokens segmented [8223, 16357, 1, 1] beside a running
    row grew memory 7.27 GiB; 41.0k tokens with a 24.6k hit, 7.96 alone
    and 10.65 beside a row. Priced as a row and one checkpoint they were
    3.4, 5.4 and 5.4."""
    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=84 * GIB)
    s._kv = (153944064.0, 67190.3)                # as learned there
    row = S._Row(S.Job(P.ChatRequest(), P.PromptArgs()), None, [])
    cks = S._checkpoints([[0] * 8223, [0] * 16357, [0], [0]], 24582, 0)
    assert cks == [8223, 24580, 24581]
    s._rows = {1: row}
    assert abs(s._need(24582, cks) / GIB - 7.27) < 0.15
    cks = S._checkpoints([[0] * 24581, [0] * 16446, [0], [0]], 41029, 24581)
    assert cks == [41027, 41028]                  # none inside the hit
    assert abs(s._need(41029, cks) / GIB - 10.65) < 0.25
    s._rows = {}
    assert abs(s._need(41029, cks) / GIB - 7.96) < 0.25


def test_a_hit_inside_a_segment_keeps_that_segments_checkpoint():
    from knurlogic.engine.runtime.scheduler import _checkpoints
    segs = [[0] * 100, [0] * 100, [0] * 100]
    assert _checkpoints(segs, 300, 0) == [100, 200]
    assert _checkpoints(segs, 300, 150) == [200]
    assert _checkpoints(segs, 300, 200) == []


def test_397b_on_the_m4_admits_the_prompts_it_refused():
    """An M4 Max: 397B at 106.9 GiB active, a 5.2 GiB measured
    spike, and 31k/20k-token prompts needing ~1 GiB each were refused with
    nothing else running -- the margin was held back twice."""
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    s._margin = lambda *a, **k: int(6.5 * GIB)  # margin 6.5, limit 113.5
    s._active = lambda: int(106.9 * GIB)
    s._release = lambda: None
    s.cache = type("C", (), {"nbytes": 0})()
    s._kv = (0.0, 1.1 * GIB / 31222)             # as measured: 1.1 GiB
    assert s._room_to_admit()
    assert s._make_room(31222) in ("full", "lean")
    assert s._make_room(20577) == "full"


def test_what_was_measured_goes_with_the_model():
    """A 35B's slope must not cost a 397B's prompt."""
    from knurlogic.engine.runtime.scheduler import Command, Scheduler

    class H:
        state, path, error = "ready", "/m/a", ""

        def load(self, p, **k):
            self.path = p
    s = Scheduler(H())
    s._kv, s._samples = (1.0, 2.0), {"lo": (1, 1)}
    s._tx = _samples(prefill=[(4096, 5 << 30)])
    c = Command("load", "/m/b")
    s._commands.put(c)
    s._do_commands()
    assert c.error == "" and s._samples == {}
    assert s._tx == {"decode": {}, "prefill": {}}
    assert s._kv is None          # /m/b has no config to seed from


def test_a_reload_starts_from_the_lines_this_model_measured(
        tmp_path, monkeypatch):
    """A prefill measured near 152k tokens is saved and read back at the
    next load of the same weights: the guard predicts near it, not the
    proportion of the reload's one warm-up sample (48 GiB). Another
    model's identity sees nothing."""
    import mlx.core as mx

    from knurlogic.engine.runtime.scheduler import Command, Scheduler
    from knurlogic.machine.units import GIB
    from knurlogic.tuning import transients
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(transients._DISK, "file", None)
    monkeypatch.setattr("knurlogic.machine.artifact.identity",
                        lambda p: "id-" + Path(p).name)

    class H:
        state, path, error, kv_bits = "ready", "", "", None

        def load(self, p, **k):
            self.path = p
    s = Scheduler(H())
    s._active = lambda: 0

    def step(ctx, nbytes):
        monkeypatch.setattr(mx, "get_peak_memory", lambda: nbytes)
        s._measure(0, ctx, 2048)

    def load(path):
        c = Command("load", path)
        s._commands.put(c)
        s._do_commands()
        assert c.error == ""
    for m in "ab":
        (tmp_path / m).mkdir()
    a = str(tmp_path / "a")
    load(a)
    step(2733, int(1.72 * GIB))
    step(150_000, 4 * GIB)
    load(str(tmp_path / "b"))                  # flushes a's lines
    assert s._tx == {"decode": {}, "prefill": {}}
    monkeypatch.setattr(transients._DISK, "file", None)   # a new process
    load(a)
    step(2733, int(1.72 * GIB))                # the warm-up after reload
    x = s._prefill_x(152_839, 2048)
    assert 4 * GIB <= s._line("prefill", x) < int(4.2 * GIB)
    step(152_839, 5 * GIB)                     # this load still ratchets
    assert s._line("prefill", x) >= 5 * GIB


def test_the_spike_is_what_the_step_did_not_keep():
    """An admission's KV is growth; only the peak above where the step
    ENDED is transient."""
    import mlx.core as mx

    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.machine.units import GIB
    s = Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    s._active = lambda: int(101.5 * GIB)
    real = mx.get_peak_memory
    try:
        mx.get_peak_memory = lambda: 102 * GIB
        s._measure(100 * GIB, 4096, 512)
    finally:
        mx.get_peak_memory = real
    assert s._tx == _samples(prefill=[(4096, GIB // 2)])


def test_a_waiting_prompt_neither_empties_the_cache_nor_blocks_the_line():
    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB

    class Cache:
        nbytes = 2 * GIB

        def trim_to(self, n):
            raise AssertionError("a waiting prompt trimmed the cache")
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=105 * GIB)
    s._margin = lambda *a, **k: 5 * GIB  # limit 100
    s._active = lambda: 95 * GIB
    s.cache = Cache()
    s._kv = (0.0, float(2**20))                   # 1 MiB per token
    big = S.Job(P.ChatRequest(), P.PromptArgs())
    big.prompt_tokens = 20000                     # ~19.5 GiB: cannot fit
    small = S.Job(P.ChatRequest(), P.PromptArgs())
    s._rows = {1: S._Row(S.Job(P.ChatRequest(), P.PromptArgs()), None, [])}
    admitted = []
    s._insert = lambda job: admitted.append(job)
    s._waiting = [big, small]
    s._admit_waiting()
    assert admitted == [small] and s._waiting == [big]


def test_a_held_prompt_waits_for_the_rows_it_found_not_for_newcomers():
    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=105 * GIB)
    s._margin = lambda *a, **k: 5 * GIB  # limit 100
    s._active = lambda: 95 * GIB
    s.cache = type("C", (), {"nbytes": 0})()
    s._kv = (0.0, float(2**20))
    big = S.Job(P.ChatRequest(), P.PromptArgs())
    big.prompt_tokens = 20000
    s._insert = lambda job: None
    row = lambda: S._Row(S.Job(P.ChatRequest(), P.PromptArgs()), None, [])
    s._rows = {1: row()}
    s._waiting = [big]
    s._admit_waiting()
    assert s._waiting == [big] and big.waiting_on == {1}
    s._rows = {2: row()}                          # 1 finished, 2 arrived
    s._waiting = [big]
    s._admit_waiting()
    kind, err = big.outbox.get_nowait()
    assert kind == "error" and isinstance(err, MG.OutOfMemory)
    assert s._waiting == []


def test_usage_says_what_the_request_took(sched):
    """TTFT, prefill and decode rates, measured where the steps run."""
    j = sched.submit(_job(sched.prompts[0], max_tokens=12))
    _text, usage = _collect(j)
    t = usage["knurlogic"]["timing"]
    assert t["ttft_s"] >= t["queue_s"] >= 0
    if usage["completion_tokens"] > 1:
        assert t["decode_tok_s"] > 0


def test_the_context_length_caps_a_request_live(sched, monkeypatch):
    """KNURLOGIC_CONTEXT_LENGTH is a cap, read at each admission: a prompt
    at or over it is refused, max_tokens is trimmed to fit under it."""
    p = sched.prompts[0]
    monkeypatch.setenv("KNURLOGIC_CONTEXT_LENGTH", str(len(p)))
    kind, err = sched.submit(_job(p, max_tokens=12)).outbox.get(timeout=60)
    assert kind == "error" and "context length" in str(err)
    monkeypatch.setenv("KNURLOGIC_CONTEXT_LENGTH", str(len(p) + 3))
    _text, usage = _collect(sched.submit(_job(p, max_tokens=12)))
    assert usage["completion_tokens"] <= 3


def test_nothing_running_nothing_cached_and_no_room_says_restart():
    """Memory held where the server cannot reach it (a pipeline peer's
    stale over-limit, a leak) leaves no room with nothing to free: the
    refusal says to restart, not to send a shorter conversation."""
    import pytest

    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB

    class Cache:
        nbytes = 0

    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=105 * GIB)
    s._margin = lambda *a, **k: 5 * GIB
    s.cache = Cache()
    s._active = lambda: 100 * GIB       # the whole limit, nothing running
    s._kv = (0.0, float(2**20))
    with pytest.raises(MG.OutOfMemory, match="needs a restart"):
        s._make_room(16)


def test_a_refusal_names_every_term_of_the_limit():
    """GLM-5.3-Flash pipeline rank 0, 2026-10-05: working set 120 GiB,
    weights 75.6, others 1.6. The 503 says which term did it; the status
    says when the server cannot admit even a 1k-token prompt."""
    from knurlogic.engine.runtime import scheduler as S
    from knurlogic.interfaces.http.openai import models_document, status_of
    GIB = MG.GIB
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    s._local_active = lambda: int(75.1 * GIB)
    s._cached = lambda: 0
    s._gpu_in_use = lambda: None       # keep the one reading below
    s._others = [int(0.7 * GIB)]
    s._kv = (0.0, 12 * 2**10)           # ~0.4 GiB at 33k tokens
    # one sample (15:07, 3.1 GiB at 2733 tokens, chunk 2048) is carried
    # on in proportion: 37.6 GiB at 33k and chunk 2048, so the chunk
    # shrinks until the step fits instead of a 47 GiB margin's refusal
    s._tx = _samples(prefill=[(2733 * 4, 3368886056)])
    assert s._make_room(33002) == "full"
    assert s._chunk_pick == 1024
    # a server whose weights leave no room still refuses, naming every term
    s._local_active = lambda: int(114 * GIB)
    with pytest.raises(MG.OutOfMemory) as e:
        s._make_room(32994)
    m = e.value.memory
    assert m["working_set"] == 120 * GIB and m["others"] == int(0.7 * GIB)
    assert m["limit"] == m["working_set"] - m["others"] - m["margin"]
    assert m["chunk"] == 128 and m["room"] < 0 and m["need"] > 0
    body = status_of(e.value).body()
    assert body["error"]["memory"]["margin"] == m["margin"]
    # a 1k prompt fits beside the 75.1 GiB of weights
    s._local_active = lambda: int(75.1 * GIB)
    assert s.memory_short() is None
    # with the weights past that limit, the status says so
    s._local_active = lambda: 114 * GIB
    why = s.memory_short()
    assert why.startswith("loaded, no memory for requests: rank 0, limit")
    doc = models_document({"id": "m"}, memory_short=why)
    assert doc["data"][0]["status"] == why
    assert s.requests()["memory_short"] == why


def test_a_sparse_model_keys_its_prefill_by_what_a_chunk_reads():
    """GLM-5.3-Flash split over an M4 Max and an M3 Ultra, 2026-10-06: with
    the latent prefill (glm5_next edit 10) a chunk reads at most index_topk
    keys a query, but the guard keyed the prefill line by the whole context:
    one 2.7k-token warm-up carried in proportion refused a 339k-token prompt
    "even prefilled 128 tokens at a time". Keyed by the model's
    prefill_span, it is admitted at a full chunk; without one, unchanged."""
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB

    def server(model):
        s = S.Scheduler(Host(model, Tok({})), working_set_bytes=120 * GIB)
        # keyed by the whole context, chunk 128 still reads 24.8 GiB of
        # transient (31 with the quarter): the limit leaves 3 GiB beside
        # these 85, under the 3.7 the cache needs -- refused, as it was
        s._local_active = lambda: 85 * GIB
        s._cached = lambda: 0
        s._gpu_in_use = lambda: None
        s._others = [int(0.7 * GIB)]
        s._kv = (0.0, 12 * 2**10)        # ~3.7 GiB at 339k tokens
        s._tx = _samples(prefill=[(2733 * 4, int(3.2 * GIB))])
        return s

    glm = type("M", (), {"prefill_span": staticmethod(
        lambda ctx: min(ctx, 2048) + ctx // 72)})()
    s = server(glm)
    assert s._prefill_x(339141, 2048) == (2048 + 339141 // 72) * 4
    assert s._make_room(339141) == "full"
    assert s._chunk_pick >= 1024
    with pytest.raises(MG.OutOfMemory):        # keyed by the whole context
        server(None)._make_room(339141)
    # the hint is found through the wrappers (Model.language_model)
    wrapped = type("W", (), {"language_model": glm})()
    assert server(wrapped)._prefill_x(339141, 512) == 2048 + 339141 // 72


def test_a_load_saves_the_models_span_beside_lines_saved_without_it(
        tmp_path, monkeypatch):
    """So the room a page shows before the next load is keyed as the guard
    is, for a model measured before spans were saved."""
    from knurlogic.engine.runtime.scheduler import Scheduler
    from knurlogic.tuning import transients
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(transients._DISK, "file", None)
    monkeypatch.setattr("knurlogic.machine.artifact.identity", lambda p: "i")
    path = tmp_path / "m"
    path.mkdir()
    old = _samples(prefill=[(8192, MG.GIB)])
    transients.save(path, "i", transients.variant(None), old)
    model = type("M", (), {"prefill_span": staticmethod(
        lambda ctx: min(ctx, 2048) + ctx // 64)})()
    s = Scheduler(Host(model, Tok({})))
    s._load_lines(str(path))
    assert s._tx == old
    saved = transients.for_model(path)
    assert saved["prefill"] == old["prefill"]
    assert transients.saved_span(saved)(64_000) == 3048


def test_glm_prefill_span_reads_its_config():
    import json
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                           / "support" / "goldens"))
    import build_glm5_next as G

    from knurlogic.engine.families.glm5.architecture.glm5_next import language as L
    from knurlogic.engine.families.glm5.architecture.glm5_next.config import TextConfig
    real = dict(G.CONFIG, index_topk=2048, index_n_heads=32, index_kpool=4,
                num_attention_heads=64, kv_lora_rank=512)
    lm = L.LanguageModel.__new__(L.LanguageModel)
    lm.args = TextConfig.from_dict(json.loads(json.dumps(real)))
    assert lm.prefill_span(1000) == 1000 + 1000 // 72
    assert lm.prefill_span(339141) == 2048 + 339141 // 72
    old = L.EXPANDED_PREFILL
    try:
        L.EXPANDED_PREFILL = True                 # mlx-vlm's path: all of it
        assert lm.prefill_span(339141) == 339141
    finally:
        L.EXPANDED_PREFILL = old


def test_status_names_a_peer_rank_over_its_limit():
    from knurlogic.engine.model import state
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    s._local_active = lambda: 76 * GIB
    s._cached = lambda: 0
    s._kv = (0.0, 12 * 2**10)
    s.tensor = type("T", (), {"peers_over_now": lambda self: 2 * GIB})()
    state.SERVED["ranks"] = [{"rank": 0, "over_limit_bytes": 0},
                             {"rank": 1, "over_limit_bytes": 2 * GIB}]
    try:
        assert s.memory_short() == ("loaded, no memory for requests: "
                                    "rank 1, 2.0 GiB over its limit")
    finally:
        state.SERVED.pop("ranks", None)


def _glm_flash_ring(peer_over):
    """GLM-5.3-Flash pipeline, 2026-10-05: rank 0 an M4 (working set 120
    GiB, 77.6 active, others 0.8), rank 1 an M3 reporting `peer_over`;
    prefill transients measured at chunk 2048: 3.47e9 bytes at 2733 tokens,
    1.82e10 at 59174 (GLM's DSA indexer scores chunk x context)."""
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    s._local_active = lambda: int(77.6 * GIB)
    s._cached = lambda: 0
    s._release = lambda: None
    s._gpu_in_use = lambda: None
    s._others = [int(0.8 * GIB)]
    s._kv = (0.0, 40 * 2**10)                    # 2 GiB at 53k tokens
    s._tx = _samples(prefill=[(2733 * 4, int(3.47e9)),
                              (59174 * 4, int(1.82e10))])
    s.tensor = type("T", (), {"peers_over_now": lambda self: peer_over})()
    return s


def test_one_long_prefill_leaves_no_reserve_on_an_idle_ring():
    """After the 59k-token prefill every request was refused, 14k too, and
    the card said "rank 1, 1.4 GiB over" with 30-60 GiB unused: the margin
    was the largest transient ever seen (21.2 GiB) on every rank, idle
    included. Now idle holds the floor; the reserve is the step about to
    run's -- a 14k prompt at the launch chunk, 2048."""
    GIB = MG.GIB
    # the M3: 64.2 GiB active under 84 - 4.2 (its decode-only margin)
    s = _glm_flash_ring(int(64.2 * GIB) - (84 * GIB - 84 * GIB // 20))
    assert s._margin() == 6 * GIB and s.memory_short() is None
    assert s._limit() == 120 * GIB - int(0.8 * GIB) - 6 * GIB
    assert s._make_room(14000) == "full" and s._chunk_pick == 2048
    t = s._transient(14000, 2048) / GIB
    assert 5.5 < t < 6.5                          # on the measured line


def test_a_long_prompt_logs_its_admissions_terms_at_the_full_chunk(caplog):
    """The 397B's 87k-token prefill crashed Metal at chunk 2048 with the
    guard silent: a long prompt's admission now says its terms, fitted at
    the launch chunk or not; a short one stays quiet."""
    import logging

    s = _glm_flash_ring(-100 * MG.GIB)               # the peer far under
    with caplog.at_level(logging.INFO, logger=MG.__name__):
        assert s._make_room(14000) == "full"
        assert not caplog.records
        assert s._make_room(MG.TERMS_LOGGED_FROM) == "full"
    assert s._chunk_pick == 2048
    msg = caplog.records[-1].message
    assert f"{MG.TERMS_LOGGED_FROM}-token prompt admitted at chunk 2048" \
        in msg and "limit" in msg and "need" in msg and "need -" not in msg


def test_a_long_prompt_on_the_tight_rank_takes_a_smaller_chunk(caplog):
    """53k tokens at 2048 would need ~15.5 GiB of transient; the M3 has
    ~15.6 free past its floor, short of the prompt's cache beside it. At
    1024 the step predicts ~9 GiB and fits: a little slower, not a 503."""
    import logging

    GIB = MG.GIB
    s = _glm_flash_ring(int(64.2 * GIB) - (84 * GIB - 84 * GIB // 20))
    with caplog.at_level(logging.INFO, logger=MG.__name__):
        assert s._make_room(53000) == "full"
    assert s._chunk_pick == 1024
    assert any("prefilled 1024 tokens at a time" in r.message
               for r in caplog.records)
    # only when one row at 128 cannot fit: wait with rows running ...
    s = _glm_flash_ring(-GIB)             # 1 GiB under its limit
    _rows_of(s, 1000)
    with pytest.raises(MG.Wait):
        s._make_room(53000)
    # ... and refuse alone, at chunk 128
    s._rows = {}
    with pytest.raises(MG.OutOfMemory, match="128 tokens at a time"):
        s._make_room(53000)


def test_a_row_about_to_prefill_is_refitted_or_requeued():
    """Rows inserted together were each fitted against the same free
    memory: before the step that prefills one, its chunk is refitted to the
    room then (on a ring the `chunk` op carries it); if not even 128 fits
    it goes back to the queue while others run, never stopped mid-work."""
    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    mem = {"active": 90 * GIB}
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    s._active = lambda: mem["active"]
    s._release = lambda: None
    s._kv = (0.0, 40 * 2**10)
    s._tx = _samples(prefill=[(2733 * 4, int(3.47e9)),
                              (59174 * 4, int(1.82e10))])

    class Ex:
        removed, refits = [], []

        def next_admission(self):
            return 2

        def queued(self):
            return {2}

        def refit(self, uid, c):
            self.refits.append((uid, c))

        def remove(self, uids):
            self.removed += uids
    s._ex = Ex()
    job = lambda n: setattr(j := S.Job(P.ChatRequest(), P.PromptArgs()),
                            "prompt_tokens", n) or j
    s._rows = {1: S._Row(job(1000), None, []),
               2: S._Row(job(40000), None, [], chunk=2048)}
    s._chunk_of = {2: 2048}
    s._fit_next()                       # 30 free: 2048 (~12.5 x 1.25) fits
    assert s._ex.refits == [] and s._chunk_of[2] == 2048
    mem["active"] = 104 * GIB           # 16 free: 1024 (~7.6 x 1.25) fits
    s._fit_next()
    assert s._ex.refits == [(2, 1024)] and s._rows[2].chunk == 1024
    mem["active"] = 114 * GIB           # under the floor at any chunk
    s._fit_next()
    assert s._ex.removed == [2] and list(s._rows) == [1]
    assert s._waiting and s._waiting[0].prompt_tokens == 40000
    assert s._waiting[0].outbox.empty()   # waits, not an error


def test_the_step_sets_the_rows_chunk_and_measures_the_prefill_line():
    import mlx.core as mx

    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB)
    s._active = lambda: 100 * GIB
    s._reset_peak = lambda: 100 * GIB

    class Ex:
        chunk = None

        def next_admission(self):
            return 5

        def set_chunk(self, n):
            self.chunk = n

        def step(self):
            return []

        def remove(self, uids):
            pass
    s._ex = Ex()
    j = S.Job(P.ChatRequest(), P.PromptArgs())
    j.prompt_tokens = 8192
    s._rows = {5: S._Row(j, None, [], chunk=512)}
    s._chunk_of = {5: 512}
    real = mx.get_peak_memory
    try:
        mx.get_peak_memory = lambda: 102 * GIB
        s._step()
    finally:
        mx.get_peak_memory = real
    assert s._ex.chunk == 512 and s._chunk_of == {}
    assert s._tx == _samples(prefill=[(8192, 2 * GIB)])


def test_memory_pressure_on_the_server_warns_and_admits(caplog):
    """2026-10-05, M4: another process's leak had macOS compress 8.3 GB of
    the serve; a prefill that took 98 s ran 17+ min. Past 1 GiB
    compressed while macOS reports pressure: a WARNING once and the status
    says so, but new requests are still admitted; it clears."""
    import logging

    from knurlogic.engine.runtime import scheduler as S
    GIB = MG.GIB
    reading = {"b": int(8.3 * GIB), "level": 2}
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=120 * GIB,
                    compressed=lambda: reading["b"],
                    system_pressure=lambda: reading["level"])
    with caplog.at_level(logging.INFO, logger=MG.__name__):
        s._sample_pressure(now=100.0)
        s._sample_pressure(now=106.0)          # still over: no new warning
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1 and "8.3 GiB" in warns[0].getMessage()
    assert "refused" not in warns[0].getMessage()
    why = ("rank 0: macOS reports memory pressure (warn) and has "
           "compressed 8.3 GiB of the model")
    assert s.requests()["memory_pressure"] == why
    assert s.memory_short() is None
    reading["b"] = 0
    s._sample_pressure(now=108.0)
    s._sample_pressure(now=112.0)
    assert s._pressure_short() is None


def test_compressed_pages_without_pressure_are_not_a_warning(caplog):
    """2026-10-06: a freshly loaded GLM-5.3 split showed 'slowed: 2.8 GiB
    of the model compressed/swapped' with 88 GiB unused and no swap
    growing: pages stay compressed until touched. macOS at normal: no
    warning, nothing on the card."""
    import logging

    from knurlogic.engine.runtime import scheduler as S
    s = S.Scheduler(Host(None, Tok({})), working_set_bytes=120 * MG.GIB,
                    compressed=lambda: int(11.3 * MG.GIB),
                    system_pressure=lambda: 1)
    with caplog.at_level(logging.INFO, logger=MG.__name__):
        s._sample_pressure(now=100.0)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert s._pressure_short() is None
    assert s.requests()["memory_pressure"] is None


def test_the_system_pressure_reading_is_a_level():
    from knurlogic.machine.memory.pressure import system_pressure_level
    assert system_pressure_level() in (1, 2, 4)


def test_the_own_compressed_reading_is_a_number():
    from knurlogic.machine.memory.pressure import own_compressed_bytes
    assert own_compressed_bytes() >= 0


def test_a_running_prefill_reports_progress_logs_and_sees_a_cancel(caplog):
    """The prefill hook: progress to the client every chunk (a stream
    writes a keepalive, so a client that hung up is noticed), one log line
    every 8 chunks, and the job's cancel flag as its answer."""
    import logging

    from knurlogic.engine.runtime import scheduler as S
    s = S.Scheduler(Host(None, Tok({})), compressed=None)
    job = _job([1, 2, 3])
    hook = s._prefill_hook(job, 4096, 0)
    with caplog.at_level(logging.INFO, logger=S.__name__):
        stops = [hook(9, 512 * (i + 1), 4096) for i in range(8)]
    assert stops == [False] * 8
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith("prefill 9:")]
    assert len(lines) == 1 and lines[0].startswith(
        "prefill 9: 4096/4096 tokens after 8 chunks, ")
    assert job.outbox.qsize() == 8 and \
        job.outbox.get_nowait() == ("progress", (512, 4096))
    job.cancel()
    assert hook(9, 4096, 4096) is True


def test_auto_stops_on_one_mac_and_a_pipeline_never_on_a_tensor_split(
        monkeypatch):
    """Thinking: auto's stop takes the probe's threshold, on one Mac and
    on a pipeline's rank 0 (the probe is bound there only when its layer
    is rank 0's: probe/binding); on a tensor split every rank samples and
    would have to stop alike, so it never fires there and the report says
    why."""
    import types

    import numpy as np

    from knurlogic.engine.probe import store
    from knurlogic.engine.runtime.scheduler import Job, Scheduler

    class Tok:
        vocab_size = 3
        think_end_tokens = (2,)

        def decode(self, ids):
            return "\n\n"

    probe = store.Probe(base="b", layer=0, mean=np.zeros(1), scale=np.ones(1),
                        w=np.zeros(1), b=0.0, threshold=0.93)
    monkeypatch.setitem(store.ACTIVE, "probe", probe)
    for tensor, shard, want in ((None, None, 0.93), (object(), None, None),
                                (None, object(), 0.93)):
        me = types.SimpleNamespace(tensor=tensor,
                                   host=types.SimpleNamespace(shard=shard))
        job = Job(request=None, args=None, auto={"report": {}})
        stop = Scheduler._auto_stop(me, job, Tok(), "reasoning")
        assert job.auto["stop"] is stop and stop.threshold == want
        assert stop.inside
        assert ("why" in job.auto["report"]) == (want is None)


def test_a_finished_request_logs_what_auto_and_the_loop_breaker_did(caplog):
    """The server's own log carries auto's outcome per request, whatever
    the client keeps (Noah, 2026-12-16)."""
    import logging
    from types import SimpleNamespace

    from knurlogic.engine.runtime import scheduler as S
    job = SimpleNamespace(
        auto={"report": {"stopped": True, "stopped_at_token": 812,
                         "max_confidence": 0.9712, "breaks_read": 14,
                         "deferrals": 1}},
        loop={"report": {"nudges": 2, "halted": True}})
    with caplog.at_level(logging.INFO, logger=S.logger.name):
        S._log_thinking(job, 900)
        S._log_thinking(SimpleNamespace(auto=None, loop=None), 5)
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ["thinking: 900 tokens; auto stopped at token 812, max "
                     "confidence 0.971 over 14 breaks, 1 deferred; loop "
                     "nudges 2, halted"]
