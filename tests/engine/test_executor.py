"""The executor protocol over the local batch engine (docs/design/server.md step 1):
same tokens as the engine driven directly, typed events, failures as
RowFailure, checkpoints and finished caches as events, the cache report
delivered to the object admission names."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

mx = pytest.importorskip("mlx.core")

from test_batch_drafting import _run, _tiny  # noqa: E402


def _drain(ex, uids, limit=10_000):
    toks, events = {u: [] for u in uids}, []
    done = set()
    for _ in range(limit):
        evs = ex.step()
        events += evs
        for e in evs:
            if type(e).__name__ == "Token":
                assert e.uid not in done, "a token after its finish"
                toks[e.uid].append(e.token)
            if type(e).__name__ in ("Finished", "RowFailure"):
                done.add(e.uid)
        if done >= set(uids):
            break
    return toks, events


def _executor(model, head, **kw):
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    from knurlogic.engine.runtime.executor import LocalExecutor
    return LocalExecutor(MTPBatchGenerator(model, head, prefill_step_size=16,
                                           **kw))


def _assert_key_holds_stream(f, prompt, streamed):
    """Finished.tokens keys the cache: the prompt and every streamed token,
    nothing more -- a drafting step whose first token finishes the row
    commits that one alone (batch_loop.MTPBatch._ends). The cache's length
    is the key's, always."""
    from knurlogic.engine.mtp.batch_generator import trunk_offset
    assert f.tokens == prompt + streamed
    assert f.cache and trunk_offset(f.cache) == len(f.tokens)


def test_the_executor_emits_the_engines_own_tokens():
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    from knurlogic.engine.runtime.executor import Admission, Finished, Token
    model, head, prompts = _tiny(512)
    direct = _run(MTPBatchGenerator(model, head, prefill_step_size=16),
                  prompts, 24)
    ex = _executor(model, head)
    uids = [ex.insert(Admission(segments=[p], max_tokens=24)) for p in prompts]
    toks, events = _drain(ex, uids)
    assert [toks[u] for u in uids] == direct
    fin = [e for e in events if isinstance(e, Finished)]
    assert sorted(f.uid for f in fin) == sorted(uids)
    for f in fin:
        _assert_key_holds_stream(f, prompts[uids.index(f.uid)], toks[f.uid])
    lps = [e.logprob for e in events if isinstance(e, Token)]
    assert all(isinstance(x, float) and x <= 0 for x in lps)
    ex.close()


@pytest.mark.parametrize("always", [False, True])
def test_a_row_finishing_mid_draft_streams_exactly_max_tokens(always,
                                                              monkeypatch):
    """Drafting forced (every step would commit two) and max_tokens=1: the
    row finishes on the first, so the step commits that one alone -- the
    second is neither streamed nor in the row's cache and key. Without the
    force the timed choice decides; the stream is the same either way."""
    from knurlogic.engine.runtime.executor import Admission, Finished
    if always:
        monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = _tiny(512)
    ex = _executor(model, head)
    uids = [ex.insert(Admission(segments=[p], max_tokens=1)) for p in prompts]
    toks, events = _drain(ex, uids)
    for f in (e for e in events if isinstance(e, Finished)):
        p = prompts[uids.index(f.uid)]
        assert len(toks[f.uid]) == 1
        _assert_key_holds_stream(f, p, toks[f.uid])
        assert len(f.tokens) == len(p) + 1
    ex.close()


def test_top_logprobs_only_when_asked_and_sorted():
    from knurlogic.engine.runtime.executor import Admission, Token
    model, head, prompts = _tiny(512)
    ex = _executor(model, head)
    a = ex.insert(Admission(segments=[prompts[0]], max_tokens=4,
                            top_logprobs=3))
    b = ex.insert(Admission(segments=[prompts[1]], max_tokens=4))
    _, events = _drain(ex, [a, b])
    for e in (e for e in events if isinstance(e, Token)):
        if e.uid == b:
            assert e.top_logprobs is None
        else:
            vals = [v for _, v in e.top_logprobs]
            assert len(vals) == 3 and vals == sorted(vals, reverse=True)
    ex.close()


def test_a_failing_admission_is_a_row_failure_beside_a_working_row(
        monkeypatch):
    from knurlogic.engine.runtime.executor import Admission, Progress, RowFailure, Token
    model, head, prompts = _tiny(512)
    ex = _executor(model, head)
    real = ex.gen._admit_one
    boom = {"n": 0}

    def admit():
        boom["n"] += 1
        if boom["n"] == 1:
            ex.gen._unprocessed_sequences.popleft()
            raise RuntimeError("bad admission")
        return real()
    monkeypatch.setattr(ex.gen, "_admit_one", admit)
    bad = ex.insert(Admission(segments=[prompts[0]], max_tokens=6))
    good = ex.insert(Admission(segments=[prompts[1]], max_tokens=6))
    toks, events = _drain(ex, [bad, good])
    [f] = [e for e in events if isinstance(e, RowFailure)]
    assert f.uid == bad and "bad admission" in str(f.error)
    # nothing about the failed row after its failure
    after = events[events.index(f) + 1:]
    assert not [e for e in after if getattr(e, "uid", None) == bad]
    assert not [e for e in events
                if isinstance(e, (Progress, Token)) and e.uid == bad]
    assert len(toks[good]) == 6
    ex.close()


def test_a_segment_end_is_a_checkpoint_event_and_the_report_arrives():
    from knurlogic.engine.runtime.executor import Admission, Checkpoint

    class Req:
        pass
    model, head, prompts = _tiny(512)
    ex = _executor(model, head)
    req = Req()
    sys_, user = prompts[2][:40], prompts[2][40:]
    uid = ex.insert(Admission(segments=[sys_, user], max_tokens=4, report=req))
    _, events = _drain(ex, [uid])
    # The system segment's end, and the prompt less its last token (the
    # engine feeds that token as its own segment, as mlx-lm does).
    cps = [e for e in events if isinstance(e, Checkpoint)]
    assert [c.tokens for c in cps] == [sys_, prompts[2][:-1]]
    assert all(c.uid == uid and c.cache for c in cps)
    from knurlogic.engine.prompt_cache import report as cache_report
    rep = cache_report.of(req)
    assert rep["checkpoints_stored"] == 2 and rep["prefilled"] == len(prompts[2])
    ex.close()


def test_sampling_params_reach_the_engine_as_given():
    """Temperature goes in as a dict, not a sampler tagged after the fact:
    draws at high temperature differ from greedy, and both rows finish (a
    wrong key would fail the row, and differ for the wrong reason)."""
    from knurlogic.engine.runtime.executor import Admission
    model, head, prompts = _tiny(512)
    ex = _executor(model, head)
    g = ex.insert(Admission(segments=[prompts[0]], max_tokens=16))
    t = ex.insert(Admission(segments=[prompts[0]], max_tokens=16,
                            sampling={"temp": 5.0}))
    toks, events = _drain(ex, [g, t])
    assert not [e for e in events if type(e).__name__ == "RowFailure"]
    assert len(toks[g]) == len(toks[t]) == 16 and toks[g] != toks[t]
    ex.close()


@pytest.mark.parametrize("vocab,always", [(512, False), (8, True)])
def test_a_seeded_row_draws_the_same_alone_and_in_a_batch(vocab, always,
                                                           monkeypatch):
    """A seed is the row's own key: the same tokens whether it runs alone
    or beside other sampling rows (which draw from their own streams), on
    the drafting path too -- rejection sampling takes the row's keys."""
    from knurlogic.engine.runtime.executor import Admission
    if always:
        monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = _tiny(vocab)
    s = {"temp": 1.0, "seed": 7}

    ex = _executor(model, head)
    a = ex.insert(Admission(segments=[prompts[0]], max_tokens=20, sampling=s))
    alone, _ = _drain(ex, [a])
    ex.close()

    ex = _executor(model, head)
    others = [ex.insert(Admission(segments=[p], max_tokens=20,
                                  sampling={"temp": 1.0}))
              for p in prompts[1:]]
    b = ex.insert(Admission(segments=[prompts[0]], max_tokens=20, sampling=s))
    c = ex.insert(Admission(segments=[prompts[0]], max_tokens=20,
                            sampling={"temp": 1.0, "seed": 8}))
    batched, _ = _drain(ex, others + [b, c])
    ex.close()
    assert batched[b] == alone[a]
    assert batched[c] != alone[a]


def test_seeded_draws_are_addressed_by_position_and_couple_draft_to_target():
    """key(seed, n) alone decides the token at n: the same key gives the
    same draw, another position or seed another; and a draft distribution
    equal to the target is accepted every time (shared Gumbel noise)."""
    from knurlogic.engine.mtp.sampling import Keys, make_distribution
    dist = make_distribution(temp=1.0)
    logits = mx.random.normal((1, 64))
    d = dist(logits)
    k = Keys(3)
    draws = [d.sample(k.at(n)).item() for n in range(40)]
    assert draws == [d.sample(Keys(3).at(n)).item() for n in range(40)]
    assert draws != [d.sample(Keys(4).at(n)).item() for n in range(40)]
    assert len(set(draws)) > 5
    assert all(d.sample(k.at(n)).item() == dist(logits).sample(k.at(n)).item()
               for n in range(40))


def test_the_draft_step_hands_processors_the_same_history_as_a_plain_one(
        monkeypatch):
    """Position n+1's processors see t1 at the end of the history, drafting
    or not. The probe boosts token id 10 + len(history),
    so the output counts up 10, 11, 12, ... only if every position's
    history has exactly the tokens before it."""
    from knurlogic.engine.runtime.executor import Admission
    model, head, prompts = _tiny(512)

    def count(hist, row):
        return row + 1e4 * (mx.arange(row.shape[-1]) == 10 + hist.size)

    def run(max_rows):
        monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", str(max_rows))
        ex = _executor(model, head)
        u = ex.insert(Admission(segments=[prompts[0]], max_tokens=12,
                                processors=[count]))
        toks, _ = _drain(ex, [u])
        ex.close()
        return toks[u]
    plain = run(0)                 # never drafting
    assert plain == list(range(10, 22))
    assert run(8) == plain         # always drafting


def test_removing_a_row_frees_its_memory_now_not_at_the_next_step():
    """Filtering the batch is lazy in MLX: without an eval the old
    full-width arrays stay alive, and the scheduler's memory guard --
    stopping one row to get back under the limit -- saw no drop and
    stopped every row."""
    import gc

    import mlx.core as mx

    from knurlogic.engine.runtime.executor import Admission
    model, head, prompts = _tiny(512)
    ex = _executor(model, head)
    uids = [ex.insert(Admission(segments=[p * 8], max_tokens=64))
            for p in prompts[:3]]
    for _ in range(6):
        ex.step()
    gc.collect()
    mx.clear_cache()
    before = mx.get_active_memory()
    ex.remove([uids[-1]])
    gc.collect()
    mx.clear_cache()
    assert mx.get_active_memory() < before
    ex.close()


@pytest.mark.parametrize("vision", [False, True])
def test_a_headless_engine_says_why_and_names_vision_only_for_vision(
        caplog, vision):
    """A pipeline rank that dropped its head logged 'without a drafting
    head (vision)' with no image anywhere, which misleads (it reads as an
    image switching engines on one rank): the line says why there is no
    head, and 'vision' only when it serves images."""
    import logging

    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    model, _head, _ = _tiny(512)
    why = "not every rank of the pipeline bound a drafting head"
    with caplog.at_level(logging.INFO,
                         logger="knurlogic.engine.mtp.batch_generator"):
        MTPBatchGenerator(model, None, vision=object() if vision else None,
                          why=why, prefill_step_size=16)
    line = next(r.getMessage() for r in caplog.records
                if "drafting head" in r.getMessage())
    assert why in line
    assert ("vision" in line) == vision


def test_max_tokens_zero_ends_on_the_first_token_as_one_does():
    """The API accepts max_tokens 0 and the engine has always ended such a
    row on its first token; mlx-lm 0.32's insert refuses 0, so the batch
    engine sends it as 1 -- the same stream."""
    from knurlogic.engine.runtime.executor import Admission
    model, head, prompts = _tiny(512)
    out = []
    for m in (0, 1):
        ex = _executor(model, head)
        uid = ex.insert(Admission(segments=[prompts[0]], max_tokens=m))
        toks, _ = _drain(ex, [uid])
        out.append(toks[uid])
        ex.close()
    assert out[0] == out[1] and len(out[0]) == 1


def test_a_prefill_stops_between_chunks_when_its_hook_says_so():
    """2026-10-05: a 137k-token prefill ran 17+ min for a client that had
    gone. The admission's hook sees every chunk; True stops the prefill
    there (single machine), and the row fails alone."""
    from knurlogic.engine.mtp.batch_generator import PrefillCancelled
    from knurlogic.engine.runtime.executor import Admission, RowFailure
    model, head, prompts = _tiny(512)
    ex = _executor(model, head)
    seen = []

    def hook(uid, done, total):
        seen.append((uid, done, total))
        return len(seen) >= 2
    long = (list(prompts[0]) * 8)[:80]
    bad = ex.insert(Admission(segments=[long], max_tokens=6, on_chunk=hook))
    good = ex.insert(Admission(segments=[prompts[1]], max_tokens=6))
    toks, events = _drain(ex, [bad, good])
    [f] = [e for e in events if isinstance(e, RowFailure)]
    assert f.uid == bad and isinstance(f.error, PrefillCancelled)
    assert [d for _, d, _ in seen] == [16, 32]       # stopped after chunk 2
    assert all(u == bad and t == len(long) for u, _, t in seen)
    assert len(toks[good]) == 6 and not ex.gen.prefill_hooks
    ex.close()


def test_on_a_ring_rank_0s_word_stops_every_rank_at_one_chunk():
    """Every rank runs the same forwards, so a split model's prefill stops
    only on rank 0's word (Coord.stop, broadcast after every chunk): a hook
    that wants out is overruled while the ring says go on, every rank
    stops together when it says stop, and a follower with no hook of its
    own still asks -- so it stops at the same chunk boundary."""
    from knurlogic.engine.mtp.batch_generator import PrefillCancelled

    class Coord:
        def __init__(self, answer):
            self.answer, self.asked = answer, []

        def stop(self, want):
            self.asked.append(want)
            return self.answer

    model, head, _ = _tiny(512)
    ex = _executor(model, head)
    ex.gen.prefill_hooks[7] = lambda uid, done, total: True
    try:
        ex.gen._coord = go_on = Coord(False)
        ex.gen._on_progress(7)(16, 80)        # overruled: no PrefillCancelled
        assert go_on.asked == [True]
        ex.gen._coord = stop = Coord(True)
        with pytest.raises(PrefillCancelled, match="client went away"):
            ex.gen._on_progress(7)(16, 80)
        follower = Coord(True)
        ex.gen._coord = follower
        with pytest.raises(PrefillCancelled):
            ex.gen._on_progress(99)(16, 80)   # no hook here: rank 0 decides
        assert follower.asked == [False] and stop.asked == [True]
    finally:
        ex.gen._coord = None
    with pytest.raises(PrefillCancelled, match="client went away"):
        ex.gen._on_progress(7)(16, 80)        # one machine: the hook decides
    ex.close()


def _teacher_forced(model, prompt, k):
    """The last k prompt tokens' log-probs from one fresh forward over the
    whole prompt: the reference prompt_logprobs must match."""
    logits = model(mx.array(prompt)[None])[0].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    n = len(prompt)
    rows = lp[n - 1 - k:n - 1]
    own = mx.take_along_axis(rows, mx.array(prompt[n - k:])[:, None],
                             axis=-1)[:, 0]
    return own.tolist(), rows


@pytest.mark.parametrize("drafting", [True, False])
@pytest.mark.parametrize("cached", [False, True])
def test_prompt_logprobs_are_the_teacher_forced_scores_of_the_tail(
        drafting, cached):
    """A row asking for prompt_logprobs N gets one PromptLogprobs event,
    before its first token: the last N prompt tokens, each with the
    log-prob a full forward gives it, and its top alternatives -- with or
    without the history coming from a cached checkpoint."""
    import copy

    from knurlogic.engine.runtime.executor import (
        Admission,
        Checkpoint,
        PromptLogprobs,
        Token,
    )
    model, head, prompts = _tiny(512)
    head = head if drafting else None
    prompt, k = prompts[2], 12
    sys_, user = prompt[:40], prompt[40:]
    ex = _executor(model, head)
    adm = {"max_tokens": 3, "top_logprobs": 3, "prompt_logprobs": k}
    if cached:
        uid = ex.insert(Admission(segments=[sys_, [0]], max_tokens=1))
        _, events = _drain(ex, [uid])
        cp = next(e for e in events if isinstance(e, Checkpoint)
                  and e.tokens == sys_)
        class Req:
            pass
        req = Req()
        uid = ex.insert(Admission(segments=[user], prefix=sys_,
                                  cache=copy.deepcopy(cp.cache), report=req,
                                  **adm))
    else:
        uid = ex.insert(Admission(segments=[sys_, user], **adm))
    _, events = _drain(ex, [uid])
    mine = [e for e in events if e.uid == uid
            and isinstance(e, (PromptLogprobs, Token))]
    assert isinstance(mine[0], PromptLogprobs)
    assert not [e for e in mine[1:] if isinstance(e, PromptLogprobs)]
    got = mine[0].entries
    want, rows = _teacher_forced(model, prompt, k)
    assert [t for t, _, _ in got] == prompt[-k:]
    assert [lp for _, lp, _ in got] == pytest.approx(want, abs=1e-4)
    best = mx.argsort(-rows, axis=-1)[:, :3].tolist()
    assert [[t for t, _ in top] for _, _, top in got] == best
    if cached:
        from knurlogic.engine.prompt_cache import report as cache_report
        assert cache_report.of(req)["used"] == len(sys_)
    ex.close()


def test_a_cache_hit_reaching_into_the_scored_tail_is_refused_by_admit():
    """admit needs the prefill to start before the scoring forward
    (n-1-N): a hit past it would leave the tail's scores uncomputed. The
    scheduler caps the hit; a row given one anyway fails, it is not
    scored wrong."""
    import copy

    from knurlogic.engine.runtime.executor import (
        Admission,
        Checkpoint,
        PromptLogprobs,
        RowFailure,
    )
    model, head, prompts = _tiny(512)
    prompt = prompts[2]
    ex = _executor(model, head)
    uid = ex.insert(Admission(segments=[prompt[:40], [0]], max_tokens=1))
    _, events = _drain(ex, [uid])
    cp = next(e for e in events if isinstance(e, Checkpoint)
              and e.tokens == prompt[:40])
    uid = ex.insert(Admission(segments=[prompt[40:]], prefix=prompt[:40],
                              cache=copy.deepcopy(cp.cache), max_tokens=2,
                              prompt_logprobs=len(prompt) - 40))
    _, events = _drain(ex, [uid])
    assert [e for e in events if isinstance(e, RowFailure)]
    assert not [e for e in events if isinstance(e, PromptLogprobs)]
    ex.close()
