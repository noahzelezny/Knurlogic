"""The draft/plain controller and the verify-width picker: what they time,
and that they choose the faster option and keep choosing it."""
import random

import pytest

from knurlogic.engine.mtp import batch_loop as bl
from knurlogic.engine.mtp import block_loop as BL


class _Clock:
    """A fake clock the simulated steps advance."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _batch(clock=None):
    b = bl.MTPBatch(None, object(), lambda: None, copy_caches=False,
                    draft_max_rows=None, clock=clock or _Clock())
    b.draft_max_rows = None
    return b


def _steady(seconds):
    """A width's StepCosts after a full window of `seconds` steps."""
    c = bl.StepCosts()
    for _ in range(bl.COST_WINDOW):
        c.add(seconds, 1)
    return c


def _run(b, n, draft_s, plain_s):
    drafted = 0
    for _ in range(n):
        d = b.drafting_pays(1)
        drafted += d
        b._record_cost(1, d, draft_s if d else plain_s, 1)
    return drafted


def test_a_much_dearer_draft_is_rarely_retried():
    b = _batch()
    drafted = _run(b, 20000, 0.72, 0.055)       # measured GLM numbers
    # old rule: 6 draft steps every ~96 -> ~1200; now a handful of probes
    assert drafted <= 6 * 6


def test_a_winner_flip_resets_the_backoff():
    b = _batch()
    _run(b, 20000, 0.10, 0.05)                  # plain wins, backoff grows
    assert b._backoff[1][0] > 1
    _run(b, 20000, 0.02, 0.05)                  # drafting gets cheap
    assert b._backoff[1][0] == 1 or b.drafting_pays(1)


def test_a_close_race_still_rechecks_at_the_base_rate():
    b = _batch()
    drafted = _run(b, 400, 0.05, 0.05)
    assert drafted > 6


def test_a_seeded_row_drafts_every_step_whatever_the_timing():
    from knurlogic.engine.mtp.sampling import Keys
    b = _batch()
    b.params = [bl.RowParams(max_tokens=1, dist=None, processors=[], eos=set(),
                             keys=Keys(1234))]
    b.drafts = [True]
    assert _run(b, 400, 0.72, 0.055) == 400     # plain is far cheaper
    b.drafts = [False]                          # a row the head can't draft
    assert _run(b, 400, 0.72, 0.055) < 400


def test_a_rings_own_seed_does_not_pin_drafting():
    """A split seeds every row so its ranks draw alike (ring.assign_seed);
    that seed is not the client's and must not force drafting -- it did,
    so a split drafted (and DSpark verified all K) whatever the timing."""
    from knurlogic.engine.mtp.sampling import Keys
    from knurlogic.engine.split.ring import RING_SEED, assign_seed
    s = assign_seed({"temp": 0.0})
    assert s[RING_SEED] is True and assign_seed({"seed": 7}).get(RING_SEED) is None
    b = _batch()
    b.params = [bl.RowParams(max_tokens=1, dist=None, processors=[], eos=set(),
                             keys=Keys(1234, pins=False))]
    b.drafts = [True]
    assert _run(b, 400, 0.72, 0.055) < 400      # plain is far cheaper


def test_a_rings_own_seed_does_not_pin_the_verify_width(monkeypatch):
    from knurlogic.engine.mtp import block_loop as BL
    from knurlogic.engine.mtp.sampling import Keys
    monkeypatch.delenv("KNURLOGIC_MTP_VERIFY", raising=False)
    b = BL.BlockBatch(None, None, lambda: None, copy_caches=True,
                      block_size=5)
    b.params = [bl.RowParams(max_tokens=1, dist=None, processors=[], eos=set(),
                             keys=Keys(1234, pins=False))]
    b.drafts = [True]
    for k in range(1, 6):
        b._vcost[(1, k)] = _steady(0.060 + 0.010 * k)
        b._vwarm.add((1, k))
    b._vacc[1] = [0.8, 0.4, 0.2, 0.1, 0.05]
    assert b._width(1, None) < 5
    b.params[0] = bl.RowParams(max_tokens=1, dist=None, processors=[],
                               eos=set(), keys=Keys(1234))
    assert b._width(1, None) == 5               # the client's seed pins K


def test_a_bad_verify_width_refuses():
    """KNURLOGIC_MTP_VERIFY is a whole number or unset: anything else is
    refused with the reason, not silently ignored."""
    import subprocess
    import sys
    r = subprocess.run(
        [sys.executable, "-c", "import knurlogic.engine.mtp.block_loop"],
        env={**__import__("os").environ, "KNURLOGIC_MTP_VERIFY": "five"},
        capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "KNURLOGIC_MTP_VERIFY='five'" in r.stderr


# Live medians, Qwen 35B q8 with an MTP head, one row (M4 Max): a plain
# step 18.4 ms for 1 token; a drafting step 25.8 ms when its draft is
# accepted (2 tokens), 22 ms when rejected (1 token, no-replay rollback).
PLAIN_S, ACCEPT_S, REJECT_S = 0.0184, 0.0258, 0.022
#: the serving loop's work between two steps (responses, streaming)
GAP_S = 0.002
#: a request's first step evaluates the merge extend() left lazy
ADMIT_SPIKE_S = 0.25


def _serve(b, clock, rng, accept, requests, tokens=300, width_cost=None,
           gap=GAP_S):
    """`requests` requests of `tokens` tokens, one at a time, through the
    timing the batch's step() does: _step_start, the step's cost on the
    fake clock, _step_end; the serving loop's `gap` after it. A request is admitted
    (extend's _membership_changed) after a prefill gap, its first step
    carries ADMIT_SPIKE_S, and its last commits short and leaves (filter).
    `accept`: the head's per-draft acceptance, or a callable of the step
    number. `width_cost` (a BlockBatch): k -> (seconds by drafts accepted
    m = 0..k). -> [(drafted, k)] per step."""
    b.uids = [0]
    picks = []
    step = 0
    for _ in range(requests):
        clock.t += 1.0                              # prefill
        b._membership_changed(admitted=True)
        done, first = 0, True
        while done < tokens:
            a = accept(step) if callable(accept) else accept
            drafting = b.drafting_pays(1)
            t0 = b._step_start()
            k = 0
            if not drafting:
                clock.t += PLAIN_S
                n = 1
            elif width_cost is None:
                k = 1
                ok = rng.random() < a
                clock.t += ACCEPT_S if ok else REJECT_S
                n = 1 + ok
            else:
                k = b._width(1, None)
                m = 0
                while m < k and rng.random() < a:
                    m += 1
                b._record_accept(1, k, m)
                clock.t += width_cost[k][m]
                n = 1 + m
            if first:
                clock.t += ADMIT_SPIKE_S
                first = False
            done += n
            if done >= tokens:
                b.uids = []                         # the row finishes
                b._membership_changed()
            b._step_end(1, drafting, k, n, t0)
            b.uids = [0]
            clock.t += gap
            picks.append((drafting, k))
            step += 1
    return picks


def test_one_row_at_live_acceptance_drafts_nearly_every_step():
    """At accept 0.82 a drafting step costs 25.1 ms for 1.82 tokens (13.8
    ms/token) against a plain step's 18.4: after warm-up the controller
    drafts >= 95% of steps, across requests that each begin with a slow
    first step (left out of the timing: it read drafting dear and pinned
    plain steps behind a stale estimate)."""
    clock = _Clock()
    b = _batch(clock)
    picks = _serve(b, clock, random.Random(1), 0.82, requests=12)
    late = [d for d, _ in picks[100:]]
    assert sum(late) >= 0.95 * len(late), sum(late) / len(late)


@pytest.mark.parametrize("accept", [0.2, 0.1])
def test_low_acceptance_stops_drafting(accept):
    """At accept 0.2 a drafting step costs (0.2 * 25.8 + 0.8 * 22 + 2) ms
    for 1.2 tokens, 20.6 ms/token, against a plain step's 20.4 (at 0.1,
    22.2): plain steps, with a probe now and then."""
    clock = _Clock()
    b = _batch(clock)
    picks = _serve(b, clock, random.Random(2), accept, requests=12)
    late = [d for d, _ in picks[200:]]
    assert sum(late) <= 0.25 * len(late), sum(late) / len(late)


def test_a_fall_in_acceptance_is_noticed_within_a_window():
    """Drafting at 0.82; acceptance falls to 0.05 (21.1 ms/token): the
    controller is on plain steps within 3 * COST_WINDOW steps (the window
    turns, then the flip re-runs drafting for one fresh window before
    believing it)."""
    clock = _Clock()
    b = _batch(clock)
    fall = 2000
    picks = _serve(b, clock, random.Random(3),
                   lambda i: 0.82 if i < fall else 0.05,
                   requests=1, tokens=5000)
    assert sum(d for d, _ in picks[fall - 200:fall]) >= 190
    after = [d for d, _ in picks[fall:]]
    switched = after.index(False)
    assert switched <= 3 * bl.COST_WINDOW, switched


def test_the_controller_keeps_no_admission_in_its_costs():
    """The admission gap and the first step after it are not timed: a
    request of a few steps leaves the estimates as clean as a long one."""
    clock = _Clock()
    b = _batch(clock)
    _serve(b, clock, random.Random(4), 1.0, requests=40, tokens=12)
    d = b._cost[(1, True)].per_token()
    assert abs(d - (ACCEPT_S + GAP_S) / 2) < 1e-6, d


# Chained 2-token drafting, one row: a step verifying k costs by how many
# drafts it accepts (a full accept skips the rollback). Width 2's mean is
# 34.5 ms for 2.45 tokens at 0.82 x 0.77 -- the live k=2 pinned step was
# ~34.7 ms for 2.45 tokens.
CHAIN_COST = {1: [REJECT_S, ACCEPT_S], 2: [0.031, 0.033, 0.036]}


def _block_batch(clock):
    b = BL.BlockBatch(None, object(), lambda: None, copy_caches=True,
                      block_size=2, clock=clock)
    b.draft_max_rows = None
    return b


def test_the_widest_width_is_kept_when_it_is_cheapest(monkeypatch):
    """Width 2 at 0.82 per draft: 34.7 ms in the step for 2.49 tokens
    against width 1's 25.1 for 1.82 -- inside the step alone width 1 reads
    cheaper (13.8 against 13.9 ms/token), but each step also pays the
    serving loop's gap (8 ms here), which width 2 spreads over more
    tokens: (34.7 + 8) / 2.49 = 17.1 against (25.1 + 8) / 1.82 = 18.2.
    Steps are timed start to start, so the picker sees it, and keeps width
    2 across many requests on one batch: only its rechecks (one step in
    RECHECK_STEP) verify 1."""
    monkeypatch.delenv("KNURLOGIC_MTP_VERIFY", raising=False)
    clock = _Clock()
    b = _block_batch(clock)
    picks = _serve(b, clock, random.Random(5), 0.82, requests=30,
                   width_cost=CHAIN_COST, gap=0.008)
    late = [k for d, k in picks[300:] if d]
    assert len(late) >= 0.95 * len(picks[300:])
    assert late.count(2) >= len(late) * (1 - 2 / BL.RECHECK_STEP), \
        late.count(2) / len(late)


# Live, chained 2-token drafting at one row (Qwen 35B q8, M4 Max): a
# width-2 step ~34.7 ms for 2.45 tokens, a width-1 step ~28 ms for 1.82,
# against plain 18.4 ms a token. Per accepted count m = 0..k:
LIVE_CHAIN = {1: [0.0253, 0.0286], 2: [0.0312, 0.0332, 0.0360]}


def _served(seed, forced):
    """Seconds the fake clock ran for 12 requests of 1500 tokens, with the
    controller choosing (dynamic) or drafting every step (forced), and the
    share of steps that drafted."""
    clock = _Clock()
    b = _block_batch(clock)
    if forced:
        b.draft_max_rows = bl.ALWAYS_DRAFT
    picks = _serve(b, clock, random.Random(seed), 0.82, requests=12,
                   tokens=1500, width_cost=LIVE_CHAIN)
    return clock.t, sum(d for d, _ in picks) / len(picks)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chained_drafting_at_one_row_is_never_slower_than_forced(
        monkeypatch, seed):
    """At live costs the controller drafts >= 95% of steps and serves at
    forced drafting's cost or below (within TOL: its few plain probes and
    the runs' different draws). Before, one unlucky window of
    1-token steps flipped it to plain, and the backoff earned while
    drafting won kept plain for thousands of steps: 68% drafting on one
    such stream, 65% live."""
    monkeypatch.delenv("KNURLOGIC_MTP_VERIFY", raising=False)
    dyn, share = _served(seed, forced=False)
    forced, _ = _served(seed, forced=True)
    assert share >= 0.95, share
    assert dyn <= forced * (1 + TOL), (dyn, forced)


#: what the controller may pay over forced drafting: its plain probes (the
#: first EXPLORE_STEPS, then PROBE_SHARE) and the two runs drawing
#: different acceptances; measured 0.03 to 0.19% over 12 seeds
TOL = 0.0025
