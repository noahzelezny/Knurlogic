"""KNURLOGIC_MTP_HEAD_TEMP: the head's draft logits divided before a sampled,
unseeded row draws its draft.

Driven through MTPBatch's own `_drafts` and `_verdicts` (the draft, its q,
and the rejection against that q), on batches of identical rows so each row
is an independent draw: the emitted tokens must be distributed as the
target p at every head temperature, and greedy and seeded rows must not move.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

mx = pytest.importorskip("mlx.core")

from knurlogic.engine.mtp import batch_loop
from knurlogic.engine.mtp.batch_loop import MTPBatch, RowParams
from knurlogic.engine.mtp.sampling import Keys, make_distribution
from knurlogic.tuning import checks

V = 6
#: rows per batch (kept small: each row's draws are separate arrays)
N = 400
#: batches per chi-square: N * ROUNDS draws
ROUNDS = 40
#: chi-square critical value, df = V - 1 = 5, alpha = 0.001
CRIT_5_001 = 20.515


def _batch(head_temp: float, *, temp: float = 1.0, keys=None, seed: int = 0):
    """A batch of N identical rows whose head logits and target logits are
    fixed: (batch, the target's logits [1, V])."""
    mx.random.seed(seed)
    head = mx.random.normal((1, V)) * 1.5
    target = mx.random.normal((1, V)) * 1.5
    b = MTPBatch.__new__(MTPBatch)
    b.head = None
    b.head_temp = head_temp
    dist = make_distribution(temp) if temp else None
    b.params = [RowParams(max_tokens=8, dist=dist, processors=[], eos=set(),
                          keys=keys(i) if keys else None) for i in range(N)]
    b.drafts = [True] * N
    b.draft_row = mx.broadcast_to(head, (N, V))
    b.emitted = [[] for _ in range(N)]
    b.t1 = mx.zeros((N,), dtype=mx.int32)
    return b, target


def _step(b, target):
    """One draft and its verdict: (drafts, their q's, emitted tokens)."""
    live, d2, qs = b._drafts(N)
    lg2 = mx.broadcast_to(target[:, None, :], (N, 1, V))
    _, t2_rows, lazy = b._verdicts(N, live, d2, qs, lg2, judge=True)
    mx.eval(d2, lazy)
    return d2, qs, mx.concatenate(t2_rows).tolist()


@pytest.mark.parametrize("head_temp", [0.8, 1.0, 1.2])
def test_emitted_tokens_are_the_targets_at_every_head_temp(head_temp):
    b, target = _batch(head_temp)
    toks = [t for _ in range(ROUNDS) for t in _step(b, target)[2]]
    p = make_distribution(1.0)(target).probs[0].tolist()
    counts = [toks.count(t) for t in range(V)]
    n = len(toks)
    chi2 = sum((counts[t] - n * p[t]) ** 2 / (n * p[t]) for t in range(V))
    assert chi2 < CRIT_5_001, (head_temp, counts, p)


def test_head_temp_moves_q_and_one_is_todays_q():
    b, _ = _batch(0.5)
    _, qs, _ = _step(b, _batch(0.5)[1])
    plain = make_distribution(1.0)(b.draft_row[:1])
    sharp = make_distribution(1.0)(b.draft_row[:1] / 0.5)
    assert mx.allclose(qs[0].probs, sharp.probs)
    assert not mx.allclose(qs[0].probs, plain.probs)
    b1, _ = _batch(1.0)
    _, qs1, _ = _step(b1, _batch(1.0)[1])
    assert mx.array_equal(qs1[0].probs, plain.probs)


@pytest.mark.parametrize("temp,keys", [(0.0, None),
                                       (1.0, lambda i: Keys(1000 + i))])
def test_greedy_and_seeded_rows_ignore_the_knob(temp, keys):
    outs = []
    for head_temp in (1.0, 0.5, 1.7):
        b, target = _batch(head_temp, temp=temp, keys=keys)
        d2, _, toks = _step(b, target)
        outs.append((d2.tolist(), toks))
    assert outs[0] == outs[1] == outs[2]


def test_unset_is_one_and_values_outside_zero_two_are_refused(monkeypatch):
    monkeypatch.delenv("KNURLOGIC_MTP_HEAD_TEMP", raising=False)
    assert batch_loop.head_temp() == 1.0
    for ok in ("0.01", "1", "2"):
        monkeypatch.setenv("KNURLOGIC_MTP_HEAD_TEMP", ok)
        assert batch_loop.head_temp() == float(ok)
        assert checks.check_knob("KNURLOGIC_MTP_HEAD_TEMP", ok) is None
    for bad in ("0", "-1", "2.5", "x"):
        monkeypatch.setenv("KNURLOGIC_MTP_HEAD_TEMP", bad)
        with pytest.raises(ValueError, match="KNURLOGIC_MTP_HEAD_TEMP"):
            batch_loop.head_temp()
        assert checks.check_knob("KNURLOGIC_MTP_HEAD_TEMP", bad).startswith(
            "MTP head temperature:")
