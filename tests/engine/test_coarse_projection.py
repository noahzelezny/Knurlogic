"""engine/mtp/coarse_projection.py: a coarse lm_head for drafts."""
import mlx.core as mx
import pytest
from mlx import nn

from knurlogic.engine.mtp import coarse_projection
from knurlogic.engine.mtp.coarse_projection import WORDS, CoarseProjection

V, D = 1000, 128


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(coarse_projection, "MIN_BYTES", 0)
    monkeypatch.setattr(coarse_projection, "_ROWS", 300)    # several parts


def _lm_head(bits):
    mx.random.seed(0)
    head = nn.Linear(D, V, bias=False)
    head.weight = mx.random.normal((V, D)).astype(mx.bfloat16)
    return head.to_quantized(64, bits) if bits else head


@pytest.mark.parametrize("bits", [None, 4, 6, 8])
def test_the_best_words_have_the_trunks_own_scores(bits):
    head = _lm_head(bits)
    x = mx.random.normal((2, 3, D)).astype(mx.bfloat16)
    want = head(x.astype(mx.float32))
    got = CoarseProjection.of(head)(x)
    assert got.shape == want.shape and got.dtype == mx.float32
    # the best of the copy's words, by the trunk's rows (on random rows the
    # copy may miss the trunk's own best; a trained lm_head's it finds)
    same = mx.abs(got - want) <= 1e-3 * mx.abs(want).max()
    assert mx.all(same.sum(-1) >= WORDS).item()
    assert mx.take_along_axis(same, mx.argmax(got, -1)[..., None],
                              -1).all().item()


def test_a_small_or_a_biased_lm_head_gets_no_copy(monkeypatch):
    assert CoarseProjection.of(nn.Linear(D, V)) is None
    head = _lm_head(None)
    monkeypatch.setattr(coarse_projection, "MIN_BYTES",
                        head.weight.nbytes + 1)
    assert CoarseProjection.of(head) is None
