"""make_distribution with top_p and top_k: the nucleus cut within the k
candidates is the same set and the same probabilities as mlx-lm's
apply_top_p over the whole vocabulary followed by apply_top_k."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

mx = pytest.importorskip("mlx.core")


def _composed(temp, top_p, top_k):
    """The distribution as mlx-lm's filters compose it, one after another."""
    from mlx_lm.sample_utils import apply_top_k, apply_top_p

    def distribution(logits):
        lp = logits.astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        if 0 < top_p < 1.0:
            lp = apply_top_p(lp, top_p)
        if top_k > 0:
            lp = apply_top_k(lp, top_k)
        return mx.softmax(lp / temp, axis=-1), lp
    return distribution


def _rows(n, vocab):
    """Random rows of mixed sharpness, a third with exact ties (logits
    rounded to a coarse grid, so many tokens share a value)."""
    mx.random.seed(3)
    scale = mx.random.uniform(0.5, 8.0, (n, 1))
    x = mx.random.normal((n, vocab)) * scale
    tied = mx.round(x * 2) / 2
    return mx.where(mx.arange(n)[:, None] % 3 == 0, tied, x)


@pytest.mark.parametrize("top_k", [1, 20, 0])
@pytest.mark.parametrize("temp", [0.7, 1.0])
@pytest.mark.parametrize("top_p", [0.95, 1.0, 0.5])
def test_the_nucleus_within_k_is_the_full_vocabulary_nucleus(top_p, temp,
                                                             top_k):
    from knurlogic.engine.mtp.sampling import make_distribution
    logits = _rows(96, 4096)
    got = make_distribution(temp=temp, top_p=top_p, top_k=top_k)(logits)
    probs, lp = _composed(temp, top_p, top_k)(logits)
    assert mx.array_equal(mx.isfinite(got.logits), mx.isfinite(lp)).item()
    assert mx.allclose(got.probs, probs, atol=1e-6).item()
