"""engine/model/early_start.py: a decode step starts before it is built."""
import mlx.core as mx
import pytest

from knurlogic.engine.model import early_start
from knurlogic.engine.model.trunk import core_of, unwrap
from tests.engine.test_batch_drafting import _tiny
from tests.support import mistral5_checkpoint


def _mistral5():
    return mistral5_checkpoint.model(), 96


def _qwen():
    return _tiny(64)[0], 64


@pytest.mark.parametrize("family", [_mistral5, _qwen])
def test_a_short_step_is_handed_over_in_parts(monkeypatch, family):
    """The numbers are the whole step's, and a prompt chunk goes in one."""
    model, vocab = family()
    ids = mx.random.randint(0, vocab, (2, 12))
    started = []
    real = mx.async_eval
    monkeypatch.setattr(early_start.mx, "async_eval",
                        lambda *a: started.append(a) or real(*a))

    def run():
        cache = model.make_cache()
        mx.eval(model(ids[:, :10], cache=cache))
        assert started == []
        out = model(ids[:, 10:], cache=cache)
        mx.eval(out)
        return out
    whole = run()
    kinds = [type(x) for x in core_of(model).layers]
    monkeypatch.setattr(early_start, "EVERY", 1)
    n = early_start.start_early(model)
    assert n == len(kinds) - 1
    assert [type(unwrap(x)) for x in core_of(model).layers] == kinds
    assert mx.array_equal(run(), whole).item()
    assert len(started) == n


def test_a_model_without_a_trunk_is_left_as_it_is():
    assert early_start.start_early(object()) == 0
