"""architecture/mistral5/quantized_rows.py: a few vectors through a packed
matrix in one pass, each with the bits it has alone."""
import mlx.core as mx
import pytest

from knurlogic.engine import register

register.register("mistral5")
from mlx_lm.models.mistral5 import attention
from mlx_lm.models.mistral5.quantized_rows import quantized_rows

needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")


def _packed(n, k, bits, group_size, dtype):
    w, s, b = mx.quantize(mx.random.normal((n, k)) * 0.05,
                          group_size=group_size, bits=bits)
    return w, s.astype(dtype), b.astype(dtype)


@needs_metal
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("bits", [4, 6, 8])
def test_each_vector_has_the_bits_it_has_alone(bits, group_size, dtype):
    """Against mlx's own product of a lone vector: a new mlx that sums one
    another way fails here."""
    mx.random.seed(0)
    k = 1536
    with mx.stream(mx.gpu):
        packed = _packed(264, k, bits, group_size, dtype)
        x = mx.random.normal((6, k)) * mx.exp(mx.random.normal((6, 1)))
        x = x.astype(dtype)
        alone = mx.concatenate([mx.quantized_matmul(
            x[i:i + 1], *packed, transpose=True, group_size=group_size,
            bits=bits) for i in range(6)])
        for rows in range(1, 7):
            got = quantized_rows(x[:rows], *packed, group_size, bits)
            assert got.dtype == dtype
            assert mx.array_equal(got, alone[:rows]).item(), rows


@needs_metal
@pytest.mark.parametrize("n, k, bits", [
    (260, 1536, 6), (264, 1536 + 64, 6), (264, 256, 4), (264, 1536, 5)])
def test_a_shape_mlx_sums_another_way_is_left_to_the_caller(n, k, bits):
    packed = _packed(n, k, bits, 64 if k % 64 == 0 else 32, mx.float32)
    assert quantized_rows(mx.ones((2, k)), *packed, 64, bits) is None


@needs_metal
@pytest.mark.parametrize("batch, tokens", [(1, 4), (3, 2), (2, 1)])
def test_a_quantized_layer_takes_it_for_a_short_block(monkeypatch, batch,
                                                      tokens):
    seen = []
    monkeypatch.setattr(attention, "quantized_rows", lambda *a: seen.append(
        a[0].shape) or quantized_rows(*a))
    layer = attention.Linear(256, 64, bias=False).to_quantized(64, 6)
    x = mx.random.normal((batch, tokens, 256))
    with mx.stream(mx.gpu):
        one = mx.stack([mx.concatenate(
            [layer(x[b:b + 1, t:t + 1])[0] for t in range(tokens)])
            for b in range(batch)])
        assert mx.array_equal(layer(x), one).item()
    assert seen == [(batch * tokens, 256)]
