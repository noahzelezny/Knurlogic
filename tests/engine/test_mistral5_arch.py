"""Mistral 5's kernels, caches, routing and packing on a tiny model with
every sublayer type: mlx-vlm's own tests (MIT; tests/test_mistral5.py and
test_models.py at the commit PROVENANCE.md names), run on the vendored copy.
From `test_settings_not_computed_are_refused` on, knurlogic's: the settings,
the exactness a draft's verification needs, and converted artifacts.
"""
import json

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from knurlogic.engine import register
from knurlogic.engine.model import loading
from knurlogic.engine.mtp import caches
from knurlogic.machine import consolidated
from tests.support import mistral5_checkpoint as M5

register.register("mistral5")

from mlx_lm.models.cache import ArraysCache, BatchKVCache
from mlx_lm.models.mistral5 import ImageTower, Model, ModelConfig
from mlx_lm.models.mistral5.attention import (
    GatedDeltaProduct,
    SparseAttention,
    rounded_attention,
)
from mlx_lm.models.mistral5.config import TextConfig, from_consolidated
from mlx_lm.models.mistral5.gdp import causal_silu, grouped_update, unit
from mlx_lm.models.mistral5.language import (
    PackedExperts,
    RMSNorm,
    ShortcutMoE,
    clamped_relu2,
)
from mlx_lm.models.mistral5.mxfp4 import ExpertLinear
from mlx_lm.models.mistral5.output import OutputProjection
from mlx_lm.models.mistral5.weights import (
    apply_scales,
    pack_experts,
    partition_experts,
)


@pytest.fixture
def mistral5_params():
    """Tiny native model with all four sublayer types and a bundled draft."""
    dsa = {"topk": 3, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6}
    return {
        "dim": 64,
        "hidden_dim": 128,
        "vocab_size": 96,
        "n_heads": 2,
        "n_kv_heads": 1,
        "head_dim": 32,
        "n_layers": 7,
        "hybrid_layer_pattern": "M-M*EME",
        "norm_eps": 1e-5,
        "squared_relu_tanh_clamp_scale": 16.0,
        "max_position_embeddings": 4096,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"lower_bound": -20.0},
        },
        "dsa": dsa,
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_latent_dim": 64,
            "expert_hidden_dim": 128,
            "routed_scale": 3.16,
            "router_bias_space": "score",
        },
        "mtp": {"n_layers": 1, "dsa": dsa.copy(), "shortcut_moe": True, "depth": 3},
        "residual": {
            "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}
        },
        "vision_encoder": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "patch_size": 4,
            "image_size": 32,
            "spatial_merge_size": 2,
            "image_token_id": 10,
        },
    }



@pytest.mark.parametrize("topk", [3, 64])
@pytest.mark.parametrize("length", [7, 11])
def test_mistral5_padding_mask(mistral5_params, topk, length):
    mx.random.seed(11)
    config = ModelConfig.from_dict(from_consolidated(mistral5_params))
    config.text_config.dsa["topk"] = topk
    model = Model(config)
    model.eval()
    x = mx.arange(1, length + 1)[None]
    pad = mx.full((1, 2), 11)
    batch = mx.concatenate(
        [
            mx.concatenate([pad, x[:, :-2]], axis=1),
            x,
            mx.concatenate([x[:, :-2], pad], axis=1),
        ]
    )
    positions = mx.arange(length)
    mask = mx.stack([positions >= 2, positions >= 0, positions < length - 2]).astype(
        mx.int32
    )
    expected = model(x)
    for forward, kwargs in [
        (model, {"mask": mask}),
        (model, {"attention_mask": mask}),
        (model.language_model, {"mask": mask}),
    ]:
        logits = forward(batch, **kwargs)
        assert mx.allclose(logits[0, 2:], expected[0, :-2], atol=2e-5).item()
        assert mx.allclose(logits[1], expected[0], atol=2e-5).item()
        assert mx.allclose(logits[2, :-2], expected[0, :-2], atol=2e-5).item()

    # Padding in a prefill chunk must remain invisible to later decode steps.
    cache = model.language_model.make_cache()
    model(batch, mask=mask, cache=cache)
    logits = model(mx.full((3, 1), length - 1), cache=cache)
    for row in (0, 2):
        assert mx.allclose(logits[row, 0], expected[0, -2], atol=2e-5).item()


def test_mistral5_round_after_silu_and_rms_scale():
    mx.random.seed(310)
    x = mx.random.normal((2, 11, 64)).astype(mx.bfloat16)
    w = mx.random.normal((64, 4, 1)).astype(mx.bfloat16)
    raw = sum(x[:, i : i + 8].astype(mx.float32) * w[:, i, 0] for i in range(4))
    reference = (raw / (1 + mx.exp(-raw))).astype(x.dtype)
    assert mx.array_equal(causal_silu(x, w), reference).item()
    norm = RMSNorm(64, eps=1e-5)
    norm.weight = w[:, 0, 0]
    v = x.astype(mx.float32)
    expected = v * mx.rsqrt((v * v).mean(-1, keepdims=True) + norm.eps)
    expected = (expected * norm.weight.astype(mx.float32)).astype(x.dtype)
    assert mx.array_equal(norm(x), expected).item()


@pytest.mark.parametrize("steps, heads", [(63, 2), (64, 24), (129, 2)])
def test_mistral5_grouped_prefill(steps, heads):
    # The second tile begins inside a token's three updates.
    mx.random.seed(steps)
    shape = (2, steps, heads)
    q = unit(mx.random.normal((*shape, 32)))
    k = unit(mx.random.normal((*shape, 32)))
    v = mx.random.normal((*shape, 16))
    g = -mx.random.uniform(shape=shape) * (mx.arange(steps)[:, None] % 3 == 0)
    beta = mx.random.uniform(shape=shape)
    state = mx.random.normal((2, heads, 16, 32))
    mask = mx.stack([mx.arange(steps) >= 5, mx.arange(steps) < steps - 7])
    actual, final = grouped_update(q, k, v, g, beta, state, mask)
    q, k, v, g, beta, carry, mask = map(np.array, (q, k, v, g, beta, state, mask))
    rows = []
    for i in range(steps):
        old = carry
        key = k[:, i, :, None, :]
        carry = carry * np.exp(g[:, i, :, None, None])
        delta = (v[:, i] - (carry * key).sum(-1)) * beta[:, i, :, None]
        carry = carry + delta[..., None] * key
        carry = np.where(mask[:, i, None, None, None], carry, old)
        y = (carry * q[:, i, :, None, :]).sum(-1) / np.sqrt(32.0)
        rows.append(np.where(mask[:, i, None, None], y, 0))
    np.testing.assert_allclose(np.array(actual), np.stack(rows, 1), atol=2e-5)
    np.testing.assert_allclose(np.array(final), carry, atol=2e-5)


@pytest.mark.parametrize("n", [1, 37])
def test_mistral5_four_way_experts(mistral5_params, n):
    mx.random.seed(31)
    config = TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    config.moe.update(expert_hidden_dim=7168, expert_latent_dim=128)
    experts = PackedExperts(config)
    experts.eval()
    x = mx.random.normal((1, n, 128)).astype(mx.bfloat16)
    indices = mx.array([[[3, 0], [1, 2]] * n], mx.uint32)[:, :n]
    weights = mx.random.uniform(shape=indices.shape)
    down = mx.random.normal((4, 128, 7168)).astype(mx.bfloat16) * 0.01
    w, s = mx.quantize(down, bits=4, group_size=32, mode="mxfp4")
    packed = {"ffn.experts.fc2.weight": w, "ffn.experts.fc2.scales": s}
    partition_experts(packed, config.moe)
    partition_experts(packed, config.moe)  # Reloading a converted checkpoint.
    experts.fc2.weight = packed["ffn.experts.fc2.weight"]
    experts.fc2.scales = packed["ffn.experts.fc2.scales"]
    assert experts.fc2.weight.shape == (16, 128, 224)
    up = experts.activation(experts.fc1(x[..., None, None, :], indices))
    partial = []
    for inputs, weight, scale in zip(
        mx.split(up, 4, -1), mx.split(w, 4, -1), mx.split(s, 4, -1)
    ):
        z = mx.gather_qmm(
            inputs,
            weight,
            scale,
            rhs_indices=indices,
            group_size=32,
            bits=4,
            mode="mxfp4",
        ).squeeze(-2)
        partial.append((z * weights[..., None]).sum(-2).astype(mx.bfloat16))
    expected = mx.stack(partial).astype(mx.float32).sum(0).astype(x.dtype)
    actual = experts.weighted(x, indices, weights)
    assert actual.dtype == x.dtype
    assert mx.array_equal(actual, expected).item()


def test_mistral5_output_projection():
    mx.random.seed(17)
    head = OutputProjection(256, 512, bias=False)
    head.set_dtype(mx.bfloat16)
    head.eval()
    x = mx.random.normal((3, 4, 256)).astype(mx.bfloat16)
    logits = head(x)
    assert logits.dtype == mx.float32
    assert mx.allclose(logits, x.astype(mx.float32) @ head.weight.T, atol=1e-5).item()
    steps = mx.concatenate([head(x[:, i : i + 1]) for i in range(4)], axis=1)
    assert mx.array_equal(logits, steps).item()


@pytest.mark.parametrize("sizes", [[0, 7, 9, 2, 0, 1, 0], [17, 0, 30, 21, 0]])
def test_mistral5_sorted_experts(sizes):
    mx.random.seed(124)
    layer = ExpertLinear(
        1024, 64, len(sizes), bias=False, group_size=32, bits=4, mode="mxfp4"
    )
    layer.eval()
    ids = mx.array(np.repeat(np.arange(len(sizes)), sizes), mx.uint32)
    x = mx.random.normal((ids.size, 1, 1024)).astype(mx.bfloat16)
    expected = mx.gather_qmm(
        x,
        layer.weight,
        layer.scales,
        rhs_indices=ids,
        group_size=32,
        bits=4,
        mode="mxfp4",
        sorted_indices=True,
    )
    actual = layer(x, ids, sorted_indices=True)
    assert actual.dtype == mx.bfloat16
    assert mx.allclose(actual, expected, rtol=0.008, atol=1e-6).item()


@pytest.mark.parametrize("left", [False, True])
def test_mistral5_prefill_cache_after_padding(mistral5_params, left):
    mx.random.seed(123)
    config = TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    layer = GatedDeltaProduct(config)
    layer.eval()
    x = mx.random.normal((2, 45, config.hidden_size))
    cache = ArraysCache(2, left_padding=[0, 7] if left else None)
    if not left:
        cache.prepare(lengths=[45, 38])
    layer(x, cache)
    cache.finalize()
    next_x = mx.random.normal((2, 1, config.hidden_size))
    actual = layer(next_x, cache)
    for i, sequence in enumerate((x[:1], x[1:, 7:] if left else x[1:, :-7])):
        single = ArraysCache(2)
        for t in range(sequence.shape[1]):
            layer(sequence[:, t : t + 1], single)
        expected = layer(next_x[i : i + 1], single)
        assert mx.allclose(actual[i], expected[0], atol=2e-5).item()
        assert cache[1].dtype == mx.float32
        for state, ref in zip(cache.cache, single.cache):
            assert mx.allclose(state[i], ref[0], atol=2e-5).item()


def test_mistral5_rounded_attention():
    """Past the maker's 64-key tile, too: the probabilities are rounded
    before V, the divisor is not. A row that sees no key reads zero."""
    mx.random.seed(66)
    q = mx.random.normal((2, 9, 4, 256)).astype(mx.bfloat16)
    k = mx.random.normal((2, 1, 200, 256)).astype(mx.bfloat16)
    v = mx.random.normal(k.shape).astype(mx.bfloat16)
    mask = (mx.arange(200) <= mx.arange(191, 200)[:, None])[:, None]
    actual = rounded_attention(q, k, v, mask)
    logits = q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(2, 3) / 16
    logits = mx.where(mask, logits, -mx.inf)
    weights = mx.exp(logits - logits.max(axis=-1, keepdims=True))
    result = weights.astype(q.dtype).astype(mx.float32) @ v.astype(mx.float32)
    expected = (result / weights.sum(axis=-1, keepdims=True)).astype(q.dtype)
    assert mx.allclose(actual, expected, atol=0.004).item()
    padding = mx.stack([mask, mx.zeros_like(mask)])
    padded = rounded_attention(q, k, v, padding)
    assert mx.array_equal(actual[0], padded[0]).item()
    assert mx.all(padded[1] == 0).item()


def test_mistral5_hybrid_cache_and_images(mistral5_params):
    config = ModelConfig.from_dict(from_consolidated(mistral5_params))
    assert config.text_config.num_hidden_layers == 4
    mx.random.seed(11)
    model = Model(config)
    model.eval()
    lm = model.language_model
    x = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    # Cross the dense-to-sparse boundary, once with all positions present,
    # once cached and once with different left padding for each row.
    expected = lm(x)
    cache = lm.make_cache()
    pieces = [lm(x[:, :2], cache=cache)]
    pieces += [lm(x[:, i : i + 1], cache=cache) for i in range(2, x.shape[1])]
    assert mx.allclose(mx.concatenate(pieces, axis=1), expected, atol=2e-5).item()
    assert cache[2].keys.shape[-1] == 64
    batch = mx.concatenate([mx.pad(x[:, :-2], [(0, 0), (2, 0)]), x])
    cache = [
        ArraysCache(2, [2, 0]) if layer.is_linear else BatchKVCache([2, 0])
        for layer in lm.layers
    ]
    padded = lm(batch, cache=cache)
    assert mx.allclose(padded[0, 2:], expected[0, :-2], atol=2e-5).item()
    assert mx.allclose(padded[1], expected[0], atol=2e-5).item()
    pixels = mx.random.normal((2, 3, 16, 16))
    sizes = mx.array([[8, 16], [16, 8]])
    ids = mx.array([[1, 10, 10, 13, 3, 10, 10, 13]])
    features = ImageTower(config)(pixels, image_sizes=sizes)
    assert features.shape == (4, 64)
    embeds = lm.model.embed_tokens(ids)
    embeds[0, mx.array([1, 2, 5, 6])] = features
    assert mx.array_equal(
        model(ids, input_embeddings=embeds), lm(ids, input_embeddings=embeds)
    ).item()
    assert not mx.allclose(model(ids, input_embeddings=embeds), lm(ids)).item()


def test_mistral5_gdp_reference(mistral5_params):
    config = TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    mx.random.seed(3)
    layer = GatedDeltaProduct(config)
    x = mx.random.normal((1, 5, 64))
    cache = ArraysCache(2)
    y = layer(x, cache)
    # Independent per-head outer-product recurrence. Decay only once per
    # token, then run all three Householder updates before reading with Q.
    conv = nn.silu(layer.conv(mx.pad(layer.qkv(x), [(0, 0), (3, 0), (0, 0)])))
    q, k, v = [np.array(t[0]) for t in mx.split(conv, [64, 256], axis=-1)]
    beta = np.array(mx.sigmoid(layer.w_beta(x))[0]).reshape(5, 2, 3)
    decay = np.array(mx.exp(-nn.softplus(layer.w_decay(x)))[0])
    state = np.zeros((2, 16, 32), dtype=np.float32)
    result = []

    def unit(a):
        return a / np.sqrt((a * a).sum(-1, keepdims=True) + 1e-6)

    for t in range(5):
        state *= decay[t, :, None, None]
        for j in range(3):
            key = unit(k[t].reshape(2, 3, 32)[:, j])
            value = v[t].reshape(2, 3, 16)[:, j]
            delta = value - (state * key[:, None]).sum(-1)
            state += beta[t, :, j, None, None] * delta[..., None] * key[:, None]
        query = unit(q[t].reshape(2, 32)) / np.sqrt(32.0)
        result.append((state * query[:, None]).sum(-1))
    np.testing.assert_allclose(np.array(cache[1][0]), state, atol=2e-5)
    gated = mx.array(np.stack(result), mx.float32) * nn.silu(layer.wo_gate(x)).reshape(
        5, 2, 16
    )
    expected = layer.wo(mx.fast.rms_norm(gated, None, 1e-5).reshape(1, 5, 32))
    assert mx.allclose(y, expected, atol=2e-5).item()


def test_mistral5_router_and_native_packing(mistral5_params):
    config = TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    for space, selected in (("logit", [0, 1]), ("score", [0, 2])):
        config.moe["router_bias_space"] = space
        moe = ShortcutMoE(config)
        moe.gate.weight = mx.pad(
            mx.array([[4.0], [2.0], [0.0], [-5.0]]), [(0, 0), (0, 63)]
        )
        moe.router_biases = mx.array([0.0, 0.0, 0.6, 0.0])
        ids, weights = moe.route(mx.ones((1, 1, 64)))
        assert sorted(ids.flatten().tolist()) == selected
        scores = mx.sigmoid(mx.array([4.0, 2.0, 0.0, -5.0]))[ids]
        assert mx.allclose(weights, 3.16 * scores / scores.sum()).item()
    packed = {}
    for i in range(4):
        for name, shape in (("w1", (128, 64)), ("w2", (64, 128))):
            packed[f"experts.{i}.{name}.weight"] = mx.full(
                (shape[0], shape[1] // 2), 0x21, mx.uint8
            )
            packed[f"experts.{i}.{name}.weight_scale"] = mx.full(
                (shape[0], shape[1] // 32), 127 + i, mx.uint8
            )
    out = {}
    pack_experts(packed, "", "", 4, out)
    assert not packed
    values = mx.dequantize(
        out["experts.fc1.weight"],
        out["experts.fc1.scales"],
        group_size=32,
        bits=4,
        mode="mxfp4",
    )
    assert values[:, 0, :2].tolist() == [[0.5, 1.0], [1.0, 2.0], [2.0, 4.0], [4.0, 8.0]]
    weights = {
        "w.weight": mx.full((1, 64), 1000.0),
        "w.qscale_weight": mx.array([[1.0, 2.0]]),
    }
    apply_scales(weights)
    assert weights["w.weight"][0, ::32].tolist() == [448.0, 896.0]


def test_mistral5_bf16_expert_activations(mistral5_params):
    # Nano's FP8 weight scales do not imply rounding projection inputs to FP8.
    mistral5_params["quantization"] = {"qformat_weight": "fp8_e4m3"}
    config = TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    mx.random.seed(17)
    moe = ShortcutMoE(config)
    moe.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)

    shared = moe.shared_experts
    expected = shared.w2(clamped_relu2(shared.w1(x), shared.limit))
    assert mx.array_equal(shared(x), expected).item()

    experts = moe.experts
    # With a clamp scale of 16, 16*tanh(1/16) rounds to 1 in BF16.
    # Only the routed experts round that intermediate before squaring.
    probe = mx.array([-1.0, 0.0, 1.0], mx.bfloat16)
    assert experts.activation(probe).tolist() == [0.0, 0.0, 1.0]
    assert clamped_relu2(probe, shared.limit).tolist() == [0.0, 0.0, 0.99609375]

    ids = mx.array([[[0, 2], [1, 3]]])
    hidden = experts.fc1(x[..., None, None, :], ids)
    clamped = experts.limit * mx.tanh(hidden.astype(mx.float32) / experts.limit)
    activated = mx.square(nn.relu(clamped.astype(mx.bfloat16)))
    expected = experts.fc2(activated, ids).squeeze(-2)
    actual = experts(x, ids)
    assert actual.dtype == mx.bfloat16
    assert mx.array_equal(actual, expected).item()


def test_mistral5_sparse_block_matches_single_tokens(mistral5_params):
    mx.random.seed(42)
    mistral5_params["quantization"] = {"qformat_weight": "fp8_e4m3"}
    config = TextConfig.from_dict(from_consolidated(mistral5_params)["text_config"])
    layer = SparseAttention(config)
    layer.set_dtype(mx.bfloat16)
    x = mx.random.normal((2, 6, 64)).astype(mx.bfloat16)
    a, b = BatchKVCache([1, 0]), BatchKVCache([1, 0])
    layer(x[:, :2], a)
    layer(x[:, :2], b)
    # The first verified query uses full attention, the rest use the indexer.
    block = layer(x[:, 2:], a)
    sequential = mx.concatenate(
        [layer(x[:, i : i + 1], b) for i in range(2, 6)], axis=1
    )
    assert mx.array_equal(block, sequential).item()


# ------------------------------------------------------------- the settings

@pytest.mark.parametrize("where, value", [
    ("residual_in_fp32", True), ("layer_naming_convention", "x"),
    ("ffn_type", "gelu"), ("nope", "rope"), ("ssmax_scaling", True),
    ("moe.shortcut_moe_pos1", False), ("moe.expert_latent_rms_norm", False),
    ("moe.renorm_strategy", "WEIGHTS"), ("moe.num_shared_experts", 2),
    ("moe.num_expert_groups", 4), ("moe.use_load_balancing_bias", False),
    ("gdp.output_gate", "none"), ("gdp.decay.activation", "exp"),
    ("dsa.ssmax_scaling", True), ("dsa.sharing", "off,full,shared"),
    ("dsa.fp8_indexer_q_amax_floor", 0.1), ("dsa.topk", 0),
    ("dsa.fp8_indexer_k_amax_floor", 0.1),
    ("dsa.fp8_kv_cache_scale_floor", 0.1), ("mtp.is_moe", False),
    ("mtp.norm_strategy", "eagle"),
    ("mtp.index_share_for_mtp_iteration", True),
    ("mtp.dsa.ssmax_scaling", True)])
def test_settings_not_computed_are_refused(mistral5_params, where, value):
    """By name, whether the config comes from the vendored reader or from
    machine/consolidated.py (what loading a release goes through)."""
    *parents, key = where.split(".")
    block = mistral5_params
    for name in parents:
        block = block[name]
    block[key] = value
    with pytest.raises(ValueError, match=key):
        from_consolidated(mistral5_params)
    config = consolidated.to_config(mistral5_params)
    with pytest.raises(ValueError, match=key):
        ModelConfig.from_dict(config)


def test_absent_keys_mean_what_the_maker_means(mistral5_params):
    for block, key in (("moe", "router_bias_space"), ("moe", "routed_scale"),
                       ("dsa", "norm_eps"), ("gdp", "decay")):
        del mistral5_params[block][key]
    mistral5_params["gdp"]["decay_lower_bound"] = -5.0
    mistral5_params["max_seq_len"] = 262144
    del mistral5_params["max_position_embeddings"]
    for config in (from_consolidated(mistral5_params),
                   consolidated.to_config(mistral5_params)):
        text = ModelConfig.from_dict(config).text_config
        assert text.moe["router_bias_space"] == "score"
        assert text.moe["routed_scale"] == 1.0
        assert text.dsa["norm_eps"] == 1e-6
        assert text.dsa["fp8_indexer"] and not text.dsa["fp8_kv_cache"]
        assert text.gdp["decay"] == {"activation": "softplus",
                                     "lower_bound": -5.0}
        assert text.max_position_embeddings == 262144


# ------------------------------------------------- a block is single tokens

metal = pytest.mark.skipif(
    not mx.metal.is_available(), reason="held on the Metal kernels")


@pytest.fixture
def wide(monkeypatch):
    """M5's model with every projection's input 128 wide or more: under that
    Metal sums one row and several rows apart, and no released size is."""
    params = M5.params()
    params.update(dim=256, hidden_dim=512, head_dim=128)
    params["gdp"].update(qk_head_dim=128, v_head_dim=128)
    params["dsa"].update(head_dim=128, fp8_kv_cache=True)
    params["moe"].update(expert_latent_dim=128, expert_hidden_dim=512)
    monkeypatch.setattr(M5, "params", lambda: params)
    return params


def _steps(lm, ids, cache):
    return mx.concatenate([lm(ids[:, i:i + 1], cache=cache)
                           for i in range(ids.shape[1])], axis=1)


def _blocks_are_single_tokens(lm):
    """Every verify width, over the sparse cutoff (topk 3 in these models,
    so at 2 tokens fed the block crosses it) and far past it."""
    for fed in (2, 70):
        for n in range(2, 9):
            mx.random.seed(100 * fed + n)
            ids = mx.random.randint(0, 96, (1, fed + n))
            block, single = lm.make_cache(), lm.make_cache()
            for cache in (block, single):
                mx.eval(lm(ids[:, :fed], cache=cache))
            if not mx.array_equal(lm(ids[:, fed:], cache=block),
                                  _steps(lm, ids[:, fed:], single)).item():
                return False
    return True


@metal
def test_a_verify_block_is_single_tokens(wide):
    """BF16, all four sublayer types: what makes drafting exact."""
    assert _blocks_are_single_tokens(M5.model().language_model)


def _held(cache):
    """The arrays a cache's next forward reads."""
    if isinstance(cache, ArraysCache):
        return cache.cache
    return [x[..., :cache.offset, :] for x in (cache.keys, cache.values)]


@metal
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_a_recorded_block_rolls_back_without_a_replay(wide, rows, keep):
    """What the manifest's "record" claims: after a verify of four tokens,
    each cache is left bit for bit where feeding `keep` of them leaves it.
    On Metal: the last bit of the CPU's float32 `log` and `rms_norm` depends
    on how many values they are given."""
    lm = M5.model().language_model
    prompt = mx.random.randint(0, 96, (rows, 9))
    ids = mx.random.randint(0, 96, (rows, 4))
    rolled, fresh = lm.make_cache(), lm.make_cache()
    for cache in (rolled, fresh):
        mx.eval(lm(prompt, cache=cache))
    snap = caches.snapshot(rolled, copy=False, record=True)
    mx.eval(lm(ids, cache=rolled))
    assert caches.rollback(rolled, snap, keep, trim=True)
    lm(ids[:, :keep], cache=fresh)
    for a, b in zip(rolled, fresh, strict=True):
        for x, y in zip(_held(a), _held(b), strict=True):
            assert mx.array_equal(x, y).item()
    nxt = mx.full((rows, 1), 5)
    assert mx.array_equal(lm(nxt, cache=rolled), lm(nxt, cache=fresh)).item()


# --------------------------------------------------------- converted artifacts

def _load(folder, monkeypatch):
    """The model engine/model/loading builds from `folder`."""
    monkeypatch.setattr(loading, "load_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr("knurlogic.engine.templates.install", id)
    return loading.load_unlocked(str(folder), executes_artifact_code=True)[0]


def _write(folder, config, weights):
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(folder / "model.safetensors"), weights,
                        metadata={"format": "mlx"})
    return folder


@metal
def test_a_trunk_of_mixed_bits_loads_and_runs(wide, tmp_path, monkeypatch):
    """Affine at 4, 6 and 8 bits by module, the rest BF16, the experts as
    the maker packed them: loaded as saved, and still exact in blocks."""
    m = M5.model()
    at = "language_model.model.layers."
    bits = {at + "0.attention.qkv": 6, at + "0.attention.wo": 8,
            at + "0.ffn.w1": 4, at + "1.attention.wo_gate": 8,
            at + "2.attention.wq": 6, at + "2.attention.wv": 8,
            at + "2.attention.indexer.wq_b": 4, at + "2.ffn.gate": 8,
            at + "3.ffn.shared_experts.w2": 6,
            at + "3.ffn.routed_expert_down_proj": 6,
            "language_model.lm_head": 6,
            "language_model.model.embed_tokens": 8}
    spec = {k: {"group_size": 32, "bits": b} for k, b in bits.items()}
    nn.quantize(m, class_predicate=lambda path, _: spec.get(path, False))
    weights = dict(tree_flatten(m.parameters()))
    config = consolidated.to_config(wide)
    config["quantization"] = {"group_size": 32, "bits": 4, **spec}
    loaded = _load(_write(tmp_path / "mixed", config, weights), monkeypatch)
    modules = dict(loaded.named_modules())
    assert {k: modules[k].bits for k in bits} == bits
    got = dict(tree_flatten(loaded.parameters()))
    assert got.keys() == weights.keys()
    assert all(mx.array_equal(got[k], weights[k]).item() for k in weights)
    assert got[at + "1.attention.qkv.weight"].dtype == mx.bfloat16
    lm = loaded.language_model
    logits = lm(mx.arange(1, 12)[None])
    assert logits.dtype == mx.float32 and mx.isfinite(logits).all().item()
    assert _blocks_are_single_tokens(lm)


#: a stand-in for the runtime a VQ artifact ships: it puts its own switch
#: linear where config.json's `vq_modules` says, before the weights load
VQ_RUNTIME = """
import json
import pathlib

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import mistral5 as arch

ModelArgs = arch.ModelConfig
CONFIG = json.loads(
    (pathlib.Path(__file__).parent / "config.json").read_text())


class VQSwitchLinear(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.codes = mx.zeros((m["experts"], m["out"], m["in"] // m["dim"]),
                              mx.uint8)
        self.codebook = mx.zeros((m["k"], m["dim"]), mx.float16)
        self.vq_scales = mx.zeros(
            (m["experts"], m["out"], m["in"] // m["group"]), mx.float16)
        self.group = m["group"]

    def dense(self):
        w = self.codebook[self.codes].flatten(-2)
        return w * mx.repeat(self.vq_scales, self.group, axis=-1)

    def __call__(self, x, indices, sorted_indices=False):
        w = self.dense().swapaxes(-1, -2).astype(x.dtype)
        return mx.gather_mm(x, w, rhs_indices=indices,
                            sorted_indices=sorted_indices)


class Model(arch.Model):
    def __init__(self, args):
        super().__init__(args)
        for path, m in CONFIG["vq_modules"].items():
            owner = self
            *parents, leaf = path.split(".")
            for p in parents:
                owner = owner[int(p)] if p.isdigit() else getattr(owner, p)
            setattr(owner, leaf, VQSwitchLinear(m))
"""


@metal
def test_vq_experts_run_whole_beside_the_makers(wide, tmp_path, monkeypatch):
    """Flash's 7168-wide experts: block 2's are VQ, stored and run whole;
    block 3's stay MXFP4, stored whole and cut in the maker's four parts."""
    wide["moe"].update(expert_hidden_dim=7168)
    weights = dict(tree_flatten(M5.model().parameters()))
    at = "language_model.model.layers.{}.ffn.experts.{}"
    cut = {f: weights[at.format(3, "fc2") + f] for f in (".weight", ".scales")}
    for field, w in cut.items():        # four parts back into whole rows
        whole = w.reshape(4, 4, 128, -1).transpose(1, 2, 0, 3).flatten(-2)
        weights[at.format(3, "fc2") + field] = mx.contiguous(whole)
    config = consolidated.to_config(wide)
    config.update(model_file="model.py", vq_modules={})
    for fc, out, width in (("fc1", 7168, 128), ("fc2", 128, 7168)):
        path = at.format(2, fc)
        config["vq_modules"][path] = {
            "experts": 4, "out": out, "in": width, "k": 16, "dim": 4,
            "group": 64}
        for field in (".weight", ".scales"):
            del weights[path + field]
        weights[path + ".codes"] = mx.random.randint(
            0, 16, (4, out, width // 4)).astype(mx.uint8)
        weights[path + ".codebook"] = mx.random.normal(
            (16, 4)).astype(mx.float16)
        weights[path + ".vq_scales"] = (width ** -0.5 * mx.random.uniform(
            0.5, 1.5, (4, out, width // 64))).astype(mx.float16)
    folder = _write(tmp_path / "vq", config, weights)
    (folder / "model.py").write_text(VQ_RUNTIME)
    lm = _load(folder, monkeypatch).language_model

    theirs, vq = lm.layers[3].ffn.experts, lm.layers[2].ffn.experts
    for field, w in cut.items():
        assert mx.array_equal(theirs.fc2[field[1:]], w).item()
    assert vq.fc2.codes.shape == (4, 128, 1792)
    # a prompt (its experts are sorted) and a short block, against each
    # expert's dense matrices
    up, down = (fc.dense().astype(mx.float32) for fc in (vq.fc1, vq.fc2))
    for n in (90, 3):
        x = mx.random.normal((1, n, 128)).astype(mx.bfloat16)
        ids = mx.random.randint(0, 4, (1, n, 2)).astype(mx.uint32)
        share = mx.random.uniform(shape=(1, n, 2))
        hidden = (up[ids] @ x.astype(mx.float32)[..., None, :, None])
        hidden = vq.activation(hidden.astype(mx.bfloat16)).astype(mx.float32)
        want = ((down[ids] @ hidden)[..., 0] * share[..., None]).sum(-2)
        got = vq.weighted(x, ids, share)
        assert got.dtype == mx.bfloat16
        assert mx.allclose(got, want, rtol=0.02,
                           atol=0.02 * mx.abs(want).max().item()).item()
    assert _blocks_are_single_tokens(lm)


def test_a_decode_step_starts_before_it_is_built(monkeypatch):
    """A short block goes to the GPU a few layers at a time, a prompt chunk
    in one piece; the numbers are the same."""
    from mlx_lm.models.mistral5 import language
    lm = M5.model().language_model
    ids = mx.random.randint(0, 96, (1, 12))
    started = []
    real = mx.async_eval
    monkeypatch.setattr(language.mx, "async_eval",
                        lambda *a: started.append(a) or real(*a))

    def run(every):
        monkeypatch.setattr(language, "START_EVERY", every)
        cache = lm.make_cache()
        mx.eval(lm(ids[:, :9], cache=cache))
        assert started == []
        out = lm(ids[:, 9:], cache=cache)
        mx.eval(out)
        n = len(started)
        started.clear()
        return out, n
    whole, none = run(100)
    parts, some = run(1)
    assert none == 0 and some == len(lm.layers)
    assert mx.array_equal(whole, parts).item()
