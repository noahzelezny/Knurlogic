"""DSpark on qwen3_5_moe (families/qwen/heads/qwen3_5_dspark.py through
engine/mtp/block_loop.py): a tiny random trunk and a random sidecar built
here. The sidecar is found, chosen and checked against the config; the
window cache holds what the spec says; and block drafting emits plain
decoding's tokens, greedy and seeded, at every shape the spec names
(stage count, normed targets, window, target count)."""
import importlib
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

import fixtures_vision_qwen as FQ
import test_deepseek_v4_dspark as D
from mlx.utils import tree_flatten, tree_unflatten

K = 4
VOCAB = FQ.TEXT["qwen3_5_moe"]["vocab_size"]
NOISE = VOCAB - 1
INTER = 64                      # the stage MLP's width: the sidecar's alone
DSPARK = {"dspark_block_size": K, "dspark_target_layer_ids": [1, 3],
          "dspark_markov_rank": 8, "dspark_noise_token_id": NOISE,
          "dspark_window": 6, "dspark_num_stages": 2}
PROMPT = [int(t) for t in np.random.default_rng(3).integers(3, VOCAB - 1, 40)]
PROMPTS = {"one-row": [PROMPT],
           "three-rows": [PROMPT, PROMPT[:5], PROMPT[7:23]]}


def _model(**over):
    """The tiny float32 qwen3_5_moe of the split tests, its config
    carrying the dspark_* keys (`over` on top of DSPARK and the tiny
    text config)."""
    from knurlogic.engine import register
    register.register("qwen3_5_moe", override=True)
    m = importlib.import_module("mlx_lm.models.qwen3_5_moe")
    cfg = dict(FQ.TEXT["qwen3_5_moe"], model_type="qwen3_5_moe",
               **(DSPARK | over))
    model = m.Model(m.ModelArgs.from_dict(cfg))
    _fill(model, 0)
    return model


def _fill(module, seed):
    shapes = {k: v.shape for k, v in tree_flatten(module.parameters())}
    module.update(tree_unflatten(
        [(k, mx.array(v)) for k, v in FQ.init_weights(shapes, seed).items()]))
    mx.eval(module.parameters())


def _sidecar(model, d, seed=1):
    """A random sidecar for `model`'s config, written into `d` as
    VQ Lab's trainer lays it out. -> its path."""
    from knurlogic.engine.families.qwen.heads import qwen3_5_dspark as Q
    from knurlogic.engine.mtp import registry
    spec = registry.resolve(model)
    head = Q.QwenDSparkHead(model, spec.arch_module(model))
    D_ = head.args.hidden_size
    head._prepare({f"stages.{i}.mlp.gate_proj.weight":
                   types.SimpleNamespace(shape=(INTER, D_))
                   for i in range(head.n_stages)})
    _fill(head.m, seed)
    d.mkdir(parents=True, exist_ok=True)
    head.save(d / Q.SIDECAR_NAME)
    return d / Q.SIDECAR_NAME


def _head(model, d):
    from knurlogic.engine.mtp import registry
    _sidecar(model, d)
    return registry.load_head(model, model_path=d)


def test_the_dspark_sidecar_is_chosen_and_laid_out_as_the_spec(tmp_path):
    from knurlogic.engine.families.qwen.heads.qwen3_5_dspark import (
        QwenDSparkHead,
    )
    model = _model()
    head, spec = _head(model, tmp_path)
    assert isinstance(head, QwenDSparkHead) and head.block_size == K
    assert spec.head.endswith(":QwenDSparkHead")
    assert head.capture_paths() == ["layers.2", "norm"]
    keys = set(head.tensors())
    assert all(k.startswith(("mtp.0.", "mtp.1.")) for k in keys)
    assert {"mtp.0.main_proj.weight", "mtp.0.main_norm.weight",
            "mtp.1.norm.weight", "mtp.1.markov_head.markov_w1.weight",
            "mtp.1.confidence_head.proj.weight",
            "mtp.0.self_attn.q_norm.weight"} <= keys
    assert "mtp.1.main_proj.weight" not in keys
    assert "mtp.0.norm.weight" not in keys
    assert head.m.stages[0].mlp.gate_proj.weight.shape[0] == INTER


def test_a_trunk_without_the_config_keeps_its_one_token_head(tmp_path):
    """No dspark_block_size: the block drafter's sidecar is refused by
    name, as DeepSeek's is."""
    from knurlogic.engine.mtp import registry
    path = _sidecar(_model(), tmp_path)
    plain = _model(dspark_block_size=0)
    with pytest.raises(ValueError, match="dspark_block_size"):
        registry.load_head(plain, sidecar=path)


@pytest.mark.parametrize("config,why", [
    ({"dspark_target_layer_ids": [0, 1, 3]},
     r"main_proj is \(128, 256\).*\[0, 1, 3\] need \(128, 384\)"),
    ({"dspark_num_stages": 3}, r"stages \[0, 1\].*dspark_num_stages is 3"),
    ({"dspark_target_norm": True}, "has no target_norms.*is True"),
    ({"dspark_target_norm": "true"}, "has no target_norms.*is True"),
])
def test_a_sidecar_that_disagrees_with_the_config_is_refused(
        tmp_path, config, why):
    from knurlogic.engine.mtp import registry
    path = _sidecar(_model(), tmp_path)
    with pytest.raises(ValueError, match=why):
        registry.load_head(_model(**config), sidecar=path)


@pytest.mark.parametrize("value,on", [
    (None, False), (False, False), (True, True), ("true", True)])
def test_target_norm_is_on_only_when_the_config_says_true(value, on):
    from knurlogic.engine.families.qwen.heads.qwen3_5_dspark import (
        QwenDSparkHead,
    )
    from knurlogic.engine.mtp import registry
    model = _model(dspark_target_norm=value)
    head = QwenDSparkHead(model, registry.resolve(model).arch_module(model))
    assert head.target_norm is on
    assert hasattr(head.m.stages[0], "target_norms") == on


@pytest.mark.parametrize("value", ["false", "True", 1, "yes"])
def test_a_target_norm_that_is_not_true_is_refused_not_read_as_on(value):
    from knurlogic.engine.families.qwen.heads.qwen3_5_dspark import (
        QwenDSparkHead,
    )
    from knurlogic.engine.mtp import registry
    model = _model(dspark_target_norm=value)
    with pytest.raises(ValueError, match="dspark_target_norm must be true"):
        QwenDSparkHead(model, registry.resolve(model).arch_module(model))


def test_a_packed_sidecar_binds_by_its_tensors_and_drafts_exactly(
        tmp_path, monkeypatch):
    """Any linear may be packed later (the spec): the stages' linears and
    the Markov and confidence heads at 8-bit affine, the recipe read off
    the tensors. The packed head's blocks are close to the float one's,
    and its drafting still emits plain decoding's tokens."""
    from mlx import nn

    from knurlogic.engine.families.qwen.heads import qwen3_5_dspark as Q
    from knurlogic.engine.mtp import registry
    model = _model(dspark_markov_rank=32)    # every input a multiple of 32
    d = _packed(model, tmp_path, {Q.TARGETS_KEY: "[1, 3]"})
    ref, _ = registry.load_head(model, sidecar=tmp_path / "float"
                                / Q.SIDECAR_NAME)
    head, _ = registry.load_head(model, model_path=d)
    st = head.m.stages
    assert isinstance(st[0].main_proj, nn.QuantizedLinear)
    assert isinstance(st[0].self_attn.q_proj, nn.QuantizedLinear)
    assert isinstance(st[1].mlp.down_proj, nn.QuantizedLinear)
    assert isinstance(st[1].markov_head.markov_w2, nn.QuantizedLinear)
    assert isinstance(st[1].confidence_head.proj, nn.QuantizedLinear)
    h, t = _main_h(head, 1, 9), mx.array([7])
    x, _ = ref.block(t, ref.advance(h, ref.make_draft_cache()))
    cache = head.advance(h, head.make_draft_cache())
    xq, _ = head.block(t, cache)
    assert float(mx.abs(x - xq).max()) < 0.1 * float(mx.abs(x).max())
    ids, _, conf = head.draft(t, cache)
    assert ids.shape == (1, K + 1) and conf.shape == (1, K)
    plain, _ = _generate(model, None, [PROMPT], 16, monkeypatch)
    _guess(head, [PROMPT + plain[0]])
    draft, stats = _generate(model, head, [PROMPT], 16, monkeypatch)
    assert stats["accepted"] > 0 and draft == plain


def _packed(model, d, meta):
    """`model`'s random sidecar with every linear at 8-bit affine, written
    under `d` with `meta` as its metadata. -> its folder."""
    from mlx import nn

    from knurlogic.engine.families.qwen.heads import qwen3_5_dspark as Q
    from knurlogic.engine.mtp import registry
    ref, _ = _head(model, d / "float")
    head = Q.QwenDSparkHead(model, registry.resolve(model).arch_module(model))
    head.load_weights(ref.tensors())
    nn.quantize(head.m, group_size=32, bits=8)
    (d / "packed").mkdir()
    mx.save_safetensors(str(d / "packed" / Q.SIDECAR_NAME), head.tensors(),
                        metadata={"format": "mlx", **meta})
    return d / "packed"


def test_the_metadatas_target_layers_check_the_config(tmp_path):
    """The config names the target layers; a sidecar that says which it
    was trained on must agree, packed or not, and a packed main_proj
    (whose shapes cannot show its target count: 2 targets at 8-bit /
    group 32 have 4 targets' shapes at 4-bit / group 64) must say."""
    from knurlogic.engine.families.qwen.heads import qwen3_5_dspark as Q
    from knurlogic.engine.mtp import registry
    two = _model(dspark_markov_rank=32)                      # targets [1, 3]
    four = _model(dspark_target_layer_ids=[0, 1, 2, 3], dspark_markov_rank=32)
    said = {Q.TARGETS_KEY: "[1, 3]"}
    packed = _packed(two, tmp_path / "said", said)
    assert registry.load_head(two, model_path=packed)[0].targets == [1, 3]
    with pytest.raises(ValueError, match=r"trained on.*\[1, 3\].*"
                                         r"config says \[0, 1, 2, 3\]"):
        registry.load_head(four, model_path=packed)
    with pytest.raises(ValueError, match="packed and its metadata has no"):
        registry.load_head(two, model_path=_packed(two, tmp_path / "bare", {}))
    # unpacked: the metadata is checked when it is there, and need not be
    plain = _sidecar(two, tmp_path / "plain")
    assert registry.load_head(two, sidecar=plain)[0].targets == [1, 3]
    head = Q.QwenDSparkHead(two, registry.resolve(two).arch_module(two))
    head.load_weights(registry.load_head(two, sidecar=plain)[0].tensors())
    (tmp_path / "wrong").mkdir()
    wrong = tmp_path / "wrong" / Q.SIDECAR_NAME
    mx.save_safetensors(str(wrong), head.tensors(),
                        metadata={"format": "mlx", Q.TARGETS_KEY: "[0, 3]"})
    with pytest.raises(ValueError, match=r"trained on.*\[0, 3\]"):
        registry.load_head(two, sidecar=wrong)


def _main_h(head, B, S, seed=0):
    rng = np.random.default_rng(seed)
    n = len(head.targets) * head.args.hidden_size
    return mx.array(rng.standard_normal((B, S, n)).astype(np.float32))


def test_the_window_is_the_last_committed_positions_however_they_came(
        tmp_path):
    """A block reads the last dspark_window committed positions, roped
    at their own positions: advanced in one pass, in pieces, or as only
    those positions placed where they sit, the block is the same."""
    head, _ = _head(_model(), tmp_path)
    W, S = head.window, 15
    h = _main_h(head, 1, S)
    t = mx.array([7])
    whole = head.advance(h, head.make_draft_cache())
    pieces = head.make_draft_cache()
    for a, b in ((0, 4), (4, 5), (5, 15)):
        head.advance(h[:, a:b], pieces)
    tail = head.make_draft_cache()
    tail.lengths = [S - W]
    head.advance(h[:, S - W:], tail)
    assert whole.keys[0].shape[1] == W and whole.lengths == [S]
    x, logits = head.block(t, whole)
    assert x.shape == (1, K, head.args.hidden_size)
    assert logits.shape == (1, K, VOCAB)
    for other in (pieces, tail):
        x2, logits2 = head.block(t, other)
        assert mx.allclose(x, x2, atol=1e-5) and \
            mx.allclose(logits, logits2, atol=1e-4)
    # one position further back is outside the window: it changes nothing
    far = head.make_draft_cache()
    far.lengths = [S - W - 1]
    head.advance(mx.concatenate([h[:, :1] + 5.0, h[:, S - W:]], axis=1), far)
    assert mx.allclose(x, head.block(t, far)[0], atol=1e-5)


def test_rows_of_a_batch_draft_as_they_would_alone(tmp_path):
    """Rows of different lengths share one cache (the shorter left-padded
    and masked): each row's block is its own."""
    from knurlogic.engine.mtp.block_cache import DSparkCache
    head, _ = _head(_model(), tmp_path)
    rows = [(_main_h(head, 1, 9, 1), 5), (_main_h(head, 1, 3, 2), 11)]
    alone = [head.advance(h, head.make_draft_cache()) for h, _ in rows]
    t = mx.array([tok for _, tok in rows])
    x, logits = head.block(t, DSparkCache.merge(alone))
    ids, _, conf = head.draft(t, DSparkCache.merge(alone))
    assert ids.shape == (2, K + 1) and conf.shape == (2, K)
    for i, c in enumerate(alone):
        xi, li = head.block(t[i:i + 1], c)
        assert mx.allclose(x[i:i + 1], xi, atol=1e-5)
        assert mx.allclose(logits[i:i + 1], li, atol=1e-4)


def _guess(head, seqs):
    """Drafts that are the plain run's tokens (`seqs`: its prompts +
    outputs) for the first r positions of a block and noise after, r from
    0 to K by position and row (test_deepseek_v4_dspark._guess, at this
    head's K and noise id)."""
    real = head.block

    def block(t, cache):
        x, base = real(t, cache)
        want = []
        for i, (p, tok) in enumerate(zip(cache.lengths, t.tolist())):
            seq = next((q for q in seqs if len(q) > p and q[p] == tok), [])
            right = (3 * p + i) % (K + 1)
            want.append([seq[p + 1 + k] if k < right and p + 1 + k < len(seq)
                         else NOISE for k in range(K)])
        hot = mx.arange(base.shape[-1]) == mx.array(want)[..., None]
        return x, base + 100.0 * hot.astype(base.dtype)
    head.block = block


def _generate(model, head, prompts, n, monkeypatch, rows="8", **kw):
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    from knurlogic.engine.mtp.block_loop import BlockBatch
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", rows)
    stats: dict = {}
    gen = MTPBatchGenerator(model, head, stats=stats, prefill_step_size=4)
    assert isinstance(gen._batch, BlockBatch) == (head is not None)
    out, _ = D._run(gen, prompts, n, **kw)
    return out, stats


@pytest.mark.parametrize("rows", list(PROMPTS))
@pytest.mark.parametrize("guess", [False, True], ids=["head", "guess"])
def test_greedy_block_drafting_is_the_plain_steps_token_for_token(
        rows, guess, tmp_path, monkeypatch):
    """`head`: the random stages' own drafts, nearly all rejected (every
    step restores the trunk and replays: Qwen's caches do not roll back
    yet). `guess`: drafts partly right, so steps commit 1 to K + 1 tokens
    and rows of one batch accept different counts."""
    model = _model()
    head, _ = _head(model, tmp_path)
    prompts = PROMPTS[rows]
    plain, _ = _generate(model, None, prompts, 24, monkeypatch)
    if guess:
        _guess(head, [p + o for p, o in zip(prompts, plain)])
    draft, stats = _generate(model, head, prompts, 24, monkeypatch)
    assert stats["steps"] > 0
    if guess:
        assert stats["accepted"] > 0
    assert draft == plain
    assert all(len(t) == 24 for t in draft)


def test_plain_steps_and_block_steps_interleave_exactly(tmp_path,
                                                        monkeypatch):
    """A ceiling of one drafting row: three rows take plain steps (the
    head's cache still takes every committed position), and as they
    finish the last one drafts."""
    model = _model()
    head, _ = _head(model, tmp_path)
    prompts = PROMPTS["three-rows"]
    plain, _ = _generate(model, None, prompts, 24, monkeypatch, rows="1")
    _guess(head, [p + o for p, o in zip(prompts, plain)])
    draft, stats = _generate(model, head, prompts, 24, monkeypatch, rows="1")
    assert stats["steps"] > 0 and draft == plain


def test_a_seeded_row_reproduces_with_drafting(tmp_path, monkeypatch):
    """A seeded row's token at each position is the target's draw under
    that position's key, drafted or not; beside a greedy row."""
    model = _model()
    head, _ = _head(model, tmp_path)
    prompts = [PROMPT, PROMPT[7:23]]
    samp = [{"temp": 0.8, "seed": 1234}, None]
    plain, _ = _generate(model, None, prompts, 20, monkeypatch, sampler=samp)
    _guess(head, [p + o for p, o in zip(prompts, plain)])
    draft, stats = _generate(model, head, prompts, 20, monkeypatch,
                             sampler=samp)
    assert stats["accepted"] > 0
    assert draft == plain
    again, _ = _generate(model, head, prompts, 20, monkeypatch, sampler=samp)
    assert again == draft


@pytest.mark.parametrize("config", [
    {"dspark_num_stages": 1},
    {"dspark_num_stages": 3},
    {"dspark_target_norm": True},
    {"dspark_window": 1},
    {"dspark_window": 64},                   # longer than the prompt
    {"dspark_target_layer_ids": [3]},
    {"dspark_target_layer_ids": [0, 1, 2, 3]},
    {"num_hidden_layers": 8,
     "dspark_target_layer_ids": [0, 1, 3, 4, 6, 7]},
], ids=lambda c: "-".join(f"{k.removeprefix('dspark_')}={v}"
                          for k, v in c.items()))
def test_every_shape_the_spec_names_drafts_exactly(config, tmp_path,
                                                   monkeypatch):
    model = _model(**config)
    head, _ = _head(model, tmp_path)
    assert len(head.m.stages) == config.get("dspark_num_stages", 2)
    assert bool(config.get("dspark_target_norm")) == \
        hasattr(head.m.stages[0], "target_norms")
    assert head.m.stages[0].main_proj.weight.shape[1] == \
        128 * len(head.targets)
    plain, _ = _generate(model, None, [PROMPT], 16, monkeypatch)
    _guess(head, [PROMPT + plain[0]])
    draft, stats = _generate(model, head, [PROMPT], 16, monkeypatch)
    assert stats["accepted"] > 0 and draft == plain
