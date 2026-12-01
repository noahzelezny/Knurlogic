"""Rolling a qwen3_5 / qwen3_5_moe cache list back to a prefix of a
speculative forward without a replay (engine/mtp/caches.Recording,
architecture edit 13): after `rollback(keep)` the list is the one a fresh
forward of only the kept tokens leaves -- the recurrent layers' conv and
recurrent state, the attention layers' rows -- and decoding goes on from it
as from that one; a list that cannot roll forward is restored.

A tiny random float32 qwen3_5_moe (two recurrent layers, two attention).
The rebuilt state is the scan over tensors a WIDER forward computed, and
the recurrent kernels' float sums move with the forward's width (see
test_batch_drafting.py), so states are compared to TOL, not bit for bit."""
import importlib

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

import fixtures_vision_qwen as FQ
import test_batch_drafting as TB
from mlx.utils import tree_flatten, tree_unflatten

W = 4                 # the speculative forward's width
TOL = 1e-4
VOCAB = FQ.TEXT["qwen3_5_moe"]["vocab_size"]


@pytest.fixture(scope="module")
def model():
    from knurlogic.engine import register
    register.register("qwen3_5_moe", override=True)
    m = importlib.import_module("mlx_lm.models.qwen3_5_moe")
    model = m.Model(m.ModelArgs.from_dict(
        dict(FQ.TEXT["qwen3_5_moe"], model_type="qwen3_5_moe")))
    shapes = {k: v.shape for k, v in tree_flatten(model.parameters())}
    model.update(tree_unflatten(
        [(k, mx.array(v)) for k, v in FQ.init_weights(shapes, 0).items()]))
    mx.eval(model.parameters())
    return model


def _ids(n, seed):
    return np.random.default_rng(seed).integers(3, VOCAB - 1, size=n).tolist()


def _fed(model, prompt, decode):
    """A fresh cache fed `prompt` in one prefill, then `decode` 1-wide."""
    c = model.make_cache()
    model(mx.array([prompt]), cache=c)
    for t in decode:
        model(mx.array([[t]]), cache=c)
    return c


def _merged(model, prompts, decode):
    """Rows of different lengths merged as the batch engine merges them,
    then `decode` 1-wide steps."""
    from mlx_lm.generate import _merge_caches
    c = _merge_caches([_fed(model, p, []) for p in prompts])
    for t in decode:
        model(mx.array([[t]] * len(prompts)), cache=c)
    return c


def _state(c):
    """A cache's arrays by name: a recurrent cache's slots, an attention
    cache's filled rows."""
    if hasattr(c, "cache"):
        return {f"slot{i}": x for i, x in enumerate(c.cache)}
    k, v = c.keys_and_values() if hasattr(c, "keys_and_values") else c.state[:2]
    return {"keys": k, "values": v}


def _position(c):
    return c.size() if hasattr(c, "_idx") else getattr(c, "offset", None)


def _same_state(a, b):
    for i, (ca, cb) in enumerate(zip(a, b)):
        assert getattr(ca, "spec", None) is None, f"layer {i} still records"
        pa, pb = _position(ca), _position(cb)
        assert (pa is None) == (pb is None)
        if pa is not None:
            assert mx.array_equal(mx.array(pa), mx.array(pb)).item(), (i, pa, pb)
        sa, sb = _state(ca), _state(cb)
        for n in sa:
            x, y = sa[n], sb[n]
            assert x.shape == y.shape, (i, n, x.shape, y.shape)
            d = mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max()
            assert d.item() < TOL, (f"layer {i} {n}", d.item())


def _same_after(model, a, b, rows):
    """The same next steps on both: three 1-wide, then a 3-wide."""
    rng = np.random.default_rng(7)
    for width in (1, 1, 1, 3):
        ids = mx.array(rng.integers(3, VOCAB - 1, size=(rows, width)).tolist())
        la, lb = model(ids, cache=a), model(ids, cache=b)
        assert mx.abs(la - lb).max().item() < 100 * TOL
        assert mx.array_equal(la.argmax(-1), lb.argmax(-1)).item()


def _record_then_rollback(model, cache, block, keep):
    from knurlogic.engine.mtp import caches as C
    snaps = C.snapshot(cache, copy=False, record=True)
    assert {s[0] for s in snaps} == {
        "state", "battn" if len(block) > 1 else "attn"}
    model(mx.array(block), cache=cache)
    assert C.rollback(cache, snaps, keep, trim=True)


@pytest.mark.parametrize("keep", list(range(W + 1)))
@pytest.mark.parametrize("prompt,decode", [(9, 0), (40, 0), (9, 3), (2, 5)])
def test_a_rolled_back_list_is_one_fed_only_the_kept_tokens(model, prompt,
                                                            decode, keep):
    p, dec, block = _ids(prompt, 1), _ids(decode, 2), [_ids(W, 3)]
    a, b = _fed(model, p, dec), _fed(model, p, dec)
    _record_then_rollback(model, a, block, keep)
    if keep:
        model(mx.array([block[0][:keep]]), cache=b)
    _same_state(a, b)
    _same_after(model, a, b, 1)


@pytest.mark.parametrize("keep", list(range(W + 1)))
@pytest.mark.parametrize("decode", [0, 3])
def test_a_merged_batch_of_rows_of_different_lengths_rolls_back(
        model, keep, decode):
    """Rows at 26, 7 and 13 tokens: the merged attention caches are
    left-padded, so their rows are masked from the padding on."""
    prompts = [_ids(26, 1), _ids(7, 4), _ids(13, 5)]
    a = _merged(model, prompts, _ids(decode, 6))
    b = _merged(model, prompts, _ids(decode, 6))
    block = [_ids(W, 10 + i) for i in range(3)]
    _record_then_rollback(model, a, block, keep)
    if keep:
        model(mx.array([r[:keep] for r in block]), cache=b)
    _same_state(a, b)
    _same_after(model, a, b, 3)


@pytest.mark.parametrize("keep", [1, 2, 3])
def test_a_recurrent_layer_rebuilds_its_state_under_a_mask(model, keep):
    """The layer alone, three rows, some positions masked out of the scan:
    what it leaves on the Recording is the state of a forward of the first
    `keep` positions under the same mask."""
    from mlx_lm.models.cache import ArraysCache

    from knurlogic.engine.mtp.caches import Recording
    layer = next(lyr for lyr in model.layers if lyr.is_linear).linear_attn
    rng = np.random.default_rng(11)
    D = model.args.text_config["hidden_size"]
    warm = mx.array(rng.normal(size=(3, 5, D)).astype(np.float32))
    x = mx.array(rng.normal(size=(3, W, D)).astype(np.float32))
    mask = mx.array([[True, True, True, True], [False, True, True, True],
                     [True, False, True, False]])

    def warmed():
        c = ArraysCache(size=2)
        layer(warm, None, c)
        return c
    a, b = warmed(), warmed()
    a.spec = Recording(a, list(a.cache))
    layer(x, mask, a)
    (width, after), = a.spec.fed
    assert width == W
    got = after(keep)
    layer(x[:, :keep], mask[:, :keep], b)
    for g, want in zip(got, b.cache):
        assert g.shape == want.shape
        assert mx.abs(g - want).max().item() < TOL


def test_a_list_that_cannot_roll_forward_is_restored(model):
    """Two forwards since the snapshot are not one recorded verify, and a
    family that does not record never trims its attention caches to a
    prefix: `rollback` refuses both and restores the snapshot (the caller
    replays)."""
    from knurlogic.engine.mtp import caches as C
    p = _ids(9, 1)
    for record, forwards in ((True, 2), (False, 1)):
        a, b = _fed(model, p, []), _fed(model, p, [])
        snaps = C.snapshot(a, copy=False, record=record)
        for i in range(forwards):
            model(mx.array([_ids(3, 2 + i)]), cache=a)
        assert not C.rollback(a, snaps, 2, trim=record)
        _same_state(a, b)
        _same_after(model, a, b, 1)


def test_a_right_padded_forward_is_not_rolled_forward(model):
    """A forward under `lengths` (a batch's right-padded prefill) records
    that no prefix of it can be rebuilt."""
    from knurlogic.engine.mtp import caches as C
    a = _fed(model, _ids(9, 1), [])
    rec = [c for c in a if hasattr(c, "cache")]
    for c in rec:
        c.prepare(lengths=[2])
    snaps = C.snapshot(a, copy=False, record=True)
    model(mx.array([_ids(3, 2)]), cache=a)
    assert all(c.spec.fed == [(3, None)] for c in rec)
    assert not C.rollback(a, snaps, 1, trim=True)
    assert all(c.spec is None for c in rec)


def test_keeping_every_token_or_none_ends_the_record(model):
    from knurlogic.engine.mtp import caches as C
    p, block = _ids(9, 1), [_ids(W, 3)]
    a, b = _fed(model, p, []), _fed(model, p, [])
    snaps = C.snapshot(a, copy=False, record=True)
    model(mx.array(block), cache=a)
    model(mx.array(block), cache=b)
    C.release(a, snaps)
    _same_state(a, b)
    c, d = _fed(model, p, []), _fed(model, p, [])
    snaps = C.snapshot(c, copy=False, record=True)
    model(mx.array(block), cache=c)
    C.restore(c, snaps)
    _same_state(c, d)
    _same_after(model, c, d, 1)


def test_a_plain_forward_records_nothing(model):
    """No snapshot, no `spec`: the layer stashes nothing."""
    a = _fed(model, _ids(9, 1), _ids(2, 2))
    assert all(getattr(c, "spec", None) is None for c in a)


def test_recording_is_a_family_fact_a_headless_rank_answers_too(model):
    """A split's follower holds no head and must take rank 0's path."""
    import types

    from knurlogic.engine.mtp import registry
    for name in ("qwen3_5", "qwen3_5_moe"):
        assert registry.FAMILIES[name].cache_semantics == "record"
    assert registry.FAMILIES["glm5_next"].cache_semantics == "reassign"
    assert registry.records(model)
    assert not registry.records(types.SimpleNamespace(
        model_type="no-such-family", args=None))


@pytest.mark.parametrize("vocab", [512, 8])
def test_a_rejected_draft_commits_without_another_forward(vocab, monkeypatch):
    """Through the batch engine on the tiny qwen3_5 with a random head
    (rejected almost every step at vocab 512, accepted often at 8): every
    rejection rolls back, no step runs a second trunk forward, and the
    tokens are mlx-lm's own."""
    from mlx_lm.generate import BatchGenerator

    from knurlogic.engine.mtp import batch_loop
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = TB._tiny(vocab)
    plain = TB._run(BatchGenerator(model, prefill_step_size=16), prompts, 60)
    rolled, forwards, real = [], [], batch_loop.rollback

    def spy(caches, snaps, keep, **kw):
        rolled.append(real(caches, snaps, keep, **kw))
        return rolled[-1]
    monkeypatch.setattr(batch_loop, "rollback", spy)
    gen = MTPBatchGenerator(model, head, stats={}, prefill_step_size=16)
    trunk = gen._batch.model

    def counted(ids, **kw):
        forwards.append(int(ids.shape[1]))
        return trunk(ids, **kw)
    gen._batch.model = counted
    steps = gen._batch._draft_step

    def one_forward(*a, **kw):
        n, r = len(forwards), len(rolled)
        out = steps(*a, **kw)
        if len(rolled) > r:
            # a rejection (a step cut at a row's last token takes a plain
            # step instead, and never asks for a rollback)
            assert len(forwards) - n == 1, "a rollback was followed by a forward"
        return out
    gen._batch._draft_step = one_forward
    assert TB._run(gen, prompts, 60) == plain
    assert rolled and all(rolled)
    assert 2 in forwards


def test_a_step_that_raises_leaves_nothing_recording(monkeypatch):
    """A verify that fails (the generator fails its rows and carries on)
    must not leave a Recording on a cache: every later forward would be
    noted on it."""
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = TB._tiny(8)
    gen = MTPBatchGenerator(model, head, stats={}, prefill_step_size=16)
    trunk, seen = gen._batch.model, []

    def failing(ids, **kw):
        if ids.shape[1] == 2 and not seen:
            trunk(ids, **kw)
            seen.extend(gen._batch.cache)
            assert any(getattr(c, "spec", None) is not None for c in seen)
            raise RuntimeError("the verify failed")
        return trunk(ids, **kw)
    gen._batch.model = failing
    gen.insert(prompts[:1], max_tokens=[8])
    for _ in range(6):
        gen.next()
        if seen:
            break
    gen.close()
    assert seen and all(getattr(c, "spec", None) is None for c in seen)


def test_committed_drafts_are_the_tokens_that_went_out_from_a_draft(
        monkeypatch):
    """Three rows at vocab 8, where drafts are often accepted. `accepted`
    is the head's verdicts; `committed` the drafts that went out as tokens,
    fewer in a batch: when one row rejects, every row rolls back to t1 and
    feeds its t2 again as a plain token. Status carries both."""
    from knurlogic.engine.mtp import binding
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = TB._tiny(8)
    stats: dict = {}
    gen = MTPBatchGenerator(model, head, stats=stats, prefill_step_size=16)
    step, drafted, last = gen._batch.step, {}, {}

    def watched():
        out = step()
        for rs in out:
            drafted[rs.uid] = drafted.get(rs.uid, 0) + sum(
                e.from_draft for e in rs.tokens)
            last[rs.uid] = rs
        return out
    gen._batch.step = watched
    TB._run(gen, prompts, 60)
    assert len(last) == 3
    for uid, rs in last.items():
        assert rs.committed == drafted[uid]
        assert rs.committed <= rs.accepted <= rs.steps
    assert 0 < stats["committed_drafts"] == sum(drafted.values())
    assert stats["committed_drafts"] < stats["accepted"]
    monkeypatch.setattr(binding, "DRAFT", dict(binding.DRAFT, **stats))
    shown = binding.drafting_status()
    assert shown["acceptance"] == stats["accepted"] / stats["steps"]
    assert shown["committed_per_step"] == (
        stats["committed_drafts"] / stats["steps"])
