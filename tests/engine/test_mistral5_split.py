"""Mistral 5 cut into pipeline stages, and its caches per layer and head.

The ring tests run two processes on 127.0.0.1 (pipeline_ring_worker); the
rest pass messages inside one process, so three stages, and what each may
not evaluate, are checked without a ring. Tiny random models in bf16.
"""
from types import SimpleNamespace as NS

import pytest

mx = pytest.importorskip("mlx.core")

import numpy as np
from test_pipeline import _ring

from knurlogic.engine.arrays import arrays_of
from knurlogic.engine.prompt_cache import layers as LY
from knurlogic.engine.prompt_cache import slices as SL
from knurlogic.engine.split import pipeline as PL
from knurlogic.engine.split import tensor as T
from knurlogic.engine.split import tensor_rules as TRL
from tests.support import mistral5_checkpoint as M5

IDS = [5, 17, 3, 90, 42, 7, 64, 11, 23, 8, 2, 41]
THEN = [31, 8, 43, 32]


# ------------------------------------------------------------- two processes

@pytest.mark.parametrize("counts", ["1,3", "2,2", "3,1"])
def test_a_two_rank_pipeline_computes_the_whole_models_logits(tmp_path,
                                                              counts):
    """Bit for bit: the same arithmetic, moved between processes."""
    d = _ring(tmp_path, "logits", "mistral5", counts)
    assert d["info"]["dtypes"] == ["mlx.core.bfloat16"] * 2
    assert np.array_equal(np.array(d["whole"]), np.array(d["split"]))


@pytest.mark.parametrize("counts", ["1,3", "3,1"])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("drafting", ["1", "3", ""],
                         ids=["mtp", "mtp of 3", "plain"])
def test_the_pipeline_makes_the_unsplit_engines_tokens(tmp_path, counts, rows,
                                                       drafting):
    d = _ring(tmp_path, "mtp", "1", "pipeline", "mistral5", counts, str(rows),
              drafting)
    assert d["split"] == d["whole"]
    assert [len(t) for t in d["split"]] == [40] * rows
    # not a loop, which would hide a corrupted state
    assert all(len(set(zip(t, t[1:], t[2:]))) > 15 for t in d["split"])
    assert d["calls"][0] == d["calls"][1]
    if drafting:
        assert 0 < d["accepted"] < d["drafted"] * int(drafting)
    else:
        assert d["drafted"] == 0


def test_a_cache_saved_under_one_cut_restores_under_another(tmp_path):
    d = _ring(tmp_path, "pcache", "mistral5", "1,3", "3,1",
              str(tmp_path / "pc"))
    assert len(d["committed"]) == d["split_n"] == d["whole_n"] == 1
    assert d["split"] == d["whole"] == d["fresh"]
    assert d["one"] == d["one_ref"]


# ------------------------------------------------- stages inside one process

class _Wire:
    """mx.distributed's send and recv between stages run one after another,
    first stage first."""

    def __init__(self, monkeypatch):
        self.sent: list = []
        monkeypatch.setattr(mx.distributed, "send", self._send)
        monkeypatch.setattr(mx.distributed, "recv", self._recv)
        # every rank loads the same model: the same dtype code
        monkeypatch.setattr(PL, "gather_ints",
                            lambda group, row: [row] * group.size())

    def _send(self, x, dst, group=None):
        assert dst == group.rank() - 1
        self.sent.append((dst, x))
        return x

    def _recv(self, shape, dtype, src, group=None):
        ((dst, x),) = self.sent
        self.sent.clear()
        assert (dst, src) == (group.rank(), group.rank() + 1)
        assert (tuple(shape), dtype) == (x.shape, x.dtype)
        return x


def _stages(counts, prepare=lambda m: m):
    """[(rank, model)] of a pipeline, the first stage first."""
    n = len(counts)
    out = []
    for r in range(n):
        m = prepare(M5.model())
        PL.split(m, NS(rank=lambda r=r: r, size=lambda: n),
                 PL.bounds_of(counts))
        out.append((r, m))
    return out[::-1]


def _through(stages, caches, ids, **kw):
    for (_, m), c in zip(stages, caches):
        y = m(ids, cache=c, **kw)
    mx.eval(y)
    return y


@pytest.mark.parametrize("counts", [[1, 1, 2], [2, 1, 1], [1, 3], [4]])
def test_each_stage_evaluates_only_its_own_part(monkeypatch, counts):
    """Three streams cross every cut. Only the first stage's embedding is
    read, only rank 0's read-out, norm and lm_head: elsewhere they are NaN."""
    wire = _Wire(monkeypatch)
    model = M5.model()
    whole = model.make_cache()
    stages = _stages(counts)
    for r, m in stages:
        lm = m.language_model
        if r > 0:
            for p in (lm.model.wide_residual_readout, lm.model.norm,
                      lm.lm_head):
                p.update({k: v * mx.nan for k, v in p.parameters().items()})
        if r < len(counts) - 1:
            e = lm.model.embed_tokens
            e.weight = e.weight * mx.nan
    caches = [m.make_cache() for _, m in stages]
    shapes = []
    real = wire._send
    monkeypatch.setattr(mx.distributed, "send", lambda x, dst, group=None: (
        shapes.append(x.shape), real(x, dst, group))[1])
    for ids in ([IDS, IDS[::-1]], [[3], [4]], [[9, 1, 2], [5, 6, 7]]):
        want = model(mx.array(ids), cache=whole)
        shapes.clear()
        got = _through(stages, caches, mx.array(ids))
        assert mx.array_equal(got, want).item()
        assert shapes == [(2, len(ids[0]), 3, 64)] * (len(counts) - 1)
    # each stage's caches are the whole model's
    for a, b in zip([c for cs in caches for c in cs], whole):
        xs, ys = list(arrays_of(a)), list(arrays_of(b))
        assert len(xs) == len(ys) and all(map(mx.array_equal, xs, ys))


# -------------------------------------------------------------- the caches

def test_a_wrapped_stage_knows_its_caches_cut(monkeypatch):
    """A pipeline stage reads its layers' cut through its Recv and Send, so
    it can join slices a tensor split saved."""
    _Wire(monkeypatch)
    want = TRL.cache_cuts(M5.model())
    assert [c and c[:2] for c in want] == [("gdp", 2), ("gdp", 2), None,
                                           ("gdp", 2)]
    counts = [1, 2, 1]
    for r, m in _stages(counts):
        s, e = PL.bounds_of(counts)[r]
        part = LY.part_of(NS(model=m, cache_layout={
            "split": "pipeline", "rank": r, "world": 3,
            "bounds": PL.bounds_of(counts)}))
        assert part.cuts == tuple(want[s:e])


def test_the_cut_of_a_gdp_cache_is_one_heads_own():
    """A gated delta product holding head j's weights alone, continued from
    the cut of the whole one's cache, ends at the cut of what the whole one
    ends at: window (q, k and v groups) and state are cut by head."""
    model = M5.model()
    model.set_dtype(mx.float32)
    whole = model.layers[1].attention
    arch = type(whole)
    spec = TRL.cache_cuts(model)[1]
    cache = model.make_cache()[1]
    mx.random.seed(1)
    x = mx.random.normal((2, 20, 64))
    whole(x[:, :12], cache)
    before = [SL.cut(cache, spec, j, j + 1) for j in range(2)]
    whole(x[:, 12:], cache)
    rows = {"qkv": [whole.q_size, whole.q_size + whole.k_size],
            "conv": [whole.q_size, whole.q_size + whole.k_size]}
    for j, part in enumerate(before):
        cfg = NS(gdp=dict(M5.params()["gdp"], n_qk_heads=1), hidden_size=64,
                 rms_norm_eps=1e-5)
        one = arch(cfg)
        for name, m in whole.children().items():
            if name in ("qkv", "conv", "wo_gate", "w_decay", "w_beta"):
                one[name].update(T.split_params(
                    m.parameters(), lambda p, a: 0, j, 2, rows.get(name, 1)))
        for name in ("A_log", "dt_bias"):
            one[name] = whole[name][j:j + 1]
        one(x[:, 12:], part)
        want = SL.cut(cache, spec, j, j + 1)
        for a, b in zip(part.cache, want.cache):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert mx.allclose(a, b, atol=1e-5).item()
    assert SL.cut(cache, spec, 0, 1).cache[1].shape == (2, 1, 16, 32)


def test_a_restored_entry_keeps_the_dtypes_it_was_saved_with(tmp_path):
    """The state in float32 beside a bf16 window, K joined with the
    indexer's keys, and the drafting head's cache after the layers."""
    from mlx_lm.models.cache import LRUPromptCache
    model = M5.model()
    cache = model.make_cache()
    model(mx.array([IDS]), cache=cache)
    head = model.make_cache()[2]               # the head's is a KVCache too
    k = mx.random.normal((1, 1, 11, 64)).astype(mx.bfloat16)
    head.update_and_fetch(k, k[..., :32])
    store = LY.Store(tmp_path, LY.shard_key("/nonexistent/m5"),
                     LY.part_of(NS(model=model, cache_layout=None)),
                     draft={"head": "mistral5"})
    lru = LRUPromptCache(max_size=2)
    lru.insert_cache("m", list(IDS), [*cache, head])
    store.save(lru, sweep_after=False)
    ((_, toks, back, *_),) = store.read(store.candidates(2))
    assert toks == IDS and len(back) == 5
    gdp, mqa = back[0], back[2]
    assert [a.dtype for a in gdp.cache] == [mx.bfloat16, mx.float32]
    assert mqa.offset == 12
    assert mqa.keys.shape[-1] == 64 and mqa.values.shape[-1] == 32
    for a, b in zip([*cache, head], back):
        for x, y in zip(arrays_of(a), arrays_of(b)):
            assert x.dtype == y.dtype and mx.array_equal(x, y)
    nxt = mx.array([[THEN]]).reshape(1, 4)
    assert mx.array_equal(model(nxt, cache=cache),
                          model(nxt, cache=back[:4])).item()


# --------------------------------------------------------------- placing it

def test_a_consolidated_release_is_placed_on_a_pipeline_only(tmp_path):
    from knurlogic.tuning import placement
    M5.write(tmp_path / "m", M5.model())
    shape = placement.shape_of(str(tmp_path / "m"), 2, "pipeline")
    assert shape["refusals"] == [] and len(shape["layer_bytes"]) == 4
    assert all(shape["layer_bytes"]) and shape["leader_bytes"] > 0
    machines = [{"name": n, "chip": "Apple M4 Max", "links": [],
                 "working_set_bytes": 64 << 30, "bandwidth_gbs": None}
                for n in ("a", "b")]
    got = placement.placement(machines, shape, "pipeline")
    assert sum(got["layers"]) == 4 and min(got["layers"]) >= 1
    tensor = placement.shape_of(str(tmp_path / "m"), 2, "tensor")
    assert tensor["refusals"] == ["mistral5 is unknown to the tensor split"]


# ---------------------------------------------------------- the memory guard

@pytest.mark.parametrize("heads,measured", [
    # MiB above rest for one sparse MQA at the released widths, by (context,
    # chunk): Metal, bf16, random weights; Nano's 4 indexer heads, Flash's 8
    (4, {(2733, 2048): 1833, (16384, 2048): 2035, (262144, 2048): 2184,
         (1048576, 512): 4849, (1048576, 2048): 5396}),
    (8, {(2733, 2048): 1933, (16384, 2048): 2140, (262144, 512): 1957,
         (1048576, 512): 5825, (1048576, 2048): 6490})])
def test_a_long_prompts_transient_is_read_off_what_a_chunk_reads(heads,
                                                                 measured):
    """From one 2733-token warm-up at chunk 2048 the guard's reading, with
    its quarter and 4 GiB floor, covers what was measured, and stays under a
    tenth of what the whole context as the key says at 1M tokens."""
    from knurlogic.tuning import transients
    lm = M5.model().language_model
    lm.config.dsa = dict(lm.config.dsa, topk=2048, n_heads=heads)
    lm.config.head_dim = 256
    span = lm.prefill_span
    (ctx, chunk), first = next(iter(measured.items()))

    def read(at, span):
        line: dict = {}
        transients.record(line, transients.prefill_x(ctx, chunk, span), first)
        return transients.line(line, transients.prefill_x(*at, span))
    for at, mib in measured.items():
        assert max(4096, 1.25 * read(at, span)) >= mib, at
    far = (1048576, 2048)
    assert read(far, span) < read(far, None) / 10
