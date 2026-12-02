"""The qwen3_5 one-token head drafting a block by chaining itself
(head_base.ChainHead, KNURLOGIC_MTP_CHAIN), verified by block_loop.BlockBatch.

Token identity against mlx-lm's own BatchGenerator, greedy, on the tiny
random qwen3_5 of test_batch_drafting (vocab 512: drafts nearly always
rejected; vocab 8: often accepted -- see that file for why not smaller);
seeded sampling reproducing the plain run; the chain against the same
steps taken by hand; the head's cache holding exactly one row per
committed position after every step, whatever was accepted and when a
step raises; and block size 1 being the one-token loop, unchanged."""
import pytest

mx = pytest.importorskip("mlx.core")

import test_batch_drafting as TB
import test_deepseek_v4_dspark as D


def _chain(head, k):
    from knurlogic.engine.mtp.registry import chained
    return chained(head, k)


def _gen(model, head, stats=None):
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    return MTPBatchGenerator(model, head, stats={} if stats is None else stats,
                             prefill_step_size=16)


def _committed(batch):
    """Each row's committed positions: its prompt and what it emitted (t1
    is pending, in no cache yet)."""
    return [n + len(e) for n, e in zip(batch.n_prompt, batch.emitted)]


def _head_rows(batch):
    off = batch.hcache.offset
    return off.tolist() if isinstance(off, mx.array) else [int(off)]


def _watch(gen, on_step):
    """Call on_step(batch, row_steps) after every decode step."""
    b = gen._batch
    real = b.step

    def step():
        out = real()
        on_step(b, out)
        return out
    b.step = step


@pytest.mark.parametrize("vocab", [512, 8])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("k", [2, 3])
def test_greedy_chained_drafting_is_mlx_lms_tokens(k, rows, vocab,
                                                   monkeypatch):
    from mlx_lm.generate import BatchGenerator

    from knurlogic.engine.mtp.block_loop import BlockBatch
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = TB._tiny(vocab)
    prompts = prompts[:rows]
    plain = TB._run(BatchGenerator(model, prefill_step_size=16), prompts, 60)
    stats: dict = {}
    gen = _gen(model, _chain(head, k), stats)
    assert isinstance(gen._batch, BlockBatch)
    assert TB._run(gen, prompts, 60) == plain
    assert stats["steps"] > 0


def test_a_seeded_row_reproduces_with_chained_drafting(monkeypatch):
    """A seeded row's token at each position is the target's draw under
    that position's key, drafted or not; beside a greedy row."""
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = TB._tiny(8)
    prompts = prompts[:2]
    samp = [{"temp": 0.8, "seed": 1234}, None]
    plain, _ = D._run(_gen(model, None), prompts, 40, sampler=samp)
    stats: dict = {}
    draft, _ = D._run(_gen(model, _chain(head, 3), stats), prompts, 40,
                      sampler=samp)
    assert stats["accepted"] > 0
    assert draft == plain
    again, _ = D._run(_gen(model, _chain(head, 3)), prompts, 40,
                      sampler=samp)
    assert again == draft


def test_a_chained_draft_is_the_heads_steps_taken_by_hand():
    """Seed a fresh cache, draft three with the ChainHead, and take the
    same steps with the head's own pieces: the first from `_trunk` on the
    trunk's last hidden state, each further one through `_fuse`, the
    layer at the next position (no mask) and `norm_out` -- no trunk
    norm. Same logits, bit for bit, and the cache back where it was."""
    from mlx_lm.models.cache import KVCache
    model, head, prompts = TB._tiny(512)
    core = model.model
    from knurlogic.engine.mtp.capture import capture_input
    ids = mx.array([prompts[0]])
    with capture_input(core, "norm") as get_h:
        model(ids)
        h = get_h()
    P = ids.shape[1]
    t1 = mx.array([[5]])

    def seeded():
        c = KVCache()
        head.advance(h[:, :P - 1], ids[:, 1:], c)
        return c

    chain = _chain(head, 3)
    c = seeded()
    carried = chain.hidden(h[:, -1:], t1, c)[:, -1]
    got = []

    def pick(k, rows):
        got.append(rows)
        return mx.argmax(rows, axis=-1)
    chain.draft(carried, c, pick)
    assert c.offset == P

    ref = seeded()
    x = head._trunk(h[:, -1:], t1, ref)
    want = [head.project(x)[:, -1].astype(mx.float32)]
    for _ in range(2):
        d = mx.argmax(want[-1], axis=-1)[:, None]
        x = head.norm_out(head.block(head._fuse(x, d), None, ref))
        want.append(head.project(x)[:, -1].astype(mx.float32))
    assert len(got) == 3
    for g, w in zip(got, want):
        assert mx.array_equal(g, w).item()


def _guess(chain, seqs):
    """Drafts right for the first r positions of a step and left to the
    random head after, r from 0 to the drafts asked for, varying with the
    step and the row (test_qwen3_5_dspark._guess for the chain): steps
    commit every count of drafts. A row is found by its position and its
    t1."""
    real = chain.draft
    state = {"steps": 0}

    def draft(carried, cache, pick, n=None):
        b = state["batch"]
        n = chain.block_size if n is None else n
        t1 = b.t1.tolist()
        state["steps"] += 1
        want = []
        for i, (p, tok) in enumerate(zip(_committed(b), t1)):
            seq = next((q for q in seqs if len(q) > p and q[p] == tok), [])
            # every other step all rows alike (a batch commits its
            # fewest), the steps between row by row
            s = state["steps"]
            right = (s // 2 if s % 2 == 0 else s + i) % (n + 1)
            want.append([seq[p + 1 + j] if j < right and p + 1 + j < len(seq)
                         else -1 for j in range(n)])

        def biased(k, rows):
            hot = mx.arange(rows.shape[-1]) == mx.array(
                [w[k] for w in want])[:, None]
            return pick(k, rows + 100.0 * hot.astype(rows.dtype))
        return real(carried, cache, biased, n)
    chain.draft = draft
    return state


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("k", [2, 3])
def test_the_heads_cache_holds_the_committed_positions_after_every_step(
        k, rows, monkeypatch):
    """Whatever a step accepted -- none, some, all -- the head's cache
    ends it at each row's committed positions, as the trunk's does."""
    from mlx_lm.generate import BatchGenerator
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = TB._tiny(512)
    prompts = prompts[:rows]
    plain = TB._run(BatchGenerator(model, prefill_step_size=16), prompts, 40)
    chain = _chain(head, k)
    state = _guess(chain, [p + o for p, o in zip(prompts, plain)])
    gen = _gen(model, chain)
    state["batch"] = gen._batch
    counts = set()

    def check(b, out):
        if b.uids:
            assert _head_rows(b) == _committed(b)
        for rs in out:
            counts.add(sum(e.from_draft for e in rs.tokens))
    _watch(gen, check)
    assert TB._run(gen, prompts, 40) == plain
    assert {0, k} <= counts and counts & set(range(1, k)), counts


def test_a_step_that_raises_leaves_no_chained_row(monkeypatch):
    """A verify that raises after the drafts, and a draft that raises
    part-way: the head's cache still holds the committed positions only."""
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = TB._tiny(8)
    chain = _chain(head, 3)
    gen = _gen(model, chain)
    gen.insert(prompts, max_tokens=[30] * 3)
    while len(gen._batch) < 3:
        gen.next()
    b = gen._batch
    trunk, real_draft = b.model, chain.draft

    def failing(ids, **kw):
        if ids.shape[1] > 1:
            raise RuntimeError("the verify failed")
        return trunk(ids, **kw)
    b.model = failing
    before = _committed(b)
    with pytest.raises(RuntimeError, match="verify"):
        b.step()
    assert _head_rows(b) == before == _committed(b)

    b.model = trunk

    def half(carried, cache, pick, n=None):
        def pick2(k, rows):
            if k == 2:
                raise RuntimeError("the draft failed")
            return pick(k, rows)
        return real_draft(carried, cache, pick2, n)
    chain.draft = half
    with pytest.raises(RuntimeError, match="draft"):
        b.step()
    assert _head_rows(b) == before
    chain.draft = real_draft
    b.step()
    assert _head_rows(b) == _committed(b)
    gen.close()


def test_block_size_one_is_the_one_token_head_and_five_is_refused(
        monkeypatch):
    from knurlogic.engine.mtp import registry
    from knurlogic.engine.mtp.batch_loop import MTPBatch
    from knurlogic.engine.mtp.block_loop import chain_size
    from knurlogic.engine.mtp.head_base import ChainHead
    from knurlogic.tuning.knobs import MTP_CHAIN_MAX as CHAIN_MAX
    model, head, _ = TB._tiny(512)
    monkeypatch.delenv("KNURLOGIC_MTP_CHAIN", raising=False)
    assert chain_size() == 1 and registry.chained(head) is head
    assert type(_gen(model, registry.chained(head))._batch) is MTPBatch
    monkeypatch.setenv("KNURLOGIC_MTP_CHAIN", "3")
    assert isinstance(registry.chained(head), ChainHead)
    assert registry.chained(head).block_size == 3
    for bad in (str(CHAIN_MAX + 1), "0", "two"):
        monkeypatch.setenv("KNURLOGIC_MTP_CHAIN", bad)
        with pytest.raises(ValueError, match="KNURLOGIC_MTP_CHAIN"):
            chain_size()
    with pytest.raises(ValueError, match="KNURLOGIC_MTP_CHAIN"):
        registry.chained(head, CHAIN_MAX + 1)


def test_a_head_that_cannot_chain_warns(caplog):
    from knurlogic.engine.mtp import registry
    other = object()
    with caplog.at_level("WARNING", logger=registry.logger.name):
        assert registry.chained(other, 3) is other
    assert any(r.levelname == "WARNING" and "does not chain" in r.message
               for r in caplog.records)


def test_a_chained_head_keys_saved_entries_as_its_inner_head(monkeypatch):
    from knurlogic.engine.mtp import binding, registry
    from knurlogic.engine.prompt_cache import disk
    _, head, _ = TB._tiny(512)
    monkeypatch.setitem(binding.DRAFT, "on", True)
    monkeypatch.setitem(binding.DRAFT, "head", head)
    plain = disk.draft_of()
    monkeypatch.setitem(binding.DRAFT, "head", registry.chained(head, 3))
    assert disk.draft_of() == plain


#: the one-token loop on the base branch (before chaining), drafting every
#: step on test_batch_drafting's three rows to 60 tokens: vocab ->
#: (steps, accepted, committed drafts, decode forwards, 2-wide forwards)
ONE_TOKEN = {512: (180, 0, 0, 65, 62), 8: (177, 36, 3, 64, 61)}


@pytest.mark.parametrize("vocab", sorted(ONE_TOKEN))
def test_block_size_one_takes_the_one_token_loops_steps(vocab, monkeypatch):
    """Not only the tokens: the same drafting steps, verdicts and trunk
    forwards as the one-token loop before chaining existed."""
    from mlx_lm.generate import BatchGenerator

    from knurlogic.engine.mtp import registry
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    monkeypatch.delenv("KNURLOGIC_MTP_CHAIN", raising=False)
    model, head, prompts = TB._tiny(vocab)
    plain = TB._run(BatchGenerator(model, prefill_step_size=16), prompts, 60)
    stats: dict = {}
    gen = _gen(model, registry.chained(head), stats)
    trunk, widths = gen._batch.model, []

    def counted(ids, **kw):
        widths.append(int(ids.shape[1]))
        return trunk(ids, **kw)
    gen._batch.model = counted
    assert TB._run(gen, prompts, 60) == plain
    assert (stats["steps"], stats["accepted"], stats["committed_drafts"],
            len(widths), widths.count(2)) == ONE_TOKEN[vocab]


@pytest.mark.parametrize("k", [2, 3])
def test_chained_drafts_are_committed_not_only_drafted(k, monkeypatch):
    """At vocab 8 the random head's chain is right often enough that steps
    commit more than one drafted token: the chain runs, not only its
    first draft."""
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    model, head, prompts = TB._tiny(8)
    stats: dict = {}
    gen = _gen(model, _chain(head, k), stats)
    most = []
    _watch(gen, lambda b, out: most.extend(
        sum(e.from_draft for e in rs.tokens) for rs in out))
    TB._run(gen, prompts[:1], 60)
    assert max(most) >= 2
    assert stats["committed_drafts"] > 0


def test_greedy_verdicts_in_one_argmax_match_the_per_position_loop():
    """BlockBatch._block_verdicts' greedy path (one argmax over every
    position) reads back the same verdicts and tokens as its per-position
    loop, ties included; a no-op processor forces the loop."""
    from types import SimpleNamespace

    from knurlogic.engine.mtp.batch_loop import RowParams
    from knurlogic.engine.mtp.block_loop import BlockBatch
    mx.random.seed(3)
    B, K, V = 3, 2, 16
    lg = mx.random.randint(0, 4, (B, K + 1, V)).astype(mx.float32)
    d = mx.argmax(lg[:, :K], axis=-1).astype(mx.int32)
    d = mx.where(mx.array([[True, True], [False, True], [True, False]]),
                 d, (d + 1) % V)
    live = [True, True, False]

    def verdicts(procs):
        rows = [RowParams(max_tokens=9, dist=None, processors=list(procs),
                          eos=set()) for _ in range(B)]
        fake = SimpleNamespace(params=rows, emitted=[[1, 2]] * B,
                               t1=mx.zeros((B,), mx.int32))
        oks, tt, lazy = BlockBatch._block_verdicts(fake, B, live, d, None,
                                                   lg, True)
        mx.eval(*lazy)
        return BlockBatch._verdict_values(oks, tt)

    one = verdicts([])
    loop = verdicts([lambda hist, row: row])
    assert isinstance(one[0][0][0], bool) and isinstance(one[1][0][0], int)
    for i in range(B):
        # the loop stops a row that does not draft at its first token
        n = len(loop[1][i])
        assert one[1][i][:n] == loop[1][i]
        if live[i]:
            assert one[0][i] == loop[0][i][:K]
