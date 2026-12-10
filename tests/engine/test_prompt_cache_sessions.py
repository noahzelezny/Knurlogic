"""Session-owned prompt-cache entries (docs/design/prompt-cache-disk.md,
"Sessions"): ownership in the side map, drop, pins the sweep spares, the
incremental save, the on-demand read-back, a follower's journal ops. Tiny
fake caches only."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
mx = pytest.importorskip("mlx.core")

from test_scheduler import Tok, _collect, _job

from knurlogic.engine.prompt_cache import disk as D
from knurlogic.engine.prompt_cache import location as LOC
from knurlogic.engine.prompt_cache.memory import PromptCache


def _key(**kw):
    return D.identity("/nonexistent/tiny", **kw)


def _kv(n=8):
    from mlx_lm.models.cache import KVCache
    c = KVCache()
    k = mx.random.normal((1, 2, n, 32))
    c.update_and_fetch(k, k)
    return [c]


def _own(s, role="main", run="r1"):
    return {"session": s, "role": role, "run": run}


def _pc(size=10):
    """s1 owns two entries, s2 one, one is anonymous."""
    pc = PromptCache(size)
    pc.insert("m", [1, 2, 3, 4, 5, 6, 7, 8], _kv(), "user", owner=_own("s1"))
    pc.insert("m", [9, 2, 3, 4, 5, 6, 7, 8], _kv(), "user", owner=_own("s1"))
    pc.insert("m", [10, 2, 3, 4, 5, 6, 7, 8], _kv(), "user",
              owner=_own("s2"))
    pc.insert("m", [11, 2, 3, 4, 5, 6, 7, 8], _kv(), "user")
    return pc


# --- ownership -----------------------------------------------------------------

def test_an_entry_records_its_owner_and_anonymous_owns_nothing():
    pc = _pc()
    assert pc.owners[(1, 2, 3, 4, 5, 6, 7, 8)]["session"] == "s1"
    assert pc.owners[(1, 2, 3, 4, 5, 6, 7, 8)]["role"] == "main"
    assert (11, 2, 3, 4, 5, 6, 7, 8) not in pc.owners
    assert len(pc.of_session("s1")) == 2 and len(pc.of_session("s2")) == 1


def test_the_side_map_is_pruned_once_the_lru_evicted_silently():
    pc = _pc(size=2)        # mlx-lm evicted the two oldest on insert
    assert len(pc.lru) == 2
    pc.live()
    assert set(pc.owners) == {(10, 2, 3, 4, 5, 6, 7, 8)}


# --- drop ----------------------------------------------------------------------

def test_drop_takes_a_session_out_of_memory_and_off_disk(tmp_path):
    pc = _pc()
    D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners)
    # another model's directory holds one of s1's too
    D.save(pc.lru, _key(kv_bits=8), base=tmp_path, owners=pc.owners)
    assert len(D._all_files(tmp_path)) == 6     # 3 sessioned x 2 keys
    nbytes = pc.lru.nbytes
    assert pc.drop("s1") == 2
    assert len(pc.lru) == 2 and pc.of_session("s1") == []
    assert pc.lru.nbytes < nbytes
    assert D.drop_files("s1", tmp_path) == 4
    left = [D.file_meta(f)["owner"]["session"]
            for f, _, _ in D._all_files(tmp_path)]
    assert left == ["s2", "s2"]


def test_remove_entry_keeps_mlx_lm_s_books():
    pc = _pc()
    before = pc.lru.nbytes
    one = pc.lru._trie.get("m", [9, 2, 3, 4, 5, 6, 7, 8]).nbytes
    assert D.remove_entry(pc.lru, "m", (9, 2, 3, 4, 5, 6, 7, 8))
    assert pc.lru.nbytes == before - one and len(pc.lru) == 3
    assert not D.remove_entry(pc.lru, "m", (9, 2, 3, 4, 5, 6, 7, 8))
    cache, _rest = pc.fetch("m", [9, 2, 3, 4, 5])
    assert cache is None


# --- the save -------------------------------------------------------------------

def test_only_sessions_are_saved_and_files_carry_the_owner(tmp_path):
    pc = _pc()
    got = D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners,
                 model="tiny")
    assert got["saved"] == 3 and got["entries"] == 3
    heads = [D.file_meta(f) for f, _, _ in D._all_files(tmp_path)]
    assert {h["owner"]["session"] for h in heads} == {"s1", "s2"}
    assert all(h["saved_at"] and h["model"] == "tiny" and
               h["pinned"] is False for h in heads)
    assert all(m["file"] for m in pc.owners.values())


def test_the_incremental_save_writes_only_what_is_new(tmp_path):
    pc = _pc()
    D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners, only_new=True)
    d = tmp_path / D.key_id(_key())
    first = {e[3].name for e in D.entries(d)}
    mtimes = {f: f.stat().st_mtime_ns for _, _, _, f in D.entries(d)}
    again = D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners,
                   only_new=True)
    assert again["saved"] == 0 and again["kept"] == 3
    pc.insert("m", [12, 2, 3, 4, 5, 6, 7, 8], _kv(), "user",
              owner=_own("s2"))
    third = D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners,
                   only_new=True)
    assert third["saved"] == 1
    es = D.entries(d)
    # nothing renamed or rewritten; the new one in a later save
    assert first <= {e[3].name for e in es}
    assert all(f.stat().st_mtime_ns == t for f, t in mtimes.items())
    assert es[-1][0] == max(e[0] for e in es) > es[0][0]
    # restore order: oldest save first, the new entry last
    from mlx_lm.models.cache import LRUPromptCache
    lru = LRUPromptCache(max_size=10)
    back = D.restore(lru, "m", _key(), base=tmp_path)
    assert list(back)[-1] == (12, 2, 3, 4, 5, 6, 7, 8)


def test_break_even_skips_an_entry_quicker_to_recompute(tmp_path):
    """Recompute (tokens / prefill rate) under read-back (bytes /
    READ_BPS): not written, counted not_worth. No rate yet: written."""
    pc = _pc()
    e = pc.lru._trie.get("m", [1, 2, 3, 4, 5, 6, 7, 8])
    read_s = e.nbytes / D.READ_BPS
    fast = 8 / read_s * 10          # recompute 10x quicker than the read
    slow = 8 / read_s / 10
    assert D.not_worth(8, e.nbytes, fast)
    assert not D.not_worth(8, e.nbytes, slow)
    assert not D.not_worth(8, e.nbytes, None)
    got = D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners,
                 prefill_tps=fast)
    assert got["not_worth"] == 3 and got["saved"] == 0
    assert D._all_files(tmp_path) == []
    got = D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners,
                 prefill_tps=slow)
    assert got["not_worth"] == 0 and got["saved"] == 3


def test_select_saves_only_the_named_entries(tmp_path):
    pc = _pc()
    got = D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners,
                 only_new=True, select={(9, 2, 3, 4, 5, 6, 7, 8)})
    assert got["saved"] == 1 and got["entries"] == 1


def test_a_reinserted_entry_is_written_again_and_its_old_file_goes(tmp_path):
    pc = _pc()
    D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners, only_new=True)
    pc.insert("m", [10, 2, 3, 4, 5, 6, 7, 8], _kv(), "user",
              owner=_own("s3"))           # another session made it now
    got = D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners,
                 only_new=True)
    assert got["saved"] == 1
    owners = [D.file_meta(f)["owner"]["session"]
              for f, _, _ in D._all_files(tmp_path)]
    assert sorted(owners) == ["s1", "s1", "s3"]


def test_restore_puts_the_owners_back(tmp_path):
    pc = _pc()
    D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners)
    D.set_pin("s2", True, tmp_path)
    fresh = PromptCache(10)
    back = D.restore(fresh.lru, "m", _key(), base=tmp_path)
    D.adopt(fresh.owners, fresh.pinned, back, base=tmp_path)
    assert {m["session"] for m in fresh.owners.values()} == {"s1", "s2"}
    assert fresh.pinned == {"s2"}
    assert all(m["file"] for m in fresh.owners.values())


# --- pins and the sweep ----------------------------------------------------------

def test_the_sweep_spares_pinned_files_from_ttl_and_budget(tmp_path,
                                                          monkeypatch):
    pc = _pc()
    D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners)
    D.set_pin("s1", True, tmp_path)
    assert D.pins(tmp_path) == {"s1": True}
    monkeypatch.setenv(D.ENV_TTL, "1")
    out = D.sweep(tmp_path, now=time.time() + 7200)
    assert out["ttl"] == 1 and out["pinned"] == 2
    assert {D.file_meta(f)["owner"]["session"]
            for f, _, _ in D._all_files(tmp_path)} == {"s1"}
    # the budget counts unpinned files only: a zero budget keeps them
    monkeypatch.setenv(D.ENV_TTL, "24")
    monkeypatch.setenv(D.ENV_GB, "0")
    assert D.sweep(tmp_path)["budget"] == 0
    assert len(D._all_files(tmp_path)) == 2
    # unpinned, they are swept like any other
    D.set_pin("s1", False, tmp_path)
    assert D.sweep(tmp_path)["budget"] == 2


def test_a_drop_forgets_the_pin(tmp_path):
    D.set_pin("s1", True, tmp_path)
    D.set_pin("s2", True, tmp_path)
    D.drop_files("s1", tmp_path)
    assert D.pins(tmp_path) == {"s2": True}


def test_a_pin_is_sticky_for_the_sessions_later_entries():
    pc = PromptCache(10)
    pc.set_pinned("s1", True)
    pc.insert("m", [1, 2, 3], _kv(3), "user", owner=_own("s1"))
    assert pc.owners[(1, 2, 3)]["pinned"] is True
    pc.set_pinned("s1", False)
    assert pc.owners[(1, 2, 3)]["pinned"] is False


# --- the read-back index ----------------------------------------------------------

def test_the_index_holds_each_files_tokens_without_reading_arrays(tmp_path):
    pc = _pc()
    D.save(pc.lru, _key(), base=tmp_path, owners=pc.owners)
    idx = D.index(tmp_path / D.key_id(_key()))
    assert set(idx) == {(1, 2, 3, 4, 5, 6, 7, 8), (9, 2, 3, 4, 5, 6, 7, 8),
                        (10, 2, 3, 4, 5, 6, 7, 8)}
    assert idx[(10, 2, 3, 4, 5, 6, 7, 8)]["owner"]["session"] == "s2"
    f = idx[(1, 2, 3, 4, 5, 6, 7, 8)]["file"]
    assert D.tokens_of(f) == [1, 2, 3, 4, 5, 6, 7, 8]


# --- a ring's followers ------------------------------------------------------------

class _Journal:
    def __init__(self):
        self.ops = []

    def add(self, op, **kw):
        self.ops.append(dict(op=op, **kw))


def test_rank_0_journals_owner_drop_and_pin_and_a_follower_applies_them(
        tmp_path, monkeypatch):
    """Rank 0's JournalPromptCache records each change; a follower stub
    applies the ops (prompt_cache/ring.apply_cache_op) to its own cache and its own
    files, and ends with the same side map."""
    from knurlogic.engine.prompt_cache.ring import (
        JournalPromptCache,
        apply_cache_op,
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    j = _Journal()
    r0 = JournalPromptCache(PromptCache(10), j)
    follower = PromptCache(10)
    saves = []
    last = {}
    for uid, (toks, s) in enumerate([([1, 2, 3, 4], "s1"),
                                     ([5, 2, 3, 4], "s2")]):
        c = _kv(4)
        r0.insert("m", toks, c, "assistant", origin=("finished", uid),
                  owner=_own(s))
        last[("finished", uid)] = (toks, _kv(4))
    r0.set_pinned("s2", True)
    D.save(follower.lru, _key(), owners=follower.owners)   # nothing yet
    for op in j.ops:
        assert apply_cache_op(op, follower, "m", last,
                              lambda only_new=False, select=None:
                              saves.append((only_new, select)))
    assert follower.owners.keys() == r0.owners.keys()
    assert follower.pinned == {"s2"} and D.pins() == {"s2": True}
    # the follower's own file of s1, then a drop op removes it too
    D.save(follower.lru, _key(), owners=follower.owners)
    j.ops.clear()
    assert r0.drop("s1") == 1
    assert [o["op"] for o in j.ops] == ["drop"]
    for op in [*j.ops, {"op": "save_cache", "session": "s2"}, {"op": "save_cache"}]:
        apply_cache_op(op, follower, "m", last,
                       lambda only_new=False, select=None:
                       saves.append((only_new, select)))
    assert follower.of_session("s1") == [] and len(follower.lru) == 1
    assert [D.file_meta(f)["owner"]["session"]
            for f, _, _ in D._all_files(LOC.fallback())] == ["s2"]
    assert saves == [(True, {(5, 2, 3, 4)}), (False, None)]
    assert not apply_cache_op({"op": "set"}, follower, "m", last, None)


def test_a_step_served_whole_from_its_own_checkpoint_keeps_it():
    """A request re-sent after a park is served whole from its restored
    conversation checkpoint and makes none of its own: the checkpoint is
    restamped to that step, so the step's keep-latest answer does not
    delete it, and the next turn continues from it rather than from the
    system prompt."""
    from mlx_lm.models.cache import ArraysCache

    def state():                  # a hybrid's recurrent state: not trimmable
        c = ArraysCache(1)
        c[0] = mx.zeros((1, 4))
        return [c]
    pc = PromptCache(10)
    pc.insert("m", [1, 2, 3], state(), "user", owner=_own("w"))  # restored
    worker = dict(_own("w"), step=69, latest=True)
    assert pc.take_over([1, 2, 3], worker)
    assert not pc.take_over([1, 2, 3], worker)              # already this step's
    pc.insert("m", [1, 2, 3, 4, 5], state(), "assistant", owner=worker)
    assert {tuple(t) for _, t in pc.of_session("w")} == {(1, 2, 3), (1, 2, 3, 4, 5)}


def test_a_fork_and_the_step_beside_it_keep_each_others_checkpoints():
    """Keep-latest steps of one session that ran at the same time (a fork
    asked mid-step, the next step during the fork) each continue their own
    line: whichever finishes last leaves the other's conversation
    checkpoint. Chuck's PM re-read 146k tokens from the system prompt
    twice (DeepSeek-V4, 2026-12-09); a step that ran alone still
    replaces every earlier one."""
    pc = PromptCache(10)
    pm = _own("pm")
    pc.insert("m", [1, 2, 3, 4], _kv(4), "user",
              owner=dict(pm, step=53, latest=True))           # step 128
    # the fork, asked while step 128 runs, then the next step (129)
    # asked while the fork runs
    pc.insert("m", [1, 2, 3, 4, 9, 9], _kv(6), "user",
              owner=dict(pm, step=57, latest=True, overlap=[53, 58]))
    assert (1, 2, 3, 4) in pc.owners
    pc.insert("m", [1, 2, 3, 4, 5, 6], _kv(6), "user",
              owner=dict(pm, step=58, latest=True, overlap=[57]))
    pc.insert("m", [1, 2, 3, 4, 9, 9, 8], _kv(7), "assistant",
              owner=dict(pm, step=57, latest=True, overlap=[53, 58]))
    assert (1, 2, 3, 4, 5, 6) in pc.owners          # 129's, kept by the fork
    # step 130 ran alone: only its own entries are left
    pc.insert("m", [1, 2, 3, 4, 5, 6, 7], _kv(7), "assistant",
              owner=dict(pm, step=60, latest=True))
    assert list(pc.owners) == [(1, 2, 3, 4, 5, 6, 7)]


def test_a_sessions_newest_checkpoint_is_evicted_last(caplog):
    """mlx-lm evicts the oldest "user" entry whenever those outnumber the
    "assistant" ones: another agent's checkpoint was enough to take a
    keep-latest session's own (the one an untrimmable model resumes from)
    while its superseded full entry stayed. Now the full entry goes, the
    newest checkpoints of both sessions stay, and the eviction is logged."""
    import logging

    from mlx_lm.models.cache import ArraysCache

    def _kv(n):                   # untrimmable: no prefix dropped on insert
        c = ArraysCache(1)
        c[0] = mx.zeros((1, n))
        return [c]
    pc = PromptCache(10)
    pc.insert("m", [1, 2], _kv(2), "system", owner={"shared": True})
    pc.insert("m", [1, 2, 3, 4], _kv(4), "user",
              owner=dict(_own("pm"), step=53, latest=True))
    pc.insert("m", [1, 2, 3, 4, 9, 9, 8], _kv(7), "assistant",
              owner=dict(_own("pm"), step=53, latest=True))
    pc.insert("m", [1, 2, 7, 7], _kv(4), "user",
              owner=dict(_own("rv"), step=54, latest=True))
    with caplog.at_level(logging.INFO, "knurlogic.engine.prompt_cache"):
        pc.trim_to(pc.nbytes - 1)
    assert {(1, 2, 3, 4), (1, 2, 7, 7), (1, 2)} == \
        {tuple(t) for _, t, _, _ in pc.live()}
    assert "evicted a 7-token assistant entry (session pm)" in caplog.text
    # two lines of one session (a side question beside the step) keep
    # both checkpoints; the shared system one outlasts a plain entry
    pc.insert("m", [1, 2, 3, 4, 5], _kv(5), "user",
              owner=dict(_own("pm"), step=57, latest=True, overlap=[53]))
    pc.insert("m", [1, 2, 8], _kv(3), "assistant")
    pc.insert("m", [1, 2, 8, 8], _kv(4), "assistant")
    pc.trim_to(pc.nbytes - 1)
    assert {(1, 2, 3, 4), (1, 2, 3, 4, 5), (1, 2, 7, 7), (1, 2),
            (1, 2, 8, 8)} == {tuple(t) for _, t, _, _ in pc.live()}
    # all that is left is protected: mlx-lm's own order, still logged
    pc.trim_to(0)
    assert len(pc.lru) == 0


def test_rows_of_one_session_running_together_record_each_other():
    from knurlogic.engine.runtime import scheduler as SC
    s = object.__new__(SC.Scheduler)
    jobs = {u: SC.Job(request=None, args=None, session=n, keep=k)
            for u, n, k in [(53, "pm", "latest"), (54, "rv", "latest"),
                            (55, "pm", "")]}
    s._rows = {u: SC._Row(j, None, []) for u, j in jobs.items()}
    fork = SC.Job(request=None, args=None, session="pm", keep="latest")
    s._overlap(fork, 57)
    assert fork.overlap == {53} and jobs[53].overlap == {57}
    assert not jobs[54].overlap and not jobs[55].overlap
    from knurlogic.engine.prompt_cache.memory import entry_owner
    assert entry_owner(fork, 57, "user")["overlap"] == [53]
    assert "overlap" not in entry_owner(jobs[54], 54, "user")


def test_a_take_over_moves_only_a_keep_latest_entry_and_rides_the_journal():
    """A fork takes a keep-latest worker's entry, never a plain session's
    (it may resume from any of its steps); the follower's side map moves
    the same way, from the journaled op."""
    from knurlogic.engine.prompt_cache.ring import (
        JournalPromptCache,
        apply_cache_op,
    )
    j = _Journal()
    r0 = JournalPromptCache(PromptCache(10), j)
    follower = PromptCache(10)
    worker = dict(_own("w"), step=1, latest=True)
    for cache in (r0, follower):
        cache.insert("m", [1, 2, 3], _kv(3), "user",
                     **({"origin": ("checkpoint", 0)} if cache is r0 else {}),
                     owner=worker)
        cache.insert("m", [4, 5, 6], _kv(3), "user",
                     **({"origin": ("checkpoint", 1)} if cache is r0 else {}),
                     owner=_own("plain"))
    j.ops.clear()
    assert r0.take_over([1, 2, 3], _own("w.A"))
    assert not r0.take_over([4, 5, 6], _own("w.A"))       # not keep-latest
    assert not r0.take_over([1, 2, 3], _own("w.A"))       # already its
    assert r0.owners[(1, 2, 3)]["session"] == "w.A"
    assert r0.owners[(1, 2, 3)]["file"] is None           # saved anew
    assert [o["op"] for o in j.ops] == ["take_over"]
    assert apply_cache_op(j.ops[0], follower, "m", {}, None)
    assert follower.owners[(1, 2, 3)]["session"] == "w.A"
    assert follower.owners[(4, 5, 6)]["session"] == "plain"


# --- through the scheduler ---------------------------------------------------------

class Host:
    state = "empty"
    error = ""
    kv_bits = None
    rounding = None

    def __init__(self, model, tok):
        self._m, self._t = model, tok
        self.model = self.tokenizer = self.model_key = None
        self.path = None
        self.after_bind = None
        self.cache_layout = None

    def expect(self, path):
        pass

    def load(self, path, executes_artifact_code=False):
        self.path, self.model, self.tokenizer = path, self._m, self._t
        self.model_key = (path, None, None)
        if self.after_bind is not None:
            self.after_bind()
        self.state = "ready"

    def unload(self):
        self.model = self.tokenizer = self.model_key = None
        self.state = "empty"


@pytest.fixture(scope="module")
def sched():
    from test_batch_drafting import _tiny

    from knurlogic.engine.runtime.scheduler import Scheduler
    model, _head, prompts = _tiny(512)
    s = Scheduler(Host(model, Tok(prompts)), prefill_step_size=16).start()
    s.prompts = prompts
    yield s


def test_an_entry_on_disk_is_read_back_on_demand(sched):
    """A session's entries saved, then freed from memory: its next request
    reads the longest on-disk prefix back first, and usage says disk."""
    s = sched
    s.load("/nonexistent/tiny-rb").done.wait(60)
    p = s.prompts[2]
    _collect(s.submit(_job(p, max_tokens=4, session="a1")))
    _collect(s.submit(_job(s.prompts[0], max_tokens=3)))      # anonymous
    cmd = s.save_prompt_cache()
    assert cmd.done.wait(60) and not cmd.error
    assert cmd.result["entries"] >= 1 and cmd.result["saved"] >= 1
    assert all(m["session"] == "a1" for m in s.cache.owners.values())
    # out of memory, on disk: the index has it
    for m, t in s.cache.of_session("a1"):
        s.cache.remove(m, t)
    assert s._disk_index
    _, warm = _collect(s.submit(_job([*p, 5, 6, 7], max_tokens=4,
                                     session="a1")))
    c = warm["knurlogic"]["cache"]
    assert c["used"] >= len(p) - 1 and c["disk"]["tokens"] == c["used"]
    assert c["disk"]["read_ms"] > 0


def test_drop_pin_and_list_commands(sched):
    s = sched
    s.load("/nonexistent/tiny-cmd").done.wait(60)
    _collect(s.submit(_job(s.prompts[1], max_tokens=3, session="b1",
                           pin=True)))
    assert "b1" in s.cache.pinned and D.pins().get("b1") is True
    ls = s.list_prompt_cache()
    assert ls.done.wait(60) and not ls.error
    mine = [e for e in ls.result["entries"] if e["session"] == "b1"]
    assert mine and all(e["pinned"] and e["in_memory"] for e in mine)
    assert ls.result["model"] == "tiny-cmd" and ls.result["key_id"]
    s.save_prompt_cache().done.wait(60)
    un = s.pin_prompt_cache("b1", False)
    assert un.done.wait(60) and un.result["pinned"] is False
    assert D.pins().get("b1") is False
    dr = s.drop_prompt_cache("b1")
    assert dr.done.wait(60) and not dr.error
    assert dr.result["memory"] >= 1 and dr.result["disk"] >= 1
    assert s.cache.of_session("b1") == [] and "b1" not in D.pins()


def test_a_sessions_save_writes_its_longest_entry_and_its_checkpoint(sched):
    """The longest (its own next turn continues there) and the
    conversation checkpoint (where its messages end: a fork of it
    continues there), nothing else of it and nothing of another's."""
    s = sched
    s.load("/nonexistent/tiny-ss").done.wait(60)
    s._prefill_tps = None           # no break-even skip here
    _collect(s.submit(_chat(list(s.prompts[0][:20]), list(s.prompts[1]),
                            max_tokens=3, session="d1")))
    _collect(s.submit(_job(s.prompts[0], max_tokens=3, session="d2")))
    want = s.cache.to_save("d1")
    kinds = {e.cache_type for _, t, e, m in s.cache.live()
             if tuple(t) in want}
    assert len(want) == 2 and kinds == {"user", "assistant"}
    cmd = s.save_prompt_cache("d1")
    assert cmd.done.wait(60) and not cmd.error
    assert cmd.result["saved"] == 2 and cmd.result["entries"] == 2
    on = [r for r in D.list_disk() if r["model"] == "tiny-ss"]
    assert {r["session"] for r in on} == {"d1"}
    assert {r["tokens"] for r in on} == {len(t) for t in want}
    again = s.save_prompt_cache("d1")
    assert again.done.wait(60) and again.result["saved"] == 0
    assert again.result["kept"] == 2
    none = s.save_prompt_cache("nobody")
    assert none.done.wait(60) and none.result["entries"] == 0


def test_a_pin_never_moves_a_session_out_of_memory(sched):
    """Pin means never deleted automatically, nothing else: when a session
    leaves memory is the client's call (POST .../park), never a clock's."""
    s = sched
    s.load("/nonexistent/tiny-pin-stays").done.wait(60)
    s._prefill_tps = None
    _collect(s.submit(_job(s.prompts[1], max_tokens=3, session="c1",
                           pin=True)))
    assert "c1" in s.cache.pinned
    for _ in range(5):
        s._wake.set()
        time.sleep(0.05)
    assert s.cache.of_session("c1")


def _chat(system, user, **kw):
    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime.scheduler import Job
    say = lambda ids: " ".join(str(i) for i in ids)
    return Job(P.ChatRequest(messages=[
        {"role": "system", "content": say(system)},
        {"role": "user", "content": say(user)}]), P.PromptArgs(), **kw)


def test_keep_latest_replaces_the_sessions_earlier_steps(sched):
    """X-Cache-Keep: latest (a worker that only appends reuses only its
    latest step is ever reused): each step's entries replace the
    session's earlier ones in memory and on disk; the system prompt's
    checkpoint is nobody's, one copy every session shares."""
    s = sched
    s.load("/nonexistent/tiny-latest").done.wait(60)
    s._prefill_tps = None
    sys_p = list(s.prompts[0][:20])
    a = list(s.prompts[1])
    b = a + list(s.prompts[2])                  # the worker appended
    _collect(s.submit(_chat(sys_p, a, max_tokens=3, session="k1",
                            keep="latest")))
    first = {tuple(t) for _, t in s.cache.of_session("k1")}
    assert first
    cmd = s.save_prompt_cache()                 # the first step on disk
    assert cmd.done.wait(60) and cmd.result["saved"] == len(first) + 1  # + shared
    assert {f["session"] for f in D.list_disk()
            if f["model"] == "tiny-latest"} == {"k1", None}    # None: shared
    _collect(s.submit(_chat(sys_p, b, max_tokens=3, session="k1",
                            keep="latest")))
    now = {tuple(t) for _, t in s.cache.of_session("k1")}
    assert now and not (now & first)            # replaced, not stacked
    assert len(now) <= 2                        # its checkpoint + answer
    assert not [f for f in D.list_disk() if f["session"] == "k1"]
    shared = [t for _, t, _, m in s.cache.live()
              if m is None and list(t) == sys_p]
    assert len(shared) == 1                     # the system prompt's, unowned
    # a session that does not ask keeps every step, as before
    _collect(s.submit(_chat(sys_p, a, max_tokens=3, session="k2")))
    _collect(s.submit(_chat(sys_p, b, max_tokens=3, session="k2")))
    assert len(s.cache.of_session("k2")) > 2


def test_keep_none_leaves_only_the_shared_system_checkpoint(sched):
    """X-Cache-Keep: none (a batch of one-off prompts): a finished request
    stores nothing -- not its answer, not its user turn -- but its system
    prompt's checkpoint, which the next prompt of the batch reuses."""
    s = sched
    s.load("/nonexistent/tiny-none").done.wait(60)
    s._prefill_tps = None
    sys_p = list(s.prompts[0][:20])
    for user in (s.prompts[1], s.prompts[2]):
        _collect(s.submit(_chat(sys_p, list(user), max_tokens=3,
                                keep="none")))
    kept = [list(t) for _, t, _, _ in s.cache.live()]
    assert kept == [sys_p]
    # the same prompts without it keep their turns and answers, as before
    for user in (s.prompts[1], s.prompts[2]):
        _collect(s.submit(_chat(sys_p, list(user), max_tokens=3)))
    assert len(s.cache.live()) > 1


def _turns(*users, system=(), answered=False, **kw):
    """A Job whose messages are a system prompt, then one user message per
    `users` (lists of token ids, as text) -- or, `answered`, user and
    assistant turns alternating (an agent's history, ending on a user
    turn)."""
    from knurlogic.engine.runtime import prompt as P
    from knurlogic.engine.runtime.scheduler import Job
    say = lambda ids: " ".join(str(i) for i in ids)
    msgs = [{"role": "system", "content": say(system)}] + [
        {"role": "assistant" if answered and i % 2 else "user",
         "content": say(u)} for i, u in enumerate(users)]
    return Job(P.ChatRequest(messages=msgs), P.PromptArgs(), **kw)


def test_a_fork_keeps_the_workers_checkpoint_it_was_served_from(sched):
    """A worker (keep-latest) reads; a fork warms its exact messages under
    its own session -- served entirely from the worker's conversation
    checkpoint, so it makes none of its own. It takes that checkpoint
    over: the worker's next step no longer deletes it, the fork's save
    writes it, and a reviewer sending those messages plus one more is
    served it, in memory and after a reload from disk. Before: cached only
    the system prompt (3643 of 5310 tokens on Qwen3.6-35B). Every request
    sends keep-latest, as a harness does: the fork's own answer replaced
    the checkpoint it had just taken (the take-over had no step)."""
    class HeaderTok(Tok):
        """A real template's shape: the reply's header after the messages
        (where the conversation checkpoint ends: before it)."""
        def apply_chat_template(self, messages, add_generation_prompt=True,
                                tokenize=True, **kw):
            out = super().apply_chat_template(messages, tokenize=tokenize)
            return [*out, 5, 6] if add_generation_prompt else out

    s = sched
    plain, s.host._t = s.host._t, HeaderTok(s.prompts)
    try:
        _fork_keeps_its_checkpoint(s)
    finally:
        s.host._t = plain


def _fork_keeps_its_checkpoint(s):
    s.load("/nonexistent/tiny-fork").done.wait(60)
    s._prefill_tps = None
    sys_p = list(s.prompts[0][:20])
    a, more, review = list(s.prompts[1]), list(s.prompts[2]), [7, 8, 9]
    _collect(s.submit(_turns(a, system=sys_p, max_tokens=3, session="w",
                             keep="latest")))
    _, _warm = _collect(s.submit(_turns(a, system=sys_p, max_tokens=1,
                                       session="w.A", pin=True,
                                       keep="latest")))
    ckpt = [tuple(t) for _, t, e, m in s.cache.live()
            if m is not None and m["session"] == "w.A"
            and e.cache_type == "user"]
    assert len(ckpt) == 1                       # taken over, not copied
    _collect(s.submit(_turns(a, more, system=sys_p, max_tokens=3,
                             session="w", keep="latest")))
    assert ckpt[0] in {tuple(t) for _, t in s.cache.of_session("w.A")}
    saved = s.save_prompt_cache("w.A")
    assert saved.done.wait(60) and not saved.error
    on = {r["tokens"] for r in D.list_disk()
          if r["model"] == "tiny-fork" and r["session"] == "w.A"}
    assert len(ckpt[0]) in on
    _, rev = _collect(s.submit(_turns(a, review, system=sys_p,
                                      max_tokens=2, session="w.review1",
                                      keep="latest")))
    assert rev["knurlogic"]["cache"]["used"] >= len(ckpt[0]) - 1
    s.unload().done.wait(60)
    s.load("/nonexistent/tiny-fork").done.wait(60)
    s.cache.trim_to(0)                          # nothing in memory: disk
    _, back = _collect(s.submit(_turns(a, review, system=sys_p,
                                       max_tokens=2, session="w.review2")))
    assert back["knurlogic"]["cache"]["disk"]["tokens"] >= len(ckpt[0]) - 1


def test_the_shared_system_checkpoint_is_saved_and_read_back(sched):
    """Nobody's, yet kept across a reload: nothing comes back at the load,
    and the first worker after it reads the system prompt and tools back
    from disk instead of prefilling them."""
    s = sched
    s.load("/nonexistent/tiny-shared").done.wait(60)
    s._prefill_tps = None
    sys_p = list(s.prompts[0][:20])
    _collect(s.submit(_chat(sys_p, list(s.prompts[1]), max_tokens=3,
                            session="w1", keep="latest")))
    assert tuple(sys_p) in s.cache.shared
    cmd = s.save_prompt_cache()
    assert cmd.done.wait(60) and not cmd.error
    on = [f for f in D.list_disk()
          if f["model"] == "tiny-shared" and f["tokens"] == len(sys_p)]
    assert len(on) == 1 and on[0]["session"] is None
    s.unload().done.wait(60)
    s.load("/nonexistent/tiny-shared").done.wait(60)
    assert not s._restored and not s.cache.live()   # a load restores nothing
    _, back = _collect(s.submit(_chat(sys_p, list(s.prompts[2]),
                                      max_tokens=2, session="w2",
                                      keep="latest")))
    assert back["knurlogic"]["cache"]["disk"]["tokens"] >= len(sys_p) - 1


def test_a_load_restores_nothing_and_a_restore_asks_for_one(sched):
    """Loading a model brings no saved entry back (Noah, 2026-10-22);
    POST /v1/prompt-cache/restore does, for one session: its longest
    entry, into memory, before its next request."""
    s = sched
    s.load("/nonexistent/tiny-restore").done.wait(60)
    s._prefill_tps = None
    p = list(s.prompts[2])
    _collect(s.submit(_job(p, max_tokens=4, session="r1")))
    assert s.save_prompt_cache().done.wait(60)
    s.unload().done.wait(60)
    s.load("/nonexistent/tiny-restore").done.wait(60)
    assert not s.cache.live()
    nobody = s.restore_prompt_cache("nobody")
    assert nobody.done.wait(60) and nobody.result["restored"] == 0
    cmd = s.restore_prompt_cache("r1")
    assert cmd.done.wait(60) and not cmd.error
    assert cmd.result["restored"] == 1 and cmd.result["tokens"] > len(p)
    # its answer's entry, back in memory (the tiny model is hybrid: the
    # entry continues p but cannot be cut back to serve p itself)
    assert [list(t[:len(p)]) for _m, t, _e, _o in s.cache.live()] == [p]


def test_a_session_parked_on_request_is_read_back(sched):
    """POST .../park (a coordinator session parked while its workers run): saved,
    out of memory, the registry says disk only, and the next request reads
    it back from disk."""
    s = sched
    s.load("/nonexistent/tiny-park-req").done.wait(60)
    s._prefill_tps = None
    p = s.prompts[2]
    _collect(s.submit(_job(p, max_tokens=4, session="pm")))
    _collect(s.submit(_job(s.prompts[0], max_tokens=3, session="w1")))
    cmd = s.park_prompt_cache("pm")
    assert cmd.done.wait(60) and not cmd.error, cmd.error
    r = cmd.result
    assert r["session"] == "pm" and r["freed"] >= 1 and r["in_memory"] == 0
    assert r["saved"] >= 1 and r["bytes"] > 0
    assert s.cache.of_session("pm") == [] and s.cache.of_session("w1")
    lst = s.list_prompt_cache()
    assert lst.done.wait(60)
    assert not [e for e in lst.result["entries"] if e["session"] == "pm"]
    on = [f for f in D.list_disk()
          if f["model"] == "tiny-park-req" and f["session"] == "pm"]
    assert on
    _, warm = _collect(s.submit(_job([*p, 5, 6, 7], max_tokens=4,
                                     session="pm")))
    assert warm["knurlogic"]["cache"]["disk"]["tokens"] >= len(p) - 1
    again = s.park_prompt_cache("nobody")
    assert again.done.wait(60) and again.result["freed"] == 0


def test_entries_no_session_owns_can_be_dropped(sched):
    """Evaluation batches leave session-less entries (calls with no
    session, shared system-prompt copies) that drop {"session"} cannot
    name: drop {"sessionless": true} clears them, memory and disk; with an
    age, only files unused that long."""
    s = sched
    s.load("/nonexistent/tiny-sessionless").done.wait(60)
    s._prefill_tps = None
    sys_p = list(s.prompts[0][:20])
    _collect(s.submit(_chat(sys_p, list(s.prompts[1]), max_tokens=3,
                            session="e1", keep="latest")))
    _collect(s.submit(_job(s.prompts[2], max_tokens=3)))        # nobody's
    assert s.save_prompt_cache().done.wait(60)
    mine = lambda: [f for f in D.list_disk()
                    if f["model"] == "tiny-sessionless"]
    assert any(f["session"] is None for f in mine())           # the shared
    young = s.drop_sessionless(older_than_s=3600)
    assert young.done.wait(60) and young.result["disk"] == 0
    cmd = s.drop_sessionless()
    assert cmd.done.wait(60) and not cmd.error
    assert cmd.result["memory"] >= 2 and cmd.result["disk"] >= 1
    assert not [f for f in mine() if f["session"] is None]
    assert [f for f in mine() if f["session"] == "e1"]          # untouched
    assert s.cache.of_session("e1") and not s.cache.shared


def test_a_follower_drops_the_same_files_by_name(tmp_path):
    """No half entries on a split model: rank 0's drop by age names the
    files it deleted, and each other rank deletes its own of those names
    -- nothing else, and nothing outside its key directory."""
    from knurlogic.engine.prompt_cache.ring import apply_cache_op
    d = tmp_path / "key"
    d.mkdir()
    a, b = d / "00000001-000000-aaa.safetensors", \
        d / "00000001-000001-bbb.safetensors"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    (tmp_path / "outside.safetensors").write_bytes(b"x")
    op = {"op": "drop_files", "names": [a.name, "../outside.safetensors"]}
    assert apply_cache_op(op, None, "m", {}, None, d)
    assert not a.exists() and b.exists()
    assert (tmp_path / "outside.safetensors").exists()


def test_a_rings_prompt_cache_has_what_the_scheduler_reads():
    """A split model's cache is the journaled wrapper: every attribute the
    scheduler reads on `self.cache` must be there (cache.shared was not,
    and a 397B over two Macs failed at its load's restore)."""
    import re
    from pathlib import Path

    from knurlogic.engine.prompt_cache.ring import JournalPromptCache
    from knurlogic.engine.runtime import memory_guard as MG
    from knurlogic.engine.runtime import scheduler as SC
    src = Path(SC.__file__).read_text() + Path(MG.__file__).read_text()
    used = set(re.findall(r"self\.cache\.(\w+)", src))
    # park is refused on a ring before it would reach .remove
    missing = {a for a in used - {"remove"}
               if not hasattr(JournalPromptCache, a)}
    assert not missing, missing


def test_every_journaled_cache_op_passes_the_plan_check():
    """A split model's plan is checked on every rank; the cache ops added
    for sessions were never in its schema, so the 397B over two Macs died
    on its first request that named a session (insert ... 'owner')."""
    import re
    from pathlib import Path

    from knurlogic.engine.prompt_cache import commands as CM
    from knurlogic.engine.prompt_cache import ring as cache_ring
    from knurlogic.engine.runtime import scheduler as SC
    from knurlogic.engine.split import plan as P
    from knurlogic.engine.split import ring as split_ring
    src = "".join(Path(m.__file__).read_text()
                  for m in (SC, split_ring, CM, cache_ring))
    added = set(re.findall(r'journal\.add\(\s*"(\w+)"', src))
    assert added and not added - set(P.OPS), added - set(P.OPS)
    ops = [{"op": "insert", "uid": 1, "event": "finished", "kind": "assistant",
            "owner": {"session": "pm", "role": None, "run": None,
                      "step": 1, "latest": True}},
           {"op": "insert", "uid": 2, "event": "checkpoint", "kind": "system"},
           {"op": "save_cache", "session": "pm"}, {"op": "save_cache"},
           {"op": "drop", "session": "pm"},
           {"op": "pin", "session": "pm", "pinned": True},
           {"op": "drop_sessionless"},
           {"op": "drop_files", "names": ["00000001-000000-abc.safetensors"]},
           {"op": "take_over", "tokens": [1, 2, 3],
            "owner": {"session": "w.A", "role": None, "run": None}}]
    assert P.decode(P.encode({"ops": ops}))["ops"] == ops
    for bad in ({"op": "insert", "uid": 1, "event": "finished",
                 "kind": "assistant", "who": 1},
                {"op": "drop", "session": ""},
                {"op": "pin", "session": "a", "pinned": "yes"},
                {"op": "take_over", "tokens": [1], "owner": {}}):
        with pytest.raises(P.PlanError):
            P.check({"ops": [bad]})


def test_a_sessions_prompt_that_parts_from_its_entries_says_where(sched):
    """A coordinator session missed its 29k cache on resumes (hit only the
    5.9k system copy): usage now says where the prompt left the session's entries."""
    s = sched
    s.load("/nonexistent/tiny-diverge").done.wait(60)
    p = list(s.prompts[2])
    _collect(s.submit(_job(p, max_tokens=3, session="dv")))
    _, again = _collect(s.submit(_job([*p, 5, 6], max_tokens=3,
                                      session="dv")))
    assert "diverged" not in again["knurlogic"]["cache"]     # it extends
    other = [*p[:4], 7, 7, 7, *p[7:]]
    _, miss = _collect(s.submit(_job(other, max_tokens=3, session="dv")))
    d = miss["knurlogic"]["cache"]["diverged"]
    assert d["at"] == 4 and d["entry_tokens"] >= len(p)


def test_a_follower_parks_and_reads_back_by_name(tmp_path, monkeypatch):
    """Park on a split model: each rank saves and frees the session's
    entries (`park`), and before the admit that hits a parked entry each
    reads its own part by the name rank 0 read (`read_back`). A rank that
    lacks the file says so rather than prefill a different length."""
    from knurlogic.engine.prompt_cache.ring import apply_cache_op
    from knurlogic.engine.split.link import Desync
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    key = _key()
    d = LOC.fallback() / D.key_id(key)
    f = PromptCache(10)
    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    f.insert("m", toks, _kv(), "assistant", owner=_own("pm"))

    def save_disk(only_new=False, select=None):
        f.live()
        D.save(f.lru, key, owners=f.owners, only_new=only_new,
               select=select, sweep_after=False)
    assert apply_cache_op({"op": "park_session", "session": "pm"}, f, "m", {},
                          save_disk, d, key)
    assert f.of_session("pm") == [] and len(f.lru) == 0
    (name,) = [p.name for p in d.iterdir() if p.suffix == ".safetensors"]
    assert apply_cache_op({"op": "read_back", "name": name}, f, "m", {},
                          save_disk, d, key)
    assert [tuple(t) for _, t in f.of_session("pm")] == [tuple(toks)]
    with pytest.raises(Desync):
        apply_cache_op({"op": "read_back", "name": "nope.safetensors"}, f,
                       "m", {}, save_disk, d, key)


def test_park_and_read_back_are_plan_ops():
    from knurlogic.engine.split import plan as P
    ops = [{"op": "park_session", "session": "pm"},
           {"op": "read_back", "name": "00000001-000000-abc.safetensors"}]
    assert P.decode(P.encode({"ops": ops}))["ops"] == ops
    with pytest.raises(P.PlanError):
        P.check({"ops": [{"op": "read_back", "name": "../x.safetensors"}]})


def test_only_rank_0_sweeps_and_names_what_it_deleted(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("KNURLOGIC_PROMPT_CACHE_TTL_H", "0.0001")
    pc = PromptCache(10)
    pc.insert("m", [1, 2, 3, 4], _kv(4), "assistant", owner=_own("a"))
    D.save(pc.lru, _key(), owners=pc.owners, sweep_after=False)
    old = [p for p in (LOC.fallback() / D.key_id(_key())).iterdir()
           if p.suffix == ".safetensors"]
    import os
    for p in old:
        os.utime(p, (1, 1))
    gone: list = []
    D.sweep(removed=gone)
    assert [p.name for p in gone] == [p.name for p in old]


def test_a_step_served_from_a_checkpoint_leaves_its_own(sched):
    """An agent's step 2, served from step 1's conversation checkpoint,
    stores its own there, and step 3 is served from it (Chuck,
    2026-12-07: from step 2 on every step fell back to the system
    prompt's)."""
    s = sched
    s.load("/nonexistent/tiny-chain").done.wait(60)
    s._prefill_tps = None
    sys_p = list(s.prompts[0][:20])
    u1, a1, u2, a2, u3 = (list(s.prompts[i % len(s.prompts)][:12])
                          for i in range(1, 6))
    used = []
    for turns in ((u1,), (u1, a1, u2), (u1, a1, u2, a2, u3)):
        _, usage = _collect(s.submit(_turns(
            *turns, system=sys_p, answered=True, max_tokens=3,
            session="c1", keep="latest", pin=True)))
        used.append(usage["knurlogic"]["cache"]["used"])
    assert used[1] > len(sys_p) and used[2] > used[1], used


def test_a_drafting_step_served_from_a_checkpoint_leaves_its_own(monkeypatch):
    """The same chain through the drafting engine (MTPBatchGenerator), whose
    checkpoints are reported one per call and carry the head's cache."""
    from mlx import nn
    from test_batch_drafting import _tiny

    from knurlogic.engine.mtp import binding
    from knurlogic.engine.runtime.scheduler import Scheduler
    model, head, prompts = _tiny(512)
    mx.eval([v if isinstance(v, mx.array) else v.parameters()
             for v in vars(head).values()
             if isinstance(v, (mx.array, nn.Module))])
    monkeypatch.setitem(binding.DRAFT, "on", True)
    monkeypatch.setitem(binding.DRAFT, "head", head)
    s = Scheduler(Host(model, Tok(prompts)), prefill_step_size=16).start()
    s.prompts = prompts
    test_a_step_served_from_a_checkpoint_leaves_its_own(s)


class _PendingStore:
    """A ring's per-layer store whose saves wait for the commit op: every
    file the side map names is pending, none committed yet."""

    def __init__(self, owners, d):
        self.owners, self.dir, self.outbox = owners, d, []
        self.pending = {}

    def save(self, lru, commit=True, **kw):
        for meta in self.owners.values():
            if meta.get("file"):
                self.pending[Path(meta["file"]).name] = []
        return {"saved": 0, "bytes": 0, "pending": []}


def test_a_park_on_a_ring_keeps_what_its_commit_has_not_shipped(sched):
    """On a ring a park's save waits for the commit op, which ships at the
    next exchange; the session's next request, admitted in the same tick,
    would find its checkpoint out of memory and unreadable (no entry.json
    yet) and fall back to the system prompt. The pending entry stays in
    memory: the next request hits the parked checkpoint whole."""
    s = sched
    s.load("/nonexistent/tiny-park-ring").done.wait(60)
    s._prefill_tps = None
    p = s.prompts[2]
    _collect(s.submit(_job(p, max_tokens=4, session="pm")))
    cmd = s.save_prompt_cache("pm")             # files on disk to point at
    assert cmd.done.wait(60) and not cmd.error
    nxt = [*p, 5, 6, 7]
    t = max((tuple(t) for _, t in s.cache.of_session("pm")
             if tuple(nxt[:len(t)]) == tuple(t)), key=len)
    meta = s.cache.owners[t]
    assert meta.get("file")
    try:
        s._store = _PendingStore(s.cache.owners, Path(meta["file"]).parent)
        got = s._park("pm")
    finally:
        s._store = None
    assert got["freed"] == 0 and s.cache.of_session("pm")
    _, warm = _collect(s.submit(_job(nxt, max_tokens=4, session="pm")))
    assert warm["knurlogic"]["cache"]["used"] >= len(t) - 1


def test_a_follower_keeps_a_parked_entry_its_commit_has_not_shipped(
        tmp_path, monkeypatch):
    """A follower's park_session decides as rank 0 does: an entry still
    pending its commit stays in memory, so both ranks admit the session's
    next request from the same hit."""
    from knurlogic.engine.prompt_cache.ring import apply_cache_op
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    key = _key()
    d = LOC.fallback() / D.key_id(key)
    f = PromptCache(10)
    f.insert("m", [1, 2, 3, 4, 5, 6, 7, 8], _kv(), "assistant",
             owner=_own("pm"))
    store = _PendingStore(f.owners, d)
    shipped = []

    def save_disk(only_new=False, select=None):
        f.live()
        D.save(f.lru, key, owners=f.owners, only_new=only_new,
               select=select, sweep_after=False)
        if not shipped:
            store.save(f.lru)
    assert apply_cache_op({"op": "park_session", "session": "pm"}, f, "m", {},
                          save_disk, d, key, store=store)
    assert len(f.of_session("pm")) == 1
    store.pending.clear()                       # the commit shipped
    shipped.append(True)
    apply_cache_op({"op": "park_session", "session": "pm"}, f, "m", {},
                   save_disk, d, key, store=store)
    assert f.of_session("pm") == []


def test_a_saved_entry_too_big_for_the_room_now_is_not_read_back(tmp_path):
    """A request whose prefix matches a saved entry reads it back only when
    it fits in the memory free at that moment; otherwise it is a miss and
    the request prefills (Noah, 2026-12-09: restoring saved entries
    uncapped froze the M3)."""
    from types import SimpleNamespace

    from knurlogic.engine.prompt_cache.commands import PromptCacheCommands
    f = tmp_path / "entry.safetensors"
    f.write_bytes(b"x" * 1000)
    c = SimpleNamespace(_disk_index={(1, 2, 3): {"file": f}},
                        _limit=lambda: 1500, _active=lambda: 0)
    fits = PromptCacheCommands._read_back_fits
    assert fits(c, (1, 2, 3))
    c._active = lambda: 800                    # 700 B free, 1000 needed
    assert not fits(c, (1, 2, 3))
    c._limit = lambda: 0                       # unguarded: read back
    assert fits(c, (1, 2, 3))
