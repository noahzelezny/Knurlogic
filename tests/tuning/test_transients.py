"""tuning/transients: the measured lines, their file, and the fit."""
import logging

import pytest

from knurlogic.machine.units import GIB
from knurlogic.tuning import fit, transients

CFG = {"text_config": {
    "model_type": "qwen3_5_moe_text", "num_hidden_layers": 8,
    "full_attention_interval": 4, "num_attention_heads": 16,
    "num_key_value_heads": 2, "head_dim": 256,
    "max_position_embeddings": 262144}}


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    """A fresh cache dir, re-read by the module's DiskCache, and a model
    folder `m` (a flush drops the entries of folders that are gone)."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    (tmp_path / "m").mkdir()
    transients._DISK.file = None
    yield tmp_path / "knurlogic"
    transients._DISK.flush()
    transients._DISK.file = None


def _reread() -> None:
    """A new process: the file written, then read again."""
    transients.flush()
    transients._DISK.file = None


def _lines(prefill=(), decode=()) -> dict:
    out = transients.empty()
    for kind, pts in (("prefill", prefill), ("decode", decode)):
        for x, y in pts:
            transients.record(out[kind], x, y)
    return out


def test_saved_lines_read_back_after_a_reload(tmp_path):
    lines = _lines(prefill=[(2733 * 4, GIB), (152_839 * 4, 3 * GIB)],
                   decode=[(4096, GIB // 2)])
    var = transients.variant(None)
    transients.save(tmp_path / "m", "id-a", var, lines)
    _reread()
    assert transients.load(tmp_path / "m", "id-a", var) == lines


def test_another_identity_kv_bits_or_split_does_not_see_them(tmp_path):
    transients.save(tmp_path / "m", "id-a", transients.variant(None),
                    _lines(prefill=[(4096, GIB)]))
    _reread()
    none = transients.empty()
    assert transients.load(tmp_path / "m", "id-b",
                           transients.variant(None)) == none
    assert transients.load(tmp_path / "m", "id-a",
                           transients.variant(4)) == none
    tensor = {"split": "tensor", "world": 2, "rank": 1}
    assert transients.load(tmp_path / "m", "id-a",
                           transients.variant(None, tensor)) == none


def test_a_pipeline_stage_is_its_own_variant(tmp_path):
    """The same Mac can hold another layer range next load: a stage's
    lines are not another range's, nor a whole model's."""
    stage = {"split": "pipeline", "world": 2, "rank": 1,
             "bounds": [[0, 30], [30, 60]]}
    other = {**stage, "bounds": [[0, 20], [20, 60]]}
    transients.save(tmp_path / "m", "id-a", transients.variant(None, stage),
                    _lines(prefill=[(4096, GIB)]))
    _reread()

    def load(layout):
        return transients.load(tmp_path / "m", "id-a",
                               transients.variant(None, layout))
    assert load(stage) == _lines(prefill=[(4096, GIB)])
    assert load(other) == transients.empty()
    assert load(None) == transients.empty()


def test_a_corrupt_file_is_ignored_with_one_line(cache_dir, tmp_path,
                                                 caplog):
    cache_dir.mkdir(parents=True)
    (cache_dir / "transients.json").write_text("{not json")
    with caplog.at_level(logging.WARNING):
        got = transients.load(tmp_path / "m", "id-a",
                              transients.variant(None))
        transients.load(tmp_path / "m", "id-a", transients.variant(None))
    assert got == transients.empty()
    assert sum("unreadable" in r.message for r in caplog.records) == 1


def test_a_malformed_entry_is_no_lines(tmp_path):
    transients._DISK.put(str(tmp_path / "m"), "id-a",
                         {transients.variant(None): {"prefill": [["x"]]}})
    assert transients.load(tmp_path / "m", "id-a",
                           transients.variant(None)) == transients.empty()


def test_a_persisted_long_sample_replaces_the_proportion():
    """The real failure: 1.72 GiB at 2,733 tokens (chunk 2048) alone read
    48 GiB at 152,839 tokens; a saved sample near there reads near it."""
    x = transients.prefill_x
    one = _lines(prefill=[(x(2733, 2048), int(1.72 * GIB))])
    assert transients.line(one["prefill"], x(152_839, 2048)) > 48 * GIB
    both = _lines(prefill=[(x(2733, 2048), int(1.72 * GIB)),
                           (x(150_000, 2048), 4 * GIB)])
    got = transients.line(both["prefill"], x(152_839, 2048))
    assert 4 * GIB <= got < int(4.2 * GIB)


def test_record_keeps_the_largest_per_bucket():
    pts: dict = {}
    assert transients.record(pts, 4096, GIB)
    assert not transients.record(pts, 4096, GIB // 2)
    assert transients.record(pts, 4096, 2 * GIB)
    assert list(pts.values()) == [(4096, 2 * GIB)]


def test_the_fit_counts_a_saved_prefill_line():
    base = fit.context_room(64 * GIB, 40 * GIB, CFG)
    assert fit.context_room(64 * GIB, 40 * GIB, CFG,
                            lines=transients.empty()) == base
    lines = _lines(prefill=[(4096, GIB), (400_000, 4 * GIB)])
    got = fit.context_room(64 * GIB, 40 * GIB, CFG, lines=lines)
    assert 0 < got["tokens"] < base["tokens"]
    t, per = got["tokens"], got["kv_bytes_per_token"]
    chunk = fit._prefill_chunk(CFG, CFG["text_config"])
    need = t * per + transients.line(lines["prefill"],
                                     transients.prefill_x(t, chunk))
    assert need <= got["left_bytes"]


def _span(ctx):
    """The form both families that name a prefill span have."""
    return min(ctx, 2048) + ctx * 4 // 256


def test_a_saved_span_reads_back_as_the_models_own(tmp_path, monkeypatch):
    monkeypatch.setattr("knurlogic.machine.artifact.identity",
                        lambda p: "id-a")
    m, var = tmp_path / "m", transients.variant(None)
    transients.save(m, "id-a", var, _lines(prefill=[(4096, GIB)]), _span)
    _reread()
    got = transients.saved_span(transients.for_model(m))
    for ctx in (300, 1000, 2048, 5000, 30_000, 339_141, 1_000_000):
        assert abs(got(ctx) - _span(ctx)) <= 5, ctx
    # the guard's own lines stay the two it knows
    assert transients.load(m, "id-a", var) == _lines(prefill=[(4096, GIB)])
    transients.save(m, "id-a", var, _lines(prefill=[(4096, GIB)]))
    assert transients.saved_span(transients.for_model(m)) is None


def test_the_room_counts_only_the_span_a_prompt_chunk_reads():
    """Mistral 5 Nano on a 96 GB Mac: 21 GiB left, a 6 GB prefill step
    measured. Keyed by the whole context the room read 8k tokens, where the
    guard, keyed by the span, admits hundreds of thousands."""
    lines = _lines(prefill=[(2108, 2712561535), (8532, 6004392250)])
    left, per = 22394015014, 10240
    whole = fit._tokens_beside(left, per, lines["prefill"], 2048)
    spanned = fit._tokens_beside(left, per, lines["prefill"], 2048, _span)
    assert whole < 10_000 and 250_000 < spanned < 400_000


def test_room_for_reads_the_lines_saved_for_the_folder(tmp_path,
                                                       monkeypatch):
    monkeypatch.setattr("knurlogic.machine.artifact.identity",
                        lambda p: "id-a")
    m = tmp_path / "m"
    without = fit.room_for(40 * GIB, CFG, 64 * GIB, path=m)
    assert without == fit.context_room(64 * GIB, 40 * GIB, CFG)
    transients.save(m, "id-a", transients.variant(None),
                    _lines(prefill=[(4096, GIB), (400_000, 4 * GIB)]))
    _reread()
    keyed_whole = fit.room_for(40 * GIB, CFG, 64 * GIB, path=m)["tokens"]
    assert keyed_whole < without["tokens"]
    transients.save(m, "id-a", transients.variant(None),
                    _lines(prefill=[(4096, GIB), (400_000, 4 * GIB)]), _span)
    assert keyed_whole < fit.room_for(40 * GIB, CFG, 64 * GIB,
                                      path=m)["tokens"]
