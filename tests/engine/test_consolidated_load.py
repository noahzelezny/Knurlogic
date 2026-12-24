"""engine/model/loading on a maker's own release (params.json and
consolidated shards): the model it builds is the one the tensors describe.
The tokenizer is a stand-in for the family's own."""
import json

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from knurlogic.engine.model import loading, weight_files
from knurlogic.machine.artifact import read_config
from tests.support import mistral5_checkpoint as M5


@pytest.fixture
def release(tmp_path):
    m = M5.model()
    M5.write(tmp_path / "Tiny-Mistral-5", m)
    return tmp_path / "Tiny-Mistral-5", m


def test_a_consolidated_release_loads_as_the_model_it_describes(
        release, monkeypatch):
    path, direct = release
    tok = object()
    monkeypatch.setattr(
        "knurlogic.engine.families.mistral5.tokenizer.load",
        lambda d, eos_token_ids: tok if (d, eos_token_ids) == (path, 2)
        else None)
    monkeypatch.setattr("knurlogic.engine.templates.install", id)
    loaded, got_tok = loading.load_unlocked(str(path))
    assert got_tok is tok
    want = dict(tree_flatten(direct.parameters()))
    got = dict(tree_flatten(loaded.parameters()))
    assert got.keys() == want.keys()
    wrong = [k for k in want if got[k].dtype != want[k].dtype
             or not mx.array_equal(got[k], want[k]).item()]
    assert not wrong
    ids = mx.array([[1, 5, 9, 2, 40, 77, 3]])
    logits = loaded(ids)
    assert mx.isfinite(logits).all().item()
    assert mx.array_equal(logits, direct(ids)).item()


def test_the_index_is_the_consolidated_one(release):
    path, _ = release
    (path / "consolidated-00001-of-00002.safetensors").unlink()
    wmap = weight_files.weight_map(path)
    assert "output.weight" in wmap and "mtp_linear.weight" in wmap


def test_a_conversion_may_keep_the_makers_head_beside_the_trunk(
        release, tmp_path, monkeypatch):
    """A config.json artifact in the module's names with the `mtp_*` tensors
    still in its shard: the trunk loads, and the head stays findable."""
    path, direct = release
    head = {k: v for k, v in M5.tensors(direct).items()
            if k.startswith("mtp_")}
    out = tmp_path / "converted"
    out.mkdir()
    (out / "config.json").write_text(json.dumps(read_config(path)))
    mx.save_safetensors(str(out / "model.safetensors"),
                        {**dict(tree_flatten(direct.parameters())), **head})
    monkeypatch.setattr("knurlogic.engine.families.mistral5.tokenizer.load",
                        lambda d, eos_token_ids: object())
    monkeypatch.setattr("knurlogic.engine.templates.install", id)
    loaded, _ = loading.load_unlocked(str(out))
    ids = mx.array([[1, 5, 9]])
    assert mx.array_equal(loaded(ids), direct(ids)).item()
    assert head.keys() <= weight_files.weight_map(out).keys()
