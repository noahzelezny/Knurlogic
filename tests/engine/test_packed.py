"""engine/model/packed: a packed layer's recipe read off its tensors."""
import json
from types import SimpleNamespace

from mlx import nn

from knurlogic.engine.model.packed import artifact_quantization, recipe
from tests.support import mistral5_checkpoint as M5


def _shapes(rows, packed, groups):
    return {"proj.weight": SimpleNamespace(shape=(rows, packed)),
            "proj.scales": SimpleNamespace(shape=(rows, groups))}


def test_per_layer_mode_overrides_top_level():
    mod = nn.Linear(64, 32)
    w = _shapes(32, 8, 4)                     # 4-bit, 16-wide groups
    quant = {"mode": "mxfp4", "tower.proj": {"mode": "nvfp4"}}
    assert recipe(w, "proj", mod, quant, "tower.") == {
        "group_size": 16, "bits": 4, "mode": "nvfp4"}
    assert recipe(w, "proj", mod, quant)["mode"] == "mxfp4"


def test_mode_falls_back_to_bit_width():
    mod = nn.Linear(64, 32)
    assert recipe(_shapes(32, 8, 2), "proj", mod)["mode"] == "mxfp4"
    w = {**_shapes(32, 8, 2), "proj.biases": None}
    assert recipe(w, "proj", mod, {"mode": "mxfp4"})["mode"] == "affine"


def test_an_artifacts_quantization_is_read_from_whichever_config_it_has(
        tmp_path, monkeypatch):
    from knurlogic.machine import consolidated
    assert artifact_quantization(tmp_path) == {}
    (tmp_path / "params.json").write_text(json.dumps(M5.params()))
    monkeypatch.setattr(consolidated, "to_config",
                        lambda _: {"quantization": {"mode": "mxfp4"}})
    assert artifact_quantization(tmp_path) == {"mode": "mxfp4"}
    (tmp_path / "config.json").write_text(
        '{"quantization_config": {"bits": 4}}')
    assert artifact_quantization(tmp_path) == {"bits": 4}
