"""One head is chosen beside an artifact, and every caller names it.

A family can ship a block drafter (DSpark) beside its one-token head. Its
sidecar sorts first, and registry.load_head refuses it unless the config
arms it, so find_head must skip it then and take the head that loads.
"""
import json
import logging
from types import SimpleNamespace

import pytest
from safetensors_files import write_safetensors

from knurlogic.engine import matmul_padding, mtp
from knurlogic.engine.model import state
from knurlogic.engine.mtp import binding, registry
from knurlogic.interfaces import serve
from knurlogic.interfaces.drafting import find_models
from knurlogic.machine import discover
from knurlogic.machine.artifact import Artifact
from knurlogic.tuning import fit, resolve

#: (model_type, block sidecar, one-token sidecar) per family with a block
FAMILIES = [
    ("deepseek_v4", "mtp-head-dspark-mxfp4.safetensors",
     "mtp-head-mxfp4.safetensors"),
    ("qwen3_5", "mtp-head-dspark.safetensors", "mtp-head-q6.safetensors"),
]
BLOCK_BYTES, HEAD_BYTES = 3000, 2000


def _artifact(d, config, block=None, head=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(config))
    write_safetensors(d / "model.safetensors", ["model.embed_tokens.weight"])
    if block:
        write_safetensors(d / block, ["mtp.0.fc.weight"], size=BLOCK_BYTES)
    if head:
        write_safetensors(d / head, ["mtp.0.norm.weight"], size=HEAD_BYTES)
    return Artifact.load(str(d))


@pytest.mark.parametrize(("mt", "block", "head"), FAMILIES)
def test_an_armed_block_is_chosen_and_only_its_bytes_count(tmp_path, mt,
                                                           block, head):
    a = _artifact(tmp_path, {"model_type": mt, "dspark_block_size": 4},
                  block, head)
    assert mtp.find_head(a.path).path.name == block
    assert fit.mtp_head_bytes(a) == BLOCK_BYTES


@pytest.mark.parametrize(("mt", "block", "head"), FAMILIES)
def test_an_unarmed_block_is_skipped_for_the_head_beside_it(
        tmp_path, caplog, mt, block, head):
    a = _artifact(tmp_path, {"model_type": mt}, block, head)
    with caplog.at_level(logging.INFO, logger="knurlogic.engine.mtp"):
        assert mtp.find_head(a.path).path.name == head
    assert fit.mtp_head_bytes(a) == HEAD_BYTES
    assert f"skipped {block}" in caplog.text
    assert "dspark_block_size" in caplog.text


@pytest.mark.parametrize(("mt", "block", "head"), FAMILIES)
def test_an_unarmed_block_alone_is_no_drafting_with_the_reason(
        tmp_path, monkeypatch, mt, block, head):
    a = _artifact(tmp_path, {"model_type": mt}, block)
    assert mtp.find_head(a.path) is None
    assert fit.mtp_head_bytes(a) == 0
    monkeypatch.setitem(state.SERVED, "provider", None)
    # binding writes the module's DRAFT: a copy, so no other test sees it
    monkeypatch.setattr(binding, "DRAFT", dict(binding.DRAFT))
    assert binding.bind_head(str(a.path)) is None
    why = binding.DRAFT["why"]
    assert block in why and "dspark_block_size" in why


def test_one_head_is_unchanged(tmp_path):
    _, _, head = FAMILIES[1]
    a = _artifact(tmp_path, {"model_type": "qwen3_5"}, head=head)
    assert mtp.find_head(a.path).path.name == head
    assert fit.mtp_head_bytes(a) == HEAD_BYTES
    assert mtp.unarmed_sidecars(a.path) == {}


def test_a_vl_config_is_armed_by_its_text_config(tmp_path):
    mt, block, head = FAMILIES[1]
    on = _artifact(tmp_path / "on", {"model_type": mt, "text_config": {
        "dspark_block_size": 4}}, block, head)
    off = _artifact(tmp_path / "off", {"model_type": mt, "text_config": {
        "hidden_size": 8}}, block, head)
    assert mtp.find_head(on.path).path.name == block
    assert mtp.find_head(off.path).path.name == head


def test_a_family_with_no_head_registered_never_raises(tmp_path):
    a = _artifact(tmp_path, {"model_type": "no_such_family"})
    assert fit.mtp_head_bytes(a) == 0
    write_safetensors(tmp_path / "mtp-head-q6.safetensors", ["fc.weight"],
                      size=HEAD_BYTES)
    assert fit.mtp_head_bytes(a) == HEAD_BYTES


def test_an_explicit_unarmed_block_sidecar_still_raises(tmp_path,
                                                        monkeypatch):
    mt, block, head = FAMILIES[1]
    _artifact(tmp_path, {"model_type": mt}, block, head)
    model = SimpleNamespace(args=SimpleNamespace(model_type=mt))
    monkeypatch.setattr(registry, "_block_on", lambda m, b: False)
    with pytest.raises(ValueError, match="dspark_block_size"):
        registry.load_head(model, sidecar=tmp_path / block)


@pytest.mark.parametrize(("mt", "block", "head"), FAMILIES)
def test_banner_resolve_fit_and_binding_name_the_same_head(
        tmp_path, monkeypatch, capsys, mt, block, head):
    a = _artifact(tmp_path, {"model_type": mt}, block, head)
    loaded = {}

    def load_head(model, sidecar=None):
        loaded["name"] = sidecar.name
        return object(), None
    monkeypatch.setitem(state.SERVED, "provider",
                        SimpleNamespace(model=object()))
    monkeypatch.setattr(registry, "load_head", load_head)
    # binding writes the module's DRAFT: a copy, so the fake head bound
    # here never reaches another test's scheduler
    monkeypatch.setattr(binding, "DRAFT", dict(binding.DRAFT))
    assert binding.bind_head(str(a.path)) is not None
    assert loaded["name"] == head
    assert binding.DRAFT["why"].startswith(head)

    monkeypatch.setattr(matmul_padding, "describe", lambda r: "")
    serve._print_features(SimpleNamespace(a=a, draft=True, launch={},
                                          kv_bits=None, vision=True,
                                          rounding={}))
    assert f"drafting   {head}" in capsys.readouterr().out

    r = resolve.Resolution()
    resolve.model_launch(r, a)
    assert any("MTP" in k for k in r.env)
    assert fit.mtp_head_bytes(a) == HEAD_BYTES


def test_one_rule_arms_a_block_from_a_config_or_a_models_args():
    blk = {"config": "dspark_block_size"}
    assert mtp.block_armed({"dspark_block_size": 4}, blk)
    assert not mtp.block_armed({"dspark_block_size": 0}, blk)
    assert not mtp.block_armed({}, blk)
    assert mtp.block_armed(SimpleNamespace(dspark_block_size=4), blk)
    assert not mtp.block_armed(SimpleNamespace(), blk)
    model = SimpleNamespace(args=SimpleNamespace(dspark_block_size=4))
    assert registry._block_on(model, blk)


@pytest.mark.parametrize(("mt", "block", "head"), FAMILIES)
def test_a_listing_flags_mtp_only_where_a_head_will_load(tmp_path, mt,
                                                         block, head):
    store = tmp_path / "store"
    _artifact(store / "alone", {"model_type": mt}, block)
    _artifact(store / "both", {"model_type": mt}, block, head)
    rows = {f.name: f for f in find_models(extra=[store],
                                           include_defaults=False)}
    assert not rows["alone"].extra.get("mtp_head")
    assert rows["both"].extra.get("mtp_head")
    text = discover.render(list(rows.values()))
    lines = {ln.split()[1]: ln for ln in text.splitlines()
             if ln.split()[1:2] in (["alone"], ["both"])}
    assert "[MTP]" not in lines["alone"] and "[MTP]" in lines["both"]


def test_a_quant_with_no_head_uses_its_siblings(tmp_path, caplog):
    """GLM-5.3-Flash's sk4 requant shipped no head; its 2.7bpw and 3.1bpw
    siblings carry the same one. The head is the model's, so it is found
    beside a sibling of the same model -- and never beside another model."""
    cfg = {"model_type": "glm5_next", "num_hidden_layers": 45}
    root = tmp_path / "models"
    bare = _artifact(root / "m-sk4", cfg)
    _artifact(root / "m-2.7bpw", cfg, head="mtp-head-q6.safetensors")
    _artifact(root / "other", {**cfg, "num_hidden_layers": 46},
              head="mtp-head-q6.safetensors")
    for name in ("m-sk4", "m-2.7bpw", "other"):
        (root / name / "tokenizer.json").write_text('{"model": {}}')
    with caplog.at_level(logging.INFO, logger="knurlogic.engine.mtp"):
        head = mtp.find_head(bare.path)
    assert head is not None and head.path.parent.name == "m-2.7bpw"
    assert "m-sk4 has none; using m-2.7bpw's" in caplog.text
    assert fit.mtp_head_bytes(bare) == HEAD_BYTES
    # a sibling with no tokenizer matches on its config alone: not enough
    alone = _artifact(tmp_path / "solo" / "x", cfg)
    (alone.path / "tokenizer.json").write_text('{"model": {}}')
    _artifact(tmp_path / "solo" / "y", cfg, head="mtp-head-q6.safetensors")
    assert mtp.find_head(alone.path) is None
