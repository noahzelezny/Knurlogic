"""The shapes of the page's /models.json and /loaded.json, pinned field by
field with their types: clients mirror them (Emery's model picker reads
both), so a field cannot move or change type without this going red.
A speech model's entry is pinned beside a chat model's
(docs/design/transcription.md, Conformance).

A new field is added here in the same change; a removed or renamed one is
a client-visible break and needs saying so in the CHANGELOG."""

import json
from pathlib import Path

import pytest

from knurlogic.interfaces import documents
from knurlogic.machine import discover, loaded, servers, status
from knurlogic.machine.artifact import Artifact

OPT_INT = (int, type(None))
OPT_DICT = (dict, type(None))
OPT_LIST = (list, type(None))

#: /models.json: one row per model found on this machine
MODEL_ROW = {
    "name": str, "path": str, "store": str, "identity": (str, type(None)),
    "size_bytes": int, "model_type": str, "is_vq": bool, "servable": bool,
    "why": str, "kind": str, "mtp": bool, "vision": bool, "vision_why": str,
    "serving": bool, "room": OPT_DICT, "splits": OPT_LIST, "update": bool,
}

#: /loaded.json's `resident` rows
RESIDENT_ROW = {
    "runtime": str, "name": str, "where": str, "state": str,
    "bytes_resident": int, "detail": str, "can_unload": bool,
    "swapped_bytes": int, "ident": str, "instance": str,
    "requests": OPT_DICT, "kind": str, "extra": dict,
}


def _model(d: Path, config: dict, weights: str = "model.safetensors"):
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config))
    (d / weights).write_bytes(b"\0" * 4096)
    return d


@pytest.fixture
def store(tmp_path):
    _model(tmp_path / "store" / "whisper-test",
           {"model_type": "whisper", "n_mels": 128}, "weights.safetensors")
    _model(tmp_path / "store" / "chat-test",
           {"model_type": "qwen3", "num_hidden_layers": 2,
            "hidden_size": 64, "num_attention_heads": 2,
            "num_key_value_heads": 1, "max_position_embeddings": 4096})
    return tmp_path / "store"


def _check(row: dict, shape: dict) -> None:
    assert set(row) == set(shape), (
        f"fields moved: added {set(row) - set(shape)}, "
        f"removed {set(shape) - set(row)}")
    for k, t in shape.items():
        assert isinstance(row[k], t), f"{k} is {type(row[k]).__name__}"


def test_models_json(store, monkeypatch):
    rows = discover.find(include_defaults=False, extra=[store])
    monkeypatch.setattr(discover, "find", lambda **_: rows)
    documents.forget_models()
    try:
        doc = documents.models_document(serving="")({})
    finally:
        documents.forget_models()
    assert set(doc) == {"models", "serving"} and doc["serving"] == ""
    by_name = {m["name"]: m for m in doc["models"]}
    for row in by_name.values():
        _check(row, MODEL_ROW)
    speech, chat = by_name["whisper-test"], by_name["chat-test"]
    assert (speech["kind"], speech["servable"], speech["model_type"]) == (
        "speech", True, "whisper")
    assert speech["vision"] is False and speech["mtp"] is False
    assert chat["kind"] == "chat"


def _status_doc(path: Path, load_state: str) -> dict:
    snap = status.aggregate([status.snapshot(artifact=Artifact.load(path),
                                             node="local")])
    snap["load"] = {"state": load_state, "error": ""}
    return snap


def test_loaded_json(store, monkeypatch):
    port = 18765
    docs = {f"http://127.0.0.1:{port}/status.json":
            _status_doc(store / "whisper-test", "ready")}
    monkeypatch.setattr(loaded, "get_json", lambda url, **k: docs.get(url))
    monkeypatch.setattr(servers, "registry", lambda: {
        port: {"pid": 4242, "artifact": str(store / "whisper-test")}})
    monkeypatch.setattr(servers, "is_our_server", lambda pid: True)
    monkeypatch.setattr(servers, "listening_serves", dict)
    monkeypatch.setattr(loaded.footprint, "memory_map", dict)
    doc = loaded.survey(ports={"exo": [], "ollama": [], "openai": []})
    assert set(doc) == {"resident", "runtimes", "bytes_resident", "memory"}
    assert doc["runtimes"] == ["knurlogic"]
    assert isinstance(doc["bytes_resident"], int)
    (row,) = doc["resident"]
    _check(row, RESIDENT_ROW)
    assert (row["kind"], row["name"], row["state"]) == (
        "speech", "whisper-test", "loaded")
    assert row["detail"] == "whisper"


def test_loaded_json_handler_adds_vision(monkeypatch):
    monkeypatch.setattr(loaded, "survey", lambda: {
        "resident": [], "runtimes": [], "bytes_resident": 0, "memory": {}})
    monkeypatch.setitem(documents.LOADED, "doc", None)
    monkeypatch.setitem(documents.LOADED, "at", 0.0)
    doc = documents.loaded_document()({})
    assert set(doc) == {"resident", "runtimes", "bytes_resident", "memory",
                        "vision"}
    assert isinstance(doc["vision"], OPT_DICT)
