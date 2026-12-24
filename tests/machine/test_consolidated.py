"""machine/consolidated.py and the readers that go through it: a params.json
release is an artifact like any other. No weights are loaded."""
import json

import pytest

from knurlogic.machine import artifact as A
from knurlogic.machine import consolidated as C
from knurlogic.machine import discover
from knurlogic.tuning import fit, pipeline_split
from knurlogic.tuning.tensor_split import trunk_headers
from tests.support import mistral5_checkpoint as M5

#: NemoChonk Nano's and a Flash-sized pattern (docs/design/mistral5.md):
#: 40 blocks with 8 sparse MQA, 52 with 12
NANO = ("M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM"
        "*EMEM-M-")
FLASH = "M-" * 4 + "*E" * 12 + "ME" * 24 + "M" * 12


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    d = tmp_path_factory.mktemp("store") / "Tiny-Mistral-5"
    return d, M5.write(d, M5.model())


def test_the_config_is_the_vendored_ones_plus_the_layer_facts():
    from knurlogic.engine import register
    register.register("mistral5")
    from mlx_lm.models.mistral5.config import TextConfig, from_consolidated
    short = {k: M5.params()["moe"][k] for k in (
        "num_experts", "num_experts_per_tok", "expert_latent_dim",
        "expert_hidden_dim")}
    for change in ({}, {"mtp": None}, {"hybrid_layer_pattern": NANO,
                                       "n_layers": len(NANO)},
                   {"max_seq_len": 262144, "max_position_embeddings": None},
                   {"nope": "nope", "ssmax_scaling": False, "moe": short}):
        params = {**M5.params(), **change}
        want = from_consolidated(params)
        got = C.to_config(params)
        text = TextConfig.from_dict(want["text_config"])
        assert C.blocks(text.hybrid_layer_pattern) == list(text.blocks)
        assert got["text_config"].pop("num_hidden_layers") \
            == text.num_hidden_layers
        assert got["text_config"].pop("layer_types") == [
            "full_attention" if m == "*" else "linear_attention"
            for _, m, _ in text.blocks]
        assert got == want


@pytest.mark.parametrize("change", [
    {"hybrid_layer_pattern": None}, {"hybrid_layer_pattern": "M-X"},
    {"n_layers": 3}, {"residual": None}, {"gdp": {}}, {"n_kv_heads": 2},
    {"vision_encoder": None}, {"moe": {"num_experts": 8}}])
def test_another_shape_is_not_claimed(tmp_path, change):
    (tmp_path / "params.json").write_text(
        json.dumps({**M5.params(), **change}))
    (tmp_path / "consolidated.safetensors").write_bytes(b"x")
    assert A.config_file(tmp_path) is None
    assert A.identity(tmp_path) == ""
    assert discover.find(extra=[tmp_path], include_defaults=False) == []
    with pytest.raises(FileNotFoundError):
        A.Artifact.load(tmp_path)


def test_a_config_json_alone_decides(tmp_path):
    """Makers ship both layouts in one folder: the consolidated files
    beside a config.json are not the model that loads."""
    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}')
    (tmp_path / "params.json").write_text(json.dumps(M5.params()))
    assert A.read_config(tmp_path) == {"model_type": "qwen3"}
    assert A.weights_glob(tmp_path) == A.MODEL_WEIGHTS_GLOB
    assert A.weights_index(tmp_path).name == A.MODEL_WEIGHTS_INDEX


def test_a_conversion_without_layer_facts_gets_them():
    from_mlx_vlm = C.to_config(M5.params())
    for k in ("num_hidden_layers", "layer_types"):
        del from_mlx_vlm["text_config"][k]
    assert C.with_layers(from_mlx_vlm)["text_config"][
        "num_hidden_layers"] == 4
    other = {"model_type": "x", "text_config": {"hybrid_layer_pattern": "M"}}
    assert C.with_layers(other) is other


def test_a_release_is_found_and_described(release):
    d, tensors = release
    for rows in (discover.find(extra=[d.parent], include_defaults=False),
                 discover.find_named(d.name, extra=[d.parent],
                                     include_defaults=False)):
        (f,) = rows
        assert (f.model_type, f.servable) == ("mistral5", True)
        assert f.bytes_on_disk >= sum(t.nbytes for t in tensors.values())
    assert A.Artifact.load(d).hidden_size == 64
    # the maker reads no context under 128000 (configs/mistral.py)
    assert A.context_length(d) == 128_000


def test_the_identity_follows_config_index_and_shards(release, tmp_path):
    import shutil
    d, _ = release
    seen = {A.identity(d)}
    for name in ("params.json", "consolidated.safetensors.index.json",
                 "consolidated-00002-of-00002.safetensors"):
        c = tmp_path / name
        shutil.copytree(d, c)
        assert A.identity(c) in seen          # a copy is the same weights
        with (c / name).open("ab") as fh:
            fh.write(b" ")
        seen.add(A.identity(c))
    assert len(seen) == 4 and "" not in seen


def test_bytes_are_counted_by_block_not_slot(release):
    d, tensors = release
    a = A.Artifact.load(d)
    per, _ = pipeline_split.pipeline_layer_bytes(a)
    want = [sum(t.nbytes for k, t in tensors.items()
                if k.startswith(tuple(f"layers.{s}." for s in slots
                                      if s is not None)))
            for slots in M5.SLOTS.values()]
    assert per == want
    head = sum(t.nbytes for k, t in tensors.items() if k.startswith("mtp_"))
    assert pipeline_split.leader_bytes(a, vision=False) == head > 0
    assert not any(k.startswith("mtp_") for k in trunk_headers(d))


@pytest.mark.parametrize("pattern, blocks, per_token", [
    (NANO, 40, 10240), (FLASH, 52, 15360)])
def test_kv_bytes_per_token_are_the_released_models(pattern, blocks,
                                                    per_token):
    p = M5.params()
    p.update(hybrid_layer_pattern=pattern, n_layers=len(pattern),
             head_dim=256)
    p["dsa"]["head_dim"] = 128
    tc = C.to_config(p)["text_config"]
    assert tc["num_hidden_layers"] == blocks
    assert fit.kv_bytes_per_token(tc)[0] == per_token
    assert sum(fit.kv_layer_weights(tc)) == pattern.count("*")


def test_the_expert_transient_is_the_latent_experts(release):
    a = A.Artifact.load(release[0])
    assert fit.expert_transient_bytes_per_unit(a)[0] == 128 * 64 * 2


@pytest.fixture
def printed(tmp_path):
    """The fingerprint of a folder holding the files given."""
    from knurlogic.engine.prompt_cache import quants

    def make(files: dict):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        for name, text in files.items():
            (d / name).write_text(text)
        return quants.fingerprint(d)
    return make


def test_the_vocabulary_counts_whichever_config_names_the_model(printed):
    release = {"params.json": json.dumps(M5.params())}
    whole = C.to_config(M5.params())
    # a conversion as mlx-vlm writes it, without the layer facts
    bare = {**whole, "quantization": {"bits": 4}, "text_config": {
        k: v for k, v in whole["text_config"].items()
        if k not in ("num_hidden_layers", "layer_types")}}
    conversion = {"config.json": json.dumps(bare)}
    a, b = ({"tekken.json": v} for v in "ab")
    assert printed(release | a) == printed(conversion | a) is not None
    assert printed(release | b) == printed(conversion | b)
    assert len({printed(conversion | x) for x in (a, b, {})}) == 3


@pytest.mark.parametrize("own", ["tokenizer.json", "tokenizer_config.json"])
def test_a_tekken_file_beside_the_loaded_tokenizer_does_not_count(
        printed, own):
    files = {"config.json": '{"model_type": "mistral"}', own: "{}"}
    assert printed(files) == printed(files | {"tekken.json": "a"}) is not None


@pytest.mark.parametrize("part,key", [("gdp", "num_householder"),
                                      ("dsa", "n_heads")])
def test_a_cache_of_another_shape_is_another_identity(printed, part, key):
    """The GDP state and the indexer keys are in the saved cache."""
    one = C.to_config(M5.params())
    two = C.to_config(M5.params())
    two["text_config"][part] = {**two["text_config"][part],
                                key: two["text_config"][part][key] + 1}
    a, b = ({"config.json": json.dumps(c)} for c in (one, two))
    assert printed(a) != printed(b)
