"""qwen4_moe (Qwen4-35B-A3B) is qwen4_exp released under a new name: it
loads through the same architecture module, registry and dispatch tables,
and its released MTP weight names all find a slot in the qwen4_exp head."""
import copy
import importlib
import sys

import fixtures_vision_qwen as FQ
import pytest

from knurlogic.engine import arch, families, register
from knurlogic.engine.split import tensor_rules
from knurlogic.tuning import pipeline_split

#: The released checkpoint's `mtp.*` weight names (its
#: model.safetensors.index.json, layer index 0), prefix stripped.
RELEASED_MTP_KEYS = (
    "fc_embedding.weight", "fc_hidden.weight",
    "hyper_connection_mixer.hc_norm.weight",
    "hyper_connection_mixer.input_mix_weight_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight",
    *(f"layers.0.{hc}.{w}"
      for hc in ("attn_hyper_connection", "mlp_hyper_connection")
      for w in ("block_inject_weight.weight", "hc_norm.weight",
                "input_mix_weight_down.weight", "input_mix_weight_up.weight")),
    "layers.0.mlp.experts.down_proj", "layers.0.mlp.experts.gate_up_proj",
    "layers.0.mlp.gate.weight",
    "layers.0.mlp.shared_expert.down_proj.weight",
    "layers.0.mlp.shared_expert.gate_proj.weight",
    "layers.0.mlp.shared_expert.up_proj.weight",
    "layers.0.mlp.shared_expert_gate.weight",
    "layers.0.self_attn.indexer.index_qk_proj.weight",
    "layers.0.self_attn.indexer.k_layernorm.weight",
    "layers.0.self_attn.indexer.q_layernorm.weight",
    "layers.0.self_attn.k_norm.weight", "layers.0.self_attn.k_proj.weight",
    "layers.0.self_attn.o_proj.weight", "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.v_proj.weight",
    "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
)


def _moe_config(**text) -> dict:
    """The tiny qwen4_exp fixture spelled as a released qwen4_moe config."""
    cfg = copy.deepcopy(FQ.config("qwen4_exp"))
    cfg["model_type"] = "qwen4_moe"
    cfg["vision_config"]["model_type"] = "qwen4_moe_vision"
    cfg["text_config"].update(model_type="qwen4_moe_text", **text)
    return cfg


@pytest.fixture
def moe_arch():
    register.register("qwen4_exp", override=True)
    try:
        yield importlib.import_module("mlx_lm.models.qwen4_moe")
    finally:
        register.unregister()


def test_qwen4_moe_registers_as_the_qwen4_exp_module(moe_arch):
    from mlx_lm.utils import _get_classes
    assert moe_arch is sys.modules["mlx_lm.models.qwen4_exp"]
    model_cls, _ = _get_classes(_moe_config())
    assert model_cls is moe_arch.Model


def test_unregister_drops_the_alias(moe_arch):
    register.unregister()
    assert "mlx_lm.models.qwen4_moe" not in sys.modules


def test_a_qwen4_moe_config_loads_and_runs(moe_arch):
    import mlx.core as mx
    model = moe_arch.Model(moe_arch.ModelArgs.from_dict(_moe_config()))
    assert model.model_type == "qwen4_moe"
    assert tensor_rules.model_type_of(model) == "qwen4_moe"
    out = model(mx.array([[5, 17, 3, 99, 42]]))
    mx.eval(out)
    assert out.shape[:2] == (1, 5)


@pytest.mark.parametrize("name", ["indexed_attention", "full_attention",
                                  "qwen_sparse_attention"])
def test_every_reference_name_of_a_qsa_layer_is_full_attention(moe_arch, name):
    types = ["linear_attention", name] * 2
    args = moe_arch.ModelArgs.from_dict(_moe_config(layer_types=types)).text
    assert args.layer_types == ["linear_attention", "full_attention"] * 2


def test_no_layer_types_comes_from_the_interval(moe_arch):
    cfg = _moe_config(full_attention_interval=2)
    cfg["text_config"].pop("layer_types", None)
    args = moe_arch.ModelArgs.from_dict(cfg).text
    assert args.layer_types == ["linear_attention", "full_attention"] * 2
    assert args.layer_types.index("full_attention") == 1


def test_qwen4_moe_takes_its_references_indexer_defaults(moe_arch):
    keys = tuple(moe_arch.QWEN4_MOE_INDEXER_DEFAULTS)
    cfg = _moe_config()
    for k in keys:
        cfg["text_config"].pop(k)
    args = moe_arch.ModelArgs.from_dict(cfg).text
    assert {k: getattr(args, k) for k in keys} == \
        moe_arch.QWEN4_MOE_INDEXER_DEFAULTS
    # qwen4_exp's reference has none: still refused there
    exp = FQ.config("qwen4_exp")
    for k in keys:
        exp["text_config"].pop(k)
    with pytest.raises(ValueError, match="indexer"):
        moe_arch.ModelArgs.from_dict(exp)


def test_the_registry_and_dispatch_tables_accept_qwen4_moe():
    maps = families.build_maps()
    for t in ("qwen4_moe", "qwen4_moe_text"):
        assert arch.ARCH_FOR_MODEL_TYPE[t] == "qwen4_exp"
        assert arch.supported(t)
        assert arch.required_modules(t) == ["qwen4_exp"]
        assert maps["tensor"][t] == maps["tensor"]["qwen4_exp"]
    assert arch.ARCH_ALIASES["qwen4_exp"] == ["qwen4_moe"]
    assert maps["heads"]["qwen4_moe"] == maps["heads"]["qwen4_exp"]
    assert maps["non_thinking_sampling"]["qwen4_moe"] == \
        maps["non_thinking_sampling"]["qwen4_exp"]
    assert tensor_rules.CACHE_LAYERS["qwen4_moe"] == \
        tensor_rules.CACHE_LAYERS["qwen4_exp"]
    assert pipeline_split.pipeline_refusals(_moe_config(), 2) == []


def test_the_vision_tower_accepts_qwen4_moe_vision():
    from knurlogic.engine.families.qwen.vision import vision
    from knurlogic.engine.vision import registry
    assert registry.arch_for_type("qwen4_moe") == "qwen4_exp"
    cfg = vision.VisionConfig.from_dict(_moe_config()["vision_config"])
    assert vision.VisionModel(cfg).model_type == "qwen4_moe_vision"


def test_every_released_mtp_key_has_a_slot_in_the_head(moe_arch):
    from knurlogic.engine.families.qwen.heads.qwen4_exp import Qwen4ExpHead
    model = moe_arch.Model(moe_arch.ModelArgs.from_dict(_moe_config()))
    head = Qwen4ExpHead(model, moe_arch)
    block_keys: dict = {}
    for key in RELEASED_MTP_KEYS:
        if key.startswith("layers.0."):
            k = key[len("layers.0."):]
            if not head.split_experts(k, _Fused(), block_keys):
                block_keys[k] = None
    assert head.check_slots(head.slots(head.block), block_keys) == []
    mixer = {k[len("hyper_connection_mixer."):] for k in RELEASED_MTP_KEYS
             if k.startswith("hyper_connection_mixer.")}
    assert mixer == head.slots(head.mixer)
    glue = {k for k in RELEASED_MTP_KEYS
            if not k.startswith(("layers.", "hyper_connection_mixer."))}
    assert glue == {"fc_embedding.weight", "fc_hidden.weight",
                    "pre_fc_norm_embedding.weight",
                    "pre_fc_norm_hidden.weight"}


class _Fused:
    """Stands in for a fused expert tensor: split_experts only slices it."""
    shape = (1, 2, 1)

    def __getitem__(self, _):
        return None
