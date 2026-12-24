"""Mistral's consolidated layout: `params.json` read as a config.

A maker's release in this layout has no config.json: `params.json` holds the
model's shape and `consolidated*.safetensors` its weights, one tensor per
sublayer slot. machine/artifact.py asks here what such a folder says; the
only shape known is Mistral 5's (docs/design/mistral5.md), and any other
params.json is not claimed.

`to_config` gives what the vendored `from_consolidated` gives
(engine/families/mistral5/architecture), plus the layer facts that code
computes from `hybrid_layer_pattern`. It is written again here because
machine/ imports neither the engine nor mlx; tests/machine/
test_consolidated.py holds the two equal. Stdlib only.
"""
from __future__ import annotations

from collections.abc import Callable

PARAMS = "params.json"
WEIGHTS_GLOB = "consolidated*.safetensors"
INDEX = "consolidated.safetensors.index.json"
MODEL_TYPE = "mistral5"

#: text_config key <- params.json key, where the value is taken as it is
_TEXT = {
    "hidden_size": "dim", "intermediate_size": "hidden_dim",
    "vocab_size": "vocab_size", "num_attention_heads": "n_heads",
    "num_key_value_heads": "n_kv_heads", "head_dim": "head_dim",
    "hybrid_layer_pattern": "hybrid_layer_pattern", "gdp": "gdp",
    "dsa": "dsa", "moe": "moe", "rms_norm_eps": "norm_eps",
    "squared_relu_tanh_clamp_scale": "squared_relu_tanh_clamp_scale"}

#: taken as they are when the file has them: settings the model code refuses,
#: with a reason, at any value but the one it computes
_SETTINGS = ("layer_naming_convention", "ffn_type", "nope", "ssmax_scaling",
             "residual_in_fp32", "mtp")

#: what an absent key means to the maker
_MOE = {"router_bias_space": "score", "routed_scale": 1.0}
_DSA = {"norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": False}
#: the context of a file that gives none, in tokens
_CONTEXT = 128_000


def blocks(pattern: str) -> list[tuple]:
    """(slot, mixer, ffn or None) per block of a `hybrid_layer_pattern`: a
    mixer (`M` GDP, `*` sparse MQA) and the FFN slot after it (`-` dense,
    `E` MoE) when there is one. Raises ValueError for any other pattern."""
    out: list[tuple] = []
    i = 0
    while i < len(pattern):
        if pattern[i] not in "M*":
            raise ValueError(f"no mixer at slot {i} of {pattern!r}")
        ffn = pattern[i + 1] if pattern[i + 1:i + 2] in ("-", "E") else None
        out.append((i, pattern[i], ffn))
        i += 2 if ffn else 1
    return out


def with_layers(cfg: dict) -> dict:
    """`cfg` with its text config's `num_hidden_layers` (blocks, not slots)
    and `layer_types` filled in from `hybrid_layer_pattern` where absent; a
    config of another model comes back as it is."""
    text = cfg.get("text_config") if isinstance(cfg, dict) else None
    if not isinstance(text, dict) or cfg.get("model_type") != MODEL_TYPE \
            or not isinstance(text.get("hybrid_layer_pattern"), str):
        return cfg
    types = ["full_attention" if mixer == "*" else "linear_attention"
             for _, mixer, _ in blocks(text["hybrid_layer_pattern"])]
    return {**cfg, "text_config": {"num_hidden_layers": len(types),
                                   "layer_types": types, **text}}


def to_config(params) -> dict | None:
    """The config a Mistral 5 `params.json` describes, in config.json's
    shape; None when `params` is not that model's."""
    try:
        wide = params["residual"]["wide_residual"]
        vision = params["vision_encoder"]
        text = {k: params[p] for k, p in _TEXT.items()}
        gdp, moe = params["gdp"], params["moe"]
        if (params["n_layers"] != len(params["hybrid_layer_pattern"])
                or params["n_kv_heads"] != 1
                or gdp["n_v_heads"] != gdp["n_qk_heads"]
                or not all(k in moe for k in (
                    "num_experts", "expert_latent_dim", "expert_hidden_dim"))
                or not {"topk", "n_heads", "head_dim"} <= set(params["dsa"])):
            return None
        text.update(
            {k: params[k] for k in _SETTINGS if params.get(k) is not None},
            model_type=MODEL_TYPE,
            moe={**_MOE, **moe},
            dsa={**_DSA, **params["dsa"]},
            gdp={**gdp, "decay": gdp.get("decay") or {
                "activation": "softplus",
                "lower_bound": gdp.get("decay_lower_bound")}},
            max_position_embeddings=max(
                params.get("max_position_embeddings") or 0,
                params.get("max_seq_len") or _CONTEXT),
            num_residuals=wide["num_residuals"],
            max_forget=wide["retention"]["max_forget"])
        return with_layers({
            "model_type": MODEL_TYPE,
            "text_config": text,
            "vision_config": {
                **vision, "model_type": "pixtral",
                "head_dim": (vision["hidden_size"]
                             // vision["num_attention_heads"])},
            "spatial_merge_size": vision["spatial_merge_size"],
            "image_token_id": vision["image_token_id"],
            "eos_token_id": 2,
        })
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def tensor_namer(cfg: dict) -> Callable[[str], str]:
    """What names a tensor for counting bytes per layer. A consolidated
    file numbers SLOTS (`layers.5.experts...` is block 3's), and its
    drafting head's tensors start `mtp_`: both are given the spelling other
    artifacts use (`model.layers.<block>.slot<n>...`, `mtp.`). Every
    other name, and every other model's, stays as it is."""
    text = cfg.get("text_config")
    pattern = (text.get("hybrid_layer_pattern")
               if cfg.get("model_type") == MODEL_TYPE
               and isinstance(text, dict) else None)
    if not isinstance(pattern, str):
        return lambda name: name
    block_of = {s: b for b, (slot, _, ffn) in enumerate(blocks(pattern))
                for s in ((slot, slot + 1) if ffn else (slot,))}

    def name_of(name: str) -> str:
        if name.startswith("mtp_"):
            return f"mtp.{name.removeprefix('mtp_')}"
        head, _, rest = name.partition(".")
        slot, _, tail = rest.partition(".")
        if head != "layers" or not slot.isdigit() \
                or int(slot) not in block_of:
            return name
        return f"model.layers.{block_of[int(slot)]}.slot{slot}.{tail}"
    return name_of
