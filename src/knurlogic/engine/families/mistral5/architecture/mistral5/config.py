from dataclasses import dataclass
from typing import Optional

from ..base import BaseModelArgs


class BaseModelConfig(BaseModelArgs):
    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class VisionConfig(BaseModelConfig):
    model_type: str = "pixtral"
    num_hidden_layers: int = 24
    hidden_size: int = 1024
    head_dim: int = 64
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    image_size: int = 336
    patch_size: int = 14
    projection_dim: int = 768
    vocab_size: int = 32000
    num_channels: int = 3
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0


def expert_partitions(moe):
    # Flash's reference sums four BF16 partial results for each routed FFN.
    return 4 if moe["expert_hidden_dim"] == 7168 else 1


# What an absent key means to the maker (configs/mistral.py at the commit the
# audit names).
MOE_DEFAULTS = {"router_bias_space": "score", "routed_scale": 1.0}
DSA_DEFAULTS = {"norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": False}

# The only value of each setting that this code computes. An absent key has
# the same meaning. The maker refuses other values of some of these and
# implements the rest.
TOP_ONLY = {
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "nope": "nope",
    "ssmax_scaling": False,
    "residual_in_fp32": False,
}
MOE_ONLY = {
    "shortcut_moe_pos1": True,
    "expert_latent_rms_norm": True,
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "num_shared_experts": 1,
    "num_expert_groups": 1,
    "use_load_balancing_bias": True,
}
DSA_ONLY = {
    "ssmax_scaling": False,
    "fp8_indexer_q_amax_floor": 0.0,
    "fp8_indexer_k_amax_floor": 0.0,
    "fp8_kv_cache_scale_floor": 0.0,
}
MTP_ONLY = {
    "is_moe": True,
    "norm_strategy": "megatron",
    "index_share_for_mtp_iteration": False,
}


def with_decay(gdp):
    """`gdp` with its `decay` block, which older files spell as one key."""
    decay = gdp.get("decay") or {
        "activation": "softplus",
        "lower_bound": gdp.get("decay_lower_bound"),
    }
    return {**gdp, "decay": decay}


def _require(where, given, only):
    for key, value in only.items():
        got = given.get(key)
        if got is not None and got != value:
            raise ValueError(
                f"This Mistral 5 sets {where}{key} to {got!r}; "
                f"only {value!r} is supported"
            )


def _require_dsa(where, dsa):
    _require(where, dsa, DSA_ONLY)
    if not dsa.get("topk"):
        raise ValueError(f"This Mistral 5 has no {where}topk; it is needed")
    if "shared" in (dsa.get("sharing") or "").split(","):
        raise ValueError(
            f"This Mistral 5 shares one layer's index choices with others "
            f"({where}sharing); that is not supported"
        )


@dataclass
class TextConfig(BaseModelConfig):
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    head_dim: int
    hybrid_layer_pattern: str
    gdp: dict
    dsa: dict
    moe: dict
    num_residuals: int
    max_forget: float
    rms_norm_eps: float = 1e-5
    squared_relu_tanh_clamp_scale: float = 16.0
    max_position_embeddings: int = 1048576
    model_type: str = "mistral5"
    num_key_value_heads: int = 1
    mtp: Optional[dict] = None
    # Present only when the maker's file says them; see TOP_ONLY.
    layer_naming_convention: Optional[str] = None
    ffn_type: Optional[str] = None
    nope: Optional[str] = None
    ssmax_scaling: Optional[bool] = None
    residual_in_fp32: Optional[bool] = None

    def __post_init__(self):
        self.moe = {**MOE_DEFAULTS, **self.moe}
        self.dsa = {**DSA_DEFAULTS, **self.dsa}
        self.gdp = with_decay(self.gdp)
        if (
            self.num_key_value_heads != 1
            or self.gdp["n_v_heads"] != self.gdp["n_qk_heads"]
        ):
            raise ValueError("Mistral 5 requires MQA and matching GDP head counts")
        if self.moe["router_bias_space"] not in ("logit", "score"):
            raise ValueError("Unknown Mistral 5 router bias space")
        _require("", vars(self), TOP_ONLY)
        _require("moe.", self.moe, MOE_ONLY)
        _require("gdp.", self.gdp, {"output_gate": "mamba2"})
        _require("gdp.decay.", self.gdp["decay"], {"activation": "softplus"})
        _require_dsa("dsa.", self.dsa)
        if self.mtp:
            _require("mtp.", self.mtp, MTP_ONLY)
            _require_dsa("mtp.dsa.", self.mtp["dsa"])

    @property
    def blocks(self):
        # The checkpoint numbers individual mixer and FFN slots. Each mixer
        # owns one cache entry, even when the next slot is another mixer.
        pattern = self.hybrid_layer_pattern
        i = 0
        while i < len(pattern):
            if pattern[i] not in "M*":
                raise ValueError(f"Expected a mixer at position {i} in {pattern!r}")
            has_ffn = i + 1 < len(pattern) and pattern[i + 1] in "-E"
            yield i, pattern[i], pattern[i + 1] if has_ffn else None
            i += 1 + has_ffn

    @property
    def num_hidden_layers(self):
        return sum(1 for _ in self.blocks)


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig
    vision_config: Optional[VisionConfig] = None
    model_type: str = "mistral5"
    image_token_id: int = 10
    spatial_merge_size: int = 2
    eos_token_id: int = 2
    thinking_start_token: str = "[THINK]"
    thinking_end_token: str = "[/THINK]"

    @property
    def image_token_index(self):
        return self.image_token_id

    @classmethod
    def from_dict(cls, params):
        config = super().from_dict(params)
        if isinstance(config.text_config, dict):
            config.text_config = TextConfig.from_dict(config.text_config)
        if isinstance(config.vision_config, dict):
            config.vision_config = VisionConfig.from_dict(config.vision_config)
        return config


def from_consolidated(params):
    """Adapt native Mistral 5 params.json without modifying the snapshot."""
    wide = params["residual"]["wide_residual"]
    vision = params["vision_encoder"]
    if params["n_layers"] != len(params["hybrid_layer_pattern"]):
        raise ValueError("Mistral 5 layer count does not match hybrid_layer_pattern")
    text = TextConfig(
        hidden_size=params["dim"],
        intermediate_size=params["hidden_dim"],
        vocab_size=params["vocab_size"],
        num_attention_heads=params["n_heads"],
        num_key_value_heads=params["n_kv_heads"],
        head_dim=params["head_dim"],
        hybrid_layer_pattern=params["hybrid_layer_pattern"],
        gdp=params["gdp"],
        dsa=params["dsa"],
        moe=params["moe"],
        num_residuals=wide["num_residuals"],
        max_forget=wide["retention"]["max_forget"],
        rms_norm_eps=params["norm_eps"],
        squared_relu_tanh_clamp_scale=params["squared_relu_tanh_clamp_scale"],
        max_position_embeddings=max(
            params.get("max_position_embeddings") or 0,
            params.get("max_seq_len") or 128_000,
        ),
        mtp=params.get("mtp"),
        **{key: params.get(key) for key in TOP_ONLY},
    )
    return dict(
        model_type="mistral5",
        text_config=text.to_dict(),
        vision_config=dict(
            vision,
            model_type="pixtral",
            head_dim=vision["hidden_size"] // vision["num_attention_heads"],
        ),
        spatial_merge_size=vision["spatial_merge_size"],
        image_token_id=vision["image_token_id"],
        eos_token_id=2,
    )
