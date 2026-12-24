"""A tiny Mistral 5 in the maker's own layout: params.json, two
consolidated shards in the maker's tensor names, their index, and the model
and image tower those tensors describe, built directly (never through
`sanitize`)."""
import json

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map_with_path

#: slots: GDP + dense, GDP alone, MQA + MoE, GDP + MoE
PATTERN = "M-M*EME"
#: block -> (mixer slot, the slot its dense FFN is stored on)
SLOTS = {0: (0, 1), 1: (2, None), 2: (3, None), 3: (5, None)}
#: the maker scales the FP8 weights whose names end so
SCALED = ("attention.wq", "attention.wk", "attention.wv", "attention.wo",
          "indexer.wq_b", "w1", "w2")
SCALE = 0.25


def params() -> dict:
    dsa = {"topk": 3, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6}
    return {
        "dim": 64, "hidden_dim": 128, "vocab_size": 96, "n_heads": 2,
        "n_kv_heads": 1, "head_dim": 32, "n_layers": len(PATTERN),
        "hybrid_layer_pattern": PATTERN, "norm_eps": 1e-5,
        "squared_relu_tanh_clamp_scale": 16.0,
        "max_position_embeddings": 4096,
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32,
                "v_head_dim": 16, "conv_kernel_size": 4,
                "num_householder": 3, "decay": {"lower_bound": None}},
        "dsa": dsa,
        "moe": {"num_experts": 4, "num_experts_per_tok": 2,
                "expert_latent_dim": 64, "expert_hidden_dim": 128,
                "routed_scale": 3.16, "router_bias_space": "score"},
        "mtp": {"n_layers": 1, "dsa": dsa, "shortcut_moe": True, "depth": 3},
        "residual": {"wide_residual": {"num_residuals": 3,
                                       "retention": {"max_forget": 0.1}}},
        "vision_encoder": {
            "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 2, "num_hidden_layers": 1,
            "patch_size": 4, "image_size": 32, "spatial_merge_size": 2,
            "max_image_size": 32, "image_token_id": 10,
            "image_break_token_id": 12, "image_end_token_id": 13},
        "quantization": {"qformat_weight": "fp8_e4m3"},
    }


def _is_scaled(name: str) -> bool:
    """Is this module weight one the maker ships with a qscale_weight?"""
    if not name.startswith("language_model.model.layers."):
        return False
    block = int(name.split(".")[3])
    return (name.removesuffix(".weight").endswith(SCALED)
            and (PATTERN[SLOTS[block][0]] == "*" or ".ffn." in name))


def _value(name: str, old: mx.array) -> mx.array:
    if old.dtype in (mx.uint32, mx.uint8):          # MXFP4 codes and scales
        return (mx.random.randint(118, 124, old.shape).astype(mx.uint8)
                if name.endswith("scales")
                else mx.random.randint(0, 2**31, old.shape).astype(mx.uint32))
    if _is_scaled(name):                            # exact in E4M3 x SCALE
        sign = mx.random.randint(0, 2, old.shape) * 2 - 1
        mantissa = 1 + mx.random.randint(0, 8, old.shape) / 8
        return (sign * mantissa * SCALE).astype(mx.bfloat16)
    dtype = mx.float32 if name.endswith("router_biases") else mx.bfloat16
    return (mx.random.normal(old.shape) * 0.2).astype(dtype)


def _built(name: str, seed: int, p: dict | None):
    """Mistral 5's class `name` on `p` (default: params()), every parameter
    random."""
    from knurlogic.engine import register
    register.register("mistral5")
    from mlx_lm.models import mistral5
    from mlx_lm.models.mistral5.config import from_consolidated
    mx.random.seed(seed)
    m = getattr(mistral5, name)(mistral5.ModelConfig.from_dict(
        from_consolidated(p or params())))
    m.update(tree_map_with_path(_value, m.parameters()))
    m.eval()
    mx.eval(m.parameters())
    return m


def model(p: dict | None = None):
    """The tiny text model, built directly."""
    return _built("Model", 5, p)


def tower(p: dict | None = None):
    """The tiny image tower, built directly."""
    return _built("ImageTower", 6, p)


def _vision(name: str, v: mx.array) -> dict:
    name = name.replace("vision_tower.vision_model.", "vision_encoder.")
    if name.endswith(("q_proj.weight", "k_proj.weight")):
        heads = params()["vision_encoder"]["num_attention_heads"]
        v = v.reshape(heads, 2, -1, v.shape[-1]).swapaxes(1, 2).reshape(
            v.shape)
    for ours, theirs in (("q_proj", "wq"), ("k_proj", "wk"),
                         ("v_proj", "wv"), ("o_proj", "wo"),
                         ("gate_proj", "w1"), ("down_proj", "w2"),
                         ("up_proj", "w3")):
        name = name.replace(ours, theirs)
    return {name: v.transpose(0, 3, 1, 2)
            if name.endswith("patch_conv.weight") else v}


def _layer(name: str, v: mx.array) -> dict:
    """The maker's tensors of one parameter `<block>.<rest>`."""
    block, rest = name.split(".", 1)
    slot, dense = SLOTS[int(block)]
    if dense is not None and rest.startswith("ffn"):
        slot = dense
    at = f"layers.{slot}."
    gdp = params()["gdp"]
    q = gdp["n_qk_heads"] * gdp["qk_head_dim"]
    cuts = [q, q + q * gdp["num_householder"]]
    if rest == "attention.qkv.weight":
        return {f"{at}attention.w{p}.weight": x
                for p, x in zip("qkv", mx.split(v, cuts))}
    if rest == "attention.conv.weight":
        return {f"{at}attention.{p}_conv1d.weight": x
                for p, x in zip("qkv", mx.split(v[..., 0], cuts))}
    if rest.startswith("ffn.experts."):
        fc, field = rest.split(".")[2:]
        w = {"fc1": "w1", "fc2": "w2"}[fc]
        return {f"{at}experts.{i}.{w}."
                + ("weight" if field == "weight" else "weight_scale"):
                x.view(mx.uint8) for i, x in enumerate(v)}
    if rest.startswith("ffn."):
        rest = f"ffn.{rest}" if dense is not None else rest[len("ffn."):]
    rest = {"attention.A_log": "attention.decay.A_log",
            "attention.dt_bias": "attention.decay.dt_bias",
            "attention.o_norm": "attention.o_norm.weight"}.get(rest, rest)
    if "_connection." in rest:
        rest = (rest.replace(".read_logit", ".reader.read_logit")
                .replace(".write_logit", ".writer.write_logit")
                .replace(".retention_logit",
                         ".writer.discount.retention_logit"))
    return {at + rest: v}


def tensors(m, p: dict | None = None) -> dict:
    """`m`'s parameters and the tower's as the maker's checkpoint holds
    them."""
    out: dict = {}
    for name, v in tree_flatten(tower(p).parameters()):
        out.update(_vision(name, v))
    base = "language_model.model."
    for name, v in tree_flatten(m.parameters()):
        if name.startswith(base + "layers."):
            made = _layer(name.removeprefix(base + "layers."), v)
            if _is_scaled(name):
                # off the E4M3 grid, by less than half a step: only a
                # loader that applies the scale gets the weight back
                (key, w), = made.items()
                made = {key: w + SCALE / 64,
                        key.replace(".weight", ".qscale_weight"): mx.full(
                            (w.shape[0], w.shape[1] // 32), SCALE)}
            out.update(made)
        elif name == "language_model.lm_head.weight":
            out["output.weight"] = v
        else:
            out[name.removeprefix(base).replace(
                "embed_tokens.", "tok_embeddings.")] = v
    # its drafting head, which the trunk's load drops
    out["mtp_linear.weight"] = mx.zeros((64, 128), mx.bfloat16)
    out["mtp_layers.0.attention_norm.weight"] = mx.ones((64,), mx.bfloat16)
    return out


def write(folder, m, p: dict | None = None) -> dict:
    """Write `m`, built on `p`, and the tower to `folder` as the maker ships
    them; -> their tensors."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "params.json").write_text(json.dumps(p or params()))
    ts = tensors(m, p)
    names = sorted(ts)
    index = {}
    for i, part in enumerate((names[::2], names[1::2]), 1):
        f = f"consolidated-0000{i}-of-00002.safetensors"
        mx.save_safetensors(str(folder / f), {k: ts[k] for k in part})
        index.update(dict.fromkeys(part, f))
    (folder / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": index}))
    return ts
