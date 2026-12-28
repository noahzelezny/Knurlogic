"""Mistral 5 held to the MAKER's arithmetic, not to mlx-vlm's.

`Maker` below is the forward pass of Mistral's vLLM fork (Apache-2.0),
vllm/models/mistral/mistral_large5/nvidia at commit 16916ca8d880, written in
numpy from that code: it reads the maker's tensor names and shares nothing
with the vendored modules. The source file of each step is named beside it;
docs/design/mistral5-audit.md has the lines and the verdicts. It was never
compared with a run of the maker's code, which needs CUDA.

FLOAT32. The maker's arithmetic without its bf16 roundings, in float64. A
float32 run of the same formula lands within a few float32 roundings of it
(measured: up to 3e-6 of the output's rms); EXACT is 2e-5.

BF16. Two correct bf16 implementations still differ where a float32 sum falls
next to a rounding boundary. The scale is the maker's own bf16 error: a
`spread` is rms(maker in bf16 - maker exact). An implementation that rounds at
the same places shares nearly all of that error (measured: up to 0.2
spreads); one that rounds somewhere else has an error of its own, about 0.7
spreads and up. BF16 is 0.5. `test_the_bf16_gate_sees_a_moved_rounding`
proves that the gate can fail.

The strict xfail is audit M1, kept off after a measurement on Nano. It fails by
the size its reason gives, and turns the suite red once the code is changed,
so the marker goes with the change.
"""
import copy

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
# mlx-lm binds its generation stream to the default device when it is first
# imported: here, not under the CPU fixture below, or every later test in the
# process generates on the CPU
pytest.importorskip("mlx_lm.generate")

from knurlogic.engine import register

register.register("mistral5")

from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.mistral5.attention import round_fp8
from mlx_lm.models.mistral5.config import ModelConfig, from_consolidated
from mlx_lm.models.mistral5.language import LanguageModel
from mlx_lm.models.mistral5.weights import sanitize_consolidated

#: rms(ours - maker) / rms(maker), float32 against float64
EXACT = 2e-5
#: rms(ours - maker in bf16) / rms(maker in bf16 - maker exact)
BF16 = 0.5
D, VOCAB, TOKENS = 128, 64, 21
DSA = {"topk": 8, "n_heads": 2, "head_dim": 128, "norm_eps": 1e-2,
       "fp8_indexer": True, "fp8_kv_cache": True}
PARAMS = {
    "dim": D, "hidden_dim": 256, "vocab_size": VOCAB, "n_heads": 2,
    "n_kv_heads": 1, "head_dim": 256, "n_layers": 7,
    # the eps values and the clamp are large enough for a test to see them
    "hybrid_layer_pattern": "M-M*EME", "norm_eps": 1e-2,
    "squared_relu_tanh_clamp_scale": 4.0, "max_position_embeddings": 4096,
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128,
            "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3,
            "decay": {"activation": "softplus", "lower_bound": None}},
    "dsa": DSA,
    "moe": {"num_experts": 8, "num_experts_per_tok": 3,
            "expert_latent_dim": 64, "expert_hidden_dim": 128,
            "routed_scale": 3.16, "router_bias_space": "score"},
    "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron",
            "is_moe": True, "shortcut_moe": True,
            "dsa": dict(DSA, fp8_kv_cache=False)},
    "residual": {"wide_residual": {"num_residuals": 3,
                                   "retention": {"max_forget": 0.1}}},
    "vision_encoder": {"hidden_size": 32, "intermediate_size": 64,
                       "num_attention_heads": 2, "num_hidden_layers": 1,
                       "patch_size": 4, "image_size": 32,
                       "spatial_merge_size": 2, "image_token_id": 10},
}


# ------------------------------------------------------------ number formats

def to_bf16(x):
    """Nearest bf16, ties to even, held in float32."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def to_fp8(y):
    """Nearest E4M3 in [-448, 448], ties to even: 4 significant bits down to
    2^-6, then steps of 2^-9."""
    step = np.exp2(np.maximum(np.frexp(y)[1] - 1, -6) - 3.0)
    return np.rint(y / step) * step


def fp8_scale(amax):
    """amax / 448 rounded up to a power of two on the float's bits
    (indexer.py:99-105, sparse_mqa_fp8_cache.py:54-59)."""
    bits = (np.asarray(amax, np.float32) / np.float32(448)).view(np.uint32)
    return ((bits + 0x7FFFFF) & 0x7F800000).view(np.float32)


def block_fp8(x, block):
    """x in FP8 with one scale per `block` values of the last axis."""
    b = x.reshape(*x.shape[:-1], -1, block)
    scale = fp8_scale(np.abs(b).max(-1, keepdims=True)).astype(x.dtype)
    inverse = np.where(scale == 0, 0, 1 / np.where(scale == 0, 1, scale))
    return (to_fp8(np.clip(b * inverse, -448, 448)) * scale).reshape(x.shape)


def mxfp4(packed, scale):
    """[out, in / 2] bytes, low nibble first, E2M1, times 2^(scale - 127)."""
    table = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = np.stack([packed & 15, packed >> 4], -1).reshape(len(packed), -1)
    value = table[codes & 7] * np.where(codes & 8, -1, 1)
    return value * np.repeat(np.exp2(scale.astype(np.float64) - 127), 32, -1)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------- the reference

class Maker:
    """The maker's sublayers over the maker's tensors, for one sequence.

    bf16      round where the maker rounds, float32 between; else no bf16
              rounding, float64 between
    act_fp8   the Blackwell kernels: inputs of every projection that ships a
              `qscale_weight`, and both expert inputs, in FP8 blocks of 32.
              Off is the maker's Hopper path (weights only)
    rounds_mix  off moves one rounding, to show that the gate sees it
    """

    def __init__(self, params, tensors, *, bf16, act_fp8=False,
                 rounds_mix=True):
        self.p, self.t = params, tensors
        self.act_fp8 = act_fp8
        self.wide = np.float32 if bf16 else np.float64
        self.r = to_bf16 if bf16 else (lambda x: x)
        self.mix = self.r if rounds_mix else (lambda x: x)
        self.eps = params["norm_eps"]

    def w(self, name):
        return self.t[name].astype(self.wide)

    def linear(self, name, x):
        w, scale = self.w(name + ".weight"), self.t.get(name + ".qscale_weight")
        if scale is not None:           # model.py:152-181
            s = np.repeat(scale, 32, -1).astype(self.wide)
            w = to_fp8(np.clip(w / s, -448, 448)) * s
            x = block_fp8(x, 32) if self.act_fp8 else x
        return self.r(x.astype(self.wide) @ w.T)

    def rms(self, x, weight):
        """wide_residual.py:76-81: mean of squares + eps, all in float32,
        rounded once after the weight."""
        x = x.astype(self.wide)
        return self.r(x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps)
                      * self.w(weight))

    def layer_norm(self, x, name, eps):
        x = x.astype(self.wide) - x.mean(-1, keepdims=True, dtype=self.wide)
        x = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
        return self.r(x * self.w(name + ".weight") + self.w(name + ".bias"))

    # ---- wide residual: wide_residual.py:176-196
    def read(self, streams, name):
        """streams [T, S, D] -> [T, D]: coefficients in the streams' dtype,
        the sum in float32, rounded to the weights' dtype by the norm."""
        c = self.r(sigmoid(self.w(name + "read_logit")))
        return self.mix((streams.astype(self.wide) * c[:, None]).sum(1))

    def write(self, streams, update, name):
        keep = 1 - self.p["residual"]["wide_residual"]["retention"][
            "max_forget"] * sigmoid(-self.w(name + "discount.retention_logit"))
        gain = 2 * sigmoid(self.w(name + "write_logit"))
        new = (update[:, None].astype(self.wide) * gain[:, None]
               + streams.astype(self.wide) * keep[:, None])
        return self.r(new)

    # ---- gated delta product: gdp.py, flash_linear_attention/ops
    def gdp_inputs(self, at, x):
        g = self.p["gdp"]
        h, n, dk, dv = (g["n_qk_heads"], g["num_householder"],
                        g["qk_head_dim"], g["v_head_dim"])
        out = []
        for proj, shape in (("q", (h, dk)), ("k", (h, n, dk)),
                            ("v", (h, n, dv))):
            y = self.linear(f"{at}w{proj}", x).astype(self.wide)
            taps = self.w(f"{at}{proj}_conv1d.weight")
            y = np.concatenate([np.zeros((3, y.shape[1])), y]).astype(self.wide)
            # gdp_decode_prep.py:102-107: oldest tap first, SiLU in float32
            acc = sum(y[i:i + len(x)] * taps[:, i] for i in range(4))
            out.append(self.r(acc / (1 + np.exp(-acc))).reshape(len(x), *shape))
        beta = sigmoid(self.linear(at + "w_beta", x).astype(self.wide))
        dt = (self.linear(at + "w_decay", x).astype(self.wide)
              + self.w(at + "decay.dt_bias"))
        # gdp.py:678-681; torch's softplus is linear above 20
        log_g = (-np.exp(self.w(at + "decay.A_log"))
                 * np.where(dt > 20, dt, np.log1p(np.exp(np.minimum(dt, 20)))))
        if (low := g["decay"]["lower_bound"]) is not None:
            log_g = np.maximum(log_g, low)
        return *out, beta.reshape(len(x), h, n), log_g.astype(self.wide)

    def unit(self, x):
        """l2norm.py:97-99: eps joins the SUM of squares."""
        x = x.astype(self.wide)
        return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)

    def recurrent(self, q, k, v, beta, log_g):
        """fused_recurrent.py:123-150: a token decays the state once, applies
        its updates, then reads. Everything in float32 but the stored read."""
        q, k = self.unit(q) * q.shape[-1] ** -0.5, self.unit(k)
        state = np.zeros((q.shape[1], v.shape[-1], q.shape[-1]), self.wide)
        out = []
        for t in range(len(q)):
            state = state * np.exp(log_g[t])[:, None, None]
            for j in range(k.shape[2]):
                key = k[t, :, j]
                delta = v[t, :, j] - np.einsum("hvk,hk->hv", state, key)
                delta = delta * beta[t, :, j, None]
                state = state + delta[..., None] * key[:, None]
            out.append(self.r(np.einsum("hvk,hk->hv", state, q[t])))
        return np.stack(out)

    def chunked(self, q, k, v, beta, log_g):
        """chunk.py: the updates laid out as steps (gdp.py:122-147), 64 a
        tile, with the bf16 stores of the five kernels."""
        r, (T, h, n, dk) = self.r, k.shape
        steps, tile = T * n, 64
        qs, gs = np.zeros((steps, h, dk), self.wide), np.zeros((steps, h), self.wide)
        qs[n - 1::n], gs[::n] = r(self.unit(q)), log_g
        ks = r(self.unit(k)).swapaxes(1, 2).reshape(steps, h, dk)
        vs = v.swapaxes(1, 2).reshape(steps, h, -1).astype(self.wide)
        bs = beta.swapaxes(1, 2).reshape(steps, h)
        out = np.zeros_like(vs)
        for i in range(h):
            state = np.zeros((vs.shape[-1], dk), self.wide)
            for a in range(0, steps, tile):
                s = slice(a, a + tile)
                key, val, b = ks[s, i], vs[s, i], bs[s, i][:, None]
                g = np.cumsum(gs[s, i])
                ratio = np.exp(np.minimum(g[:, None] - g, 0))
                # chunk_scaled_dot_kkt.py:83-95, solve_tril.py
                lower = np.tril((key @ key.T) * ratio * b, -1)
                inv = r(np.linalg.inv(np.eye(len(g)) + lower))
                # wy_fast.py:80-97
                gain = np.exp(g)[:, None]
                u, w = r(inv @ r(val * b)), r(inv @ r(key * b * gain))
                # chunk_delta_h.py:208-294: h is stored rounded, carried whole
                held = r(state)
                new = (u - w @ held.T).astype(self.wide)
                # chunk_o.py:107-135
                read = np.tril((qs[s, i] @ key.T) * ratio)
                out[s, i] = r(((qs[s, i] @ held.T) * gain + r(read) @ r(new))
                              * dk ** -0.5)
                state = (state * np.exp(g[-1])
                         + r(new * np.exp(g[-1] - g)[:, None]).T @ key)
        return out[n - 1::n]

    def gdp(self, at, x, *, chunked=False):
        parts = self.gdp_inputs(at, x)
        y = (self.chunked if chunked else self.recurrent)(*parts)
        # layernorm.py:367-393: gate, then one RMS per value head, then the
        # weight, rounded once
        gate = self.linear(at + "wo_gate", x).astype(self.wide)
        y = y.reshape(len(x), -1) * (gate * sigmoid(gate))
        y = y.reshape(len(x), -1, self.p["gdp"]["v_head_dim"])
        y = y / np.sqrt((y * y).mean(-1, keepdims=True) + self.eps)
        y = self.r(y.reshape(len(x), -1) * self.w(at + "o_norm.weight"))
        return self.linear(at + "wo", y)

    # ---- sparse MQA: indexer.py, sparse_mqa_triton.py
    def index_scores(self, at, x, dsa):
        """[T, T]: how much token t wants key s (indexer.py:657-683)."""
        h, dim, eps = dsa["n_heads"], dsa["head_dim"], dsa["norm_eps"]
        q = self.linear(at + "wq_b", self.layer_norm(x, at + "q_input_norm", eps))
        q = q.reshape(len(x), h, dim)
        k = self.layer_norm(self.linear(at + "wk", x), at + "k_norm", eps)
        if dsa.get("fp8_indexer", True):    # configs/mistral.py:605
            q, k = block_fp8(q, dim), block_fp8(k, dim)
        w = self.linear(at + "weights_proj", x) * dim ** -0.5 * h ** -0.5
        hits = np.maximum(np.einsum("thd,sd->ths", q, k), 0)
        return (hits * w[..., None]).sum(1)

    def mqa(self, at, x, dsa):
        h, dim = self.p["n_heads"], self.p["head_dim"]
        q = self.linear(at + "wq", x).reshape(len(x), h, dim).astype(self.wide)
        k, v = self.linear(at + "wk", x), self.linear(at + "wv", x)
        if dsa["fp8_kv_cache"]:             # sparse_mqa_fp8_cache.py:52-66
            k, v = block_fp8(k, 128), block_fp8(v, 128)
        scores = self.index_scores(at + "indexer.", x, dsa)
        out = []
        for t in range(len(x)):
            ids = np.argsort(-scores[t, :t + 1], kind="stable")[:dsa["topk"]]
            logits = (q[t] @ k[ids].T) * dim ** -0.5
            p = np.exp(logits - logits.max(-1, keepdims=True))
            # :118 rounds p before V; the denominator keeps float32
            out.append(self.r((self.r(p) @ v[ids]) / p.sum(-1, keepdims=True)))
        return self.linear(at + "wo", np.stack(out).reshape(len(x), -1))

    # ---- feed forward: mlp.py:32-35, moe.py
    def clamp(self, x):
        limit = self.p["squared_relu_tanh_clamp_scale"]
        return limit * np.tanh(x.astype(self.wide) / limit)

    def dense(self, at, x):
        """Squares in float32, rounds after."""
        y = np.maximum(self.clamp(self.linear(at + "w1", x)), 0)
        return self.linear(at + "w2", self.r(y * y))

    def route(self, at, x):
        """moe.py:72-96: the bias picks experts, it never weighs them."""
        moe = self.p["moe"]
        logits = x.astype(self.wide) @ self.w(at + "gate.weight").T
        keys = (logits if moe.get("router_bias_space", "score") == "logit"
                else sigmoid(logits)) + self.w(at + "router_biases")
        ids = np.argsort(-keys, axis=-1, kind="stable")[
            :, :moe["num_experts_per_tok"]]
        w = sigmoid(np.take_along_axis(logits, ids, -1))
        return ids, w / w.sum(-1, keepdims=True) * moe["routed_scale"]

    def routed(self, at, x):
        """x: the normed input of the gate and of the down projection."""
        ids, weights = self.route(at, x)
        latent = self.linear(at + "routed_expert_down_proj", x)
        fp8 = (lambda y: block_fp8(y, 32)) if self.act_fp8 else (lambda y: y)
        out = np.zeros_like(latent, self.wide)
        for t, i in np.ndindex(ids.shape):
            up, down = (mxfp4(self.t[f"{at}experts.{ids[t, i]}.{m}.weight"],
                              self.t[f"{at}experts.{ids[t, i]}.{m}.weight_scale"])
                        .astype(self.wide) for m in ("w1", "w2"))
            y = self.r(up @ fp8(latent[t]))
            # moe.py:195-199: rounds the clamp, then squares
            y = self.r(np.maximum(self.r(self.clamp(y)), 0) ** 2)
            out[t] += self.r(down @ fp8(y)) * weights[t, i]
        y = self.rms(self.r(out), at + "routed_expert_norm.weight")
        return self.linear(at + "routed_expert_up_proj", y)

    # ---- the trunk: model.py:447-685, 783-830
    def trunk(self, ids):
        x = self.t["tok_embeddings.weight"][ids]
        s = np.repeat(x[:, None], 3, 1)
        pattern, i = self.p["hybrid_layer_pattern"], 0
        while i < len(pattern):
            at, before = f"layers.{i}.", s
            x = self.rms(self.read(s, at + "attention_connection.reader."),
                         at + "attention_norm.weight")
            y = (self.gdp(at + "attention.", x, chunked=self.r is to_bf16)
                 if pattern[i] == "M"
                 else self.mqa(at + "attention.", x, self.p["dsa"]))
            s = self.write(s, y, at + "attention_connection.writer.")
            i += 1
            if pattern[i:i + 1] not in ("-", "E"):
                continue
            ffn = f"layers.{i}."
            x = self.rms(self.read(s, ffn + "ffn_connection.reader."),
                         ffn + "ffn_norm.weight")
            if pattern[i] == "-":
                y = self.dense(ffn + "ffn.ffn.", x)
            else:
                # the routed branch reads what the mixer read, and its tensors
                # sit on the mixer's slot
                short = self.rms(self.read(before, at + "shortcut_moe_reader."),
                                 at + "shortcut_moe_pre_norm.weight")
                y = (self.routed(at, short).astype(self.wide)
                     + self.dense(at + "shared_experts.", x))
            s = self.write(s, y, ffn + "ffn_connection.writer.")
            i += 1
        return self.rms(self.read(s, "wide_residual_readout."), "norm.weight")

    def logits(self, hidden):
        return hidden.astype(self.wide) @ self.w("output.weight").T

    # ---- the MTP block: mtp.py:167-192, 273-297
    def mtp(self, embeds, hidden):
        """On the maker's compiled norm kernels (csrc/layernorm_kernels.cu),
        which round a sum before they norm it."""
        at, dsa = "mtp_layers.0.", self.p["mtp"]["dsa"]
        x = self.linear("mtp_linear", np.concatenate(
            [self.rms(embeds, "mtp_norm_e.weight"),
             self.rms(hidden, "mtp_norm_h.weight")], -1))
        y = self.mqa(at + "attention.", self.rms(x, at + "attention_norm.weight"),
                     dsa)
        total = self.r(x.astype(self.wide) + y)
        normed = self.rms(total, at + "ffn_norm.weight")
        routed = (self.rms(x, at + "shortcut_moe_pre_norm.weight")
                  if self.p["mtp"]["shortcut_moe"] else normed)
        y = self.r(self.routed(at, routed).astype(self.wide)
                   + self.dense(at + "shared_experts.", normed))
        return self.rms(self.r(total.astype(self.wide) + y), "mtp_norm.weight")


# ----------------------------------------------------- a tiny maker checkpoint

class Tensors(dict):
    """Random sublayers under the maker's names, bf16-exact, with
    `qscale_weight` exactly where the released Nano ships it."""

    def __init__(self, params, seed):
        super().__init__()
        self.p, self.rng = params, np.random.default_rng(seed)

    def put(self, name, value):
        self[name] = to_bf16(value)

    def weight(self, name, rows, cols, fp8=False):
        value = self.rng.normal(size=(rows, cols)) * cols ** -0.5
        self.put(name + ".weight", value)
        if fp8:
            blocks = np.abs(self[name + ".weight"]).reshape(rows, -1, 32)
            self[name + ".qscale_weight"] = fp8_scale(blocks.max(-1))

    def norm(self, name, size):
        self.put(name + ".weight", 1 + 0.1 * self.rng.normal(size=size))

    def attention(self, at, dsa):
        head = self.p["head_dim"]
        wide = self.p["n_heads"] * head
        for name, rows, cols in (("wq", wide, D), ("wk", head, D),
                                 ("wv", head, D), ("wo", D, wide)):
            self.weight(at + name, rows, cols, fp8=True)
        h, dim, ix = dsa["n_heads"], dsa["head_dim"], at + "indexer."
        self.weight(ix + "wq_b", h * dim, D, fp8=True)
        self.weight(ix + "wk", dim, D)
        self.weight(ix + "weights_proj", h, D)
        for name, size in (("q_input_norm", D), ("k_norm", dim)):
            self.norm(ix + name, size)
            self.put(ix + name + ".bias", 0.1 * self.rng.normal(size=size))

    def gdp(self, at):
        g = self.p["gdp"]
        h, n = g["n_qk_heads"], g["num_householder"]
        qk, val = h * g["qk_head_dim"], h * g["v_head_dim"]
        for name, rows in (("wq", qk), ("wk", qk * n), ("wv", val * n),
                           ("wo_gate", val), ("w_beta", h * n), ("w_decay", h)):
            self.weight(at + name, rows, D)
        self.weight(at + "wo", D, val)
        for name, rows in (("q", qk), ("k", qk * n), ("v", val * n)):
            self.put(f"{at}{name}_conv1d.weight", self.rng.normal(size=(rows, 4)))
        self.norm(at + "o_norm", val)
        # one head decays slowly, the next past Flash's floor of -20
        self.put(at + "decay.A_log", np.resize([-3.0, 3.5], h))
        self.put(at + "decay.dt_bias", self.rng.normal(size=h))

    def ffn(self, at, hidden):
        self.weight(at + "w1", hidden, D, fp8=True)
        self.weight(at + "w2", D, hidden, fp8=True)

    def moe(self, at):
        moe = self.p["moe"]
        latent, hidden = moe["expert_latent_dim"], moe["expert_hidden_dim"]
        self.weight(at + "gate", moe["num_experts"], D)
        self.weight(at + "routed_expert_down_proj", latent, D)
        self.weight(at + "routed_expert_up_proj", D, latent)
        self.norm(at + "routed_expert_norm", latent)
        self.ffn(at + "shared_experts.", hidden)
        self[at + "router_biases"] = (
            0.3 * self.rng.normal(size=moe["num_experts"])).astype(np.float32)
        for e in range(moe["num_experts"]):
            for m, rows, cols in (("w1", hidden, latent), ("w2", latent, hidden)):
                name = f"{at}experts.{e}.{m}.weight"
                self[name] = self.rng.integers(
                    0, 256, (rows, cols // 2), np.uint8)
                self[name + "_scale"] = self.rng.integers(
                    121, 124, (rows, cols // 32), np.uint8)

    def connection(self, at):
        for name in ("reader.read_logit", "writer.write_logit",
                     "writer.discount.retention_logit"):
            self.put(at + name, self.rng.normal(size=3))

    def slot(self, i, kind):
        at = f"layers.{i}."
        if kind in "M*":
            self.connection(at + "attention_connection.")
            self.norm(at + "attention_norm", D)
            if kind == "M":
                self.gdp(at + "attention.")
            else:
                self.attention(at + "attention.", self.p["dsa"])
            return
        self.connection(at + "ffn_connection.")
        self.norm(at + "ffn_norm", D)
        if kind == "-":
            self.ffn(at + "ffn.ffn.", self.p["hidden_dim"])
        else:
            mixer = f"layers.{i - 1}."
            self.moe(mixer)
            self.norm(mixer + "shortcut_moe_pre_norm", D)
            self.put(mixer + "shortcut_moe_reader.read_logit",
                     self.rng.normal(size=3))

    def head(self):
        at, mtp = "mtp_layers.0.", self.p["mtp"]
        for name in ("mtp_norm", "mtp_norm_e", "mtp_norm_h",
                     at + "attention_norm", at + "ffn_norm"):
            self.norm(name, D)
        self.weight("mtp_linear", D, 2 * D, fp8=True)
        self.attention(at + "attention.", mtp["dsa"])
        self.moe(at)
        if mtp["shortcut_moe"]:
            self.norm(at + "shortcut_moe_pre_norm", D)


def maker_tensors(params, seed=7):
    """The whole checkpoint, language model and MTP head."""
    t = Tensors(params, seed)
    for name in ("tok_embeddings", "output"):
        t.put(name + ".weight", t.rng.normal(size=(params["vocab_size"], D)))
    t.norm("norm", D)
    t.put("wide_residual_readout.read_logit", t.rng.normal(size=3))
    for i, kind in enumerate(params["hybrid_layer_pattern"]):
        t.slot(i, kind)
    t.head()
    return dict(t)


def to_mlx(tensors, dtype):
    """As a loader hands them over: the trunk in `dtype`, scales, biases and
    packed experts in their own."""
    own = ("qscale_weight", "router_biases")
    return {k: mx.array(v) if v.dtype == np.uint8 or k.endswith(own)
            else mx.array(v).astype(dtype) for k, v in tensors.items()}


def ours(params, tensors, dtype):
    """The vendored language model, filled through its own `sanitize`."""
    config = ModelConfig.from_dict(from_consolidated(copy.deepcopy(params)))
    model = LanguageModel(config.text_config)
    weights = sanitize_consolidated(to_mlx(tensors, dtype), config)
    model.load_weights([(k.removeprefix("language_model."), v)
                        for k, v in weights.items()], strict=True)
    model.eval()
    return model


metal = pytest.mark.skipif(
    not mx.metal.is_available(), reason="bf16 is held on the Metal kernels")


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def as_np(x):
    return np.array(x.astype(mx.float32))


# --------------------------------------------------------------- the sublayers

@pytest.fixture(params=["nano", "flash"])
def params(request):
    """The two released settings: bias on scores and no decay floor; bias on
    logits and a floor of -20."""
    p = copy.deepcopy(PARAMS)
    if request.param == "flash":
        p["gdp"]["decay"]["lower_bound"] = -20.0
        p["moe"]["router_bias_space"] = "logit"
    return p


@pytest.fixture
def cpu():
    was = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(was)


def _x(tokens=TOKENS, width=D, seed=1):
    return to_bf16(np.random.default_rng(seed).normal(size=(tokens, width)))


def _decode(layer, x, cache):
    return mx.concatenate([layer(x[:, i:i + 1], cache)
                           for i in range(x.shape[1])], axis=1)


def _ours_scores(layer, x):
    keys = layer.indexer.keys(x)[:, None]
    return layer.indexer(x, keys)


def _wide_read(lm, x):
    """x [1, 3T, D] as three streams -> the first block's normed read."""
    block = lm.layers[0]
    streams = x.reshape(-1, 3, D)[None]
    return block.attention_norm(block.attention_connection(streams))


def _wide_write(lm, x):
    streams = x.reshape(-1, 3, D)[None]
    return lm.layers[0].attention_connection.write(streams, streams[:, :, 0])


MIXER, CONNECTION = "layers.3.attention.", "layers.0.attention_connection."
SUBLAYERS = {
    "wide read and norm": (
        lambda m, x: m.rms(m.read(x.reshape(-1, 3, D), CONNECTION + "reader."),
                           "layers.0.attention_norm.weight"),
        _wide_read),
    "wide write": (
        lambda m, x: m.write(x.reshape(-1, 3, D), x[::3], CONNECTION + "writer."),
        _wide_write),
    "gdp prefill": (
        lambda m, x: m.gdp("layers.0.attention.", x, chunked=m.r is to_bf16),
        lambda lm, x: lm.layers[0].attention(x, ArraysCache(2))),
    "gdp decode": (
        lambda m, x: m.gdp("layers.0.attention.", x),
        lambda lm, x: _decode(lm.layers[0].attention, x, ArraysCache(2))),
    "index scores": (
        lambda m, x: m.index_scores(MIXER + "indexer.", x, m.p["dsa"]),
        lambda lm, x: _ours_scores(lm.layers[2].attention, x)),
    "mqa prefill": (
        lambda m, x: m.mqa(MIXER, x, m.p["dsa"]),
        lambda lm, x: lm.layers[2].attention(x, KVCache())),
    "mqa decode": (
        lambda m, x: m.mqa(MIXER, x, m.p["dsa"]),
        lambda lm, x: _decode(lm.layers[2].attention, x, KVCache())),
    "dense ffn": (
        lambda m, x: m.dense("layers.1.ffn.ffn.", x),
        lambda lm, x: lm.layers[0].ffn(x)),
    # the sum of both branches: float32 until the residual write
    "shortcut moe": (
        lambda m, x: (m.routed("layers.3.", m.rms(
            x[::-1], "layers.3.shortcut_moe_pre_norm.weight")).astype(m.wide)
            + m.dense("layers.3.shared_experts.", x)),
        lambda lm, x: lm.layers[2].ffn(x, x[:, ::-1])),
}


def _sublayer(name, params, dtype, *, tokens=TOKENS, **maker):
    """(ours, the maker's at `dtype`, the maker's exact) for one sublayer."""
    tensors, x = maker_tensors(params), _x(tokens)
    theirs, mine = SUBLAYERS[name]
    ref = theirs(Maker(params, tensors, bf16=dtype == mx.bfloat16, **maker), x)
    exact = theirs(Maker(params, tensors, bf16=False, **maker), x)
    got = as_np(mine(ours(params, tensors, dtype), mx.array(x)[None].astype(dtype)))
    return got.reshape(ref.shape), ref, exact


def _spreads(got, ref, exact):
    return rms(got - ref) / rms(ref - exact)


def _all_keys(params):
    """Every token attended: the indexer has no say."""
    params["dsa"]["topk"] = 1024
    return params


@pytest.mark.parametrize("name", SUBLAYERS)
def test_sublayer_float32(cpu, params, name):
    got, ref, _ = _sublayer(name, params, mx.float32)
    assert rms(got - ref) < EXACT * rms(ref)


@metal
@pytest.mark.parametrize("name", [
    "wide read and norm", "wide write", "gdp prefill", "mqa prefill",
    "dense ffn", "shortcut moe"])
def test_sublayer_bf16(params, name):
    """The kernels the live path takes."""
    assert _spreads(*_sublayer(name, _all_keys(params), mx.bfloat16)) < BF16


@metal
def test_the_bf16_gate_sees_a_moved_rounding(params):
    """The gate fails when one rounding moves: here the read's sum, which the
    maker rounds before the norm (wide_residual.py:77)."""
    got, _, exact = _sublayer("wide read and norm", params, mx.bfloat16)
    _, moved, _ = _sublayer("wide read and norm", params, mx.bfloat16,
                            rounds_mix=False)
    assert _spreads(got, moved, exact) > BF16


def test_fp8_rounding():
    """round_fp8 against the maker's bit rule, over the scales' whole range,
    a block at exactly 448 * 2^n, and a zero block."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4096, 32)) * np.exp2(rng.integers(-40, 40, (4096, 1)))
    x[0], x[1] = 448 * 2.0 ** -7, 0
    x = x.astype(np.float32)
    np.testing.assert_array_equal(np.array(round_fp8(mx.array(x))),
                                  block_fp8(x, 32))


# --------------------------------------------------- the trunk and the head

def _trunks(params, dtype, *, draw=0, **maker):
    tensors = maker_tensors(params)
    ids = np.random.default_rng(draw).integers(0, VOCAB, TOKENS)
    logits = [m.logits(m.trunk(ids)) for m in (
        Maker(params, tensors, bf16=b, **maker)
        for b in (dtype == mx.bfloat16, False))]
    model = ours(params, tensors, dtype)
    return as_np(model(mx.array(ids)[None], cache=model.make_cache()))[0], *logits


def test_trunk_float32(cpu, params):
    got, ref, _ = _trunks(params, mx.float32)
    assert rms(got - ref) < EXACT * rms(ref)


def _median_spreads(run, params, **maker):
    """The median over seven inputs. One value on a rounding boundary early on
    grows through the sublayers after it, to half a spread or to other experts
    for a token; a rounding in another place shows on every input."""
    return np.median([_spreads(*run(params, mx.bfloat16, draw=i, **maker))
                      for i in range(7)])


@metal
def test_trunk_bf16(params):
    assert _median_spreads(_trunks, _all_keys(params)) < BF16


def _heads(params, dtype, *, draw=0, **maker):
    from mlx_lm.models.mistral5 import language

    from knurlogic.engine.families.mistral5.heads.mistral5 import Mistral5Head
    tensors, e, h = maker_tensors(params), _x(seed=2 * draw), _x(seed=2 * draw + 1)
    head = Mistral5Head(ours(params, tensors, dtype), language)
    head.load_weights({k: v for k, v in to_mlx(tensors, dtype).items()
                       if k.startswith("mtp_")})
    got = head.m(*(mx.array(v)[None].astype(dtype) for v in (e, h)), KVCache())
    ref, exact = (Maker(params, tensors, bf16=b, **maker).mtp(e, h)
                  for b in (dtype == mx.bfloat16, False))
    return as_np(got)[0], ref, exact


@pytest.fixture(params=[True, False], ids=["shortcut", "no shortcut"])
def head_params(request, params):
    params["mtp"]["shortcut_moe"] = request.param
    return params


def test_mtp_float32(cpu, head_params):
    got, ref, _ = _heads(head_params, mx.float32)
    assert rms(got - ref) < EXACT * rms(ref)


@metal
def test_mtp_bf16(head_params):
    head_params["mtp"]["dsa"]["topk"] = 1024
    assert _median_spreads(_heads, head_params) < BF16


# ------------------------------------ settings the released sizes do not show

def test_decay_floor(cpu, params):
    """At -20 the floor changes nothing a float32 output can hold; at -1 it
    does."""
    params["gdp"]["decay"]["lower_bound"] = -1.0
    got, ref, _ = _sublayer("gdp prefill", params, mx.float32)
    assert rms(got - ref) < EXACT * rms(ref)


def test_gdp_eps_joins_the_sum_of_squares(cpu, params):
    """On inputs so small that 1e-6 is a hundredth of q's and k's squared
    length; eps on the mean would be 128 times that."""
    tensors, x = maker_tensors(params), _x() * 2.0 ** -10
    ref = Maker(params, tensors, bf16=False).gdp("layers.0.attention.", x)
    got = ours(params, tensors, mx.float32).layers[0].attention(
        mx.array(x)[None], ArraysCache(2))
    assert rms(as_np(got)[0] - ref) < EXACT * rms(ref)


# ------------------------------------- the audit's mismatches, M1 kept off

@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="audit M1: 4-5% of the output's rms; ours rounds only the weights")
@pytest.mark.parametrize("name", ["mqa prefill", "dense ffn", "shortcut moe"])
def test_projection_inputs_are_fp8(cpu, name):
    """What the checkpoint declares and the maker's Blackwell kernels do. The
    tests above hold ours to the maker's Hopper kernels."""
    got, ref, _ = _sublayer(name, _all_keys(copy.deepcopy(PARAMS)), mx.float32,
                            act_fp8=True)
    assert rms(got - ref) < EXACT * rms(ref)


@metal
def test_index_scores_bf16(params):
    """Closer than a spread can see: the scores themselves are float32."""
    got, ref, _ = _sublayer("index scores", params, mx.bfloat16)
    assert rms(got - ref) < EXACT * rms(ref)


@metal
def test_attention_bf16_past_one_tile(params):
    _all_keys(params)["dsa"]["fp8_kv_cache"] = False
    assert _spreads(*_sublayer(
        "mqa prefill", params, mx.bfloat16, tokens=100)) < BF16


@metal
def test_gdp_decode_bf16(params):
    assert _spreads(*_sublayer("gdp decode", params, mx.bfloat16)) < BF16


def test_absent_fp8_indexer(cpu, params):
    del params["dsa"]["fp8_indexer"]
    got, ref, _ = _sublayer("index scores", params, mx.float32)
    assert rms(got - ref) < EXACT * rms(ref)
