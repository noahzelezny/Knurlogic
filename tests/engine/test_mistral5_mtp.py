"""Mistral 5's MTP head: read from the maker's shards, and drafting with it
gives the tokens plain decoding gives.

A tiny random trunk with every sublayer type (M5.params) and a head
written as the maker writes it: `mtp_*` tensors spread over the shards, FP8
weights beside their `qscale_weight`, MXFP4 experts as bytes. On the CPU.
Vocabulary 8, so a random head is rejected often and right sometimes.
"""
import json

import pytest
from mlx import nn

mx = pytest.importorskip("mlx.core")
# mlx-lm binds its generation stream to the default device when it is first
# imported: here, not under the CPU fixture below, or every later test in the
# process generates on the CPU
pytest.importorskip("mlx_lm.generate")

import test_batch_drafting as TB

from knurlogic.engine import mtp
from knurlogic.engine.mtp import binding, caches, registry
from knurlogic.engine.mtp.capture import capture_input
from knurlogic.engine.mtp.head_base import ChainHead
from tests.support import mistral5_checkpoint as M5

VOCAB = 8
TOKENS = 72
D = 64
#: the head's weights the maker ships in FP8, each beside a `qscale_weight`
FP8 = ("mtp_linear", "mtp_layers.0.attention.wq", "mtp_layers.0.attention.wk",
       "mtp_layers.0.attention.wv", "mtp_layers.0.attention.wo",
       "mtp_layers.0.attention.indexer.wq_b",
       "mtp_layers.0.shared_experts.w1", "mtp_layers.0.shared_experts.w2")


@pytest.fixture(autouse=True)
def _cpu():
    was = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(was)


@pytest.fixture
def params():
    return dict(M5.params(), vocab_size=VOCAB)


@pytest.fixture(autouse=True)
def _one_draft(monkeypatch):
    """The head itself, not the family's three-draft chain of it."""
    monkeypatch.setenv("KNURLOGIC_MTP_CHAIN", "1")


def _trunk(params):
    """A trunk whose next token hangs on its history: strong mixers and a
    slow decay. As initialized, its greedy output cycles over a few tokens,
    whatever its recurrent state holds."""
    from knurlogic.engine import register
    register.register("mistral5")
    from mlx_lm.models.mistral5 import Model, ModelConfig
    from mlx_lm.models.mistral5.config import from_consolidated
    mx.random.seed(13)
    model = Model(ModelConfig.from_dict(from_consolidated(params)))
    model.set_dtype(mx.float32)
    core = model.language_model
    core.model.embed_tokens.weight = mx.random.normal((VOCAB, D))
    core.lm_head.weight = mx.random.normal((VOCAB, D))
    for layer in model.layers:
        layer.attention.wo.weight = layer.attention.wo.weight * 16
        if layer.is_linear:
            layer.attention.dt_bias = layer.attention.dt_bias - 4
        if hasattr(layer.ffn, "router_biases"):
            layer.ffn.router_biases = mx.random.normal((4,)) * 0.5
    model.eval()
    mx.eval(model.parameters())
    return model


def _maker_tensors(params) -> dict:
    """A random head under the maker's names (as in the released Nano)."""
    mx.random.seed(5)
    moe, dsa = params["moe"], params["mtp"]["dsa"]
    n, h, lat = (moe["num_experts"], moe["expert_hidden_dim"],
                 moe["expert_latent_dim"])
    width, hd = params["n_heads"] * params["head_dim"], params["head_dim"]
    iw = dsa["n_heads"] * dsa["head_dim"]
    at, one = "mtp_layers.0.attention.", "mtp_layers.0."
    shapes = {"mtp_linear": (D, 2 * D),
              at + "wq": (width, D), at + "wk": (hd, D), at + "wv": (hd, D),
              at + "wo": (D, width), at + "indexer.wq_b": (iw, D),
              at + "indexer.wk": (dsa["head_dim"], D),
              at + "indexer.weights_proj": (dsa["n_heads"], D),
              one + "gate": (n, D),
              one + "routed_expert_down_proj": (lat, D),
              one + "routed_expert_up_proj": (D, lat),
              one + "shared_experts.w1": (h, D),
              one + "shared_experts.w2": (D, h)}
    norms = {"mtp_norm": D, "mtp_norm_e": D, "mtp_norm_h": D,
             one + "attention_norm": D, one + "ffn_norm": D,
             one + "routed_expert_norm": lat,
             at + "indexer.q_input_norm": D,
             at + "indexer.k_norm": dsa["head_dim"]}
    if params["mtp"]["shortcut_moe"]:
        norms[one + "shortcut_moe_pre_norm"] = D
    w = {f"{k}.weight": mx.random.normal(s) * s[1] ** -0.5
         for k, s in shapes.items()}
    w |= {f"{k}.weight": 1 + 0.1 * mx.random.normal((s,))
          for k, s in norms.items()}
    w |= {f"{k}.bias": mx.zeros((norms[k],)) for k in norms if "indexer" in k}
    w = {k: v.astype(mx.bfloat16) for k, v in w.items()}
    w[one + "router_biases"] = mx.random.normal((n,)) * 0.5
    for k in FP8:
        out, width_in = w[f"{k}.weight"].shape
        w[f"{k}.qscale_weight"] = mx.full((out, width_in // 32), 2.0 ** -9)
    for i in range(n):
        for name, shape in (("w1", (h, lat)), ("w2", (lat, h))):
            q, s = mx.quantize(mx.random.normal(shape) * shape[1] ** -0.5,
                               bits=4, group_size=32, mode="mxfp4")
            w[f"{one}experts.{i}.{name}.weight"] = q.view(mx.uint8)
            w[f"{one}experts.{i}.{name}.weight_scale"] = s
    return w


def _maker_folder(d, w: dict):
    """`w` over two consolidated shards, beside trunk tensors."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "params.json").write_text(json.dumps(M5.params()))
    keys = sorted(w)
    for i in range(2):
        shard = {k: w[k] for k in keys[i::2]}
        shard[f"layers.{i}.attention_norm.weight"] = mx.ones((D,))
        mx.save_safetensors(
            str(d / f"consolidated-0000{i + 1}-of-00002.safetensors"), shard)
    return d


def _head(model, params, d):
    return registry.load_head(
        model, model_path=_maker_folder(d, _maker_tensors(params)))[0]


def _prompts(rows):
    mx.random.seed(3)
    return [mx.random.randint(0, VOCAB, (n,)).tolist()
            for n in (37, 9, 70)[:rows]]


def _generate(cls, *a, prompts, **kw):
    return TB._run(cls(*a, prefill_step_size=16,
                       stream=mx.default_stream(mx.cpu), **kw),
                   prompts, TOKENS)


# ------------------------------------------------------------- drafting

@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("shortcut", [True, False])
@pytest.mark.parametrize("space", ["score", "logit"])
def test_drafting_gives_the_plain_tokens(params, tmp_path, monkeypatch, space,
                                         shortcut, rows, k):
    from mlx_lm.generate import BatchGenerator

    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    monkeypatch.setenv("KNURLOGIC_MTP_CHAIN", str(k))
    params["moe"] = dict(params["moe"], router_bias_space=space)
    params["mtp"] = dict(params["mtp"], shortcut_moe=shortcut)
    model = _trunk(params)
    model.set_dtype(mx.bfloat16)
    head = _head(model, params, tmp_path)
    prompts = _prompts(rows)
    # each row alone: in bf16, mlx-lm's padded batch prefill rounds otherwise
    plain = [_generate(BatchGenerator, model, prompts=[p])[0]
             for p in prompts]
    # not a loop, which would hide a corrupted state
    assert all(len(p) == TOKENS
               and len({tuple(p[i:i + 4]) for i in range(TOKENS)}) > 50
               for p in plain)
    stats: dict = {}
    assert _generate(MTPBatchGenerator, model, head, stats=stats,
                     prompts=prompts) == plain
    # both verdicts happened
    assert 0 < stats["accepted"] < stats["steps"] * k


# ------------------------------------------------------------- rollback

def _fed(model, rows):
    """The trunk's caches after prompts of different lengths, merged as the
    batch engine merges them."""
    from mlx_lm.generate import _merge_caches
    each = []
    for p in _prompts(rows):
        c = model.make_cache()
        model(mx.array([p]), cache=c)
        each.append(c)
    return each[0] if rows == 1 else _merge_caches(each)


@pytest.mark.parametrize("rows", [1, 3])
def test_the_trunk_reassigns_its_state(params, rows):
    """What the manifest's cache_semantics "record" builds on: a snapshot
    that copies nothing survives the forward after it."""
    model = _trunk(params)
    assert registry.records(model)
    cache = _fed(model, rows)
    before = [mx.array(x) for c in cache for x in getattr(c, "cache", ())]
    ids = mx.full((rows, 2), 3)

    def advance():
        mx.eval(model(ids, cache=cache))
    assert caches.check_snapshot_semantics(cache, advance)
    after = [x for c in cache for x in getattr(c, "cache", ())]
    assert before and not any(mx.array_equal(a, b).item()
                              for a, b in zip(before, after))
    assert registry.resolve(model).cache_semantics != "copy"


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_a_rejected_block_leaves_no_trace(params, rows, keep):
    """Verify four tokens, reject all but `keep`, replay those: the next
    logits are those of a trunk that never saw the others, bit for bit."""
    model = _trunk(params)
    ids = mx.random.randint(0, VOCAB, (rows, 4))
    nxt = mx.full((rows, 1), 5)
    cache, fresh = _fed(model, rows), _fed(model, rows)
    snap = caches.snapshot(cache, copy=False)
    mx.eval(model(ids, cache=cache))
    assert not caches.rollback(cache, snap, keep)      # restored, to replay
    model(ids[:, :keep], cache=cache)
    model(ids[:, :keep], cache=fresh)
    assert mx.array_equal(model(nxt, cache=cache),
                          model(nxt, cache=fresh)).item()


# ------------------------------------------------------------- the head

def test_the_head_is_read_from_the_makers_shards(params, tmp_path):
    model, w = _trunk(params), _maker_tensors(params)
    head, spec = registry.load_head(model, model_path=_maker_folder(tmp_path,
                                                                    w))
    assert spec.name == "mistral5"
    # FP8: a whole number of the smallest step at its scale, and changed
    fc = head.m.fc.weight
    assert not mx.array_equal(fc, w["mtp_linear.weight"]).item()
    assert mx.allclose(fc, w["mtp_linear.weight"], rtol=0.07, atol=1e-4).item()
    ffn = head.m.layers[0].ffn
    for i in range(4):
        raw = w[f"mtp_layers.0.experts.{i}.w1.weight"]
        assert mx.array_equal(ffn.experts.fc1.weight[i].view(mx.uint8),
                              raw).item()
    assert mx.array_equal(ffn.router_biases,
                          w["mtp_layers.0.router_biases"]).item()


def test_cheaper_drafts_change_no_token(params, tmp_path, monkeypatch):
    """The coarse lm_head and the packed projections, which a tiny model is
    too small for by itself, put on it: drafts still land, tokens stay."""
    from mlx_lm.generate import BatchGenerator

    from knurlogic.engine.families.mistral5.heads import mistral5 as heads
    from knurlogic.engine.mtp import coarse_projection
    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    monkeypatch.setattr(coarse_projection, "MIN_BYTES", 0)
    monkeypatch.setattr(coarse_projection, "WORDS", 2)
    monkeypatch.setattr(heads, "PACK_FROM", 64)
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    monkeypatch.setenv("KNURLOGIC_MTP_CHAIN", "2")
    model = _trunk(params)
    model.set_dtype(mx.bfloat16)
    head = _head(model, params, tmp_path)
    assert head.head.coarse is not None
    assert any(isinstance(m, nn.QuantizedLinear) for m in head.head.m.modules())
    prompts = _prompts(1)
    plain = _generate(BatchGenerator, model, prompts=prompts)
    stats: dict = {}
    assert _generate(MTPBatchGenerator, model, head, stats=stats,
                     prompts=prompts) == plain
    assert stats["accepted"] > 0


def test_the_family_drafts_three_unless_told(params, tmp_path, monkeypatch):
    model = _trunk(params)
    assert not isinstance(_head(model, params, tmp_path), ChainHead)
    monkeypatch.delenv("KNURLOGIC_MTP_CHAIN")
    assert _head(model, params, tmp_path).block_size == 3


@pytest.mark.parametrize("drop", ["mtp_norm.weight",
                                  "mtp_layers.0.router_biases"])
def test_a_missing_or_unknown_tensor_is_refused(params, tmp_path, drop):
    model, w = _trunk(params), _maker_tensors(params)
    lacking = {k: v for k, v in w.items() if k != drop}
    with pytest.raises(ValueError, match="does not match"):
        registry.load_head(model, model_path=_maker_folder(tmp_path / "a",
                                                           lacking))
    with pytest.raises(ValueError, match="does not match"):
        registry.load_head(model, model_path=_maker_folder(
            tmp_path / "b", {**w, "mtp_new.weight": mx.ones((2,))}))


def _drafts(head, model, ids):
    """The head's logits over `ids`, from the trunk's hidden states."""
    with capture_input(model.language_model.model, "norm") as get_h:
        model(ids)
        h = get_h()
        out = head.draft_logits(h[:, :-1], ids[:, 1:])
        # the head's own use of the trunk's norm is not a capture
        assert get_h() is h
    return out


@pytest.mark.parametrize("flash", [False, True])
def test_a_saved_sidecar_drafts_the_same(params, tmp_path, flash):
    """Saved and read back; Flash's 7168-wide experts are cut in four."""
    if flash:
        params["moe"] = dict(params["moe"], expert_hidden_dim=7168)
        params["mtp"] = dict(params["mtp"], shortcut_moe=False)
    model = _trunk(params)
    head = _head(model, params, tmp_path / "m")
    fc2 = head.m.layers[0].ffn.experts.fc2.weight
    assert fc2.shape[0] == (16 if flash else 4)
    side = tmp_path / "mtp-head.safetensors"
    head.save(side)
    again, _ = registry.load_head(model, sidecar=side)
    ids = mx.array([_prompts(1)[0]])
    assert mx.array_equal(_drafts(head, model, ids),
                          _drafts(again, model, ids)).item()


def test_a_further_draft_takes_the_heads_output_as_it_is(params, tmp_path):
    """The first draft reads the trunk's hidden state through the trunk's
    final norm, a further one the head's output with no trunk norm."""
    model = _trunk(params)
    head = _head(model, params, tmp_path)
    model.language_model.model.norm.weight = mx.random.normal((D,))
    x, t = mx.random.normal((1, 1, D)), mx.array([[2]])
    normed = model.language_model.model.norm(x)
    assert mx.array_equal(head.draft_hidden(x, t),
                          head.chain_hidden(normed, t, None)).item()
    assert not mx.allclose(head.draft_hidden(x, t),
                           head.chain_hidden(x, t, None)).item()


def test_a_config_without_one_block_is_refused(params):
    from knurlogic.engine.families.mistral5.heads.mistral5 import Mistral5Head
    for mtp_cfg in (None, dict(params["mtp"], n_layers=2)):
        model = _trunk(dict(params, mtp=mtp_cfg))
        with pytest.raises(ValueError, match="n_layers"):
            Mistral5Head(model, registry.resolve(model).arch_module(model))


# ------------------------------------------------------------- finding it

def test_a_bundled_head_is_found_counted_and_bound(params, tmp_path,
                                                   monkeypatch):
    from types import SimpleNamespace

    from knurlogic.engine.model import state
    model, w = _trunk(params), _maker_tensors(params)
    d = _maker_folder(tmp_path / "m", w)
    found = mtp.find_head(d)
    assert found.bundled and found.family == "mistral5"
    assert found.tensors == len(w)
    assert found.bytes_on_disk == sum(v.nbytes for v in w.values())
    assert "as shipped" in found.describe()
    monkeypatch.setattr(binding, "DRAFT", dict(binding.DRAFT))
    monkeypatch.setitem(state.SERVED, "provider", SimpleNamespace(model=model))
    assert binding.bind_head(str(d)) is not None, binding.DRAFT["why"]
    assert binding.DRAFT["on"]
    # a saved head cache is keyed by this: not by where the folder is
    assert binding.DRAFT["sidecar"] == {"name": found.name,
                                        "bytes": found.bytes_on_disk}


def test_a_sidecar_goes_before_the_bundled_head(params, tmp_path):
    d = _maker_folder(tmp_path / "m", _maker_tensors(params))
    model = _trunk(params)
    registry.load_head(model, model_path=d)[0].save(
        d / "mtp-head-q6.safetensors")
    found = mtp.find_head(d)
    assert not found.bundled and found.name == "mtp-head-q6.safetensors"
    assert found.family == "mistral5"


def test_shards_without_a_head_have_none(tmp_path):
    d = _maker_folder(tmp_path / "m", {"norm.weight": mx.ones((D,))})
    assert mtp.find_head(d) is None


# ------------------------------------------------- VQ experts in a sidecar

#: a stand-in for the runtime a VQ artifact ships beside its Model class
VQ_RUNTIME = """
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import mistral5 as arch


class VQSwitchLinear(nn.Module):
    def __init__(self, codes, codebook, vq_scales, group_size, pack_bits,
                 in_features):
        super().__init__()
        self.codes, self.codebook, self.vq_scales = codes, codebook, vq_scales
        self.group_size, self.pack_bits = group_size, pack_bits

    def dense(self):
        w = self.codebook[self.codes].flatten(-2)
        return w * mx.repeat(self.vq_scales, self.group_size, axis=-1)

    def __call__(self, x, indices, sorted_indices=False):
        w = self.dense().swapaxes(-1, -2).astype(mx.float32)
        return mx.gather_mm(x.astype(mx.float32), w,
                            rhs_indices=indices).astype(x.dtype)


class VQSwitchByInput(VQSwitchLinear):
    def dense(self):
        return super().dense().swapaxes(-1, -2)


class Model(arch.Model):
    def __init__(self, args):
        super().__init__(args)
"""


def _vq_sidecar(path, params, **edit):
    """The maker's head with VQ experts, fc2 stored by input -> its
    geometry. `edit` changes fc2's record."""
    moe = params["moe"]
    n, h, lat = (moe["num_experts"], moe["expert_hidden_dim"],
                 moe["expert_latent_dim"])
    w = {k: v for k, v in _maker_tensors(params).items()
         if not k.startswith("mtp_layers.0.experts.")}
    meta = {}
    for fc, out, width in (("fc1", h, lat), ("fc2", lat, h)):
        by = fc == "fc2"
        rows, across = (width, out) if by else (out, width)
        at = f"mtp_layers.0.experts.{fc}"
        meta[at] = {"experts": n, "out": out, "in": width, "k": 16, "dim": 2,
                    "group": 32} | ({"by_input": True} if by else {})
        w[f"{at}.codes"] = mx.random.randint(
            0, 16, (n, rows, across // 2)).astype(mx.uint8)
        w[f"{at}.codebook"] = mx.random.normal((16, 2)).astype(mx.float16)
        w[f"{at}.vq_scales"] = mx.full((n, rows, across // 32),
                                       width ** -0.5, mx.float16)
    meta["mtp_layers.0.experts.fc2"] |= edit
    mx.save_safetensors(str(path), w, metadata={
        "format": "mlx", "vq_modules": json.dumps(meta)})
    return meta


def _vq_trunk(params):
    ns: dict = {}
    exec(VQ_RUNTIME, ns)
    model = _trunk(params)
    model.set_dtype(mx.bfloat16)
    model.__class__ = ns["Model"]
    return model, ns


@pytest.mark.parametrize("width", [128, 7168])
def test_vq_experts_run_whole_on_the_artifacts_runtime(params, tmp_path,
                                                       monkeypatch, width):
    """Flash's 7168-wide second matrix too, which MXFP4 cuts in four."""
    from mlx_lm.generate import BatchGenerator

    from knurlogic.engine.mtp.batch_generator import MTPBatchGenerator
    monkeypatch.setenv("KNURLOGIC_MTP_BATCH_MAX_ROWS", "8")
    params["moe"] = dict(params["moe"], expert_hidden_dim=width)
    model, runtime = _vq_trunk(params)
    side = tmp_path / "mtp-head-vq.safetensors"
    _vq_sidecar(side, params)
    head, spec = registry.load_head(model, sidecar=side)
    assert spec.name == "mistral5"
    experts = head.m.layers[0].ffn.experts
    assert type(experts.fc1) is runtime["VQSwitchLinear"]
    assert type(experts.fc2) is runtime["VQSwitchByInput"]
    assert experts.fc2.codes.shape[1] == width
    prompts = _prompts(1)
    plain = _generate(BatchGenerator, model, prompts=prompts)
    stats: dict = {}
    assert _generate(MTPBatchGenerator, model, head, stats=stats,
                     prompts=prompts) == plain
    assert 0 < stats["accepted"] < stats["steps"]
    # saved again it still says how to read itself
    head.save(tmp_path / "again.safetensors")
    again, _ = registry.load_head(model, sidecar=tmp_path / "again.safetensors")
    ids = mx.array([prompts[0]])
    assert mx.array_equal(_drafts(head, model, ids),
                          _drafts(again, model, ids)).item()


def test_vq_experts_that_cannot_be_run_are_refused(params, tmp_path):
    model, _ = _vq_trunk(params)
    side = tmp_path / "mtp-head-vq.safetensors"
    _vq_sidecar(side, params, experts=8)
    with pytest.raises(ValueError, match="8 experts of"):
        registry.load_head(model, sidecar=side)
    _vq_sidecar(side, params, dim=4)
    with pytest.raises(ValueError, match="shape mismatch"):
        registry.load_head(model, sidecar=side)
    _vq_sidecar(side, params)
    with pytest.raises(ValueError, match="bundled VQ runtime"):
        registry.load_head(_trunk(params), sidecar=side)
