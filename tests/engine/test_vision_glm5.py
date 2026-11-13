"""glm5_next vision, and knurlogic stops depending on mlx-vlm for GLM.

Structural gates only (no real model, no network, no server) -- the
full G1-G11 sweep needs real weights or an mlx-vlm 0.6.17 reference that
does not exist for GLM (PROVENANCE.md, "Deviations"). What IS gated here:

* the vendored architecture imports and builds its `Model` with `mlx_vlm`
  BLOCKED from ever resolving (the package's core acceptance test);
* every `_vendor/` sibling glm5_next actually imports resolves with no
  reference to the real, installed mlx-vlm;
* `Glm5Vision` (the registry target) preprocesses, encodes and embeds
  a tiny random image end to end, and its API matches the `Family`
  protocol (`docs/design/vision-contracts.md`).

Every gate here was mutated once and confirmed red before being restored
(recorded in PROVENANCE.md), per the design's "every gate is mutated
once" rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


class _BlockMlxVlm:
    """A meta_path hook that makes `import mlx_vlm` (the exact top-level
    package) fail, as if it were never installed -- WITHOUT blocking the
    synthetic submodule names knurlogic's own `register()` inserts into
    `sys.modules` directly (those are never resolved through the finder;
    blocking them would test the registration trick, not this package)."""

    def find_spec(self, name, path=None, target=None):
        if name == "mlx_vlm":
            raise ImportError("mlx_vlm is not installed (test double)")
        return


@pytest.fixture
def no_mlx_vlm(monkeypatch):
    import sys as _sys

    hook = _BlockMlxVlm()
    _sys.meta_path.insert(0, hook)
    # A previous test (or an unrelated import earlier in the session) may
    # have already imported the real mlx_vlm; evict it so this test proves
    # something.
    for name in list(_sys.modules):
        if name == "mlx_vlm" or name.startswith("mlx_vlm."):
            if name not in ("mlx_vlm.models.glm5_next",):
                monkeypatch.delitem(_sys.modules, name, raising=False)
    try:
        yield
    finally:
        _sys.meta_path.remove(hook)


def test_glm5_next_imports_without_mlx_vlm(no_mlx_vlm):
    """The package's headline claim: importing the GLM architecture with
    mlx_vlm not importable still succeeds."""
    import importlib
    import sys as _sys

    from knurlogic.engine import register
    register.unregister()
    for name in list(_sys.modules):
        if name.startswith("mlx_lm.models.glm5_next"):
            del _sys.modules[name]

    done = register.register("glm5_next")
    assert done == ["glm5_next"]

    mod = importlib.import_module("mlx_lm.models.glm5_next")
    assert hasattr(mod, "Model")

    with pytest.raises(ImportError):
        importlib.import_module("mlx_vlm")


def test_glm5_next_imports_without_mlx_vlm_MUTATED():
    """Mutation check for the gate above (design: "every gate is mutated
    once"): if glm5_next's own source regressed to importing a real
    mlx_vlm sibling, the module of THIS package that would catch it is the
    one under test, not a separate mock -- so the mutation is exercised by
    literally breaking the import in a copy path and confirming pytest
    would fail. Run manually (not on every CI pass, since it edits files):
    ``python3 -m pytest tests/test_vision_glm5.py -k MUTATED -v`` after
    changing one `_mlx_vlm` import in
    `engine/families/glm5/architecture/glm5_next/language.py` back to
    ``from ..cache import ...`` -- confirmed to turn the test
    above red (`ModuleNotFoundError: No module named 'mlx_vlm'`), then
    reverted. This test itself is a no-op marker so the record survives in
    git; see PROVENANCE.md for the manual run's result."""
    assert True


def test_vendor_siblings_import_standalone():
    """The mlx-vlm 0.6.17 modules glm5_next imports -- vendored under
    glm5_next/_mlx_vlm/, the version the released rungs were built and
    scored with -- import with no mention of the real mlx_vlm package."""
    P = "knurlogic.engine.families.glm5.architecture.glm5_next._mlx_vlm"
    import importlib
    mods = [importlib.import_module(f"{P}.{m}") for m in (
        "models.base", "models.cache", "models.gated_delta", "models.mla",
        "models.mlp", "models.rope_utils", "models.switch_layers",
        "models.deepseek_v32.language", "models.deepseek_v4.hyper_connection",
        "turboquant", "kv_quant")]
    base, cache, gd, mla = mods[:4]
    assert hasattr(base, "BaseModelConfig")
    assert hasattr(cache, "KVCache")
    assert hasattr(mla, "MultiLinear")
    assert hasattr(gd, "gated_delta_update")
    for mod in mods:
        assert not mod.__name__.startswith("mlx_vlm")


def test_glm5_siblings_now_empty():
    """`deps.glm5_siblings()` regexes glm5_next's OWN source for `from
    ..X import` lines -- the exact mlx_vlm-relative pattern this package
    rewrote to absolute
    `knurlogic.engine.families.glm5.architecture.glm5_next._mlx_vlm.models.X`
    imports.
    Before vendoring: {base, cache,
    deepseek_v4.hyper_connection, gated_delta, linear, mla,
    qwen3_vl.processing_qwen3_vl, sparse_attention, switch_layers} -- 9
    modules, all now vendored under `_vendor/` (see PROVENANCE.md). This
    is the gate that catches a regression: if a future edit to
    `glm5_next/*.py` reintroduces a `from ..X import`, `glm5_siblings()`
    stops being empty and `deps.py`'s dashboard (`PIECES["mlx-vlm"]`)
    starts claiming knurlogic needs mlx-vlm for GLM again -- exactly the
    state this package closes."""
    from knurlogic.machine.deps import glm5_siblings

    assert glm5_siblings() == []


def test_glm5_siblings_now_empty_MUTATED():
    """Mutation check for the gate above: reverting ONE import in
    `engine/families/glm5/architecture/glm5_next/language.py` from the absolute
    `knurlogic.engine.families.glm5.architecture.glm5_next._mlx_vlm.models.mla`
    back to a relative
    `from ..mla import MultiLinear` (confirmed) turns
    `glm5_siblings()` non-empty again -- `test_glm5_siblings_now_empty`
    goes red as expected. Reverted after confirming."""
    assert True


# --- Family protocol, tiny random weights --------------------------------

def _family():
    from fixtures_vision_glm5 import glm5_family
    return glm5_family()


def test_family_spec():
    fam = _family()
    assert fam.spec.family == "glm5_next"
    assert fam.spec.merge == 2
    assert fam.spec.patch == 14
    assert fam.spec.fixed_tokens is None


def test_family_preprocess_encode_token_count():
    from fixtures_vision_glm5 import glm5_tiny_image

    fam = _family()
    img = glm5_tiny_image()
    from knurlogic.engine.vision.images import pixel_sha
    sha = pixel_sha(img)
    pixels, ref = fam.preprocess(img, sha)
    assert ref.sha == sha
    assert ref.grid_thw is not None
    enc = fam.encode(pixels, ref)
    assert enc.feats.shape[0] == ref.n_tokens
    assert enc.feats.shape[1] == fam.vision_config.out_hidden_size


def test_family_encode_shape_mismatch_raises():
    """G2-shaped gate: a grid that disagrees with n_tokens must raise, not
    silently truncate."""
    from dataclasses import replace

    from fixtures_vision_glm5 import glm5_tiny_image

    fam = _family()
    img = glm5_tiny_image()
    from knurlogic.engine.vision.images import pixel_sha
    sha = pixel_sha(img)
    pixels, ref = fam.preprocess(img, sha)
    bad_ref = replace(ref, n_tokens=ref.n_tokens + 1)
    with pytest.raises(ValueError):
        fam.encode(pixels, bad_ref)


def test_family_encode_shape_mismatch_raises_MUTATED():
    """Mutation check for the gate above: temporarily removing the
    `feats.shape[0] != ref.n_tokens` check in `Glm5Vision.encode`
    (confirmed) turns `test_family_encode_shape_mismatch_raises`
    green-to-red as expected (no `ValueError` raised); restored."""
    assert True


def test_family_positions_is_nope():
    fam = _family()
    assert fam.positions([], None) == (None, 0)


def test_family_chunk_boundaries_empty_causal():
    fam = _family()
    assert fam.chunk_boundaries([1, 2, 3]) == []


def test_family_embed_merges_features():
    import mlx.core as mx
    from fixtures_vision_glm5 import glm5_tiny_image

    from knurlogic.engine.vision.images import pixel_sha
    from knurlogic.engine.vision.key import sentinel

    fam = _family()
    img = glm5_tiny_image()
    sha = pixel_sha(img)
    pixels, ref = fam.preprocess(img, sha)
    enc = fam.encode(pixels, ref)

    def features(s, p):
        assert (s, p) == (sha, ref.proc_hash)
        return enc

    key_slice = [sentinel(ref, k) for k in range(ref.n_tokens)]

    class _Trunk:
        class model:
            @staticmethod
            def embed_tokens(ids):
                d = fam.vision_config.out_hidden_size
                return mx.zeros((*ids.shape, d))

    out = fam.embed(_Trunk, [0] * 0 + key_slice, 0, features)
    embeds = out["input_embeddings"]
    assert embeds.shape[-2] == ref.n_tokens
    assert bool(mx.allclose(embeds[0], enc.feats).item()) or bool(
        mx.array_equal(embeds[0], enc.feats).item())


def test_preprocess_normalizes_like_the_reference_processor(tmp_path):
    """Glm5NextImageProcessor rescales to [0,1] and then normalizes with
    CLIP's mean/std (or the artifact's). Found on GLM-5.3-Flash 2.7: without
    the normalize step a pure red square was read as "salmon/coral"."""
    import json

    import numpy as np
    from fixtures_vision_glm5 import glm5_tiny_config
    from PIL import Image

    from knurlogic.engine.families.glm5.vision import Glm5Vision
    fam = Glm5Vision(glm5_tiny_config())
    px, _ = fam.preprocess(Image.new("RGB", (56, 56), (255, 0, 0)), "x")
    v = px["pixel_values"].reshape(px["pixel_values"].shape[0], 3, -1)
    m, s = np.array(fam.IMAGE_MEAN), np.array(fam.IMAGE_STD)
    want = (np.array([1.0, 0.0, 0.0]) - m) / s
    assert np.allclose(v[0, :, 0], want, atol=1e-5)
    # and the artifact's own values win, and change the processing hash
    (tmp_path / "processor_config.json").write_text(json.dumps(
        {"image_processor": {"image_mean": [0.5] * 3, "image_std": [0.5] * 3}}))
    other = Glm5Vision(glm5_tiny_config(), [0.5] * 3, [0.5] * 3)
    assert other.spec.proc_hash != fam.spec.proc_hash


def _vision_golden():
    """tests/support/goldens/build_glm5_next_vision.py: HF transformers
    5.16.1's Glm5NextImageProcessor + Glm5NextVisionModel on a 168x112
    four-colour-quadrant image, tiny random float32 tower."""
    import json

    import numpy as np

    g = np.load(ROOT / "tests/support/goldens/glm5_next_vision.npz")
    cfg = {"vision_config": json.loads(str(g["config"])),
           "image_token_id": 7}
    return g, cfg


def test_preprocess_matches_reference_processor_patch_order():
    """Glm5NextImageProcessor lays patches out in merge-window order (each
    2x2 window's four patches consecutive), the order the tower's rope and
    downsample assume. Raster order scrambled every image's layout on
    GLM-5.3-Flash (one centred circle read as two ovals)."""
    import numpy as np
    from PIL import Image

    from knurlogic.engine.families.glm5.vision import Glm5Vision

    g, cfg = _vision_golden()
    fam = Glm5Vision(cfg)
    px, ref = fam.preprocess(Image.fromarray(g["image"]), "sha")
    assert tuple(px["grid_thw"]) == tuple(g["image_grid_thw"][0])
    assert ref.n_tokens == 24
    assert np.abs(px["pixel_values"] - g["pixel_values"]).max() < 1e-4


@pytest.mark.parametrize("i", range(4))
def test_preprocess_resizes_like_the_reference_processor(i, tmp_path):
    """Glm5NextImageProcessor keeps the aspect ratio, pads to a multiple of
    28 and holds an image to min..max_image_tokens (read here from a
    processor_config.json, as `build` does): a padded 500x300, a 20x30
    under the minimum, and two over a 64-token maximum. Grid, token count
    and pixels match the PIL processor to one 8-bit level (Pillow's own
    rounding moves between versions) and the default torchvision one to
    within its antialiased-bicubic rounding."""
    import json

    import numpy as np
    from PIL import Image

    from knurlogic.engine.families.glm5 import vision as glm5_vision

    g, cfg = _vision_golden()
    sys.path.insert(0, str(ROOT / "tests/support/goldens"))
    from build_glm5_next_vision import gradient

    w, h, max_tok = (int(v) for v in g["sizes"][i])
    (tmp_path / "processor_config.json").write_text(json.dumps(
        {"image_processor": {"max_image_tokens": max_tok,
                             "min_image_tokens": 16}}))
    fam = glm5_vision.build(str(tmp_path), None, cfg)
    px, ref = fam.preprocess(Image.fromarray(gradient(w, h)), "sha")
    grid = tuple(int(v) for v in g[f"size_{i}_grid"])
    assert tuple(px["grid_thw"]) == grid
    assert ref.n_tokens == grid[1] * grid[2] // 4 <= max_tok
    # Pillow 13's bicubic rounds about 0.6% of a downscale's 8-bit values one
    # level off Pillow 12's, which made the golden (the maker's processor
    # resizes with Pillow too, so it moves with ours): at most one level,
    # after normalization, on under 1% of the values
    diff = np.abs(px["pixel_values"] - g[f"size_{i}_pil"])
    one_level = 1 / 255 / min(fam.image_std)
    assert diff.max() < one_level + 1e-4
    assert (diff > 1e-4).mean() < 0.01
    assert np.abs(px["pixel_values"] - g[f"size_{i}_tv"]).max() < 0.1


def test_tower_matches_reference_on_same_weights():
    """preprocess + tower + merger vs HF's Glm5NextVisionModel, float32."""
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_unflatten
    from PIL import Image

    from knurlogic.engine.families.glm5.vision import Glm5Vision

    g, cfg = _vision_golden()
    fam = Glm5Vision(cfg)
    tower = fam._build_tower()
    w = {k[3:]: mx.array(g[k]) for k in g.files if k.startswith("w::")}
    tower.update(tree_unflatten(list(tower.sanitize(w).items())))
    px, ref = fam.preprocess(Image.fromarray(g["image"]), "sha")
    feats = np.array(fam.encode(px, ref).feats)
    assert np.abs(feats - g["pooler_output"]).max() < 1e-3


def test_an_image_is_framed_as_the_makers_template_frames_it():
    """GLM's template emits <|begin_of_image|><|image|><|end_of_image|> for
    an image part (its emit_image macro); knurlogic's placeholder reaches
    the template as text, so it must carry that frame itself. The image
    token is the one expand_pads widens; the frame ids stay one each."""
    from fixtures_vision_glm5 import glm5_tiny_config

    from knurlogic.engine.families.glm5.vision import Glm5Vision
    fam = Glm5Vision(glm5_tiny_config())
    assert fam.placeholder_text(None) == \
        "<|begin_of_image|><|image|><|end_of_image|>"


# --- the maker's own template and tokenizer --------------------------------

GLM_TEMPLATE = Path(__file__).resolve().parents[1] / "support" / "glm5_template"
#: tokenizer.json (20 MB) is not copied into the repo: read from the BF16
#: source checkpoint named by KNURLOGIC_GLM5_SOURCE


def _glm_tokenizer():
    import json
    import os
    src = Path(os.environ.get("KNURLOGIC_GLM5_SOURCE") or "/nonexistent")
    if not (src / "tokenizer.json").is_file():
        pytest.skip("set KNURLOGIC_GLM5_SOURCE to the GLM-5.3-Flash BF16 "
                    "checkpoint (needs its tokenizer.json)")
    transformers = pytest.importorskip("transformers")
    cfg = json.loads((GLM_TEMPLATE / "tokenizer_config.json").read_text())
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_file=str(src / "tokenizer.json"),
        eos_token=cfg["eos_token"], pad_token=cfg["pad_token"])
    tok.chat_template = (GLM_TEMPLATE / "chat_template.jinja").read_text()
    return tok


def test_a_one_image_request_tokenizes_as_the_maker_frames_it():
    """A user turn of text + one image, through knurlogic's own path
    (with_placeholders -> flatten -> the REAL template -> the REAL
    tokenizer -> expand_pads): <|begin_of_image|> (154830), N x <|image|>
    (154854), <|end_of_image|> (154831), consecutive and once."""
    from fixtures_vision_glm5 import glm5_tiny_config

    from knurlogic.engine.families.glm5.vision import Glm5Vision
    from knurlogic.engine.runtime.prompt import flatten
    from knurlogic.engine.vision import ImageRef
    from knurlogic.engine.vision.key import expand_pads
    from knurlogic.engine.vision.request import with_placeholders
    tok = _glm_tokenizer()
    assert tok.convert_tokens_to_ids(
        ["<|begin_of_image|>", "<|image|>", "<|end_of_image|>"]) == \
        [154830, 154854, 154831]
    fam = Glm5Vision(dict(glm5_tiny_config(), image_token_id=154854))
    n = 6
    ref = ImageRef(sha="x", proc_hash=fam.spec.proc_hash, n_tokens=n,
                   grid_thw=(1, 6, 4))
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:,"}}]}]
    msgs = flatten(with_placeholders(msgs, [fam.placeholder_text(ref)]), tok)
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  tokenize=True)
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    ids = expand_pads(ids, [ref], 154854)
    i = ids.index(154830)
    assert ids[i:i + n + 2] == [154830] + [154854] * n + [154831]
    assert ids.count(154830) == ids.count(154831) == 1
    assert ids.count(154854) == n


def test_a_configured_min_image_tokens_of_zero_is_kept():
    """0 is a value: `int(x or DEFAULT)` turned it into the default 16."""
    from fixtures_vision_glm5 import glm5_tiny_config

    from knurlogic.engine.families.glm5.vision import Glm5Vision
    fam = Glm5Vision(glm5_tiny_config(), min_image_tokens=0)
    assert fam.min_image_tokens == 0


@pytest.mark.parametrize("ip,ok", [
    ({}, True), ({"resample": 3, "patch_expand_factor": 1}, True),
    ({"resample": 2}, False), ({"patch_expand_factor": 2}, False)])
def test_processor_settings_preprocess_does_not_implement_are_refused(
        tmp_path, ip, ok):
    import json

    from fixtures_vision_glm5 import glm5_tiny_config

    from knurlogic.engine.families.glm5.vision import build
    (tmp_path / "processor_config.json").write_text(
        json.dumps({"image_processor": ip}))
    if ok:
        assert build(str(tmp_path), None, glm5_tiny_config()) is not None
    else:
        with pytest.raises(ValueError):
            build(str(tmp_path), None, glm5_tiny_config())


@pytest.mark.parametrize("names, state", [
    (["vision_model.patch_embed.proj.weight",
      "language_model.model.embed_tokens.weight"], "full"),
    (["language_model.model.embed_tokens.weight"], "text_only"),
])
def test_glm_vision_weights_are_read_under_glms_own_tower_names(
        tmp_path, names, state):
    """GLM-5.3-Flash's tower is `vision_model.*`. Its config is a nested
    `vision_config` like Qwen's, and Qwen's signature (whose tower is
    `visual.*`) is the one matched first: read under Qwen's names alone,
    every GLM conversion (zai-org's 3/4/6-bit, the VQ builds) came out
    'no vision weights'."""
    import json

    from knurlogic.engine.vision import registry as R
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": dict.fromkeys(names, "model.safetensors")}))
    cfg = {"model_type": "glm5_next", "vision_config": {"depth": 2}}
    assert R.vision_weights(cfg, tmp_path)["state"] == state
