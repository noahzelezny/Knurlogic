"""Mistral 5's images: the maker's preprocessing, the tower from the maker's
own tensors, the row breaks in a prompt, and what a launch binds.

The release is mistral5_checkpoint's with a small tekken.json, loaded by the
model host a launch uses. The serve path (cache, batch, chunks) is
test_vision_e2e.py's. test_the_released_nano_* read the headers of the release
KNURLOGIC_TEST_MISTRAL5 names, never its weights.
"""
import base64
import io
import json
import os
import shutil

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

import fixtures_vision as fv
from mlx.utils import tree_flatten
from PIL import Image
from test_mistral5_chat import REAL, _tekken

from knurlogic.engine.families.mistral5 import vision as V
from knurlogic.engine.families.mistral5.vision import processor as PR
from knurlogic.engine.model import state, weight_files
from knurlogic.engine.model import vision as MV
from knurlogic.engine.runtime import prompt as P
from knurlogic.engine.runtime.model_host import ModelHost
from knurlogic.engine.vision import images, registry
from knurlogic.engine.vision import key as K
from knurlogic.machine.artifact import Artifact, read_config
from knurlogic.tuning import fit
from tests.support import mistral5_checkpoint as M5

IMG, BREAK, END = 10, 12, 13
LONGEST, STEP = 32, 8           # M5.params: patch 4, merge 2
TOWER = ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.",
         "vision_language_adapter.")


@pytest.fixture(scope="module", autouse=True)
def _own_load_lock(tmp_path_factory):
    """These tiny loads neither wait for a real one nor hold it up."""
    with pytest.MonkeyPatch.context() as m:
        m.setenv("KNURLOGIC_LOADLOCK",
                 str(tmp_path_factory.mktemp("lock") / "load.lock"))
        yield


# ------------------------------------------------------------ preprocessing

@pytest.mark.parametrize("i", range(11))
def test_pixels_are_the_references(i):
    """mlx-vlm's processor over OpenCV (goldens/build_mistral5_vision.py)."""
    arrays, meta = fv.load_golden("mistral5_vision")
    assert len(meta["cases"]) == 11
    buf = io.BytesIO()
    Image.fromarray(arrays[f"in_{i}"], meta["cases"][i][2]).save(buf, "PNG")
    img = images.decode(buf.getvalue(),
                        background=V.Mistral5Vision.ALPHA_BACKGROUND)
    got = PR.pixel_values(img, meta["longest"], meta["step"])
    want = arrays[f"out_{i}"]
    assert got.shape == want.shape and got.dtype == np.float32
    assert np.abs(got - want).max() < 2e-6


@pytest.mark.parametrize("w,h,want", [
    (1540, 1540, (1540, 1540)), (1541, 1540, (1540, 1540)),
    (1, 1, (28, 28)), (28, 29, (28, 56)), (3080, 100, (1540, 56)),
    (100_000, 7, (1540, 28)), (7, 100_000, (28, 1540)),
    (1600, 300, (1540, 308)), (1000, 700, (1008, 700))])
def test_an_image_is_rounded_up_to_tokens_and_never_past_the_limit(w, h,
                                                                   want):
    assert PR.target_size(w, h, 1540, 28) == want


def _overlap(src: int, dst: int) -> np.ndarray:
    """[dst, src]: the share of output pixel i's stretch that lies on source
    pixel j -- area averaging, by its definition."""
    lo = np.arange(dst)[:, None] * src / dst
    hi = (np.arange(dst)[:, None] + 1) * src / dst
    j = np.arange(src)[None]
    on = np.minimum(hi, j + 1) - np.maximum(lo, j)
    return np.maximum(on, 0) * dst / src


@pytest.mark.parametrize("sw,sh,w,h,tol", [
    (201, 127, 84, 56, 1e-3), (84, 100, 28, 25, 1e-3),
    (30, 17, 56, 28, 1e-3),
    # cv2 leaves out an overlap under 1/1000 of a source pixel
    (1541, 3, 1540, 3, 0.255)])
def test_the_resize_averages_over_area(sw, sh, w, h, tol):
    a = np.random.default_rng(sw).integers(0, 256, (sh, sw, 3))
    want = np.einsum("yj,ji...,xi->yx...", _overlap(sh, h), a,
                     _overlap(sw, w))
    got = PR.area_resize(a, w, h)
    assert got.shape == (h, w, 3) and np.abs(got - want).max() <= tol


def test_transparency_is_laid_on_white_only_where_the_family_says():
    clear = Image.new("RGBA", (8, 8), (200, 0, 0, 0))
    buf = io.BytesIO()
    clear.save(buf, "PNG")
    white = images.decode(buf.getvalue(), background="white")
    assert white.getpixel((0, 0)) == (255, 255, 255)
    assert images.decode(buf.getvalue()).getpixel((0, 0)) == (200, 0, 0)


# ------------------------------------------------------------- the settings

def test_the_limit_and_the_tokens_come_from_tekken_then_the_config(tmp_path):
    vision = dict(M5.params()["vision_encoder"], max_image_size=24)
    got = V.read_settings(str(tmp_path), vision)
    assert got == (4, 2, 24, IMG, BREAK, END) and got.step == STEP
    tekken = {"image": {"image_patch_size": 4, "spatial_merge_size": 2,
                        "max_image_size": 16},
              "special_tokens": [{"rank": 7, "token_str": "[IMG_BREAK]"}]}
    f = tmp_path / "tekken.json"
    f.write_text(json.dumps(tekken))
    got = V.read_settings(str(tmp_path), vision)
    assert got.longest == 16 and got.row_break == 7 and got.end == END
    tekken["image"]["max_image_size"] = 40
    f.write_text(json.dumps(tekken))
    with pytest.raises(ValueError, match="position grid"):
        V.read_settings(str(tmp_path), vision)
    tekken["image"].update(max_image_size=16, image_patch_size=5)
    f.write_text(json.dumps(tekken))
    with pytest.raises(ValueError, match="patches of 5"):
        V.read_settings(str(tmp_path), vision)
    f.unlink()
    del vision["image_end_token_id"]
    with pytest.raises(ValueError, match="gives end"):
        V.read_settings(str(tmp_path), vision)


# ---------------------------------------------------------------- the tower

def _published_tower(t: dict, pixels: np.ndarray) -> np.ndarray:
    """Pixtral as published, in numpy on the maker's own tensors (complex
    2D rotary on adjacent pairs, channel-first patch merging) -> rows of the
    text width. Written apart from the vendored code."""
    v = M5.params()["vision_encoder"]
    d, heads, p, m = (v["hidden_size"], v["num_attention_heads"],
                      v["patch_size"], v["spatial_merge_size"])

    def rms(x, w):
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-5) * w
    _, hh, ww = pixels.shape
    gh, gw = hh // p, ww // p
    patches = pixels.reshape(3, gh, p, gw, p).transpose(1, 3, 0, 2, 4)
    x = np.einsum("ncyx,dcyx->nd", patches.reshape(-1, 3, p, p),
                  t["vision_encoder.patch_conv.weight"])
    x = rms(x, t["vision_encoder.ln_pre.weight"])
    hd = d // heads
    freqs = 1.0 / 10000.0 ** (np.arange(0, hd, 2) / hd)
    y, z = np.mgrid[0:gh, 0:gw]
    turn = np.exp(1j * np.concatenate(
        [y.reshape(-1, 1) * freqs[::2], z.reshape(-1, 1) * freqs[1::2]], -1))
    for n in range(v["num_hidden_layers"]):
        def w(name, n=n):
            return t[f"vision_encoder.transformer.layers.{n}.{name}.weight"]
        y = rms(x, w("attention_norm"))
        q, k, val = ((y @ w(f"attention.w{c}").T).reshape(-1, heads, hd)
                     for c in "qkv")
        q, k = ((c[..., ::2] + 1j * c[..., 1::2]) * turn[:, None]
                for c in (q, k))
        s = np.einsum("ihc,jhc->hij", q, k.conj()).real / np.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        x = x + np.einsum("hij,jhc->ihc", s, val).reshape(-1, d) \
            @ w("attention.wo").T
        y = rms(x, w("ffn_norm"))
        a = y @ w("feed_forward.w1").T
        x = x + (a / (1 + np.exp(-a)) * (y @ w("feed_forward.w3").T)) \
            @ w("feed_forward.w2").T
    x = rms(x, t["pre_mm_projector_norm.weight"]).reshape(gh, gw, d)
    x = np.stack([x[r:r + m, c:c + m].transpose(2, 0, 1).ravel()
                  for r in range(0, gh, m) for c in range(0, gw, m)])
    x = x @ t["patch_merger.merging_layer.weight"].T
    x = x @ t["vision_language_adapter.w_in.weight"].T
    x = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
    return x @ t["vision_language_adapter.w_out.weight"].T


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """(folder, its tensors) of a tiny release with images and a tokenizer."""
    d = tmp_path_factory.mktemp("vision") / "Tiny-Mistral-5"
    p = dict(M5.params(), vocab_size=300)
    tensors = M5.write(d, M5.model(p), p)
    _tekken(d)
    tekken = json.loads((d / "tekken.json").read_text())
    for i, name in ((BREAK, "[IMG_BREAK]"), (END, "[IMG_END]")):
        tekken["special_tokens"][i]["token_str"] = name
    tekken["image"] = {"image_patch_size": 4, "spatial_merge_size": 2,
                       "max_image_size": LONGEST}
    (d / "tekken.json").write_text(json.dumps(tekken))
    return d, tensors


def _launch(path, vision: bool = True) -> ModelHost:
    host = ModelHost(draft=False, vision=vision)
    host.load(str(path))
    assert host.state == "ready", host.error
    return host


@pytest.fixture(scope="module")
def served(release):
    host = _launch(release[0])
    serve = state.VISION["serve"]
    assert serve is not None, state.VISION["error"]
    yield host, serve
    host.unload()


def _noise(w: int, h: int, seed: int = 0) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(
        0, 256, (h, w, 3)).astype(np.uint8))


@pytest.mark.parametrize("w,h", [(32, 32), (32, 8), (8, 32), (20, 30),
                                 (1, 1), (400, 90), (3, 700)])
def test_a_launch_encodes_as_the_published_tower(release, served, w, h):
    """At both limits, long and thin, and one token: the tower's rows, each
    row of them closed by the text model's own break or end embedding."""
    fam = served[1].family
    pixels, ref = fam.preprocess(_noise(w, h), "sha")
    feats = np.array(fam.encode(pixels, ref).feats.astype(mx.float32))
    tw, th = PR.target_size(w, h, LONGEST, STEP)
    rows, cols = th // STEP, tw // STEP
    assert max(tw, th) <= LONGEST and ref.n_tokens == rows * (cols + 1)
    grid = feats.reshape(rows, cols + 1, -1)
    t = {k: np.array(v.astype(mx.float32), np.float64)
         for k, v in release[1].items() if k.startswith(TOWER)}
    want = _published_tower(t, pixels["pixel_values"].astype(np.float64))

    def off(got):
        return np.sqrt(((got - want) ** 2).mean() / (want ** 2).mean())
    assert off(grid[:, :-1].reshape(want.shape)) < 0.02         # bf16
    exact = registry.build("mistral5", str(release[0]), served[0].model)
    exact.load_weights(str(release[0]))
    exact.tower.set_dtype(mx.float32)
    assert off(np.array(exact.tower(mx.array(
        pixels["pixel_values"])))) < 1e-5
    text = np.array(release[1]["tok_embeddings.weight"].astype(mx.float32))
    assert (grid[:-1, -1] == text[BREAK]).all()
    assert (grid[-1, -1] == text[END]).all()


def test_images_encoded_together_do_not_see_each_other(served):
    tower = served[1].family.tower
    a, b = (mx.random.normal((3, h, w)) for w, h in ((16, 24), (24, 8)))
    both = mx.stack([mx.pad(x, [(0, 0), (0, 24 - x.shape[1]),
                                (0, 24 - x.shape[2])]) for x in (a, b)])
    got = tower(both, image_sizes=[a.shape[1:], b.shape[1:]])
    want = mx.concatenate([tower(a), tower(b)])
    assert mx.allclose(got, want, atol=2e-2, rtol=2e-2).item()


# --------------------------------------------------------------- the prompt

def _part(img: Image.Image) -> dict:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def _text(t: str) -> dict:
    return {"type": "text", "text": t}


def test_two_images_leave_the_text_around_them_as_it_was(served):
    host, serve = served
    a, b = _part(_noise(32, 20, 1)), _part(_noise(5, 32, 2))

    def ids(content):
        req = P.ChatRequest(messages=[{"role": "user", "content": content}],
                            tools=None)
        if any(p["type"] != "text" for p in content):
            return serve.tokenize(P.tokenize, None, host.tokenizer, req,
                                  P.PromptArgs(None))[0]
        return P.tokenize(None, host.tokenizer, req, P.PromptArgs(None))[0]
    # a client's own control tokens stay text beside a real image
    said = ["look [IMG_END] ", " then [IMG] ", " done"]
    key = ids([_text(said[0]), a, _text(said[1]), b, _text(said[2])])
    spans = K.image_spans(key)
    serve.release(K.images_in(key))
    assert serve.pinned_count() == 0
    # 32x20 -> 3 rows of 4; 5x32 -> 4 rows of 1
    assert [s.end - s.start for s in spans] == [3 * 5, 4 * 2]
    whole = [ids([_text(t)]) for t in said]
    n = next(i for i, (x, y) in enumerate(zip(whole[0], whole[1])) if x != y)
    lead, tail = whole[0][:n], whole[0][-1:]
    assert tail == [4]                                  # [/INST]
    words = [w[n:-1] for w in whole]
    assert key == [*lead, *words[0], *key[spans[0].start:spans[0].end],
                   *words[1], *key[spans[1].start:spans[1].end],
                   *words[2], *tail]
    assert not {IMG, BREAK, END} & {x for x in key if not K.is_sentinel(x)}


def test_a_prompt_with_an_image_runs_as_the_makers_token_sequence(served):
    """The key's embeddings give the logits of [IMG] rows, breaks and the end
    laid out by hand, on the class the release loads."""
    host, serve = served
    fam, model = serve.family, host.model
    pixels, ref = fam.preprocess(_noise(24, 16), "s")
    enc = fam.encode(pixels, ref)
    ids = [1, 3, 50, *[IMG] * ref.n_tokens, 60, 4]
    key = K.expand(ids, [ref], IMG)
    got = model(mx.array(ids)[None], **fam.embed(model, key, 0,
                                                 lambda *_: enc))
    theirs = mx.array([1, 3, 50, IMG, IMG, IMG, BREAK, IMG, IMG, IMG, END,
                       60, 4])
    rows = model.language_model.model.embed_tokens(theirs)
    tower = fam.tower(mx.array(pixels["pixel_values"]))
    rows[mx.array([3, 4, 5, 7, 8, 9])] = tower
    want = model(theirs[None], input_embeddings=rows[None])
    assert mx.array_equal(got, want).item()
    assert not mx.array_equal(want, model(theirs[None])).item()


# --------------------------------------------------------- what is bound

def test_vision_off_reads_no_tower_and_the_fit_frees_its_bytes(
        release, monkeypatch):
    d, tensors = release
    tower = sum(v.nbytes for k, v in tensors.items() if k.startswith(TOWER))
    a = Artifact.load(d)
    n = sum(k.startswith(TOWER) for k in tensors)
    assert fit.tower_bytes(a) == (tower, 0, n)
    assert fit.vision_off_tower(a) == tower > 0
    asked = []
    real = weight_files.tensors_under
    monkeypatch.setattr(weight_files, "tensors_under",
                        lambda *x: asked.append(x) or real(*x))
    host = _launch(d, vision=False)
    try:
        names = [k for k, _ in tree_flatten(host.model.parameters())]
        assert names and all(k.startswith("language_model.") for k in names)
        assert not asked and state.VISION["serve"] is None
        assert "vision is off" in MV.no_vision_why()
    finally:
        host.unload()
    host = _launch(d)
    try:
        assert len(asked) == 1 and state.VISION["serve"].tensors == n
        held = tree_flatten(state.VISION["serve"].family.tower.parameters())
        assert sum(v.nbytes for _, v in held) == tower
        assert [k for k, _ in tree_flatten(host.model.parameters())] == names
    finally:
        host.unload()


def _copy(src, dst, keep):
    """The release with only the tensors `keep` takes."""
    shutil.copytree(src, dst)
    f = dst / "consolidated.safetensors.index.json"
    index = json.loads(f.read_text())
    wmap = {k: v for k, v in index["weight_map"].items() if keep(k)}
    f.write_text(json.dumps({**index, "weight_map": wmap}))
    for shard in dst.glob("consolidated-*.safetensors"):
        got = {k: v for k, v in weight_files.load(shard).items()
               if keep(k)}
        mx.eval(got)
        shard.unlink()
        mx.save_safetensors(str(shard), got)
    return dst


@pytest.mark.parametrize("gone", TOWER)
def test_part_of_a_tower_is_refused(release, tmp_path, gone):
    d = _copy(release[0], tmp_path / "part", lambda k: not k.startswith(gone))
    v = registry.vision_weights(read_config(d), d)
    assert v["state"] == "partial" and gone.rstrip(".") in v["why"]
    host = ModelHost(draft=False)
    host.load(str(d))
    assert host.state == "failed"
    assert "only part of its vision weights" in host.error


def test_a_release_without_its_tower_serves_text(release, tmp_path):
    d = _copy(release[0], tmp_path / "text", lambda k: not k.startswith(TOWER))
    host = _launch(d)
    try:
        assert state.VISION["serve"] is None
        assert "reads text only" in MV.no_vision_why()
    finally:
        host.unload()


def test_a_converted_artifact_binds_the_same_tower(release, tmp_path, served):
    """config.json, the module's own tensor names, no tekken.json."""
    d = tmp_path / "converted"
    d.mkdir()
    config = read_config(release[0])
    (d / "config.json").write_text(json.dumps(config))
    host, serve = served
    want = dict(tree_flatten(serve.family.tower.parameters()))
    mx.save_safetensors(str(d / "model.safetensors"), {
        **want, **dict(tree_flatten(host.model.parameters()))})
    assert registry.vision_weights(config, d)["state"] == "full"
    fam = registry.build("mistral5", str(d), host.model)
    assert fam.load_weights(str(d)) == len(want)
    got = dict(tree_flatten(fam.tower.parameters()))
    assert got.keys() == want.keys()
    assert all(mx.array_equal(got[k], want[k]).item() for k in want)
    assert fam.spec == serve.spec


# --------------------------------------------------------- the released Nano

@pytest.fixture(scope="module")
def nano():
    d = os.environ.get(REAL)
    if not d:
        pytest.skip(f"{REAL} names no Mistral 5 release")
    return Artifact.load(d)


def test_the_released_nano_has_its_tower_counted_apart(nano):
    b = fit.vision_budget(nano)
    # 276 tensors in bf16: 30 layers of 9, and 6 around them
    assert (b["tower_bytes"], b["tower_tensors"]) == (3339231232, 276)
    assert b["tower_outside_bytes"] == 0
    assert fit.vision_off_tower(nano) == b["tower_bytes"]
    s = V.read_settings(str(nano.path), nano.raw_config["vision_config"])
    assert s == (14, 2, 1540, IMG, BREAK, END)
