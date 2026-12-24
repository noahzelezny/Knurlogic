"""Mistral 5's images: the Family that `registry.build("mistral5", ...)`
resolves to (docs/design/vision-contracts.md).

  processor.py  the maker's resize and normalization.

The tower is the vendored `ImageTower`, loaded apart from the trunk.

An image is a grid of rows of [IMG], each row closed by [IMG_BREAK] and the
last by [IMG_END]. The whole block is the image's run in the key, so
`feats` holds a row for each: the tower's where the token is [IMG], the text
model's own embedding of the token where it is a break or the end.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

from knurlogic.engine.model import weight_files
from knurlogic.engine.vision import (
    EncodedImage,
    Family,
    ImageRef,
    VisionSpec,
    proc_hash,
)

from ..tokenizer import TEKKEN
from .processor import MEAN, STD, pixel_values


class ImageSettings(NamedTuple):
    """How the maker's tokenizer lays an image out."""

    patch: int          # pixels
    merge: int          # patches a side of one token
    longest: int        # pixels: a longer edge is brought down to it
    image: int          # token ids
    row_break: int
    end: int

    @property
    def step(self) -> int:
        """A token's side in pixels."""
        return self.patch * self.merge


def read_settings(model_path: str, vision: dict[str, Any]) -> ImageSettings:
    """From the artifact's config, `vision` being its vision_config. Where
    there is a tekken.json its size limit and token ids are used, as the
    maker's tokenizer does. Raises ValueError where the two describe
    different patches, or an image the tower has no positions for."""
    of = {"patch": vision["patch_size"], "merge": vision["spatial_merge_size"],
          "longest": vision.get("max_image_size") or vision["image_size"],
          "image": vision["image_token_id"],
          "row_break": vision.get("image_break_token_id"),
          "end": vision.get("image_end_token_id")}
    f = Path(model_path) / TEKKEN
    if f.is_file():
        tekken = json.loads(f.read_text())
        image = tekken.get("image") or {}
        given = (image.get("image_patch_size", of["patch"]),
                 image.get("spatial_merge_size", of["merge"]))
        if given != (of["patch"], of["merge"]):
            raise ValueError(
                f"{TEKKEN} cuts images in patches of {given[0]} merged "
                f"{given[1]} a side; the tower takes {of['patch']} and "
                f"{of['merge']}")
        of["longest"] = image.get("max_image_size", of["longest"])
        ids = {t["token_str"]: t["rank"]
               for t in tekken.get("special_tokens") or ()}
        for key, name in (("image", "[IMG]"), ("row_break", "[IMG_BREAK]"),
                          ("end", "[IMG_END]")):
            of[key] = ids.get(name, of[key])
    missing = [k for k, v in of.items() if v is None]
    if missing:
        raise ValueError(f"mistral5 vision: neither {TEKKEN} nor the config "
                         f"gives {', '.join(missing)}")
    s = ImageSettings(**{k: int(v) for k, v in of.items()})
    if -(-s.longest // s.step) * s.step > int(vision["image_size"]):
        raise ValueError(
            f"mistral5 vision: images up to {s.longest} px a side do not fit "
            f"the tower's {vision['image_size']} px position grid")
    return s


class Mistral5Vision(Family):
    """`Family` for mistral5: the trunk has no positions, attention over an
    image is causal."""

    ALPHA_BACKGROUND = "white"

    def __init__(self, text_model: Any, config: dict[str, Any],
                 settings: ImageSettings):
        self.text_model = text_model
        self.config = config
        self.settings = s = settings
        self.image_token_id = s.image
        self.spec = VisionSpec(
            family="mistral5", image_token_id=s.image, patch=s.patch,
            merge=s.merge, min_pixels=s.step ** 2, max_pixels=s.longest ** 2,
            fixed_tokens=None,
            proc_hash=proc_hash({**s._asdict(), "family": "mistral5",
                                 "mean": MEAN, "std": STD,
                                 "resize": "cv2-area"}))
        self.tower: Any = None      # built by load_weights: mlx

    def load_weights(self, model_path: str) -> int:
        import mlx.core as mx
        from mlx_lm.models.mistral5 import ImageTower, ModelConfig
        from mlx_lm.models.mistral5.weights import TOWER_PREFIXES, tower_weights

        from knurlogic.engine.model.packed import quantize_like
        config = ModelConfig.from_dict(self.config)
        weights = tower_weights(
            weight_files.tensors_under(model_path, TOWER_PREFIXES), config)
        self.tower = ImageTower(config)
        quantize_like(self.tower, weights, model_path)
        self.tower.load_weights(list(weights.items()), strict=True)
        self.tower.eval()
        mx.eval(self.tower.parameters())
        return len(weights)

    def preprocess(self, img: Any, sha: str) -> tuple[dict[str, Any], ImageRef]:
        s = self.settings
        px = pixel_values(img, s.longest, s.step)
        h, w = px.shape[1:]
        rows, cols = h // s.step, w // s.step
        ref = ImageRef(sha=sha, proc_hash=self.spec.proc_hash,
                       n_tokens=rows * (cols + 1),      # a break or end a row
                       grid_thw=(1, h // s.patch, w // s.patch))
        return {"pixel_values": px, "rows": rows}, ref

    def encode(self, pixels: dict[str, Any], ref: ImageRef) -> EncodedImage:
        import mlx.core as mx

        rows, s = pixels["rows"], self.settings
        grid = self.tower(mx.array(pixels["pixel_values"]))
        grid = grid.reshape(rows, -1, grid.shape[-1])
        closing = self.embed_tokens(self.text_model)(
            mx.array([s.row_break] * (rows - 1) + [s.end]))
        feats = mx.concatenate([grid, closing[:, None]], axis=1).flatten(0, 1)
        mx.eval(feats)
        if feats.shape[0] != ref.n_tokens:
            raise ValueError(f"mistral5 tower made {feats.shape[0]} rows; "
                             f"the image has {ref.n_tokens} tokens")
        return EncodedImage(ref=ref, feats=feats)

    def placeholder_text(self, _ref: ImageRef) -> str:
        return "[IMG]"


def build(model_path: str, text_model: Any, config: dict[str, Any]):
    vision = config.get("vision_config")
    if not vision:
        return None
    return Mistral5Vision(text_model, config,
                          read_settings(model_path, vision))
