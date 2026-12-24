"""Mistral 5's image preprocessing: the size an image is served at, and the
maker's area resize (OpenCV's INTER_AREA) in numpy.

Ported from mlx-vlm's `processing_mistral5.py` (MIT; PROVENANCE.md). An
image is never enlarged past the next whole token: its longest edge is
brought under the limit, then each side is rounded up to a multiple of a
merged patch.
"""
from __future__ import annotations

from typing import Any

import numpy as np

#: CLIP's, as the maker normalizes (no file of the release states them)
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
#: cv2 drops an overlap narrower than this many source pixels
_SLIVER = 1e-3


def target_size(w: int, h: int, longest: int, step: int) -> tuple[int, int]:
    """The (width, height) an image is resized to; `step`: a merged patch's
    side in pixels."""
    scale = max(1, max(w, h) / longest)
    w, h = (max(1, round(n / scale)) for n in (w, h))
    return ((w - 1) // step + 1) * step, ((h - 1) // step + 1) * step


def _area_taps(src: int, dst: int) -> tuple[np.ndarray, np.ndarray]:
    """(source index [dst, taps], weight [dst, taps]) that average each
    output pixel over the stretch of source it covers (src >= dst): cv2's
    computeResizeAreaTab."""
    scale = 1.0 / (dst / src)
    lo = np.arange(dst) * scale
    hi = lo + scale
    cover = np.minimum(scale, src - lo)
    last = np.minimum(np.floor(hi), src - 1)
    first = np.minimum(np.ceil(lo), last)
    at = first[:, None] - 1 + np.arange(int((last - first).max()) + 2)
    head, tail = first - lo, hi - last
    w = np.where((at >= first[:, None]) & (at < last[:, None]), 1.0, 0.0)
    w[:, 0] = np.where(head > _SLIVER, head, 0.0)
    w += (at == last[:, None]) * np.where(
        tail > _SLIVER, np.minimum(np.minimum(tail, 1.0), cover), 0.0)[:, None]
    return (np.clip(at, 0, src - 1).astype(np.intp),
            (w / cover[:, None]).astype(np.float32))


def _pair_taps(src: int, dst: int) -> tuple[np.ndarray, np.ndarray]:
    """The same from two neighbours only, which is what cv2 does on BOTH
    axes as soon as one of them grows. On an axis that grows it is the area
    average (a pixel covers two sources at most); on one that shrinks it is
    not, and the maker's pixels are cv2's."""
    inv = dst / src
    i = np.arange(dst)
    at = np.floor(i * (1.0 / inv)).astype(np.intp)
    f = ((i + 1) - (at + 1) * inv).astype(np.float32)
    f = np.where(f <= 0, 0, f - np.floor(f))
    f = np.where(at >= src - 1, 0, f)
    at = np.minimum(at, src - 1)
    return (np.stack([at, np.minimum(at + 1, src - 1)], 1),
            np.stack([1 - f, f], 1).astype(np.float32))


def _along(a: np.ndarray, taps: tuple[np.ndarray, np.ndarray],
           axis: int) -> np.ndarray:
    at, w = taps
    shape = [1] * a.ndim
    shape[axis] = -1
    out = np.take(a, at[:, 0], axis) * w[:, 0].reshape(shape)
    for t in range(1, at.shape[1]):
        out += np.take(a, at[:, t], axis) * w[:, t].reshape(shape)
    return out


def area_resize(a: np.ndarray, w: int, h: int) -> np.ndarray:
    """`a` [H, W, C] at (w, h), in float32: cv2.resize(..., INTER_AREA)."""
    a = np.asarray(a, np.float32)
    sh, sw = a.shape[:2]
    if (sw, sh) == (w, h):
        return a
    taps = _area_taps if w <= sw and h <= sh else _pair_taps
    return _along(_along(a, taps(sw, w), 1), taps(sh, h), 0)


def pixel_values(img: Any, longest: int, step: int) -> np.ndarray:
    """An RGB image -> [3, H, W] float32, resized and normalized."""
    w, h = img.size
    a = area_resize(np.asarray(img), *target_size(w, h, longest, step))
    a = (a / 255.0 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return a.transpose(2, 0, 1)
