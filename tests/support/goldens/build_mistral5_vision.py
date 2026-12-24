"""Build the Mistral 5 image preprocessing golden: mlx-vlm's own
Mistral5ImageProcessor (docs/design/mistral5.md names the commit), whose
resize is OpenCV's INTER_AREA, on small images at a small limit.

    # needs mlx-vlm at that commit, transformers and opencv-python
    python tests/support/goldens/build_mistral5_vision.py

The images are noise over a gradient, so a tap in the wrong place shows.
`CASES` (w, h, mode) at LONGEST: a whole token (no resize), both sides grown,
one side grown, both shrunk, both halved exactly, one shrunk while the other
grows (cv2 then takes two neighbours on both), slivers with a side of a few
pixels, and transparent images. in_<i> is the image, out_<i> its pixels.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "mistral5_vision.npz"
LONGEST, STEP = 84, 28
CASES = [(28, 28, "RGB"), (30, 17, "RGB"), (84, 50, "RGB"),
         (201, 127, "RGB"), (168, 112, "RGB"), (89, 81, "RGB"),
         (300, 9, "RGB"), (3, 250, "RGB"), (1, 1, "RGB"), (40, 60, "RGBA"),
         (100, 40, "LA")]


def image(w: int, h: int, mode: str) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    n = len(mode)
    ramp = np.stack([(x * (c + 1) + y * (n - c)) % 200 for c in range(n)], -1)
    noise = np.random.default_rng(w * 1000 + h).integers(0, 56, ramp.shape)
    return (ramp + noise).astype(np.uint8)


def main() -> None:
    import cv2
    from mlx_vlm.models.mistral5.processing_mistral5 import Mistral5ImageProcessor
    from PIL import Image
    proc = Mistral5ImageProcessor(size={"longest_edge": LONGEST},
                                  patch_size=STEP)
    arrays = {}
    for i, case in enumerate(CASES):
        arrays[f"in_{i}"] = a = image(*case)
        out = proc.preprocess([Image.fromarray(a, case[2])])
        arrays[f"out_{i}"] = out["pixel_values"][0].astype(np.float32)
        assert out["pixel_values"][0].shape[1:] == out["image_sizes"][0]
    meta = {"longest": LONGEST, "step": STEP, "cases": CASES,
            "opencv": cv2.__version__}
    np.savez_compressed(OUT, __meta__=json.dumps(meta), **arrays)


if __name__ == "__main__":
    main()
