# Mistral 5 vision -- provenance

- The tower is the vendored `ImageTower` (`../architecture/`, PROVENANCE.md
  there). Nothing is copied here.
- `processor.py` is ported from mlx-vlm `models/mistral5/processing_mistral5.py`
  at 07500b6f9e8e92fd72880dcedec1ddaf5d2a2d92 (MIT): sizes, normalization
  constants, white under transparency. The row layout ([IMG_BREAK] after each
  row, [IMG_END] after the last) is its `processing_mistral3.py`'s.
- The resize there is OpenCV's `INTER_AREA`. OpenCV is not a dependency, so
  `area_resize` computes it in numpy, written from OpenCV's algorithm: a true
  area average when neither side grows, two neighbours on both axes when one
  does. Against cv2 4.13.0 and 5.0.0 on 36 sizes up to 20000 px, the largest
  difference was 6.1e-5 of 255.
- Golden: `tests/support/goldens/mistral5_vision.npz`, made by mlx-vlm's
  processor. Its `models/base.py` was replaced by stubs for that run;
  `preprocess` uses nothing from it.
- Not compared: the maker's own encoder (mistral-common), and its tower
  running. The tower is tested against Pixtral's published arithmetic written
  apart in numpy (tests/engine/test_vision_mistral5.py).

## One difference from the reference

An image over 16.8 million pixels is first shrunk to that many with a bicubic
filter (engine/vision/images.MAX_DECODE_PIXELS, every family), then resized by
area. The reference resizes it by area in one step.
