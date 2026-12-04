# Vendored: the Qwen3 forced aligner from mlx-audio

- taken: 2026-11-17
- from: mlx-audio 0.5.4 (PyPI; https://github.com/Blaizzy/mlx-audio,
  `mlx_audio/stt/models/qwen3_asr/`)
- license: MIT, Copyright 2025 Prince Canuma and contributors (THIRD-PARTY.md)
- weights it runs: `mlx-community/Qwen3-ForcedAligner-0.6B-4bit`

| file | sha256 as taken |
|---|---|
| `qwen3_forced_aligner.py` | `0656ef055e14526cd67673db2246c2579bdffe80da7a1c0b139133858ff05b22` |
| `qwen3_asr.py` | `661e6e930842dcd0cd509a75964f4b0fcf4d935a52011062d2978f050bc6b38d` |
| `config.py` | `3140f69885ecc9ee2682c8aa3c815d479299ee42bfcce241955d678c1ca9015c` |

## What was left out, and the edits

Only what alignment needs; each edit is marked `knurlogic vendored edit N`.

- `qwen3_asr.py`: (1) only AudioEncoder, TextModel,
  `_get_feat_extract_output_lengths` and what they use are kept (the ASR
  model, streaming, chunked and batched generation removed, with tqdm);
  (2) `create_attention_mask` and `scaled_dot_product_attention` are
  mlx-lm's `models.base` functions, which mlx-audio's `lm.models.base`
  copies (same signatures).
- `config.py`: (1) ModelConfig (the ASR model's) removed.
- `qwen3_forced_aligner.py`: (1) audio arrives decoded
  (engine/audio/ffmpeg.py): mlx-audio's `load_audio` for a path removed.
- Loading (mlx-audio's `utils.load_model`) is not vendored: engine/audio/
  models.load_aligner does its steps for this one model (config, sanitize,
  quantize the layers that carry scales, load, post_load_hook).
