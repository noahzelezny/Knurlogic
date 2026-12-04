# Vendored: Whisper from mlx-whisper

- taken: 2026-11-17
- from: mlx-whisper 0.4.3 (PyPI; https://github.com/ml-explore/mlx-examples, `whisper/`)
- license: MIT, Copyright © 2023-2024 Apple Inc. (THIRD-PARTY.md)

| file | sha256 as taken |
|---|---|
| `whisper.py` | `1ccfd1ff754ef6c0bfda3436dfa09e00e0d2e4295c5d75e151570e5eca626154` (unchanged) |
| `decoding.py` | `fae5828b2d80760e6dbcd5a51d7704769dca67cad5d559085d0a08d40964e616` (unchanged) |
| `transcribe.py` | `21f015e0d56c5e6194d07d86d772730940fff52d8f06d55838ae92ebccc24fbb` |
| `audio.py` | `1be84770852520df7c980376e133155b9a0b127ed59f28a297df0a96987b12eb` |
| `tokenizer.py` | `e3e99ba7da8ec897b083f5b65d37711a39d014242902072eb06ad4ea7799a22a` |
| `load_models.py` | `564920c08e93bce34288aa988e701066c3af669c6794d141680094a98dca2f2c` |
| `assets/mel_filters.npz` | `7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c` (unchanged) |
| `assets/multilingual.tiktoken` | `b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126` (unchanged) |
| `assets/gpt2.tiktoken` | `306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930` (unchanged) |

## What was left out, and the edits

Kept as upstream wrote it except for what knurlogic does not use; each
edit is marked `knurlogic vendored edit N` in its file.

- Not taken: `timing.py` (word timestamps: DTW over cross-attention,
  numba, scipy -- the forced aligner times words instead,
  docs/design/transcription.md), `cli.py`, `writers.py`,
  `torch_whisper.py`, `convert.py`, `__init__.py`, `_version.py`.
- `transcribe.py`: (1) takes the loaded model rather than a repo id to
  fetch (ModelHolder removed); (2) tqdm's progress bar removed; (3) the
  `word_timestamps` path and the hallucination-silence skip that needs it
  removed, with `verbose` printing and its unused locals.
- `audio.py`: (1) `load_audio` removed -- engine/audio/ffmpeg.py decodes;
  (2) `log_mel_spectrogram` no longer takes a path; (3) the mel filters
  are opened through engine/model/weight_files (knurlogic's one opener).
- `load_models.py`: (1) a local path only: `snapshot_download` removed, so
  nothing is downloaded; (2) weights opened through engine/model/weight_files.
- `tokenizer.py`: (1) `tiktoken.Encoding` is engine/audio/bpe.Encoding,
  the same encoding in plain Python (tiktoken is not a dependency).
