"""Speech to text: a Whisper speech model's transcript, with word times
from a forced aligner (docs/design/transcription.md).

  speech.py         the speech model a server holds: Whisper, the aligner
                    loaded on the first word request, one request at a time
  models.py         loading Whisper and finding and loading the aligner
  align.py          word times: windows, the aligner's items mapped, repairs
  ffmpeg.py         an upload decoded to 16 kHz mono by the ffmpeg on PATH
  bpe.py            Whisper's byte-level BPE in plain Python (no tiktoken)
  whisper/          Whisper, vendored from mlx-whisper (architecture/)
  qwen3_aligner/    the Qwen3 forced aligner, vendored from mlx-audio
"""
