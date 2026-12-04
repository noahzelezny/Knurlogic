"""An upload decoded to 16 kHz mono float32 by the `ffmpeg` on PATH.

ffmpeg is not a Python dependency: it is found with `shutil.which` when a
request needs it, so a speech model still loads where it is missing and
the request is told why (FfmpegMissing) rather than shown a stack trace.
Video in, its first audio track out; a file with no audio track is
NoAudio. The upload is written to a temporary file first: an MP4 or MOV
whose index is at its end (what phones record) needs a seekable input,
which a pipe is not.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

#: Whisper's and the aligner's input rate, Hz.
SAMPLE_RATE = 16000

#: The longest a decode may take, seconds: a two-hour file decodes in well
#: under a minute; past this ffmpeg is stuck on its input.
DECODE_TIMEOUT_S = 600.0


class AudioError(Exception):
    """The upload could not be turned into samples; `str()` says why."""


class FfmpegMissing(AudioError):
    """No `ffmpeg` on PATH."""


class NoAudio(AudioError):
    """ffmpeg read the file but found no audio in it."""


def ffmpeg_path() -> str | None:
    """The ffmpeg this process would run, or None."""
    return shutil.which("ffmpeg")


def decode(data: bytes, *, timeout_s: float = DECODE_TIMEOUT_S) -> np.ndarray:
    """`data` (any container ffmpeg reads) as mono float32 samples in
    [-1, 1) at SAMPLE_RATE."""
    exe = ffmpeg_path()
    if exe is None:
        raise FfmpegMissing("transcription needs ffmpeg on PATH to decode "
                            "audio (brew install ffmpeg)")
    with tempfile.TemporaryDirectory(prefix="knurlogic-audio-") as tmp:
        src = Path(tmp) / "upload"
        src.write_bytes(data)
        cmd = [exe, "-nostdin", "-hide_banner", "-loglevel", "error",
               "-i", str(src), "-map", "0:a:0", "-vn", "-ac", "1",
               "-ar", str(SAMPLE_RATE), "-f", "s16le", "-acodec", "pcm_s16le",
               "pipe:1"]
        try:
            run = subprocess.run(cmd, capture_output=True,
                                 timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            raise AudioError(f"ffmpeg did not finish decoding in "
                             f"{timeout_s:.0f} s") from None
    err = run.stderr.decode(errors="replace").strip()
    if run.returncode != 0:
        if "matches no streams" in err or "does not contain any stream" in err:
            raise NoAudio("the file has no audio track")
        raise AudioError("ffmpeg could not decode the file: "
                         + (err.splitlines()[-1] if err else
                            f"exit {run.returncode}"))
    if not run.stdout:
        raise NoAudio("the file has no audio track")
    return np.frombuffer(run.stdout, np.int16).astype(np.float32) / 32768.0
