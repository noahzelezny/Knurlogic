"""engine/audio/ffmpeg.py: a missing ffmpeg and a file with no audio are
named errors, ffmpeg's own failure is said in its words, and (where
ffmpeg is installed) a WAV the stdlib writes decodes to 16 kHz mono."""

import io
import shutil
import subprocess
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from knurlogic.engine.audio import ffmpeg


def test_no_ffmpeg_on_path_is_a_named_error(monkeypatch):
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _name: None)
    with pytest.raises(ffmpeg.FfmpegMissing, match="ffmpeg on PATH"):
        ffmpeg.decode(b"RIFF")


def _ran(monkeypatch, returncode=0, stdout=b"", stderr=b""):
    seen = []
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _name: "/fake/ffmpeg")

    def run(cmd, **_kw):
        seen.append(cmd)
        return SimpleNamespace(returncode=returncode, stdout=stdout,
                               stderr=stderr)
    monkeypatch.setattr(ffmpeg.subprocess, "run", run)
    return seen


def test_a_file_with_no_audio_track_is_no_audio(monkeypatch):
    _ran(monkeypatch, 1, stderr=b"Stream map '0:a:0' matches no streams.")
    with pytest.raises(ffmpeg.NoAudio):
        ffmpeg.decode(b"video")


def test_a_file_ffmpeg_cannot_read_says_why(monkeypatch):
    _ran(monkeypatch, 1, stderr=b"noise\nInvalid data found when processing")
    with pytest.raises(ffmpeg.AudioError, match="Invalid data found"):
        ffmpeg.decode(b"junk")


def test_the_samples_are_scaled_int16(monkeypatch):
    cmd = _ran(monkeypatch, stdout=np.array([0, 16384, -32768],
                                            np.int16).tobytes())
    got = ffmpeg.decode(b"x")
    assert got.dtype == np.float32
    assert got.tolist() == [0.0, 0.5, -1.0]
    assert cmd[0][0] == "/fake/ffmpeg" and "16000" in cmd[0]


def test_a_stuck_decode_is_an_audio_error(monkeypatch):
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _name: "/fake/ffmpeg")

    def run(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    monkeypatch.setattr(ffmpeg.subprocess, "run", run)
    with pytest.raises(ffmpeg.AudioError, match="did not finish"):
        ffmpeg.decode(b"x", timeout_s=1)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_a_stereo_wav_decodes_to_mono_at_16k():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(np.zeros(8000 * 2, np.int16).tobytes())   # 1 s
    got = ffmpeg.decode(buf.getvalue())
    assert abs(len(got) - ffmpeg.SAMPLE_RATE) < 100
