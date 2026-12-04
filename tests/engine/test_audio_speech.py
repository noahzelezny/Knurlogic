"""engine/audio/speech.py with fake models: Whisper loads at warm and a
failure is said in status; word times with no aligner are refused before
any decode; the aligner loads once, on the first word request; the
footprint counts both models; languages are checked against Whisper's."""

from pathlib import Path

import numpy as np
import pytest

from knurlogic.engine.audio import speech as S

pytest.importorskip("mlx.core")
from knurlogic.engine.audio.whisper.architecture import (
    transcribe as T,
)

RATE = 16000


class FakeItem:
    def __init__(self, text, start, end):
        self.text, self.start_time, self.end_time = text, start, end


class FakeAligner:
    def __init__(self):
        self.calls = []

    def generate(self, window, text, language):
        self.calls.append((len(window), text, language))
        return [FakeItem(t, 0.25 + 0.3 * i, 0.45 + 0.3 * i)
                for i, t in enumerate(text.split())]


@pytest.fixture
def whisper(monkeypatch):
    """Whisper's decode loop replaced: two segments, one of them empty."""
    seen = []

    def transcribe(audio, *, model, temperature, initial_prompt, **opts):
        seen.append((temperature, initial_prompt, opts))
        return {"text": " Hello there.", "language": opts.get("language", "en"),
                "segments": [
                    {"id": 0, "start": 0.0, "end": 1.0, "text": " Hello there."},
                    {"id": 1, "start": 1.0, "end": 1.0, "text": ""}]}
    monkeypatch.setattr(T, "transcribe", transcribe)
    return seen


def _speech(aligner_path=None, loads=None, aligners=None):
    loads = [] if loads is None else loads
    aligners = [] if aligners is None else aligners

    def load_aligner(p):
        aligners.append(p)
        return FakeAligner()
    return S.Speech("/fake/whisper",
                    load_whisper=lambda p: loads.append(p) or object(),
                    find_aligner=lambda: aligner_path,
                    load_aligner=load_aligner)


def test_warm_loads_whisper_and_says_ready():
    loads = []
    sp = _speech(loads=loads)
    sp.warm()
    assert loads == ["/fake/whisper"]
    assert sp.status() == {"state": "ready", "error": "", "aligner": None}


def test_a_failed_load_is_in_status():
    def boom(_p):
        raise OSError("no weights")
    sp = S.Speech("/fake", load_whisper=boom, find_aligner=lambda: None)
    sp.warm()
    assert sp.status()["state"] == "failed"
    assert "no weights" in sp.status()["error"]


def test_segments_without_text_are_dropped_and_renumbered(whisper):
    got = _speech().transcribe(np.zeros(RATE, np.float32), S.Request())
    assert got.text == "Hello there." and got.duration == 1.0
    assert [s["id"] for s in got.segments] == [0]


def test_a_segment_ending_past_the_audio_ends_with_it(whisper):
    """Whisper's last timestamp can pass the audio's end (6.36 s on a
    6.19 s clip, measured): the segment ends with the audio."""
    got = _speech().transcribe(np.zeros(RATE // 2, np.float32), S.Request())
    assert got.duration == 0.5 and got.segments[0]["end"] == 0.5
    assert got.aligned is None


def test_temperature_zero_is_the_fallback_ladder(whisper):
    sp = _speech()
    sp.transcribe(np.zeros(RATE, np.float32), S.Request(prompt="Knurlogic"))
    sp.transcribe(np.zeros(RATE, np.float32),
                  S.Request(temperature=0.4, language="German"))
    assert whisper[0][:2] == (S.TEMPERATURE_LADDER, "Knurlogic")
    assert whisper[1][0] == (0.4,) and whisper[1][2]["language"] == "de"


def test_words_without_an_aligner_are_refused_before_decoding(whisper):
    sp = _speech()
    with pytest.raises(S.AlignerMissing, match="Qwen3-ForcedAligner"):
        sp.transcribe(np.zeros(RATE, np.float32), S.Request(words=True))
    assert whisper == []


def test_the_aligner_loads_once_on_the_first_word_request(whisper):
    aligners = []
    sp = _speech(aligner_path=Path("/fake/aligner"), aligners=aligners)
    sp.warm()
    assert aligners == [] and sp.status()["aligner"] == "found"
    for _ in range(2):
        got = sp.transcribe(np.zeros(2 * RATE, np.float32),
                            S.Request(words=True))
    assert aligners == [Path("/fake/aligner")]
    assert sp.status()["aligner"] == "loaded"
    assert [(w.text, w.start) for w in got.aligned.words] == [
        ("Hello", 0.25), ("there.", 0.55)]
    assert got.aligned.untimed == []


def test_an_aligner_that_appears_later_is_found():
    found = []
    sp = S.Speech("/fake", load_whisper=lambda p: object(),
                  find_aligner=lambda: found[0] if found else None)
    with pytest.raises(S.AlignerMissing):
        sp.check(S.Request(words=True))
    found.append(Path("/now/here"))
    sp.check(S.Request(words=True))


def test_the_footprint_counts_the_aligner(monkeypatch):
    from knurlogic.machine import artifact
    monkeypatch.setattr(artifact, "bytes_on_disk",
                        lambda p: {"/w": 1600, "/a": 900}[str(p)])
    sp = S.Speech("/w", find_aligner=lambda: Path("/a"))
    assert sp.footprint_bytes() == 2500
    sp = S.Speech("/w", find_aligner=lambda: None)
    assert sp.footprint_bytes() == 1600


@pytest.mark.parametrize("code, ok", [
    (None, True), ("en", True), ("EN", True), ("german", True),
    ("xx", False), ("klingon", False)])
def test_languages_are_whispers(code, ok):
    assert (S.language_refusal(code) is None) is ok


def test_a_language_label_is_whispers_name():
    assert S.language_label("en") == "english"
    assert S.language_label("zz") == "zz"
