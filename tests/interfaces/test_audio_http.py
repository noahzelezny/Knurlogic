"""interfaces/http/audio.py: multipart parsing, the request's checks, the
response formats (SRT and WebVTT cue times), and the server over real
sockets with a fake speech model -- its refusals in OpenAI's error shape,
a chat route on a speech port and the audio route on a chat port."""

import json
import threading
import urllib.error
import urllib.request
import uuid
from types import SimpleNamespace

import pytest

from knurlogic.engine.audio import align as A
from knurlogic.engine.audio import ffmpeg
from knurlogic.engine.audio import speech as S
from knurlogic.interfaces.http import audio as H
from knurlogic.interfaces.http import openai as O


def _form(fields, boundary=None):
    """(content type, body) of a multipart/form-data request."""
    b = boundary or uuid.uuid4().hex
    body = b""
    for name, value in fields:
        if isinstance(value, bytes):
            body += (f'--{b}\r\nContent-Disposition: form-data; name="{name}";'
                     f' filename="clip.m4a"\r\nContent-Type: audio/mp4\r\n\r\n'
                     ).encode() + value + b"\r\n"
        else:
            body += (f'--{b}\r\nContent-Disposition: form-data; '
                     f'name="{name}"\r\n\r\n{value}\r\n').encode()
    return f"multipart/form-data; boundary={b}", body + f"--{b}--\r\n".encode()


# --- multipart -------------------------------------------------------------

def test_multipart_gives_each_field_and_the_file_bytes_as_sent():
    audio = bytes(range(256)) * 4 + b"\r\n--not-the-boundary\r\n"
    ctype, body = _form([("file", audio), ("model", "whisper-x"),
                         ("timestamp_granularities[]", "word"),
                         ("timestamp_granularities[]", "segment")])
    got = H.multipart(ctype, body)
    assert got["file"][0].data == audio
    assert got["file"][0].filename == "clip.m4a"
    assert got["file"][0].content_type == "audio/mp4"
    assert got["model"][0].text == "whisper-x"
    assert [p.text for p in got["timestamp_granularities[]"]] == [
        "word", "segment"]


@pytest.mark.parametrize("ctype", ["application/json",
                                   "multipart/form-data"])
def test_a_body_that_is_not_multipart_is_a_400(ctype):
    with pytest.raises(O.ApiError) as e:
        H.multipart(ctype, b"{}")
    assert e.value.status == 400


# --- the request's fields --------------------------------------------------

def _asked(*fields):
    return H.asked(H.multipart(*_form(fields)))


def test_defaults_are_openais():
    a = _asked(("file", b"x"))
    assert (a.response_format, a.temperature, a.language, a.prompt,
            a.granularities, a.words, a.segments) == (
        "json", 0.0, None, None, (), False, True)


def test_word_only_leaves_segments_out():
    a = _asked(("file", b"x"), ("response_format", "verbose_json"),
               ("timestamp_granularities[]", "word"))
    assert a.words and not a.segments


@pytest.mark.parametrize("fields, param", [
    ([("model", "m")], "file"),
    ([("file", b"x"), ("response_format", "mp3")], "response_format"),
    ([("file", b"x"), ("temperature", "hot")], "temperature"),
    ([("file", b"x"), ("temperature", "1.5")], "temperature"),
    ([("file", b"x"), ("response_format", "verbose_json"),
      ("timestamp_granularities[]", "char")], "timestamp_granularities"),
    ([("file", b"x"), ("timestamp_granularities[]", "word")],
     "timestamp_granularities"),
])
def test_a_field_it_cannot_take_is_a_400_naming_it(fields, param):
    with pytest.raises(O.ApiError) as e:
        _asked(*fields)
    assert e.value.status == 400 and e.value.param == param


# --- formats ---------------------------------------------------------------

SEGS = [{"id": 0, "seek": 0, "start": 0.0, "end": 1.5, "text": " Hello.",
         "tokens": [1], "temperature": 0.0, "avg_logprob": -0.1,
         "compression_ratio": 1.0, "no_speech_prob": 0.0},
        {"id": 1, "seek": 0, "start": 3661.0456, "end": 3662.5,
         "text": " Again."}]


@pytest.mark.parametrize("seconds, sep, want", [
    (0.0, ",", "00:00:00,000"), (1.5, ",", "00:00:01,500"),
    (3661.0456, ".", "01:01:01.046"), (59.9996, ",", "00:01:00,000")])
def test_cue_times(seconds, sep, want):
    assert H.timestamp(seconds, sep) == want


def test_srt():
    assert H.srt(SEGS) == ("1\n00:00:00,000 --> 00:00:01,500\nHello.\n\n"
                           "2\n01:01:01,046 --> 01:01:02,500\nAgain.\n\n")


def test_vtt():
    assert H.vtt(SEGS) == ("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello."
                           "\n\n01:01:01.046 --> 01:01:02.500\nAgain.\n\n")


def _transcript(words=True):
    ws = [A.Word("Hello.", 0.1, 0.5, 0, timed=True),
          A.Word("Again.", 3661.1, 3661.6, 1, timed=False)]
    aligned = A.Aligned(ws, [A.Window(0, 2, 0, 2, matched=1)]) if words \
        else None
    return S.Transcript("Hello. Again.", "en", 3662.5, SEGS, aligned)


def test_verbose_json_words_are_exactly_openais_three_fields():
    req = _asked(("file", b"x"), ("response_format", "verbose_json"),
                 ("timestamp_granularities[]", "word"),
                 ("timestamp_granularities[]", "segment"))
    doc = H.verbose(_transcript(), req, "english")
    assert doc["task"] == "transcribe" and doc["language"] == "english"
    assert doc["duration"] == 3662.5 and doc["text"] == "Hello. Again."
    assert [set(w) for w in doc["words"]] == [{"word", "start", "end"}] * 2
    assert doc["words"][0] == {"word": "Hello.", "start": 0.1, "end": 0.5}
    assert set(doc["segments"][0]) == set(H.SEGMENT_FIELDS)
    assert doc["knurlogic"] == {"alignment": {
        "windows": [{"start": 0.0, "end": 3662.5, "words": 2, "matched": 1,
                     "aligned": True}],
        "untimed": [1]}}


def test_verbose_json_without_words_has_no_alignment_report():
    req = _asked(("file", b"x"), ("response_format", "verbose_json"))
    doc = H.verbose(_transcript(words=False), req, "english")
    assert "words" not in doc and "knurlogic" not in doc
    assert len(doc["segments"]) == 2


# --- the server ------------------------------------------------------------

class FakeSpeech:
    state, loaded_at = "ready", 0.0

    def __init__(self, aligner=True):
        self.aligner = aligner
        self.seen = []

    def status(self):
        return {"state": self.state, "error": "", "aligner": None}

    def check(self, request):
        if request.words and not self.aligner:
            raise S.AlignerMissing("no aligner here")

    def transcribe(self, samples, request):
        self.seen.append(request)
        return _transcript(words=request.words)

    def footprint_bytes(self):
        return 7


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(ffmpeg, "decode", lambda data: [0.0] * 16)
    sp = FakeSpeech()
    app = H.SpeechApp(sp, served=lambda: {"id": "whisper-test",
                                          "capabilities": ["audio"],
                                          "size_bytes": 7})
    srv = H.make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", sp
    srv.shutdown()


def _post(url, fields=None, raw=None, ctype=None):
    if raw is None:
        ctype, raw = _form(fields)
    req = urllib.request.Request(url, raw, {"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers["Content-Type"], r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers["Content-Type"], e.read().decode()


def test_json_is_the_text(server):
    url, sp = server
    code, ctype, body = _post(url + "/v1/audio/transcriptions",
                              [("file", b"x"), ("model", "whisper-test"),
                               ("language", "en"), ("prompt", "Knurlogic")])
    assert code == 200 and ctype == "application/json"
    assert json.loads(body) == {"text": "Hello. Again."}
    assert sp.seen[0] == S.Request(language="en", prompt="Knurlogic")


@pytest.mark.parametrize("fmt, ctype, start", [
    ("text", "text/plain; charset=utf-8", "Hello. Again.\n"),
    ("srt", "text/plain; charset=utf-8", "1\n00:00:00,000 --> "),
    ("vtt", "text/vtt; charset=utf-8", "WEBVTT\n\n")])
def test_text_formats(server, fmt, ctype, start):
    url, _ = server
    code, got_type, body = _post(url + "/v1/audio/transcriptions",
                                 [("file", b"x"), ("response_format", fmt)])
    assert code == 200 and got_type == ctype and body.startswith(start)


def test_words_over_the_wire(server):
    url, sp = server
    code, _, body = _post(url + "/v1/audio/transcriptions",
                          [("file", b"x"), ("response_format", "verbose_json"),
                           ("timestamp_granularities[]", "word")])
    doc = json.loads(body)
    assert code == 200 and sp.seen[0].words
    assert doc["words"][1] == {"word": "Again.", "start": 3661.1,
                               "end": 3661.6}
    assert doc["knurlogic"]["alignment"]["untimed"] == [1]
    assert "segments" not in doc


def _error(body):
    err = json.loads(body)["error"]
    assert set(err) == {"message", "type", "param", "code"}
    return err


def test_no_aligner_is_a_400_naming_it(server):
    url, sp = server
    sp.aligner = False
    code, _, body = _post(url + "/v1/audio/transcriptions",
                          [("file", b"x"), ("response_format", "verbose_json"),
                           ("timestamp_granularities[]", "word")])
    err = _error(body)
    assert code == 400 and err["code"] == "aligner_missing"
    assert err["param"] == "timestamp_granularities"


def test_no_ffmpeg_is_a_503_saying_so(server, monkeypatch):
    url, _ = server

    def missing(_data):
        raise ffmpeg.FfmpegMissing("transcription needs ffmpeg on PATH")
    monkeypatch.setattr(ffmpeg, "decode", missing)
    code, _, body = _post(url + "/v1/audio/transcriptions", [("file", b"x")])
    err = _error(body)
    assert code == 503 and err["code"] == "ffmpeg_missing"
    assert "ffmpeg on PATH" in err["message"]


def test_audio_it_cannot_decode_is_a_400_on_file(server, monkeypatch):
    url, _ = server

    def no_audio(_data):
        raise ffmpeg.NoAudio("the file has no audio track")
    monkeypatch.setattr(ffmpeg, "decode", no_audio)
    code, _, body = _post(url + "/v1/audio/transcriptions", [("file", b"x")])
    assert code == 400 and _error(body)["param"] == "file"


def test_an_unknown_language_is_a_400(server):
    url, _ = server
    code, _, body = _post(url + "/v1/audio/transcriptions",
                          [("file", b"x"), ("language", "klingon")])
    assert code == 400 and _error(body)["param"] == "language"


def test_a_chat_route_on_a_speech_port_is_a_400(server):
    url, _ = server
    code, _, body = _post(url + "/v1/chat/completions", raw=b"{}",
                          ctype="application/json")
    assert code == 400 and "a speech model" in _error(body)["message"]


def test_models_lists_it_with_capability_audio(server):
    url, _ = server
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
        (m,) = json.loads(r.read())["data"]
    assert m["id"] == "whisper-test" and m["capabilities"] == ["audio"]
    assert m["status"] == "ready"


def test_the_audio_route_on_a_chat_port_is_a_400():
    from knurlogic.interfaces.http.server import App, make_server
    sched = SimpleNamespace(host=SimpleNamespace(state="ready", path=None,
                                                 tokenizer=None))
    app = App(sched, served=lambda: {"id": "chat", "capabilities": ["text"]})
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code, _, body = _post(
            f"http://127.0.0.1:{srv.server_address[1]}"
            "/v1/audio/transcriptions", [("file", b"x")])
    finally:
        srv.shutdown()
    assert code == 400 and "needs a speech model" in _error(body)["message"]


# --- `knurlogic serve` on a speech artifact --------------------------------

def _whisper_artifact(tmp_path):
    from knurlogic.machine.artifact import Artifact
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "whisper"}))
    return Artifact.load(tmp_path)


def test_serve_hands_a_speech_artifact_to_the_audio_server(tmp_path,
                                                           monkeypatch):
    from knurlogic.interfaces import serve
    art = _whisper_artifact(tmp_path)
    assert art.kind == "speech"
    seen = []
    monkeypatch.setattr(H, "serve",
                        lambda a, host, port, settings: seen.append(port) or 0)
    assert serve.run(str(tmp_path), "127.0.0.1", 18766, 0, None) == 0
    assert seen == [18766]


def test_a_speech_model_is_refused_split(tmp_path):
    from knurlogic.cluster import REFUSED_EXIT
    from knurlogic.interfaces import serve
    assert serve.serve_speech(_whisper_artifact(tmp_path), "127.0.0.1", 0,
                              None, {"world": 2}) == REFUSED_EXIT
