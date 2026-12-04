"""A speech model's server: POST /v1/audio/transcriptions in OpenAI's
shape, with the /v1/models, /v1/residency, /health and page routes every
knurlogic server answers (model_server.py), so the page lists, routes to
and unloads it like any model.

  multipart/form-data: file, model, language?, prompt?, temperature?,
  response_format? (json | text | srt | vtt | verbose_json),
  timestamp_granularities[]? (segment | word; verbose_json only)

`word` means transcribe, then align (engine/audio/align.py): verbose_json's
`words[]` is exactly OpenAI's {word, start, end}, and a `knurlogic` object
says per window whether alignment held and lists, by index, the words
whose times were not measured. The chat routes on this port answer 400
("a speech model"), as a chat model's port answers 400 on this route.

Design: docs/design/transcription.md.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import HTTP
from typing import TYPE_CHECKING

from . import model_server
from . import openai as O
from .model_server import ModelApp, ModelHandler, residency_row
from .server import AUDIO_PATHS, INFERENCE

if TYPE_CHECKING:
    from knurlogic.engine.audio.speech import Speech, Transcript

logger = logging.getLogger(__name__)

TRANSCRIPTIONS_PATH = AUDIO_PATHS[0]
FORMATS = ("json", "text", "srt", "vtt", "verbose_json")
GRANULARITIES = ("segment", "word")


@dataclass(frozen=True)
class Part:
    """One multipart field: its bytes, and the filename and content type
    a file part carries."""
    data: bytes
    filename: str | None = None
    content_type: str = "text/plain"

    @property
    def text(self) -> str:
        return self.data.decode("utf-8", errors="replace")


def multipart(content_type: str, raw: bytes) -> dict[str, list[Part]]:
    """A multipart/form-data body's fields by name, each a list (a field
    may repeat: `timestamp_granularities[]`). Parsed by the stdlib's MIME
    parser, the body read whole and bounded by the server first."""
    if not content_type.lower().startswith("multipart/form-data") \
            or "boundary=" not in content_type:
        raise O.ApiError(400, "send the audio as multipart/form-data "
                              "(a `file` field)")
    msg = BytesParser(EmailMessage, policy=HTTP).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + raw)
    if not msg.is_multipart():
        raise O.ApiError(400, "the multipart body could not be read")
    out: dict[str, list[Part]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not isinstance(name, str):
            continue
        data = part.get_payload(decode=True)
        out.setdefault(name, []).append(Part(
            data if isinstance(data, bytes) else b"", part.get_filename(),
            part.get_content_type()))
    return out


@dataclass(frozen=True)
class Asked:
    """A transcription request's fields, checked."""
    audio: bytes
    language: str | None
    prompt: str | None
    temperature: float
    response_format: str
    granularities: tuple[str, ...]

    @property
    def words(self) -> bool:
        return "word" in self.granularities

    @property
    def segments(self) -> bool:
        return "segment" in self.granularities or not self.granularities


def _one(fields: dict[str, list[Part]], name: str) -> str | None:
    got = fields.get(name)
    return got[-1].text.strip() if got else None


def asked(fields: dict[str, list[Part]]) -> Asked:
    """The request in `fields`; a field it cannot take is a 400 naming it."""
    files = fields.get("file") or []
    if not files or not files[0].data:
        raise O.ApiError(400, "no audio: send it as the `file` field",
                         param="file")
    fmt = _one(fields, "response_format") or "json"
    if fmt not in FORMATS:
        raise O.ApiError(400, f"response_format must be one of "
                              f"{', '.join(FORMATS)}", param="response_format")
    try:
        temp = float(_one(fields, "temperature") or 0)
    except ValueError:
        raise O.ApiError(400, "temperature must be a number",
                         param="temperature") from None
    if not 0 <= temp <= 1:
        raise O.ApiError(400, "temperature must be between 0 and 1",
                         param="temperature")
    grans = tuple(dict.fromkeys(
        p.text.strip() for key in ("timestamp_granularities[]",
                                   "timestamp_granularities")
        for p in fields.get(key, [])))
    if bad := [g for g in grans if g not in GRANULARITIES]:
        raise O.ApiError(400, f"timestamp_granularities: {bad[0]!r} is not "
                              "segment or word",
                         param="timestamp_granularities")
    if grans and fmt != "verbose_json":
        raise O.ApiError(400, "timestamp_granularities needs "
                              "response_format verbose_json",
                         param="timestamp_granularities")
    return Asked(files[0].data, _one(fields, "language") or None,
                 _one(fields, "prompt") or None, temp, fmt, grans)


def timestamp(seconds: float, sep: str) -> str:
    """HH:MM:SS<sep>mmm: SRT's (",") and WebVTT's (".") cue time."""
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def srt(segments: list[dict]) -> str:
    """The segments as SubRip cues, numbered from 1."""
    return "".join(
        f"{i}\n{timestamp(s['start'], ',')} --> {timestamp(s['end'], ',')}\n"
        f"{str(s['text']).strip()}\n\n"
        for i, s in enumerate(segments, 1))


def vtt(segments: list[dict]) -> str:
    """The segments as a WebVTT file."""
    return "WEBVTT\n\n" + "".join(
        f"{timestamp(s['start'], '.')} --> {timestamp(s['end'], '.')}\n"
        f"{str(s['text']).strip()}\n\n" for s in segments)


#: verbose_json's segment fields: OpenAI's, in its order
SEGMENT_FIELDS = ("id", "seek", "start", "end", "text", "tokens",
                  "temperature", "avg_logprob", "compression_ratio",
                  "no_speech_prob")


def verbose(t: Transcript, request: Asked, language: str) -> dict:
    """OpenAI's verbose_json for `t`, with the `knurlogic` alignment
    report when word times were asked for."""
    doc: dict = {"task": "transcribe", "language": language,
                 "duration": t.duration, "text": t.text}
    if request.segments:
        doc["segments"] = [{k: s[k] for k in SEGMENT_FIELDS if k in s}
                           for s in t.segments]
    if request.words and t.aligned is not None:
        doc["words"] = [{"word": w.text, "start": w.start, "end": w.end}
                        for w in t.aligned.words]
        doc["knurlogic"] = {"alignment": {
            "windows": [w.to_json(t.segments) for w in t.aligned.windows],
            "untimed": t.aligned.untimed}}
    return doc


def rendered(t: Transcript, request: Asked, language: str) -> tuple:
    """(body, content type) of `t` in the request's response_format."""
    fmt = request.response_format
    if fmt == "json":
        return json.dumps({"text": t.text}).encode(), "application/json"
    if fmt == "verbose_json":
        return (json.dumps(verbose(t, request, language)).encode(),
                "application/json")
    text = {"text": t.text + "\n", "srt": srt(t.segments),
            "vtt": vtt(t.segments)}[fmt]
    return text.encode(), ("text/vtt; charset=utf-8" if fmt == "vtt"
                           else "text/plain; charset=utf-8")


@dataclass
class SpeechApp(ModelApp):
    """The speech model beside model_server.ModelApp's routes and guards."""
    speech: Speech

    def transcribe(self, content_type: str, raw: bytes) -> tuple:
        """POST /v1/audio/transcriptions: (body, content type); a refusal
        or a failure is an ApiError."""
        from knurlogic.engine.audio import ffmpeg
        from knurlogic.engine.audio import speech as S
        request = asked(multipart(content_type, raw))
        if why := S.language_refusal(request.language):
            raise O.ApiError(400, why, param="language")
        wanted = S.Request(language=request.language, prompt=request.prompt,
                           temperature=request.temperature,
                           words=request.words)
        self.count()
        try:
            self.speech.check(wanted)
            samples = ffmpeg.decode(request.audio)
            got = self.speech.transcribe(samples, wanted)
        except S.AlignerMissing as e:
            raise O.ApiError(400, str(e), param="timestamp_granularities",
                             code="aligner_missing") from None
        except ffmpeg.FfmpegMissing as e:
            raise O.ApiError(503, str(e), code="ffmpeg_missing") from None
        except ffmpeg.AudioError as e:
            raise O.ApiError(400, str(e), param="file") from None
        except Exception as e:      # a load or a decode that failed: a 500
            logger.exception("transcription failed")
            raise O.ApiError(500, f"{type(e).__name__}: {e}") from e
        return rendered(got, request, S.language_label(got.language))

    def model_state(self) -> str:
        return self.speech.state

    def residency(self) -> dict:
        st = self.speech.status()
        from knurlogic.engine import model as engine
        held = int(engine.process_memory().get("active_bytes") or 0) \
            if st["state"] == "ready" else 0
        return residency_row(self.served(), st, held)


class SpeechHandler(ModelHandler):
    """model_server.ModelHandler with /v1/audio/transcriptions as its
    POST route; a chat route is a 400 saying what this port holds."""
    app: SpeechApp = None  # type: ignore[assignment]  # set by make_server

    def answer(self, path: str, raw: bytes) -> None:
        if path in AUDIO_PATHS:
            body, ctype = self.app.transcribe(
                self.headers.get("Content-Type") or "", raw)
            return self._send(200, body, ctype)
        if path in INFERENCE or path == "/v1/embeddings":
            raise O.ApiError(400, f"{path}: this server holds a speech "
                                  f"model; it answers {TRANSCRIPTIONS_PATH}")
        raise O.ApiError(404, f"no route {path}", type_="not_found")


def make_server(app: SpeechApp, host: str, port: int):
    return model_server.make_server(app, host, port, SpeechHandler)


def served(artifact, speech: Speech) -> Callable[[], dict]:
    """/v1/models' one entry for the speech model: capability "audio",
    and the footprint the fit counts (Whisper's and the aligner's)."""
    def current() -> dict:
        return {"id": artifact.name, "path": str(artifact.path),
                "created": int(speech.loaded_at or 0),
                "capabilities": ["audio"],
                "size_bytes": speech.footprint_bytes()}
    return current


def status_fn(artifact, speech: Speech) -> Callable:
    """The /status.json document (snapshot, text): the artifact, with its
    footprint counting the aligner, and the speech model's load state,
    which the page's survey reads."""
    from knurlogic.engine import model as engine
    from knurlogic.machine import status

    def status_doc(requests):
        snap = status.aggregate([status.snapshot(
            artifact=artifact, requests=requests, node="local",
            memory_fn=engine.process_memory)])
        if isinstance(snap.get("artifact"), dict):
            snap["artifact"]["size_bytes"] = speech.footprint_bytes()
        snap["load"] = speech.status()
        return snap, f"{artifact.name}: speech model, {speech.state}"
    return status_doc


def serve(artifact, host: str, port: int, *,
          settings: dict | None = None) -> int:
    """Serve `artifact`'s transcriptions until SIGTERM (the page's
    unload)."""
    import threading

    from knurlogic.engine.audio.speech import Speech
    from knurlogic.interfaces import documents

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    speech = Speech(str(artifact.path))
    threading.Thread(target=speech.warm, daemon=True).start()
    app = SpeechApp(
        speech=speech, served=served(artifact, speech),
        routes=documents.routes(status_fn=status_fn(artifact, speech)),
        **model_server.guard_settings(dict(settings or {})))
    return model_server.run(
        app, host, port, make_server,
        f"knurlogic speech on http://{host.split(',', 1)[0]}:{port}"
        f"{TRANSCRIPTIONS_PATH} ({artifact.name})")
