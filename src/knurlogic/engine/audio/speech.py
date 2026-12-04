"""The speech model a `serve` process holds: Whisper, loaded at launch and
kept, and the forced aligner, loaded on the first request for word times
and kept beside it. Every mlx call runs on one worker thread of its own: an
mlx array made on one thread's stream cannot be evaluated on another's
("There is no Stream(gpu, 1) in current thread" when a handler thread
decoded with the model the launch thread loaded), and one request at a
time is all the GPU would run anyway.

`transcribe` is the whole of one request after its upload is decoded:
Whisper at segment granularity (its word-time DTW is never run), then,
for word times, align.py over the aligner. The aligner is looked for
again on each word request until it is found, so a download that lands
while the server runs is picked up without a restart.
"""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import align as A
from . import models
from .ffmpeg import SAMPLE_RATE

logger = logging.getLogger(__name__)

#: Whisper's temperature ladder (mlx-whisper's default): a request at 0
#: falls back up it when a decode is too repetitive or too unlikely, as
#: OpenAI's endpoint does for temperature 0.
TEMPERATURE_LADDER = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


class AlignerMissing(Exception):
    """Word times were asked for and no aligner is on this machine."""


@dataclass(frozen=True)
class Request:
    """What one transcription asks for. `language` None: Whisper detects
    it; `words`: word times (the aligner) as well as segments."""
    language: str | None = None
    prompt: str | None = None
    temperature: float = 0.0
    words: bool = False


@dataclass
class Transcript:
    """Whisper's text and segments (OpenAI's verbose_json fields), the
    language it decoded in, the audio's length in seconds, and the
    aligned words when they were asked for."""
    text: str
    language: str
    duration: float
    segments: list[dict]
    aligned: A.Aligned | None = None


def language_refusal(code: str | None) -> str | None:
    """Why Whisper cannot be told to decode in `code`, or None."""
    from .whisper.architecture.tokenizer import LANGUAGES, TO_LANGUAGE_CODE
    if code is None or code.lower() in LANGUAGES \
            or code.lower() in TO_LANGUAGE_CODE:
        return None
    return f"language {code!r} is not one Whisper knows (an ISO-639-1 code)"


def language_label(code: str) -> str:
    """Whisper's name for language `code` ("english"), as OpenAI's
    verbose_json gives it; the code itself when Whisper has no name."""
    from .whisper.architecture.tokenizer import LANGUAGES
    return LANGUAGES.get(code, code)


def _language_code(code: str | None) -> str | None:
    from .whisper.architecture.tokenizer import LANGUAGES, TO_LANGUAGE_CODE
    if code is None:
        return None
    c = code.lower()
    return c if c in LANGUAGES else TO_LANGUAGE_CODE[c]


def _release() -> None:
    """Hand freed buffers back to the system (best effort)."""
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except (ImportError, AttributeError, RuntimeError):
        pass


class Speech:
    """The speech model at `path` and, once a word request needs it, the
    aligner. `state`: empty, loading, ready or failed (`error` says why)."""

    def __init__(self, path: str, *,
                 load_whisper: Callable[[str], Any] = models.load_whisper,
                 find_aligner: Callable[[], Path | None] = models.find_aligner,
                 load_aligner: Callable[[Path], Any] = models.load_aligner):
        self.path = path
        self._load_whisper = load_whisper
        self._find_aligner = find_aligner
        self._load_aligner = load_aligner
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="knurlogic-speech")
        self.model: Any = None
        self.aligner: Any = None
        self.aligner_path: Path | None = None
        self.state = "empty"
        self.error = ""
        self.loaded_at = 0.0

    def status(self) -> dict:
        """{state, error, aligner}: the aligner's folder when it is held,
        "found" when it is on disk but not loaded yet, None when absent."""
        held = "loaded" if self.aligner is not None else (
            "found" if self.aligner_path else None)
        return {"state": self.state, "error": self.error, "aligner": held}

    def warm(self) -> None:
        """Load Whisper now (a launch: the page sees it load, and a broken
        artifact fails at once); a failure is in status()."""
        try:
            self._worker.submit(self._ensure).result()
        except Exception:       # said in status(); the next request retries
            logger.exception("loading the speech model failed")
        self.locate_aligner()

    def _ensure(self) -> None:
        if self.model is not None:
            return
        self.state, self.error = "loading", ""
        try:
            self.model = self._load_whisper(self.path)
        except Exception as e:      # said in status and to the request
            self.state, self.error = "failed", f"{type(e).__name__}: {e}"
            raise
        self.state, self.loaded_at = "ready", time.time()
        logger.info("speech model loaded: %s", self.path)

    def locate_aligner(self) -> Path | None:
        """The aligner's folder, looked for until it is found."""
        if self.aligner_path is None:
            self.aligner_path = self._find_aligner()
        return self.aligner_path

    def check(self, request: Request) -> None:
        """Refuse a request this server cannot answer before its upload is
        decoded: word times with no aligner on this machine."""
        if request.words and self.locate_aligner() is None:
            raise AlignerMissing(
                f"word timestamps need the forced aligner "
                f"{models.ALIGNER_REPO}, which is not in this machine's "
                f"model stores; segment timestamps work without it")

    def transcribe(self, samples: np.ndarray, request: Request) -> Transcript:
        """One request's transcript (samples: mono float32 at SAMPLE_RATE)."""
        self.check(request)
        return self._worker.submit(self._transcribe, samples, request).result()

    def _transcribe(self, samples: np.ndarray, request: Request) -> Transcript:
        """transcribe() on the worker thread."""
        self._ensure()
        got = self._whisper(samples, request)
        duration = round(len(samples) / SAMPLE_RATE, 3)
        # Whisper's last timestamp token can land past the audio's end
        segments = [dict(s, id=i, end=min(s["end"], duration))
                    for i, s in enumerate(
                        s for s in got["segments"] if str(s["text"]).strip())]
        out = Transcript(text=str(got["text"]).strip(),
                         language=str(got["language"]),
                         duration=duration, segments=segments)
        if request.words:
            out.aligned = A.align(samples, SAMPLE_RATE, segments,
                                  self._align_fn(), out.language)
        return out

    def _whisper(self, samples: np.ndarray, request: Request) -> dict:
        from .whisper.architecture.transcribe import transcribe
        temps = TEMPERATURE_LADDER if request.temperature == 0 \
            else (request.temperature,)
        opts: dict = {"fp16": True}
        if request.language:
            opts["language"] = _language_code(request.language)
        try:
            return transcribe(samples, model=self.model, temperature=temps,
                              initial_prompt=request.prompt or None, **opts)
        finally:
            _release()

    def _align_fn(self) -> A.Aligner:
        """The aligner as align.py calls it, loaded on first use."""
        if self.aligner is None:
            path = self.locate_aligner()
            assert path is not None         # check() refused the request
            self.aligner = self._load_aligner(path)

        def run(window: np.ndarray, text: str, language: str):
            res = self.aligner.generate(window, text, language=language)
            return [(it.text, float(it.start_time), float(it.end_time))
                    for it in res]
        return run

    def footprint_bytes(self) -> int:
        """What this server holds on disk: Whisper's weights and, when it
        is on this machine, the aligner's, which loads with the first word
        request and stays (the fit counts both up front)."""
        from knurlogic.machine.artifact import bytes_on_disk
        aligner = self.locate_aligner()
        return bytes_on_disk(self.path) + (
            bytes_on_disk(aligner) if aligner else 0)
