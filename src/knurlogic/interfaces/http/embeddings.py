"""An embedding model's server: POST /v1/embeddings in OpenAI's shape,
with the /v1/models, /v1/residency, /health and page routes every
knurlogic server answers, so the page lists it, its router reaches it and
its unload stops it like any other model.

  {"input": "text" | ["text", ...], "model": ..., "encoding_format"?}
  -> {"object": "list", "data": [{"object": "embedding", "index": i,
      "embedding": [...]}], "model": ..., "usage": {...}}

The server answers at once while the weights load; they go after they
have been idle and come back with the next request
(engine/embeddings.Embedder), so the ~320 MiB model never stands in
the way of a big one on the same Mac.

Design: docs/design/server.md (embeddings).
"""

from __future__ import annotations

import base64
import json
import logging
import struct
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import model_server
from . import openai as O
from .model_server import ModelApp, ModelHandler, residency_row

if TYPE_CHECKING:
    from knurlogic.engine.embeddings import Embedder

logger = logging.getLogger(__name__)

EMBEDDINGS_PATH = "/v1/embeddings"

#: the most texts one request may carry: OpenAI's own limit
MAX_INPUTS = 2048


def texts_of(body) -> list:
    """The texts a request embeds: `input` as one string or a list of
    them. Token arrays (OpenAI's other input forms) are refused: the
    tokenizer here is the model's own."""
    if not isinstance(body, dict):
        raise O.ApiError(400, "the body must be a JSON object")
    got = body.get("input")
    if isinstance(got, str):
        got = [got]
    if not isinstance(got, list) or not got:
        raise O.ApiError(400, "input must be a string or a non-empty list "
                              "of strings", param="input")
    if not all(isinstance(t, str) for t in got):
        raise O.ApiError(400, "input must be text: token arrays are not "
                              "accepted", param="input")
    if len(got) > MAX_INPUTS:
        raise O.ApiError(400, f"input has {len(got)} texts; the most is "
                              f"{MAX_INPUTS}", param="input")
    return got


def encoding_of(body: dict) -> str:
    """`encoding_format`: "float" (the default) or "base64" (little-endian
    float32, what the OpenAI SDKs ask for unless told otherwise)."""
    fmt = body.get("encoding_format") or "float"
    if fmt not in ("float", "base64"):
        raise O.ApiError(400, "encoding_format must be float or base64",
                         param="encoding_format")
    if body.get("dimensions") is not None:
        raise O.ApiError(400, "dimensions is not supported: the vectors "
                              "are the model's full size", param="dimensions")
    return fmt


def _encoded(vector: list, fmt: str):
    if fmt == "float":
        return vector
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()


def embeddings_document(vectors: list, tokens: int, model: str,
                        fmt: str = "float") -> dict:
    """The /v1/embeddings answer for `vectors`, in request order."""
    return {"object": "list",
            "data": [{"object": "embedding", "index": i,
                      "embedding": _encoded(v, fmt)}
                     for i, v in enumerate(vectors)],
            "model": model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}


@dataclass
class EmbeddingApp(ModelApp):
    """The embedder beside model_server.ModelApp's routes and guards."""
    embedder: Embedder

    def embed(self, body: dict) -> dict:
        """POST /v1/embeddings; a refusal or a failed load is an ApiError."""
        texts = texts_of(body)
        fmt = encoding_of(body)
        self.count()
        try:
            got = self.embedder.embed(texts)
        except Exception as e:      # a load or a pass that failed: a 500
            logger.exception("embedding failed")
            raise O.ApiError(500, f"{type(e).__name__}: {e}") from e
        return embeddings_document(got.vectors, got.tokens,
                                   self.served()["id"], fmt)

    def model_state(self) -> str:
        return self.embedder.state

    def residency(self) -> dict:
        st = self.embedder.status()
        return residency_row(self.served(), st,
                             self.served()["size_bytes"]
                             if st["state"] == "ready" else 0)


class EmbeddingHandler(ModelHandler):
    """model_server.ModelHandler with /v1/embeddings as its POST route."""
    app: EmbeddingApp = None  # type: ignore[assignment]  # set by make_server

    def answer(self, path: str, raw: bytes) -> None:
        if path != EMBEDDINGS_PATH:
            raise O.ApiError(
                404, f"{path}: this server holds an embedding model and "
                     f"answers only {EMBEDDINGS_PATH}", type_="not_found")
        try:
            body = json.loads(raw or b"{}")
        except ValueError as e:
            raise O.ApiError(400, f"invalid JSON: {e}") from None
        return self._json(200, self.app.embed(body))


def make_server(app: EmbeddingApp, host: str, port: int):
    return model_server.make_server(app, host, port, EmbeddingHandler)


def served(artifact, embedder) -> Callable[[], dict]:
    """/v1/models' one entry for the embedding model."""
    def current() -> dict:
        return {"id": artifact.name, "path": str(artifact.path),
                "created": int(embedder.loaded_at or 0),
                "capabilities": ["embeddings"],
                "size_bytes": int(artifact.bytes_on_disk or 0)}
    return current


def status_fn(artifact, embedder) -> Callable:
    """The /status.json document (snapshot, text): the artifact and the
    embedder's load state, which the page's survey reads."""
    from knurlogic.engine import model as engine
    from knurlogic.machine import status

    def status_doc(requests):
        snap = status.aggregate([status.snapshot(
            artifact=artifact, requests=requests, node="local",
            memory_fn=engine.process_memory)])
        snap["load"] = embedder.status()
        return snap, (f"{artifact.name}: embedding model, "
                      f"{embedder.state}")
    return status_doc


def serve(artifact, host: str, port: int, *,
          settings: dict | None = None) -> int:
    """Serve `artifact`'s embeddings until SIGTERM (the page's unload)."""
    from knurlogic.engine.embeddings import Embedder
    from knurlogic.interfaces import documents

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    embedder = Embedder(str(artifact.path))
    stop = threading.Event()
    threading.Thread(target=embedder.warm, daemon=True).start()
    threading.Thread(target=embedder.watch, args=(stop,),
                     daemon=True).start()
    app = EmbeddingApp(
        embedder, served=served(artifact, embedder),
        routes=documents.routes(status_fn=status_fn(artifact, embedder)),
        **model_server.guard_settings(dict(settings or {})))
    return model_server.run(
        app, host, port, make_server,
        f"knurlogic embeddings on http://{host.split(',', 1)[0]}:{port}"
        f"{EMBEDDINGS_PATH} ({artifact.name}, dropped after "
        f"{embedder.idle_s:.0f} s idle, loaded again on demand)", stop)
