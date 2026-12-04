"""What the servers of the models that are not chat models share (an
embedding model's, a speech model's): the app's guard settings, the GET
routes every knurlogic server answers (/v1/models, /health,
/v1/residency, the page's documents), the body read before a POST is
routed, and the serve loop the page's unload stops with SIGTERM.

Each such server is a ModelApp and a ModelHandler subclass that answers
its own POST route (`answer`); the guards, the body limit and the error
shape are http/server.Handler's.
"""

from __future__ import annotations

import logging
import signal
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from typing import TypeVar
from urllib.parse import parse_qs, urlparse

from . import openai as O
from .server import DEFAULT_MAX_BODY, BodyError, Handler

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class ModelApp:
    """/v1/models' one entry (`served`), the page's routes and the guards'
    settings (http/server.App's names), and the request count the status
    document reports. A subclass adds its model and says its state."""
    served: Callable[[], dict]
    routes: dict = field(default_factory=dict)
    gate: object = None
    max_body: int = DEFAULT_MAX_BODY
    allow_origins: set = field(default_factory=set)
    allow_hosts: set = field(default_factory=set)
    requests: int = 0
    _count_lock: threading.Lock = field(default_factory=threading.Lock)

    def count(self) -> None:
        """One more request (the handler threads race otherwise)."""
        with self._count_lock:
            self.requests += 1

    def model_state(self) -> str:
        """/health's `model`: the held model's state."""
        raise NotImplementedError

    def load_state(self) -> str:
        """/v1/models' state: ready unless the last load failed -- a model
        not held yet is still served (its next request loads it)."""
        return "failed" if self.model_state() == "failed" else "ready"

    def residency(self) -> dict:
        """/v1/residency: the one model, what it holds and its state."""
        raise NotImplementedError


def residency_row(served: dict, status: dict, memory_bytes: int) -> dict:
    """/v1/residency's document for one model: `status` is its
    {state, error}, `memory_bytes` what it holds now."""
    from knurlogic.machine import identity
    row = {"model": served["id"], "capabilities": served["capabilities"],
           "memory_bytes": memory_bytes,
           "nodes": [identity.identity().get("name") or "local"],
           "state": status["state"], "rows": 1, "requests": None}
    if status.get("error"):
        row["error"] = status["error"]
    return {"object": "list", "data": [row]}


class ModelHandler(Handler):
    """http/server.Handler's guards, body limit and replies, with the
    shared GET routes and one POST route per subclass (`answer`)."""
    app: ModelApp = None  # type: ignore[assignment]  # set by make_server

    def _get(self):
        u = urlparse(self.path)
        path = u.path.rstrip("/") or "/"
        if path == "/v1/models":
            return self._json(200, O.models_document(
                self.app.served(), load_state=self.app.load_state()))
        if path == "/health":
            return self._json(200, {"status": "ok", "server": "knurlogic",
                                    "model": self.app.model_state()})
        if path == "/v1/residency":
            return self._json(200, self.app.residency())
        h = self.app.routes.get(path)
        if h is None:
            return self._json(404, {"error": {"message": f"no route {path}",
                                              "type": "not_found"}})
        body, ctype = h(parse_qs(u.query), self.app.requests)
        return self._send(200, body, ctype)

    def _post(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            raw = self._body()
        except BodyError as e:
            self.close_connection = True       # the unread body is left
            return self._error(O.ApiError(e.status, str(e)))
        try:
            return self.answer(path, raw)
        except O.ApiError as e:
            return self._error(e)

    def answer(self, path: str, raw: bytes) -> None:
        """Reply to POST `path` with body `raw`; a refusal is an ApiError."""
        raise NotImplementedError


def make_server(app: ModelApp, host: str, port: int,
                handler: type[ModelHandler]) -> ThreadingHTTPServer:
    H = type(f"Knurlogic{handler.__name__}", (handler,), {"app": app})
    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    return srv


AppT = TypeVar("AppT", bound=ModelApp)


def run(app: AppT, host: str, port: int,
        make: Callable[[AppT, str, int], ThreadingHTTPServer],
        banner: str, stop: threading.Event | None = None) -> int:
    """Answer on every address in `host` until SIGTERM (the page's unload)
    or ^C; `stop` is set on the way out for the model's own threads."""
    from .lifecycle import bind_gated

    def on_term(_sig, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    servers = bind_gated(app, host, port, make)
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(banner, flush=True)
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if stop is not None:
            stop.set()
        for srv in servers:
            srv.server_close()
    return 0


def guard_settings(settings: dict) -> dict:
    """The ModelApp keywords a launch's serving settings give."""
    return {"max_body": settings.get("max_body", DEFAULT_MAX_BODY),
            "allow_origins": {o.rstrip("/")
                              for o in settings.get("allow_origins") or ()},
            "allow_hosts": {h.lower()
                            for h in settings.get("allow_hosts") or ()}}
