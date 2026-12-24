"""The page's /v1/prompt-cache: forwarded to the model server (here, or a
peer's through its relay) that serves the named model. The model
server's own endpoints are interfaces/http/prompt_cache.py; this is the
page's routing to them.

Also the pieces of saved entries between machines that do not share model
storage (the bottom of this file): each page serves its own cache roots
(ENTRIES_PATH, PIECE_PATH), and the model servers it starts fetch what
they lack from the peers' pages (PageFetcher, installed for
engine/prompt_cache/transfer.py)."""

from __future__ import annotations

import json
import os
from urllib.parse import quote

from knurlogic.interfaces.http.guard import is_loopback
from knurlogic.interfaces.http.respond import send_json
from knurlogic.interfaces.page import peers, router
from knurlogic.machine.http_client import open_url
from knurlogic.machine.http_client import send_json as send_json_to

#: the model server's prompt-cache endpoints the page forwards
PROMPT_CACHE_PATH = "/v1/prompt-cache"


PROMPT_CACHE_POSTS = tuple(PROMPT_CACHE_PATH + p
                           for p in ("/save", "/drop", "/pin", "/park"))


def prompt_cache_forward(handler, method: str, path: str, query: dict,
                         body: bytes, fetch=None, send=None) -> None:
    """GET /v1/prompt-cache, POST /v1/prompt-cache/{save,drop,pin,park} on
    the page: forwarded to the model server on this machine that serves the
    model named by a "model" query or body field; with none named, the only
    one; several and none named is a 400 listing them. A model running on
    two Macs: `<id>@<machine>` or the X-Knurlogic-Machine header picks one,
    as for a chat (router.route), else this Mac's. Refused first
    unless the caller passes the peer gate (no Origin; loopback,
    Thunderbolt or a --peer address), as the load routes do. `send`: (url, method, body)
    -> (status, doc), for tests."""
    refused = peers.peer_refusal(
        handler.headers, handler.client_address[0],
        handler.connection.getsockname()[0], manual_hosts=peers.manual_hosts(),
        what="prompt cache")
    if refused:
        send_json(handler, *refused)
        return
    asked = router.requested_model(query, body)
    model, machine = router.split_instance(asked)
    machine = machine or (handler.headers.get(router.MACHINE_HEADER)
                          or "").strip()
    if machine:
        table = {m: b for m, bs in router.instances(fetch).items()
                 if (b := router.pick(bs, machine))}
    else:
        table = router.local_models(fetch)
    if model is not None:
        base = router.resolve(table, model)
        if base is None and not machine:
            base = router.resolve(router.routable(fetch), model)
        if base is None:
            here = sorted(set(table) | set(router.routable(fetch)))
            where = f"on {machine!r}" if machine else "here or on a peer"
            send_json(handler, 404, router.api_error(
                "not_found_error",
                f"no running model {model!r} {where}; "
                f"running: {', '.join(here) or 'none'}", models=here))
            return
    else:
        bases = set(table.values())
        if len(bases) != 1:
            send_json(handler, 400, router.api_error(
                "invalid_request_error",
                "name the model (a \"model\" query or body field): "
                + (", ".join(sorted(table)) or "none is running"),
                models=sorted(table)))
            return
        base = bases.pop()
    if asked != model and method == "POST":
        body = _named(body, model)
    q = ""
    if peers.PEER_TARGETS.get(base) is not None and method == "GET":
        # the peer's page resolves the name again, against its own servers
        name = model or next(m for m, b in table.items() if b == base)
        q = f"?model={quote(str(name))}"
    code, doc = (send or router.send_up)(
        peers.upstream(base, path) + q, method,
        body if method == "POST" else None)
    send_json(handler, code, doc)


def _named(body: bytes, model: str) -> bytes:
    """`body` naming `model`, without the machine the client put after it:
    the server that answers knows its plain id."""
    try:
        doc = json.loads(body or b"{}")
    except ValueError:
        return body
    return json.dumps(dict(doc, model=model)).encode() \
        if isinstance(doc, dict) else body


# --- pieces of saved entries, between machines -----------------------------
# Machines that do not share model storage keep their own cache roots; a
# rank that lacks some files of an entry fetches them from the peer that
# holds them (engine/prompt_cache/transfer.py). Each page serves its own
# roots: a listing per model key, and one piece at a time. Read-only, and
# no name in a request is ever a path (transfer.piece_path).

#: ?key=<key id> -> transfer.listing: the entries held here
ENTRIES_PATH = PROMPT_CACHE_PATH + "/entries"
#: ?key=&entry=&layer=<slot index | draft | entry> -> the file's bytes
PIECE_PATH = PROMPT_CACHE_PATH + "/piece"
#: the answering peer pages, for a model server on this machine (loopback)
PEERS_PATH = PROMPT_CACHE_PATH + "/peers"
PIECE_PATHS = (ENTRIES_PATH, PIECE_PATH, PEERS_PATH)
#: set by a page for the model servers it starts: its own port, where
#: they ask for PEERS_PATH
PAGE_PORT_ENV = "KNURLOGIC_PAGE_PORT"


def _loopback(handler) -> bool:
    address = getattr(handler, "client_address", None)
    if not address:
        return False
    return is_loopback(address[0])


def piece_route(handler, path: str, query: dict, gate=None, roots=None,
                manual=None) -> None:
    """GET ENTRIES_PATH / PIECE_PATH: the peer gate (no Origin; loopback,
    Thunderbolt or a --peer address), as every page-to-page route. GET
    PEERS_PATH: loopback only, no Origin. `roots` / `manual`: for tests."""
    from knurlogic.engine.prompt_cache import transfer
    if path == PEERS_PATH:
        if handler.headers.get("Origin") is not None or \
                not _loopback(handler):
            handler.close_connection = True
            send_json(handler, 403, {"error": "the peer list is for "
                                            "this machine's model servers"})
            return
        send_json(handler, 200, {"pages": sorted(peers.peer_pages())})
        return
    refused = peers.peer_refusal(
        handler.headers, handler.client_address[0],
        handler.connection.getsockname()[0], gate=gate,
        manual_hosts=peers.manual_hosts() if manual is None else manual,
        what="prompt cache pieces")
    if refused:
        handler.close_connection = True
        send_json(handler, *refused)
        return

    def one(name):
        v = query.get(name) or []
        return v[0] if len(v) == 1 else None
    key = one("key")
    if not transfer.is_key_id(key):
        send_json(handler, 400, {"error": "key is a 16-hex key id"})
        return
    if path == ENTRIES_PATH:
        send_json(handler, 200, {"key": key, "entries":
                                        transfer.listing(key, roots)})
        return
    entry, piece = one("entry"), transfer.parse_piece(one("layer"))
    if piece is None or entry is None:
        send_json(handler, 400, {"error": "entry is a tokens hash, "
                                        "layer a slot index, draft or "
                                        "entry"})
        return
    f = transfer.piece_path(key, entry, piece, roots)
    if f is None:
        send_json(handler, 404, {"error": "no such piece here"})
        return
    import shutil
    try:
        fh = open(f, "rb")
    except OSError:
        send_json(handler, 404, {"error": "no such piece here"})
        return
    with fh:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/octet-stream")
        handler.send_header("Content-Length",
                            str(os.fstat(fh.fileno()).st_size))
        handler.end_headers()
        try:
            shutil.copyfileobj(fh, handler.wfile, 1 << 20)
        except (BrokenPipeError, ConnectionResetError):
            pass


class PageFetcher:
    """engine/prompt_cache/transfer's fetcher over the pages: the peers
    are the pages answering this machine's page; each is asked for its
    listing and its pieces directly."""

    def __init__(self, page: str, timeout: float = 30.0):
        self.page = page.rstrip("/")
        self.timeout = timeout

    def peers(self) -> list:
        got = send_json_to(self.page + PEERS_PATH, method="GET",
                           timeout=self.timeout)
        return [p for p in (got.get("pages") or [])
                if isinstance(p, str) and p.startswith("http://")]

    def listing(self, peer: str, key_id: str):
        got = send_json_to(f"{peer}{ENTRIES_PATH}?key={quote(key_id)}",
                           method="GET", timeout=self.timeout)
        es = got.get("entries") if isinstance(got, dict) else None
        return es if isinstance(es, dict) else None

    def get(self, peer: str, key_id: str, entry: str, piece, dest,
            size: int) -> int:
        """The piece into `dest`: at most `size` + 1 bytes (one more than
        listed is a mismatch the caller refuses)."""
        url = (f"{peer}{PIECE_PATH}?key={quote(key_id)}"
               f"&entry={quote(entry)}&layer={quote(str(piece))}")
        n = 0
        with open_url(url, timeout=self.timeout) as r:
            if r.status != 200:
                raise OSError(f"{url}: HTTP {r.status}")
            with open(dest, "wb") as out:
                while n <= size:
                    buf = r.read(min(1 << 20, size + 1 - n))
                    if not buf:
                        break
                    out.write(buf)
                    n += len(buf)
        return n


def install_fetcher(environ=None) -> bool:
    """A model server a page started: fetch missing cache pieces from that
    page's peers (PAGE_PORT_ENV names the page). -> installed."""
    from knurlogic.engine.prompt_cache import transfer
    port = (os.environ if environ is None else environ).get(PAGE_PORT_ENV,
                                                            "")
    if not port.isdigit():
        return False
    transfer.use(PageFetcher(f"http://127.0.0.1:{int(port)}"))
    return True
