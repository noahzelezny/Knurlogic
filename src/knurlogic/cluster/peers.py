"""Peers: named, remembered, or introduced -- and why each is or is not
answering.

Every peer carries a state, computed from when it last answered the status
GET every peer can reach (Wi-Fi and Ethernet Bonjour peers too -- liveness
is not behind the Thunderbolt/--peer gate): `answering` (heard within 6 s),
`stale` (6..20 s silent: shown, no new jobs placed), `gone` (20 s or more,
GONE_S; what the card shows -- a page's silence never stops a job:
docs/design/liveness.md) and, apart from those,
`version_mismatch` (its protocol major differs, or it speaks none), with the
text that says which machine to update. The same status doc carries its
`boot_id`: a new one is a restarted page process (its ranks, in their own
session, may live on). A peer that stops answering is
kept and shown with how long it has been gone, except a peer known only by
Bonjour: its service is gone, so it can no longer answer, and once it has
been gone for longer than GONE_S it is dropped -- not silently, but because
nothing is left to hear from. One
probe is in flight per peer. Every status request carries
`X-Knurlogic-Peer: <id> <port>`, so the receiving page records the
requester as an `introduced` peer, so naming a machine on one side is
enough for both to LIST each other; the gate is separate: over Ethernet or
Wi-Fi name each machine on the other, or link them with Thunderbolt.
peers.json (~/.knurlogic/peers.json) is keyed by node id, versioned,
written atomically, and holds addresses, not secrets.

Design: docs/design/discovery.md (peers).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from knurlogic.cluster import NET_ERRORS, every, protocol, transport
from knurlogic.machine import files, paths
from knurlogic.machine.http_client import send_json
from knurlogic.machine.processes import PROC_ERRORS

logger = logging.getLogger(__name__)

HEADER = "X-Knurlogic-Peer"
STORE_SCHEMA = 1
REFRESH_S = 2.0          # one light status GET per peer per round
#: heard within this long: answering (three rounds); past it, stale until
#: GONE_S, then gone
ANSWERING_S = 6.0
#: silent this long: shown as gone (the card's state, never a job's verdict)
GONE_S = 20.0
#: Peers known ONLY because they introduced themselves: any client can send
#: the header, so they are capped, and forgotten after an hour of silence.
MAX_INTRODUCED = 32
FORGET_INTRODUCED_S = 3600.0


def clean(obj, depth: int = 6):
    """A peer's JSON, as data this page can show: JSON types only, strings
    and lists bounded, nothing deeper than `depth`. A peer is another
    machine on the network; what it says about itself is displayed, never
    trusted to have the right shape."""
    if depth <= 0:
        return None
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, (int, float)):
        return obj if obj == obj and abs(obj) < 1e18 else 0   # no NaN/huge
    if isinstance(obj, str):
        return obj[:512]
    if isinstance(obj, list):
        return [clean(x, depth - 1) for x in obj[:256]]
    if isinstance(obj, dict):
        return {str(k)[:64]: clean(v, depth - 1)
                for k, v in list(obj.items())[:256]}
    return None


def clean_node(node: dict) -> dict:
    """clean(), plus the numbers the rollup sums coerced to numbers (a
    peer answering {"memory": {"active_bytes": "x"}} broke /status.json
    for everyone)."""
    n = clean(node) if isinstance(node, dict) else {}
    mem = n.get("memory") if isinstance(n.get("memory"), dict) else {}
    for k, v in list(mem.items()):
        if k.endswith("_bytes"):
            mem[k] = v if isinstance(v, (int, float)) and \
                not isinstance(v, bool) and v >= 0 else 0
    n["memory"] = mem
    for k in ("requests_served", "uptime_seconds"):
        v = n.get(k)
        n[k] = v if isinstance(v, (int, float)) and not isinstance(v, bool) \
            else 0
    for k in ("id", "node", "role"):
        if not isinstance(n.get(k), str):
            n[k] = str(n.get(k) or "")
    return n


def store_path() -> Path:
    return paths.state_dir() / "peers.json"


@dataclass
class Peer:
    host: str
    port: int
    found_by: set = field(default_factory=set)
    id: str = ""
    name: str = ""
    state: str = "gone"
    problem: str = ""
    last_seen: float = 0.0          # last time it answered
    failing_since: float = 0.0
    boot_id: str = ""               # which process of that machine answered
    restarts: int = 0               # boot_id changes seen since this page began
    proto: list | None = None       # the protocol [major, minor] it speaks
    mismatch: str = ""              # non-empty: why its protocol is refused
    #: one probe in flight per peer (a slow round is not overlapped)
    busy: threading.Lock = field(default_factory=threading.Lock,
                                 repr=False, compare=False)
    link: str = ""                  # thunderbolt / wifi / ethernet / ...
    gbps: float = 0.0               # the link's speed, when Thunderbolt says
    #: every host:port this machine was seen at (its other cable, Wi-Fi):
    #: one machine, one peer, however many addresses
    addresses: set = field(default_factory=set)
    node: dict | None = None        # its own entry from its status
    doc_peers: list = field(default_factory=list)   # what IT sees

    @property
    def key(self) -> str:
        return f"{self.host}:{self.port}"

    def public(self) -> dict:
        d: dict = {"id": self.id, "name": self.name, "address": self.key,
             "found_by": sorted(self.found_by), "state": self.state,
             "link": self.link}
        if self.gbps:
            d["gbps"] = self.gbps
        other = sorted(self.addresses - {self.key})
        if other:
            d["other_addresses"] = other
        if self.restarts:
            d["restarts"] = self.restarts
        if self.problem:
            d["problem"] = self.problem
        if self.last_seen:
            d["last_seen"] = round(self.last_seen, 1)
        if self.failing_since:
            d["failing_seconds"] = round(time.time() - self.failing_since)
        return d


def _describe(exc: Exception, peer: Peer) -> str:
    """What a failed request LOOKED like, and what usually causes it."""
    s = f"{type(exc).__name__}: {exc}"
    where = peer.name or peer.host
    if "timed out" in s or isinstance(exc, TimeoutError):
        t = transport.timeout_for("status")
        return (f"{where} did not answer in {t:g} s. If knurlogic "
                f"is running there, the macOS firewall on {where} is the "
                f"usual cause: allow incoming connections for its Python "
                f"(System Settings -> Network -> Firewall -> Options). "
                f"Asleep, or busy past {t:g} s, look the same.")
    if "refused" in s.lower():
        return (f"{where} refused the connection on port {peer.port}: "
                f"nothing is listening there. Start `knurlogic "
                f"--port {peer.port}` on {where}.")
    if "No route" in s or "unreachable" in s.lower():
        return (f"no route to {peer.host}: the cable, the network, or the "
                f"address changed.")
    return s


class Peers:
    """Every peer this page knows, refreshed in the background so a slow
    or absent peer never makes the page's own status slow."""

    def __init__(self, me: dict, my_port: int, manual=(), store=None,
                 fetch=None, reachable=True, persist=True, clock=time.time):
        self.me, self.my_port = me, my_port
        self.clock = clock               # the liveness clock (tests inject)
        self.persist = persist           # doctor reads the store, never writes
        # A page bound to loopback does not introduce itself: the peer
        # would try the address, fail, and report a firewall problem this
        # machine does not have.
        self.reachable = reachable
        self.store = Path(store) if store else store_path()
        self._fetch = fetch or self._http
        self._lock = threading.Lock()
        self._peers: dict[str, Peer] = {}
        self._thread: threading.Thread | None = None
        for host, port in manual:
            self.add(host, port, "manual")
        for rec in self._load().values():
            addr = rec.get("address", "")
            host, _, port = addr.rpartition(":")
            if host and port.isdigit():
                p = self.add(host, int(port), "remembered")
                p.id, p.name = rec.get("id", ""), rec.get("name", "")
                p.last_seen = rec.get("last_seen", 0.0)

    # -- sources --------------------------------------------------------
    def add(self, host: str, port: int, source: str, id: str = "") -> Peer:
        """The peer at host:port -- or, when that address belongs to a
        machine already known (its id, or one of the addresses it reported
        or was seen at), that machine, which gains the address. A Mac on
        two cables is one machine: replugging one must not make the page
        show a second, silent one."""
        with self._lock:
            key = f"{host}:{port}"
            p = self._peers.get(key) or self._owner(host, int(port), id)
            if p is None:
                p = self._peers[key] = Peer(host, int(port))
            p.addresses.add(key)
            p.found_by.add(source)
            return p

    def _owner(self, host: str, port: int, id: str = ""):
        """The known machine an address (or id) belongs to, else None.
        Called holding the lock."""
        for q in self._peers.values():
            if not q.id or q.port != port:
                continue
            if (id and q.id == id) or host in self._hosts_of(q):
                return q
        return None

    def id_of_instance(self, instance: str) -> str:
        """The id of the known machine a Bonjour instance name ("<name>
        <first six of id>", as ui.start_discovery registers it) belongs
        to, "" if none -- for an advertisement whose TXT did not arrive."""
        name, _, short = (instance or "").rpartition(" ")
        if len(short) != 6:
            return ""
        with self._lock:
            return next((q.id for q in self._peers.values()
                         if q.id.startswith(short)
                         and (not q.name or q.name == name)), "")

    @staticmethod
    def _hosts_of(p: Peer) -> set:
        """Every address a machine is known by: the ones it was seen at,
        and the Thunderbolt addresses its own status reports."""
        hs = {k.rpartition(":")[0] for k in p.addresses} | {p.host}
        c = (p.node or {}).get("cluster") if p.node else None
        for t in (c or {}).get("thunderbolt") or [] \
                if isinstance(c, dict) else []:
            if isinstance(t, dict) and isinstance(t.get("ip"), str):
                hs.add(t["ip"])
        return hs

    def introduce(self, host: str, header: str) -> None:
        """A peer asked for our status and said who it is. Anyone can send
        the header, so an introduction adds a peer only up to
        MAX_INTRODUCED of them (see refresh for forgetting)."""
        parts = (header or "").split()
        if len(parts) != 2 or not parts[1].isdigit() or len(parts[0]) > 64:
            return
        pid, port = parts[0], int(parts[1])
        if pid == self.me.get("id") or not 0 < port < 65536:
            return                                  # ourselves, or junk
        with self._lock:
            # checked and added in one hold: handler threads introducing
            # at once each saw room under the cap and all added
            key = f"{host}:{port}"
            p = self._peers.get(key) or self._owner(host, port, pid)
            only = sum(1 for q in self._peers.values()
                       if q.found_by == {"introduced"})
            if p is None and only >= MAX_INTRODUCED:
                return
            if p is None:
                p = self._peers[key] = Peer(host, int(port))
            p.addresses.add(key)
            p.found_by.add("introduced")
        p.id = p.id or pid

    # -- refresh --------------------------------------------------------
    def _http(self, url: str) -> dict:
        hdr = ({HEADER: f"{self.me.get('id', '')} {self.my_port}"}
               if self.reachable else {})
        return send_json(url, method="GET", headers=hdr,
                         timeout=transport.timeout_for("status"))

    @staticmethod
    def _speed(host: str) -> tuple:
        """(link kind, Gb/s) of the local interface that reaches `host`."""
        try:
            from knurlogic.cluster.links import gbps_of, link_of
            kind = link_of(host)
            return kind, float((gbps_of(host) if kind == "thunderbolt"
                                else 0) or 0)
        except (*PROC_ERRORS, ValueError, KeyError):
            return "other", 0.0

    def _classify(self, p: Peer, now: float) -> None:
        """Its state, from how long ago it last answered."""
        age = now - p.last_seen if p.last_seen else float("inf")
        if p.mismatch and age < GONE_S:
            p.state, p.problem = "version_mismatch", p.mismatch
        elif age < ANSWERING_S:
            p.state = "answering"
            p.problem = ""
        elif age < GONE_S:
            p.state = "stale"
            p.problem = p.problem or (f"{p.name or p.host} has not answered "
                                      f"for {age:.0f} s")
        else:
            p.state = "gone"

    def _probe(self, p: Peer, tries: list):
        """(address, doc, error): the status of the machine at its first
        address that answers (the fastest link first). Several addresses
        are asked at once, so a dead cable costs no more than a live one."""
        def get(k):
            return self._fetch(f"http://{k}/status.json?light=1")
        if len(tries) == 1:
            try:
                return tries[0], get(tries[0]), None
            except NET_ERRORS as e:
                return None, None, e
        got: dict = {}

        def one(k):
            try:
                got[k] = (get(k), None)
            except NET_ERRORS as e:
                got[k] = (None, e)
        ts = [threading.Thread(target=one, args=(k,), daemon=True)
              for k in tries]
        for t in ts:
            t.start()
        end = time.time() + transport.timeout_for("status") + 0.5
        for t in ts:
            t.join(max(end - time.time(), 0))
        for k in tries:
            if k in got and got[k][1] is None:
                return k, got[k][0], None
        return None, None, next((got[k][1] for k in tries
                                 if k in got), None)

    def _one(self, p: Peer) -> None:
        """Ask the machine for its (light) status: at the fastest of its
        addresses first, then the others, so a machine answering on its
        other cable stays one answering machine. One probe per peer at a
        time: a probe still out when the next round starts is left alone."""
        if not p.busy.acquire(blocking=False):
            return
        try:
            self._probe_one(p)
        finally:
            p.busy.release()

    def _probe_one(self, p: Peer) -> None:
        now = self.clock()
        if not p.link:
            p.link, p.gbps = self._speed(p.host)
        p.addresses.add(p.key)
        speed = {k: self._speed(k.rpartition(":")[0])[1]
                 for k in p.addresses if k != p.key}
        speed[p.key] = p.gbps
        tries = sorted(speed, key=lambda k: (-speed[k], k != p.key))[:3]
        k, doc, err = self._probe(p, tries)
        if k is None:
            p.problem = _describe(err or OSError("no address tried"), p)
            p.failing_since = p.failing_since or now
            self._classify(p, now)
            return
        if k != p.key:
            h, _, port = k.rpartition(":")
            p.host, p.port = h, int(port)
            p.link, p.gbps = self._speed(h)
        if not isinstance(doc, dict):
            # a peer's word is checked for shape before it is read: a list
            # or null here raised in the refresh and left the peer's old
            # "answering" in place
            p.problem = f"{p.key} answered with something not a status"
            self._classify(p, now)
            return
        own = next((n for n in doc.get("nodes") or []
                    if isinstance(n, dict)
                    and n.get("role") in ("local", "server")), None)
        if own is None or own.get("id") == self.me.get("id"):
            # Answered, but as someone else -- or as us, through a loop.
            p.problem = (f"{p.key} answered, but not as a knurlogic node"
                         if own is None else f"{p.key} is this machine")
            self._classify(p, now)
            return
        own = clean_node(own)
        p.id, p.name = own.get("id") or p.id, own.get("node") or p.name
        peers = doc.get("peers")
        p.node = own
        p.doc_peers = [q for q in (clean(peers) if isinstance(peers, list)
                                   else []) if isinstance(q, dict)]
        p.last_seen, p.failing_since = now, 0.0
        boot = doc.get("boot_id")
        boot = boot if isinstance(boot, str) else ""
        if p.boot_id and boot and boot != p.boot_id:
            p.restarts += 1     # same machine, a new page process
        p.boot_id = boot or p.boot_id
        v = doc.get("v")
        p.proto = v if isinstance(v, list) else None
        who = p.name or p.host
        try:
            protocol.check_version(v, who)
            p.mismatch = ""
        except protocol.ProtocolError:
            p.mismatch = protocol.mismatch_text(who, v)
        self._classify(p, now)

    def refresh(self) -> None:
        with self._lock:
            # introduced-only peers silent for an hour are forgotten
            now = self.clock()
            for k, p in list(self._peers.items()):
                if p.found_by == {"introduced"} and p.failing_since and \
                        now - p.failing_since > FORGET_INTRODUCED_S:
                    self._peers.pop(k)
            todo = list(self._peers.values())
        ts = [threading.Thread(target=self._one, args=(p,), daemon=True)
              for p in todo]
        for t in ts:
            t.start()
        for t in ts:
            t.join(transport.timeout_for("status") + 1)
        with self._lock:
            now = self.clock()
            for p in self._peers.values():
                self._classify(p, now)
            # A Bonjour-found-only peer is a ghost: once it has been gone for
            # more than GONE_S it is dropped (its Bonjour service is gone, and
            # a --peer or remembered entry is not kept as the gate's only
            # reason to list it). last_seen never moves for a peer that never
            # answered, so it clears the threshold on the first missed probe.
            # Peer-JSON memory is left for the peers that remain.
            for k, p in list(self._peers.items()):
                if p.found_by == {"bonjour"} and p.state == "gone" \
                        and now - p.last_seen > GONE_S:
                    self._peers.pop(k)
        self._dedupe()
        self._save()

    def _dedupe(self) -> None:
        """One machine, one peer: the same id AND name at two addresses (the
        cable and Wi-Fi of one Mac) keeps the preferred one, which inherits
        the other's sources. An id is what a peer SAYS it is, so two
        machines claiming one id under different names are both kept, and
        flagged -- never one silently merged away."""
        with self._lock:
            # a peer that answered at another of its addresses moves there
            for k, p in list(self._peers.items()):
                if k != p.key:
                    self._peers.pop(k)
                    q = self._peers.get(p.key)
                    if q is None or q is p:
                        self._peers[p.key] = p
                    else:
                        q.found_by |= p.found_by
                        q.addresses |= p.addresses
            by_id: dict[str, Peer] = {}
            for _k, p in list(self._peers.items()):
                if not p.id:
                    continue
                q = by_id.get(p.id)
                if q is None:
                    by_id[p.id] = p
                    continue
                if p.name and q.name and p.name != q.name:
                    for x, y in ((p, q), (q, p)):
                        x.problem = (f"{x.key} and {y.key} both claim to be "
                                     f"machine {x.id} ({x.name} / {y.name});"
                                     f" one of them is not what it says")
                    continue
                keep, drop = sorted((p, q), key=self._preference)
                keep.found_by |= drop.found_by
                keep.addresses |= drop.addresses | {drop.key}
                self._peers.pop(drop.key, None)
                by_id[p.id] = keep
            # an address that does not answer, and that a known machine
            # reports as its own (its other cable, learned by Bonjour or an
            # introduction), is that machine -- never a second one
            for k, p in list(self._peers.items()):
                if p.state == "answering" and p.id:
                    continue
                owner = next((q for q in by_id.values()
                              if q is not p and q.state == "answering"
                              and q.port == p.port
                              and (p.host in self._hosts_of(q)
                                   or (p.id and p.id == q.id))), None)
                if owner is None:
                    continue
                owner.found_by |= p.found_by
                owner.addresses |= p.addresses | {p.key}
                self._peers.pop(k, None)

    @staticmethod
    def _preference(p: Peer):
        """Answering beats silent; then Thunderbolt beats Ethernet beats
        Wi-Fi -- the same machine found over Wi-Fi and the cable is kept
        on the cable; then the faster cable (Thunderbolt 5 over 4); then
        the most recent answer."""
        rank = {"thunderbolt": 0, "loopback": 1, "ethernet": 2, "other": 3,
                "wifi": 4}.get(p.link, 3)
        return (p.state != "answering", rank, -(p.gbps or 0), -p.last_seen)

    def start(self) -> Peers:
        if self._thread is None:
            # a failed round is retried the next one (logged at debug)
            self._thread = every(REFRESH_S, self.refresh, "knurlogic-peers",
                                 first=True, level=logging.DEBUG)
        return self

    # -- reading --------------------------------------------------------
    def all(self) -> list[Peer]:
        """The peers the gate lets in: a machine reachable only over Wi-Fi
        and not named with --peer is not listed (no Wi-Fi cluster in 0.1.0),
        the same rule peer_refusal applies to its requests."""
        with self._lock:
            now = self.clock()
            for p in self._peers.values():
                self._classify(p, now)
            return sorted((p for p in self._peers.values()
                           if p.link != "wifi" or "manual" in p.found_by),
                          key=lambda p: p.name or p.key)

    def seen_by_peers(self) -> list[dict]:
        """What the peers that answer say about THIS machine. The only way
        a machine behind its own firewall can find out: its outbound works,
        and the peer's view is a measurement, not a guess."""
        out = []
        for p in self.all():
            if p.state != "answering":
                continue
            for q in p.doc_peers:
                if q.get("id") == self.me.get("id"):
                    out.append({"peer": p.name or p.key,
                                "state": q.get("state"),
                                "address": q.get("address")})
        return out

    def self_problem(self) -> str:
        blocked = [s for s in self.seen_by_peers()
                   if s["state"] in ("stale", "gone")]
        if not blocked:
            return ""
        who = ", ".join(s["peer"] for s in blocked)
        return (f"{who} can see this machine but cannot connect to it. The "
                f"macOS firewall on THIS machine is the usual cause: allow "
                f"incoming connections for this Python (System Settings -> "
                f"Network -> Firewall -> Options).")

    # -- memory ---------------------------------------------------------
    def _load(self) -> dict:
        d = files.read_json(self.store, {})
        return d.get("peers", {}) if d.get("schema") == STORE_SCHEMA else {}

    def _save(self) -> None:
        """Only peers that have answered at least once are remembered, so a
        typo in --peer does not haunt every later run."""
        if not self.persist:
            return
        old = self._load()
        changed = False
        for p in self.all():
            if not (p.id and p.last_seen):
                continue
            was = old.get(p.id) or {}
            # Rewritten when something a later run needs has changed, not
            # on every refresh: last_seen only counts once it is stale.
            if (was.get("address") != p.key or was.get("name") != p.name
                    or p.last_seen - was.get("last_seen", 0) > 300):
                old[p.id] = {"id": p.id, "name": p.name, "address": p.key,
                             "last_seen": round(p.last_seen, 1)}
                changed = True
        if not changed:
            return
        try:
            files.write_json(self.store, {"schema": STORE_SCHEMA,
                                          "peers": old}, indent=1)
        except OSError:
            pass
