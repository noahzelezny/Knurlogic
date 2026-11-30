"""interfaces/page/nodes: what this machine says of itself on its snapshot,
which peers relay whole -- here, its temperature limit, so every page can
suggest one when a machine runs hot with none set."""
from knurlogic.engine.runtime import cooling
from knurlogic.interfaces.page import nodes


def test_this_machines_snapshot_carries_its_temperature_limit(monkeypatch):
    from knurlogic.cluster import here
    monkeypatch.setattr(here, "node_info", lambda ws: {"working_set": ws})
    for limit in (None, 85.0):
        monkeypatch.setattr(cooling, "limit_c", lambda limit=limit: limit)
        snap = {"memory": {"working_set_bytes": 7}}
        nodes._add_own(snap)
        assert snap["temp_limit_c"] == limit
        assert snap["cluster"] == {"working_set": 7}


def test_a_limit_that_cannot_be_read_is_none(monkeypatch):
    from knurlogic.cluster import here
    monkeypatch.setattr(here, "node_info", lambda ws: {})

    def broken():
        raise OSError("settings.json unreadable")
    monkeypatch.setattr(cooling, "limit_c", broken)
    snap: dict = {}
    nodes._add_own(snap)
    assert snap["temp_limit_c"] is None


# --- which peers become cards, the count, and the troubleshooting text -----
# The card set, the N/M count and the "asleep?" hint are built together in
# status_fn: `d.nodes` is the one list the count and the cards come from. A
# peer's classification (answering / stale / gone) -- see peers.py -- then
# decides what this page shows of it. The peers here are never-probed
# machines named RFC5737 (192.0.2.x, never routable), so no probe runs.
def _peers(answer=None, never=None, gone=None, stale=None):
    from types import SimpleNamespace
    return SimpleNamespace(
        all=lambda: [p for p in (answer, never, gone, stale) if p],
        seen_by_peers=lambda: [],
        self_problem=lambda: "",
    )


def _peer(name, host, *, state, last_seen, problem="", node=None):
    from knurlogic.cluster.peers import Peer
    return Peer(host=host, port=8765, id=name.lower(), name=name,
                state=state, last_seen=last_seen, problem=problem,
                node=node)


def _status(monkeypatch, peers):
    """status_fn with its slow/hardware bits swapped out; the nodes list."""
    monkeypatch.setattr(cooling, "limit_c", lambda: None)
    monkeypatch.setattr(nodes.footprint, "memory_map", lambda: {})
    monkeypatch.setattr(nodes.wired, "advise", lambda need=0: {"action": "ok"})
    monkeypatch.setattr(nodes.identity, "identity",
                        lambda: {"id": "me", "name": "Local"})
    monkeypatch.setattr(nodes, "PEERS", peers)
    snap, _ = nodes.status_fn()
    return snap


def test_never_answered_peer_is_neither_a_card_nor_in_the_count(monkeypatch):
    """A peer this page only browsed -- it never answered a status probe,
    so it last answered at 0.0 -- has no snapshot to show and no place in
    the count (REQ 2): it is absent from d.nodes entirely, never counted as
    a node, never offered as a machine."""
    now = 1000.0
    answer = _peer("Ans", "192.0.2.10", state="answering", last_seen=now,
                   node={"node": "Ans", "memory": {"working_set_bytes": 100}})
    never = _peer("Never", "192.0.2.11", state="gone", last_seen=0.0)
    snap = _status(monkeypatch, _peers(answer, never, None, None))
    names = [n["node"] for n in snap["nodes"]]
    assert names == ["Local", "Ans"]        # Never is not a node here
    assert snap["cluster"]["nodes_total"] == 2


def test_gone_peer_counts_but_takes_no_card(monkeypatch):
    """A peer that answered and then went silent (state "gone") stays
    remembered and keeps its place in the N/M count (REQ 4), but gets no
    card: its snapshot is flagged hidden_card and carries no troubleshooting
    text, since a machine that is gone is not something to troubleshoot."""
    now = 1000.0
    answer = _peer("Ans", "192.0.2.20", state="answering", last_seen=now,
                   node={"node": "Ans", "memory": {"working_set_bytes": 100}})
    # A machine that last answered 30 s ago, then fell silent.
    gone = _peer("Gone", "192.0.2.21", state="gone", last_seen=now,
                 problem="Gone has not answered for 30 s")
    snap = _status(monkeypatch, _peers(answer, None, gone, None))
    nodes_seen = [n["node"] for n in snap["nodes"]]
    assert "Gone" in nodes_seen          # still remembered, still in the count
    assert snap["cluster"]["nodes_total"] == 3
    node = next(n for n in snap["nodes"] if n["node"] == "Gone")
    assert node["hidden_card"] is True   # the display shows no card
    assert node["problem"] == ""         # and nothing to troubleshoot


def test_only_stale_peers_carry_troubleshooting_text(monkeypatch):
    """The "has not answered for N s" hint is shown only for stale peers
    (REQ 5): it stays with the one recently answered, now silent; gone and
    never-answered peers carry none, and only the stale peer keeps its card.
    """
    now = 1000.0
    stale = _peer("Stale", "192.0.2.30", state="stale", last_seen=now,
                  problem="Stale has not answered for 12 s")
    snap = _status(monkeypatch, _peers(None, None, None, stale))
    node = next(n for n in snap["nodes"] if n["node"] == "Stale")
    assert node["problem"] == "Stale has not answered for 12 s"  # text shown
    assert node["hidden_card"] is False                          # card shown
