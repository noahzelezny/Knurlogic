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
