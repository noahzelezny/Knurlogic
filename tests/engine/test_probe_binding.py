"""engine/probe/binding: on a pipeline split auto's probe is bound on rank
0 (the last layers, the rank that samples) when its layer is one of rank
0's; a follower, a tensor rank, or a probe layer elsewhere stays off and
says why."""
import numpy as np
import pytest

from knurlogic.engine.probe import binding, store

PROBE = store.Probe(base="b", layer=22, mean=np.zeros(1), scale=np.ones(1),
                    w=np.zeros(1), b=0.0, threshold=0.95)


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setattr(store, "load", lambda base: PROBE)
    monkeypatch.setattr(store, "base_of", lambda path: "b")


@pytest.mark.parametrize("split, run, state, why", [
    (False, None, "ready", ""),
    (True, (21, 45, 45), "ready", ""),               # rank 0 holds 22
    (True, (23, 45, 45), "off", "on another rank"),  # 22 is a follower's
    (True, (0, 21, 45), "off", "follower"),          # not the last layers
    (True, None, "off", "tensor split"),
])
def test_what_auto_is_on_each_kind_of_rank(probe, split, run, state, why):
    got, said = binding.wanted("m", split, run)
    assert got == state and why in said
    assert bool(said) == (state == "off")


def test_no_probe_on_a_split_is_off(monkeypatch):
    monkeypatch.setattr(store, "load", lambda base: None)
    monkeypatch.setattr(store, "base_of", lambda path: "b")
    state, why = binding.wanted("m", True, (21, 45, 45))
    assert state == "off" and "no probe" in why


@pytest.mark.parametrize("run, gated, layers", [
    (None, True, [22, 20]),              # one Mac: both layers tapped
    ((19, 45, 45), True, [22, 20]),      # rank 0 holds 20 and 22
    ((21, 45, 45), False, [22]),         # 20 is a follower's: gate off
])
def test_the_runaway_gate_binds_where_its_layer_is(monkeypatch, run, gated,
                                                    layers):
    gate = store.Risk(layer=20, w=np.zeros(1), b=0.0, threshold=0.0)
    p = store.Probe(base="b", layer=22, mean=np.zeros(1), scale=np.ones(1),
                    w=np.zeros(1), b=0.0, risk=gate)
    monkeypatch.setattr(store, "load", lambda base: p)
    monkeypatch.setattr(store, "base_of", lambda path: "b")
    monkeypatch.setattr(binding, "_run", lambda model, split: run)
    seen = {}
    monkeypatch.setattr(binding, "Tap", lambda model, ls, offset=0:
                        seen.setdefault("layers", ls))
    monkeypatch.setattr(store, "ACTIVE", dict(store.ACTIVE, tap=None))
    binding.bind(object(), "m", split=run is not None)
    assert seen["layers"] == layers
    assert (store.ACTIVE["probe"].risk is not None) is gated
