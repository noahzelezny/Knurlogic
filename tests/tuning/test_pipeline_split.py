"""tuning/pipeline_split: the layers Thinking auto reads stay on rank 0."""
from knurlogic.tuning import pipeline_split

GIB = 2**30
RANKS = [{"name": "lead", "working_set_bytes": 80 * GIB},
         {"name": "follow", "working_set_bytes": 80 * GIB}]


def _shares(leader_from):
    return pipeline_split.pipeline_shares([2 * GIB] * 45, RANKS, GIB,
                                          6 * GIB, leader_from=leader_from)


def test_rank_0_takes_the_layers_auto_reads():
    """GLM-5.3-Flash's runaway gate reads layer 20; a 23/22 cut left it on
    the follower and the gate off (2026-12-15)."""
    assert _shares(None)["bounds"][0] == (23, 45)
    s = _shares(20)
    assert s["bounds"] == [(20, 45), (0, 20)]
    assert s["layers"] == [25, 20]
    assert "no room" not in s["reason"]


def test_a_layer_rank_0_has_no_room_for_keeps_the_cut_and_says_so():
    s = _shares(1)
    assert s["bounds"][0] == (23, 45)
    assert "no room for layer 1" in s["reason"]
    assert "stop or runaway gate is off on this split" in s["reason"]


def test_a_layer_rank_0_holds_already_moves_nothing():
    assert _shares(30)["bounds"] == _shares(None)["bounds"]
