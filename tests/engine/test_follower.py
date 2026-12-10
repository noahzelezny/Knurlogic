"""engine/split/follower.py: a following rank's prompt cache at load. No
model, no ring: the disk reads and the votes are recorded."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
pytest.importorskip("mlx.core")

from knurlogic.engine.prompt_cache import disk as prompt_disk
from knurlogic.engine.prompt_cache import layers
from knurlogic.engine.split import follower


@pytest.mark.parametrize("per_layer", [True, False])
def test_a_following_rank_restores_nothing_at_load(monkeypatch, per_layer):
    """Rank 0 restores nothing at load; a following rank read up to its
    prompt-cache size of saved entries whole, uncapped, for the vote to
    discard -- the 35B's rank on the M3 read 58 beside DeepSeek's and
    swapped both into a stall (2026-12-09). It reads nothing now, and
    still votes as rank 0 does: the per-split vote, then the per-layer one."""
    calls = []
    monkeypatch.setattr(prompt_disk, "host_key", lambda host: {"k": 1})
    monkeypatch.setattr(prompt_disk, "read",
                        lambda *a, **k: calls.append("read") or [])
    monkeypatch.setattr(prompt_disk, "candidates",
                        lambda *a, **k: calls.append("candidates") or [])
    monkeypatch.setattr(prompt_disk, "agree",
                        lambda link, got: calls.append(("agree", got)) or True)
    monkeypatch.setattr(layers.Store, "for_host",
                        classmethod(lambda cls, host: "store"))
    monkeypatch.setattr(layers, "uses_layers", lambda host: per_layer)
    monkeypatch.setattr(layers, "restore",
                        lambda n, store, link=None:
                        calls.append(("layers", n, store)) or [])
    link = SimpleNamespace(rank=1)
    key, got, store = follower.restore_at_load(SimpleNamespace(), link)
    assert (key, got, store) == ({"k": 1}, [], "store")
    assert calls == [("agree", []),
                     *([("layers", 0, "store")] if per_layer else [])]
