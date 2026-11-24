"""Bind Thinking: auto to the loaded model: its probe's tap when one is
fitted ("ready"), onboarding's wider tap when its Thinking setting is auto
and none is ("learning"), nothing otherwise ("off"). ModelHost binds at
load and unbinds at unload; onboarding rebinds when the setting changes or
a probe is fitted.
"""

from __future__ import annotations

import logging

from knurlogic.engine.model import thinking, trunk

from . import store
from .tap import Tap, default_layers

logger = logging.getLogger(__name__)


def wanted(path: str, split: bool,
           run: tuple[int, int, int] | None = None) -> tuple[str, str]:
    """(state, why) auto should be in for the model at `path`. `run`: a
    pipeline stage's (start, end, layers) (split/pipeline.run_of). On a
    pipeline split the stop runs on rank 0, which holds the last layers
    and samples (the followers take its tokens), when the probe's layer is
    one of its own; onboarding, which reads several layers, stays on one
    Mac."""
    if split:
        why = _split_why(store.load(store.base_of(path)), run)
        return ("off", why) if why else ("ready", "")
    if store.load(store.base_of(path)) is not None:
        return "ready", ""
    if thinking.server_default() == thinking.AUTO:
        return "learning", ""
    return "off", ("no probe for this model yet: set its Thinking to auto "
                   "to learn one")


def _split_why(probe: store.Probe | None,
               run: tuple[int, int, int] | None) -> str:
    """Why auto is off on this rank of a split; "" when its stop runs."""
    if run is None:
        return "a tensor split: auto runs on one Mac or a pipeline split"
    start, end, layers = run
    if end != layers:
        return "a pipeline follower: auto's stop runs on rank 0"
    if probe is None:
        return ("no probe for this model yet: it learns one served on one "
                "Mac")
    if not start <= probe.layer < end:
        return (f"the probe reads layer {probe.layer}, on another rank "
                f"(rank 0 holds layers [{start}, {end}))")
    return ""


def _run(model, split: bool) -> tuple[int, int, int] | None:
    """The pipeline stage `model` is, or None (a whole model or a tensor
    rank)."""
    from knurlogic.engine.split.pipeline import run_of
    return run_of(trunk.core_of(model)) if split else None


def bind(model, path: str, split: bool) -> None:
    unbind()
    run = _run(model, split)
    state, why = wanted(path, split, run)
    tap = None
    probe = None
    if state == "ready":
        probe = store.load(store.base_of(path))
        assert probe is not None
        if probe.risk is not None and run is not None \
                and not run[0] <= probe.risk.layer < run[1]:
            logger.info("Thinking: auto's runaway gate is off: it reads "
                        "layer %d, on another rank", probe.risk.layer)
            probe.risk = None
        layers = [probe.layer] + ([probe.risk.layer] if probe.risk else [])
        tap = Tap(model, layers, offset=run[0] if run else 0)
    elif state == "learning":
        tap = Tap(model, default_layers(len(trunk.core_of(model).layers)))
    store.ACTIVE.update(probe=probe, tap=tap, state=state, why=why,
                        path=path)
    logger.info("Thinking: auto %s%s", state, f" ({why})" if why else "")


def refresh(model, path: str, split: bool) -> None:
    """Rebind when what auto should be has changed (the setting moved, or
    onboarding fitted a probe)."""
    if wanted(path, split, _run(model, split))[0] != store.ACTIVE["state"] \
            or store.ACTIVE.get("path") != path:
        bind(model, path, split)


def unbind() -> None:
    tap = store.ACTIVE["tap"]
    if tap is not None:
        tap.remove()
    store.ACTIVE.update(probe=None, tap=None, state="off", why="",
                        path=None)
