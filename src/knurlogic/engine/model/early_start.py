"""Start a decode step on the GPU while Python still builds it.

mlx runs nothing until a graph is evaluated, so a trunk's forward left the GPU
idle for as long as Python took to build all its layers: 2 to 3 ms, of a step
that runs 11 (a 35B MoE) to 25 (half of a 422B one). Every few layers the
stream so far is handed over (`mx.async_eval`) and Python goes on. The graph,
and so every number in it, is the same.

M4 Max, whole step against every 5 layers: Qwen3.6-35B-A3B 4-bit 82 and 95
tok/s, three rows 177 and 199; a 2.25-bit NemoChonk Nano 46.7 and 55.
"""
from __future__ import annotations

import logging

import mlx.core as mx

from .trunk import _Wrap, core_of

logger = logging.getLogger(__name__)

#: layers handed over at a time; 3 to 10 measured within 3% of each other
EVERY = 5
#: tokens of a step this is for: a prompt chunk's graph is cheap beside its
#: run, and evaluated whole its temporaries are freed as they were
SHORT = 8


class Start(_Wrap):
    """A layer after which a short step so far goes to the GPU."""

    def __call__(self, x, *a, **kw):
        y = self.inner(x, *a, **kw)
        if x.shape[1] <= SHORT:
            mx.async_eval(y)
        return y


def start_early(model) -> int:
    """Wrap every EVERY-th layer of the loaded `model`'s trunk, in place; the
    last is left, its output being evaluated with the step. -> how many: 0
    for a model with no trunk where the others have it, which runs as it did."""
    try:
        core = core_of(model)
        layers = list(core.layers)
    except AttributeError:
        logger.info("no trunk layers found on %s: its steps start whole",
                    type(model).__name__)
        return 0
    at = range(EVERY - 1, len(layers) - 1, EVERY)
    for i in at:
        layers[i] = Start(layers[i])
    core.layers = layers
    return len(at)
