"""Pause between steps while this machine runs hot: the operator's
temperature limit (KNURLOGIC_TEMP_LIMIT_C, knurlogic-wide; off unless set).

The OS throttles on its own near its limit; this is the operator's
earlier, gentler line (Noah, 2026-10-25: "I don't want my gear to be
redlining, and that's a choice the operator deserves"). At or over the
limit, the step waits until the hottest sensor (machine/metrics.temp_c,
what the page shows) is COOL_BY_C under it, or MAX_PAUSE_S has passed,
then generation carries on where it was: nothing is unloaded or redone.

On a split each rank checks its own machine before each step. A rank that
pauses holds the others in their next collective, so the whole ring waits
for its hottest machine; that is safe because a ring's liveness is judged
by the kernel's keepalive, never by a timer on the work
(engine/split/liveness).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from knurlogic.machine import metrics
from knurlogic.tuning import groups

logger = logging.getLogger(__name__)

#: resume this far under the limit, so a pause does not flap at the line
#: (Noah's choice, 2026-10-25; VQ Lab's guard uses the same band)
COOL_BY_C = 10.0
#: the longest one pause lasts: a request never looks hung (Noah, 2026-10-25)
MAX_PAUSE_S = 120.0
#: between sensor reads while paused
POLL_S = 5.0
#: the least time between two checks while running: a reading is a round of
#: IOKit calls, and a decode step is milliseconds
CHECK_S = 5.0


def limit_c() -> float | None:
    """The limit as saved knurlogic-wide over the environment, read live;
    None when off."""
    from knurlogic.tuning import preferences
    return groups.temp_limit_c(preferences.group_env(groups.THERMAL_KNOBS))


class Cooling:
    """Call before each step: returns the seconds it paused (0.0 mostly)."""

    def __init__(self, *, read: Callable[[], float | None] = metrics.temp_c,
                 limit: Callable[[], float | None] = limit_c,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self._read, self._limit = read, limit
        self._clock, self._sleep = clock, sleep
        self._checked = float("-inf")
        #: pauses taken and their seconds, for the status line
        self.pauses = 0
        self.paused_s = 0.0

    def __call__(self) -> float:
        now = self._clock()
        if now - self._checked < CHECK_S:
            return 0.0
        self._checked = now
        lim = self._limit()
        t = self._read() if lim is not None else None
        if lim is None or t is None or t < lim:
            return 0.0
        resume = lim - COOL_BY_C
        logger.warning("cooling: %.1f °C, at or over the %g °C limit; "
                       "pausing until %g °C (at most %.0f s)", t, lim, resume,
                       MAX_PAUSE_S)
        while self._clock() - now < MAX_PAUSE_S:
            self._sleep(POLL_S)
            t = self._read()
            if t is None or t <= resume:
                break
        paused = self._clock() - now
        self.pauses += 1
        self.paused_s += paused
        logger.info("cooling: resumed at %s °C after %.0f s",
                    "?" if t is None else f"{t:.1f}", paused)
        self._checked = self._clock()
        return paused
