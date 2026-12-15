"""A thinking loop: verbatim repeats in a row's thinking, then a nudge out of
it, then the think block's end.

A request asks for it with `reasoning_loop`; Thinking auto turns it on
unless the request says false (docs/guide/chat-and-api.md).
While the row thinks, `LoopMonitor` watches the decoded text for a block of
lines that repeats back to back; on a trip `LoopNudge` forces the nudge's tokens into
the thinking, so they stream as reasoning and stay in the trace the client
keeps. After `halt_after` nudges, the next trip forces the think-end
tokens instead. The detector is the one Chuck's agent harness reads
(Noah, 2026-11-15: the basic loop detection in the server, the more
developed checks in Chuck).

It runs in the row's processor list beside AutoStop and the penalties; it
reads only the tokens, so every rank of a split builds the same one from
the admission's `loop` field and forces alike.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from knurlogic.engine.probe.stop import ThinkSpan, only

#: a nudge when the request names none: it reads as the model's own
#: thought, so a student distilled from the trace learns to write it
NUDGE = ("\n\nWait, I am repeating myself. That line of thought is not "
         "getting anywhere; let me step back and try something different."
         "\n\n")
#: nudges before a trip ends the thinking instead
HALT_AFTER = 2
#: three copies of a 40-character block back to back: prose does not repeat
#: a 40-character span three times running; Scout's looping trace had ~15
THRESHOLD = 3
MIN_BLOCK_CHARS = 40
MAX_PERIOD_LINES = 40
#: the thinking tail the monitor keeps (characters): THRESHOLD copies of a
#: long block. 8000 never held three copies of GLM-5.3-Flash's 24-line,
#: 4210-character loop (Chuck PM step 597, 2026-12-15: 59 verbatim copies,
#: no trip); replayed, any window from 13000 trips at the third copy
WINDOW_CHARS = 64000


@dataclass(frozen=True)
class LoopHit:
    """A loop: one period of the repeat, its copies, its length in lines."""

    block: str
    repeats: int
    period_lines: int


def trailing_repeat(lines: list[str], *, threshold: int = THRESHOLD,
                    max_period_lines: int = MAX_PERIOD_LINES,
                    min_block_chars: int = MIN_BLOCK_CHARS) -> LoopHit | None:
    """A LoopHit when the tail of `lines` is a block repeated at least
    `threshold` times verbatim. Smallest period first, so the unit found is
    the fundamental one; a block needs `min_block_chars` of non-whitespace,
    so blank lines or a short repeated token never trip it."""
    n = len(lines)
    for p in range(1, min(max_period_lines, n // threshold) + 1):
        block = lines[n - p:]
        if len("\n".join(block).strip()) < min_block_chars:
            continue
        count, i = 0, n
        while i - p >= 0 and lines[i - p:i] == block:
            count += 1
            i -= p
        if count >= threshold:
            return LoopHit("\n".join(block).strip("\n"), count, p)
    return None


class LoopMonitor:
    """Fed streamed thinking, it trips once a line-structured verbatim loop
    forms, then latches until `reset`, so the caller acts once per loop."""

    def __init__(self, *, threshold: int = THRESHOLD,
                 min_block_chars: int = MIN_BLOCK_CHARS,
                 max_period_lines: int = MAX_PERIOD_LINES,
                 window_chars: int = WINDOW_CHARS) -> None:
        self.threshold = max(2, threshold)
        self.min_block_chars = min_block_chars
        self.max_period_lines = max_period_lines
        self.window_chars = window_chars
        self._buf = ""
        self.hit: LoopHit | None = None

    def reset(self) -> None:
        self._buf = ""
        self.hit = None

    def feed(self, chunk: str) -> LoopHit | None:
        if self.hit is not None or not chunk:
            return self.hit
        self._buf = (self._buf + chunk)[-self.window_chars:]
        if "\n" not in chunk:       # only a new complete line can match
            return None
        complete = self._buf.split("\n")[:-1]   # the line still forming
        if len(complete) < self.threshold:
            return None
        self.hit = trailing_repeat(
            complete, threshold=self.threshold,
            max_period_lines=self.max_period_lines,
            min_block_chars=self.min_block_chars)
        return self.hit


def config(value: object) -> dict | None:
    """A request's `reasoning_loop` -> {"nudge", "halt_after"}, None when
    off. True takes the defaults; an object may set either. ValueError
    names what is wrong."""
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("reasoning_loop must be true, false or an object")
    unknown = set(value) - {"nudge", "halt_after"}
    if unknown:
        raise ValueError(f"reasoning_loop: unknown field(s) "
                         f"{', '.join(sorted(unknown))}")
    nudge = value.get("nudge", NUDGE)
    halt = value.get("halt_after", HALT_AFTER)
    if not isinstance(nudge, str) or not nudge.strip():
        raise ValueError("reasoning_loop.nudge must be a non-empty string")
    if isinstance(halt, bool) or not isinstance(halt, int) or halt < 0:
        raise ValueError("reasoning_loop.halt_after must be an integer >= 0")
    return {"nudge": nudge, "halt_after": halt}


class LoopNudge:
    """One request's loop breaker, a logits processor. `report` gets
    {"nudges", "halted", "loops": [{"at_token", "repeats", "period_lines"}]}
    (usage.knurlogic.thinking.loop)."""

    def __init__(self, tokenizer, *, reasoning: bool, nudge: str,
                 halt_after: int, report: dict | None = None):
        self.tokenizer = tokenizer
        self.span = ThinkSpan(tokenizer, reasoning)
        self.nudge = tuple(tokenizer.encode(nudge, add_special_tokens=False))
        self.halt_after = halt_after
        self.monitor = LoopMonitor()
        self.report = report if report is not None else {}
        self.report.update(nudges=0, halted=False, loops=[])
        #: (history length the forcing started at, the tokens it forces)
        self._forcing: tuple[int, tuple[int, ...]] | None = None

    def __call__(self, hist: mx.array, logits: mx.array) -> mx.array:
        n = int(hist.size)
        new = self.span.track(hist)
        if self._forcing is not None:
            start, seq = self._forcing
            if n - start < len(seq):
                return only(logits, seq[n - start])
            self._forcing = None
            self.monitor.reset()        # the nudge and the loop before it
            return logits
        if not self.span.inside or not new:
            return logits
        hit = self.monitor.feed(self.tokenizer.decode(new))
        if hit is None:
            return logits
        r = self.report
        r["loops"].append({"at_token": n, "repeats": hit.repeats,
                           "period_lines": hit.period_lines})
        if r["nudges"] < self.halt_after and self.nudge:
            r["nudges"] += 1
            seq = self.nudge
        elif self.span.end:
            r["halted"] = True
            seq = self.span.end
        else:
            self.monitor.reset()
            return logits
        self._forcing = (n, seq)
        return only(logits, seq[0])


def processor(tokenizer, initial: str, cfg: dict,
              report: dict | None = None) -> LoopNudge:
    """The LoopNudge for an admission: `initial` is the control machine's
    start state, `cfg` what `config` returned (rank 0 and every follower
    build it from the same two)."""
    return LoopNudge(tokenizer, reasoning=initial == "reasoning",
                     nudge=cfg["nudge"], halt_after=cfg["halt_after"],
                     report=report)
