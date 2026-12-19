"""A thinking loop: verbatim repeats in a row's thinking, then a nudge out of
it, then the think block's end.

A request asks for it with `reasoning_loop`; Thinking auto turns it on
unless the request says false (docs/guide/chat-and-api.md).
While the row thinks, `LoopMonitor` watches the decoded text for a block of
lines that repeats back to back, or a unit repeating inside a line that
does not end; on a trip `LoopNudge` forces the nudge's tokens into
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
#: no window and no period cap: a loop's period has no bound. Windows of
#: 8000 and then 64000 characters each lost to a longer one -- GLM-5.3-
#: Flash looped on 24 lines (4210 characters) for 59 copies, then on 113
#: lines (22953 characters) for 69 copies over 5 hours (Chuck PM steps 597
#: and 656, 2026-12-15/16). The monitor keeps every complete line of
#: the thinking and checks only the periods that end on an earlier copy of
#: the newest line (the most recent RECENT_COPIES of them)
RECENT_COPIES = 16
#: a line this short (stripped) is too common to anchor a period: a blank
#: or "ok" recurs everywhere; the next substantive line checks the cycle
MIN_ANCHOR_CHARS = 8


#: a loop inside one line that never ends (no newline for 1.8M characters:
#: a sentence repeated, then " already" ~100k times; Chuck reviewer
#: request 3396cd6a4ba7, 2026-12-18): the partial line's tail is checked
#: for a unit repeated THRESHOLD times spanning at least MIN_SPAN_CHARS,
#: the unit found as an earlier copy of the line's last ANCHOR_CHARS
ANCHOR_CHARS = 32
MIN_SPAN_CHARS = 200
#: how far back in the line an earlier copy of the anchor is looked for:
#: THRESHOLD copies of a unit this long
MAX_UNIT_CHARS = 4000
#: the line is rechecked each time it grows this much
RECHECK_CHARS = 16


@dataclass(frozen=True)
class LoopHit:
    """A loop: one period of the repeat, its copies, its length in lines."""

    block: str
    repeats: int
    period_lines: int


def _tail_repeat(keys: list[str], sizes: list[int], periods,
                 threshold: int,
                 min_block_chars: int) -> tuple[int, int] | None:
    """(period, copies) for the smallest of `periods` (in lines, ascending)
    whose block repeats at least `threshold` times at the tail of `keys`
    (the lines; `sizes` each line's stripped length), the block
    holding `min_block_chars`; None when none does."""
    n = len(keys)
    for p in periods:
        if p * threshold > n:
            break
        if sum(sizes[n - p:]) < min_block_chars:
            continue
        count, i = 1, n - p
        while i - p >= 0 and keys[i - p:i] == keys[i:i + p]:
            count += 1
            i -= p
        if count >= threshold:
            return p, count
    return None


def char_repeat(text: str, *, threshold: int = THRESHOLD,
                min_span: int = MIN_SPAN_CHARS) -> LoopHit | None:
    """A LoopHit (period_lines 0) when the tail of `text`, one line, is a
    unit repeated at least `threshold` times back to back over at least
    `min_span` characters. Units are found as the distances back to
    earlier copies of the last ANCHOR_CHARS, nearest first."""
    n = len(text)
    if n < min_span:
        return None
    anchor = text[-ANCHOR_CHARS:]
    lo = max(0, n - MAX_UNIT_CHARS - len(anchor))
    at = text.rfind(anchor, lo, n - 1)
    while at >= 0:
        u = n - len(anchor) - at
        if u * threshold <= n:
            unit = text[n - u:]
            count, i = 1, n - u
            while i - u >= 0 and text[i - u:i] == unit:
                count += 1
                i -= u
            if count >= threshold and count * u >= min_span:
                return LoopHit(unit, count, 0)
        at = text.rfind(anchor, lo, at + len(anchor) - 1)
    return None


def trailing_repeat(lines: list[str], *, threshold: int = THRESHOLD,
                    max_period_lines: int | None = None,
                    min_block_chars: int = MIN_BLOCK_CHARS) -> LoopHit | None:
    """A LoopHit when the tail of `lines` is a block repeated at least
    `threshold` times verbatim. Smallest period first, so the unit found is
    the fundamental one; a block needs `min_block_chars` of non-whitespace,
    so blank lines or a short repeated token never trip it."""
    n = len(lines)
    top = n // threshold if max_period_lines is None else \
        min(max_period_lines, n // threshold)
    got = _tail_repeat(lines, [len(x.strip()) for x in lines],
                       range(1, top + 1), threshold, min_block_chars)
    if got is None:
        return None
    p, count = got
    return LoopHit("\n".join(lines[n - p:]).strip("\n"), count, p)


class LoopMonitor:
    """Fed streamed thinking, it trips once a line-structured verbatim loop
    forms, then latches until `reset`, so the caller acts once per loop.
    It keeps every complete line of the thinking and where each text
    occurred, so a loop of any period is caught at its `threshold`-th
    copy; the line still forming is checked for a repeat inside it
    (`char_repeat`). Lines are compared as text, never by `hash()`: that is seeded per
    process, and a split's ranks must trip alike."""

    def __init__(self, *, threshold: int = THRESHOLD,
                 min_block_chars: int = MIN_BLOCK_CHARS) -> None:
        self.threshold = max(2, threshold)
        self.min_block_chars = min_block_chars
        self.reset()

    def reset(self) -> None:
        self._partial = ""
        #: the partial line's length at its last within-line check
        self._checked = 0
        self._lines: list[str] = []
        self._sizes: list[int] = []
        self._seen: dict[str, list[int]] = {}
        self.hit: LoopHit | None = None

    def feed(self, chunk: str) -> LoopHit | None:
        if self.hit is not None or not chunk:
            return self.hit
        *done, self._partial = (self._partial + chunk).split("\n")
        for line in done:
            self._add(line)
            if self.hit is not None:
                return self.hit
        if done:
            self._checked = 0
        if len(self._partial) - self._checked >= RECHECK_CHARS:
            self._checked = len(self._partial)
            self.hit = char_repeat(self._partial, threshold=self.threshold)
        return self.hit

    def _add(self, line: str) -> None:
        n = len(self._lines)
        size = len(line.strip())
        before = self._seen.setdefault(line, [])
        periods = [n - j for j in reversed(before[-RECENT_COPIES:])]
        self._lines.append(line)
        self._sizes.append(size)
        before.append(n)
        if size < MIN_ANCHOR_CHARS or not periods:
            return
        got = _tail_repeat(self._lines, self._sizes, periods, self.threshold,
                           self.min_block_chars)
        if got is not None:
            p, count = got
            self.hit = LoopHit("\n".join(self._lines[-p:]).strip("\n"),
                               count, p)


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
