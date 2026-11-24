"""The stop: a logits processor that closes the think block once the probe
says the answer is ready.

It runs in the row's processor list, so the batch engine applies it where
it applies every processor (plain decode, and the verify of a drafting
step). After each decode forward the loop hands it the probe's score for
the token that step commits (`feed`); at a paragraph break inside the
thinking, a score at or over the threshold makes the next tokens the
template's think-end, after which the model writes its answer as it would
have. Where the probe carries a runaway gate (store.Risk), a stop that
reads as risky waits for the next break, a bounded number of times.
Onboarding uses the same object to keep the state at every break
(`keep_states`) instead of stopping.
"""

from __future__ import annotations

import threading

import mlx.core as mx
import numpy as np

from . import store

#: tokens whose text holds a paragraph break, per tokenizer (a vocabulary
#: decoded once: about a second for 250k ids)
_BREAKS: dict = {}
_lock = threading.Lock()


def break_ids(tokenizer) -> tuple[frozenset, frozenset, frozenset]:
    """(ids holding "\\n\\n", ids ending in "\\n", ids starting with "\\n"):
    a break is one token holding both newlines, or two tokens meeting at
    them -- the cut the probe was fitted at (docs/design/auto-effort.md)."""
    key = id(tokenizer)
    with _lock:
        hit = _BREAKS.get(key)
        if hit is not None and hit[0] is tokenizer:
            return hit[1]
        both, ends, starts = set(), set(), set()
        for i in range(len(tokenizer.vocab) if hasattr(tokenizer, "vocab")
                       else tokenizer.vocab_size):
            t = tokenizer.decode([i])
            if "\n\n" in t:
                both.add(i)
            if t.endswith("\n"):
                ends.add(i)
            if t.startswith("\n"):
                starts.add(i)
        sets = (frozenset(both), frozenset(ends), frozenset(starts))
        _BREAKS[key] = (tokenizer, sets)
        return sets


class ThinkSpan:
    """Whether a row is inside its think block, from the tokens it has
    emitted: the processors that act only while it thinks (AutoStop,
    runtime/thinking_loop) read it."""

    def __init__(self, tokenizer, reasoning: bool):
        self.start = tuple(getattr(tokenizer, "think_start_tokens", ()) or ())
        self.end = tuple(getattr(tokenizer, "think_end_tokens", ()) or ())
        self.inside = reasoning
        #: every token the row has emitted, as the processor saw them
        self.tokens: list[int] = []

    def track(self, hist: mx.array) -> list[int]:
        """Take the tokens `hist` holds past those seen; returns them."""
        new = hist[len(self.tokens):].tolist() \
            if int(hist.size) > len(self.tokens) else []
        for t in new:
            self.tokens.append(t)
            if self.end and tuple(self.tokens[-len(self.end):]) == self.end:
                self.inside = False
            elif self.start and \
                    tuple(self.tokens[-len(self.start):]) == self.start:
                self.inside = True
        return new


class AutoStop:
    """One request's stop. `threshold` None: never stop (onboarding)."""

    def __init__(self, tokenizer, *, reasoning: bool,
                 threshold: float | None, report: dict | None = None,
                 keep_states: bool = False,
                 risk: store.Risk | None = None):
        self.breaks, self.nl_end, self.nl_start = break_ids(tokenizer)
        self.span = ThinkSpan(tokenizer, reasoning)
        self.end = self.span.end
        self.threshold = threshold
        self.report = report if report is not None else {}
        self.keep_states = keep_states
        #: (history length at the break, states [L, D]) -- onboarding's
        self.states: list[tuple[int, np.ndarray]] = []
        #: history length -> (score, state) read by the loop, lazy
        self._reads: dict[int, tuple] = {}
        self._checked = -1
        self._forced_from: int | None = None
        #: the runaway gate (store.Risk) and where it first declined
        self.risk = risk
        self._deferred_from: int | None = None
        self.report.update(stopped=False, breaks_read=0, max_confidence=None)
        if risk is not None:
            self.report.update(risk_threshold=risk.threshold, deferrals=0,
                               risk_checks=[])

    def feed(self, at: int, score: mx.array | None,
             state: mx.array | None, risk: mx.array | None = None) -> None:
        """From the loop, after a decode forward: the probe's score (and
        the states, when onboarding; the runaway logit, when the gate is
        bound) for the token that makes the history `at` long. A drafting
        step feeds two."""
        self._reads = {k: v for k, v in self._reads.items() if k >= at - 1}
        self._reads[at] = (score, state, risk)

    @property
    def tokens(self) -> list[int]:
        return self.span.tokens

    @property
    def inside(self) -> bool:
        return self.span.inside

    def __call__(self, hist: mx.array, logits: mx.array) -> mx.array:
        n = int(hist.size)
        self.span.track(hist)
        if self._forced_from is not None:
            k = n - self._forced_from
            return only(logits, self.end[k]) if k < len(self.end) else logits
        if self.span.inside and n in self._reads and n != self._checked \
                and self._at_break():
            self._checked = n
            self._read(n)
            if self._forced_from is not None:
                return only(logits, self.end[0])
        return logits

    def _at_break(self) -> bool:
        last = self.tokens[-1]
        return last in self.breaks or (
            len(self.tokens) > 1 and last in self.nl_start
            and self.tokens[-2] in self.nl_end)

    def _read(self, n: int) -> None:
        score, state, risk = self._reads.pop(n)
        if self.keep_states and state is not None:
            self.states.append((n, np.array(state)))
        if score is None:
            return
        p = float(score.item())
        r = self.report
        r["breaks_read"] += 1
        r["max_confidence"] = max(p, r["max_confidence"] or 0.0)
        if self.threshold is not None and self.end and p >= self.threshold:
            if self._defer(n, risk):
                return
            self._forced_from = n
            r.update(stopped=True, confidence=round(p, 4),
                     stopped_at_token=n)

    def _defer(self, n: int, risk: mx.array | None) -> bool:
        """Whether the runaway gate declines the stop at history length
        `n`: its logit at or over the threshold, with deferrals and extra
        tokens left. Every check is reported, declined or not."""
        g = self.risk
        if g is None or risk is None:
            return False
        r = self.report
        logit = float(risk.item())
        extra = 0 if self._deferred_from is None else n - self._deferred_from
        defer = (logit >= g.threshold and r["deferrals"] < g.max_defer
                 and extra < g.max_extra)
        r["risk_checks"].append({"at_token": n, "logit": round(logit, 4),
                                 "deferred": defer})
        if defer:
            r["deferrals"] += 1
            if self._deferred_from is None:
                self._deferred_from = n
        return defer


def only(logits: mx.array, token: int) -> mx.array:
    """`logits` with every token but `token` impossible."""
    keep = mx.arange(logits.shape[-1]) == token
    return mx.where(keep, logits, mx.array(-float("inf"), logits.dtype))
