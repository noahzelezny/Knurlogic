"""Word times from a forced aligner: Whisper's segments cut into windows,
each window's aligner items mapped back onto the transcript's words, then
the repairs a forced aligner's output needs.

Pure Python over plain numbers: the aligner itself is a callable handed
in (speech.py passes the Qwen3 aligner's), so every pass here is tested
without weights. The passes, their order and every constant come from
Scout's `apps/editor/forced_align.py`, where each was measured; the
measurements are kept beside the constants. What differs from Scout, and
why, is in docs/design/transcription.md: windows end on segment
boundaries, a word the aligner could not time is reported untimed (never
silently given another source's time), and words are matched by letters
and digits in any script, not ASCII only.

A transcript's words are its segments' text split on whitespace, so a
language written without spaces is one "word" per run, and the map joins
the aligner's per-character items back into it.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise

import numpy as np

logger = logging.getLogger(__name__)

#: The longest window aligned at once, seconds. Scout measured peak process
#: RSS and its CH0 wrong-token rate, 4-bit aligner: 30 s 1.58 GB 7.9 %,
#: 60 s 1.62 GB 6.6 %, 120 s 1.74 GB 4.6 % -- the best timing for 0.16 GB.
#: (mx.get_peak_memory reads 2.43/2.57/3.14 GB for the same rows and once
#: led to a worse choice: RSS is what the OS charges.) The model tops out
#: at 5 minutes.
WINDOW_S = 120.0
#: Audio kept either side of a window's segments, seconds (Scout's).
WINDOW_PAD_S = 0.25
#: Under this fraction of a window's words matched, its alignment is not
#: trusted and its words are reported untimed (Scout's "alignment too
#: weak" guard).
MIN_COVERAGE = 0.5
#: Onsets strictly increase by at least this, seconds: the nudge Scout's
#: voice path uses.
MIN_GAP_S = 0.01
#: A word's shortest duration, seconds: shorter than any spoken word, but
#: long enough to own a highlight. The aligner gives ~3 % of words zero
#: duration (short function words), and a zero-length word never lights.
MIN_WORD_S = 0.04

#: A word's longest plausible duration is BASE + PER_SYLLABLE x syllables,
#: at least FLOOR, seconds. Scout, 2026-08-30: an 18 s stretch the aligner
#: could not explain got "Here's" and "a" 3.71 s each and stamped a line
#: 11 s late. A duration this long means the POSITION is a guess too, so
#: the word is clamped and reported untimed. A syllable is ~0.2 s fast,
#: ~0.4 s drawled; the allowance is about triple, never firing on ordinary
#: speech (85 of 8,307 words over 33 clips, all short function words).
MAX_WORD_BASE_S = 0.35
MAX_WORD_PER_SYLLABLE_S = 0.45
MAX_WORD_FLOOR_S = 1.0

#: A short function word glued to a breath or laugh: Scout, 2026-08-15,
#: "to be kind" -- 'to' at 104.16-104.32 (0.16 s), then 6.48 s before 'be'.
#: The aligner has no non-speech class, so it anchors the quietest words
#: on the nearest sound; it returns no confidence, so shape decides:
#: shorter than GLUE_MAX_WORD_S, with GLUE_MIN_GAP_S or more on both sides.
GLUE_MAX_WORD_S = 0.2
GLUE_MIN_GAP_S = 2.0
#: A re-anchored word ends this far before its next neighbour, seconds.
GLUE_REANCHOR_GAP_S = 0.05
#: The closed class re-anchoring may move: the words with the least
#: acoustic energy. A misplaced content word is a different failure.
GLUE_FUNCTION_WORDS = frozenset({
    "to", "a", "an", "the", "of", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "can",
    "shall", "it", "he", "she", "they", "we", "you", "i", "me",
    "him", "her", "them", "us", "my", "your", "his", "its", "our",
    "their", "this", "that", "these", "those", "and", "or", "but",
    "if", "then", "than", "so", "no", "not", "yes",
})

#: The aligner's language names for the 11 it knows, by ISO code.
LANGUAGES = {
    "en": "English", "zh": "Chinese", "yue": "Cantonese", "fr": "French",
    "de": "German", "it": "Italian", "ja": "Japanese", "ko": "Korean",
    "pt": "Portuguese", "ru": "Russian", "es": "Spanish",
}

_VOWEL_RUN = re.compile(r"[aeiouy]+", re.IGNORECASE)

#: (text, start, end) seconds from the window's first sample
Item = tuple[str, float, float]
#: The aligner: (window samples, the window's text, language name) -> items
Aligner = Callable[[np.ndarray, str, str], Sequence[Item]]


@dataclass
class Word:
    """One transcript word and its time, seconds. `timed`: the aligner
    measured it and no repair invented it."""
    text: str
    start: float
    end: float
    segment: int
    timed: bool = False


@dataclass
class Window:
    """One aligned window: its segments [lo, hi), its words [first, last),
    how many the aligner matched, and why it did not hold ("" when it
    did)."""
    lo: int
    hi: int
    first: int
    last: int
    matched: int = 0
    why: str = ""

    @property
    def aligned(self) -> bool:
        return not self.why

    def to_json(self, segments: Sequence[dict]) -> dict:
        return {"start": float(segments[self.lo]["start"]),
                "end": float(segments[self.hi - 1]["end"]),
                "words": self.last - self.first, "matched": self.matched,
                "aligned": self.aligned,
                **({"reason": self.why} if self.why else {})}


@dataclass
class Aligned:
    """The words with their times, each window's report, and the indices
    of the words whose times were not measured."""
    words: list[Word]
    windows: list[Window] = field(default_factory=list)

    @property
    def untimed(self) -> list[int]:
        return [i for i, w in enumerate(self.words) if not w.timed]


def language_name(code: str | None) -> str | None:
    """Whisper's ISO code as the aligner's language name; None when the
    aligner does not know the language."""
    return LANGUAGES.get((code or "").split("-")[0].lower())


def norm(text: str) -> str:
    """What the aligner keeps of a word: letters, digits and apostrophes
    in any script (its processor's is_kept_char), lower-cased."""
    return "".join(ch for ch in text.lower() if ch == "'"
                   or unicodedata.category(ch)[0] in "LN")


def syllables(word: str) -> int:
    """Vowel runs, at least 1: only has to tell "a" from "particularly"
    for the plausibility ceiling; off by one moves it 0.45 s."""
    core = re.sub(r"[^a-z]", "", word.lower())
    return max(1, len(_VOWEL_RUN.findall(core))) if core else 1


def max_plausible_s(word: str) -> float:
    """The longest `word` could credibly take to say, seconds."""
    return max(MAX_WORD_FLOOR_S,
               MAX_WORD_BASE_S + MAX_WORD_PER_SYLLABLE_S * syllables(word))


def words_of(segments: Sequence[dict]) -> list[Word]:
    """Each segment's whitespace-split words, untimed, spread over the
    segment by length: the place a word keeps when nothing times it."""
    out: list[Word] = []
    for k, seg in enumerate(segments):
        texts = str(seg.get("text") or "").split()
        if not texts:
            continue
        s0, s1 = float(seg["start"]), float(seg["end"])
        total = sum(len(t) for t in texts)
        at = s0
        for t in texts:
            end = at + (s1 - s0) * len(t) / total
            out.append(Word(t, round(at, 3), round(end, 3), k))
            at = end
    return out


def windows(segments: Sequence[dict], max_s: float = WINDOW_S
            ) -> list[tuple[int, int]]:
    """Segment index ranges [lo, hi), each spanning at most `max_s`
    (a single longer segment is a window of its own), cut only between
    segments so a window never splits a sentence."""
    out: list[tuple[int, int]] = []
    lo = 0
    for i in range(1, len(segments)):
        if float(segments[i]["end"]) - float(segments[lo]["start"]) > max_s:
            out.append((lo, i))
            lo = i
    if segments:
        out.append((lo, len(segments)))
    return out


def map_window(words: Sequence[Word], items: Sequence[Item]
               ) -> list[tuple[float, float] | None]:
    """The aligner's items as (start, end) per word, None where a word got
    none. In order first: a word takes as many consecutive items as spell
    it (one for a spaced word, one per character for unspaced script);
    when the order breaks (the aligner merged or split a token), LCS over
    the normalised texts places what it can without shifting the rest.
    A word with nothing the aligner keeps (punctuation) is None."""
    keys = [norm(w.text) for w in words]
    got = [norm(t) for t, _, _ in items]
    out: list[tuple[float, float] | None] = [None] * len(words)
    j = 0
    for i, key in enumerate(keys):
        if not key:
            continue
        spelt, k = "", j
        while k < len(items) and len(spelt) < len(key):
            spelt += got[k]
            k += 1
        if spelt != key:
            return _map_lcs(keys, got, items)
        out[i] = (float(items[j][1]), float(items[k - 1][2]))
        j = k
    return out


def _map_lcs(keys: list[str], got: list[str], items: Sequence[Item]
             ) -> list[tuple[float, float] | None]:
    out: list[tuple[float, float] | None] = [None] * len(keys)
    for i, j, n in SequenceMatcher(a=keys, b=got,
                                   autojunk=False).get_matching_blocks():
        for k in range(n):
            if keys[i + k]:
                out[i + k] = (float(items[j + k][1]), float(items[j + k][2]))
    return out


def align(samples: np.ndarray, rate: int, segments: Sequence[dict],
          aligner: Aligner, language: str | None) -> Aligned:
    """The transcript's words with aligned times where the aligner held,
    repaired; the rest keep their place in their segment and are listed
    untimed. Never raises for an aligner failure: that window is reported
    with its reason."""
    words = words_of(segments)
    result = Aligned(words)
    name = language_name(language)
    duration = len(samples) / rate
    by_seg = _word_ranges(words, len(segments))
    for lo, hi in windows(segments):
        first, last = by_seg[lo][0], by_seg[hi - 1][1]
        win = Window(lo, hi, first, last)
        result.windows.append(win)
        if first == last:
            continue
        if name is None:
            win.why = f"the aligner does not know language {language!r}"
            continue
        t0 = max(0.0, float(segments[lo]["start"]) - WINDOW_PAD_S)
        t1 = min(duration, float(segments[hi - 1]["end"]) + WINDOW_PAD_S)
        chunk = words[first:last]
        try:
            items = aligner(samples[int(t0 * rate):int(t1 * rate)],
                            " ".join(w.text for w in chunk), name)
        # one window's failure is reported on it; the others still align
        except Exception as e:
            logger.warning("aligning %.1f-%.1f s failed: %s", t0, t1, e)
            win.why = f"the aligner failed: {type(e).__name__}: {e}"
            continue
        mapped = map_window(chunk, [(t, s + t0, e + t0) for t, s, e in items])
        countable = sum(1 for w in chunk if norm(w.text))
        win.matched = sum(1 for m in mapped if m is not None)
        if win.matched < max(1, int(countable * MIN_COVERAGE)):
            win.why = (f"alignment too weak: {win.matched} of {countable} "
                       "words matched")
            continue
        for w, m in zip(chunk, mapped):
            if m is not None:
                w.start, w.end, w.timed = round(m[0], 3), round(m[1], 3), True
    repair(words)
    return result


def _word_ranges(words: Sequence[Word], n: int) -> list[tuple[int, int]]:
    """[first, last) word index of each of `n` segments (empty ranges for
    a segment with no words sit where its words would)."""
    out, i = [], 0
    for k in range(n):
        first = i
        while i < len(words) and words[i].segment == k:
            i += 1
        out.append((first, i))
    return out


def repair(words: list[Word]) -> None:
    """Scout's repairs, in Scout's order: re-anchor glued function words
    (before the sanitiser, which cleans up after the move), place the
    untimed words in the gaps the timed ones leave, sanitise, then judge
    plausibility (after the sanitiser, which may legitimately stretch a
    word to the next onset)."""
    reanchor_glued([w for w in words if w.timed])
    place_untimed(words)
    sanitize(words)
    clamp_implausible(words)


def reanchor_glued(words: list[Word]) -> int:
    """Move each short function word that sits GLUE_MIN_GAP_S or more from
    both neighbours to just before its next one, keeping its duration;
    it is then a placement, not a measurement, so it is untimed. Returns
    the number moved."""
    moved = 0
    for i in range(1, len(words) - 1):
        w, prev, nxt = words[i], words[i - 1], words[i + 1]
        if norm(w.text) not in GLUE_FUNCTION_WORDS \
                or w.end - w.start > GLUE_MAX_WORD_S:
            continue
        if w.start - prev.end < GLUE_MIN_GAP_S \
                or nxt.start - w.end < GLUE_MIN_GAP_S:
            continue
        end = round(nxt.start - GLUE_REANCHOR_GAP_S, 3)
        start = max(round(end - max(MIN_WORD_S, w.end - w.start), 3),
                    round(prev.end + MIN_GAP_S, 3))
        if start >= end:
            continue
        w.start, w.end, w.timed = start, end, False
        moved += 1
    return moved


def place_untimed(words: list[Word]) -> None:
    """Spread each run of untimed words between the timed words either
    side of it, when its segment's place for it (words_of) falls outside
    that gap: a window that held keeps its words in order around the
    ones it timed. A run with no timed neighbour keeps its place."""
    i = 0
    while i < len(words):
        if words[i].timed:
            i += 1
            continue
        j = i
        while j < len(words) and not words[j].timed:
            j += 1
        lo = words[i - 1].end if i > 0 else None
        hi = words[j].start if j < len(words) else None
        if lo is not None and hi is not None and (
                words[i].start < lo or words[j - 1].end > hi):
            step = max(hi - lo, 0.0) / (j - i)
            for k in range(i, j):
                words[k].start = round(lo + step * (k - i), 3)
                words[k].end = round(lo + step * (k - i + 1), 3)
        i = j


def sanitize(words: list[Word]) -> int:
    """Onsets strictly increasing (MIN_GAP_S), every word at least
    MIN_WORD_S long unless the next onset is nearer, none overlapping the
    next. Returns the number of times changed."""
    fixed = 0
    for prev, w in pairwise(words):
        if w.start <= prev.start:
            w.start = round(prev.start + MIN_GAP_S, 3)
            fixed += 1
    for i, w in enumerate(words):
        want = max(w.end, w.start + MIN_WORD_S)
        if i + 1 < len(words):
            want = min(want, words[i + 1].start)
        want = round(max(want, w.start + MIN_GAP_S), 3)
        if abs(want - w.end) > 1e-9:
            w.end = want
            fixed += 1
    return fixed


def clamp_implausible(words: list[Word]) -> int:
    """End each word no later than max_plausible_s after its start; a
    clamped word's onset is a guess too, so it is untimed. Returns the
    number clamped."""
    clamped = 0
    for w in words:
        ceiling = max_plausible_s(w.text)
        if w.end - w.start > ceiling:
            w.end = round(w.start + ceiling, 3)
            w.timed = False
            clamped += 1
    return clamped
