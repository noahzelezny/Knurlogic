"""engine/audio/align.py on synthetic words and a fake aligner: windows
cut on segment boundaries, the map by order then LCS, the coverage guard,
and Scout's repairs on the cases that set their constants (zero-length
words, the glued 'to', the 3.7 s 'a')."""

from itertools import pairwise

import numpy as np
import pytest

from knurlogic.engine.audio import align as A

RATE = 16000


def _seg(start, end, text):
    return {"start": start, "end": end, "text": text}


def _w(text, start, end, timed=True):
    return A.Word(text, start, end, segment=0, timed=timed)


# --- windows ---------------------------------------------------------------

def test_windows_cut_between_segments_at_most_the_window_long():
    segs = [_seg(t, t + 25, "x") for t in range(0, 300, 25)]   # 12 x 25 s
    got = A.windows(segs, max_s=120)
    assert got == [(0, 4), (4, 8), (8, 12)]
    for lo, hi in got:
        assert segs[hi - 1]["end"] - segs[lo]["start"] <= 120


def test_a_segment_longer_than_the_window_is_its_own():
    segs = [_seg(0, 10, "a"), _seg(10, 200, "b"), _seg(200, 210, "c")]
    assert A.windows(segs, max_s=120) == [(0, 1), (1, 2), (2, 3)]


def test_no_segments_no_windows():
    assert A.windows([]) == []


# --- words of segments -----------------------------------------------------

def test_words_spread_over_their_segment_untimed():
    ws = A.words_of([_seg(1.0, 3.0, " ab cd"), _seg(3.0, 3.0, " ")])
    assert [(w.text, w.start, w.end, w.timed) for w in ws] == [
        ("ab", 1.0, 2.0, False), ("cd", 2.0, 3.0, False)]


# --- the map ---------------------------------------------------------------

def test_one_item_per_word_maps_in_order():
    words = [_w("Hello,", 0, 0), _w("world.", 0, 0)]
    assert A.map_window(words, [("Hello", 0.1, 0.4), ("world", 0.5, 0.9)]) \
        == [(0.1, 0.4), (0.5, 0.9)]


def test_a_word_in_unspaced_script_takes_its_characters_items():
    words = [_w("日本語", 0, 0), _w("ok", 0, 0)]
    items = [("日", 0.0, 0.1), ("本", 0.1, 0.2), ("語", 0.2, 0.3),
             ("ok", 0.4, 0.6)]
    assert A.map_window(words, items) == [(0.0, 0.3), (0.4, 0.6)]


def test_punctuation_alone_gets_no_item():
    words = [_w("so", 0, 0), _w("--", 0, 0), _w("yes", 0, 0)]
    assert A.map_window(words, [("so", 0, 1), ("yes", 2, 3)]) == [
        (0.0, 1.0), None, (2.0, 3.0)]


def test_a_broken_order_falls_back_to_lcs_without_shifting_the_rest():
    words = [_w(t, 0, 0) for t in ("the", "quick", "brown", "fox")]
    items = [("the", 0, 1), ("kwik", 1, 2), ("brown", 2, 3), ("fox", 3, 4)]
    assert A.map_window(words, items) == [
        (0.0, 1.0), None, (2.0, 3.0), (3.0, 4.0)]


def test_words_match_in_any_script():
    assert A.norm("Привет,") == "привет" and A.norm("don't!") == "don't"


# --- the whole pass with a fake aligner ------------------------------------

def _even(window, text, language):
    """An aligner that times each word 0.2 s apart from the window start."""
    return [(t, 0.25 + 0.2 * i, 0.25 + 0.2 * i + 0.15)
            for i, t in enumerate(text.split())]


def test_align_times_every_word_and_offsets_by_the_window():
    segs = [_seg(10.0, 11.0, " one two"), _seg(11.0, 12.0, " three")]
    got = A.align(np.zeros(20 * RATE, np.float32), RATE, segs, _even, "en")
    assert [(w.text, w.start) for w in got.words] == [
        ("one", 10.0), ("two", 10.2), ("three", 10.4)]
    assert got.untimed == []
    (win,) = got.windows
    assert win.aligned and win.matched == 3
    assert win.to_json(segs) == {"start": 10.0, "end": 12.0, "words": 3,
                                 "matched": 3, "aligned": True}


def test_the_window_handed_to_the_aligner_is_padded():
    seen = []

    def spy(window, text, language):
        seen.append((len(window) / RATE, text, language))
        return _even(window, text, language)
    A.align(np.zeros(20 * RATE, np.float32), RATE,
            [_seg(10.0, 11.0, " hi there")], spy, "de")
    assert seen == [(pytest.approx(1.5), "hi there", "German")]


def test_weak_coverage_keeps_the_segment_and_reports_the_words_untimed():
    segs = [_seg(0.0, 2.0, " alpha beta gamma delta")]

    def poor(window, text, language):
        return [("alpha", 0.3, 0.5)]                      # 1 of 4 < half
    got = A.align(np.zeros(3 * RATE, np.float32), RATE, segs, poor, "en")
    assert got.untimed == [0, 1, 2, 3]
    assert got.windows[0].why.startswith("alignment too weak: 1 of 4")
    assert got.words[0].start == 0.0 and got.words[-1].end == 2.0


def test_an_unknown_language_is_untimed_with_its_reason():
    got = A.align(np.zeros(RATE, np.float32), RATE, [_seg(0, 1, " hej")],
                  _even, "sv")
    assert got.untimed == [0]
    assert "language 'sv'" in got.windows[0].why


def test_an_aligner_that_fails_fails_only_its_window():
    segs = [_seg(0, 100, " a b"), _seg(100, 200, " c d")]
    calls = []

    def flaky(window, text, language):
        calls.append(text)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return _even(window, text, language)
    got = A.align(np.zeros(201 * RATE, np.float32), RATE, segs, flaky, "en")
    assert got.windows[0].why == "the aligner failed: RuntimeError: boom"
    assert got.windows[1].aligned
    assert got.untimed == [0, 1]


def test_unmatched_words_are_placed_between_their_timed_neighbours():
    segs = [_seg(0.0, 10.0, " one two three")]

    def skips(window, text, language):
        return [("one", 1.0, 1.2), ("three", 1.6, 1.8)]
    got = A.align(np.zeros(11 * RATE, np.float32), RATE, segs, skips, "en")
    one, two, three = got.words
    assert one.end <= two.start < two.end <= three.start
    assert got.untimed == [1]


# --- the repairs, on Scout's cases -----------------------------------------

def test_zero_length_words_get_the_floor_and_increasing_onsets():
    """~3 % of words come back start == end; two shared an onset."""
    ws = [_w("I", 5.0, 5.0), _w("to", 5.0, 5.0), _w("go", 5.3, 5.6)]
    A.sanitize(ws)
    assert [(w.start, w.end) for w in ws] == [
        (5.0, 5.01), (5.01, 5.05), (5.3, 5.6)]


def test_the_next_onset_wins_over_the_duration_floor():
    ws = [_w("a", 1.0, 1.0), _w("b", 1.02, 1.5)]
    A.sanitize(ws)
    assert ws[0].end == 1.02


def test_the_glued_to_is_reanchored_before_its_phrase_and_untimed():
    """Scout, 2026-08-15: 'to' 104.16-104.32, then 6.48 s before 'be'."""
    ws = [_w("want", 100.0, 100.4), _w("to", 104.16, 104.32),
          _w("be", 110.80, 110.88), _w("kind.", 110.88, 111.12)]
    assert A.reanchor_glued(ws) == 1
    to = ws[1]
    assert (to.start, to.end) == (110.59, 110.75) and not to.timed


def test_a_content_word_or_a_long_one_is_not_reanchored():
    ws = [_w("x", 0, 0.4), _w("cat", 4, 4.1), _w("y", 9, 9.4)]
    assert A.reanchor_glued(ws) == 0
    ws = [_w("x", 0, 0.4), _w("to", 4, 4.5), _w("y", 9, 9.4)]
    assert A.reanchor_glued(ws) == 0


def test_the_three_point_seven_second_a_is_clamped_and_untimed():
    """Scout, 2026-08-30: "Here's" and "a" 3.71 s each over an 18 s hole."""
    ws = [_w("Here's", 96.43, 100.14), _w("a", 103.86, 107.57),
          _w("particularly", 108.0, 109.5)]
    assert A.clamp_implausible(ws) == 2
    assert ws[1].end == pytest.approx(103.86 + 1.0)
    assert ws[0].end == pytest.approx(96.43 + 0.35 + 0.45 * 2)
    assert [w.timed for w in ws] == [False, False, True]


def test_the_ceiling_never_fires_on_ordinary_speech():
    assert A.max_plausible_s("a") == 1.0
    assert A.max_plausible_s("particularly") == pytest.approx(0.35 + 0.45 * 5)


def test_repair_runs_reanchor_before_sanitize_before_plausibility():
    ws = [_w("want", 100.0, 100.4), _w("to", 104.16, 104.32),
          _w("be", 110.80, 110.88), _w("a", 110.88, 115.0)]
    A.repair(ws)
    assert all(a.start < b.start for a, b in pairwise(ws))
    assert all(a.end <= b.start for a, b in pairwise(ws))
    assert [w.timed for w in ws] == [True, False, True, False]
