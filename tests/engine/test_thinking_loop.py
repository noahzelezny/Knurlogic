"""engine/runtime/thinking_loop: a block of lines repeated three times back
to back inside the thinking forces the nudge; after halt_after nudges, the
think end. Nothing outside the thinking, and nothing short, trips it."""
import mlx.core as mx
import numpy as np
import pytest

from knurlogic.engine.runtime import thinking_loop as L

LINE = "I should check the value of x once more before going on.\n"
# id -> text: 0 "<think>", 1 "</think>", 2 LINE, 3 "ok\n", 4/5 the nudge
TEXT = ["<think>", "</think>", LINE, "ok\n", "Wait,", " anew.\n"]
V = len(TEXT)


class Tok:
    think_start_tokens = (0,)
    think_end_tokens = (1,)

    def decode(self, ids):
        return "".join(TEXT[i] for i in ids)

    def encode(self, text, add_special_tokens=True):
        return [4, 5]


def _forced(st, hist):
    row = np.array(st(mx.array(hist), mx.zeros((1, V))))[0]
    return int(np.argmax(row)) if np.isinf(row).sum() == V - 1 else None


def _run(st, hist, steps):
    """Decode `steps` tokens: a forced token is taken, else LINE again."""
    hist = list(hist)
    for _ in range(steps):
        f = _forced(st, hist)
        hist.append(2 if f is None else f)
    return hist


def _nudge(halt_after=2, reasoning=True, report=None):
    return L.LoopNudge(Tok(), reasoning=reasoning, nudge="Wait, anew.",
                       halt_after=halt_after, report=report)


def test_trailing_repeat_finds_the_smallest_period():
    a, b = "a line long enough to count as a block", "another one, also long"
    hit = L.trailing_repeat(["intro", a, b, a, b, a, b])
    assert hit == L.LoopHit(f"{a}\n{b}", 3, 2)


def test_short_or_too_few_repeats_do_not_trip():
    assert L.trailing_repeat(["ok"] * 20) is None
    assert L.trailing_repeat([LINE.strip()] * 2) is None


def test_the_monitor_trips_once_then_latches_until_reset():
    m = L.LoopMonitor()
    assert m.feed(LINE * 2) is None
    hit = m.feed(LINE)
    assert hit is not None and hit.repeats == 3
    assert m.feed("anything\n") is hit
    m.reset()
    assert m.hit is None and m.feed(LINE) is None


def test_a_long_block_trips_at_its_third_copy():
    """GLM-5.3-Flash looped on a 24-line, ~4200-character block; an 8000-
    character window never held three copies (Chuck PM step 597, 59 of
    them, no trip)."""
    block = "".join(f"step {i}: weigh the plan against the brief, line by "
                    f"line, and check every claim twice, then once more "
                    f"against what the reviewer said last time ({i})\n"
                    for i in range(24))
    assert 3 * len(block) > 8000            # the old window held two
    m = L.LoopMonitor()
    text = "a fresh opening thought\n" + block * 3 + "x"
    hit = None
    for i in range(0, len(text), 12):
        hit = m.feed(text[i:i + 12]) or hit
    assert hit is not None and hit.period_lines == 24 and hit.repeats == 3


def test_a_loop_of_any_period_trips_at_its_third_copy():
    """No window and no period cap: GLM-5.3-Flash looped on 113 lines,
    22953 characters, 69 copies over 5 hours, past a 64000-character
    window (Chuck PM step 656)."""
    block = "".join(f"line {i} of a long plan, restated word for word with "
                    f"every option weighed again from the top ({i})\n"
                    for i in range(150))
    assert block.count("\n") > 40         # past the old 40-line period cap
    m = L.LoopMonitor()
    text = "an opening thought\n" + block * 2 + block[:-200]
    for i in range(0, len(text), 50):
        assert m.feed(text[i:i + 50]) is None   # two copies and a part
    hit = m.feed(block[-200:] + "x")
    assert hit is not None and hit.period_lines == 150 and hit.repeats == 3


def test_a_loop_inside_one_line_that_never_ends_trips():
    """A reviewer's thinking ran 1.8M characters with no newline: a
    sentence repeated, then " already" ~100k times (Chuck request
    3396cd6a4ba7, 2026-12-18)."""
    sentence = ("Actually — hold on, that point was already settled earlier "
                "in this transcript; applying it directly here. ")
    for unit, copies in ((sentence, 3), (" already", 30)):
        m = L.LoopMonitor()
        # the line is rechecked every RECHECK_CHARS, so the stream runs a
        # little past the third copy, as a looping model does
        text = ("a first thought\nwhich then goes on: " + unit * copies
                + unit[:L.RECHECK_CHARS])
        hit = None
        for i in range(0, len(text), 7):
            hit = m.feed(text[i:i + 7]) or hit
        assert hit is not None and hit.period_lines == 0
        # the unit as found: the same cycle, from wherever it was entered
        assert len(hit.block) == len(unit) and hit.block in unit * 2


def test_a_long_line_with_no_repeat_does_not_trip():
    words = " ".join(f"w{i}" for i in range(3000))
    m = L.LoopMonitor()
    for i in range(0, len(words), 7):
        assert m.feed(words[i:i + 7]) is None
    assert L.char_repeat("ab" * 50) is None      # 100 characters: too short


def test_a_split_rank_trips_on_text_not_on_a_process_seeded_hash():
    m = L.LoopMonitor()
    m.feed("a line long enough to anchor a period and pass the minimum\n" * 3)
    assert m.hit is not None and isinstance(next(iter(m._seen)), str)


def test_a_loop_is_nudged_and_the_nudge_streams_as_thinking():
    rep = {}
    st = _nudge(report=rep)
    hist = _run(st, [], 5)
    # the prompt opened the thinking; three copies of LINE, then the
    # nudge's two tokens forced in order
    assert hist == [2, 2, 2, 4, 5]
    assert rep["nudges"] == 1 and not rep["halted"]
    assert rep["loops"] == [{"at_token": 3, "repeats": 3, "period_lines": 1}]


def test_after_halt_after_nudges_the_next_loop_ends_the_thinking():
    rep = {}
    st = _nudge(halt_after=1, report=rep)
    hist = _run(st, [], 9)
    assert hist[-1] == 1 and rep["halted"] and rep["nudges"] == 1
    # past the end, nothing is forced
    assert _forced(st, [*hist, 3]) is None


def test_halt_after_zero_ends_at_the_first_loop():
    rep = {}
    assert _run(_nudge(halt_after=0, report=rep), [], 4)[-1] == 1
    assert rep["halted"] and rep["nudges"] == 0


def test_repeats_in_the_answer_are_left_alone():
    st = _nudge(reasoning=False)
    assert _run(st, [], 6) == [2] * 6


@pytest.mark.parametrize("value, want", [
    (None, None), (False, None),
    (True, {"nudge": L.NUDGE, "halt_after": L.HALT_AFTER}),
    ({"nudge": "Hm.", "halt_after": 0}, {"nudge": "Hm.", "halt_after": 0}),
])
def test_config_reads_true_or_an_object(value, want):
    assert L.config(value) == want


@pytest.mark.parametrize("value", [
    "yes", {"nudge": ""}, {"halt_after": -1}, {"halt_after": True},
    {"threshold": 3},
])
def test_config_refuses_what_it_cannot_read(value):
    with pytest.raises(ValueError, match="reasoning_loop"):
        L.config(value)
