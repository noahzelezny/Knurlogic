"""Knurlogic-wide knob groups read per request rather than at launch:
server-side compaction (context_management/compaction.py), the prompt
cache on disk (engine/prompt_cache/disk) and the temperature limit
(engine/runtime/cooling). Each table is (default, values,
unit, what, why); each group has its own check.
"""

from __future__ import annotations

from knurlogic.tuning import knobs

# --- server-side context compaction (context_management/compaction.py) ----
# The operator's defaults for what a request's `context_management` leaves
# out, and whether the server compacts a request that asks for nothing.
# Read per request from the environment, so each applies live on a running
# server (POST /settings.json) and, set before a launch, from its start.
# Not measured: these are policy, ported from an earlier agent-loop
# compactor (keep_recent=6). There is no summary
# budget: a summary is only never longer than what it replaces.
COMPACT_KNOBS = {
    # name: (default, values, unit, what, why)
    "KNURLOGIC_COMPACT_AUTO": (
        "off", ["off", "on"], "",
        "compact a request that asks for nothing, once its prompt passes "
        "the trigger",
        "on keeps a client that never asks inside the window, at a cost: "
        "the request waits for a summary pass (one extra model call), and "
        "older turns survive only as that summary -- detail is lost. Off: "
        "only a harness that asks (context_management) is compacted; one "
        "that does not is refused past the window. The summary goes back "
        "in the response for the client to resend; nothing is kept here."),
    "KNURLOGIC_COMPACT_TRIGGER": (
        "0.8", ["0.5", "0.6", "0.7", "0.8", "0.9"], "of the window",
        "where compaction starts, as a share of the model's context window",
        "lower compacts earlier: shorter prompts, faster prefill and less "
        "KV memory, but more summary passes and detail lost sooner. Higher "
        "keeps more word for word, and runs closer to the window. Used by "
        "automatic compaction, and by a compact edit that names no trigger "
        "when the window is below the API's 150k default."),
    "KNURLOGIC_COMPACT_KEEP_TURNS": (
        "6", ["2", "4", "6", "8", "12", "16"], "messages",
        "the most recent messages kept word for word",
        "more keeps more recent work exact, at the cost of a longer "
        "compacted prompt (more prefill and KV memory). Fewer shrinks it "
        "further and leans harder on the summary, so more detail is lost. "
        "The kept tail never starts on a tool result (it is "
        "widened back to the call that asked for it); the first message "
        "and the goal turn are always kept."),
    "KNURLOGIC_COMPACT_TOOL_RESULTS": (
        "distill", ["distill", "clear"], "",
        "what becomes of a dropped tool result: a one-line finding, or "
        "nothing",
        "distill keeps what each dropped tool call established (a Grep for "
        "X -> 'X is defined at src/foo.py:120'), at the cost of more output "
        "from the same summary pass -- a slower compaction. clear is the "
        "cheapest, and the model loses what those calls found: it may run "
        "them again."),
}


def compact_settings(env: dict) -> dict:
    """The operator's compaction defaults from an environment, each
    falling back to its default when absent or unreadable:
    {auto, trigger, keep, distill}."""
    def get(name):
        v = str((env or {}).get(name, "") or "").strip()
        return v or COMPACT_KNOBS[name][0]

    def num(name, cast, lo, hi):
        try:
            v = cast(get(name))
        except ValueError:
            v = cast(COMPACT_KNOBS[name][0])
        return min(max(v, lo), hi)
    try:
        auto = knobs.on_off(get("KNURLOGIC_COMPACT_AUTO"), False)
    except ValueError:
        auto = False
    return {"auto": auto,
            "trigger": num("KNURLOGIC_COMPACT_TRIGGER", float, 0.05, 0.99),
            "keep": num("KNURLOGIC_COMPACT_KEEP_TURNS", int, 0, 1000),
            "distill": get("KNURLOGIC_COMPACT_TOOL_RESULTS") != "clear"}


def check_compact_knob(name: str, value):
    """None when `value` is one compaction knob `name` may take, else why
    not."""
    s = str(value if value is not None else "").strip()
    if name == "KNURLOGIC_COMPACT_AUTO":
        try:
            knobs.on_off(s)
            return None
        except ValueError as e:
            return f"{name}: {e}"
    if name == "KNURLOGIC_COMPACT_TOOL_RESULTS":
        return None if s in ("distill", "clear") else \
            f"{name}={s!r}: distill or clear"
    cast, lo, hi = {"KNURLOGIC_COMPACT_TRIGGER": (float, 0.05, 0.99),
                    "KNURLOGIC_COMPACT_KEEP_TURNS": (int, 0, 1000)}[name]
    try:
        v = cast(s)
    except ValueError:
        return f"{name}={s!r}: not a number"
    if not lo <= v <= hi:
        return f"{name}={s}: between {lo:g} and {hi:g}"
    return None


# --- the prompt cache on disk (engine/prompt_cache/disk) --------------------
# Knurlogic-wide, like compaction: one cache directory holds every model's
# saved prompt caches, so one budget and one TTL cover them all. Read at
# each save and load (tuning/preferences over the environment).
PROMPT_CACHE_KNOBS = {
    # name: (default, values, unit, what, why)
    "KNURLOGIC_PROMPT_CACHE_DISK": (
        "on", ["on", "off"], "",
        "let a client save prompt caches to disk (POST "
        "/v1/prompt-cache/save or /park) and read them back -- when a "
        "request continues one, or a client asks (/v1/prompt-cache/restore); "
        "nothing is saved unless a client asks, and loading a model "
        "restores none",
        "on lets a coordinator turn a reload's re-prefill into a disk read "
        "(a 110k-token session took ~13.5 min to prefill at 136 tok/s; an "
        "SSD reads its cache in seconds), at the cost of disk space up to "
        "the budget. Off refuses those saves and reads nothing."),
    "KNURLOGIC_PROMPT_CACHE_DISK_GB": (
        "", ["", "8", "16", "32", "64", "128"], "GiB",
        "the most disk the saved prompt caches may take, every model "
        "together; the least recently used go first",
        "more keeps more sessions (and longer ones) restorable; less keeps "
        "the disk free. Unset: 20% of the disk's free space plus what the "
        "cache holds, at most 64 GiB."),
    "KNURLOGIC_PROMPT_CACHE_TTL_H": (
        "24", ["1", "6", "24", "72", "168"], "hours",
        "how long a saved prompt cache nobody used is kept",
        "longer keeps a session restorable after a longer break, holding "
        "its disk meanwhile; shorter frees it sooner."),
    "KNURLOGIC_PROMPT_CACHE_CONVERT": (
        "down", ["down", "both", "off"], "",
        "convert a saved prompt cache of another KV width (KV bits) when "
        "the model reads it back: down turns 16-bit entries into "
        "the quantized width the model now runs, both also turns quantized "
        "entries back into 16-bit, off leaves them; the converted entry "
        "replaces the old one",
        "converting takes a fraction of a second per entry where re-reading "
        "the prompt takes minutes (a 300k-token session is ~30 min). 16 -> "
        "8 matches what an 8-bit model stores up to quantization noise; "
        "8 -> 16 carries the 8-bit error into a 16-bit run, so it is "
        "asked for separately."),
    "KNURLOGIC_PROMPT_CACHE_ANY_QUANT": (
        "on", ["on", "off"], "",
        "use a saved prompt cache of another quant of the same model (same "
        "architecture and tokenizer) when the model reads it back; the "
        "other quant's entry is read, never moved or deleted",
        "continuing from another quant's cache takes seconds where "
        "re-reading the prompt takes minutes; the next tokens differ from "
        "a re-read by about half of what the two quants differ anyway "
        "(measured: mean KL 0.015-0.042 on Qwen3.6-35B quants). Off: "
        "every quant reads only its own."),
}


def check_prompt_cache_knob(name: str, value):
    """None when `value` is one prompt-cache knob `name` may take, else
    why not."""
    s = str(value if value is not None else "").strip()
    if name == "KNURLOGIC_PROMPT_CACHE_DISK":
        try:
            knobs.on_off(s)
            return None
        except ValueError as e:
            return f"{name}: {e}"
    if name == "KNURLOGIC_PROMPT_CACHE_ANY_QUANT":
        try:
            knobs.on_off(s or "on")
            return None
        except ValueError as e:
            return f"{name}: {e}"
    if name == "KNURLOGIC_PROMPT_CACHE_CONVERT":
        if s.lower() in ("", "down", "both", "off"):
            return None
        return f"{name}={s!r}: down, both or off"
    if name == "KNURLOGIC_PROMPT_CACHE_DISK_GB" and not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return f"{name}={s!r}: not a number"
    if v < 0 or (name == "KNURLOGIC_PROMPT_CACHE_TTL_H" and v <= 0):
        return f"{name}={s}: must be more than 0"
    return None


# --- the temperature limit (engine/runtime/cooling) -------------------------
# Knurlogic-wide and set on every machine together (Settings -> Knurlogic ->
# Temperature), but each machine pauses on its own sensors: on a split the
# hot rank's pause holds the others in their next collective, so the whole
# ring waits. Read live (tuning/preferences over the environment).
THERMAL_KNOBS = {
    # name: (default, values, unit, what, why)
    "KNURLOGIC_TEMP_LIMIT_C": (
        "off", ["off", "75", "80", "85", "90", "95"], "°C",
        "pause generation between steps while this machine's hottest "
        "sensor is at or over this temperature, until it is 10 °C cooler "
        "(at most 2 minutes a pause)",
        "the OS throttles on its own near 90-100 °C on Apple Silicon; a "
        "limit under that keeps a long generation from holding the gear "
        "at its redline, at the cost of the pauses (each shows in the "
        "request's timing as cooling). Off (the default): no pause; the "
        "OS's own throttling is the only limit (Noah, 2026-10-25)."),
}


def temp_limit_c(env) -> float | None:
    """The limit in °C from `env`, or None when it is off or unset."""
    v = str(env.get("KNURLOGIC_TEMP_LIMIT_C") or "off").strip().lower()
    return None if v in ("", "off") else float(v)


def check_thermal_knob(name: str, value) -> str | None:
    """None when `value` is one the temperature limit may take, else why
    not."""
    s = str(value if value is not None else "").strip().lower()
    if s in ("", "off"):
        return None
    try:
        v = float(s)
    except ValueError:
        return f"{name}={s!r}: off or a temperature in °C"
    if not 40 <= v <= 110:
        return f"{name}={s}: between 40 and 110 °C"
    return None
