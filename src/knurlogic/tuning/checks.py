"""Every refusal of a setting, used by every surface (the page, `serve`,
the MCP, a cluster job), so a value is refused the same way everywhere:
one knob's value (check_knob), a request's knobs (clean_sets), a set of
values on one artifact (refuse_sets), and a whole launch before a process
starts (settings_refusal, launch_refusal, launch_fit, and launch_of: the
settings that launch runs with).
"""

from __future__ import annotations

from knurlogic.tuning import context_window, groups, knobs, numerics, presets


def check_knob(name: str, value, window: int = 0):
    """None when `value` is one `name` may take, else the sentence saying
    why not. `window`: the model's (model_window), which caps the context
    length. Enumerated knobs are checked against their values; numeric ones
    for type and range; anything else is the runtime's own business."""
    s = str(value if value is not None else "").strip()
    if name in knobs.KNOB_BOUNDS:
        cast, lo, hi, unit = knobs.KNOB_BOUNDS[name]
        try:
            v = cast(s)
        except ValueError:
            return (f"{knobs.knob_title(name)}: {s!r} isn't a "
                    f"{'whole number' if cast is int else 'number'}")
        if name == "KNURLOGIC_CONTEXT_LENGTH" and window:
            hi = window
        if v < lo or (hi is not None and v > hi):
            where = (f"this model's maximum is {hi:,} tokens" if
                     name == "KNURLOGIC_CONTEXT_LENGTH" and window else
                     f"between {lo:g} and {hi:g}{' ' + unit if unit else ''}"
                     if hi is not None else f"at least {lo:g}")
            return f"{knobs.knob_title(name)}: {s} isn't allowed; {where}"
        return None
    if name in groups.COMPACT_KNOBS:
        return groups.check_compact_knob(name, value)
    if name in groups.PROMPT_CACHE_KNOBS:
        return groups.check_prompt_cache_knob(name, value)
    if name in groups.THERMAL_KNOBS:
        return groups.check_thermal_knob(name, value)
    try:
        if name in ("KNURLOGIC_MTP", "KNURLOGIC_MTP_DYNAMIC",
                    "KNURLOGIC_VISION", "KNURLOGIC_GDN_COMPILE",
                    "KNURLOGIC_PROMPT_CACHE_REUSE"):
            if s.lower() not in ("", "on", "off", "1", "0", "true", "false",
                                 "yes", "no"):
                raise ValueError(f"{s!r} isn't on or off")
        elif name == "KNURLOGIC_KV_BITS":
            knobs.kv_bits_of(s)
        elif name == "KNURLOGIC_PRESET":
            presets.preset_of(s)
        elif name == presets.MTP_MODE and s not in presets.MTP_MODES:
            raise ValueError(f"{s!r} isn't {', '.join(presets.MTP_MODES)}")
        elif name == "KNURLOGIC_PER_CHIP_ROUNDING":
            knobs.per_chip_rounding_of(s)
        elif name == "KNURLOGIC_MTP_HEAD_TEMP":
            knobs.mtp_head_temp_of(s)
        elif name == "KNURLOGIC_LONG_CONTEXT":
            context_window.long_context_of(s)
        elif name == "KNURLOGIC_THINKING_DEFAULT":
            knobs.thinking_default_of(s)
    except ValueError as e:
        m = str(e)
        return m if m.startswith(knobs.knob_title(name) + ":") \
            else f"{knobs.knob_title(name)}: {m}"
    return None


# --- what a launch request may carry ----------------------------------------
# The page, a forwarded load and a cluster job all check a request against
# these; they are settings facts, so they live here.

#: request keys that would name a place on disk; refused outright, never
#: ignored, so a coordinator that sends one learns it is wrong
PATH_KEYS = ("path", "target", "artifact", "where", "dir", "directory")


def launch_knobs() -> frozenset:
    """The knob names a forwarded load may set: the ones knurlogic documents
    (KNOB_DOC) and their aliases. Nothing else is passed on:
    `--set` puts it in the child's environment."""
    return frozenset(knobs.KNOB_DOC) | frozenset(
        n for v in knobs.KNOB_ALIASES.values() for n in v) | frozenset(
        numerics.NUMERICS_FLAGS)


def clean_sets(sets) -> tuple:
    """(allowed {name: value}, [refused names]). Values are short plain
    tokens: digits, letters, '.', '-', '_'."""
    import re
    ok, bad = {}, []
    allowed = launch_knobs()
    for k, v in (sets.items() if isinstance(sets, dict) else ()):
        v = str(v)
        if k in allowed and len(v) <= 64 and re.fullmatch(r"[\w.\-]*", v):
            ok[k] = v
        else:
            bad.append(str(k)[:64])
    return ok, bad


def refuse_sets(artifact, sets: dict):
    """None when every {name: value} in `sets` is one it may take on this
    artifact (check_knob, the context length against the
    model's window), else the first refusal. Used by a live apply and by a
    launch, so neither takes a value the other would refuse."""
    lc = (sets or {}).get("KNURLOGIC_LONG_CONTEXT")
    try:
        why = context_window.long_context_refusal(
            getattr(artifact, "model_type", ""), lc)
    except ValueError as e:
        why = f"KNURLOGIC_LONG_CONTEXT: {e}"
    if why:
        return why
    w, _ = context_window.model_window(context_window.with_long_context(
        getattr(artifact, "raw_config", None) or {}, lc))
    for k, v in (sets or {}).items():
        why = check_knob(k, v, w)
        if why:
            return why
    return None


def settings_refusal(a, overrides) -> str | None:
    """The first value a launch would use that its own setting refuses,
    named in the page's words and where to fix it: this model's settings
    (Settings -> Models) or the saved knurlogic-wide ones (Settings ->
    Knurlogic). Nothing is dropped silently. Launch knobs in the
    environment are not read at all (ignored_env says so), so they are not
    checked here."""
    from knurlogic.tuning import preferences
    # past the native window is long context where the family has YaRN
    # (context_window.settle_context turns it on), so the ceiling is the YaRN one
    w = context_window.context_ceiling(getattr(a, "model_type", ""),
                                       getattr(a, "raw_config", None) or {})
    why = next((m for m in (check_knob(k, v, w) for k, v in
                            knobs.canonical_sets(
                                dict(overrides or {})).items())
                if m), None)
    if why:
        return f"{why} (Settings \u2192 Models)"
    why = next((m for _, m in preferences.invalid()), None)
    return f"{why} (Settings \u2192 Knurlogic)" if why else None


def launch_refusal(a, overrides, tune: str = "default") -> str | None:
    """None when `overrides` (a launch's --set values) and the preset `tune`
    can start `a`, else why not -- the deterministic refusals `run` makes
    before it loads a thing, in the same words, so a page or the MCP can
    refuse the launch BEFORE a process (or a ring of them) is started."""
    from knurlogic.tuning import preferences
    from knurlogic.tuning.resolve import kv_refusal, launch_settings
    # a context past the native window is settled (turned on / lowered)
    # before the values are checked, as run does
    sets, _ = context_window.settle_context(
        a.model_type, a.raw_config, knobs.canonical_sets(dict(overrides or {})))
    why = settings_refusal(a, sets)
    if why:
        return why
    sets = preferences.launch_sets(sets)
    why = refuse_sets(a, sets)
    if why:
        return why
    try:
        tune = presets.preset_of(sets.get("KNURLOGIC_PRESET"), tune)
        launch = launch_settings(a, tune, sets)
    except ValueError as e:
        return str(e)
    return (kv_refusal(a, launch.get("kv_bits"))
            or context_window.long_context_refusal(
                a.model_type, launch.get("long_context", "off"))
            or None)


def launch_of(a, overrides, tune: str = "default") -> dict:
    """The engine settings (knobs.engine_settings: kv_bits, long_context,
    mtp, vision, ...) a launch of `a` with `overrides` runs with: the
    context settled (settle_context), the saved preferences under them and
    the preset's defaults beneath; {} where a setting is refused."""
    from knurlogic.tuning import preferences
    from knurlogic.tuning.resolve import launch_settings
    try:
        sets, _ = context_window.settle_context(
            a.model_type, a.raw_config,
            knobs.canonical_sets(dict(overrides or {})))
        sets = preferences.launch_sets(sets)
        tune = presets.preset_of(sets.get("KNURLOGIC_PRESET"), tune)
        return launch_settings(a, tune, sets)
    except ValueError:
        return {}


def launch_fit(a, overrides, tune: str = "default", draft: bool = True,
               budget_bytes: int | None = None,
               launch: dict | None = None) -> dict:
    """`tuning.fit.single_fit_check` for a launch's settings against
    `budget_bytes` (default: the load budget): the same check `run` makes,
    so the MCP and the page can refuse before a process starts. `launch`:
    launch_of's answer when the caller already has it."""
    from knurlogic.machine.memory import wired
    from knurlogic.tuning.fit import single_fit_check
    if budget_bytes is None:
        budget_bytes = wired.load_budget()["bytes"]
    if launch is None:
        launch = launch_of(a, overrides, tune)
    if launch.get("mtp") is False:
        draft = False
    return single_fit_check(a, budget_bytes, draft, launch.get("kv_bits"),
                            launch.get("vision", True))


def ring_refusals(a, ring: dict, working_set_gib: float) -> list:
    """Why this rank of a split (`ring`: serve's --split, --rank, --world,
    --link and the rest) cannot join it, with the numbers; [] when it
    can."""
    from knurlogic.tuning.tensor_split import tensor_split_refusals
    why = []
    if ring.get("split") not in ("tensor", "pipeline"):
        why.append(f"--split {ring.get('split')!r}: this build splits "
                   f"'tensor' or 'pipeline'")
    if not 0 <= int(ring["rank"]) < int(ring["world"]):
        why.append(f"rank {ring['rank']} is outside a world of "
                   f"{ring['world']}")
    if working_set_gib <= 0:
        why.append("a ring needs --working-set-gib: every rank's memory "
                   "guard is stated, not detected")
    if not ring.get("prefill_chunk"):
        why.append("a ring needs --prefill-chunk: the prompt chunk is "
                   "ring-wide, never resolved per rank")
    if ring.get("link") == "ring" and not ring.get("hosts"):
        why.append("--link ring needs --hosts (one address:port per rank)")
    if ring.get("link") == "ring" and ring.get("hosts") and \
            len(ring["hosts"]) != int(ring["world"]):
        why.append(f"--hosts names {len(ring['hosts'])} ranks for a world "
                   f"of {ring['world']}")
    if ring.get("link") == "jaccl" and not (ring.get("ibv_devices")
                                            and ring.get("coordinator")):
        why.append("--link jaccl needs --ibv-devices and --coordinator")
    if ring.get("split") == "pipeline":
        from knurlogic.tuning.pipeline_split import pipeline_refusals
        why += pipeline_refusals(a.raw_config, int(ring["world"]))
        n = ring.get("layers") or []
        if n and len(n) != int(ring["world"]):
            why.append(f"--layers names {len(n)} ranks for a world of "
                       f"{ring['world']}")
    else:
        why += tensor_split_refusals(a.path, int(ring["world"]),
                                     a.raw_config)
    return why
