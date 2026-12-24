"""Will it fit: the memory arithmetic behind a launch.

KV bytes per token, the step margin and fit reserve a rank keeps free, the
room left for context, what vision and an MTP head cost, the single-Mac fit
check, the chunk widths the room allows (decode and prefill), and the
prompt cache's size (prompt_cache_policy, read once at serve).
Headroom is an input: a byte count from machine/, never measured here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from knurlogic.machine.artifact import Artifact, safetensors_header
from knurlogic.machine.units import GIB, gib
from knurlogic.tuning import context_window, measured, transients


def expert_transient_bytes_per_unit(artifact: Artifact):
    """(bytes per unit of decode chunk, why) -- from the ARTIFACT'S shape.

    The dense-expert transient is `chunk * out * in * 2`, and out/in are the
    model's: gate_up is [2 * moe_intermediate_size, hidden_size]. Both fields
    are already read off config.json; until now the resolver ignored them and
    used a constant frozen for one rung.

    That mattered more than it looks. The prefill spike is a FAMILY effect,
    not a box effect -- the same spike on M4 and M3, DeepSeek V4 far more
    dramatic than Qwen3.5 -- which is what this formula says it should be: H
    and M come from the config and the machine does not enter. A resolver
    keyed on the box alone cannot express that and will size the knob for the
    wrong model.
    """
    text = (artifact.raw_config or {}).get("text_config") or {}
    moe = text.get("moe") if isinstance(text, dict) else None
    if isinstance(moe, dict) and moe.get("expert_latent_dim"):
        # experts in a latent width, fc1 and fc2 decoded one at a time
        w, d = int(moe["expert_hidden_dim"]), int(moe["expert_latent_dim"])
        return w * d * 2, f"experts.fc1 [{w}, {d}] from this artifact"
    H, M = artifact.hidden_size, artifact.moe_intermediate_size
    if H and M:
        return 2 * M * H * 2, f"gate_up [2x{M}, {H}] from this artifact"
    w, x = measured.DECODE_CHUNK_ASSUMED_SHAPE
    return measured.DECODE_CHUNK_BYTES_PER_UNIT, (
        f"config declares no MoE expert shape, so the transient is sized "
        f"from the ASSUMED [{w}, {x}] -- the one rung the auto-sizer ran on")


def decode_chunk_for(headroom_bytes: int, known: bool = True,
                     bytes_per_unit: int | None = None) -> int:
    """Chunk width that keeps the largest dense-expert transient bounded.

    transient = chunk * out * in * 2 bytes, and on a box where the model
    nearly fills RAM this is what caps context length -- it grew 3.35 MB/token
    on the 397B where KV-cache theory predicted 0.059. Smaller is also faster
    (128 -> 32 is 1.37x), so there is no speed/memory tradeoff to negotiate
    below the default; it is capped at the default rather than raised.
    """
    if not known:
        return measured.DECODE_CHUNK_DEFAULT      # no budget given: leave the default
    if headroom_bytes <= 0:
        return measured.DECODE_CHUNK_MIN          # does not fit: tightest, not default
    per = ((bytes_per_unit or measured.DECODE_CHUNK_BYTES_PER_UNIT)
           * measured.DECODE_CHUNK_HEADROOM_DIVISOR)
    return max(measured.DECODE_CHUNK_MIN,
               min(measured.DECODE_CHUNK_DEFAULT, int(headroom_bytes / per)))


def prefill_chunk_by_room(artifact: Artifact, headroom, working_set_bytes: int,
                          cache_bytes: int, kv_bits, family: int,
                          family_why: str) -> tuple:
    """(width, one-line why) for the prompt chunk, read from the room.

    The widest ladder width, capped at the family's measured best, whose
    predicted step transient fits in the memory reserved for transients
    (the step margin / first-request reserve, capped by `headroom`); else
    step down, floor 512. `headroom` is
    what the load budget -- the room actually free at launch -- leaves
    above what this box holds; None means the budget is unknown."""
    floor = measured.PREFILL_CHUNK_DEFAULT
    if family <= floor:
        return floor, f"prompt chunk {floor}: {family_why}"
    if headroom is None:
        return floor, (f"prompt chunk {floor}: the room free at launch is "
                       f"not known, so none of the measured {family} is "
                       f"spent")
    cfg = artifact.raw_config or {}
    tc = cfg.get("text_config") or cfg
    per_tok, _ = kv_bytes_per_token(tc, kv_bits)
    kv = per_tok * measured.PREFILL_KV_ALLOWANCE_TOKENS
    hidden = artifact.hidden_size or measured.DECODE_CHUNK_ASSUMED_SHAPE[1]

    def transient(w):
        return w * hidden * measured.PREFILL_TRANSIENT_BYTES_PER_TOKEN_HIDDEN

    # The memory the launch RESERVES for transients: the step margin, or
    # the first request's transient and a quarter again when larger (the
    # same reserve the fit holds free, rank_margin). A chunk whose
    # predicted transient fits in it is already paid for; the room left
    # after weights, KV and cache is not what a transient is charged to.
    # It is never more than the headroom actually there.
    reserve = max(step_margin(working_set_bytes),
                  int(1.25 * max(measured.FIT_TRANSIENT_FLOOR,
                                 transient(measured.FIT_PREFILL_CHUNK))))
    allowed = min(reserve, max(int(headroom), 0))
    room = max(int(headroom) - step_margin(working_set_bytes) - kv
               - int(cache_bytes), 0)

    width = floor
    for w in measured.PREFILL_CHUNK_LADDER:
        if floor < w <= family and transient(w) <= allowed:
            width = w
    nxt = min((w for w in measured.PREFILL_CHUNK_LADDER if w > width), default=0)
    return width, (
        f"prompt chunk {width} (family best {family}): its step transient "
        f"~{gib(transient(width), 2)}"
        + (f" (next up, {nxt}: ~{transient(nxt) / GIB:.2f})"
           if width < family else "")
        + f" vs {gib(allowed, 2)} reserved for transients (step "
        f"margin / first-request reserve; {gib(room)} more room "
        f"after weights, {gib(kv)} KV and {cache_bytes / GIB:.1f} "
        f"GiB cache) -- the family best when its transient fits the "
        f"reserve, else the widest that does, floor {floor}")


def tower_bytes(artifact: Artifact) -> tuple:
    """(tower bytes, bytes of them OUTSIDE what bytes_on_disk counted,
    tensors) from the safetensors headers -- read, never guessed.
    bytes_on_disk sums the artifact directory's top-level *.safetensors;
    anything deeper would be extra."""

    root = artifact.path
    total = outside = count = 0
    try:
        files = sorted(root.rglob("*.safetensors"))
    except OSError:
        return 0, 0, 0
    for f in files:
        try:
            header = safetensors_header(f)
        except (OSError, ValueError):
            continue
        for k, v in header.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            if not k.startswith(measured.VISION_TOWER_PREFIXES):
                continue
            try:
                a, b = v.get("data_offsets", (0, 0))
                a, b = int(a), int(b)
            except (TypeError, ValueError):
                continue          # a malformed entry, not a crash
            total += b - a
            count += 1
            if f.parent != root:
                outside += b - a
    return total, outside, count


def kv_bytes_per_token(tc: dict, kv_bits=None) -> tuple:
    """(bytes, why): K and V for one token over the layers whose cache
    grows with context. Hybrid models (Qwen3.5's linear layers, gemma's
    sliding windows) are counted by their full-attention layers only.
    `kv_bits` (8/6/4, None = bf16): the attention K/V's stored precision
    (KNURLOGIC_KV_BITS); an MLA latent is stored at those bits too, its
    rope key and DSA indexer key stay bf16."""
    layers = int(tc.get("num_hidden_layers") or 0)
    types = tc.get("layer_types")
    interval = tc.get("full_attention_interval")
    ratios = tc.get("compress_ratios")
    if tc.get("model_type") == "deepseek_v4":
        # DeepSeek-V4: every layer keeps a fixed sliding window (bounded,
        # not per token); what grows is a compressed pool of one head_dim
        # row per `ratio` tokens on each layer with a ratio, plus, on the
        # ratio-4 layers, the indexer's pool of one index_head_dim row per
        # 4 tokens. All bf16 (DeepseekV4Cache; KV quantization refused).
        ratios = [int(r) for r in (ratios or [])][:layers]
        hd = int(tc.get("head_dim") or 0)
        ihd = int(tc.get("index_head_dim") or 0)
        el: float = measured.BF16_BYTES
        per = sum(hd / r + (ihd / r if r == 4 else 0)
                  for r in ratios if r > 0) * el
        n = sum(1 for r in ratios if r > 0)
        n4 = sum(1 for r in ratios if r == 4)
        return int(round(per)), (
            f"{n} compressed layers of {layers} ({n4} at 1/4 with the "
            f"indexer's {ihd}-dim pool, {n - n4} at 1/{max(ratios)}) x "
            f"{hd}-dim rows x bf16; the {tc.get('sliding_window')}-token "
            f"window is bounded")
    if isinstance(types, list) and tc.get("kv_lora_rank"):
        # MLA (GLM-5.3's deepseek_sparse_attention): a layer caches its
        # compressed latent and the DSA indexer's key, not K and V per
        # head -- counted as full attention it read 0 layers (GLM's are
        # not named full_attention), and as K,V per head it would be ~10x
        # head. The latent is stored once (K = V); the indexer's row is
        # its key, its pool gate scores (both index_head_dim) and a valid
        # flag, bf16 at every kv_bits (glm5_next language.py).
        mla = sum(1 for t in types if t != "linear_attention")
        latent = int(tc.get("kv_lora_rank") or 0)
        ihd = int(tc.get("index_head_dim") or 0)
        exact = (int(tc.get("qk_rope_head_dim") or 0)
                 + (2 * ihd + 1 if ihd else 0))
        el = measured.kv_bytes_per_element(kv_bits)
        per = int(round(mla * (latent * el + exact * measured.BF16_BYTES)))
        dt = "bf16" if kv_bits is None else f"{kv_bits}-bit"
        return per, (f"{mla} MLA layers of {len(types)} x ({latent} latent "
                     f"once x {dt} + {exact} rope, indexer key, gate and valid "
                     f"x bf16)")
    if isinstance(types, list) and types:
        full = sum(1 for t in types if t == "full_attention")
        how = f"{full} full-attention of {len(types)} layers"
    elif interval:
        full = layers // int(interval)
        how = f"{full} full-attention layers (every {interval}th of {layers})"
    else:
        full = layers
        how = f"{layers} layers"
    heads = int(tc.get("num_attention_heads") or 0)
    kv = int(tc.get("num_key_value_heads") or heads or 0)
    hd = int(tc.get("head_dim") or (
        int(tc.get("hidden_size") or 0) // heads if heads else 0))
    el = measured.kv_bytes_per_element(kv_bits)
    per = int(2 * full * kv * hd * el)
    dt = "bf16" if kv_bits is None else f"{kv_bits}-bit (+ group scales)"
    why = f"{how} x {kv} KV heads x {hd} dims x K,V x {dt}"
    dsa = tc.get("dsa")
    if isinstance(dsa, dict) and dsa.get("head_dim"):
        # Mistral 5's sparse MQA keeps its indexer's one key beside K
        ihd = int(dsa["head_dim"])
        per += int(full * ihd * measured.BF16_BYTES)
        why += f" + its indexer's {ihd}-dim key x bf16"
    return per, why


def step_margin(working_set_bytes: int) -> int:
    """The floor of the scheduler's step margin (engine/runtime/scheduler.py
    `_margin`): 5% of the working set, at least 4 GiB. Repeated here, not
    imported, because the scheduler lives on the mlx side of the line and
    this has to answer before anything loads."""
    return max(4 * GIB, int(working_set_bytes) // 20)


def fit_reserve(cfg: dict, kv_bits=None) -> dict:
    """What a rank must keep free beyond its weights, from the config
    alone: {"transient_bytes": the first request's transient at the
    smallest prompt chunk (max of the measured flat part and the hidden-
    size line, settings.FIT_*), "kv_bytes": the KV of
    FIT_MIN_CONTEXT_TOKENS tokens at `kv_bits`}. KV is charged whole to
    every rank, not by the layers it holds: a rank's share is not known
    until this is, and the overcharge is one minimum context."""
    cfg = cfg or {}
    tc = cfg.get("text_config") or cfg
    hidden = int(tc.get("hidden_size") or measured.DECODE_CHUNK_ASSUMED_SHAPE[1])
    transient = max(measured.FIT_TRANSIENT_FLOOR,
                    measured.FIT_PREFILL_CHUNK * hidden
                    * measured.PREFILL_TRANSIENT_BYTES_PER_TOKEN_HIDDEN)
    per, _ = kv_bytes_per_token(tc, kv_bits)
    return {"transient_bytes": int(transient),
            "kv_bytes": int(per * measured.FIT_MIN_CONTEXT_TOKENS)}


def rank_margin(working_set_bytes: int, reserve: dict | None = None) -> int:
    """What a rank of this working set keeps free beyond its weights: the
    scheduler's step margin (`step_margin`, or the first request's transient
    and a quarter again, as the scheduler's `_margin` takes the larger),
    plus the KV of a minimum context. `reserve` (fit_reserve) None = the
    step margin alone."""
    m = step_margin(working_set_bytes)
    if not reserve:
        return m
    return max(m, int(int(reserve.get("transient_bytes") or 0) * 1.25)) \
        + int(reserve.get("kv_bytes") or 0)


def rank_share_bytes(shape: dict, rank: int, layers: list | None = None) -> int:
    """What rank `rank` of a split holds, from the artifact's shape
    (tuning/placement.shape_of). Tensor (`layers` None): the equal per-rank
    share. Pipeline (`layers`: each rank's layer count, rank 0 holding the
    last run): its run of `layer_bytes` plus the replicated `other_bytes`.
    Rank 0 adds `leader_bytes` (the MTP head and the vision tower)."""
    lead = int(shape.get("leader_bytes") or 0) if rank == 0 else 0
    if layers is None:
        return int(shape["tensor_per_rank_bytes"]) + lead
    start = sum(layers[rank + 1:])
    return (sum(shape["layer_bytes"][start:start + layers[rank]])
            + int(shape.get("other_bytes") or 0) + lead)


def share_refusal(share_bytes: int, budget_bytes: int,
                  held: Sequence[tuple] = (), available_bytes: int = 0) -> str:
    """"" when a rank's share fits; else the arithmetic, as a clause that
    follows "its": "working set ... is ...".

    The room is `budget_bytes` (the working set under the allowance) less
    what `held` holds there now ([(what, pid, bytes)]), lowered to
    `available_bytes` (what macOS would hand over now) when it is known,
    less the step margin (`step_margin`, the fit line single_fit_check
    draws). `held` comes off the working set only: memory available now
    already leaves out what those processes hold, and taking it off both
    refused an 11 GiB share on a Mac with 29 GiB free beside a 79 GiB
    rank."""
    floor = step_margin(budget_bytes)
    hold = sum(b for _, _, b in held)
    left = budget_bytes - hold
    room = min(left, available_bytes) if available_bytes else left
    if share_bytes <= room - floor:
        return ""
    avail = (f"; {gib(available_bytes)} is available now"
             if available_bytes and available_bytes < left else "")
    if not hold:
        return (f"working set (under its allowance) is {gib(budget_bytes)}"
                f"{avail}, which must leave the {gib(floor)} step margin: "
                f"more space required")
    return (f"working set (under its allowance) is {gib(budget_bytes)}, "
            f"{gib(hold)} of it held now by "
            + ", ".join(f"{w} (pid {p}, {gib(b)})" for w, p, b in held if b)
            + f"{avail}; the {gib(room)} left must also leave the "
              f"{gib(floor)} step margin. Unload that first")


def vision_off_tower(artifact: Artifact) -> int:
    """The tower bytes inside the artifact's size: what vision off takes
    out of the weights (the text load never reads them; `vision.bind`
    does). 0 for an artifact with no vision_config."""
    if vision_budget(artifact) is None:
        return 0
    tower, outside, _ = tower_bytes(artifact)
    return max(int(tower) - int(outside), 0)


def vision_freed_bytes(artifact: Artifact, kv_bits=None) -> int:
    """What KNURLOGIC_VISION=off frees on one machine: the tower, the image
    store's bound and the image KV allowance. 0 without a vision_config."""
    vb = vision_budget(artifact, kv_bits=kv_bits)
    if vb is None:
        return 0
    return int(vb["tower_bytes"] + vb["store_bytes"]
               + vb["kv_allowance_bytes"])


def mtp_head_bytes(artifact: Artifact) -> int:
    """The bytes of the drafting head that would load (engine/mtp
    find_head's choice; other sidecars beside it never load): what MTP off
    frees. 0 without one."""
    from knurlogic.engine.mtp import find_head
    head = find_head(artifact.path)
    return head.bytes_on_disk if head is not None else 0


def single_fit_check(artifact: Artifact, budget_bytes: int,
                     draft: bool = True, kv_bits=None,
                     vision: bool = True) -> dict:
    """How a single-machine load sits in `budget_bytes`:
    {"state": "fits" | "cannot", "why": str, "head_bytes"}.

    Counts what will really be bound: the artifact's weights, the MTP head
    only when drafting is on (its sidecar is inside the artifact's size,
    so it is taken OUT when off), and a vision rung's extra bytes. The fit
    line is the weights plus the minimum step margin (`step_margin`), not
    the fuller reserve a cluster rank plans its shares around (`rank_margin`
    of `fit_reserve`): for real models the two differ by ~0.1 GiB, too thin
    a band to be worth a third answer."""
    ws = int(budget_bytes or 0)
    out: dict = {"state": "fits", "why": "", "head_bytes": 0}
    if ws <= 0:
        return out
    head = mtp_head_bytes(artifact)
    vb = vision_budget(artifact, kv_bits=kv_bits)
    extra = int((vb or {}).get("extra_bytes") or 0)
    freed = vision_freed_bytes(artifact, kv_bits)
    base = int(artifact.bytes_on_disk) + extra
    need = base - (0 if draft else head) - (0 if vision else freed)
    floor = step_margin(ws)
    if need + floor <= ws:
        return out
    out["head_bytes"] = head if draft else 0
    out["vision_bytes"] = freed if vision else 0
    out["state"] = "cannot"
    out["why"] = (
        f"{artifact.path.name} needs {gib(need)} (weights"
        + (f" incl. the {gib(head)} MTP head" if draft and head
           else "")
        + (f", {gib(freed)} vision" if vision and freed else "")
        + f") plus {gib(floor)} step margin; the budget is "
        f"{gib(ws)}")
    # what turning parts off would free, smallest change first
    mtp_off = draft and head and need - head + floor <= ws
    vis_off = vision and freed and need - freed + floor <= ws
    both = (draft and head and vision and freed
            and need - head - freed + floor <= ws)
    if mtp_off and vis_off:
        out["why"] += ("; turn MTP off (Settings \u2192 Presets) or vision "
                       "off (VISION in Load model) to fit")
    elif mtp_off:
        out["why"] += "; turn MTP off (Settings \u2192 Presets) to fit"
    elif vis_off:
        out["why"] += ("; turn vision off (VISION in Load model, "
                       "KNURLOGIC_VISION=off) to fit")
    elif both:
        out["why"] += ("; turn MTP off (Settings \u2192 Presets) and vision "
                       "off (VISION in Load model) to fit")
    return out


def single_fit(artifact: Artifact, budget_bytes: int, draft: bool = True,
               kv_bits=None, vision: bool = True) -> str:
    """"" unless a single-machine load cannot fit at all (the weights and the
    minimum step margin), else why not: see `single_fit_check`."""
    c = single_fit_check(artifact, budget_bytes, draft, kv_bits, vision)
    return c["why"] if c["state"] == "cannot" else ""


def context_room(working_set_bytes: int, weights_bytes: int,
                 cfg: dict, kv_bits=None, lines: dict | None = None) -> dict:
    """What a model that fits leaves for its conversations: the working set
    (or allowance) less the weights less the step margin, and about how
    many tokens of context that is at the model's KV bytes per token --
    shared by every conversation at once, not each one's.

    Why it is said at all: GLM-5.3 2.7bpw "fits" a 128 GB M4 Max and
    leaves about 6 GiB, where four long agent conversations cannot run.
    A fit that leaves no room to talk is not much of a fit.
    `small` is under a fifth of the model's own window, or under 2 GiB.
    `lines`: the transients this model measured in earlier loads
    (tuning/transients); with a prefill line, the tokens are those whose
    KV plus one prefill step at the family's chunk fit in what is left."""
    cfg = cfg or {}
    tc = cfg.get("text_config") or cfg
    per, why = kv_bytes_per_token(tc, kv_bits)
    # the window this launch serves, past its trained length with YaRN where
    # the card documents it (context_window.model_window), not just the
    # trained one -- this is what a long conversation will reach.
    window = context_window.model_window(cfg)[0]
    ws = int(working_set_bytes or 0)
    margin = step_margin(ws)
    left = max(ws - int(weights_bytes) - margin, 0)
    tokens = left // per if per else 0
    prefill = (lines or {}).get("prefill")
    if tokens and prefill:
        tokens = _tokens_beside(left, per, prefill, _prefill_chunk(cfg, tc),
                                transients.saved_span(lines or {}))
    small = left < 2 * GIB or bool(per and window and tokens < window / 5)
    # the step margin is kept free like a rank's (rank_margin): weights that
    # fill the budget "fit" only until the first request swaps
    return {"fits": bool(ws) and int(weights_bytes) + margin <= ws,
            "working_set_bytes": ws, "weights_bytes": int(weights_bytes),
            "margin_bytes": margin, "left_bytes": left,
            "kv_bytes_per_token": per, "kv_why": why,
            "tokens": tokens, "window": window, "small": small,
            "text": room_text(left, tokens, per)}


def _prefill_chunk(cfg: dict, tc: dict) -> int:
    """The family's prefill chunk (measured.prefill_chunk_for)."""
    mt = tc.get("model_type") or cfg.get("model_type") or ""
    return measured.prefill_chunk_for(mt)[0]


def _tokens_beside(left: int, per: int, prefill: dict, chunk: int,
                   span: Callable[[int], int] | None = None) -> int:
    """The most tokens t with t x per + the prefill line at t (chunk
    `chunk`, the model's `span`) within `left`: the line rises with t, so a
    bisection."""
    lo, hi = 0, left // per
    while lo < hi:
        t = (lo + hi + 1) // 2
        need = t * per + transients.line(
            prefill, transients.prefill_x(t, chunk, span))
        lo, hi = (t, hi) if need <= left else (lo, t - 1)
    return lo


def room_for(weights_bytes: int, cfg: dict,
             working_set_bytes: int | None = None, kv_bits=None,
             path=None) -> dict:
    """`context_room` against THIS machine: its GPU working set under the
    knurlogic allowance. Not memory available now -- what other programs
    hold today comes and goes; the working set is what the scheduler's
    guard will count against for the life of the load. `path`: the model
    folder, whose saved transient lines (tuning/transients) are counted."""
    if working_set_bytes is None:
        from knurlogic.machine.memory import allowance, wired
        working_set_bytes = allowance.cap(wired.detected_working_set_bytes())
    lines = transients.for_model(path, kv_bits) if path else None
    return context_room(working_set_bytes, weights_bytes, cfg, kv_bits,
                        lines)


def kv_layer_weights(tc: dict) -> list:
    """Each layer's part of `kv_bytes_per_token`, as relative weights (0
    for a layer whose cache does not grow with context), by the same rules:
    a pipeline rank's KV per token is its layers' share of the whole."""
    layers = int(tc.get("num_hidden_layers") or 0)
    types = tc.get("layer_types")
    interval = tc.get("full_attention_interval")
    if tc.get("model_type") == "deepseek_v4":
        ihd = int(tc.get("index_head_dim") or 0)
        hd = int(tc.get("head_dim") or 0)
        rs = [int(r) for r in (tc.get("compress_ratios") or [])][:layers]
        rs += [0] * (layers - len(rs))
        return [(hd / r + (ihd / r if r == 4 else 0)) if r > 0 else 0.0
                for r in rs]
    if isinstance(types, list) and tc.get("kv_lora_rank"):
        return [0.0 if t == "linear_attention" else 1.0 for t in types]
    if isinstance(types, list) and types:
        return [1.0 if t == "full_attention" else 0.0 for t in types]
    if interval:
        k = int(interval)
        return [1.0 if (i + 1) % k == 0 else 0.0 for i in range(layers)]
    return [1.0] * layers


def split_room(ranks: list, cfg: dict, split: str, kv_bits=None) -> dict:
    """`context_room` for a model split across machines. `ranks`, rank 0
    first: [{"name", "budget_bytes" (what it may hold now), "holds_bytes"
    (its weights: layers or tensor share, plus what it holds besides),
    "bounds" ((start, end) layers, pipeline only)}].

    Every rank keeps its step margin; what is left on each holds KV for
    every token at its share of the KV per token (a pipeline rank: its
    layers' part, `kv_layer_weights`; tensor: 1/N of the heads). The
    context the cluster holds is the smallest any rank allows: the rank
    that fills first stops every conversation."""
    cfg = cfg or {}
    tc = cfg.get("text_config") or cfg
    per, why = kv_bytes_per_token(tc, kv_bits)
    window = int(tc.get("max_position_embeddings")
                 or cfg.get("max_position_embeddings") or 0)
    w = kv_layer_weights(tc)
    whole = sum(w) or 1.0
    n = len(ranks)
    rows, tokens = [], None
    for r in ranks:
        ws = int(r.get("budget_bytes") or 0)
        margin = step_margin(ws)
        held = int(r.get("holds_bytes") or 0)
        left = max(ws - held - margin, 0)
        if split == "pipeline" and r.get("bounds"):
            a, b = r["bounds"]
            share = sum(w[a:b]) / whole
        else:
            share = 1.0 / n if n else 1.0
        own = int(per * share)
        t = left // own if own else None
        if t is not None:
            tokens = t if tokens is None else min(tokens, t)
        rows.append({"name": r.get("name"), "budget_bytes": ws,
                     "holds_bytes": held, "margin_bytes": margin,
                     "left_bytes": left, "kv_bytes_per_token": own,
                     "tokens": t})
    tokens = tokens or 0
    left = sum(x["left_bytes"] for x in rows)
    fits = all(x["budget_bytes"] and x["holds_bytes"] + x["margin_bytes"]
               <= x["budget_bytes"] for x in rows)
    small = (min((x["left_bytes"] for x in rows), default=0) < 2 * GIB
             or bool(per and window and tokens < window / 5))
    text = room_text(left, tokens, per, where=f" across {n} machines")
    return {"fits": fits, "split": split, "ranks": rows,
            "left_bytes": left, "kv_bytes_per_token": per, "kv_why": why,
            "tokens": tokens, "window": window, "small": small,
            "text": text}


def room_text(left: int, tokens: int, per: int, where: str = "") -> str:
    """'leaves 6 GiB, about 400k tokens of context across all
    conversations' -- one sentence, shared by the page, doctor and
    split_room (`where`: " across 2 machines", after the bytes)."""
    t = (f"{tokens / 1e6:.1f}M" if tokens >= 1e6 else
         f"{tokens / 1e3:.0f}k" if tokens >= 1e3 else str(tokens))
    return (f"leaves {gib(left, 0)}{where}"
            + (f", about {t} tokens of context across all conversations"
               if per else " (its KV size per token is not known)"))


def vision_budget(artifact: Artifact, store_bytes: int | None = None,
                  kv_bits=None) -> dict | None:
    """What a vision rung holds besides its text weights, term by term,
    or None for an artifact with no vision tower (a `vision_config`, or
    DeepSeek-V4's flat `vision_n_layers` with its `vision.*` tensors).

    Stdlib only (no mlx, no family import): tuning/ must not import mlx,
    and this has to answer BEFORE a load. `extra_bytes` is what the
    resolver adds to what the box holds; each term has its note."""
    from knurlogic.engine.vision.registry import has_vision_config
    cfg = artifact.raw_config or {}
    if not has_vision_config(cfg, artifact.path):
        return None
    from knurlogic.engine.vision.store import DEFAULT_MAX_BYTES

    tower, outside, n = tower_bytes(artifact)
    live = store_bytes is not None
    store = int(store_bytes) if store_bytes is not None else DEFAULT_MAX_BYTES
    tc = cfg.get("text_config") or cfg
    per_tok, kv_why = kv_bytes_per_token(tc, kv_bits)
    toks = measured.VISION_KV_IMAGES * measured.VISION_KV_TOKENS_PER_IMAGE
    kv = per_tok * toks
    notes = [
        (f"vision tower: {gib(tower, 2)} in {n} tensors, read from "
         f"the safetensors headers; "
         + (f"{gib(outside, 2)} of it sits outside the files the "
            f"artifact size counts, so that much is added"
            if outside else "already inside the artifact's size, so "
                            "nothing is added for it")),
        (f"image store: {gib(store, 2)} reserved -- "
         + ("the live store's budget (its bound, or more while prompt-cache "
            "entries pin images in use)" if live else
            "the store's default bound (engine/vision/store.py "
            "DEFAULT_MAX_BYTES)")),
        (f"image KV allowance: {gib(kv, 2)} for "
         f"{measured.VISION_KV_IMAGES} images x {measured.VISION_KV_TOKENS_PER_IMAGE} "
         f"tokens ({kv_why}) -- an ALLOWANCE for the context images add, "
         f"not a measurement"),
    ]
    return {"tower_bytes": tower, "tower_outside_bytes": outside,
            "tower_tensors": n, "store_bytes": store,
            "store_is_live": live, "kv_allowance_bytes": kv,
            "kv_bytes_per_token": per_tok, "kv_tokens": toks,
            "extra_bytes": outside + store + kv, "notes": notes}


#: prompt-cache entries one conversation keeps: its system prompt, turns
#: and segment checkpoints (on a hybrid model each checkpoint is a whole
#: entry). A server-wide cap of 10 evicts four agents' entries on a
#: hybrid model: each agent needs its own
PROMPT_CACHE_PER_AGENT = 10
#: a ring counts at most this many concurrent agents (its decode
#: concurrency, which every rank has from the same argv)
PROMPT_CACHE_AGENTS_MAX = 8
#: one machine: the entry cap under the byte cap -- bytes decide
PROMPT_CACHE_ENTRIES_BYTE_SIZED = 256
#: one machine: the share of the headroom (working set less the model)
#: the prompt cache may hold; the memory guard takes it back before a
#: request's own KV would not fit
PROMPT_CACHE_HEADROOM_SHARE = 0.5


def prompt_cache_policy(serving: dict, world: int, working_set: int,
                        holds: int) -> tuple:
    """(size, bytes or None, why) of the prompt cache.

    One machine: sized by bytes -- PROMPT_CACHE_HEADROOM_SHARE of what the
    working set leaves beside the model -- with a generous entry cap, so
    it is memory, not a count, that evicts. A ring: count-based by design
    (every rank must evict the same entries; bytes are each rank's own),
    so the count is PROMPT_CACHE_PER_AGENT per concurrent agent. An
    explicit --prompt-cache-size / --prompt-cache-gib wins."""
    size = int(serving.get("prompt_cache_size") or 0)
    cap = serving.get("prompt_cache_bytes")
    dc = int(serving.get("decode_concurrency") or 32)
    agents = max(1, min(dc, PROMPT_CACHE_AGENTS_MAX))
    per = (f"{PROMPT_CACHE_PER_AGENT} per agent x {agents} concurrent "
           f"agents (decode concurrency {dc}, at most "
           f"{PROMPT_CACHE_AGENTS_MAX} counted)")
    if world > 1:
        if size:
            return size, None, (f"{size} entries (--prompt-cache-size); a "
                                f"ring's prompt cache is count-based")
        n = PROMPT_CACHE_PER_AGENT * agents
        return n, None, (f"{n} entries: {per}; a ring's prompt cache is "
                         f"count-based -- every rank evicts the same "
                         f"entries -- and the memory guard still takes "
                         f"entries back first")
    if cap:
        n = size or PROMPT_CACHE_ENTRIES_BYTE_SIZED
        return n, int(cap), (f"{gib(int(cap))} "
                             f"(--prompt-cache-gib), up to {n} entries")
    room = int(working_set or 0) - int(holds or 0)
    if room > 0:
        b = int(room * PROMPT_CACHE_HEADROOM_SHARE)
        n = size or PROMPT_CACHE_ENTRIES_BYTE_SIZED
        return n, b, (f"{gib(b)} ({PROMPT_CACHE_HEADROOM_SHARE:.0%}"
                      f" of the {gib(room)} the working set leaves "
                      f"beside the model), up to {n} entries: sized by "
                      f"memory, not a count")
    n = size or PROMPT_CACHE_PER_AGENT * agents
    return n, None, (f"{n} entries" + ("" if size else f": {per}")
                     + "; the working set is unknown, so not sized by bytes")
