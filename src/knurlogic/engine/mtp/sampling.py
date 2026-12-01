"""Sampling for speculative decoding: the same distribution mlx-lm would
sample from, plus exact rejection sampling with residual correction.

The samplers are mlx-lm's (`mlx_lm.sample_utils`, Apache-2.0), not
reimplemented: mlx-lm's sampler, which returns a token, is adapted into one
that also returns the normalized distribution it sampled from. Filter order
matches `make_sampler` (filters on unscaled logprobs, temperature at the
categorical draw).

Correction (Leviathan et al. 2023; Chen et al. 2023): given a draft x ~ q
and the target p, accept x with probability min(1, p(x)/q(x)); otherwise
draw from the normalized residual max(p - q, 0). The result is distributed
exactly as p for ANY q, so a bad draft costs speed, never quality;
`argmax(p) == x` is the zero-temperature limit.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm.sample_utils import (
    apply_min_p,
    apply_top_k,
    apply_top_p,
    apply_xtc,
    make_logits_processors,
)

__all__ = ["Distribution", "Keys", "make_distribution", "top_p_within_k",
           "make_logits_processors", "rejection_correct", "acceptance_profile"]


class Keys:
    """A seeded request's randomness, addressed by TOKEN POSITION.

    The token at position n is drawn with key(seed, n) -- Gumbel-max, which
    is what `mx.random.categorical` does with a key -- so it is the same
    token whatever shares the batch, whichever thread samples, and whether
    that step drafted or not. A sequential stream could not promise that:
    a drafting step consumes more draws per token than a plain one, and the
    engine switches between them with the batch's width.

    Drafting a seeded row uses the same key for the draft and the target,
    and accepts iff they agree. The emitted token is argmax(log p_n + g_n)
    with g_n fresh Gumbel noise per position -- exactly p_n-distributed --
    and the shared noise is what makes a good draft agree.

    Two limits. XTC draws its own coin from the global stream, so a seeded
    request with xtc_probability > 0 is not reproducible. And the key fixes
    the noise, not the logits: a batched forward is not bit-identical to a
    one-row forward on every kernel (GLM 2.7: up to 0.3 in logprob), so
    under concurrent load a near-tie can go the other way."""

    def __init__(self, seed: int, pins: bool = True):
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        #: a seed the client asked for: its row must reproduce, so the
        #: drafting regime and verify width stay fixed (batch_loop,
        #: block_loop). A ring's own seed (ring.assign_seed: every rank
        #: draws alike) promises nothing to anyone and pins nothing.
        self.pins = bool(pins)

    def at(self, position: int) -> mx.array:
        # splitmix64 of (seed, position): neighbouring positions and seeds
        # get unrelated keys
        z = (self.seed + 0x9E3779B97F4A7C15 * (int(position) + 1)) \
            & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return mx.random.key(z ^ (z >> 31))


@dataclass(frozen=True)
class Distribution:
    """One step's distribution over the vocabulary.

    `probs` is normalized and is what verification compares. `logits` is the
    temperature-scaled, filter-masked array the draw comes from, kept so the
    draw is bit-for-bit mlx-lm's."""
    probs: mx.array          # [B, V], sums to 1
    logits: mx.array         # [B, V], scaled + masked

    def sample(self, key: mx.array | None = None) -> mx.array:
        return mx.random.categorical(self.logits, key=key)

    def argmax(self) -> mx.array:
        return mx.argmax(self.logits, axis=-1)


def make_distribution(
    temp: float = 0.0,
    top_p: float = 0.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    top_k: int = 0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.0,
    xtc_special_tokens: list[int] | None = None,
) -> Callable[[mx.array], Distribution] | None:
    """logits [B, V] -> Distribution, or None for greedy (temp == 0).

    None is not a fallback: at temp 0 the target is a point mass, rejection
    sampling degenerates to "accept iff the draft equals the argmax", and the
    loop takes that cheaper branch. Building a one-hot vector to rediscover
    the same rule would only add a softmax per token."""
    if temp == 0:
        return None

    methods = []
    # top_p then top_k alone: cut the nucleus within the k candidates
    # instead of sorting the whole vocabulary (top_p_within_k)
    fused = (0 < top_p < 1.0 and top_k > 0 and min_p == 0.0
             and xtc_probability <= 0.0)
    if fused:
        methods.append(lambda x: top_p_within_k(x, top_p, top_k))
    elif 0 < top_p < 1.0:
        methods.append(lambda x: apply_top_p(x, top_p))
    if min_p != 0.0:
        methods.append(lambda x: apply_min_p(x, min_p, min_tokens_to_keep))
    if xtc_probability > 0.0:
        methods.append(lambda x: apply_xtc(x, xtc_probability, xtc_threshold,
                                           xtc_special_tokens or []))
    if top_k > 0 and not fused:
        methods.append(lambda x: apply_top_k(x, top_k))

    inv_temp = 1.0 / temp

    def distribution(logits: mx.array) -> Distribution:
        lp = logits.astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        for method in methods:
            lp = method(lp)
        scaled = lp * inv_temp
        return Distribution(probs=mx.softmax(scaled, axis=-1), logits=scaled)

    return distribution


def top_p_within_k(logprobs: mx.array, top_p: float, top_k: int) -> mx.array:
    """`apply_top_k(apply_top_p(logprobs, top_p), top_k)` without sorting
    the vocabulary: the nucleus is a prefix of the descending order, so
    only the k candidates need sorting.

    The candidates are `apply_top_k`'s own (`argpartition(-x, k-1)[:k]`,
    which breaks a tie at the k-th place by index, so masking smaller
    values -- what `apply_top_p` does first -- never changes them). The
    nucleus cut is `apply_top_p`'s: drop a candidate when it is below the
    first one whose mass strictly above it reaches top_p of the total; a
    value equal to that one is kept (the threshold is a value, so ties at
    the cut stay in). The total is the full vocabulary's, by logsumexp."""
    v = logprobs.shape[-1]
    if not 0 < top_k < v:
        raise ValueError(f"top_k must be in (0, {v}), not {top_k}")
    cand = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[..., :top_k]
    kept = mx.take_along_axis(logprobs, cand, axis=-1)
    vals = mx.sort(kept, axis=-1)[..., ::-1]
    probs = mx.exp(vals.astype(mx.float32))
    above = mx.cumsum(probs, axis=-1, inclusive=False)  # mass strictly above
    cut = top_p * mx.exp(mx.logsumexp(logprobs.astype(mx.float32), axis=-1,
                                      keepdims=True))
    n_keep = (above < cut).sum(axis=-1, keepdims=True)
    threshold = mx.take_along_axis(vals, n_keep - 1, axis=-1)
    kept = mx.where(kept < threshold, -float("inf"), kept)
    out = mx.full(logprobs.shape, -float("inf"), logprobs.dtype)
    return mx.put_along_axis(out, cand, kept.astype(logprobs.dtype), axis=-1)


def rejection_correct(p: mx.array, q: mx.array, draft: mx.array):
    """Verify one drafted token against the target distribution.

    p, q: [B, V] normalized. draft: [B] the token drawn from q.
    Returns (accepted: bool array [B], token: [B]).

    On rejection the replacement comes from the normalized residual
    max(p - q, 0), which is what makes the pair (accept-or-residual) exactly
    p-distributed. Sampling the replacement from p itself — the tempting
    simplification — over-weights tokens the draft already had a chance to
    propose, and biases the output.
    """
    idx = draft[:, None]
    p_d = mx.take_along_axis(p, idx, axis=-1)[:, 0]
    q_d = mx.take_along_axis(q, idx, axis=-1)[:, 0]
    # q_d == 0 can only arise from underflow in a token q itself produced;
    # treat it as certainly acceptable rather than dividing by zero.
    ratio = mx.where(q_d > 0, p_d / mx.maximum(q_d, 1e-30), 1.0)
    accepted = mx.random.uniform(shape=p_d.shape) < ratio

    residual = mx.maximum(p - q, 0.0)
    total = residual.sum(axis=-1, keepdims=True)
    # total is 0 only if q dominates p everywhere, which forces ratio >= 1 and
    # acceptance; the fallback keeps the draw well-defined regardless.
    residual = mx.where(total > 0, residual / mx.maximum(total, 1e-30), p)
    replacement = mx.random.categorical(mx.log(residual))

    return accepted, mx.where(accepted, draft, replacement)


def acceptance_profile(p: mx.array, q: mx.array):
    """The exact per-token outcome probabilities of `rejection_correct`,
    computed in closed form: (accept_prob, resulting_distribution).

    Used as a test oracle — the resulting distribution must equal p for any q,
    which is the whole claim — and useful for reporting the acceptance rate a
    given draft head earns at a given temperature without sampling it."""
    a = mx.minimum(p, q)                      # P(draw x AND accept x)
    accept = a.sum(axis=-1)
    residual = mx.maximum(p - q, 0.0)
    total = residual.sum(axis=-1, keepdims=True)
    norm = mx.where(total > 0, residual / mx.maximum(total, 1e-30), p)
    return accept, a + (1.0 - accept)[:, None] * norm


class NonFiniteLogits(RuntimeError):
    """The model produced NaN or inf logits for a token.

    Sampled anyway, NaN logits give token 0 -- "!" in Qwen's vocabulary --
    and the stream fills with "!!!!!" while the server reports a normal
    finish (seen from an ingest client on Flash). The number went bad upstream of
    sampling, in the forward pass; this stops the request at the token
    where it happened instead of inventing text from it."""


def nonfinite_message(position: int, where: str) -> str:
    return (f"the model produced non-finite logits (NaN/inf) at generated "
            f"token {position} ({where}); the request was stopped there "
            f"rather than sampling from them, which emits token 0 ('!' in "
            f"Qwen's vocabulary) forever. The overflow is in the forward "
            f"pass -- a kernel or an activation out of range -- not in "
            f"sampling.")
