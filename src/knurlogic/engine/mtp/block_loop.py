"""Block drafting over a batch: a head that drafts K tokens in one pass
(DSpark: deepseek_v4's, families/deepseek/heads/deepseek_v4_dspark.py, and
qwen3_5's, families/qwen/heads/qwen3_5_dspark.py; head_base.BlockHead), or
a one-token head chaining itself K times (head_base.ChainHead,
KNURLOGIC_MTP_CHAIN), verified in one (K + 1)-wide trunk forward.

batch_loop.MTPBatch is built on a 1-token draft, where every row advances
exactly two positions per step. With K drafts a row accepts anywhere from
0 to K, and the batched trunk caches have one shared write index, so this
loop commits the SAME count for every row: m = the fewest any row
accepted. Each row emits t1 and its first m drafts, and its next t1 is the
token its verdict put at position m (its accepted draft there, its
correction, or with m = K the bonus from the last verify row) -- every one
a token of the target's distribution, so nothing is resampled. One row
loses nothing; at B rows the rows that accepted more give back the excess
(the batch's acceptance is its worst row's). When m < k the trunk rolls
back to the m + 1 committed positions (caches.rollback: deepseek_v4's
cache by its own bookkeeping, architecture edit 19; qwen3_5's by its
recurrent layers' own state update, edit 13), and the head takes the
verify's hidden states of those positions; a cache that cannot roll
forward is restored and [t1, d_1..d_m] replayed.

The head drafts all K in its one pass, but a step verifies only the first
k (1..K): a wider MoE forward reads more experts, and drafts the head
rarely gets right cost more to verify than they return. k maximizes
(1 + sum of the chances that the batch accepts j drafts, j <= k) over the
seconds of a step at that width (_width): the median of its last timed
steps, or for a width timed too few times the line through the widths
that have been (_wcost). The chances are this step's own, from the head's confidence
scores (sigmoid of each position's score, read as the chance that draft
stands given the ones before it; the batch accepts j only if every row
does, so the rows' products multiply) while those stay calibrated against
the verdicts; otherwise the measured per-position acceptance. The emitted
tokens are the same for every k.

Verdicts are MTPBatch's per position: greedy `draft == argmax`, a seeded
row the target's own draw under the draft's key (sampling.Keys; positions
as a plain step numbers them), otherwise exact rejection sampling against
the distribution each draft was drawn from. A row's logits processors see
the history up to each position, on the draft rows and the verify rows
both. The head's cache only ever takes committed positions (the trunk's
captured main hidden states of the forward that committed them), so it is
never rolled back. The confidence head's score only chooses the verify
width (the reference's generate.py does not use it).

Across a split (pipeline or tensor) every rank runs this loop; only rank
0 holds the head, drafts and judges. Coord.bk carries its regime and the
[B, K] drafts (B1), Coord.bm the committed count and every row's next
token (B2); a follower runs the verify and the replay with them. The
target layers' outputs reach rank 0's head on a pipeline through
pipeline.carry. Design: docs/design/deepseek-vision.md (DSpark).
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Any

import mlx.core as mx

from knurlogic.engine.arrays import arrays_of
from knurlogic.tuning import knobs

from .batch_loop import (
    EXPLORE_STEPS,
    Emitted,
    MTPBatch,
    OpenStep,
    RowStep,
    StepCosts,
    apply,
    finite_rows,
    mark,
    pick,
    row_key,
)
from .caches import forget, release, rollback, snapshot
from .head_base import ChainHead
from .sampling import rejection_correct

logger = logging.getLogger(__name__)

#: KNURLOGIC_MTP_PROFILE=1: time each phase of a step (BlockBatch._prof)
PROFILE = knobs.env_on("KNURLOGIC_MTP_PROFILE", False)
PROFILE_EVERY = 32
#: the confidence scores' calibration check (BlockBatch.calibrated):
#: verdicts at a position before it counts, the largest |mean predicted -
#: hit rate|, and the window it slides over
CAL_MIN = 32
CAL_TOL = 0.1
CAL_WINDOW = 256
#: a width's cost is the mean of its last timed steps with stalls left
#: out (batch_loop.StepCosts): an EMA held one slow step up for many steps
#: -- live, width 2 read 113 ms against a clean 77 for as long as it went
#: unmeasured -- and a median read a width whose steps cost differently by
#: outcome (a full accept against a rollback) at its commonest outcome's
#: cost, not its mean. A width with fewer than COST_MIN
#: takes the line cost(k) = a + b k fitted through the widths that have
#: them (b >= 0: a wider verify is never cheaper)
COST_MIN = 3
#: every RECHECK_STEP steps one step verifies a losing width -- the one
#: timed longest ago -- so each estimate stays fresh for about one step
#: in RECHECK_STEP at a worse width
RECHECK_STEP = 16
#: a position's measured acceptance is its hit rate over its last
#: ACC_SAMPLES verdicts. An EMA updated only when a step verified that far
#: kept a losing width's deep positions at whatever a few misses left
#: them, and the width kept losing
ACC_SAMPLES = 64


def _fixed_width() -> int | None:
    """KNURLOGIC_MTP_VERIFY=k: verify the first k drafts every step
    (clamped to 1..K); unset, k is chosen by measurement (_width)."""
    return knobs.env_int("KNURLOGIC_MTP_VERIFY", strict=True)


_fixed_width()   # a bad value refuses at import (serve start), not mid-request


def chain_size(k: int | None = None, default: int = 1) -> int:
    """KNURLOGIC_MTP_CHAIN=k (or `k` given): a one-token head that can
    chain itself drafts k tokens a step (head_base.ChainHead), verified by
    this loop. Unset is `default`, the family's (registry.FamilySpec.chain);
    1 is the one-token loop (batch_loop.MTPBatch), unchanged.
    Anything but a whole number from 1 to knobs.MTP_CHAIN_MAX is refused."""
    if k is None:
        k = knobs.env_int("KNURLOGIC_MTP_CHAIN", default, strict=True)
    most = knobs.MTP_CHAIN_MAX
    if not 1 <= k <= most:
        raise ValueError(f"KNURLOGIC_MTP_CHAIN={k}: from 1 (one draft a "
                         f"step) to {most} (a {most + 1}-wide "
                         f"verify); more is refused")
    return k


chain_size()     # a bad value refuses at import too


def _hist(emitted: list[int], tail: list) -> Any:
    """The history before a position: what was emitted, then `tail` ([1]
    id arrays, lazy)."""
    if not tail:
        return emitted
    return mx.concatenate([mx.array(emitted, dtype=mx.int32)]
                          + [t.astype(mx.int32) for t in tail])


class BlockBatch(MTPBatch):
    """MTPBatch for a block head: rows enter and leave the same way; a
    drafting step commits 1 + m tokens per row (module docstring)."""

    carries_draft = False

    def __init__(self, *a, block_size: int = 0, **kw):
        super().__init__(*a, **kw)
        #: a chained one-token head: the batch carries its output at each
        #: row's last committed position (MTPBatch.draft_row)
        self.carries_draft = isinstance(self.head, ChainHead)
        #: K: the head's, or on a split's follower (which holds none)
        #: rank 0's (follower.HeadAgreement)
        self.block_size = int(block_size
                              or getattr(self.head, "block_size", 0))
        #: (rows, k) -> StepCosts of the drafting steps verifying k
        self._vcost: dict[tuple[int, int], StepCosts] = {}
        self._vseen: dict = {}                # (rows, k) -> _vn at its last
        self._vn = 0
        #: rows -> [chance the batch accepts >= j drafts, j = 1..K: the hit
        #: rate of _vhits; None until a step verified j]
        self._vacc: dict = {}
        self._vhits: dict = {}                # rows -> per position verdicts
        self._wexplore: tuple | None = None   # (rows, k, steps left)
        self._wsince = 0
        self._wpicks: dict = {}               # KNURLOGIC_MTP_PROFILE only
        #: (rows, k) whose first, compiling step has been left out
        self._vwarm: set = set()
        #: per position j: [sum of predicted P(batch accepts >= j), sum of
        #: hits, steps] -- the confidence scores' calibration check
        self._cal = [[0.0, 0.0, 0] for _ in range(self.block_size)]
        #: this step's prediction, lazy until its verdicts are in (an
        #: mx.array, or a list); the last step's, materialized then
        self._pred = None
        self._last_pred: list | None = None

    def _live(self, B: int) -> list[bool]:
        return [bool(self.drafts[i]) for i in range(B)]

    def step(self) -> list[RowStep]:
        B = len(self.uids)
        if B == 0:
            return []
        live = self._live(B)
        # a row that may not draft (an image request's) holds every step's
        # commit to t1, so a drafting step would pay a (k+1)-wide verify
        # for one token: plain instead -- unless a client's seed pins
        # drafting, which must hold for the seed to reproduce
        pinned = any(p.keys is not None and p.keys.pins and d
                     for p, d in zip(self.params, self.drafts))
        drafting = self.drafting_pays(B) and any(live) \
            and (all(live) or pinned)
        # timed from here to the next step's start: on a split, rank 0's
        # block and the B1 broadcast are this step's cost too (MTPBatch.step)
        t0 = self._step_start()
        self._prof_start()
        pre = None
        c = self.coord
        if drafting and (c is None or c.leader):
            # the width reads the last step's prediction; a block head
            # drafts its whole block and the step verifies k of it, a
            # chained head drafts k
            k = self._width(B, self._last_pred)
            d, qs, conf = self._draft_block(B, live, k)
            self._prof("draft", d)
            # lazy: read back with the verdicts (_record_accept), not
            # here -- a .tolist() before the verify is built is one more
            # GPU sync per step
            self._pred = self._predicted(conf, live)
            if PROFILE:
                self._wpicks[k] = self._wpicks.get(k, 0) + 1
            pre = (d[:, :k], [q[:k] for q in qs])
        if c is not None and (self.head is not None or c.head):
            # B1, every step while rank 0 holds a head: its regime, k and
            # drafts (a follower holds none and asks)
            drafting, d = c.bk(drafting, pre[0] if pre else None, B,
                               self.block_size)
            self._prof("b1")
            if drafting and pre is None:
                pre = (d, None)
        self._note_regime(drafting, B)
        try:
            out = self._block_step(B, pre) if drafting else self._plain_step()
        finally:
            forget(self.cache)       # a step that raised mid-verify
        n = sum(len(rs.tokens) for rs in out)
        # the width a drafting step verified (its block)
        k = int(pre[0].shape[1]) if drafting and pre is not None else 0
        self._step_end(B, drafting, k, n, t0)
        self._prof_end(drafting, n)
        return out

    def _record_step(self, s: OpenStep, seconds: float) -> None:
        super()._record_step(s, seconds)
        if s.drafting and s.width:
            self._record_width(s.rows, s.width, seconds)

    # ------------------------------------------------------------ width
    def _predicted(self, conf, live) -> mx.array | None:
        """P(the batch accepts >= j drafts), j = 1..K, from the confidence
        scores [B, K]: per row the running product of sigmoid(score), over
        the drafting rows the product of those (None without scores). An
        mx.array [K], not evaluated here."""
        rows = [i for i, x in enumerate(live) if x]
        if conf is None or not rows:
            return None
        p = mx.cumprod(mx.sigmoid(conf.astype(mx.float32)), axis=1)
        return mx.prod(p[mx.array(rows)], axis=0)

    def calibrated(self) -> bool:
        """Do the confidence predictions match the verdicts? Position 1 and
        every position verified CAL_MIN times must have its mean prediction
        within CAL_TOL of its hit rate."""
        if self._cal[0][2] < CAL_MIN:
            return False
        return all(abs(c[0] - c[1]) / c[2] <= CAL_TOL
                   for c in self._cal if c[2] >= CAL_MIN)

    def _width(self, B: int, pred: list[float] | None = None) -> int:
        """How many of the K drafts this step verifies: the k with the most
        expected tokens per second, (1 + sum_{j<=k} P(batch accepts >= j))
        / (seconds of a step verifying k at this row count). P is `pred`
        (step() passes the last step's confidence prediction, read back
        with its verdicts: this step's would cost a GPU sync before the
        verify) while calibrated(), else the
        measured acceptance; the seconds are _wcost's.
        K and 1 are timed EXPLORE_STEPS steps first (K first: its steps
        measure every position's acceptance; the two fix the cost line the
        others start from), and every RECHECK_STEP steps one step verifies
        the losing width timed longest ago, as acceptance and costs move
        with the text."""
        K = self.block_size
        fixed = _fixed_width()
        if fixed is not None:
            return min(max(fixed, 1), K)
        # a seeded row: one width always (a verify of another width rounds
        # differently, and a near-tie would not reproduce; drafting_pays)
        if any(p.keys is not None and p.keys.pins
               and d for p, d in zip(self.params, self.drafts)):
            return K
        ex = self._wexplore
        if ex is not None and ex[0] == B and ex[2] > 0:
            return ex[1]
        self._wexplore = None
        for k in sorted({K, 1}, reverse=True):
            got = self._vcost.get((B, k))
            if got is None or got.steps < EXPLORE_STEPS:
                self._wexplore = (B, k,
                                  EXPLORE_STEPS - (got.steps if got else 0))
                return k
        use = pred if pred is not None and self.calibrated() else None
        if use is not None and not isinstance(use, list):
            use = use.tolist()
        best = max(range(1, K + 1), key=lambda k: self._rate(B, k, use))
        self._wsince += 1
        if self._wsince >= RECHECK_STEP:
            # one step of the loser timed longest ago (never: first; K
            # first on a tie, its steps measuring every position's
            # acceptance): a width timed once and then never again kept
            # whatever it read then
            self._wsince = 0
            others = [k for k in range(K, 0, -1) if k != best]
            if others:
                k = min(others, key=lambda k: self._vseen.get((B, k), -1))
                self._wexplore = (B, k, 1)
                return k
        return best

    def _wcost(self, B: int, k: int) -> float | None:
        """Seconds of a step verifying k at B rows: its median when timed
        COST_MIN times, else the line through the widths that are (None
        with neither)."""
        got = self._vcost.get((B, k))
        if got is not None and got.steps >= COST_MIN:
            return got.per_step()
        pts = [(w, v.per_step()) for (b, w), v in self._vcost.items()
               if b == B and v.steps >= COST_MIN]
        if len(pts) >= 2:
            mk = sum(w for w, _ in pts) / len(pts)
            mc = sum(c for _, c in pts) / len(pts)
            var = sum((w - mk) ** 2 for w, _ in pts)
            slope = max(sum((w - mk) * (c - mc) for w, c in pts) / var, 0.0)
            return mc + slope * (k - mk)
        return got.per_step() if got is not None else None

    def _rate(self, B: int, k: int, pred=None) -> float:
        """Expected committed tokens per second verifying k drafts."""
        acc = pred if pred is not None else (self._vacc.get(B) or [])
        tokens = 1.0 + sum(a for a in acc[:k] if a is not None)
        cost = self._wcost(B, k)
        return 0.0 if cost is None else tokens / max(cost, 1e-9)

    def _record_width(self, B: int, k: int, seconds: float) -> None:
        if (B, k) not in self._vwarm:
            # a width's first step compiles its verify shape: hundreds of
            # ms that are not its cost (left in, every narrow width read
            # "dearer" than K for its whole exploration)
            self._vwarm.add((B, k))
            return
        # its tokens are the picker's to predict (_rate): seconds only
        self._vcost.setdefault((B, k), StepCosts()).add(seconds, 1)
        self._vn += 1
        self._vseen[(B, k)] = self._vn
        ex = self._wexplore
        if ex is not None and ex[0] == B and ex[1] == k:
            self._wexplore = (B, k, ex[2] - 1)

    def _record_accept(self, B: int, k: int, m: int) -> None:
        """The batch accepted m of k verified drafts: P(>= j) for j <= k."""
        acc = self._vacc.setdefault(B, [None] * self.block_size)
        hits = self._vhits.setdefault(
            B, [deque(maxlen=ACC_SAMPLES) for _ in range(self.block_size)])
        pred, self._pred = self._pred, None
        if pred is not None and not isinstance(pred, list):
            pred = pred.tolist()        # the verify has synced already
        if pred is not None:
            self._last_pred = pred
        for j in range(k):
            hit = 1.0 if m > j else 0.0
            hits[j].append(hit)
            acc[j] = sum(hits[j]) / len(hits[j])
            if pred is not None:
                c = self._cal[j]
                if c[2] >= CAL_WINDOW:
                    # a sliding record: calibration can be lost and regained
                    c[0] -= c[0] / c[2]
                    c[1] -= c[1] / c[2]
                    c[2] -= 1
                c[0] += pred[j]
                c[1] += hit
                c[2] += 1

    # ---------------------------------------------------------- profile
    # KNURLOGIC_MTP_PROFILE=1: each phase of a step timed behind an
    # mx.eval barrier, means logged every PROFILE_EVERY steps per regime.
    # The barriers cost a little; off, nothing here runs.
    def _prof_start(self) -> None:
        if not PROFILE:
            return
        self._pt = self._clock()
        self._pcur: dict = {}

    def _prof(self, phase: str, *arrays) -> None:
        if not PROFILE:
            return
        if arrays:
            mx.eval(*[a for a in arrays if a is not None])
        now = self._clock()
        self._pcur[phase] = self._pcur.get(phase, 0.0) + now - self._pt
        self._pt = now

    def _prof_end(self, drafting: bool, tokens: int) -> None:
        if not PROFILE:
            return
        self._prof("emit")
        acc = self.__dict__.setdefault("_pacc", {})
        a = acc.setdefault(drafting, {"steps": 0, "tokens": 0})
        a["steps"] += 1
        a["tokens"] += tokens
        for k, v in self._pcur.items():
            a[k] = a.get(k, 0.0) + v
        if a["steps"] % PROFILE_EVERY == 0:
            st, tk = a["steps"], max(a["tokens"], 1)
            parts = "  ".join(f"{k} {a[k] / st * 1000:.1f}" for k in a
                              if k not in ("steps", "tokens"))
            total = sum(v for k, v in a.items() if k not in ("steps", "tokens"))
            logger.info(f"MTP profile {'block' if drafting else 'plain'}: "
                        f"{st} steps, {tk / st:.2f} tok/step, "
                        f"{total / tk * 1000:.1f} ms/tok; per step ms: {parts}")
            if drafting:
                B = len(self.uids) or 1
                cost = {k: round(v.per_step() * 1000, 1)
                        for (b, k), v in sorted(self._vcost.items()) if b == B}
                va = [None if a is None else round(a, 2)
                      for a in (self._vacc.get(B) or [])]
                cal = [None if c[2] == 0 else
                       (round(c[0] / c[2], 2), round(c[1] / c[2], 2), c[2])
                       for c in self._cal]
                logger.info(f"MTP width: picks {self._wpicks} cost ms {cost} "
                            f"acc {va} calibrated {self.calibrated()} "
                            f"(pred, hit, n) {cal}")
                self._wpicks = {}
            acc[drafting] = {"steps": 0, "tokens": 0}

    # ------------------------------------------------------------- draft
    def _draft_block(self, B: int, live: list[bool], k_verify: int):
        """(d [B, K'] int32, the draft distributions per row and position,
        the confidence scores [B, K] float32 or None). A block head drafts
        all K (K' = K); a chained head drafts the `k_verify` the step
        verifies, started here (mx.async_eval): the GPU runs the chain
        while Python builds the verify, which a blocking eval left idle."""
        head = self.head
        K = self.block_size
        qs: list[list] = [[None] * K for _ in range(B)]
        plain = all(p.dist is None and not p.processors for p in self.params)
        cols: list = []

        def pick(k: int, rows: mx.array) -> mx.array:
            """Draft k of every row from its logits rows [B, V] float32,
            each row by its own sampling; -> the ids [B] int32."""
            if plain:
                cols.append(mx.argmax(rows, axis=-1).astype(mx.int32))
                return cols[-1]
            picks = []
            for i in range(B):
                p = self.params[i]
                n = len(self.emitted[i])
                row = apply(rows[i:i + 1], p.processors,
                             _hist(self.emitted[i],
                                   [self.t1[i:i + 1]]
                                   + [c[i:i + 1] for c in cols])
                             if p.processors else self.emitted[i])
                if not live[i] or p.dist is None:
                    picks.append(mx.argmax(row, axis=-1))
                else:
                    q = p.dist(row)
                    picks.append(q.sample(row_key(p, n + 1 + k)))
                    qs[i][k] = q
            cols.append(mx.concatenate(picks).astype(mx.int32))
            return cols[-1]

        if self.carries_draft:
            head.draft(self.draft_row, self.hcache, pick, k_verify)
            d = mx.stack(cols, axis=1)
            mx.async_eval(d)
            return d, qs, None
        x, base = head.block(self.t1, self.hcache)
        prev = self.t1.astype(mx.int32)
        embeds = []
        for k in range(K):
            bias, e = head.markov(prev)
            embeds.append(e)
            prev = pick(k, base[:, k].astype(mx.float32) + bias)
        conf = (head.confidence(x, mx.stack(embeds, axis=1))
                if hasattr(head, "confidence") else None)
        return mx.stack(cols, axis=1), qs, conf

    # -------------------------------------------------------------- step
    def _block_verdicts(self, B: int, live, d, qs, lg, judge: bool):
        """Every row's verdicts on its K drafts at once. -> (oks, tt, the
        lazy arrays to evaluate): oks[i][k] whether d_k stands, tt[i][k]
        the target's token at that position (k == K the bonus row); read
        back by `_verdict_values` once evaluated. Greedy rows with no
        processors take one argmax over every position: the same tokens
        as the per-position loop, in two arrays [B, K] and [B, K + 1]."""
        K = int(d.shape[1])
        if judge and all(p.dist is None and not p.processors
                         for p in self.params):
            tt_a = mx.argmax(lg, axis=-1).astype(mx.int32)
            ok_a = tt_a[:, :K] == d
            return ok_a, tt_a, [ok_a, tt_a]
        oks, tt, lazy = [], [], []
        for i in (range(B) if judge else ()):
            p = self.params[i]
            em = self.emitted[i]
            n = len(em)
            ok_i, tt_i = [], []
            for k in range(K + 1):
                row = apply(lg[i:i + 1, k], p.processors,
                             _hist(em, [self.t1[i:i + 1]]
                                   + [d[i:i + 1, j] for j in range(k)])
                             if p.processors else em)
                key = row_key(p, n + 1 + k)
                if k == K or not live[i]:
                    # the bonus row, or a row that does not draft: the
                    # trunk's own token
                    t = (mx.argmax(row, axis=-1) if p.dist is None
                         else p.dist(row).sample(key))
                    ok_i.append(False)
                    tt_i.append(t)
                    lazy.append(t)
                    if not live[i]:
                        break
                    continue
                if p.dist is None:
                    t = mx.argmax(row, axis=-1)
                    ok = t == d[i:i + 1, k]
                elif p.keys is not None:
                    t = p.dist(row).sample(key)
                    ok = t == d[i:i + 1, k]
                else:
                    ok, t = rejection_correct(p.dist(row).probs,
                                              qs[i][k].probs, d[i:i + 1, k])
                ok_i.append(ok)
                tt_i.append(t)
                lazy += [ok, t]
            oks.append(ok_i)
            tt.append(tt_i)
        return oks, tt, lazy

    @staticmethod
    def _verdict_values(oks, tt) -> tuple[list, list]:
        """`_block_verdicts`' oks and tt, evaluated, as Python bools and
        ints: two reads of the arrays (greedy) or one per verdict."""
        if isinstance(oks, mx.array):
            return oks.tolist(), tt.tolist()
        return ([[bool(o.item()) if isinstance(o, mx.array) else o
                  for o in r] for r in oks],
                [[int(t.item()) for t in r] for r in tt])

    def _block_step(self, B: int, pre) -> list[RowStep]:
        """`pre`: (d [B, K'], qs), the K' drafts this step verifies (qs
        None on a follower, which never judges)."""
        live = self._live(B)
        d, qs = pre
        K = int(d.shape[1])
        # rank 0 judges; a follower's verdicts come in B2
        judge = self.coord is None or self.coord.leader

        # --- verify: one (K + 1)-wide forward ----------------------------
        csnap = snapshot(self.cache, copy=self.copy_caches,
                         record=self.record_caches)
        inp = mx.concatenate([self.t1[:, None].astype(mx.int32), d], axis=1)
        pos_v = self._pos_kw(K + 1)
        lg = self.model(inp, cache=self.cache, **pos_v)       # [B, K+1, V]
        h_v = self.get_h()
        self._prof("verify", lg)

        # --- verdicts, every position at once: oks[i][k] says whether d_k
        # stands, tt[i][k] is the target's token at that position ---------
        oks, tt, lazy = self._block_verdicts(B, live, d, qs, lg, judge)
        # whether each position's logits are finite, every position a row
        # may commit (t1 and the K drafts): read with the verdicts, so the
        # step's last sync waits on nothing mark() needs
        fin = mx.stack([finite_rows(self.row_t1)]
                       + [finite_rows(lg[:, k]) for k in range(K)], axis=1)
        lazy.append(fin)
        if judge:
            # one sync for the verify, its verdicts, the drafts and the
            # confidence prediction (_record_accept reads it back)
            if isinstance(self._pred, mx.array):
                lazy.append(self._pred)
            mx.eval(*lazy)
            oks, tt = self._verdict_values(oks, tt)
        t1_list = self.t1.tolist()
        d_all = d.tolist()
        m, nxt = 0, [0] * B
        if judge:
            acc = []
            for i in range(B):
                a = 0
                if live[i]:
                    while a < K and oks[i][a]:
                        a += 1
                acc.append(a)
            m = min(acc)
            self._record_accept(B, K, m)
            # no row commits past the token that ends one (MTPBatch._ends)
            for i in range(B):
                end = self._ends(i, [t1_list[i]] + d_all[i][:m])
                if end is not None:
                    m = min(m, end)
            # the token each row puts at position m (module docstring)
            nxt = [d_all[i][m] if acc[i] > m else tt[i][m]
                   for i in range(B)]

            if any(live):
                # the drafts this step commits, of the K it verified
                self.acc_est = 0.9 * self.acc_est + 0.1 * m / K
            for i in range(B):
                if live[i]:
                    self.steps[i] += 1
                    self.accepted[i] += acc[i]
        else:
            # a tensor follower's verify holds every layer's all_sum, which
            # rank 0 has just run for its verdicts: they go before B2's
            # all_gather (a pipeline follower's zeros cost nothing)
            mx.eval(lg, fin)
        self._prof("verdict")
        if self.coord is not None:
            # B2: rank 0's count and next tokens drive every rank's replay
            m, nxt = self.coord.bm(m, nxt, B)
            self._prof("b2")

        # --- rollback to the m + 1 committed positions --------------------
        if m == K:
            release(self.cache, csnap)
            h_c = h_v
        elif rollback(self.cache, csnap, m + 1, trim=self.record_caches):
            # the head takes the committed positions' hidden states from
            # the verify: a causal forward's first m + 1 are theirs
            h_c = None if h_v is None else h_v[:, :m + 1]
            self._prof("rollback")
        else:
            # restored: replay the committed tokens
            self.model(inp[:, :m + 1], cache=self.cache, **self._pos_kw(m + 1))
            h_c = self.get_h()
            self._prof("replay", h_c)

        # --- emit --------------------------------------------------------
        out, keep = self._emit([
            [(t1_list[i], False, self.row_t1[i])]
            + [(d_all[i][k], True, lg[i, k]) for k in range(m)]
            for i in range(B)])

        row_next = lg[:, m]
        self.filter(keep)
        # fin was evaluated with the verdicts; a row's tokens past its
        # commit take no flag (mark zips)
        mark(out, fin)
        if not keep:
            return out
        idx = mx.array(keep)
        t_next = mx.array([nxt[i] for i in keep], dtype=mx.int32)
        if self.head is not None:
            # a chained head's rows take the token after each committed
            # position: its drafts, then the next t1
            nxt_ids = (mx.concatenate([d[idx, :m], t_next[:, None]], axis=1)
                       if self.carries_draft else None)
            want = [t_next, *self._advance(h_c[idx], nxt_ids)]
            if self.coord is None:
                # nothing this step returns reads them: the head's pass
                # runs while the caller handles the tokens and the next
                # step is built. A split keeps its ranks in lockstep
                mx.async_eval(*want)
            else:
                mx.eval(*want)
            self._prof("advance", *want)
        else:
            # a tensor follower: the replay's all_sums, as rank 0's head
            # cache runs them (its captured hidden state, mirror_hidden)
            mx.eval(t_next, *([h_c] if h_c is not None else []))
        self.t1 = t_next
        self.row_t1 = row_next[idx]
        return out

    def _advance(self, h: mx.array, nxt_ids: mx.array | None) -> list:
        """The head takes the committed positions: h [B, S, D] their
        hidden states. A block head reads h alone (nxt_ids None); a chained
        head's rows take nxt_ids [B, S], the token after each, and the
        output at the last becomes the next step's first draft. -> the
        arrays to evaluate."""
        if nxt_ids is not None:
            self.draft_row = self.head.hidden(h, nxt_ids, self.hcache)[:, -1]
            return [self.draft_row, *arrays_of(self.hcache)]
        self.head.advance(h, self.hcache)
        return list(self.hcache.state)

    def _plain_step(self, then: mx.array | None = None) -> list[RowStep]:
        """One stock decode step; the head's cache still takes the
        committed position, so the next drafting step can draft. `then`
        is MTPBatch._draft_step's, which this class never takes."""
        assert then is None
        B = len(self.uids)
        lg = self.model(self.t1[:, None], cache=self.cache,
                        **self._pos_kw(1))
        # Thinking: auto reads plain steps only; a K-wide verify commits a
        # varying run, and its reads are not wired yet
        self._feed_stops(0, 1)
        fin = finite_rows(self.row_t1)[:, None]
        t1_list = self.t1.tolist()
        out: list[RowStep] = []
        keep: list[int] = []
        for i in range(B):
            p = self.params[i]
            em = self.emitted[i]
            tok = t1_list[i]
            em.append(tok)
            finish: str | None = None
            if tok in p.eos:
                finish = "stop"
            elif len(em) >= p.max_tokens:
                finish = "length"
            out.append(RowStep(
                uid=self.uids[i],
                tokens=[Emitted(token=tok, from_draft=False, finish=finish,
                                logits=self.row_t1[i])],
                accepted=self.accepted[i], steps=self.steps[i],
                committed=self.committed[i]))
            if finish is None:
                keep.append(i)
        row_t1 = lg[:, 0]
        h = self.get_h() if self.any_drafting else None
        t_next_rows = [pick(row_t1[i:i + 1], self.params[i], self.emitted[i])
                       for i in keep]
        self.filter(keep)
        if not keep:
            mx.eval(fin)
            mark(out, fin)
            return out
        idx = mx.array(keep)
        t_next = mx.concatenate(t_next_rows).astype(mx.int32)
        want = [t_next, fin]
        if h is not None:
            want += self._advance(h[idx], t_next[:, None]
                                  if self.carries_draft else None)
        mx.eval(*want)
        mark(out, fin)
        self.t1 = t_next
        self.row_t1 = row_t1[idx]
        return out
