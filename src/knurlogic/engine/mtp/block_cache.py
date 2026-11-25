"""The window cache of a block drafter (DSpark: deepseek_v4's and
qwen3_5's heads, drafted by block_loop.BlockBatch): the last `window`
committed positions per stage, batched, merged and filtered as the trunk's
caches are. A stored prompt cache names the class by module path
(prompt_cache/disk.py): entries written before it lived here name
families/deepseek/heads/deepseek_v4_dspark, which still exports it.
"""
from __future__ import annotations

import mlx.core as mx


class DSparkCache:
    """A block drafter's windows of committed context: per stage
    [B, W, n] (deepseek_v4: the main kvs, n = head_dim; qwen3_5: roped
    keys then values, n = 2 * kv_heads * head_dim), the newest position
    last, W <= the head's window; a row shorter than W is
    left-padded (its first W - min(length, window) slots are masked).
    Only committed positions ever enter it, so a speculative step never
    rolls it back; it is not trimmable (the trunk's DeepseekV4Cache is
    not either, so a prefix entry is reused whole or not at all)."""

    def __init__(self, n_stages: int, window: int):
        self.n_stages = n_stages
        self.window = window
        self.keys: list | None = None
        #: committed positions per row
        self.lengths: list[int] = [0]

    # ---------------------------------------------------------- position
    @property
    def offset(self):
        if len(self.lengths) == 1:
            return self.lengths[0]
        return mx.array(self.lengths)

    def positions(self):
        """The next position per row: an int when every row agrees."""
        if len(set(self.lengths)) == 1:
            return self.lengths[0]
        return mx.array(self.lengths, dtype=mx.int32)

    def append(self, kvs: list, S: int) -> None:
        if self.keys is None:
            self.keys = [kv[:, -self.window:] for kv in kvs]
        else:
            self.keys = [mx.concatenate([k, kv.astype(k.dtype)], axis=1)
                         [:, -self.window:] for k, kv in zip(self.keys, kvs)]
        self.lengths = [n + S for n in self.lengths]

    def mask(self, K: int):
        """[B, 1, 1, W + K] (True = attend) or None when every slot is a
        row's own. The block's K keys are visible to every block query."""
        assert self.keys is not None    # the prompt is appended first
        W = int(self.keys[0].shape[1])
        valid = [min(n, self.window) for n in self.lengths]
        if all(v >= W for v in valid):
            return None
        j = mx.arange(W)[None, :]
        win = j >= (W - mx.array(valid))[:, None]
        m = mx.concatenate([win, mx.ones((len(valid), K), dtype=mx.bool_)],
                           axis=1)
        return m[:, None, None, :]

    # ------------------------------------------------------------- batch
    @classmethod
    def merge(cls, caches: list) -> DSparkCache:
        c0 = caches[0]
        out = cls(c0.n_stages, c0.window)
        out.lengths = [n for c in caches for n in c.lengths]
        have = [c for c in caches if c.keys is not None]
        if not have:
            return out
        W = max(int(c.keys[0].shape[1]) for c in have)
        ref = have[0].keys
        stacked = []
        for s in range(c0.n_stages):
            parts = []
            for c in caches:
                B = len(c.lengths)
                if c.keys is None:
                    parts.append(mx.zeros((B, W, ref[s].shape[-1]),
                                          dtype=ref[s].dtype))
                    continue
                k = c.keys[s]
                pad = W - int(k.shape[1])
                if pad:
                    k = mx.concatenate([mx.zeros((B, pad, k.shape[-1]),
                                                 dtype=k.dtype), k], axis=1)
                parts.append(k)
            stacked.append(mx.concatenate(parts, axis=0))
        out.keys = stacked
        return out

    def extend(self, other: DSparkCache) -> None:
        m = type(self).merge([self, other])
        self.keys, self.lengths = m.keys, m.lengths

    def filter(self, keep: list) -> None:
        self.lengths = [self.lengths[i] for i in keep]
        if self.keys is not None:
            idx = mx.array(keep)
            self.keys = [k[idx] for k in self.keys]

    def extract(self, i: int) -> DSparkCache:
        out = type(self)(self.n_stages, self.window)
        n = self.lengths[i]
        out.lengths = [n]
        if self.keys is not None and n:
            v = min(n, self.window)
            out.keys = [mx.array(k[i:i + 1, -v:]) for k in self.keys]
        return out

    # ------------------------------------------------- the cache contract
    @property
    def state(self):
        return list(self.keys or [])

    @property
    def nbytes(self) -> int:
        return sum(int(k.nbytes) for k in self.keys or [])

    def is_trimmable(self) -> bool:
        return False

    def trim(self, n: int) -> int:
        return 0

    def empty(self) -> bool:
        return self.keys is None
