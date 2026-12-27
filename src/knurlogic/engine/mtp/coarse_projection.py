"""A cheaper lm_head for drafts: a 2-bit copy scores every word, and the
trunk's own rows score its best few again.

A draft is verified by the trunk whatever chose it, so its logits need not be
the trunk's, only as good at naming the next token. Mistral 5 Flash's lm_head
is 1.1 GiB at 6 bits (262144 words), read once per draft: 3.4 ms on an M4 Max,
two thirds of a draft. This copy takes 1.3 ms and 440 MiB, and named the same
word on all 340 positions tried (without the second scoring, on 78%).

Sampled drafts stay exact too: the verdict is rejection sampling against the
distribution the draft was drawn from, which is this one.
"""
from __future__ import annotations

import mlx.core as mx
from mlx import nn

BITS = 2
GROUP = 64
#: words scored again by the trunk's rows; 64 cost and chose the same
WORDS = 16
#: lm_heads smaller than this are left alone: the copy saves nothing there
MIN_BYTES = 256 << 20
#: rows made dense at a time while the copy is built
_ROWS = 16384


class CoarseProjection:
    """`lm_head` (nn.Linear or nn.QuantizedLinear, no bias) for drafts:
    x [..., D] -> logits [..., V] float32."""

    def __init__(self, lm_head: nn.Module):
        self.lm_head = lm_head
        parts = []
        for i in range(0, lm_head.weight.shape[0], _ROWS):
            parts.append(mx.quantize(self._dense(slice(i, i + _ROWS)),
                                     group_size=GROUP, bits=BITS))
            mx.eval(parts[-1])
        w, scales, biases = (mx.concatenate(p) for p in zip(*parts))
        self.copy = (w, scales.astype(mx.bfloat16), biases.astype(mx.bfloat16))
        mx.eval(self.copy)

    @classmethod
    def of(cls, lm_head: nn.Module) -> CoarseProjection | None:
        """The copy, or None for an lm_head it is not worth making for."""
        if ("bias" in lm_head or lm_head.weight.nbytes < MIN_BYTES
                or getattr(lm_head, "mode", "affine") != "affine"):
            return None
        return cls(lm_head)

    def _packed(self, rows) -> tuple:
        h = self.lm_head
        return h.weight[rows], h.scales[rows], h.biases[rows]

    def _dense(self, rows: slice) -> mx.array:
        h = self.lm_head
        if "scales" not in h:
            return h.weight[rows].astype(mx.float32)
        return mx.dequantize(*self._packed(rows), group_size=h.group_size,
                             bits=h.bits).astype(mx.float32)

    def _exact(self, x: mx.array, words: mx.array) -> mx.array:
        """The trunk's logits [N, WORDS] of `words` [N, WORDS] for x [N, D]."""
        h = self.lm_head
        x = x[:, None].astype(mx.float32)
        if "scales" not in h:
            rows = h.weight[words].astype(mx.float32)
            return (x @ rows.swapaxes(-1, -2))[:, 0]
        return mx.quantized_matmul(x, *self._packed(words), transpose=True,
                                   group_size=h.group_size, bits=h.bits)[:, 0]

    def __call__(self, x: mx.array) -> mx.array:
        flat = x.reshape(-1, x.shape[-1])
        logits = mx.quantized_matmul(
            flat.astype(mx.bfloat16), *self.copy, transpose=True,
            group_size=GROUP, bits=BITS).astype(mx.float32)
        best = mx.argpartition(-logits, WORDS - 1, axis=-1)[:, :WORDS]
        logits = mx.put_along_axis(logits, best, self._exact(flat, best), -1)
        return logits.reshape(*x.shape[:-1], -1)
