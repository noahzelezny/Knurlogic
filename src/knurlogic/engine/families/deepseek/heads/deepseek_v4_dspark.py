"""DSpark: DeepSeek-V4-Flash-Vision-Exp's block drafter, bound to a loaded
deepseek_v4 trunk from a packed sidecar.

Per the official inference/model.py (DSparkAttention, DSparkMarkovHead,
DSparkConfidenceHead, DSparkBlock, Transformer.forward / forward_spec;
deepseek-ai/DeepSeek-V4-Flash-Vision-Exp, MIT):

    main_h   the HC-mean (mean over the hc streams) of the OUTPUT of each
             trunk layer in dspark_target_layer_ids, concatenated:
             [B, S, n * D] per committed position
    main_x   main_norm(main_proj(main_h))           stage 0's, shared by
                                                    every stage
    cache    per stage, kv_norm(wkv(main_x)) roped at its position: a
             window of the last sliding_window committed positions
    block    [t, noise, ..., noise] (block_size ids; t at p+1 when the
             last committed position is p), embedded with the trunk's
             table and broadcast to hc streams; each stage is a trunk-style
             block whose attention queries the block (roped p+1..p+K)
             against the window AND the whole block (no causal mask
             inside it), with the stage's own sink
    logits   lm_head(norm(hc_head(x)))[k] + markov_w2(markov_w1(id_k)),
             id_0 = t and id_{k+1} the token drafted from logits k: the
             Markov term chains the block's drafts one by one
    conf     confidence_head.proj([hc_head(x), markov_w1(id_k)]): one score
             per drafted position. The reference returns it and its
             generate.py never reads it; nothing here acts on it either.

The kv's non-rope dims are rounded through FP8 (the reference's
`act_quant(kv[..., :-rd], 64, ...)` on main_kv and the block's kv), as the
trunk's V4Attention does (architecture edit 20).

THE SIDECAR (`mtp-head-dspark-mxfp4.safetensors` beside the trunk,
outside its index; heads/dspark_pack.py packs it from the HF
checkpoint). Every key is under `mtp.<stage>.`, in the trunk's
post-sanitize layer layout where the stage is a trunk block:

    attn.{attn_sink, q_norm.weight, kv_norm.weight, wq_a.weight,
          wkv.weight, wq_b.weight, wo_a.weight, wo_b.weight}
    attn_norm.weight, ffn_norm.weight
    ffn.gate.{weight, e_score_correction_bias[, bias_vl]}
    ffn.shared_experts.{gate,up,down}_proj.weight
    ffn.switch_mlp.{gate,up,down}_proj.{weight, scales}   (mxfp4)
    hc_attn.{fn, base, scale}, hc_ffn.{fn, base, scale}
  stage 0:     main_proj.weight, main_norm.weight
  last stage:  norm.weight, hc_head_fn, hc_head_base, hc_head_scale,
               markov_head.markov_w1.weight, markov_head.markov_w2.weight,
               confidence_head.proj.weight

wq_a and wkv stay separate (the trunk fuses them as wqkv_a): the stage's
kv projection runs on main_x and on the block, its q projection on the
block only. Any linear may be packed; the recipe is read off the tensors
(engine/model/packed.recipe).
"""
from __future__ import annotations

import dataclasses

import mlx.core as mx
from mlx import nn

# the window cache lives in the block loop's package; prompt caches stored
# before it moved name it by THIS module's path (prompt_cache/disk.py), so
# the name stays importable from here
from knurlogic.engine.mtp.block_cache import DSparkCache
from knurlogic.engine.mtp.head_base import BlockHead, Confidence, Markov

from .deepseek_v4 import OWN

SIDECAR_NAME = "mtp-head-dspark-mxfp4.safetensors"


def _rope_pe(x, rope, pos, inverse=False):
    """The last rope dims of x ([..., S, head_dim]) roped; `pos` is the
    first position, an int or one per row ([B])."""
    rd = rope.dims
    return mx.fast.rope(x[..., -rd:], rd, traditional=True, base=None,
                        scale=-1.0 if inverse else 1.0, offset=pos,
                        freqs=rope.freqs)


def _rope(x, rope, pos, inverse=False):
    """x with RoPE on its last rope dims."""
    pe = _rope_pe(x, rope, pos, inverse)
    return mx.concatenate([x[..., :-rope.dims], pe], axis=-1)


class _Attention(nn.Module):
    """DSparkAttention: a compress-ratio-0 V4 attention whose keys are the
    window of main kvs plus the block's own."""

    def __init__(self, arch, args):
        super().__init__()
        D, H, hd = args.hidden_size, args.num_attention_heads, args.head_dim
        self.n_heads, self.head_dim = H, hd
        self.n_groups, self.o_lora_rank = args.o_groups, args.o_lora_rank
        self.eps = args.rms_norm_eps
        self.scale = hd ** -0.5
        self.wq_a = nn.Linear(D, args.q_lora_rank, bias=False)
        # the trunk's norms: the reference's, one rounding (edit 26)
        self.q_norm = arch.RMSNorm(args.q_lora_rank, eps=self.eps)
        self.wq_b = nn.Linear(args.q_lora_rank, H * hd, bias=False)
        self.wkv = nn.Linear(D, hd, bias=False)
        self.kv_norm = arch.RMSNorm(hd, eps=self.eps)
        self.attn_sink = mx.zeros((H,), dtype=mx.float32)
        self.wo_a = nn.Linear(H * hd // self.n_groups,
                              self.n_groups * self.o_lora_rank, bias=False)
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, D,
                              bias=args.attention_bias)
        # compress ratio 0: base rope_theta, no YaRN (the reference's
        # original_seq_len = 0), as the trunk's window-only layers
        self.rope = arch.DeepseekV4RoPE(args.qk_rope_head_dim,
                                        args.rope_theta, None)
        self._project = arch.V4Attention._grouped_output_projection
        self._fp8 = arch.fp8_simulate_nope
        self._act = arch.fp8_act
        self._norm_act = arch.rms_norm_act
        self._q_norm = arch.q_head_norm
        self._sdpa = arch.scaled_dot_product_attention

    def main_kv(self, main_x, pos):
        """[B, S, D] at positions pos.. -> the window's kvs [B, S, hd]."""
        return self._kv(self._act(main_x), pos)

    def _kv(self, x, pos):
        """kv_norm(wkv(x)) roped, its non-rope dims rounded through FP8
        (x through act_quant already, edit 21)."""
        kv = self.kv_norm(self.wkv(x))
        return self._fp8(kv, self.rope.dims, _rope_pe(kv, self.rope, pos))

    def __call__(self, x, window, mask, pos, xq=None):
        """x [B, K, D] (the block at pos..pos+K-1), window [B, W, hd]; xq
        x through act_quant (edit 21: every FP8 linear's input is), when
        the caller has it."""
        B, K, _ = x.shape
        if xq is None:
            xq = self._act(x)
        q = self.wq_b(self._norm_act(self.wq_a(xq), self.q_norm.weight,
                                     self.eps, keep=False))
        q = q.reshape(B, K, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        # the per-head q norm in q's dtype op for op (trunk edit 29)
        q = _rope(self._q_norm(q, self.eps), self.rope, pos)
        kv = self._kv(xq, pos)
        keys = mx.concatenate([window.astype(kv.dtype), kv], axis=1)[:, None]
        o = self._sdpa(q, keys, keys, cache=None, scale=self.scale,
                       mask=mask, sinks=self.attn_sink.astype(q.dtype))
        o = _rope(o, self.rope, pos, inverse=True)
        o = o.transpose(0, 2, 1, 3).reshape(B, K, self.n_heads * self.head_dim)
        return self.wo_b(self._act(self._project(self, o)))


class _Stage(nn.Module):
    """One DSparkBlock: a trunk-style block (hyper-connections, attention,
    MoE) whose attention is _Attention."""

    def __init__(self, arch, args, skel, stage, n_stages):
        super().__init__()
        D, eps = args.hidden_size, args.rms_norm_eps
        hc = (D, args.hc_mult, eps, args.hc_sinkhorn_iters, args.hc_eps)
        self.attn = _Attention(arch, args)
        self.attn_norm = arch.RMSNorm(D, eps=eps)
        self.ffn_norm = arch.RMSNorm(D, eps=eps)
        self._norm_act = arch.rms_norm_act
        # the official layer id: never hash-routed, bias_vl with vision
        self.ffn = arch.DeepseekV4MoE(skel, args.num_hidden_layers + stage)
        self.hc_attn = arch.HyperConnection(*hc)
        self.hc_ffn = arch.HyperConnection(*hc)
        if stage == 0:
            n = len(args.dspark_target_layer_ids)
            self.main_proj = nn.Linear(n * D, D, bias=False)
            self.main_norm = arch.RMSNorm(D, eps=eps)
        if stage == n_stages - 1:
            R = args.dspark_markov_rank
            self.norm = arch.RMSNorm(D, eps=eps)
            self.hc_head = arch.HyperHead(D, args.hc_mult, eps, args.hc_eps)
            self.markov_head = Markov(args.vocab_size, R)
            self.confidence_head = Confidence(D + R)

    def __call__(self, h, window, mask, pos, ids):
        residual = h
        y, post, comb = self.hc_attn.hc_pre(h)
        # knurlogic edit 21: the norms' outputs also through act_quant
        y, yq = self._norm_act(y, self.attn_norm.weight, self.attn_norm.eps)
        y = self.attn(y, window, mask, pos, xq=yq)
        h = self.hc_attn.hc_post(y, residual, post, comb)
        residual = h
        y, post, comb = self.hc_ffn.hc_pre(h)
        y, yq = self._norm_act(y, self.ffn_norm.weight, self.ffn_norm.eps)
        y = self.ffn(y, ids, xq=yq)
        return self.hc_ffn.hc_post(y, residual, post, comb)


class _DSpark(nn.Module):
    def __init__(self, stages):
        super().__init__()
        self.stages = stages


class DeepseekV4DSparkHead(BlockHead):
    """The DSpark stages bound to a loaded deepseek_v4 trunk. Drafts
    `block_size` tokens per pass (engine/mtp/block_loop.BlockBatch)."""

    LABEL = "deepseek_v4 DSpark"

    def __init__(self, model, arch):
        args = self._bind_trunk(model, arch)
        self.n_stages = int(args.num_nextn_predict_layers)
        skel = dataclasses.replace(
            args, quantization=args.quantization or {"skeleton": True})
        self.m = _DSpark([_Stage(arch, args, skel, s, self.n_stages)
                          for s in range(self.n_stages)])

    # ------------------------------------------------------------ capture
    def capture_paths(self) -> list[str]:
        """Where the target layers' OUTPUTS are captured: each is the next
        layer's input, the last layer's is the trunk hc_head's
        (engine/mtp/capture.py)."""
        n = self.args.num_hidden_layers
        return [f"layers.{i + 1}" if i + 1 < n else "hc_head"
                for i in self.targets]

    def main_hidden(self, captured: list) -> mx.array:
        """The captured [B, S, hc, D] streams -> [B, S, n * D]."""
        return mx.concatenate([h.mean(axis=2) for h in captured], axis=-1)

    def make_draft_cache(self) -> DSparkCache:
        return DSparkCache(self.n_stages, self.args.sliding_window)

    # ------------------------------------------------------------ sidecar
    def to_module(self, k: str) -> str:
        """`mtp.<i>.<name>` -> `stages.<i>.<path>`."""
        _, i, rest = k.split(".", 2)
        return f"stages.{i}.{self.own_names(OWN, rest)}"

    def to_sidecar(self, k: str) -> str:
        _, i, rest = k.split(".", 2)
        return f"mtp.{i}.{self.own_names(OWN, rest, back=True)}"

    # -------------------------------------------------------------- draft
    def advance(self, main_h, cache: DSparkCache) -> DSparkCache:
        """Commit positions: main_h [B, S, n * D] at the cache's next
        positions enter every stage's window."""
        s0 = self.m.stages[0]
        main_x = s0.main_norm(s0.main_proj(self.arch.fp8_act(main_h)))
        pos = cache.positions()
        cache.append([st.attn.main_kv(main_x, pos) for st in self.m.stages],
                     int(main_h.shape[1]))
        return cache

    def block(self, t, cache: DSparkCache):
        """The block pass after the cache's last position p, with t ([B])
        the token at p+1 -> (x [B, K, D] the last stage's hc_head output,
        logits [B, K, V] before the Markov term)."""
        ids = self.block_ids(t)
        B, K = ids.shape
        e = self.core.embed_tokens(ids)
        h = mx.contiguous(mx.broadcast_to(
            e[:, :, None, :], (B, K, self.args.hc_mult, e.shape[-1])))
        mask = cache.mask(K)
        pos = cache.positions()
        assert cache.keys is not None   # mask() holds the same
        for st, win in zip(self.m.stages, cache.keys):
            h = st(h, win, mask, pos, ids)
        last = self.m.stages[-1]
        x = last.hc_head(h)
        # float32 logits, as the reference's head (trunk edit 24)
        return x, self.arch.head_logits(self.model.lm_head, last.norm(x))
