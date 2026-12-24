# Mistral 5 across machines

Pipeline split: built. Tensor split: planned here, not built;
`tuning/tensor_split` refuses it. Model facts: mistral5.md, rounding facts:
mistral5-audit.md.

## Pipeline, as built

- What crosses a cut is the three residual streams, `[B, T, 3, D]`: 18 KiB a
  token on Nano, 33 KiB on Flash, in bf16.
- They cross in the model's dtype. `residual_in_fp32` (audit M2) would need
  float32; it is refused when the model is built.
- Every rank holds the embedding, read-out, norm and lm_head. Only the first
  stage evaluates the embedding, only rank 0 the rest. Rank 0 alone holds the
  drafting head and the tower.
- Loading the maker's own files, a rank with no local copy reads almost its
  whole share over the shared mount: `sanitize` makes most parameters (it
  stacks the experts), and their inputs are over `weight_files.REMAKE_LIMIT`.

## Tensor: what is cut

n ranks. "Out" cuts output rows, "in" cuts the input axis and leaves each
rank a partial sum. Paths are under a decoder layer.

| module | cut | note |
|---|---|---|
| GDP `attention.qkv`, `attention.conv` | out, in 3 segments | cut points `q_size`, `q_size + k_size`: q, k, v are `h dk`, `h r dk`, `h r dv` wide, not equal parts as Qwen's. A head's r keys lie side by side |
| GDP `wo_gate`, `w_decay`, `w_beta`, `A_log`, `dt_bias`, `o_norm` | out / rows | all ordered head first |
| GDP `attention.wo` | in | |
| MQA `attention.wq` | out | by query head |
| MQA `attention.wo` | in | |
| MQA `wk`, `wv`, `indexer.*` | whole | one KV head; every query head reads the same top 2048 |
| MoE `ffn.experts.fc1` | out | MXFP4 groups run along the input: rows stay whole |
| MoE `ffn.experts.fc2` | in (Nano), axis 0 by part (Flash) | below |
| `ffn.shared_experts.w1` / `w2`, dense `ffn.w1` / `w2` | out / in | |
| `gate`, `router_biases`, `routed_expert_*`, `shortcut_moe_pre_norm` | whole | the router must choose the same experts on every rank |
| connections, norms, read-out, embedding, lm_head | whole | the streams are whole on every rank |

**Ranks allowed.** GDP heads 24 (Nano), 40 (Flash); MQA heads 16, 32; expert
width 4096, 7168. So 2, 4 or 8 for both; 3 and 5 are refused by the MQA heads.

**Bytes, Nano** (summed from the shard headers): 54.3 GB is cut, 3.7 GB is on
every rank (3.2 of it embedding and lm_head), and rank 0 adds 5.2 GB (head and
tower). Two ranks: 30.8 GB each, plus the 5.2.

**The KV does not shrink.** K, V and indexer keys are whole on every rank: 10
GiB at 1M tokens on Nano, 15 on Flash, on each machine. A pipeline divides
them. The GDP state is cut by head, but it is only 24 and 50 MiB.

## Tensor: where the ranks add up

`tensor.shard` wraps a whole ffn in one `Reduce`. That is wrong here: the
routed branch applies `routed_expert_norm` between the experts and
`routed_expert_up_proj`, and a norm of a partial sum is not a partial sum of
the norm.

1. Mixer: one sum of `wo`'s output, D wide, as for the other families.
2. Dense FFN: one sum of `w2`'s output.
3. MoE: the experts' result is summed at latent width (768 / 1536) before
   `routed_expert_norm`; `shared_experts.w2` is summed at D. The branches do
   not depend on each other, so both go in one `all_sum` of the two joined on
   the last axis.

One sum a mixer and one an FFN: 72 a forward on Nano, 92 on Flash. A pipeline
sends one message a cut. Speed: not measured.

## Tensor: what rounds differently

Everything per head is the same numbers: the recurrence, its float32 state,
the per-head `o_norm`, attention. The rest:

- **Every "in" cut.** The whole layer accumulates in float32 and rounds once.
  Split, each rank rounds its partial to bf16, then the float32 sum is
  rounded. Tokens can part from the unsplit model's at near ties, as on the
  other families. The maker's own runs on several GPUs also round per rank,
  so this is one of the reference's arithmetics.
- **Nano's `fc2`.** The same, once per expert, before the top 10 are weighted.
- **Flash's `fc2` can stay exact up to the final sum.** The loaded weight is
  already four partitions, `[4 x 512, 1536, 1792]`, each rounded on its own.
  A rank keeps whole partitions (n = 2: two; n = 4: one), a cut on axis 0.
  `reduce_experts` must then return its total in float32, unrounded, so that
  bf16 rounding happens once, after the ranks' sum. n = 8 would halve a
  partition and round eight ways: refuse it, or accept another arithmetic.
- **FP8 weights.** Rounded at load at the stored scale: a cut changes nothing.
- **FP8 inputs** (audit M1; kept off, so only if that changes). Blocks of 32 along the input. A rank
  must hold whole blocks: manifest `tensor_split` with `act_quant_block: 32`
  and the inputs of MQA `wo` (heads x head_dim), dense `w2`, shared `w2` and
  `fc2`. At 2, 4 and 8 ranks all are whole blocks.
- **The FP8 KV and indexer blocks of 128** are never cut.
- **Kernels chosen by width.** `_unit_lower_inverse` takes one kernel for
  exactly 24 heads and another otherwise, so a Nano rank with 12 heads would
  accumulate in another order. Choose by the whole model's head count.
  `Linear`'s short-block path and `ExpertLinear`'s sorted kernel also look at
  the layer's own widths; those switch only at 8 ranks (`wo_gate` 192 rows,
  `fc2` 512 inputs).

**Risk: ranks must agree on x bit for bit.** The router and indexer run on
every rank from its own copy of the hidden state. If two ranks route a token
to different experts, their halves belong to different experts and the sum is
wrong, not just rounded. `all_sum` of two ranks is a + b on both. For more,
whether mlx's back ends leave identical bits everywhere is not checked here:
test it on three and four ranks first; if they do not, rank 0 sends the
expert and key indices.

## Tensor: steps

1. `tensor_rules`: the rows above; `Rule.segments` takes the module's own cut
   points instead of Qwen's `[key_dim, 2 key_dim]`. The header check must read
   the maker's names (wq / wk / wv apart, experts one by one, slots not
   blocks: `machine/consolidated.tensor_namer`).
2. `tensor.shard`: divide `h`, `q_size`, `k_size` (GDP) and `heads` (MQA);
   the reductions above. Vendored edits: a sum inside `ShortcutMoE.__call__`,
   `reduce_experts` returning float32 on request, the inverse kernel's choice.
3. Manifest `tensor: {}`, and `tensor_split` if FP8 inputs are chosen.
4. Prompt cache: nothing to add. `CACHE_LAYERS` has both mixers: GDP window
   and state by head, MQA whole and written by rank 0.
5. VQ experts (Flash's build): an artifact stores `fc2` whole, so its cut must
   follow the four partitions, and a rank's part must be whole VQ code words.
   A separate check once the artifact's d and K are known.

Tests, on tiny models: each cut module against the whole one in float32; the
two-rank ring in bf16 against the unsplit logits, with the tolerance taken
from the rounding above; Flash's `fc2` at 2 and 4 ranks equal to the one
machine's, bit for bit; drafting on and off; a saved entry crossing between
tensor, pipeline and one machine.
