# DSpark block drafting on qwen3_5_moe

Status: the drafter (2) is built; the recording GDN cache (1) is not.
Measured on the 35B (3) 2026-11-24, 12 held-out agent requests, decode
only, M3 Ultra: plain 50.9 tok/s, the MTP head 62.3, DSpark (step 581)
50.1 as served (it almost never drafted) and 13.4 verifying all 8, at
1.07 accepted per step. Drafter training on the 35B stopped there
(Noah); the 397B is untried. A verify wider than 4 costs about 5-7x in
this trunk's attention (MLX 0.32.3, bare SDPA at 16 q / 2 kv heads: 0.56
ms at 4, 2.89 at 5, 22k keys), and the draft itself takes 12 ms against
the MTP head's 1.6. VQ Lab trains the drafter to this file; amend it
here, not in messages.

## Why

Qwen3.6-35B-A3B's own MTP head accepts 0.92-0.94 (VQ Lab F212) for ~1.4x
decode (F200). The 35B agrees with the 397B on 89% of top-1 tokens, with
a mean accepted run of 9.9 (15.6 inside tool arguments; F246), which a
1-token head cannot use. A block drafter that proposes 8 at once can.

## What is already there

`engine/mtp/block_loop.BlockBatch` drafts K, verifies the first k
(1..K, chosen per step from the confidence scores against each width's
measured step time) in one (k+1)-wide trunk forward, commits the
batch's fewest accepted, and runs on a split. A family opts in with a
`block` entry in its manifest (`engine/mtp/registry.py`). Only the head is
DeepSeek's (`engine/families/deepseek/heads/deepseek_v4_dspark.py`).

## (1) The recording GDN cache

`mtp/caches.rollback` rolls forward in place only when every cache
records a speculative forward (`spec_begin` / `spec_can_rollback` /
`spec_rollback` / `spec_end`, DeepSeek's architecture edit 19). Qwen's
list (`ArraysCache(size=2)` per GDN layer, `KVCache` per attention layer,
`architecture/qwen3_5.py` `make_cache`) records nothing, so every reject
restores the snapshot and replays the kept tokens: a second forward.
That already costs the MTP head on every reject; with blocks it costs
most steps.

The change: both cache kinds record.
- `KVCache`: `spec_begin` notes the offset; `spec_rollback(keep)` trims
  to offset + keep. No copy.
- GDN (`ArraysCache`): while recording, the layer keeps the recurrent
  state after each token of the forward (fp32 [B, Hv, Dv, Dk]: 1 MiB per
  token per layer at 16 x 128 x 128, so ~0.3 GiB at batch 1 for a
  9-wide verify over 30 GDN layers; it scales with B) and the conv
  state's tail per position. `spec_rollback(keep)` takes the state after
  token `keep` and the conv tail ending there.
- The scan emits the per-token states: a variant of the Metal kernel
  (`engine/gated_delta.py`, one home for the recurrence) that writes the
  state at each step of a short (<= 16) forward, used only while
  recording. A prefill never records. CUDA and CPU paths get the same
  output (CPU: the ops fallback already has each step).
- An edit to vendored files is numbered and listed in the family's
  `architecture/PROVENANCE.md`, as DeepSeek's edit 19 is.

Done when: `caches.rollback` returns True on a qwen3_5_moe list; the
existing MTP head emits token-for-token what it emits today (greedy and
seeded) on the 35B; a parity test rolls back to every keep in 0..k and
matches a fresh forward of the kept tokens; and the 35B's MTP decode
tok/s is measured before and after.

## (2) The drafter (VQ Lab trains, knurlogic serves)

DeepSeek's contract (deepseek_v4_dspark.py), with Qwen-shaped stages.

Config keys, in the artifact's `config.json` (text_config for a VL
config):

| key | 35B value | |
|---|---|---|
| `dspark_block_size` | 8 | K drafted per pass (DeepSeek: 5) |
| `dspark_target_layer_ids` | [11, 23, 35, 39] | trunk layers whose OUTPUT is the context; a config value, not a rule, and any count (main_proj is [D, D x len]; VQ Lab tries 6 spread: 1,8,15,23,30,37) |
| `dspark_markov_rank` | 256 | as DeepSeek |
| `dspark_window` | 128 / 1024 / 4096 (VQ Lab trains each) | committed positions each stage attends to; DeepSeek uses its trunk's sliding_window, Qwen has none, so it is a key (published Qwen DSpark heads: 4096) |
| `dspark_num_stages` | 2 (any N >= 1) | stage 0 holds main_proj/main_norm, the last holds norm + markov + confidence, middle stages only the trunk-shaped layer |
| `dspark_target_norm` | absent or false (off), or true (the JSON bool, or the string "true"); anything else is refused | when on, `mtp.0.target_norms.<i>.weight` [D], a plain RMSNorm gain (trunk rms_norm_eps, no +1), on target i's output before the concat |
| `dspark_noise_token_id` | 248319 | the last padded id: decodes to '', not special (tokenizer has 248077) |

The sidecar `mtp-head-dspark.safetensors` sits beside the trunk, outside
its index (the name every head's discovery reads,
`mtp-head*.safetensors`; it was `dspark-head.safetensors` until
2026-11-24, which discovery never saw). The head is
`families/qwen/heads/qwen3_5_dspark.py:QwenDSparkHead`, chosen by the
family's `block` manifest entry; the stage MLP's width is read off the
sidecar. The config is the only source of the target layers;
`dspark_target_layer_ids` in the sidecar's metadata only checks it (a
mismatch is refused), and a sidecar with a packed main_proj must carry
it. `dspark_num_stages` stages (default 2), keys under `mtp.<stage>.` in
the trunk's layer names; each stage is a full-attention layer in the
trunk's attention shape (16 q / 2 kv heads, head_dim 256) with a dense
SwiGLU (intermediate 4096); a middle stage holds only that layer:

    input_layernorm.weight, post_attention_layernorm.weight
    self_attn.{q_proj, k_proj, v_proj, o_proj}.weight, self_attn.{q_norm, k_norm}.weight
    mlp.{gate_proj, up_proj, down_proj}.weight
  stage 0:    main_proj.weight [D, D * n_targets], main_norm.weight,
              target_norms.<i>.weight [D] (only with dspark_target_norm)
  last stage: norm.weight, markov_head.markov_w1.weight,
              markov_head.markov_w2.weight, confidence_head.proj.weight

Targets are each listed decoder layer's output (the last layer before
the final norm); with target_norm on, each is normed, then concatenated
in list order, then main_proj, then main_norm. Every block depth attends
to the same window p-W+1..p (the published Qwen3DSpark head shrinks it
per depth; ours does not). Embedding and lm_head are the trunk's. The
first drafter is bf16; any linear may be quantized later (the recipe is
read off the tensors). The stage attends over the last `dspark_window`
committed positions plus the whole block with no causal mask inside it,
as DeepSeek's does; q_proj's output carries the trunk's gate half if the
trunk's attention does (match the trunk's shapes exactly).

Done when: a random-init sidecar from VQ Lab loads, drafts and verifies
(the emitted tokens equal plain decoding: greedy and seeded), on one
Mac and on a pipeline split.

## (3) The measurement

Against the 35B's own MTP head on the same prompts (VQ Lab's paired
prompts): acceptance, accepted run length, decode tok/s, at batch 1
and at 2-4 rows (Chuck's concurrency; a batch commits its worst row's
count). The 397B (VQ-2.2) after the 35B.

## Open

- EAGLE-4: after DSpark.
