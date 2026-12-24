# Mistral 5: our arithmetic against the maker's

The audit of new-model.md section 8, for Nano 95B-A7B and Flash 422B-A24B.
The sublayer tests are `tests/engine/test_mistral5_reference.py`.

**Reference.** `mistral/Mistral5-NemoChonk-Preview` (Apache-2.0) at
`16916ca8d880553d3fa46e40715654c1b6d2f2c3`, read as text, never run. A bare
file name below is in `vllm/models/mistral/mistral_large5/nvidia/`; `FLA/` is
`vllm/third_party/flash_linear_attention/ops/`; `configs/mistral.py` is
`vllm/transformers_utils/configs/mistral.py`; `ml5 test` is the maker's
`test_mistral_large5.py`. **Ours**: a bare name is in
`engine/families/mistral5/architecture/mistral5/`; `heads/` is
`engine/families/mistral5/heads/`.

**What was read of the checkpoints.** Nano: its real `params.json` and the
headers of all its shards. Flash: its released `params.json` and weight
index (names only, no shard header). The maker's test fixture for Flash
(`ml5 test` 35-140) is not the released model: it has a `quantization` block
and `residual_in_fp32`, and the release has neither.

**The reference is not one arithmetic.** It picks kernels by GPU and compile
mode, and they round in different places:

| | Hopper (SM90) | Blackwell (SM100) |
|---|---|---|
| FP8 projections | weights only | weights and inputs |
| routed experts | MXFP4 weights, bf16 inputs | MXFP4 weights, FP8 inputs |
| sparse MQA | Triton (readable) | FlashMLA (`sparse_mqa.py:145-164`) |
| GDP | FLA's Triton kernels, or closed cuDNN / Cake | closed cuDNN / Cake by default |

Ours follows the Hopper column. The closed kernels cannot be audited.

## The six questions

**(a) Does Nano's trunk round projection INPUTS to FP8? As declared and on
Blackwell, yes. On Hopper, no.** The checkpoint's `quantization` block says
`qformat_act: fp8_e4m3`, `qscheme_act: BLOCK`, `qdynamic_act: true`,
`block_size_in: 32`. The reference builds this from it
(`quantization/modelopt.py:3551-3554`):

    # MXFP8: block(32) e4m3 weight + e8m0 scale, dynamic activation.
    return QuantSpec(weight=kMxfp8Static, activation=kMxfp8Dynamic), ctx, None

On Blackwell the kernel quantizes what it is given
(`kernels/linear/mxfp8/flashinfer.py:129-138, 219-228`:
`mxfp8_e4m3_quantize(x.view(-1, K), ...)`), and the wide read emits the FP8
input itself (`wide_residual.py:84-100, 529-535`). On Hopper those kernels are
refused (`flashinfer.py:71-80`) and Marlin is next in the order
(`kernels/linear/__init__.py:611-620`). `mxfp8/marlin.py:18-26, 41-44`:

    MXFP8 W8A16 GEMM via Marlin (SM80+)
    Retain the existing A16 fallback for W8A8 checkpoints

So both earlier readings were right about one GPU. mlx-vlm says it was aligned
on an H200, which is Hopper; that this explains its "weights only" is an
inference. See M1. Flash declares no `quantization`, so its projections are
plain bf16 on every GPU; only its routed experts' inputs are in question.

**(b) Router bias space.** Nano adds the bias to the sigmoid scores
("score"), Flash to the logits ("logit"; `ml5 test:266-272`). An
absent key means "score" (`configs/mistral.py:588`). Ours reads the key, and an
absent one as the maker does.

**(c) FP8 flags.** `fp8_indexer` is true for both models, trunk and head.
`fp8_kv_cache` is true for both trunks, and `mtp.dsa.fp8_kv_cache` is false
for both heads. The reference stores that flag (`configs/mistral.py:606, 927-928`) and
reads it nowhere: the engine's `kv_cache_dtype` decides, `fp8_ds_mla` by
default for every layer (`vllm/models/config.py:2123-2128`,
`sparse_mqa.py:471`), the MTP layer included. See D3. Absent-key defaults:
indexer true, KV false (605-606, 908). See M6.

**(d) GDP lower bound.** Nano null, no clamp. Flash -20. Applied in
float32 to log g (`gdp.py:672-681`), as ours does.
At -20 it changes g by 2e-9 at most.

**(e) How fc2 is split.** The reference has no four-way rule. The split is the
tensor-parallel size: each rank holds `7168 / ranks` inputs, reduces its top-k
to bf16, and the ranks are summed. The README recommends 4 for Flash and the
maker's test uses 1792 (`ml5 test:889`). Ours decides it by
`expert_hidden_dim == 7168` (`config.expert_partitions`): right for the recommended
run, but a stand-in for a runtime choice. With 4 ranks the reference also
rounds every other row-parallel output (`wo`, `w2`) per rank; ours does not.
See D4.

**(f) Where Nano has `qscale_weight`** (float32, `[out, in / 32]`):

- dense `ffn.ffn.w1`, `w2` (4 layers) and `shared_experts.w1`, `w2` (28);
- sparse MQA `wq`, `wk`, `wv`, `wo` and `indexer.wq_b` (8);
- the MTP block's same MQA, `wq_b` and shared `w1`, `w2`, and `mtp_linear`.

Nowhere else. All of GDP, the latent down and up projections, the gate, the
indexer's `wk` and `weights_proj`, output, embeddings and vision are plain
bf16. The reference serves exactly those unquantized
(`fp8_scales.py:26-27, 159-172`). Routed experts carry U8 `weight_scale`.
Flash has no `qscale_weight` at all: its index names only the experts'
`weight_scale`.

## Mismatches

M1 is kept off (measured; strict xfail) and M2 is refused at load; M3 to M7 are
fixed, each held by the test it names. Sizes are rms of the difference over rms
of the output before the fix, on the tests' tiny random model unless a shape is
given. Real activations will differ. One bf16 rounding is about 0.17%.

### M1. FP8 inputs (Nano) and FP8 expert inputs (both). KEPT OFF
Measured on Nano (2026-12-24, 6000 tokens each of this repo's docs and code,
nll a token against weights-only): projection inputs +0.0008 and +0.0015,
expert inputs +0.0017 and +0.0021, both +0.0048 and +0.0003, standard errors
0.0015 to 0.0021; the top token agrees at 95-98% of positions. No gain, so the
weights-only arithmetic stays. Flash is not measured.
Ours rounds only weights (`apply_scales`, `PackedExperts`).
Size: 4-5% per sublayer, 9% at the tiny trunk's logits, 5-10% at the MTP
block's output. At real widths with Gaussian inputs, 2.7% per projection.
**A decision**: the declared format and Blackwell, or Hopper as now. To be
measured on the real weights first. Tried in a scratch run: with the edit
below every sublayer agrees with the reference to 2e-7. Not in the code.

How it would be switched on:

- Two booleans in `text_config`, both absent = off = today's arithmetic:
  `fp8_inputs` (projections) and `fp8_expert_inputs` (routed experts).
- `fp8_inputs`: a `Linear` whose `__call__` is `super().__call__(round_fp8(x))`
  for exactly the modules of list (f): `FeedForward.w1`, `w2`;
  `SparseAttention.wq`, `wk`, `wv`, `wo`; `Indexer.wq_b`; the head's `fc`. The
  list follows from the class, so one boolean says it all.
- `fp8_expert_inputs`: `round_fp8(x)` before `experts.fc1` and, after the
  activation, before `experts.fc2` (before fc2 is cut in parts).
- From a release: `fp8_inputs` is on when `quantization.qformat_act` is
  `fp8_e4m3` AND the shards hold `qscale_weight` tensors (the maker drops the
  block without them, `configs/mistral.py:287-316`): Nano yes, Flash no.
  `fp8_expert_inputs` is on for both on Blackwell.

What a converted artifact must store: those two booleans. `apply_scales`
consumes the scales and `to_config` does not carry the maker's `quantization`
block (config.json's `quantization` is MLX's own), so nothing in an artifact
saved today says that its trunk had FP8 inputs. The input scales are computed
from the input (dynamic, one per 32 values): no tensor is needed. The
booleans are the converter's to set, and stay meaningful when the weights
become affine or VQ: they are about inputs. With either on, a tensor split may
not cut an input inside a block of 32 (`act_quant_block`).

### M2. `residual_in_fp32` (neither released model sets it). REFUSED
Absent from both released files, and false when absent (`model.py:700`), so
bf16 streams are right for both. Only the maker's test fixture sets it
(`ml5 test:69, 643-653`). A config that does is refused by name (M7).
When true the three streams stay float32 (`model.py:222, 796-797`), the read
coefficients are not rounded (`wide_residual.py:196`), and only the mix is
rounded (`:77`). Size: 1.2% at the tiny trunk's logits. To support it: cast `x`
to float32 before the broadcast in `Mistral5Model.__call__`, and return the mix
of `_read_streams` in the weights' dtype. Tried on four prompts: 0, 0, 0.3 and
0.7 spreads (1.1-1.3 before).

### M3. Index scores lost precision (both). FIXED
The maker computes LayerNorm in float32 with one rounding at the end
(`vllm/models/mistral/nvidia/ops/layernorm.py:26-33`, `indexer.py:340-345`)
and the scores in float32 (`sparse_attn_indexer.py:1437`). Upstream did both in
bf16. Size: 2% of the scores; with 2048 of 4128 random keys, 17 keys per query
differed with 4 heads and 13 with 8. Now `LayerNorm` and `Indexer.__call__`
do as the maker does (`test_index_scores_bf16`: within 2e-5).

### M4. Attention probabilities past 64 keys (both). FIXED
The maker rounds p to bf16 before it multiplies V, at every length
(`sparse_mqa_triton.py:118`). Upstream did so only for prefill blocks with up
to 64 keys. Size: 0.4%. Now `rounded_attention` runs all bf16 attention, dense,
sparse and decode (`test_attention_bf16_past_one_tile`). One difference is
left: the maker normalizes a tile of 64 keys by the largest logit SO FAR and
rescales, ours by the largest of all, so the same rounding can fall on another
bit. Not checkable against Blackwell's FlashMLA kernels.

Work is done 32 queries at a time, each tile over the keys up to its own last
query. Measured on one attention layer at Nano's widths (3072, 16 heads), M3
Ultra with a server running beside it, median ms before -> after:

| keys before | new tokens | before | after |
|---|---|---|---|
| 0 | 2048 | 8.4 | 18.2 |
| 2048 | 2048 | 69 | 96 |
| 6144 | 2048 | 75 | 99 |
| 1000 | 1 | 0.61 | 0.73 |
| 8191 | 1 | 0.85 | 0.94 |
| 8191 | 4 | 1.7 | 1.9 |

Peak memory over the sparse prefill: 2.0 GiB for 2048 new tokens, 2.1 GiB for
8192 (1.35 and 1.5 before). Nano has 8 such layers, so about 0.2 s more per
2048 prompt tokens (calculated). A Metal kernel that reads K and V by index
instead of gathering them would win it back; not written.

### M5. GDP on blocks of up to 8 tokens (both). FIXED
The maker's recurrent kernel keeps the unit q and k and the scaled q in
float32 (`FLA/fused_recurrent.py:124-150`). Upstream rounded them. Size: 0.35%
per GDP output, 0.8 of the maker's own bf16 error. Now only the output is
rounded (`test_gdp_decode_bf16`). The prefill path is unchanged. The maker's
default decode is a closed kernel.

### M6. An absent `fp8_indexer`. FIXED
On for the maker (`configs/mistral.py:605, 908`), was off for ours. Both
released models set it. Size when absent: 4% of the scores
(`test_absent_fp8_indexer`).

### M7. Config keys (`config.py`, `machine/consolidated.py`). FIXED
No effect on either released file.

- An absent key means what it means to the maker: `router_bias_space`
  "score", `routed_scale` 1.0, `dsa.norm_eps` 1e-6, `fp8_indexer` true,
  `fp8_kv_cache` false, `gdp.decay` softplus with `decay_lower_bound`, and a
  context of `max(max_position_embeddings or 0, max_seq_len or 128000)`
  (510-513, 552-555, 584-606; `test_absent_keys_mean_what_the_maker_means`).
- Refused when the model is built, naming the key and its value
  (`test_settings_not_computed_are_refused`), because the maker refuses it
  (519-529, 556-564, 641): other values of `layer_naming_convention`,
  `ffn_type`, `nope`, `shortcut_moe_pos1`, `expert_latent_rms_norm`,
  `output_gate`, `decay.activation`; `index_share_for_mtp_iteration`.
- Refused because ours does not compute it (585-616): `renorm_strategy` other
  than NORMALIZED_SIGMOID, `num_shared_experts` != 1, expert groups > 1,
  `use_load_balancing_bias` false, `dsa.sharing` with "shared", `ssmax_scaling`
  true, non-zero `fp8_indexer_q_amax_floor`, `fp8_indexer_k_amax_floor` and
  `fp8_kv_cache_scale_floor`, `residual_in_fp32` true (M2), `mtp.is_moe` false,
  `mtp.norm_strategy` other than "megatron".
- Looser than the maker: an absent key the maker demands is taken at the only
  value it accepts. An absent `mtp.norm_strategy` means "eagle" to the maker
  (no input norms, `mtp.py:226-233`) and an absent `mtp.is_moe` a dense FFN;
  neither is refused here. Such a head lacks tensors ours asks for, so
  loading the head fails by tensor name. Both released files set both keys.

## Choices between two of the maker's own paths

- **D1.** M1: Blackwell or Hopper. Decided: Hopper, weights only (M1).
- **D2.** Plain RMSNorm (`routed_expert_norm`, `shortcut_moe_pre_norm` on
  unfused paths, all MTP norms). With the default compiler the op is "native"
  (`vllm/platforms/cuda.py:777-781`): it rounds before the weight, and an
  add-and-norm norms the unrounded sum (`vllm/ir/ops/layernorm.py:20, 53-61`).
  Without it, the C kernel keeps float32 through the weight and norms the
  rounded sum (`csrc/layernorm_kernels.cu:152-165`). Ours equals the C kernel
  (`RMSNorm`, `heads/mistral5.py:55-58`). Using the native rounding
  before the weight moves the MTP output by 0.9% and the shortcut MoE by 0.6%.
- **D3.** KV of the MTP layer (both models): bf16 as the checkpoint asks (ours) or FP8 as
  the engine does by default. 1.4% of the MTP output.
- **D4.** fc2 in 4 parts for Flash: what the maker's recommended run does.

## The table

"=" agrees and is held by a test; "= read" agrees by reading only.

| item | maker | ours | verdict |
|---|---|---|---|
| widths, heads, vocabulary, pattern | `configs/mistral.py:536-571` | `from_consolidated` | = |
| slot to block; experts on the mixer's slot | `model.py:447-685` | `TextConfig.blocks`, `sanitize_consolidated` | = |
| `norm_eps`: on the mean of squares | `wide_residual.py:78-81` | `RMSNorm` | = |
| GDP l2norm eps 1e-6: on the SUM of squares | `FLA/l2norm.py:97-99` | `gdp.unit_fp32` | = |
| `o_norm` eps: per value head, on the mean | `layernorm.py:367-393` | `GatedDeltaProduct` | = |
| `dsa.norm_eps`: on the variance | `indexer.py:342-343` | `Indexer` | = |
| clamp 16, dense and shared: float32 through the square | `mlp.py:32-35` | `clamped_relu2` | = |
| clamp 16, routed: rounds, then squares | `moe.py:195-199` | `_routed_activation` | = |
| read coefficients in the streams' dtype, mix float32 | `wide_residual.py:192-196` | `_read_streams` | = |
| mix rounded, normed in float32, rounded once | `wide_residual.py:76-81` | `RMSNorm`, `_read_streams` | = |
| write `2 sigmoid`, keep `1 - max_forget sigmoid(-r)` | `wide_residual.py:176-183` | `_write_streams` | = |
| routed + shared added in float32 before the write | `wide_residual.py:168-173` | `ShortcutMoE` | = |
| streams' dtype | `model.py:222, 796` | `Mistral5Model` | = for both releases; refused if one sets the key (M2) |
| GDP conv and SiLU: one float32 accumulator | `gdp_decode_prep.py:100-114` | `gdp.causal_silu` | = |
| beta sigmoid, softplus (linear above 20), log g: float32 | `gdp.py:672-681, 930-936` | `GatedDeltaProduct` | = |
| decay floor | `gdp.py:678-681` | `GatedDeltaProduct` | = |
| order: decay, updates 1..3, read after the last | `gdp.py:122-147` | `GatedDeltaProduct` | = |
| prefill: bf16 stores of q, k, inverse, u, w, h, v | `FLA/chunk.py:52` and the kernels under it | `gdp.grouped_update` | = |
| short blocks | `FLA/fused_recurrent.py:124-150` | `GatedDeltaProduct` | = (was M5) |
| recurrent state float32 | `gdp.py:890-902` | `GatedDeltaProduct` | = |
| gate `x * silu(z)` before the norm, one rounding | `layernorm.py:367-393` | `GatedDeltaProduct` | = |
| indexer LayerNorms and score product | `indexer.py:340-345` | `LayerNorm`, `Indexer` | = (was M3) |
| indexer FP8: one scale per 128, amax/448 up to 2^n | `indexer.py:93-105` | `round_fp8` | = |
| indexer scale `(dim * heads)^-0.5`, relu before the weights | `indexer.py:625` | `Indexer` | = |
| `wk`, `weights_proj` read the un-normed input | `indexer.py:657-662` | `Indexer` | = |
| top-k 2048; dense up to it | `sparse_mqa.py` | `SparseAttention._attend` | = |
| attention scale `head_dim^-0.5`, no position code | `sparse_mqa.py:757` | `rounded_attention` | = |
| KV FP8 in groups of 128 | `sparse_mqa_fp8_cache.py:46-66` | `SparseAttention` | = |
| p rounded before V | `sparse_mqa_triton.py:62-120` | `rounded_attention` | = (was M4) |
| router logits, scores, weights: float32 | `moe.py:74, 94-96, 179-188` | `ShortcutMoE.route` | = |
| bias picks experts, never weighs them | `moe.py:74, 94-96` | `ShortcutMoE.route` | = |
| equal router keys: lower index wins | `moe.py:78-85` | `argpartition` in `ShortcutMoE.route` | differs only on exact ties; not measured |
| experts MXFP4, low nibble first, scale `2^(e - 127)` | `mxfp4_routed_experts.py` | `pack_experts` | = |
| each expert's output rounded, then combined | `topk_weight_and_reduce.py` | `PackedExperts.weighted`, `expert_reduce.py` | = for one part; four parts not tested here |
| expert and projection inputs | see (a) | `PackedExperts`, `Linear` | **M1** |
| FP8 weights at the stored scale | `model.py:152-181` | `apply_scales` | = |
| logits float32 from bf16 weights | `logits_processor.py:146-180` | `OutputProjection` | = |
| MTP: `[embedding, hidden]`, hidden already normed | `mtp.py:273-297` | `heads/mistral5.py:73-76, 142-150` | = |
| MTP routed input: block input (shortcut) or normed | `mtp.py:178-188` | `heads/mistral5.py:54-58` | = |
| MTP norms | `mtp.py:174-180, 294` | `heads/mistral5.py:55-58` | **D2** |
| MTP depth 3, own cache | `configs/mistral.py:857-932` | `heads/mistral5.py:1-13` | = read |

## Not covered

- The numpy reference was written from the maker's code and never compared
  with a run of it: that needs CUDA.
- Vision, tokenizer, template and tensor-parallel splits.
- Flash's four-part fc2 against the numpy reference: that model has one part.
  `test_mistral5_four_way_experts` holds it to the arithmetic written out.
