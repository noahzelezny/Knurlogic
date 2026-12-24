# Mistral 5 (NemoChonk): support plan

Status (2026-12-24): Nano serves text, chat, tools, images and drafts on the
real weights, on one machine. Flash's files match the model by name and shape;
it has not been run. Checklist: new-model.md; arithmetic against the maker's:
mistral5-audit.md. Nano 95B-A7B first, then Flash 422B-A24B. Facts about both
come from their own `params.json` and weight index.

## Sources
- The maker's reference: the vLLM fork `mistral/Mistral5-NemoChonk-Preview`
  (Apache-2.0). Consolidated files load as `models/mistral/mistral_large5`.
  `models/nemotron_shortcut` is NVIDIA's sibling for Hugging Face-format
  weights: other names, not the reference for these files.
- Vendored (architecture/PROVENANCE.md): mlx-vlm `models/mistral5` and
  `speculative/drafters/mistral5_mtp.py` at `07500b6f9e` (MIT): text, images, MTP, Nano and Flash. Its commits say it
  was aligned with the reference on an H200; not checked here.
- Not used: mlx-lm PR 2203 (open, text only) and `PaulWCZ/nemochonk_mlx`
  (Nano only, by its docs).

## The model (Nano, read from params.json and the index)
- 72 pattern slots = 40 blocks: 32 GDP mixers (`M`), 8 sparse MQA (`*`); 28
  carry an MoE (`E`), 4 a dense FFN (`-`), 8 no FFN.
- The checkpoint stores routed experts, gate and latent projections on the
  MIXER's slot, not the `E` slot: block 3's experts are `layers.5.experts.*`.
- Wide residual: 3 streams. The routed branch reads them BEFORE the mixer
  writes; the shared expert reads after.
- MoE: 512 experts, top 10, ungated: `w1` 768 -> 4096, clamped squared ReLU,
  `w2` 4096 -> 768. One shared expert at full width.
- GDP: one decay, three delta updates, one read per token; float32 state.
- Sparse MQA: no position encoding, 1 KV head, top 2048 by a 4-head indexer;
  dense up to 2048 tokens.
- MTP: one block applied up to 3 times, single stream, own attention cache.
- Flash differs in: width 5632; 92 slots = 52 blocks (40 GDP, 12 sparse MQA;
  36 MoE, 4 dense, 12 no FFN); 32 attention heads, 40 GDP heads, 8 indexer
  heads; GDP log-decay floor -20 (Nano none); router bias on logits; no
  `quantization` block and no `qscale_weight`, so its trunk is plain bf16; its
  MTP block has no shortcut (routed and shared experts read the same input).
- Vision: 30-layer Pixtral tower, 2x2 patch merge, two-layer adapter.

## Names and expert layout (what an artifact stores)
Upstream's module names, kept:
- `language_model.model.layers.{block}.ffn.experts.fc1` (`w1`) and `.fc2`
  (`w2`); block is 0..39 on Nano, not the checkpoint's slot.
- Nano fc1 `[512, 4096, 768]`, fc2 `[512, 768, 4096]`, as [expert, out, in].
  MXFP4: `weight` uint32 (the maker's bytes, 8 values a word), `scales` uint8,
  one per 32 inputs. No biases, no gate projection.
- Flash fc1 `[512, 7168, 1536]`, fc2 `[512, 1536, 7168]`. Upstream cuts fc2 into 4 slices of
  1792 inputs at load, `[2048, 1536, 1792]`, to repeat the rounding of the
  reference's 4-GPU run. That is a runtime shape: an artifact stores the whole
  `[512, 1536, 7168]`.
- Block to slot: upstream's `TextConfig.blocks` yields (slot, mixer, ffn) per
  block. `machine/consolidated.blocks` is the same rule
  without mlx, held equal by a test.
- VQ experts replace fc1 and fc2 one matrix at a time. d and K come from the
  artifact, never assumed.
- The trunk may be affine with bits per module (Flash's VQ build; 6-bit
  attention is being considered). A GDP mixer's wq, wk and wv load as one
  `attention.qkv`, so they share one setting; `wo_gate`, `wo` and every sparse
  MQA projection are separate. Test: a mixed-bits tiny model loads and runs.

## What works, and what proves it
- **Files.** `params.json`, `consolidated*.safetensors` and `tekken.json` are
  read as they ship: discovery, identity, fit and layer bytes
  (`machine/consolidated.py`, `machine/artifact.read_config`), the loader
  (`engine/model/load_model`), the config readers in `packed` and
  `split/tensor`. Tests: `test_consolidated`, `test_consolidated_load`.
- **Names.** All 60861 tensors of Nano's release map onto the model's
  parameters, names and shapes (architecture/PROVENANCE.md).
- **Tokenizer.** Built from `tekken.json`; equal to Tekken's rule written out
  on Nano's real vocabulary (`test_mistral5_chat`, with
  KNURLOGIC_TEST_MISTRAL5 naming the release).
- **Chat.** Template, low / high / max (high is the default), the model card's
  sampling, `[TOOL_CALLS]name[ARGS]{json}`: several calls in a reply, dotted
  names, and a last call cut short without losing the ones before it.
- **Control tokens** a client writes stay text everywhere in a request
  (`engine/runtime/prompt`, every family).
- **Drafting.** The maker's head, read from the trunk's shards
  (drafting.md), three drafts a step by default.
- **Images.** `vision/`: the maker's resize without OpenCV, rows closed by
  [IMG_BREAK] and [IMG_END], the tower loaded apart from the trunk
  (`test_vision_mistral5`, and the rig in `test_vision_e2e`). Vision off
  never reads the tower: 3.11 GiB on Nano, from its headers. Read real
  images on Nano; the memory of a 1540 x 1540 one is not measured.
- **Prompt cache identity.** The vocabulary, the GDP shape and the indexer
  count, so a `config.json` conversion that keeps `tekken.json` shares saved
  prompts with the release it came from (`prompt_cache/quants`).
- **The maker's arithmetic.** Audit items M3 to M7, each held by a test
  against a numpy version of the maker's formulas (`test_mistral5_reference`).
- **Pipeline split.** Tokens equal the unsplit engine's over two processes,
  drafting on and off (`test_mistral5_split`; mistral5-split.md).
- **Saved caches.** GDP window and state, and KV with the indexer keys joined
  to K, come back bit for bit, under another pipeline cut too
  (`test_mistral5_split`).
- **VQ experts and mixed bits.** A replaced fc1 or fc2 is called whole; an
  affine trunk with bits per module plus bf16 loads and runs
  (`test_mistral5_arch`).
- **Nano on the real weights** (M3 Ultra, 2026-12-24, from the maker's files):
  58.9 GiB held; text, low / high / max, two tool calls in a turn and their
  results, one and two images, facts found in prompts of 2.5k, 11k and 30k
  tokens, the same text again from the prompt cache. 43-46 tok/s alone, 62
  over three rows, prompts read at 881 tok/s. Loading took 30 s to 2 minutes
  from the same disk. Drafting changes no token: five greedy replies of 256,
  one crossing 2048 tokens of context, equal the undrafted ones, and blocks of
  2 and 4 give the logits of single steps bit for bit.

## What knurlogic lacks
- Flash on real weights. Nano: the pipeline split, and the memory of a
  full-size image.
- The audit's open choices D2 to D4.
- Tensor split: planned in mistral5-split.md, refused by name. Its VQ rules
  too (`tuning/tensor_split` matches gate/up/down names; fc1 cuts output rows,
  fc2 its input axis).
- The template against the maker's own encoder (mistral-common), byte for
  byte: no golden exists (templates/PROVENANCE.md).

## Order from here
1. Nano: the checks still listed above.
2. Flash on the pipeline split. Needs the VQ build.
3. The tensor split.

## Memory (calculated, not measured)
Nano weights 63.3 GB as shipped. Attention cache in bf16: 10,240 bytes a
token = 0.95 GiB per 100k tokens, 10 GiB at 1M; GDP state 24 MiB fixed, plus
its short convolution window. Flash: 258.3 GB as shipped, 15,360 bytes a token
= 1.43 GiB per 100k, 15 GiB at 1M; GDP state 50 MiB. MTP adds one more attention layer.
