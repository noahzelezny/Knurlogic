# Vendored architecture modules

## mistral5 (package) -- mlx-vlm at 07500b6f9e8e92fd72880dcedec1ddaf5d2a2d92

- from: `mlx_vlm/models/mistral5/` (MIT; no file carries another notice), and
  its tower from `mlx_vlm/models/pixtral/{vision,config}.py`
- registered as `mlx_lm.models.mistral5`, so `..base`, `..cache` and
  `..switch_layers` are mlx-lm's: `create_causal_mask`,
  `QuantizedSwitchLinear` and `_gather_sort` are the same code there.
- not taken here: `processing_mistral5.py` (its image processor is in
  `../vision/`, its template in `../templates/`)
- tests: upstream's own, in tests/engine/test_mistral5_arch.py
- checked: all 60861 tensors of NemoChonk-Nano-95B-A7B-Preview map onto the
  model's 1316 parameters, names and shapes. No real weights have run, so
  pins.json is empty.

### Edits: interface

1. Models return logits, not mlx-vlm's output record; image embeddings come
   in as `input_embeddings`. The unused hidden-state, shared-KV and
   prefill-policy options are gone.
2. `config.py` holds `VisionConfig` and a `to_dict` base over mlx-lm's
   `BaseModelArgs`. `vision.py` holds `rotate_half`; its `sanitize` is gone
   (weights.py lays out the tower's tensors).
3. The short-block recurrence is `engine/gated_delta.recurrence`: mlx-lm's
   Metal kernel (its packed one where the shapes allow), not mlx-vlm's.
4. `GatedDeltaProduct` reads `cache.cache`: mlx-lm's `ArraysCache.state` also
   carries the padding.
5. The compressed-KV branch of `SparseAttention` is gone: KV quantization is
   not offered for this family.
6. The tower is `ImageTower`, not part of `Model`: `sanitize` drops its tensors
   and `weights.tower_weights` lays them out for `../vision/`, which loads it
   apart, so a text-only launch never reads it. `get_input_embeddings` and
   `cached_image_features` went with it. A single image is encoded without
   the mask that keeps images apart (all zeros for one image, and
   patches x patches in size).
7. While a speculative forward records (`cache.spec`,
   engine/mtp/caches.Recording), `GatedDeltaProduct` leaves how to rebuild its
   state at a prefix of a short block: the same recurrence over the prefix.
8. `Linear.to_quantized` gives a `QuantizedLinear` (and the output projection
   its own, in float32) that also runs a short block as single tokens.
   mlx.nn's sums a block another way, so drafts verified on a quantized trunk
   would not be exact.
9. `PackedExperts` asks its `fc2` whether it is cut in parts, not the config:
   a VQ artifact's runtime puts its own switch linear there, and it is called
   whole.

14. `LanguageModel.prefill_span` tells the memory guard what a prefill chunk
    reads: at most 2048 keys a query plus ctx / 64 (Nano) or ctx / 32 (Flash)
    for the indexer. Measured on one sparse MQA at released widths
    (tests/engine/test_mistral5_split.py); at a chunk of 128 and 1M tokens
    only the guard's floor covers the transient.
15. `sanitize` drops the `mtp_*` tensors under either spelling of the trunk.
16. `quantized_rows.py` (not upstream's; its arithmetic is mlx 0.32.3's
    `qmv_fast`, MIT): the short block of edit 8 in one pass over an affine
    matrix of 4, 6 or 8 bits, with the bits of single tokens. Other shapes and
    modes keep edit 8's row each.
17. `Mistral5Model` starts a decode step's layers on the GPU a few at a time
    (`START_EVERY`) while it builds the rest. The arithmetic is the same.

### Edits: arithmetic, to compute what the maker computes

Each is in docs/design/mistral5-audit.md under its number.

10. M3: the indexer's LayerNorms and score product are float32.
11. M4: all bf16 attention rounds the probabilities before V
    (`rounded_attention` in place of `_single_tile_attention` and MLX's
    attention), 32 queries a tile.
12. M5: the short-block recurrence takes unrounded unit q, k and scaled q.
13. M6, M7: an absent config key means what the maker means, and a setting
    this code does not compute is refused by name.
