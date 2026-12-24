"""Mistral 5 (NemoChonk Nano 95B-A7B and Flash 422B-A24B): vendored from
mlx-vlm. Gated delta products and sparse MQA in turn, a shortcut MoE, three
residual streams, a Pixtral tower.

  architecture/  the vendored model code (NOTICE).
  heads/         its MTP head.
  templates/     the chat template (PROVENANCE.md).
  tokenizer.py   the tokenizer, from the maker's tekken.json.
  chat_template.py  the tool-call dialect: its block and parser.
  vision/        images: the maker's resize and row breaks, the tower.

Design, and what is not built yet: docs/design/mistral5.md.
"""

MANIFEST = {
    "name": "mistral5",
    "architectures": {
        "mistral5": {
            "host": "mlx_lm",
            "model_types": ["mistral5"],
            # read for a release with no Hugging Face tokenizer files
            # (engine/model/loading.load_tokenizer)
            "tokenizer": "knurlogic.engine.families.mistral5.tokenizer:load",
            # what crosses a cut is the three residual streams, and a layer
            # knows its own mixer: nothing to re-index
            "pipeline": {"core": "Mistral5Model"},
            "prefill_chunk": (2048, "Nano, M3 Ultra, 5.5k tokens: 881 tok/s "
                                    "against 749 at 512; a step held 5.3 "
                                    "GiB above rest against 2.2; wider was "
                                    "not measured"),
            # The maker's head is in the trunk's shards (`mtp_*`), read from
            # there; a sidecar in the module's names is read too.
            # capture="norm": the read-out of the residual streams, one
            # stream; the head applies the trunk's final norm to it.
            # cache_semantics="record": every slot is reassigned
            # (caches.check_snapshot_semantics, tests/engine/
            # test_mistral5_mtp.py) and the gated delta product leaves how
            # to rebuild its state at a prefix of the verify (architecture
            # edit 7), so a rejected draft rolls back without a replay.
            # Nano, M3 Ultra, 2026-12-24, 3 prompts of 300 tokens: at 1
            # draft a step 66% accepted (355 of 540), 37-39 tok/s alone
            # and 51 over three rows; at the maker's depth of
            # 3, 43-46 and 62 (prompt chunks 512 and 2048).
            "head": {
                "names": ["mistral5"],
                "head": "knurlogic.engine.families.mistral5.heads.mistral5:"
                        "Mistral5Head",
                "capture": "norm", "draft_cache": "KVCache",
                "cache_semantics": "record", "chain": 3,
                "bundled": ("mtp_",),
                "layout": ("fc", "layers", "norm", "pre_fc_norm_embedding",
                           "pre_fc_norm_hidden"),
            },
        },
    },
    # Both spellings of the tower: the maker's, then the module's own. A
    # tower with any of `trunk_keys` missing is refused as partial.
    "vision": {"build": "knurlogic.engine.families.mistral5.vision:build",
               "architectures": ["mistral5"],
               "signature": {"config": "vision_config",
                             "tower_in_weights": ["vision_encoder.",
                                                  "vision_tower."],
                             "tower_prefixes": [
                                 "vision_encoder.", "vision_tower.",
                                 "pre_mm_projector_norm.", "patch_merger.",
                                 "vision_language_adapter."],
                             "trunk_keys": [
                                 "pre_mm_projector_norm.weight",
                                 "patch_merger.merging_layer.weight",
                                 "vision_language_adapter.w_in.weight",
                                 "vision_language_adapter.w_out.weight"]}},
    # The maker ships no chat template (its encoder is mistral-common's).
    # `marker` is the template's own refusal text: Mistral's earlier models
    # write [MODEL_SETTINGS] too, with other levels.
    "chat_templates": {
        "mistral5": {
            "file": "templates/mistral5.jinja",
            "model_types": ["mistral5"],
            "marker": "reasoning_effort must be low, high or max",
            "parser": "knurlogic.engine.families.mistral5.chat_template:"
                      "PARSER",
            "think": ["[THINK]", "[/THINK]"],
        },
    },
    # The maker's three levels. The default is the model card's and
    # tekken.json's (model_settings_builder.reasoning_effort.default).
    "thinking": {
        "mistral_effort": {
            "detect": {"all": ["[MODEL_SETTINGS]",
                               "reasoning_effort must be low, high or max"]},
            "default": "high",
            "native": [["low", "low", {"reasoning_effort": "low"}],
                       ["high", "high", {"reasoning_effort": "high"}],
                       ["xhigh", "max", {"reasoning_effort": "max"}]],
        },
    },
    # NemoChonk Nano's model card, "Recommended sampling"; the release has no
    # generation_config.json to say it.
    "sampling": {"default": {
        "mistral5": {"temp": 1.0, "top_p": 1.0, "min_p": 0.005}}},
}
