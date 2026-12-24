"""Mistral 5's tokenizer, built from the maker's `tekken.json`: the release
ships no Hugging Face tokenizer files. The conversion is transformers' own;
this adds the normalizer that keeps a control token written in a message as
the text it is.
"""
from __future__ import annotations

from pathlib import Path

TEKKEN = "tekken.json"
#: what is written after a `[` or `<` so that no control token matches: the
#: word joiner (templates/mistral5.jinja) and the zero-width space
#: (engine/runtime/prompt.neutralize). Control tokens are matched before the
#: normalizer runs, so taking these out leaves the text's own characters.
JOINERS = ("\u2060", "\u200b")


def load(path, eos_token_ids: int | list[int] | None = None):
    """The tokenizer of the folder `path`, wrapped as mlx-lm's
    `load_tokenizer(path, eos_token_ids=...)` wraps one. Its chat template,
    thinking markers and tool parser are `engine.templates.install`'s."""
    from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper
    from tokenizers import normalizers
    from transformers import PreTrainedTokenizerFast
    from transformers.integrations.mistral import MistralConverter

    backend = MistralConverter(
        vocab_file=str(Path(path) / TEKKEN)).converted()
    backend.normalizer = normalizers.Sequence(
        [normalizers.Replace(opener + joiner, opener)
         for joiner in JOINERS for opener in "[<"])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, name_or_path=str(path),
        bos_token="<s>", eos_token="</s>", pad_token="<pad>",
        unk_token="<unk>", padding_side="left",
        clean_up_tokenization_spaces=False,
        model_input_names=["input_ids", "attention_mask"])
    ends = [eos_token_ids] if isinstance(eos_token_ids, int) else eos_token_ids
    return TokenizerWrapper(tokenizer, BPEStreamingDetokenizer,
                            eos_token_ids=ends)
