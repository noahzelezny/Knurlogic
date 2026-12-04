"""engine/audio/bpe.py on the vendored multilingual.tiktoken: Whisper's
tokenizer without tiktoken -- the ids it gives for known text, round
trips over several scripts, the special tokens upstream lists, and the
refusal of a split it does not implement."""

import pytest

from knurlogic.engine.audio import bpe
from knurlogic.engine.audio.whisper.architecture.tokenizer import (
    get_encoding,
    get_tokenizer,
)


@pytest.fixture(scope="module")
def tok():
    # whisper-large-v3(-turbo): n_vocab 51866, 100 languages
    return get_tokenizer(True, num_languages=100, language="en",
                         task="transcribe")


def test_known_text_gives_whispers_ids(tok):
    # tiktoken's ids for these, as every Whisper port prints them
    assert tok.encode(" Hello world") == [2425, 1002]
    assert tok.encode(" Hello world, it's 2026!") == [
        2425, 1002, 11, 309, 311, 945, 10880, 0]


@pytest.mark.parametrize("text", [
    " Hello world, it's 2026!",
    " Ünïcødé naïve café",
    " 日本語のテキスト",
    " Привет, мир",
    "  two   spaces\tand a tab\n",
    " ♪♪ (laughs) -- 'quoted'",
])
def test_decode_inverts_encode(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_special_tokens_are_upstreams(tok):
    enc = tok.encoding
    assert enc.eot_token == 50257 == tok.eot
    assert tok.sot == 50258
    assert tok.sot_sequence == (50258, 50259, 50360)   # sot, <|en|>, transcribe
    assert tok.no_timestamps == 50364 and tok.timestamp_begin == 50365
    assert enc.encode_single_token("<|30.00|>") == 50365 + 1500
    assert "<|nospeech|>" in enc.special_tokens_set


def test_a_timestamp_decodes_only_with_timestamps(tok):
    ids = [tok.timestamp_begin, *tok.encode(" hi"), tok.timestamp_begin + 50]
    assert tok.decode(ids) == " hi"
    assert tok.decode_with_timestamps(ids) == "<|0.00|> hi<|1.00|>"


def test_a_partial_character_decodes_as_the_replacement_char(tok):
    """split_tokens_on_unicode relies on tiktoken's errors="replace"."""
    lead = tok.encoding.encode_single_token(b"\xe8")    # a 3-byte lead
    assert tok.decode([*tok.encode(" a"), lead]) == " a�"


def test_non_speech_tokens_are_found(tok):
    assert len(tok.non_speech_tokens) > 50


def test_another_split_is_refused():
    with pytest.raises(ValueError, match="GPT-2"):
        bpe.Encoding(name="x", explicit_n_vocab=1, pat_str=r"\w+",
                     mergeable_ranks={b"a": 0}, special_tokens={})


def test_the_vocab_size_is_checked():
    with pytest.raises(ValueError, match="not 3"):
        bpe.Encoding(name="x", explicit_n_vocab=3, pat_str=bpe.GPT2_PATTERN,
                     mergeable_ranks={b"a": 0}, special_tokens={"<|e|>": 1})


def test_the_english_only_encoding_loads():
    enc = get_encoding("gpt2")
    assert enc.decode(enc.encode(" Hello")) == " Hello"
