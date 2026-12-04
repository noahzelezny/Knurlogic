"""Whisper's byte-level BPE in plain Python, read from a `.tiktoken` file.

The vendored Whisper tokenizer (whisper/architecture/tokenizer.py) was
written over `tiktoken.Encoding`, which is not a knurlogic dependency.
This is the part of that class it uses, on the same rank file:
decoding is a rank lookup, encoding (the initial prompt, the tokenizer's
non-speech symbol table) is GPT-2's split then lowest-rank-first merges.

The split differs from tiktoken's in one place: its pattern uses `\\p{L}`
and `\\p{N}`, which the stdlib `re` does not have. Letters are `[^\\W\\d_]`
and numbers `\\d`, so a non-decimal numeral (a superscript, a Roman
numeral) is split with letters rather than apart. Only a prompt
carrying one encodes differently; decoding never does.
"""

from __future__ import annotations

import re
from functools import lru_cache

#: GPT-2's pre-tokenizer as tiktoken writes it (what tokenizer.py passes).
GPT2_PATTERN = (r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+"""
                r"""| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

#: The same split in stdlib `re` (the module docstring says where it
#: differs).
_SPLIT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+"""
                    r"""| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""")


class Encoding:
    """The subset of `tiktoken.Encoding` Whisper's tokenizer calls:
    `encode`, `decode`, `encode_single_token`, `special_tokens_set` and
    `eot_token`. Special tokens are not recognised inside encoded text:
    the prompt is plain text."""

    def __init__(self, *, name: str, explicit_n_vocab: int, pat_str: str,
                 mergeable_ranks: dict[bytes, int],
                 special_tokens: dict[str, int]):
        if pat_str != GPT2_PATTERN:
            raise ValueError(f"{name}: only GPT-2's split is implemented")
        if len(mergeable_ranks) + len(special_tokens) != explicit_n_vocab:
            raise ValueError(f"{name}: {len(mergeable_ranks)} ranks and "
                             f"{len(special_tokens)} special tokens are "
                             f"not {explicit_n_vocab}")
        self.name = name
        self._ranks = mergeable_ranks
        self._special = dict(special_tokens)
        self._bytes = {r: b for b, r in mergeable_ranks.items()}
        self._bytes.update((r, s.encode()) for s, r in special_tokens.items())
        self._piece = lru_cache(maxsize=65536)(self._encode_piece)

    @property
    def special_tokens_set(self) -> set[str]:
        return set(self._special)

    @property
    def eot_token(self) -> int:
        return self._special["<|endoftext|>"]

    def encode_single_token(self, text: str | bytes) -> int:
        """The id of one whole token: a special token's text or a rank's
        bytes; KeyError when it is not one token."""
        if isinstance(text, str) and text in self._special:
            return self._special[text]
        return self._ranks[text.encode() if isinstance(text, str) else text]

    def encode(self, text: str) -> list[int]:
        """`text`'s token ids, as tiktoken's encode_ordinary gives them."""
        out: list[int] = []
        for piece in _SPLIT.findall(text):
            out.extend(self._piece(piece.encode()))
        return out

    def decode(self, tokens: list[int], errors: str = "replace") -> str:
        """The text of `tokens`; bytes that are not whole UTF-8 characters
        become U+FFFD (tiktoken's default), which split_tokens_on_unicode
        relies on."""
        return b"".join(self._bytes[t] for t in tokens).decode(
            "utf-8", errors=errors)

    def _encode_piece(self, piece: bytes) -> tuple[int, ...]:
        """One pre-token: whole if it is a rank, else its bytes merged pair
        by pair, the lowest-ranked pair first (tiktoken's
        byte_pair_encode)."""
        if piece in self._ranks:
            return (self._ranks[piece],)
        parts = [piece[i:i + 1] for i in range(len(piece))]
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = self._ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return tuple(self._ranks[p] for p in parts)
