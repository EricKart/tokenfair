"""The Tokenizer: byte-level BPE encode / decode / train / save / load."""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Literal

import regex

from tokenfair.pretokenize import DEFAULT_PATTERN, PreTokenizer
from tokenfair.trainer import Pair, count_chunks, learn_merges, merge_pair

FORMAT_VERSION = 1
_CACHE_LIMIT = 100_000


class Tokenizer:
    """Byte-level BPE tokenizer.

    Ids 0-255 are raw bytes, then one id per merge in rank order, then special tokens.
    """

    def __init__(
        self,
        merges: list[Pair],
        pattern: str = DEFAULT_PATTERN,
        special_tokens: dict[str, int] | None = None,
    ) -> None:
        self.merges = list(merges)
        self.pretokenizer = PreTokenizer(pattern)
        self.ranks: dict[Pair, int] = {p: i for i, p in enumerate(self.merges)}

        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]

        self.special_tokens = dict(special_tokens or {})
        first_special = 256 + len(self.merges)
        for tok, i in self.special_tokens.items():
            if i < first_special:
                raise ValueError(f"special token {tok!r} id {i} collides with the merge vocab")
        self._special_ids = {i: tok for tok, i in self.special_tokens.items()}
        self._cache: dict[str, list[int]] = {}

    @property
    def pattern(self) -> str:
        return self.pretokenizer.pattern

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    # ---- training -------------------------------------------------------

    @classmethod
    def train(
        cls,
        texts: str | Iterable[str],
        vocab_size: int,
        special_tokens: Collection[str] = (),
        pattern: str = DEFAULT_PATTERN,
        min_frequency: int = 2,
    ) -> Tokenizer:
        """Learn a tokenizer with at most ``vocab_size`` ids (bytes + merges + specials)."""
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError("vocab_size must be at least 256 + number of special tokens")
        if isinstance(texts, str):
            texts = [texts]
        counts = count_chunks(texts, PreTokenizer(pattern))
        merges = learn_merges(counts, num_merges, min_frequency=min_frequency)
        first_special = 256 + len(merges)
        specials = {tok: first_special + i for i, tok in enumerate(special_tokens)}
        return cls(merges, pattern=pattern, special_tokens=specials)

    # ---- encoding -------------------------------------------------------

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            best = min(zip(ids, ids[1:]), key=lambda p: ranks.get(p, float("inf")))
            rank = ranks.get(best)
            if rank is None:
                break
            ids = merge_pair(ids, best, 256 + rank)
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode ignoring special tokens entirely."""
        out: list[int] = []
        for chunk in self.pretokenizer.split(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(
        self,
        text: str,
        allowed_special: Literal["all", "none"] | Collection[str] = "none",
    ) -> list[int]:
        """Encode ``text``. Special tokens are only recognised if listed in ``allowed_special``.

        The default treats e.g. ``<|endoftext|>`` in user input as plain text, so
        untrusted text can't inject control tokens.
        """
        if allowed_special == "all":
            allowed = set(self.special_tokens)
        elif allowed_special == "none":
            allowed = set()
        else:
            allowed = set(allowed_special)
            unknown = allowed - self.special_tokens.keys()
            if unknown:
                raise ValueError(f"unknown special tokens: {sorted(unknown)}")
        if not allowed:
            return self.encode_ordinary(text)

        # longest first so overlapping specials resolve to the longer one
        split = "(" + "|".join(regex.escape(t) for t in sorted(allowed, key=len, reverse=True)) + ")"
        out: list[int] = []
        for i, part in enumerate(regex.split(split, text)):
            if i % 2:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    # ---- decoding -------------------------------------------------------

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        parts = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in self._special_ids:
                parts.append(self._special_ids[i].encode("utf-8"))
            else:
                raise ValueError(f"unknown token id {i}")
        return b"".join(parts)

    def decode(self, ids: Iterable[int]) -> str:
        """Decode ids to text. Incomplete UTF-8 sequences become U+FFFD."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ---- persistence ----------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "pattern": self.pattern,
            "merges": [list(p) for p in self.merges],
            "special_tokens": self.special_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Tokenizer:
        if data.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer format version: {data.get('version')}")
        return cls(
            merges=[tuple(p) for p in data["merges"]],
            pattern=data["pattern"],
            special_tokens=data["special_tokens"],
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self) -> str:
        return f"Tokenizer(vocab_size={self.vocab_size}, special_tokens={len(self.special_tokens)})"

