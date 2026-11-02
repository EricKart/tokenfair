"""Split text into chunks before BPE. Merges never cross chunk boundaries."""

from __future__ import annotations

import regex

# The pattern used by OpenAI's cl100k_base (GPT-4). Kept for comparison.
GPT4_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}|"""
    r""" ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

# Same shape as GPT-4, but a "word" also includes combining marks (\p{M}: Indic
# matras, virama, nukta, accents) and ZWNJ/ZWJ, which Indic scripts use inside
# words to control conjuncts. Without this, नमस्ते is cut into नमस / ्त / े.
_WORD = r"[\p{L}\p{M}‌‍]"
_NOT_WORD = r"\p{L}\p{M}\p{N}‌‍"

DEFAULT_PATTERN = (
    rf"""'(?i:[sdmt]|ll|ve|re)|[^\r\n{_NOT_WORD}]?+{_WORD}+|\p{{N}}{{1,3}}|"""
    rf""" ?[^\s{_NOT_WORD}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


class PreTokenizer:
    """Compiled split pattern. ``split(text)`` returns chunks that concatenate to ``text``."""

    def __init__(self, pattern: str = DEFAULT_PATTERN) -> None:
        self.pattern = pattern
        self._compiled = regex.compile(pattern)

    def split(self, text: str) -> list[str]:
        return self._compiled.findall(text)

    def __repr__(self) -> str:
        return f"PreTokenizer(pattern={self.pattern!r})"
