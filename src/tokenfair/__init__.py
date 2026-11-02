"""tokenfair: byte-level BPE that doesn't overcharge non-English languages."""

__version__ = "0.1.0.dev0"

from tokenfair.bpe import Tokenizer
from tokenfair.pretokenize import DEFAULT_PATTERN, GPT4_PATTERN, PreTokenizer

__all__ = ["DEFAULT_PATTERN", "GPT4_PATTERN", "PreTokenizer", "Tokenizer"]
