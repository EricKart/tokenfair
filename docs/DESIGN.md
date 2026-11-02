# Design

## The problem

Most LLM tokenizers are byte-level BPE vocabularies trained on English-heavy data.
For other scripts, few merges were learned, so text falls back to near-raw UTF-8
bytes. Devanagari characters are 3 bytes each in UTF-8, so a Hindi word can cost
5-10 tokens where an English word costs 1.

We measure this with two numbers:

- **fertility** — tokens per whitespace-separated word (lower is better)
- **compression** — UTF-8 bytes per token (higher is better)

## Data flow

```
            training                                   inference
            --------                                   ---------
 corpus text                                    input text
     │                                               │
     ▼                                               ▼
 pretokenize.split()  ── chunks ──┐         special-token split
     │                            │                  │
     ▼                            │                  ▼
 count unique chunks              │          pretokenize.split()
 (word → frequency)               │                  │
     │                            │                  ▼
     ▼                            │          per chunk: bytes → apply merges
 trainer: repeatedly merge        │          by rank (lowest rank first),
 most frequent adjacent pair      │          cached per chunk
     │                            │                  │
     ▼                            │                  ▼
 merges: {(a, b) → new_id}  ──────┴────────►    token ids
                                                     │
                                                     ▼
                                             decode: ids → bytes → utf-8
```

## Modules

| module           | responsibility                                                      |
|------------------|---------------------------------------------------------------------|
| `pretokenize.py` | regex patterns that cut text into chunks; BPE never merges across them |
| `bpe.py`         | `Tokenizer`: holds merges + vocab + special tokens; encode/decode/save/load |
| `trainer.py`     | learns merges from chunk frequencies                                |
| `bench.py`       | *(phase 2)* fertility / compression across tokenizers and languages |
| `cli.py`         | `tokenfair train`, `tokenfair encode`, `tokenfair bench`             |

## Trainer algorithm

Naive BPE recounts every pair after every merge: O(merges × corpus).
We instead:

1. Collapse the corpus to **unique chunks with counts** (Zipf's law makes this tiny).
2. Keep a global `pair → count` table and a `pair → {chunk indices}` index.
3. Keep a max-heap of `(−count, pair)` with **lazy invalidation**: when popping,
   if the stored count no longer matches the table, skip it.
4. On merging pair `(a, b)`, visit only the chunks that contain it, subtract the
   old pairs of each chunk, rewrite it, add the new pairs, and push changed pairs.

Each merge costs time proportional to the chunks it touches, not the corpus.

Ties are broken deterministically (smallest pair first) so training is reproducible.

## Pre-tokenization

The GPT-4 (`cl100k`) pattern uses `\p{L}+` for words. Devanagari vowel signs and
virama are category `M` (marks), not `L`, so `नमस्ते दुनिया` gets cut into
`नमस`, `्त`, `े`, ` द`, `ुन`, `िय`, `ा` — seven chunks for two words, and no merge
can ever join them back. tokenfair's default pattern treats `[\p{L}\p{M}]+` as a
word, so each word is one chunk.

For scale: `cl100k_base` encodes "Hello world, how are you?" in 7 tokens and
"नमस्ते दुनिया, आप कैसे हैं?" (same 5 words) in 27.

## Serialization

A single JSON file:

```json
{
  "version": 1,
  "pattern": "...",
  "merges": [[a, b], ...],          // in rank order; merge i creates id 256 + i
  "special_tokens": {"<|endoftext|>": 8000}
}
```

## Roadmap

- **Phase 1 — core**: pretokenizer, BPE encode/decode, fast trainer, save/load, special tokens, tests.
- **Phase 2 — the tax**: `bench` module + CLI, comparison vs tiktoken (`cl100k`, `o200k`) and
  HF tokenizers on FLORES-200 parallel sentences, chart output.
- **Phase 3 — usable**: pretrained Hindi tokenizer, export to HF `tokenizers` JSON, PyPI release.
- **Phase 4 — extension**: add merges on top of an existing tiktoken vocab for a target
  language, keeping the original ids stable.
