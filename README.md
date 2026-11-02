# tokenfair

If you've ever sent Hindi text to GPT-4 and looked at the bill, you've paid the **tokenizer tax**.

The tokenizers behind most LLMs were trained mostly on English. A sentence in English might be 10 tokens; the same sentence in Hindi, Tamil or Bengali can easily be 40+. That means you pay more per request, wait longer for responses, and fit less into the context window — for the same meaning.

tokenfair is my attempt to measure that tax properly and build tokenizers that don't charge it.

> **Status:** early, actively being built. The API below works; numbers and pretrained tokenizers are coming.

## What it does

- **Byte-level BPE** — the same family of algorithm GPT-4 and Llama use. It never produces an "unknown" token; any text round-trips exactly.
- **A fast trainer** — pair counts are updated incrementally after each merge instead of re-scanning the corpus, so training on real-sized corpora doesn't take all day.
- **Script-aware splitting** — GPT-4's split regex breaks Indic words apart at vowel signs (matras) and viramas. tokenfair keeps them together so merges can learn real syllables.
- **Benchmarks** *(in progress)* — compare any tokenizer against tiktoken / Hugging Face ones on tokens-per-word, per language.

## Quick start

```bash
pip install -e .
```

```python
from tokenfair import Tokenizer

text = open("my_corpus.txt", encoding="utf-8").read()

tok = Tokenizer.train(text, vocab_size=8000)
ids = tok.encode("नमस्ते दुनिया, hello world!")
print(ids)
print(tok.decode(ids))          # exactly the input back

tok.save("hindi.tokenizer.json")
tok = Tokenizer.load("hindi.tokenizer.json")
```

## Why not just use sentencepiece / tiktoken?

You should, for most things — they're excellent. tokenfair exists for two narrower reasons:

1. To give an honest, reproducible answer to *"how much more does my language cost on model X?"*
2. To make it easy to train a byte-level BPE vocabulary for an under-served language, with a pre-tokenizer that actually respects that language's script.

## Project layout

```
src/tokenfair/
  pretokenize.py   splitting text into chunks before BPE
  bpe.py           the Tokenizer: encode / decode / save / load
  trainer.py       learning merges from a corpus
tests/             pytest suite
docs/DESIGN.md     how it works and where it's going
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
