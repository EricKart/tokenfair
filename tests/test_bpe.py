import pytest

from tokenfair import Tokenizer
from tokenfair.pretokenize import PreTokenizer
from tokenfair.trainer import merge_pair

CORPUS = (
    "नमस्ते दुनिया। आप कैसे हैं? मैं ठीक हूँ। भारत एक विशाल देश है। "
    "हिंदी भारत में सबसे ज़्यादा बोली जाने वाली भाषा है। "
    "Hello world. How are you? I am fine. India is a large country. "
) * 20

SAMPLES = [
    "",
    "नमस्ते दुनिया",
    "something never seen: zebra क़्ज़ 👋🏽 \n\t 1234567",
    "<|endoftext|> inside text",
]


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train(CORPUS, vocab_size=400, special_tokens=["<|endoftext|>"])


@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_untrained_tokenizer_is_raw_bytes():
    tok = Tokenizer([])
    assert tok.encode("hé") == list("hé".encode("utf-8"))
    assert tok.vocab_size == 256


def test_training_compresses(tok):
    text = "नमस्ते दुनिया। भारत एक विशाल देश है।"
    assert len(tok.encode(text)) < len(text.encode("utf-8")) / 3


def test_encode_matches_sequential_merges(tok):
    # rank-ordered greedy encoding must equal replaying merges in training order
    for chunk in PreTokenizer().split(CORPUS[:300]):
        ids = list(chunk.encode("utf-8"))
        for i, pair in enumerate(tok.merges):
            ids = merge_pair(ids, pair, 256 + i)
        assert tok.encode(chunk) == ids


def test_vocab_size(tok):
    assert tok.vocab_size <= 400
    assert tok.special_tokens["<|endoftext|>"] == 256 + len(tok.merges)


def test_special_tokens_are_plain_text_by_default(tok):
    eot = tok.special_tokens["<|endoftext|>"]
    assert eot not in tok.encode("a <|endoftext|> b")
    assert tok.encode("a <|endoftext|> b", allowed_special="all").count(eot) == 1
    assert eot in tok.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})


def test_unknown_allowed_special_raises(tok):
    with pytest.raises(ValueError):
        tok.encode("x", allowed_special={"<|nope|>"})


def test_decode_partial_utf8(tok):
    ids = list("न".encode("utf-8"))[:2]
    assert tok.decode(ids) == "�"
    assert tok.decode_bytes(ids) == "न".encode("utf-8")[:2]


def test_decode_unknown_id(tok):
    with pytest.raises(ValueError):
        tok.decode([10**9])


def test_save_load(tok, tmp_path):
    path = tmp_path / "t.tokenizer.json"
    tok.save(path)
    loaded = Tokenizer.load(path)
    assert loaded.merges == tok.merges
    assert loaded.special_tokens == tok.special_tokens
    for text in SAMPLES:
        assert loaded.encode(text, allowed_special="all") == tok.encode(text, allowed_special="all")


def test_special_id_collision_rejected():
    with pytest.raises(ValueError):
        Tokenizer([(97, 98)], special_tokens={"<x>": 256})


def test_vocab_too_small():
    with pytest.raises(ValueError):
        Tokenizer.train("abc", vocab_size=256, special_tokens=["<x>"])
