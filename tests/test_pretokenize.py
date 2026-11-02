import random

import pytest

from tokenfair.pretokenize import GPT4_PATTERN, PreTokenizer

SAMPLES = [
    "Hello world, how are you?",
    "नमस्ते दुनिया, आप कैसे हैं?",
    "வணக்கம் உலகம்",
    "হ্যালো বিশ্ব",
    "I'm fine, they've gone. 12345 apples!!",
    "mixed हिंदी and English 2026 में",
    "  leading and trailing  \n\n tabs\tand\r\nnewlines ",
    "emoji 👋🏽 and accents: café naïve",
    "क्‍ष zwj and न्‌ज़ zwnj",
    "",
]


@pytest.mark.parametrize("text", SAMPLES)
def test_split_is_lossless(text):
    assert "".join(PreTokenizer().split(text)) == text


def test_lossless_on_random_unicode():
    rng = random.Random(0)
    pools = [
        "abc XYZ'.,!?\n\t 0123",
        "अआइकखगघ्ािीुूेैोौंःँ़०१२",
        "‌‍",
        "👋🏽😀",
    ]
    alphabet = "".join(pools)
    pt = PreTokenizer()
    for _ in range(500):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert "".join(pt.split(text)) == text


def test_hindi_words_stay_whole():
    assert PreTokenizer().split("नमस्ते दुनिया") == ["नमस्ते", " दुनिया"]


def test_gpt4_pattern_breaks_hindi_words():
    # documents the bug we're fixing
    chunks = PreTokenizer(GPT4_PATTERN).split("नमस्ते दुनिया")
    assert len(chunks) > 2


def test_english_matches_gpt4():
    text = "I'm fine, they've gone. 12345 apples!!\n\n  ok"
    assert PreTokenizer().split(text) == PreTokenizer(GPT4_PATTERN).split(text)
