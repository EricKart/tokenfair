import random
from collections import Counter

from tokenfair.pretokenize import PreTokenizer
from tokenfair.trainer import count_chunks, learn_merges, merge_pair


def naive_learn_merges(chunk_counts, num_merges, min_frequency=2):
    """Textbook BPE: recount everything every step. Slow but obviously correct."""
    words = {tuple(c.encode("utf-8")): f for c, f in chunk_counts.items()}
    words = [(list(w), f) for w, f in words.items()]
    merges = []
    for i in range(num_merges):
        counts = Counter()
        for w, f in words:
            for p in zip(w, w[1:]):
                counts[p] += f
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        if counts[best] < min_frequency:
            break
        merges.append(best)
        words = [(merge_pair(w, best, 256 + i), f) for w, f in words]
    return merges


def test_merge_pair_non_overlapping():
    assert merge_pair([1, 1, 1, 2], (1, 1), 9) == [9, 1, 2]
    assert merge_pair([1, 2, 1, 2], (1, 2), 9) == [9, 9]


def test_count_chunks():
    counts = count_chunks(["the cat", "the dog"], PreTokenizer())
    assert counts == Counter({"the": 2, " cat": 1, " dog": 1})


def test_first_merge_is_most_frequent_pair():
    merges = learn_merges(Counter({"aaab": 5, "ab": 1}), 1)
    assert merges == [(ord("a"), ord("a"))]


def test_matches_naive_on_random_corpora():
    rng = random.Random(42)
    alphabet = "abcde हिंदी"
    pt = PreTokenizer()
    for _ in range(30):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(50, 400)))
        counts = count_chunks([text], pt)
        assert learn_merges(counts, 60) == naive_learn_merges(counts, 60)


def test_stops_at_min_frequency():
    merges = learn_merges(Counter({"abcdef": 1}), 100)
    assert merges == []
    merges = learn_merges(Counter({"abcdef": 1}), 100, min_frequency=1)
    assert len(merges) == 5
