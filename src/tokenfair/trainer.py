"""Learn BPE merges from a corpus.

Instead of recounting every pair after each merge, we keep global pair counts
plus an index of which chunks contain each pair, and only revisit those chunks.
A max-heap with lazy invalidation picks the next merge. See docs/DESIGN.md.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from collections.abc import Iterable

from tokenfair.pretokenize import PreTokenizer

Pair = tuple[int, int]


def count_chunks(texts: Iterable[str], pretokenizer: PreTokenizer) -> Counter[str]:
    """Frequency of every distinct pre-tokenized chunk across ``texts``."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(pretokenizer.split(text))
    return counts


def _pairs(word: list[int]) -> Iterable[Pair]:
    return zip(word, word[1:])


def merge_pair(word: list[int], pair: Pair, new_id: int) -> list[int]:
    out, i, n = [], 0, len(word)
    a, b = pair
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


def learn_merges(
    chunk_counts: Counter[str],
    num_merges: int,
    min_frequency: int = 2,
    first_id: int = 256,
) -> list[Pair]:
    """Return up to ``num_merges`` merges in rank order; merge ``i`` creates id ``first_id + i``.

    Stops early when no pair occurs at least ``min_frequency`` times.
    Ties on count go to the smallest pair, so results are deterministic.
    """
    words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
    freqs = list(chunk_counts.values())

    pair_counts: dict[Pair, int] = defaultdict(int)
    where: dict[Pair, set[int]] = defaultdict(set)
    for idx, (word, freq) in enumerate(zip(words, freqs)):
        for p in _pairs(word):
            pair_counts[p] += freq
            where[p].add(idx)

    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[Pair] = []
    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        count = pair_counts.get(pair, 0)
        if count != -neg:
            continue  # stale heap entry
        if count < min_frequency:
            break

        new_id = first_id + len(merges)
        merges.append(pair)

        touched: set[Pair] = set()
        for idx in where.pop(pair):
            word = words[idx]
            new_word = merge_pair(word, pair, new_id)
            if len(new_word) == len(word):
                continue  # index entry was stale
            freq = freqs[idx]
            for p in _pairs(word):
                pair_counts[p] -= freq
                touched.add(p)
            for p in _pairs(new_word):
                pair_counts[p] += freq
                where[p].add(idx)
                touched.add(p)
            words[idx] = new_word

        for p in touched:
            c = pair_counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                del pair_counts[p]
                where.pop(p, None)

    return merges
