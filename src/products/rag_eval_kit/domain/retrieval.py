"""A small BM25 index: the same fair baseline for every way of splitting documents."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from math import log

STOP = set(
    """a an and are as at be by can do does for from how i if in is it my of on or that the this to was what when
where which who will with you your""".split()
)
WORD = re.compile(r"\w+")
K1, B = 1.5, 0.75


def tokens(text: str) -> list[str]:
    """Words that carry meaning, without a plural s."""
    words = WORD.findall(text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in STOP]


class BM25:
    def __init__(self, texts: Sequence[str]):
        counts = [Counter(tokens(t)) for t in texts]
        lengths = [c.total() for c in counts]
        average = sum(lengths) / len(lengths) if any(lengths) else 1
        frequency = Counter(w for c in counts for w in c)
        self._postings: defaultdict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, words in enumerate(counts):
            norm = K1 * (1 - B + B * lengths[i] / average)
            for word, n in words.items():
                rarity = log(1 + (len(texts) - frequency[word] + 0.5) / (frequency[word] + 0.5))
                self._postings[word].append((i, rarity * n * (K1 + 1) / (n + norm)))

    def search(self, query: str) -> list[int]:
        """Positions of all texts that share a word with the query, best first."""
        scores: defaultdict[int, float] = defaultdict(float)
        for word in tokens(query):
            for i, score in self._postings.get(word, ()):
                scores[i] += score
        return sorted(scores, key=lambda i: (-scores[i], i))
