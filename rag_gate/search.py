"""Hybrid search with no dependencies: words (BM25) plus letter groups (cosine).

The letter-group half finds typos and word forms that exact words miss. It
stands in for a real embedding model, so it does not know synonyms.
"""

from __future__ import annotations

import math
import re
from collections import Counter


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def trigrams(text: str) -> list[str]:
    return [padded[i:i + 3] for w in words(text) for padded in [f" {w} "] for i in range(len(padded) - 2)]


class WordIndex:
    """BM25 ranking."""

    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.counts = {i: Counter(words(t)) for i, t in docs.items()}
        self.lengths = {i: c.total() for i, c in self.counts.items()}
        self.mean = sum(self.lengths.values()) / max(1, len(docs)) or 1
        seen = Counter(w for c in self.counts.values() for w in c)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in seen.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> dict[str, float]:
        result = {}
        for doc, count in self.counts.items():
            norm = self.k1 * (1 - self.b + self.b * self.lengths[doc] / self.mean)
            score = sum(self.idf[w] * count[w] * (self.k1 + 1) / (count[w] + norm)
                        for w in set(words(query)) if count[w])
            if score:
                result[doc] = score
        return result


class LetterIndex:
    """Cosine similarity between weighted letter groups."""

    def __init__(self, docs: dict[str, str]) -> None:
        counts = {i: Counter(trigrams(t)) for i, t in docs.items()}
        seen = Counter(g for c in counts.values() for g in c)
        self.idf = {g: math.log(1 + len(docs) / n) for g, n in seen.items()}
        self.vectors = {i: self._vector(c) for i, c in counts.items()}

    def _vector(self, count: Counter[str]) -> dict[str, float]:
        raw = {g: n * self.idf[g] for g, n in count.items() if g in self.idf}
        length = math.sqrt(sum(v * v for v in raw.values())) or 1
        return {g: v / length for g, v in raw.items()}

    def scores(self, query: str) -> dict[str, float]:
        q = self._vector(Counter(trigrams(query)))
        result = {doc: sum(v * vec.get(g, 0) for g, v in q.items()) for doc, vec in self.vectors.items()}
        return {doc: s for doc, s in result.items() if s > 0}


def ranked(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda d: (-scores[d], d))


class HybridSearch:
    MODES = ("hybrid", "words", "letters")

    def __init__(self, docs: dict[str, str], mode: str = "hybrid") -> None:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {', '.join(self.MODES)}")
        self.indexes = []
        if mode != "letters":
            self.indexes.append(WordIndex(docs))
        if mode != "words":
            self.indexes.append(LetterIndex(docs))

    def search(self, query: str, k: int = 3) -> list[str]:
        """Join the rankings by position (reciprocal rank fusion), since raw scores don't compare."""
        fused: Counter[str] = Counter()
        for index in self.indexes:
            for rank, doc in enumerate(ranked(index.scores(query)), 1):
                fused[doc] += 1 / (60 + rank)
        return ranked(fused)[:k]
