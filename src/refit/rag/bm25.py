"""Pure-Python Okapi BM25 index with metadata pre-filtering."""

import math
import re
from collections import Counter

from pydantic import BaseModel, Field

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric and split snake_case terms."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if "_" in raw:
            tokens.extend(part for part in raw.split("_") if len(part) >= 2)
    return tokens


class BM25Document(BaseModel):
    """Document stored in the BM25 index."""

    doc_id: str
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)


class BM25Index:
    """In-memory Okapi BM25 scorer supporting metadata pre-filtering."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, BM25Document] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}

    def upsert(self, docs: list[BM25Document]) -> None:
        """Insert or update documents in the BM25 index."""
        for doc in docs:
            tokens = tokenize(doc.text)
            self._docs[doc.doc_id] = doc
            self._term_freqs[doc.doc_id] = Counter(tokens)
            self._doc_lengths[doc.doc_id] = len(tokens)

    def clear(self) -> None:
        """Remove all documents from the index."""
        self._docs.clear()
        self._term_freqs.clear()
        self._doc_lengths.clear()

    def search(
        self,
        query: str,
        top_k: int = 10,
        where: dict[str, str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return up to top_k (doc_id, score) pairs matching optional metadata filter."""
        candidates = [
            doc_id
            for doc_id, doc in self._docs.items()
            if where is None or all(doc.metadata.get(k) == v for k, v in where.items())
        ]
        if not candidates:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        n_docs = len(candidates)
        avg_dl = sum(self._doc_lengths[d] for d in candidates) / n_docs
        if avg_dl == 0.0:
            return []

        doc_freq: Counter[str] = Counter()
        for doc_id in candidates:
            tf_map = self._term_freqs[doc_id]
            for term in set(query_terms):
                if tf_map[term] > 0:
                    doc_freq[term] += 1

        scored: list[tuple[str, float]] = []
        for doc_id in candidates:
            tf_map = self._term_freqs[doc_id]
            dl = self._doc_lengths[doc_id]
            score = 0.0
            for term in query_terms:
                tf = tf_map[term]
                if tf == 0:
                    continue
                df = doc_freq[term]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((doc_id, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
