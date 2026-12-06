"""Hand-rolled BM25 (Okapi) lexical ranking.

Not using a library (e.g. rank_bm25) on purpose: this corpus is 59
documents, performance is a non-issue, and being able to derive and
explain every term of the scoring formula live is worth more here than
a dependency. Standard Robertson/Sparck-Jones BM25 with the "+1" IDF
variant (keeps IDF non-negative even for terms in >50% of documents).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from retrieval.normalize import tokenize

K1 = 1.5
B = 0.75


@dataclass
class BM25Index:
    """BM25 index over a fixed set of (doc_id, text) pairs."""

    doc_ids: list[str] = field(default_factory=list)
    doc_freqs: list[Counter] = field(default_factory=list)  # term -> count, per doc
    doc_lengths: list[int] = field(default_factory=list)
    avg_doc_length: float = 0.0
    idf: dict[str, float] = field(default_factory=dict)
    k1: float = K1
    b: float = B

    @classmethod
    def build(cls, documents: list[tuple[str, str]], k1: float = K1, b: float = B) -> "BM25Index":
        """``documents`` is a list of (doc_id, raw_text) pairs."""
        doc_ids: list[str] = []
        doc_freqs: list[Counter] = []
        doc_lengths: list[int] = []
        df: Counter = Counter()  # term -> number of docs containing it

        for doc_id, text in documents:
            tokens = tokenize(text)
            counts = Counter(tokens)
            doc_ids.append(doc_id)
            doc_freqs.append(counts)
            doc_lengths.append(len(tokens))
            for term in counts:
                df[term] += 1

        n_docs = len(doc_ids)
        avg_len = sum(doc_lengths) / n_docs if n_docs else 0.0

        idf: dict[str, float] = {}
        for term, n_t in df.items():
            idf[term] = math.log((n_docs - n_t + 0.5) / (n_t + 0.5) + 1.0)

        return cls(
            doc_ids=doc_ids,
            doc_freqs=doc_freqs,
            doc_lengths=doc_lengths,
            avg_doc_length=avg_len,
            idf=idf,
            k1=k1,
            b=b,
        )

    def score(self, query: str, doc_index: int) -> float:
        """Public single-document scoring entry point. Tokenizes ``query``
        itself, so this is the right thing to call standalone (e.g. the
        docs' "inspect bm25.score directly" debugging path) -- ``rank()``
        below tokenizes once and calls ``_score_terms`` instead, to avoid
        re-tokenizing the same query string once per document."""
        return self._score_terms(tokenize(query), doc_index)

    def _score_terms(self, query_terms: list[str], doc_index: int) -> float:
        freqs = self.doc_freqs[doc_index]
        doc_len = self.doc_lengths[doc_index]
        total = 0.0
        for term in query_terms:
            f = freqs.get(term, 0)
            if f == 0:
                continue
            idf = self.idf.get(term, 0.0)
            denom = f + self.k1 * (1 - self.b + self.b * doc_len / (self.avg_doc_length or 1))
            total += idf * (f * (self.k1 + 1)) / denom
        return total

    def rank(self, query: str) -> list[tuple[str, float]]:
        """Every doc_id in the index, sorted by BM25 score descending
        (ties broken by doc_id for determinism). Includes zero-score docs
        so this is a total ranking, not just the matches -- callers that
        only want matches should filter on score > 0 themselves."""
        query_terms = tokenize(query)
        scored = [
            (doc_id, self._score_terms(query_terms, i))
            for i, doc_id in enumerate(self.doc_ids)
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored
