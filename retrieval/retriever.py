"""FailureLogRetriever: loads the failure-log corpus, builds the BM25
index, and lazily wires up the bi-encoder/cross-encoder on first use so
importing this module (or running strategy "bm25") never pays their
~10s model-load cost.

Matching is always against the ``log`` field only -- never ``resolution``.
Matching against the resolution text would leak the answer into the
retrieval signal itself (a query like "how do I fix an OOM" would match
on the word "batch size" in the resolution rather than on the failure
actually described in the log), which defeats the point of the exercise:
given a *new* failure, find *past* failures that looked the same.
"""
from __future__ import annotations

import json
from pathlib import Path

from retrieval.bm25 import BM25Index
from retrieval import bi_encoder as bi_encoder_module
from retrieval import cross_encoder as cross_encoder_module
from retrieval.bi_encoder import BiEncoder, vector_norm
from retrieval.cross_encoder import CrossEncoderRanker
from retrieval.strategies import fuse_two, merge_reranked_shortlist, shortlist_for_rerank

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "failure_logs.jsonl"
DEFAULT_SHORTLIST_SIZE = 15
STRATEGIES = ("bm25", "a", "b", "c")

# Calibrated against data/retrieval_queries.jsonl: the 18 queries with a
# real expected cluster have a top bi-encoder cosine similarity of 0.338
# or higher; 5 of the 6 queries with no relevant failure log in the
# corpus at all score below 0.30 (the 6th, "what is the maintenance
# window for the cluster", scores 0.352 -- a genuine near-miss, see
# docs/RETRIEVAL.md). 0.30 is the threshold that costs that one false
# positive while keeping every true positive, rather than the reverse.
CONFIDENCE_THRESHOLD = 0.30


def load_corpus(path: Path | str) -> dict[str, dict]:
    docs: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            docs[record["id"]] = record
    return docs


class FailureLogRetriever:
    def __init__(
        self,
        data_path: Path | str = DEFAULT_DATA_PATH,
        shortlist_size: int = DEFAULT_SHORTLIST_SIZE,
    ):
        self.docs = load_corpus(data_path)
        self.doc_ids = list(self.docs.keys())
        self.bm25 = BM25Index.build([(doc_id, self.docs[doc_id]["log"]) for doc_id in self.doc_ids])
        self.shortlist_size = shortlist_size

        self._bi_encoder: BiEncoder | None = None
        self._doc_embeddings: list[list[float]] | None = None
        self._doc_norms: list[float] | None = None
        self._cross_encoder: CrossEncoderRanker | None = None

        # Single-slot cache: a ``/search`` request computes a bi-encoder
        # ranking in ``rank()`` (strategies a/c) and then, separately, in
        # ``is_confident_match()`` -- both calls pass the exact same query
        # string, so without this they'd run the same model forward pass
        # twice per request. Keyed by query text; a new query just misses
        # and overwrites it.
        self._bi_rank_cache_query: str | None = None
        self._bi_rank_cache_result: list[tuple[str, float]] | None = None

    @property
    def models_available(self) -> bool:
        return bi_encoder_module.is_available() and cross_encoder_module.is_available()

    def _ensure_bi_encoder(self) -> BiEncoder:
        if self._bi_encoder is None:
            self._bi_encoder = BiEncoder()
        if self._doc_embeddings is None:
            self._doc_embeddings = self._bi_encoder.encode(
                [self.docs[doc_id]["log"] for doc_id in self.doc_ids]
            )
            # Document embeddings never change after this point, so their
            # norms are computed once here rather than recomputed from
            # scratch inside every single call to _bi_rank.
            self._doc_norms = [vector_norm(vec) for vec in self._doc_embeddings]
        return self._bi_encoder

    def _ensure_cross_encoder(self) -> CrossEncoderRanker:
        if self._cross_encoder is None:
            self._cross_encoder = CrossEncoderRanker()
        return self._cross_encoder

    def _bm25_ids(self, query: str) -> list[str]:
        return [doc_id for doc_id, _ in self.bm25.rank(query)]

    def _bi_rank(self, query: str) -> list[tuple[str, float]]:
        if query == self._bi_rank_cache_query and self._bi_rank_cache_result is not None:
            return self._bi_rank_cache_result
        encoder = self._ensure_bi_encoder()
        result = encoder.rank(query, self.doc_ids, self._doc_embeddings, self._doc_norms)
        self._bi_rank_cache_query = query
        self._bi_rank_cache_result = result
        return result

    def _bi_ids(self, query: str) -> list[str]:
        return [doc_id for doc_id, _ in self._bi_rank(query)]

    def confidence(self, query: str) -> float | None:
        """Top bi-encoder cosine similarity for this query -- a bounded,
        cross-query-comparable proxy for "does a relevant failure log
        plausibly exist in the corpus at all", independent of which
        strategy a caller eventually ranks with. None if the bi-encoder
        isn't installed."""
        if not self.models_available:
            return None
        return self._bi_rank(query)[0][1]

    def is_confident_match(self, query: str) -> bool | None:
        score = self.confidence(query)
        return None if score is None else score >= CONFIDENCE_THRESHOLD

    def _cross_rank(self, query: str, candidate_ids: list[str] | None = None) -> list[tuple[str, float]]:
        encoder = self._ensure_cross_encoder()
        ids = candidate_ids if candidate_ids is not None else self.doc_ids
        texts = [self.docs[doc_id]["log"] for doc_id in ids]
        return encoder.rank(query, ids, texts)

    def rank(self, query: str, strategy: str = "c") -> list[tuple[str, float]]:
        """Full ranking (all doc_ids, best first) for one strategy. This
        is what eval.py uses -- ``search`` below just truncates this to
        ``k`` and attaches the document fields."""
        if strategy == "bm25":
            return self.bm25.rank(query)

        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}, expected one of {STRATEGIES}")
        if not self.models_available:
            raise RuntimeError(
                "strategy "
                f"{strategy!r} needs sentence-transformers, which is not "
                "installed -- see requirements-retrieval.txt (strategy "
                "'bm25' works without it)"
            )

        bm25_ids = self._bm25_ids(query)

        if strategy == "a":
            return fuse_two(bm25_ids, self._bi_ids(query))

        if strategy == "b":
            cross_ids = [doc_id for doc_id, _ in self._cross_rank(query)]
            return fuse_two(bm25_ids, cross_ids)

        # strategy == "c": two-stage retrieve-then-rerank
        stage1 = fuse_two(bm25_ids, self._bi_ids(query))
        shortlist_ids = shortlist_for_rerank(stage1, self.shortlist_size)
        reranked = self._cross_rank(query, candidate_ids=shortlist_ids)
        return merge_reranked_shortlist(reranked, stage1)

    def search(self, query: str, k: int = 5, strategy: str = "c") -> list[dict]:
        ranking = self.rank(query, strategy)
        results = []
        for position, (doc_id, score) in enumerate(ranking[:k], start=1):
            doc = self.docs[doc_id]
            results.append(
                {
                    "rank": position,
                    "id": doc_id,
                    "team": doc["team"],
                    "log": doc["log"],
                    "resolution": doc["resolution"],
                    "score": score,
                }
            )
        return results
