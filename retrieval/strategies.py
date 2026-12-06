"""Pure fusion/shortlisting logic for strategies A, B and C.

Deliberately kept free of any model or corpus access -- everything here
takes already-computed rankings (plain lists/tuples of doc_ids) and
returns a new ranking, so it's testable with synthetic data and doesn't
need sentence-transformers installed at all. ``retriever.py`` is the
thing that actually calls BM25/the bi-encoder/the cross-encoder and hands
their output to these functions.
"""
from __future__ import annotations

from retrieval.fusion import rrf_fuse


def fuse_two(ranking_a: list[str], ranking_b: list[str]) -> list[tuple[str, float]]:
    """Strategy A (BM25 + bi-encoder) and strategy B (BM25 + cross-encoder
    over the whole corpus) are both just this: two id-rankings, fused with
    RRF."""
    return rrf_fuse([ranking_a, ranking_b])


def shortlist_for_rerank(fused_ranking: list[tuple[str, float]], size: int) -> list[str]:
    """Strategy C's stage 1: take the top ``size`` doc_ids from an already
    -fused ranking to hand to the (expensive-per-document) cross-encoder."""
    return [doc_id for doc_id, _ in fused_ranking[:size]]


def merge_reranked_shortlist(
    shortlist_reranked: list[tuple[str, float]],
    fallback_ranking: list[tuple[str, float]],
) -> list[tuple[str, float]]:
    """Strategy C's stage 2 result: the cross-encoder's reordering of the
    shortlist wins outright (its scores dominate the final order), then
    whatever didn't make the shortlist is appended afterwards in its
    original stage-1 order -- so the result still has an entry for every
    document the fallback ranking covered, in case a caller asks for more
    results than the shortlist size."""
    reranked_ids = {doc_id for doc_id, _ in shortlist_reranked}
    rest = [
        (doc_id, score)
        for doc_id, score in fallback_ranking
        if doc_id not in reranked_ids
    ]
    return list(shortlist_reranked) + rest
