"""Reciprocal Rank Fusion (RRF): combine rankings from heterogeneous signals.

BM25 scores and cosine similarities (or raw cross-encoder logits) live on
completely different, incomparable scales -- there's no principled way to
add a BM25 score of 8.3 to a cosine similarity of 0.41. RRF sidesteps that
by throwing away each signal's score and using only its *rank*: document
at rank r in a given ranking contributes ``1 / (k + r)`` to that
document's fused score, summed across every ranking it appears in. ``k``
(conventionally 60) softens the contribution of low ranks so the fusion
isn't dominated by whichever signal happens to rank one document #1.
"""
from __future__ import annotations

from collections import defaultdict

RRF_K = 60


def rrf_fuse(
    rankings: list[list[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """``rankings`` is a list of ranked doc_id lists (best first), one per
    signal. Returns every doc_id that appeared in at least one ranking,
    sorted by fused score descending (ties broken by doc_id)."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
