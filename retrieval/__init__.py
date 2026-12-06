"""Semantic search over ML job failure logs.

Three composable retrieval strategies, all built on the same hand-rolled
BM25 index:

- ``a`` — BM25 + bi-encoder, fused with Reciprocal Rank Fusion (RRF).
- ``b`` — BM25 + cross-encoder (scored over the whole corpus), fused with RRF.
- ``c`` — two-stage retrieve-then-rerank: strategy ``a``'s fused list picks
  a shortlist, then a cross-encoder reorders just that shortlist.

See ``docs/RETRIEVAL.md`` for why each choice was made and how the three
compare empirically on the sample data.
"""
