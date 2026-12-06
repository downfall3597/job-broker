"""Bi-encoder wrapper: independent embedding + cosine similarity.

Each document and the query are embedded *separately* (no cross-attention
between them) -- that's what makes a bi-encoder cheap to scale: corpus
embeddings are computed once and reused for every query, and a new query
only costs one forward pass plus a dot-product against however many
documents there are.

``sentence-transformers`` is an optional dependency (see
``requirements-retrieval.txt``). If it isn't installed, ``is_available()``
returns False and strategies that need it should fall back to a
BM25-only ranking rather than crash -- this keeps the Job Broker's own
test suite (which doesn't need any of this) free of a heavy dependency.
"""
from __future__ import annotations

import math

try:
    from sentence_transformers import SentenceTransformer

    _IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - exercised only when the dep is missing
    SentenceTransformer = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def is_available() -> bool:
    return _IMPORT_ERROR is None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class BiEncoder:
    """Lazy-loads the model on first use (not at import time) -- importing
    ``retrieval`` should never pay the ~10s model-load cost, only actually
    searching with a strategy that needs it should."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        if not is_available():
            raise RuntimeError(
                "sentence-transformers is not installed; "
                "see requirements-retrieval.txt"
            ) from _IMPORT_ERROR
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    def _load(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(list(texts), convert_to_numpy=True)
        return [v.tolist() for v in vectors]

    def rank(
        self, query: str, doc_ids: list[str], doc_embeddings: list[list[float]]
    ) -> list[tuple[str, float]]:
        """``doc_embeddings`` must already be precomputed (one call to
        ``encode`` over the whole corpus, done once at index-build time) --
        re-embedding every document on every query would defeat the point
        of a bi-encoder."""
        (query_vec,) = self.encode([query])
        scored = [
            (doc_id, _cosine(query_vec, vec))
            for doc_id, vec in zip(doc_ids, doc_embeddings)
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored
