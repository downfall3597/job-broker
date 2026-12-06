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


def vector_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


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
        self,
        query: str,
        doc_ids: list[str],
        doc_embeddings: list[list[float]],
        doc_norms: list[float] | None = None,
    ) -> list[tuple[str, float]]:
        """``doc_embeddings`` must already be precomputed (one call to
        ``encode`` over the whole corpus, done once at index-build time) --
        re-embedding every document on every query would defeat the point
        of a bi-encoder.

        ``doc_norms`` lets a caller that holds a fixed, never-changing
        ``doc_embeddings`` (e.g. ``FailureLogRetriever``) pass in each
        document's precomputed L2 norm once, instead of this method
        recomputing all of them from scratch on every single query --
        those norms never change between queries. If omitted, they're
        computed here (still only once per call, not once per document
        pair as a naive per-pair cosine helper would)."""
        (query_vec,) = self.encode([query])
        query_norm = vector_norm(query_vec)
        if doc_norms is None:
            doc_norms = [vector_norm(vec) for vec in doc_embeddings]

        scored = []
        for doc_id, vec, doc_norm in zip(doc_ids, doc_embeddings, doc_norms):
            if query_norm == 0 or doc_norm == 0:
                sim = 0.0
            else:
                dot = sum(x * y for x, y in zip(query_vec, vec))
                sim = dot / (query_norm * doc_norm)
            scored.append((doc_id, sim))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored
