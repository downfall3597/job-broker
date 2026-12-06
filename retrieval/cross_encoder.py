"""Cross-encoder wrapper: joint query-document scoring.

Unlike a bi-encoder, a cross-encoder feeds the (query, document) pair
through the model *together*, so it can attend across the two texts --
generally more accurate at judging relevance, but it costs one model
call per (query, document) pair, every time, with no reusable per-document
embedding. That's O(N) model calls per query, which doesn't scale to a
large corpus -- but at this corpus's size (59 documents) it's trivial
(well under a second), so strategy ``b`` scores the *entire* corpus with
it directly, and strategy ``c`` only uses it to rerank an already-small
shortlist, which is the version of this pattern that does scale.

The model (``cross-encoder/ms-marco-MiniLM-L-6-v2``) returns a raw,
unbounded logit, not a probability -- e.g. a confidently-irrelevant pair
scored -11.37 in testing, not something near 0. A sigmoid turns that into
a 0-1 "confidence" for display/thresholding; ranking itself only needs
the raw score order, so it's used directly wherever only an order matters.
"""
from __future__ import annotations

import math

try:
    from sentence_transformers import CrossEncoder as _CrossEncoder

    _IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - exercised only when the dep is missing
    _CrossEncoder = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def is_available() -> bool:
    return _IMPORT_ERROR is None


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderRanker:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        if not is_available():
            raise RuntimeError(
                "sentence-transformers is not installed; "
                "see requirements-retrieval.txt"
            ) from _IMPORT_ERROR
        self.model_name = model_name
        self._model: _CrossEncoder | None = None

    def _load(self) -> _CrossEncoder:
        if self._model is None:
            self._model = _CrossEncoder(self.model_name)
        return self._model

    def rank(self, query: str, doc_ids: list[str], doc_texts: list[str]) -> list[tuple[str, float]]:
        """Scores every (query, doc_text) pair given and returns them
        sorted by raw logit descending. Callers decide how many doc_ids
        to pass in -- strategy B passes the whole corpus, strategy C
        passes only its shortlist."""
        model = self._load()
        pairs = [(query, text) for text in doc_texts]
        scores = model.predict(pairs)
        scored = list(zip(doc_ids, (float(s) for s in scores)))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored
