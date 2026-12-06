"""FastAPI layer for the failure-log retriever."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retrieval.retriever import FailureLogRetriever, STRATEGIES


class SearchRequest(BaseModel):
    query: str
    k: int = Field(default=5, ge=1, le=59)
    strategy: str = "c"


class SearchResult(BaseModel):
    rank: int
    id: str
    team: str
    log: str
    resolution: str
    score: float


class SearchResponse(BaseModel):
    query: str
    strategy: str
    results: list[SearchResult]
    confident: bool | None = Field(
        default=None,
        description=(
            "Whether a relevant failure log plausibly exists in the corpus "
            "at all, based on the bi-encoder's top cosine similarity "
            "against a calibrated threshold -- not a guarantee, see "
            "docs/RETRIEVAL.md. None if the bi-encoder isn't installed."
        ),
    )


def create_app(retriever: FailureLogRetriever | None = None) -> FastAPI:
    retriever = retriever or FailureLogRetriever()
    app = FastAPI(title="Failure Log Retriever")

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        if req.strategy not in STRATEGIES:
            raise HTTPException(
                status_code=422,
                detail=f"strategy must be one of {STRATEGIES}, got {req.strategy!r}",
            )
        if req.strategy != "bm25" and not retriever.models_available:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"strategy {req.strategy!r} needs sentence-transformers, "
                    "which is not installed on this server"
                ),
            )
        results = retriever.search(req.query, k=req.k, strategy=req.strategy)
        confident = retriever.is_confident_match(req.query) if retriever.models_available else None
        return SearchResponse(
            query=req.query, strategy=req.strategy, results=results, confident=confident
        )

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "n_docs": len(retriever.doc_ids), "models_available": retriever.models_available}

    return app
