import pytest
from fastapi.testclient import TestClient

from retrieval.api import create_app
from retrieval.retriever import FailureLogRetriever

try:
    from retrieval import bi_encoder as bi_encoder_module

    MODELS_AVAILABLE = bi_encoder_module.is_available()
except Exception:
    MODELS_AVAILABLE = False


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(FailureLogRetriever()))


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["n_docs"] == 59


def test_search_bm25_strategy_always_works(client):
    r = client.post("/search", json={"query": "out of memory", "k": 3, "strategy": "bm25"})
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"] == "bm25"
    assert len(body["results"]) == 3
    assert body["results"][0]["rank"] == 1


def test_search_unknown_strategy_is_422(client):
    r = client.post("/search", json={"query": "anything", "strategy": "nope"})
    assert r.status_code == 422


def test_search_default_strategy_is_c(client):
    r = client.post("/search", json={"query": "out of memory"})
    assert r.json()["strategy"] == "c"


def test_search_k_out_of_range_is_422(client):
    r = client.post("/search", json={"query": "x", "k": 0})
    assert r.status_code == 422
    r2 = client.post("/search", json={"query": "x", "k": 1000})
    assert r2.status_code == 422


@pytest.mark.skipif(not MODELS_AVAILABLE, reason="sentence-transformers not installed")
def test_search_strategy_c_returns_results_with_resolutions(client):
    r = client.post(
        "/search",
        json={"query": "loss turned to NaN after a few epochs", "k": 5, "strategy": "c"},
    )
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 5
    assert all(res["resolution"] for res in results)


@pytest.mark.skipif(not MODELS_AVAILABLE, reason="sentence-transformers not installed")
def test_search_confident_field_distinguishes_real_from_unrelated_queries(client):
    real = client.post(
        "/search", json={"query": "loss turned to NaN after a few epochs", "strategy": "bm25"}
    )
    unrelated = client.post(
        "/search", json={"query": "how do I reset my account password", "strategy": "bm25"}
    )
    assert real.json()["confident"] is True
    assert unrelated.json()["confident"] is False
