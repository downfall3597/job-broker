import pytest

from retrieval.bm25 import BM25Index
from retrieval.fusion import rrf_fuse
from retrieval.normalize import tokenize
from retrieval.strategies import fuse_two, merge_reranked_shortlist, shortlist_for_rerank
from retrieval.retriever import FailureLogRetriever

try:
    from retrieval import bi_encoder as bi_encoder_module

    MODELS_AVAILABLE = bi_encoder_module.is_available()
except Exception:
    MODELS_AVAILABLE = False

needs_models = pytest.mark.skipif(
    not MODELS_AVAILABLE, reason="sentence-transformers not installed"
)


# ---------- normalize.py ----------

def test_tokenize_lowercases_and_splits_on_non_alnum():
    assert tokenize("CUDA error: Out-Of-Memory!") == [
        "cuda", "gpu", "nvidia", "error", "out", "of", "memory",
    ]


def test_tokenize_expands_known_acronym_without_dropping_the_original():
    tokens = tokenize("OOM killed the job")
    assert "oom" in tokens
    assert "out" in tokens and "memory" in tokens  # expansion present too


def test_tokenize_leaves_unknown_tokens_alone():
    assert tokenize("frobnicate the widget") == ["frobnicate", "the", "widget"]


# ---------- bm25.py ----------

def test_bm25_ranks_exact_term_match_above_unrelated_doc():
    index = BM25Index.build([
        ("d1", "CUDA out of memory error during training"),
        ("d2", "disk is full, no space left on device"),
        ("d3", "unrelated log about networking timeouts"),
    ])
    ranking = index.rank("out of memory")
    ids = [doc_id for doc_id, _ in ranking]
    assert ids[0] == "d1"


def test_bm25_rank_is_a_total_ranking_over_every_doc():
    index = BM25Index.build([("d1", "foo bar"), ("d2", "baz qux")])
    ranking = index.rank("foo")
    assert {doc_id for doc_id, _ in ranking} == {"d1", "d2"}


def test_bm25_score_is_deterministic_and_ties_break_by_doc_id():
    index = BM25Index.build([("b", "same text"), ("a", "same text")])
    ranking = index.rank("same text")
    # both score identically -> alphabetical tiebreak
    assert [doc_id for doc_id, _ in ranking] == ["a", "b"]


def test_bm25_empty_query_scores_everything_zero():
    index = BM25Index.build([("d1", "foo"), ("d2", "bar")])
    ranking = index.rank("")
    assert all(score == 0.0 for _, score in ranking)


# ---------- fusion.py ----------

def test_rrf_fuse_prefers_doc_ranked_highly_by_both_signals():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "c"]])
    ids = [doc_id for doc_id, _ in fused]
    assert ids[0] in ("a", "b")  # the two signals agree a/b are the top two
    assert ids[2] == "c"


def test_rrf_fuse_includes_a_doc_present_in_only_one_ranking():
    fused = rrf_fuse([["a", "b"], ["c"]])
    assert {doc_id for doc_id, _ in fused} == {"a", "b", "c"}


def test_rrf_fuse_empty_rankings_list_returns_empty():
    assert rrf_fuse([]) == []


# ---------- strategies.py (pure fusion logic, no models) ----------

def test_fuse_two_matches_rrf_fuse_directly():
    a = fuse_two(["x", "y"], ["y", "x"])
    b = rrf_fuse([["x", "y"], ["y", "x"]])
    assert a == b


def test_shortlist_for_rerank_takes_top_n_ids_only():
    fused = [("d1", 0.9), ("d2", 0.5), ("d3", 0.1)]
    assert shortlist_for_rerank(fused, 2) == ["d1", "d2"]


def test_merge_reranked_shortlist_puts_reranked_first_then_the_rest_in_fallback_order():
    shortlist_reranked = [("d2", 5.0), ("d1", 3.0)]  # cross-encoder flipped d1/d2
    fallback = [("d1", 0.9), ("d2", 0.5), ("d3", 0.1), ("d4", 0.05)]
    merged = merge_reranked_shortlist(shortlist_reranked, fallback)
    assert merged == [("d2", 5.0), ("d1", 3.0), ("d3", 0.1), ("d4", 0.05)]


def test_merge_reranked_shortlist_covers_every_fallback_doc_even_if_shortlist_is_smaller():
    merged = merge_reranked_shortlist([("d1", 1.0)], [("d1", 0.5), ("d2", 0.4), ("d3", 0.3)])
    assert {doc_id for doc_id, _ in merged} == {"d1", "d2", "d3"}


# ---------- retriever.py, strategy "bm25" (no optional deps needed) ----------

@pytest.fixture(scope="module")
def retriever():
    return FailureLogRetriever()


def test_retriever_loads_the_full_corpus(retriever):
    assert len(retriever.doc_ids) == 59


def test_bm25_strategy_never_matches_against_the_resolution_field(retriever):
    # pick a doc whose resolution contains a word absent from its own log
    import json
    from retrieval.retriever import DEFAULT_DATA_PATH

    with open(DEFAULT_DATA_PATH) as f:
        docs = [json.loads(line) for line in f if line.strip()]
    target = next(
        d for d in docs
        if "checkpoint" in d["resolution"].lower() and "checkpoint" not in d["log"].lower()
    )
    results = retriever.search("checkpoint", k=len(retriever.doc_ids), strategy="bm25")
    matched = next(r for r in results if r["id"] == target["id"])
    assert matched["score"] == 0.0  # no lexical match in the log field


def test_search_returns_requested_number_of_results_with_rank_and_fields(retriever):
    results = retriever.search("out of memory", k=3, strategy="bm25")
    assert len(results) == 3
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert all({"id", "team", "log", "resolution", "score"} <= r.keys() for r in results)


def test_unknown_strategy_raises(retriever):
    with pytest.raises(ValueError):
        retriever.rank("anything", strategy="nope")


# ---------- retriever.py, strategies a/b/c (need sentence-transformers) ----------

@needs_models
class TestModelBackedStrategies:
    def test_strategy_a_bm25_plus_biencoder_returns_full_ranking(self, retriever):
        ranking = retriever.rank("loss turned to NaN after a few epochs", strategy="a")
        assert {doc_id for doc_id, _ in ranking} == set(retriever.doc_ids)

    def test_strategy_b_bm25_plus_crossencoder_returns_full_ranking(self, retriever):
        ranking = retriever.rank("loss turned to NaN after a few epochs", strategy="b")
        assert {doc_id for doc_id, _ in ranking} == set(retriever.doc_ids)

    def test_strategy_c_two_stage_rerank_returns_full_ranking(self, retriever):
        ranking = retriever.rank("loss turned to NaN after a few epochs", strategy="c")
        assert {doc_id for doc_id, _ in ranking} == set(retriever.doc_ids)

    def test_confidence_is_high_for_a_query_with_a_real_matching_cluster(self, retriever):
        score = retriever.confidence("loss turned to NaN after a few epochs")
        assert score is not None
        assert retriever.is_confident_match("loss turned to NaN after a few epochs") is True

    def test_confidence_is_low_for_an_unrelated_question(self, retriever):
        assert retriever.is_confident_match("how do I reset my account password") is False

    def test_known_failure_cluster_is_found_in_top_5_by_every_strategy(self, retriever):
        # Q02 in data/retrieval_queries.jsonl: NaN loss, expected F019-F024
        for strategy in ("bm25", "a", "b", "c"):
            results = retriever.search(
                "loss turned to NaN after a few epochs", k=5, strategy=strategy
            )
            returned_ids = {r["id"] for r in results}
            assert returned_ids & {"F019", "F020", "F021", "F022", "F023", "F024"}, (
                f"strategy {strategy} found none of the expected NaN-loss cluster in top 5"
            )
