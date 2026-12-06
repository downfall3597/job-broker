"""Compare strategies bm25 / a / b / c on data/retrieval_queries.jsonl.

precision@k = (# of the top-k results that are in that query's
expected_ids) / k, averaged only over queries with a non-empty
expected_ids (the other 6 queries are "no relevant failure log exists"
cases -- see the confidence-cutoff note below, they're not part of a
precision score by construction since there's nothing in the corpus for
them to find).

Run: python -m retrieval.eval
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from retrieval.retriever import FailureLogRetriever, STRATEGIES

DEFAULT_QUERIES_PATH = Path(__file__).resolve().parent.parent / "data" / "retrieval_queries.jsonl"
K_VALUES = (3, 5)


def load_queries(path: Path | str = DEFAULT_QUERIES_PATH) -> list[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def precision_at_k(retrieved_ids: list[str], expected_ids: set[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in expected_ids)
    return hits / k


def evaluate_strategy(retriever: FailureLogRetriever, queries: list[dict], strategy: str) -> dict:
    """Returns per-k average precision plus per-query detail, over only
    the queries with non-empty expected_ids."""
    scored_queries = [q for q in queries if q["expected_ids"]]
    per_k_totals = {k: 0.0 for k in K_VALUES}
    details = []

    start = time.perf_counter()
    for q in scored_queries:
        ranking = retriever.rank(q["query"], strategy=strategy)
        retrieved_ids = [doc_id for doc_id, _ in ranking]
        expected = set(q["expected_ids"])
        row = {"qid": q["qid"], "query": q["query"]}
        for k in K_VALUES:
            p = precision_at_k(retrieved_ids, expected, k)
            per_k_totals[k] += p
            row[f"p@{k}"] = p
        details.append(row)
    elapsed = time.perf_counter() - start

    n = len(scored_queries)
    return {
        "strategy": strategy,
        "n_queries": n,
        "elapsed_seconds": elapsed,
        **{f"mean_p@{k}": (per_k_totals[k] / n if n else 0.0) for k in K_VALUES},
        "details": details,
    }


def print_report(results: list[dict]) -> None:
    print(f"{'strategy':<10}{'n':>4}" + "".join(f"{'p@'+str(k):>10}" for k in K_VALUES) + f"{'seconds':>10}")
    for r in results:
        row = f"{r['strategy']:<10}{r['n_queries']:>4}"
        for k in K_VALUES:
            row += f"{r[f'mean_p@{k}']:>10.3f}"
        row += f"{r['elapsed_seconds']:>10.2f}"
        print(row)

    print()
    print("Per-query precision@5 (strategy c), lowest first:")
    c = next(r for r in results if r["strategy"] == "c")
    worst = sorted(c["details"], key=lambda row: row["p@5"])[:6]
    for row in worst:
        print(f"  {row['qid']:<5} p@5={row['p@5']:.2f}  {row['query']}")


def main() -> None:
    retriever = FailureLogRetriever()
    queries = load_queries()
    results = [evaluate_strategy(retriever, queries, strategy) for strategy in STRATEGIES]
    print_report(results)


if __name__ == "__main__":
    main()
