# Failure-log retrieval — design and results

Semantic search over `data/failure_logs.jsonl` (59 past ML job failures
across 5 teams): given a free-text description of a failure, find past
logs that look like the same failure, so a user gets the resolution notes
that already worked instead of starting from scratch.

## 1. What's matched, and what isn't

Retrieval matches a query against each log's `log` field only — never its
`resolution`. Matching against the resolution would leak the answer into
the retrieval signal itself: a query like "how do I fix an OOM" would
start matching on the word "batch size" in the resolution text rather
than on the failure actually described in the log. The whole point is
"given a *new* failure description, find *past* failures that looked the
same" — the resolution is the payload you get back, not part of the
search index.

## 2. Why hybrid lexical + semantic, not either alone

- **BM25 alone** is exact and fast but brittle to vocabulary mismatch.
  Logs say `CUDA error: out of memory`; a user asks why their job "ran
  out of GPU memory." Different words, same failure — BM25 scores that
  pair 0 unless the overlapping vocabulary happens to be enough (see §6,
  Q21, for a case where it genuinely is 0 across the board).
- **A bi-encoder alone** closes exactly that gap — it embeds query and
  document independently and compares by cosine similarity, so synonyms
  and paraphrases score well. But it has no way to react to query-document
  interaction (it already committed to a document's embedding before ever
  seeing the query), so two documents that are extremely similar to each
  other can end up hard to tell apart even when the query cares about the
  one specific difference between them.
- **A cross-encoder alone** fixes *that* — it feeds (query, document)
  through the model *together*, with full cross-attention, which is
  generally the most accurate single signal for judging relevance. The
  cost is one full model forward pass per (query, document) pair, with no
  reusable per-document embedding — O(N) model calls every single query.
  That's normally prohibitive at scale; at this corpus's size (59 docs)
  it's under half a second (see §7's timings), so it's actually usable
  directly, which is why strategy B below scores the *whole* corpus with
  it rather than needing a shortlist first.

Three different, genuinely complementary weaknesses — which is the case
for combining them rather than picking one.

## 3. Combining signals: Reciprocal Rank Fusion (RRF)

BM25 scores and cosine similarities (or cross-encoder logits) live on
incomparable scales — there's no principled way to add a BM25 score of
8.3 to a cosine similarity of 0.41, or to a cross-encoder logit of -11.37
(see §5). RRF (`retrieval/fusion.py`) sidesteps the whole problem by
discarding each signal's score and using only its *rank*: a document at
rank *r* in one ranking contributes `1 / (k + r)` to its fused score,
summed across every ranking it appears in (`k = 60`, the standard choice,
damps how much any single signal's #1 pick can dominate).

## 4. The three strategies

- **`a` — BM25 + bi-encoder.** Two full rankings over all 59 docs, fused
  with RRF.
- **`b` — BM25 + cross-encoder.** Same shape as `a`, but the second
  ranking comes from scoring the cross-encoder against the *entire*
  corpus (affordable here, see §2).
- **`c` — two-stage retrieve-then-rerank.** The textbook production RAG
  pattern, and the one that actually scales past a toy corpus: stage 1 is
  strategy `a`'s fused ranking, used only to pick a top-15 shortlist
  (`DEFAULT_SHORTLIST_SIZE` in `retrieval/retriever.py`); stage 2 runs the
  cross-encoder *only* on that shortlist and lets its scores dominate the
  final order (`retrieval/strategies.py::merge_reranked_shortlist`), with
  whatever didn't make the shortlist appended afterward in its stage-1
  order. This is the version of "use the accurate-but-expensive signal"
  that stays cheap even if the corpus were 10,000 documents instead of 59
  — the cross-encoder only ever sees a fixed-size shortlist, not the whole
  corpus.

A plain `bm25`-only strategy also exists (`retrieval/bm25.py`, hand-rolled
rather than a library — explainable from first principles, and this
corpus is small enough that performance was never a constraint) and is
reported as a baseline below.

## 5. Domain-term normalization

`retrieval/normalize.py` expands well-known ML/infra acronyms into the
words they stand for as *extra* tokens alongside the original (e.g. `oom`
→ also indexes `out`, `of`, `memory`) before BM25 tokenizes. This list is
built from general ML-infra vocabulary, not reverse-engineered from the
24 sample queries — it's meant to generalize to failure logs this
project has never seen. It only helps the lexical signal; the bi-encoder
and cross-encoder already handle synonymy semantically without any help.

One cross-encoder detail worth knowing cold: `ms-marco-MiniLM-L-6-v2`
returns a **raw, unbounded logit**, not a probability — a confidently
irrelevant pair scored `-11.37` in testing, not something near 0.
`retrieval/cross_encoder.py` exposes a `sigmoid()` helper for turning that
into a 0–1 number for display, but ranking itself only ever needs the
raw score's *order*, so nothing upstream of a human reading it needs the
conversion.

## 6. Results on `data/retrieval_queries.jsonl`

24 queries, 18 with a real expected cluster of failure logs and 6 with
`expected_ids: []` (genuinely no relevant failure log in the corpus —
account/process questions like "how do I reset my account password").
Precision@k is computed only over the 18 scored queries, by construction
(there's nothing in the corpus for the other 6 to find). Run it yourself
with `python -m retrieval.eval`.

| strategy | mean p@3 | mean p@5 | total time (18 queries) |
|---|---|---|---|
| `bm25` (baseline) | 0.574 | 0.556 | ~0.0s |
| `a` (BM25 + bi-encoder) | **0.722** | 0.567 | ~5.7s |
| `b` (BM25 + cross-encoder, full corpus) | 0.648 | 0.522 | ~8.0s |
| `c` (retrieve-then-rerank) | 0.667 | **0.578** | ~1.3s |

Three findings worth being able to narrate from memory:

1. **Hybrid beats BM25 alone at k=3**, which is the headline the whole
   exercise is built around — `a` and `c` both clear the BM25 baseline
   comfortably at p@3 (0.722 and 0.667 vs. 0.574).
2. **The full-corpus cross-encoder (`b`) is the weakest hybrid, not the
   strongest** — it underperforms the plain bi-encoder (`a`) at *both* k,
   despite the cross-encoder being the theoretically more accurate single
   signal (§2). Per-query inspection shows why: on several queries its
   top pick is excellent (e.g. it ranks the one most literally-worded
   match #1) but then scatters the rest of that same failure cluster
   across ranks 20-50, while the bi-encoder's cosine similarity — a
   smoother, less peaked signal — keeps more of a cluster bunched near
   the top even when no single member is a standout match. Fusing a
   peaky signal with RRF doesn't help it generalize across a cluster;
   it just fuses a confident wrong answer with BM25's. This is a genuine,
   measured result on this data, not a theoretical claim either way — the
   model trained for general web-search passage ranking, and its
   calibration doesn't transparently transfer to short, technical,
   template-shaped log lines.
3. **Strategy `c` gets `b`'s strength without its weakness, and ~6x
   cheaper than `b`.** Reranking only a 15-document shortlist (already
   well-formed by the bi-encoder-informed stage 1) rather than scoring
   all 59 blind lets the cross-encoder correct *within* a shortlist that's
   already roughly right, instead of imposing its own, sometimes-peaky,
   opinion on the whole corpus. It's the best of the three at p@5, close
   second at p@3, and the fastest of the three model-backed strategies —
   the practical case for the two-stage pattern, not just the textbook
   one.

The single hardest query for every strategy is **Q21** ("training blew
up, gradients infinite," expecting the NaN-loss cluster F019-F024):
`bm25` scores it 0 because there is *no* lexical overlap at all between
the query and that cluster's actual wording (confirmed by inspecting
`bm25.score` directly — every document ties at exactly 0, so the
"ranking" is just alphabetical). The bi-encoder alone recovers 3 of the 6
cluster members into its top 7 by cosine similarity; the cross-encoder
alone finds only 1 of the 6 in its top 50. Fusing either with BM25's
all-zero ranking via RRF (strategies `a`/`b`/`c`) dilutes rather than
rescues that partial signal — a reminder that RRF is not magic: fusing a
genuinely-uninformative ranking with an informative one still costs
something.

## 7. A practical confidence cutoff — and its limit

For the 6 "no relevant log exists" queries, returning *some* top-5 with
confident-looking scores would be actively misleading. `FailureLogRetriever.confidence()`
exposes the bi-encoder's top cosine similarity as a bounded,
cross-query-comparable signal for "does a relevant log plausibly exist at
all," independent of which strategy eventually ranks the results.
Calibrated directly against the 24 sample queries: the 18 real queries
all score **0.338 or higher**; 5 of the 6 unrelated queries score below
**0.30**. `CONFIDENCE_THRESHOLD = 0.30` is the cutoff used by
`is_confident_match()` and surfaced as the API's `confident` field.

The honest limit: the 6th unrelated query, "what is the maintenance
window for the cluster," scores **0.352** — inside the true-positive
band, a genuine false positive no single scalar threshold on this corpus
resolves, because "cluster," "window," and infra vocabulary legitimately
overlap with real failure logs even when the question itself isn't about
one. Raw BM25 top-score was tried first as the same kind of signal and
rejected — it has *no* separation at all on this data (an unrelated
question like "can I run two jobs on one GPU" scores higher than several
genuine true positives, purely from common words like "job" and "gpu"
appearing throughout the corpus); bi-encoder cosine similarity is
meaningfully better but not perfect, and that imperfection is reported
here rather than hidden.

## 8. Known limitations

- The corpus is tiny (59 docs) by design for this exercise; strategy
  `b`'s "score the whole corpus with a cross-encoder" approach would need
  to become strategy `c`'s shortlist-then-rerank shape at real scale
  regardless of which one wins here — that's part of why both are built
  and compared rather than just shipping whichever wins today.
- `CONFIDENCE_THRESHOLD` is calibrated against 24 sample queries, not a
  held-out set — it's a reasonable starting point with its known false
  positive documented in §7, not a tuned production value.
- Embedding the corpus (`FailureLogRetriever._ensure_bi_encoder`) happens
  once per process and is cached in memory; a longer-lived service would
  want to persist those embeddings rather than re-encoding 59 short texts
  on every cold start (cheap here, not free at a larger corpus).
