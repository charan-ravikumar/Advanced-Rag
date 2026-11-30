# Pre-registration: H7-Qdrant, "the Qdrant hybrid store is non-inferior to Chroma + SQLite FTS5" (DEV split only)

Written 2026-11-30, BEFORE the Qdrant store code was written, before any collection existed on the cluster (it was empty) and before any dev
question was run against Qdrant. This file must not be edited after its sha256 was recorded (`eval/PREREGISTRATION_h7_qdrant.sha256`); a
deviation is appended as a dated `## Deviations` section and the text above it is never rewritten. Every run records the hash in its
`config.json`; the runner refuses to run if the original text changed.

This is a new experiment under the Experiments sheet's row H7. The earlier H7 compared Postgres with the same old store
(`eval/PREREGISTRATION_h7.md`, not supported); its results were seen before this text was written and are not reused. The margin and primary
metrics are the sheet's. `eval/PREREGISTRATION_qwen3_qdrant.md` (never run) is a different comparison and is not run here.

Scope: retrieval only, no LLM. The TEST split is not run (the runner has no option for it), the official Qasper test set is not touched, and
nothing measured here goes into README.md or `docs/CLAIMS_LOG.md`.

## 1. What stays the same in both arms (only the store changes)

- Questions: the 174 answerable DEV questions (71 papers), question order seed 0, 5 warm-up requests per arm discarded.
- Chunks: the 7,255 recursive chunks of the existing store `chroma_v2` (same ids, text and metadata).
- Document vectors: the MiniLM vectors stored in `chroma_v2`, COPIED into Qdrant, never re-embedded. The runner proves that both arms hold the
  same chunk ids, text and metadata (one hash) and that every stored vector agrees component by component within 1e-6 after L2 normalisation
  (Qdrant normalises vectors of a cosine collection), and refuses to run otherwise.
- Query vectors: one local MiniLM embedding per question (pinned revision), computed once and shared by both arms.
- Retrieval: configuration D's hybrid, weighted RRF (k=60, vector 1.0, lexical 0.7) computed by this project's `rag/retriever.py` for both
  arms (no server-side fusion), no reranker, sequential.
- The Qdrant collection used here holds exactly these 200 papers. It is not the full-corpus collection.

## 2. Arms

| Arm | Dense search | Lexical search |
|---|---|---|
| chroma (old store) | Chroma HNSW, cosine, M=16, ef_construction=100, ef_search=100 | SQLite FTS5, `porter unicode61`, `bm25()`, distinct words OR-ed |
| qdrant | Qdrant Cloud (free tier, 1.20.x), cosine, HNSW m=16, ef_construct=100, search `hnsw_ef` = max(100, k), no quantization, other settings at server defaults | one sparse vector per point with the IDF modifier; term weights from this project's encoder |

The encoder: tokens are those of SQLite's FTS5 `porter unicode61` tokenizer; a document's weight for a term is
`tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avglen))` with k1 = 1.2, b = 0.75 (the values FTS5 uses), `avglen` the mean token count of the
7,255 chunks, fixed when the collection is created. A query's weight for a term is the number of its distinct words that give that term, over
the same distinct words FTS5 searches for. No parameter is tuned.

**Known differences that belong to the store and are not corrected for:** Qdrant computes IDF as `ln(1 + (N - n + 0.5) / (n + 0.5))`, FTS5 as
`ln((N - n + 0.5) / (n + 0.5))` floored near zero, so very common words weigh differently; Qdrant stores weights as 32-bit floats; term ids are
32-bit hashes (collisions are counted when the collection is built and reported); ties are broken by chunk id after the server has cut its list.
Qdrant may serve a small collection by exact scan instead of its HNSW graph; the number of indexed vectors reported by the server is recorded in
each run. Chroma's HNSW is approximate and not bit-reproducible across processes.

## 3. Runs and metrics

| Run | Setting | top_k / candidate_k | Primary metric | Repeats |
|---|---|---|---|---|
| paper | paper mode (the question's paper is given) | 10 / 20 | **nDCG@10** | 2 |
| corpus | corpus mode (EXTENSION: corpus-wide) | 50 / 100 | **Recall@50** | 2 |

Relevance and metrics as in `eval/run_retrieval_eval.py` (span-based). Repeat 1 of each setting is analysed; repeat 2 only checks run-to-run
agreement (`eval/determinism.py`). Descriptive only: MRR, HitRate@5, EvidenceRecall@10 (paper), nDCG@10 and DocHit@10 (corpus), and retrieval
latency (a cloud service over the internet against an in-process library: not like for like).

## 4. Decision rule

Differences are qdrant - chroma. Interval: 95% two-sided paired PAPER-CLUSTERED percentile bootstrap, 5,000 resamples, seed 0
(`eval/compare.py::clustered_bootstrap`). A question for which a metric is undefined is left out for both arms.

1. **Adopt Qdrant** if the lower bound of the interval is strictly above -0.02 on BOTH primary metrics.
2. Otherwise H7 is not supported: Chroma + FTS5 stays the evaluation and serving store.
3. A failed metric means "not shown non-inferior"; the report says "worse" only if the whole interval is below zero.
4. One arm and an intersection of two tests: no multiplicity correction is needed.

The decision is recorded whichever way it falls. No arm, setting, metric, margin or rule is added or changed after results have been seen.
