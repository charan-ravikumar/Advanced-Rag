# Pre-registration: H7, "Postgres hybrid is non-inferior to Chroma + SQLite FTS5" (DEV split only)

Written 2026-11-30, BEFORE any dev question was run against Postgres. What existed at that moment: the Postgres store code and its
integration tests on made-up text; no copy of the evaluation store, no retrieval run, no metric. This file must not be edited after its
sha256 was recorded (`eval/PREREGISTRATION_h7.sha256`); a deviation is appended as a dated `## Deviations` section and the text above it is
never rewritten. Every H7 run records the hash in its `config.json`; `eval/run_store_eval.py` refuses to run if the original text changed.

Source: Experiments sheet, row H7 (revision 2): arms "Old store vs Postgres (BM25) vs Postgres (tsvector)"; metrics "nDCG@10 (paper);
Recall@50 (corpus)"; rule "Lower CI bound above -0.02 on both".

Scope: retrieval only, no LLM, no network. The TEST split is not run (`eval/run_store_eval.py` has no option for it), the official Qasper
test set is not touched, and nothing measured here goes into README.md or `docs/CLAIMS_LOG.md`.

## 1. What stays the same in every arm (only the store changes)

- Questions: the answerable DEV questions of `golden_set_v2.json` / `split.json` (174 questions, 71 papers), question order seed 0,
  5 warm-up requests per arm discarded.
- Chunks: the recursive chunks of the existing local store `chroma_v2` (same chunk ids and texts in every arm).
- Document vectors: the MiniLM vectors stored in `chroma_v2`, COPIED into Postgres, never re-embedded. The runner hashes
  (chunk_id, float32 vector) over each arm's store and refuses to run unless the hashes are equal.
- Query vectors: one MiniLM embedding per question (pinned revision), computed once and shared by the three arms.
- Retrieval configuration: arm D's (hybrid, weighted RRF k=60, vector 1.0, lexical 0.7), the same `rag/retriever.py`, no reranker,
  retrieval run sequentially.

## 2. Arms

| Arm | Dense search | Lexical search |
|---|---|---|
| chroma (old store) | Chroma HNSW, cosine, M=16, ef_construction=100, ef_search=100 | SQLite FTS5, `porter unicode61`, `bm25()`, words OR-ed |
| pg_bm25 | pgvector HNSW, cosine, m=16, ef_construction=100, ef_search=max(100, k) | pg_search BM25, `pdb.simple('stemmer=english','ascii_folding=true')`, the same words, any-of match |
| pg_tsv | the same table and index as pg_bm25 | `to_tsvector('english')` + GIN, `to_tsquery('english')` of the same words OR-ed, `ts_rank_cd` normalization 1 |

- Server: `paradedb/paradedb:0.27.1-pg17` (pg_search 0.27.1, pgvector 0.8.6) from `compose.postgres.yaml`, one database for both
  Postgres arms; bulk load in one copy, then `VACUUM ANALYZE`.
- With a paper filter (paper mode), the Postgres arms rank the paper's chunks exactly; Chroma applies its own filtered search.
  Without a filter (corpus mode), Postgres is made to use the HNSW index; the query plan is recorded in each run.
- Known differences that belong to the store being tested and are not corrected for: BM25 implementations differ (FTS5 / Tantivy);
  the `english` text search configuration drops stop words and ts_rank_cd uses no inverse document frequency; the Postgres arms use
  these settings as written above, with no tuning.

## 3. Runs and metrics

| Run | Setting | top_k / candidate_k | Primary metric | Repeats |
|---|---|---|---|---|
| H7-paper | paper mode (the question's paper is given) | 10 / 20 (frozen configuration D) | **nDCG@10** | 2 |
| H7-corpus | corpus mode (EXTENSION: corpus-wide) | 50 / 100 (as in the frozen dev baseline) | **Recall@50** | 2 |

Relevance and metrics as in `eval/run_retrieval_eval.py` (span-based). Repeat 1 of each setting is analysed; repeat 2 only checks
run-to-run agreement (`eval/determinism.py`). Descriptive only, never part of the rule: MRR, HitRate@5, EvidenceRecall@10 (paper),
nDCG@10 and DocHit@10 (corpus), and retrieval latency (local container over TCP against an in-process library: not like for like).

## 4. Comparisons and decision rule

Four comparisons: (pg_bm25 - chroma) and (pg_tsv - chroma), each on nDCG@10 (paper) and on Recall@50 (corpus). Interval: 95% two-sided
paired PAPER-CLUSTERED percentile bootstrap, 5,000 resamples, seed 0 (`eval/compare.py::clustered_bootstrap`). A question for which a
metric is undefined (no relevant chunk exists) is left out for every arm.

1. A Postgres arm PASSES if the lower bound of its interval is strictly above -0.02 on BOTH metrics.
2. H7 is SUPPORTED if at least one Postgres arm passes; otherwise it is NOT SUPPORTED and Chroma + FTS5 stays.
3. Which Postgres arm, if supported: the one that passes. If both pass: pg_tsv (stock Postgres, no third-party extension), unless the
   interval of (pg_bm25 - pg_tsv) is entirely above 0 on at least one of the two primary metrics and not entirely below 0 on the other,
   in which case pg_bm25. (These two further comparisons only choose between passing arms.)
4. Multiplicity: two arms get a chance to pass and the primary rule does not adjust for it (the sheet's rule). Reported as a sensitivity
   analysis: rules 1-2 with 97.5% intervals (Bonferroni over the two arms). If the outcomes differ, both are reported.
5. The decision is recorded whichever way it falls. It changes no default by itself: the app keeps its store until the owner switches it.

No arm, setting, metric, margin or rule is added or changed after results have been seen.
