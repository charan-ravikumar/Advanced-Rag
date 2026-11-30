# Pre-registration: H13, "Qwen3 on Cloudflare beats MiniLM by enough to justify a network call on every query" (DEV split only)

Written 2026-11-30, BEFORE the evaluation collection with Qwen3 vectors was built and before any retrieval metric was computed with Qwen3 on
any index. **The Qwen3 re-index starts 2026-11-30**, after this file is hashed (each build's manifest in `runs/ingest_qdrant/` records its
own start time). No Qwen3 vector of any chunk or question existed in this project when this was written. This file must not be edited after its
sha256 was recorded (`eval/PREREGISTRATION_h13.sha256`); a deviation is appended as a dated `## Deviations` section and the text above it is
never rewritten. Every H13 run records the hash in its `config.json`; the runner refuses to run if the original text changed.

H13 supersedes the sheet's H8 and `eval/PREREGISTRATION_qwen3_qdrant.md` (local Qdrant, local model, never run). Neither is run. What had been
seen before writing: the H7 results (both arms there used MiniLM), and the MiniLM numbers of earlier stages on these questions.

Scope: retrieval only, no LLM. The TEST split is not run (the runner has no option for it), the official Qasper test set is not touched, and
nothing measured here goes into README.md or `docs/CLAIMS_LOG.md`.

## 1. Arms: only the embedder changes

| Arm | Document and query vectors | Collection |
|---|---|---|
| minilm (current) | `all-MiniLM-L6-v2`, pinned revision, in process, 384 dimensions | `rag_dev200_recursive_minilm` |
| qwen3 | `@cf/qwen/qwen3-embedding-0.6b` on Cloudflare Workers AI, 1024 dimensions, L2-normalised | `rag_dev200_recursive_qwen3` |

- Qwen3 documents are sent without an instruction; queries with the instruction `Given a question about a scientific paper, retrieve passages
  from the paper that answer the question` (the API's `instruction` field). One string, never varied.
- Identical in both arms, and checked by the runner before anything is scored: the store (the same Qdrant cluster and settings), the 200
  papers' 7,255 recursive chunks (same ids, text and metadata, one hash), the BM25 sparse vectors' settings (same average length, so the
  keyword leg is the same), and configuration D's weighted RRF in this project's code (k=60, vector 1.0, lexical 0.7), no reranker.
- Every point carries `embed_model`; the runner refuses a collection whose value is not its arm's model.

## 2. Questions, runs and metrics

The 174 answerable dev questions (71 papers), question order seed 0, 5 warm-up requests per arm discarded.

| Run | Setting | top_k / candidate_k | Primary metric | Repeats |
|---|---|---|---|---|
| paper | paper mode | 10 / 20 | **nDCG@10** | 2 |
| corpus | corpus mode (EXTENSION: corpus-wide) | 50 / 100 | **Recall@50** | 2 |

In each quality run every question is embedded once per arm before scoring (a repeat embeds again). Repeat 1 is analysed; repeat 2 only checks
run-to-run agreement.

**Latency probe** (its own run): the same 174 questions in paper mode, one request at a time from the owner's laptop, the two arms alternating in
order from question to question, **no query cache**, each question embedded inside the request. Recorded per request: the embedding time, the
total retrieval time, and whether the request fell back to keyword search.

Secondary, descriptive: MRR, HitRate@5, EvidenceRecall@10 (paper), nDCG@10 and DocHit@10 (corpus); query-embedding p50 and p95 (probe);
Cloudflare error rate (failed HTTP attempts / attempts, over all query calls of H13); cost per 1,000 queries (this project's token estimate x
1,075 neurons per million tokens x 0.011 USD per 1,000 neurons, the published rates read 2026-11-30, ignoring the free allowance).

## 3. Decision rule

Differences are qwen3 - minilm, 95% paired **paper-clustered** bootstrap (5,000 resamples, seed 0), two-sided bootstrap p-values, **Holm** over
the two primary comparisons at alpha 0.05.

**Adopt Qwen3** only if ALL of:
1. nDCG@10 (paper): the difference is positive and Holm-significant;
2. Recall@50 (corpus): the difference is positive and Holm-significant;
3. the p95 of **total retrieval time** of the qwen3 arm in the latency probe is **at most 1,500 ms** (the owner's retrieval SLO for this
   experiment). A request that fell back to keyword search counts as over the limit (section 4).

Otherwise **keep MiniLM**. The decision is recorded whichever way it falls. If Qwen3 is adopted, the app's embedder becomes Qwen3 (the owner's
approval, 2026-11-30).

## 4. Failures

A quality run in which any question could not be embedded is not written; it is repeated. In the latency probe a request that falls back to
keyword search stays in the sample and counts as exceeding the time limit. A build stopped by Cloudflare's daily allowance (10,000 neurons) is
resumed after it resets; metrics are computed only on a complete, verified collection.

## 5. Limits stated in advance

Dev only, one dataset, 71 papers: small effects are unlikely to be significant. Latency is from one laptop to cloud services on one day and
says little about another region. Cloudflare publishes no model revision, so the model id is pinned but the weights behind it cannot be. Both
collections hold unquantized vectors. No arm, setting, metric, threshold or rule is added or changed after results have been seen.
