# Pre-registration: final evaluation plan (retrieval arms R0-R4, generation arms B0/B1/B4/B5 on dev, one final test run)

Written 2026-12-09, BEFORE any run of this plan: no R0-R4 collection exists, no Arctic vector, rewrite or hypothetical document has been
computed, and no generation arm of this plan has been run. This file must not be edited after its sha256 was recorded
(`eval/PREREGISTRATION_final.sha256`). If something has to deviate, a dated `## Deviations` section is appended at the end; the text above it
is never rewritten. The hash recorded in every run's `config.json` is computed over the text BEFORE the first line that starts with
`## Deviations` (so appending deviations does not change it); the hash of the whole file is recorded next to it. Same enforcement as
`eval/PREREGISTRATION.md` (`preregistration_info` in `eval/run_retrieval_eval.py`): a runner refuses to run if the original text changed.
`eval/heldout.py freeze --preregistration eval/PREREGISTRATION_final.md` pins this file for the final test.

Scope: development runs on the full dev set (sections 1-6), then ONE final run on the official Qasper test set (section 7). Nothing measured
on dev is a publishable number; only the final run is, and only through `docs/CLAIMS_LOG.md`. `eval/test_freeze.json`, `eval/test_ledger.jsonl`,
`eval/PREREGISTRATION*.md` (other files) and `README.md` are not touched. The code that implements the arms does not exist yet: writing it is
a separate step, and it may only implement what is written here.

## 0. Data and code state at writing

- Development set ("the full dev set", step 2): `eval/datasets/qasper_dev/golden_set_v3.json` sha256 `924b85ee04bb6c8238a88395bf0397b979a146dbadd71af3a5fb7cdd01ae394a`
  and `corpus_dev281.json` sha256 `86a4de140e04e10f336fbb37457ae9a103b5f629e53d1ffda0fa9725e53d2994`: all 281 papers and all 1,005 questions of the official
  Qasper v0.3 dev file. Every paper is dev (`eval/split.py`, 2026-12-09); the 124-paper slice that was run once as "test" is part of it.
- Code fingerprint (`python -m utils.fingerprint`) at writing: `cd65d3e4c3bbcac1f5d42ee5d2462d18b7e87dba2d0dbe95ce52dc154e944fb2` (commit `3efbd00`).
- Chunks: the recursive chunker, MiniLM token window (`chunking.max_tokens` 256, `recursive_chunk_size` 1000), over documents that include the
  "Figures and tables" caption section (`rag/chunk_adapter.py`).
- The official test set is not opened, read or described here (`eval/heldout.py` only).

## 1. Setting, scored questions and metrics (retrieval)

- Setting: PAPER mode (`doc_ids = [the question's paper]`), `top_k=10`, `candidate_k=20` (each leg returns 20 before fusion). Only retrieval is
  scored; no LLM judge is used to score retrieval. (R3 and R4 call an LLM at QUERY time to make a rewrite or a hypothetical passage; section 2.)
- Scored questions = the questions of `golden_set_v3.json` with `answerable = true`, at least one gold span, and at least one relevant chunk in
  the index (`n_relevant_in_index >= 1`; decided from the chunk list, which is identical for every arm). At writing: 849 answerable questions with a
  gold span from 277 papers (145 with caption evidence, 374 with evidence in two or more paragraphs); the count after the reachability check is
  reported with every run. Excluded and counted: 21 answerable questions with no gold span, 60 unanswerable, 75 whose annotators disagree on
  answerability ("disputed").
- Primary metric: **nDCG@10** (binary gain, relevance by span overlap as in `rag/eval_metrics.py`; the ideal ranking uses the relevant chunks of the paper's index).
- Secondary metrics: **Evidence-F1** = Qasper's official Evidence-F1 at k=10 (`eval/official_metrics.py`, `OfficialEvidenceF1@10`: all references,
  caption evidence included) and **EvidenceRecall@10**. Also reported, never decisive: MRR, HitRate@5, and every metric split by `needs_float`
  and `multi_paragraph`.
- Unit of analysis: the question. Questions of one paper are not independent, so the per-question interval is narrower than a paper-clustered one
  would be. The paper-clustered interval (`eval/compare.py`) is therefore ALSO reported for every comparison, as a sensitivity column; it does not
  enter the decision rule.

## 2. Retrieval arms (the complete list; nothing else is tried)

All five arms use the SAME chunks (text, ids, offsets) and the same Qdrant Cloud cluster, one collection per row of the table, in paper mode. The
lexical leg is Qdrant's sparse `bm25` vector (`rag/sparse.py`, IDF modifier), the store the app serves from, NOT SQLite FTS5. Fusion is
`rag/retriever.py` weighted RRF, k=60. Chunks are cut with MiniLM's window for every arm (so that only vectors and header text differ between
arms); the embedding model never changes the chunk boundaries.

| Arm | Dense vectors | Indexed text (dense AND bm25) | Query side | Fusion |
|---|---|---|---|---|
| R0 | all-MiniLM-L6-v2 (384), pinned revision | raw chunk | the question | RRF k=60, dense 1.0 / bm25 0.7 (the configuration of arm D) |
| R1 | `snowflake-arctic-embed-l-v2.0` via Cortex `AI_EMBED` (1024) | raw chunk | the question, Arctic query side | same |
| R2 | same model | header + raw chunk | same as R1 | same |
| R3 | same model | same as R2 | the question AND an abstract-conditioned rewrite | RRF over four lists (below) |
| R4 | same model | same as R2 | dense: a hypothetical passage (HyDE); bm25: the question | same as R2 |

- **R0 is arm D's configuration on Qdrant, re-measured.** Earlier D numbers came from Chroma + SQLite FTS5 on a different corpus; they are not R0.
- **Header (R2-R4):** each chunk's indexed text is `"<paper title> > <section title>\n" + chunk text` (section titles as they appear in the chunker's
  output, including "Abstract" and "Figures and tables"). The header goes into the dense embedding AND the bm25 vector. The passage returned,
  its offsets and the gold-span mapping are the raw chunk's; the header is never shown or sent to a generator.
- **Query side of Arctic:** whether `AI_EMBED` adds a query prefix itself is not known at writing. Before the first scored Arctic run the owner's
  documented reading of the Snowflake documentation decides it, and it is written as a dated Deviation BEFORE that run. It is applied identically
  to R1-R4 and is never chosen by looking at retrieval scores. Documents are embedded as documents.
- **R3 (abstract-conditioned rewrite):** one rewrite per question from `claude-sonnet-5-5` through `AI_COMPLETE`, temperature 0, one sample, 1024 output
  tokens (hidden reasoning counts toward the cap). System: "You rewrite a reader's question about one scientific paper into a standalone search
  query for finding passages in that paper. Use the paper's title and abstract only to resolve what the question refers to and to add the paper's
  own terminology. Do not answer the question. Do not invent facts. Output only the rewritten query, on one line, at most 40 words." User: the
  title, the abstract and the question, each inside its own tag, with `rag_core.prompts.escape_text` applied. Retrieval uses FOUR ranked lists, each
  of 20 candidates: dense(original), dense(rewrite), bm25(original), bm25(rewrite), with weights 1.0, 1.0, 0.7, 0.7 and RRF k=60. An empty,
  truncated or failed rewrite is replaced by the original question (the lists then duplicate) and counted.
- **R4 (HyDE):** one hypothetical passage per question from the same model and settings. System: "Write one short passage (about 80 words) in the
  style of a scientific paper that would answer the question below. It may be wrong in its details; it is only used to find real passages. Output
  only the passage." User: the question only (no title, no abstract: this keeps R4 apart from R3). The dense list ranks by similarity to the
  embedding of that passage, embedded as a document; the bm25 list uses the original question; fusion as R2. A failed passage is replaced by the
  question's own dense query and counted.
- The prompt texts above are the commitment; their sha256 values are recorded in every run's `config.json`.

## 3. Comparisons and statistics

Exactly four comparisons, each first minus second, on the scored questions, paired by question:

| # | Comparison | Tests |
|---|---|---|
| 1 | R1 vs R0 | the embedder |
| 2 | R2 vs R1 | contextual headers |
| 3 | R3 vs R2 | abstract-conditioned rewrite |
| 4 | R4 vs R2 | HyDE |

- For each: the mean difference of per-question nDCG@10 (primary) and, as secondary, of OfficialEvidenceF1@10 and EvidenceRecall@10, each with a
  95% interval from a paired bootstrap over questions (5,000 resamples, seed 0, percentile interval; `paired_bootstrap` in `eval/compare.py`), and the
  win / loss / tie counts on the per-question nDCG@10 difference (a tie is an absolute difference below 1e-9).
- **No correction for multiple comparisons.** With four comparisons, if every true difference were zero and the four tests independent, the chance of
  at least one interval excluding zero would be about 19%; comparisons 3 and 4 share R2 and are not independent. Read an adoption as "not
  contradicted by this dev set", not as proof.
- All five arms are evaluated in ONE run folder so that every pair is on the same rows. The run is repeated once; run-to-run agreement is reported
  (`eval/determinism.py`). Qdrant's HNSW search is approximate and may differ slightly between runs; cached query vectors and rewrites make every
  other step identical by construction (section 6).

## 4. Decision rule (applied mechanically; the owner then freezes)

1. A comparison's change is ADOPTED if and only if (a) the 95% interval of its mean nDCG@10 difference lies entirely above zero AND (b) its mean
   OfficialEvidenceF1@10 difference is not below zero (the point estimate is at least 0; no significance is required for (b)).
2. The FROZEN configuration = the arm with the highest mean nDCG@10 among R0 and every arm adopted in step 1 (ties: the lower arm number).
   R0 is always eligible, so if nothing is adopted R0 is frozen. An adopted arm is judged against its stated comparator only: R2 can be adopted
   against R1 even when R1 was not adopted against R0; step 2 then keeps it only if its mean nDCG@10 is the highest.
3. No arm, metric, threshold or rule is added or changed after results have been seen. A failure of a step (for example the rewrite service)
   is reported and may be repaired by a dated Deviation that changes no scoring rule.

## 5. Generation arms on dev (descriptive; no decision rule, nothing is chosen from them)

- Questions: all 1,005 of `golden_set_v3.json`, except that B4 needs gold evidence (questions with at least one gold paragraph or caption). Paper mode.
- Generator: `claude-sonnet-5-5` through `AI_COMPLETE` (`generation.snowflake_model`), temperature 0, the output caps and prompts of `config.yaml` and
  `rag_core/prompts.py` at the code fingerprint of the run, local templates (never the Langfuse `production` label). Judge: as in `config.yaml`
  (`gemini-4-argon`, a different family, NOT calibrated against human labels). RAGAS is not run.
- Arms: B0 no retrieval (the question only; short mode); B1 the frozen retrieval configuration of section 4, top 5 passages (`pipeline.top_k`, a
  design default, not tuned; retrieval was compared at 10); B4 oracle: the gold evidence paragraphs and captions, up to 5, document order; B5 the
  WHOLE paper (title, abstract, every section, captions) as the context, never truncated. A paper that does not fit the model's context is a
  failed B5 row, counted and scored as no answer, not cut. B1, B4 and B5 run in short and long (claims) modes as in the 2026-11-30 baseline.
- Metrics as in `eval/run_baseline_eval.py` and the 2026-11-30 entries of `eval/PREREGISTRATION_gen.md`: judged correct over all answerable
  questions (primary, an abstention counts as wrong), abstention recall and false-abstention rate, citation validity and verified quotes (long mode), plus Qasper's official
  Answer-F1 (all questions) and, for long answers, official Evidence-F1 of the cited passages (`eval/official_metrics.py`). Disputed questions
  are excluded from the judged and abstention metrics and included in the official ones. Intervals: 95% paper-clustered bootstrap. Differences between arms
  are reported with intervals and are descriptive.
- Generation results never change the frozen retrieval configuration, the prompts or the generator. A change to any of them before the final
  run needs a dated Deviation written before the final run.

## 6. Caching, cost and limits of the run

- Query vectors (by model and text), rewrites and hypothetical passages (by model, prompt sha256 and input) are computed ONCE and cached on disk
  under `~/.local/share/advrag/eval_cache/`; the cache is never deleted without asking. This saves credits and makes every repeat identical for those steps, so a
  repeat run does not measure the nondeterminism of the LLM. Document vectors are embedded once per collection.
- Qdrant Cloud gets three new collections: R0 (MiniLM, raw chunks), R1 (Arctic, raw chunks) and one shared by R2, R3 and R4 (Arctic, header + chunk). No existing
  collection is changed or deleted. Chunk-id parity between collections is checked before any scored run. If the cluster's memory use passes 80% the build
  stops and the owner decides.
- Spend: the owner's trial balance and end date are in `docs/TODO.md` (USD 300 and 21 days as of 2026-12-09). The measured rate of the previous
  baseline was USD 15.21 per 222 questions for B0/B1/B1k10/B4 with judging; B5's long contexts are not in that rate, and the Arctic embedding
  of about 10,000 chunks twice has no measured cost. Each stage starts with a pilot (`--limit 10`) whose projected cost is shown; a stage whose
  projection exceeds one third of the remaining balance waits for the owner. This guard is procedural and may be changed by a dated Deviation.
  If the budget or the date cannot cover everything, an arm is dropped by a dated Deviation BEFORE it would run, in this order: R4, R3, B4; the
  final run (section 7) is never dropped.

## 7. The final test (once)

- Arms: the FROZEN retrieval configuration with the generator of section 5 ("frozen RAG": its long and short answers) and B5 (whole paper).
  Nothing else is run on the official test set. `eval/heldout.py freeze` is run only when the owner asks, with this file as the pre-registration;
  `open_heldout` returns the data once and records the opening in `eval/heldout_ledger.jsonl`. A crash mid-run is resumed from the caches with the
  same frozen configuration; the test set is never opened a second time, and nothing is tuned on it.
- Data flow (CLAUDE.md amendment of 2026-12-09): the test papers, chunks and questions may go to Snowflake Cortex (`AI_EMBED`, `AI_COMPLETE`) only.
  They may NOT go to Qdrant Cloud. The test-time index is therefore a LOCAL on-disk vector store built on the owner's machine from Cortex vectors,
  not the Qdrant Cloud cluster the dev arms use. If the owner wants otherwise, that is a dated Deviation before the freeze.
- Metrics: Qasper's official Answer-F1 and Evidence-F1 over every test question (`eval/official_metrics.py`; Evidence-F1 for frozen RAG long answers
  only; B5 has no passage evidence and reports none), judged correct over answerable questions (uncalibrated judge), abstention metrics. Comparison
  of frozen RAG against B5 on the same questions: mean difference of official Answer-F1 with a 95% paired bootstrap over questions (5,000, seed 0) and the
  paper-clustered interval, and win/loss/tie counts. No hypothesis test is run and no decision follows from it. The number of test questions is not read here.
- Every published number goes into `docs/CLAIMS_LOG.md` with its run folder and code fingerprint, labelled with the setting above.

## 8. Known limits and confounds

1. The dev set is not clean. Arm D, the chunker and the RRF weights were chosen with the old dev slice (40% of the 200 corpus papers), and the old 124-paper "test" slice
   was run once and is now dev. R0 is the configuration those choices produced; the other arms are untouched by them but are evaluated on papers already seen.
2. Four comparisons, no correction, and a per-question interval that understates uncertainty (questions of one paper are correlated). Adoption is a
   screening rule, not a significance claim.
3. R1 vs R0 changes the embedder, the dimension (384 to 1024) and the service (local model vs Cortex) together, and the document and query handling
   of `AI_EMBED` is a black box. R2 changes the dense and the bm25 text together, so it cannot say which part helped. R3 and R4 add an LLM
   call per question, with latency and cost the retrieval metrics do not show; latency is not part of any decision here.
4. Gold evidence is incomplete: annotators marked the paragraphs they used, so a correct alternative passage counts as a miss, and 92 evidence strings
   match no paragraph or caption at all (the ones inspected were section headings). Caption chunks add distractors for every arm.
5. R0 on Qdrant (sparse bm25 vectors, approximate HNSW) is not arm D on Chroma (SQLite FTS5, exact lexical): the two differ in the lexical leg. H7-Qdrant did not pass in an
   earlier pre-registration; the Qdrant store is the owner's choice of 2026-11-30.
6. The generation arms' judge is uncalibrated and the generator and the rewrite/HyDE model are the same model; judged-correct differences are indicative. `AI_COMPLETE` may serve
   a model whose weights change without notice; the run records the model id and the date, not the weights. B1 uses 5 passages from a configuration compared at 10.
7. Final-test confounds: the test index is local (exact search) while dev ran on Qdrant Cloud (approximate search); the test set is a different
   sample of papers; frozen RAG and B5 differ in far more than retrieval (cost, context length, citations).
8. The plan may not fit the trial balance or the end date (section 6). A dropped arm is reported, not hidden.

## Deviations

All entries are dated and were written BEFORE any scored run of this plan (no per-question retrieval metric of R0-R4 existed when they were written).
The original text above is unchanged (its sha256 is in `PREREGISTRATION_final.sha256`).

### 2026-12-09 (a) Collections, header separator, Arctic query side, window check

- **Collections built** (`scripts/build_dev281.py`, all from `corpus_dev281.json`, sha256 `86a4de14...2994`, 281 papers, 10,615 chunks, recursive chunker
  with the MiniLM tokenizer; every collection holds the same chunk ids; verified: point counts, chunk ids and sparse ids equal to the expected set):
  `dev281_minilm_raw` (R0), `dev281_arctic_raw` (R1), `dev281_arctic_headers` (R2, R3, R4). Cortex vectors: `snowflake-arctic-embed-l-v2.0`, 1,024
  dimensions, unit norm; documents embedded as given, no prefix. BM25 sparse vectors are made from each collection's own embedded text.
- **Header separator:** the header is `"<paper title> | <section title>\n<chunk text>"`, separator `" | "` (config `store.qdrant.header_separator`), NOT the `" > "`
  written in section 2. It is part of the ingest signature. Nothing else of section 2's header definition changes (embedded text and BM25 text only;
  stored passages, offsets and gold mapping are raw).
- **Arctic query side:** the model card (huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0, read 2026-12-09) says to put the prefix `"query: "`
  on QUERIES only (documents get none). Snowflake's AI_EMBED documentation (read 2026-12-09) lists no query/document distinction and no prefix, so
  nothing is added by the service. DECISION, taken from the model card before any retrieval score existed: every query embedded for R1-R4 (the
  question, and the rewrite of R3) carries `"query: "` (config `store.qdrant.query_prefix`); a HyDE passage (R4) is embedded as a document, without it.
  A 20-question sanity check afterwards (`scripts/prefix_check.py`, dense leg, `dev281_arctic_raw`, every 43rd answerable question) is reported for
  information only and changes nothing: nDCG@10 0.490 with the prefix vs 0.409 without, top-1 chunk identical for 10 of 20.
- **512-token window:** counted with Snowflake's own `AI_COUNT_TOKENS('ai_embed', model, text)` on EVERY chunk (no tokenizer was downloaded):
  longest raw chunk 319 tokens (mean 168.2), longest headed text 358 (mean 193.6); no text exceeds 512. (The `snowflake-arctic-embed-l-v2.0-8k` model exists; it is not used.)
- **Cost measured** (`runs/ingest_qdrant/dev281_*/manifest.json`, usage lookups by query tag in `docs/CLAIMS_LOG.md`): pilot of 10 chunks 7.6e-05 AI credits.

### 2026-12-09 (b) R3 and R4: model, prompts and lists (the owner's instruction of this date replaces the model and two prompt details of section 2)

- **Model:** `claude-haiku-5-5` through the Snowflake gateway (`SnowflakeSqlProvider`, AI_COMPLETE), temperature 0, one sample, 1,024 output tokens, replaces
  `claude-sonnet-5-5`. If that model is not available on the account the arm is reported as not run (no other model is substituted).
- **R3 (rewrite):** system and user prompts exactly as in section 2 (`rag_core/prompts.py`: `TRANSFORM_SYSTEMS["rewrite"]`, `TRANSFORM_PROMPT_VERSION` 2026-12-10.1).
  Four ranked lists of 20 candidates, weights 1.0, 1.0, 0.7, 0.7, RRF k=60 (unchanged).
- **R4 (HyDE):** the passage is asked for as "2 to 3 sentences" (not "about 80 words"); the user message is the question only (unchanged). Retrieval
  uses the same FOUR lists as R3: dense and bm25 of the question, dense and bm25 of the passage (the passage is embedded as a document and also
  searched by bm25). Section 2 had bm25 on the question alone and the dense list on the passage alone; this replaces it. A failed or empty passage
  (or one longer than 120 words) is replaced by the question (duplicate lists) and counted, as for R3.
- Prompt hashes are recorded in each run's `config.json` through the code fingerprint; the texts are those of `rag_core/prompts.py` at that fingerprint.

### 2026-12-09 (c) Statistics

- Comparisons 1-4 are computed with `python eval/compare.py --no-cluster --no-holm`: the PRIMARY interval is the pre-registered per-question paired
  bootstrap (5,000 resamples, seed 0). The paper-clustered interval is reported next to it as a robustness column; it is NOT the decision interval.
- Per-leg results (dense only, bm25 only) for R0, R1 and R2 (arms `R0V`, `R0L`, `R1V`, `R1L`, `R2V`, `R2L`) are reported as diagnostics; no decision uses them.
- Retrieval runs on dev use the cached query vectors (`rag/query_vectors.py`) and run offline with `DB_WORKERS = 3` concurrent Qdrant requests. The
  Cortex query-embedding time is the time measured when each vector was cached (one query at a time); the Qdrant search time is measured in the run.

### 2026-12-10 (d) Generation stage: spend guard and B5 sample

- The 10-question pilot (`--limit 10`, B0, B1 frozen R4, B4, B5) cost USD 2.44 with judging (generator 1.55, judge 0.89); B5 is 1.30 of the generator cost
  (about 50,000 prompt tokens per question). Projected to all dev questions: about USD 245, of which B5 about USD 130. That is above one third of the remaining balance.
- The owner asked for the work to finish unattended without approval requests, so the guard is changed here, before any paid generation run:
  1. B0, B1 (frozen configuration) and B4 run on ALL dev questions (projected about USD 70 with judging).
  2. B5 runs on a seeded sample of 250 dev questions (`--sample 250`, seed 0, the share of unanswerable questions kept), with B0, B1 and B4 on the same sample
     so B5 vs B1 and B4 vs B1 are paired on identical questions (projected about USD 60). B5 results are labelled as a sample result.
  3. If the balance or the date cannot cover this, B5 is cut to the sample alone; B0, B1 and B4 are never dropped.
- Sample runs are not logged as claims by the harness; their rows go to the claims log by hand, labelled DEV and SAMPLE.

### 2026-12-10 (e) Test-time index: Qdrant Cloud collections (the owner's instruction replaces the local-store sentence of section 7)

- Written BEFORE the freeze and before the official test set was opened. The owner's instruction of 2026-12-10 for the single final evaluation: build NEW
  Qdrant collections `test416_frozen` (the frozen chunking, headers, header separator and Arctic vectors from Cortex: the same configuration as
  `dev281_arctic_headers`, arm R4) and `test416_minilm_raw` (arm R0: MiniLM vectors, raw chunks), with the same builder as the dev collections, and delete
  `test416_minilm_raw` and `dev281_minilm_raw` afterwards, keeping `test416_frozen`.
- This replaces the sentence of section 7 that the test-time index is a local on-disk store and that the test text may not go to Qdrant Cloud. From this
  deviation on, the official test papers' chunks and their vectors may go to Snowflake Cortex (`AI_EMBED`, `AI_COMPLETE`) and to the owner's Qdrant Cloud
  cluster, and to no other service. Nothing else of section 7 changes: arms, metrics, caching, one opening.
- The retrieval arms frozen are R0 and R4; at test time R0 runs on `test416_minilm_raw` and R4 (frozen RAG) on `test416_frozen`. Settings are those of
  `eval/final_freeze.json` (top_k 10, candidate_k 20, RRF k 60, weights 1.0/0.7, HyDE, `"query: "` prefix, no reranker; generation as in section 5, 5 passages).
- Not decided here: whether B5 runs on all test questions or a seeded sample (deviation (d) applies to dev only). It is decided by a further dated
  Deviation from the pilot cost before any paid test generation, and before any test score exists.
