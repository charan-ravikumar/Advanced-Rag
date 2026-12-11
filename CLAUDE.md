# CLAUDE.md — current-state guide

The previous 410-line rulebook is kept at `docs/archive/CLAUDE_v1.md` (history; where it differs from this file, this file wins).
Rewritten 2026-12-09.

## What this is
A retrieval-augmented question-answering system over the Qasper corpus (scientific papers): hybrid retrieval, cited answers,
an offline evaluation harness with pre-registered experiments, and a hosted demo.

## Architecture
```
Streamlit client (app/)  --HTTP/SSE-->  FastAPI server (api/)  -->  RagService (rag_core/)
                                                                      |-- Retriever (rag/): dense + sparse (bm25) search, fusion
                                                                      |-- Qdrant Cloud (db/qdrant.py): the only index
                                                                      '-- Snowflake Cortex (rag_core/snowflake_sql.py)
```
- `rag/` chunkers, embedders, fusion, retriever, ingestion, rerankers (offline only), sparse weights.
- `rag_core/` answer pipeline: prompts, structured claims with verified quotes, gateway, tracing, metrics, caches.
  Import-safe: no client, model or network at import. Credentials come only from the environment.
- `db/` `qdrant.py` (cloud store), `serving.py` (picks the served collection), `store.py` (local Chroma, offline/dev only),
  `postgres.py` (experimental).
- `api/` the only place the answer pipeline runs; `app/` is a client of it and never runs `rag_core` in-process.
- `eval/` retrieval and generation evaluation, pre-registrations, held-out loader. `scripts/` ingestion, builds, reports.
- `config.yaml` is the single configuration (`store.*`, `generation.*`, `app.*`, `tracing.*`).

## Serving design: Snowflake only, Qdrant only (owner decision, 2026-12-09)
- Every model call in the deployed app goes to Snowflake Cortex: query embedding (`snowflake-arctic-embed-l-v2.0`),
  query rewriting, and answers (`AI_COMPLETE`, model in `generation.snowflake_model`).
- Qdrant Cloud is the only index (dense vector + `bm25` sparse vector per chunk). Fusion happens in `rag/retriever.py`.
- No embedding model and no reranker is loaded in the API process when serving. Local models (MiniLM, the cross-encoder,
  Qwen3 on Cloudflare) are allowed for offline evaluation only.
- STATE (2026-12-11): done. Merged in PR #26; `config.yaml` serves `store.qdrant.serving: dev281_arctic_headers` with
  `serving_transform: hyde` (the frozen arm R4 of `eval/final_freeze.json`, the configuration the official test measured);
  Docker ingest builds the same collection (PR #32). `dev200_minilm` and the MiniLM/Qwen3 collections are offline only.
  Never present a number measured on one configuration as measured on another.

## Environments and tests
- Python: the project virtualenv (this Mac: `~/.venvs/advrag`; RAGAS only in `~/.venvs/advrag_eval`, pinned in
  `requirements-eval.lock`). Pin every new dependency in `requirements.lock`.
- Everyday tests, from the repo root: `pytest --fast -p no:cacheprovider -q -rs` (about 5 minutes; skips tests marked `slow`).
- Full tests: `pytest -p no:cacheprovider -q -rs` (run before quoting a chunking result or finishing a large task).
- Known baseline (2026-12-09): 22 failures in `tests/unit/test_postgres_unit.py` because `psycopg` is not installed in the
  local venv. Anything else failing is new.
- Tests are hermetic: `tests/conftest.py` blocks non-loopback network access and `chromadb.CloudClient`; unit tests use fake
  providers and in-memory Qdrant. Hypothesis profile `ci` is the default; `explore` (env `ADVRAG_HYPOTHESIS_PROFILE`) hunts
  bugs, and every failure it finds must be pinned with `@example`.
- CI (`.github/workflows/ci.yml`): ruff, mypy (rag_core), pytest --fast, Docker smoke test, pip-audit, service-container jobs.
  `main` is protected: push a branch, open a pull request, merge after the checks pass.

## Where data and runs live
- `runs/` one folder per run (config, metrics, fingerprint); `runs/index.jsonl` is built by `scripts/runs_index.py` (never
  edit by hand; re-run it after adding a run folder and commit it).
- `docs/CLAIMS_LOG.md` every published number: metric, value, run folder, code fingerprint (`python -m utils.fingerprint`,
  sha256 over all `.py` and `.yaml` files). No number goes into README or docs without a saved run and a log row.
- `app_data/` is what the app's Evaluation and About tabs read, built by `scripts/build_app_artifacts.py` (`--check`).
- Local stores (offline only): Chroma under `$CHROMA_LOCAL_PATH` (`chroma_v2` is current), SQLite lexical indexes next to it,
  eval caches under `~/.local/share/advrag/eval_cache/` (they hold paid work: never delete without asking).
- Qdrant collections are named in `config.yaml` under `store.qdrant.collections`; runbook: `docs/runbook_qdrant.md`.
- Plans, estimates and the trial balance: `docs/TODO.md`. Decision log: `PROJECT_CONTEXT.md` (local, git-ignored; the
  repository is public, so never commit it).

## Evaluation: the one rule that matters
**The official Qasper test set is opened ONCE, through `eval/heldout.py`, after the configuration is frozen.**
- Only `eval/heldout.py` may touch it (`%LOCALAPPDATA%\advrag\heldout\qasper_test_v0.3` or the owner's equivalent). Never open,
  read, print, copy or ingest those files elsewhere. `python -m eval.heldout verify|status` is safe (hashes only).
- Order: pre-registration (never edit the original text; append dated `## Deviations`) -> `freeze` (writes
  `eval/heldout_freeze.json`, never recreate) -> a single `open_heldout` with explicit confirmation, recorded in
  `eval/heldout_ledger.jsonl`. Never tune on it.
- Its text may go to Snowflake Cortex (`AI_EMBED`, `AI_COMPLETE`) for that one run and to no other service.
- Separate from it: the `split.json` "test" split is a held-out slice of the DEV papers and was already run once
  (`eval/test_ledger.jsonl`). Dev numbers are for development only and never go into README or the claims log.
- Compare arms only with `eval/compare.py` (paired, paper-clustered bootstrap, Holm correction). Paper mode is primary;
  corpus modes are labelled extensions.

## Safety and hygiene
- Never open, print or grep the values of `.env` or any key. Check presence by name (`rag_core.env.present`). `.env` is read
  only by `rag_core/env.py::load_env()` from entry points, never at import.
- Only public Qasper text and questions may go to Snowflake, Langfuse, Qdrant, Cloudflare (Cloudflare only for offline
  evaluation). Never send repo code or private data to a service.
- Qdrant: URL and key only from `QDRANT_CLUSTER_ENDPOINT` / `QDRANT_API_KEY`. Delete a collection only when the owner
  names it; no application code deletes or replaces one.
- Changing a chunking module changes the ingest signature; ingestion then refuses to write to a store built with another.
  Ask before re-ingesting.
- Snowflake calls cost money: run `--limit 10` first after a model or prompt change and show the projected cost.
- Do not add OpenTelemetry auto-instrumentation, per-chunk spans or per-delta spans (free-plan budgets); metric attributes stay
  small closed sets and never contain question, passage, answer, session id or key.
- Prompt wording changes bump `PROMPT_VERSION`. Prices in `generation.prices` come only from `scripts/fetch_prices.py`.

## Working style
Small steps; run the fast tests after each change and show the output; never claim something works without running it;
append an entry to `PROJECT_CONTEXT.md` after each task using the template at its top.
