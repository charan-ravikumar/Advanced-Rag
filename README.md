# Advanced RAG: hybrid retrieval, a resilient LLM gateway, and a pre-registered evaluation

[![CI](https://github.com/charan-ravikumar/Advanced-Rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/charan-ravikumar/Advanced-Rag/actions/workflows/ci.yml)

Question answering over scientific papers ([Qasper](https://allenai.org/data/qasper)), served as a FastAPI service with cited answers and a Streamlit client.

Data: Qasper (Dasigi et al., 2021, [arXiv 2105.03011](https://arxiv.org/abs/2105.03011)) by the Allen Institute for AI, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code is MIT-licensed ([LICENSE](LICENSE)).

- **Retrieval**: vector search (Snowflake Arctic embeddings through Cortex, with the paper and section title in each chunk, and a HyDE rewrite of the question) plus BM25 keyword search, both on **Qdrant Cloud**, fused with weighted RRF in this project's code. The configuration was frozen with a protocol written **before** the test run and then measured once on Qasper's official test set; the app serves that same configuration.
- **Answers**: a gateway to Claude (`claude-sonnet-5-5`) on Snowflake Cortex with timeouts, bounded retries, a circuit breaker and typed errors. Long answers are schema-constrained structured output: claims, each citing the passages it relies on with a word-for-word quote. The code checks every citation against the passages that were sent and looks every quote up in its passage. The model may abstain.
- **Service**: async endpoints, Pydantic schemas, answers as server-sent events, per-key rate limits, strict input validation, auto-generated OpenAPI docs.

On Qasper's official test set (416 papers, 1,450 questions, opened once), the frozen system scores **54.97 Answer-F1** and **51.39 Evidence-F1**, against 33.63 and 29.85 for the published LED-base baseline and 60.92 and 71.62 for human annotators. Giving the model the whole paper instead of five retrieved passages is **3.8 points better** on Answer-F1 but costs about three times as much per correct answer. Every figure below can be traced to a saved run in [docs/CLAIMS_LOG.md](docs/CLAIMS_LOG.md).

- **Evidence rule:** a performance number appears in this README only if it has a row in the claims log (metric, value, run folder, code fingerprint).
- **Scope:** a local demo. One process, one shared bearer token at most, no per-user accounts, and load tests of retrieval only, on one machine (see [Limitations](#limitations)).

---

## Architecture

```mermaid
flowchart LR
    subgraph Client
        UI[Streamlit app<br/>app/]
    end
    subgraph Server["API process (no model, no local index)"]
        API[FastAPI<br/>api/] --> SVC[RagService<br/>rag_core/]
        SVC --> RET[Retriever: dense + BM25,<br/>weighted RRF fusion<br/>rag/]
    end
    subgraph Snowflake["Snowflake Cortex"]
        EMB[AI_EMBED<br/>Arctic embeddings]
        LLM[AI_COMPLETE<br/>HyDE: Claude Haiku<br/>answers: Claude Sonnet]
    end
    subgraph Qdrant["Qdrant Cloud"]
        COL[(dev281_arctic_headers<br/>dense + bm25 vectors)]
    end
    UI -->|HTTP / SSE| API
    SVC -->|HyDE rewrite, answer| LLM
    RET -->|query vectors| EMB
    RET -->|search| COL
    subgraph Offline["Offline only"]
        EVAL[eval/ + scripts/<br/>pre-registered runs] --> RUNS[(runs/ and<br/>docs/CLAIMS_LOG.md)]
    end
    RUNS -.->|app_data/results.json| UI
```

The Streamlit app is only a client; every model call goes to Snowflake Cortex and Qdrant is the only index. Evaluation runs offline and its saved
numbers are what the app's Evaluation tab shows. The request pipeline is drawn in more detail under [How it works](#how-it-works).

---

## Results on Qasper's official test set (run once, 2026-12-10)

The configuration was frozen first ([eval/PREREGISTRATION_final.md](eval/PREREGISTRATION_final.md), `eval/heldout_freeze.json`). The official test file was then opened once, through [eval/heldout.py](eval/heldout.py), and the opening is recorded in `eval/heldout_ledger.jsonl`. Deviations from the plan are listed in [eval/PREREGISTRATION_final_test_deviations.md](eval/PREREGISTRATION_final_test_deviations.md). Setting: 416 papers, 1,450 questions (1,207 answerable, 79 unanswerable, 164 where the annotators disagree), and the question's paper is given. The file holds 1,451 questions: one (`2003.04707:b54525a0…`) has its evidence only in a table or figure, so it has no usable text reference for answer scoring; retrieval keeps it (1,208 answerable) and scores it 0. Brackets are 95% bootstrap intervals over questions. Report: `runs/final/20261210T141905Z_report`. The run folders hold numbers only; the test text is not in the repository.

**Retrieval** (1,208 answerable questions with annotated evidence, 10 passages retrieved):

| Arm | Embeddings | Chunk text | Query | nDCG@10 | Evidence-F1@10 (official) |
|---|---|---|---|---|---|
| R0 (earlier frozen setup) | MiniLM | raw | as asked | 0.476 [0.459, 0.494] | 0.151 [0.145, 0.157] |
| **R4 (frozen, served)** | Arctic via Cortex | title and section header | HyDE | **0.598 [0.581, 0.615]** | **0.175 [0.169, 0.181]** |

Both arms use hybrid search (vector plus BM25, weighted RRF) on Qdrant and no reranker.

**Answers** (all 1,450 questions; Claude `claude-sonnet-5-5` on Snowflake Cortex; official Qasper metrics on a 0-100 scale):

| System | Answer-F1 | Evidence-F1 | Judged correct, PPI-corrected | USD per correct answer (short / all modes) |
|---|---|---|---|---|
| **Frozen RAG** (R4, 5 passages sent) | **54.97 [52.94, 56.99]** | **51.39 [49.53, 53.19]** | 0.813 [0.755, 0.871] | 0.0122 / 0.0430 |
| Whole paper as context (no retrieval) | 58.76 [56.89, 60.62] | | not quotable (see below) | 0.0423 / 0.1373 |
| LED-base, published ([Dasigi et al. 2021](https://arxiv.org/abs/2105.03011)) | 33.63 | 29.85 | | |
| Human, published (same paper; one annotator scored against the others, a lower bound) | 60.92 | 71.62 | | |

- **Frozen RAG minus whole paper**, paired, on Answer-F1: **-3.79 [-5.32, -2.27]** points (wins 378, losses 483, ties 589). The whole paper wins more often, at about three times the cost per correct answer.
- **Two Evidence-F1 scales:** the retrieval 0.175 is Qasper's evidence F1 of the 10 retrieved passages taken as the predicted evidence, on a 0-1 scale and held down by precision (ten passages against the few gold paragraphs a question has), while the answer 51.39 is the same metric on only the passages the long answer cites, on the paper's 0-100 scale.
- **LED-base** is a fine-tuned model from 2021, not a retrieval system; it is a reference point, not a like-for-like comparison. LED-large reaches 39.37 Evidence-F1.
- **Judged correct**: an LLM judge (raw 0.737 for frozen RAG), corrected with prediction-powered inference using a rectifier fitted on human labels from the development papers. A figure is quoted only if judge and human labels agree with kappa of at least 0.6 (0.69 for frozen RAG). For the whole-paper arm kappa is 0.53, so its corrected figure is **not quotable**. The check of whether each claim is supported by its quote did not agree with the human labels at all, so no support rate is quoted.
- **Cost per correct answer** is the measured Cortex cost of the generator and judge calls divided by the answerable questions judged correct (raw judge); "short" counts the short-answer calls, "all modes" adds the long cited answers.

---

## Earlier result: held-out slice of Qasper dev (older configuration, 2026-11-22)

This is the project's first experiment and it describes an **older configuration** (MiniLM, local Chroma store), not the served one. **It is not Qasper's official test set.** This project drew 200 papers from the official Qasper **dev** file and split them by paper into a development part and a held-out part. "Test split" in this repository means that held-out part. Questions whose evidence is only in tables or figures are excluded.

Setup: **292** answerable questions from **124** papers, paper mode (the question's paper is given), retrieval only, `all-MiniLM-L6-v2`, local Chroma store, 10 passages retrieved. Metric: nDCG@10 with span-based relevance. Run folder: `runs/eval/20261122T144233Z_3afc204d_test_paper`. The test split was evaluated once (`eval/test_ledger.jsonl`), after the configuration was frozen (`eval/test_freeze.json`). Dev-split numbers are for development only and are not quoted here.

| Arm | Chunking | Retrieval | Reranker | nDCG@10 [95% CI] |
|---|---|---|---|---|
| A | recursive | vector only | no | 0.430 [0.394, 0.466] |
| **D (frozen)** | recursive | hybrid (RRF k=60, weights 1.0 / 0.7) | no | **0.456** [0.419, 0.492] |
| F | semantic | hybrid (RRF) | no | 0.463 [0.427, 0.497] |
| G | recursive | hybrid (RRF) | cross-encoder, top 20 | 0.514 [0.478, 0.550] |

The pre-registered comparisons, with a paired per-question bootstrap (5,000 resamples, seed 0) and no correction for the three comparisons.
Intervals: [runs/analysis/20261211T102721Z_3e2d67f9_readme_addenda](runs/analysis/20261211T102721Z_3e2d67f9_readme_addenda). These were first published with paper-clustered intervals and a Holm
correction; those numbers are archived in [docs/archive/2026-12-11_clustered_holm_numbers.md](docs/archive/2026-12-11_clustered_holm_numbers.md).

| Comparison | Difference in nDCG@10 | Per-question 95% CI | Wins / losses / ties | Verdict |
|---|---|---|---|---|
| A vs D (vector-only vs hybrid) | A - D = -0.027 | [-0.049, -0.004] | 77 / 125 / 90 | interval excludes 0: hybrid is higher, by a small margin |
| F vs D (semantic vs recursive chunks) | F - D = +0.006 | [-0.011, +0.024] | 107 / 82 / 103 | interval includes 0: no difference shown |
| D vs G (without vs with reranker) | D - G = -0.058 | [-0.084, -0.033] | 78 / 136 / 78 | **interval excludes 0**: G is higher |

Other metrics for the frozen configuration D: MRR 0.434, HitRate@5 0.682, EvidenceRecall@10 0.705, EvidenceF1@5 0.210.

Retrieval latency, CPU only (no GPU, 4 logical CPUs), excluding any LLM call:

| Configuration | p50 | p95 |
|---|---|---|
| D (local Chroma store) | 60 ms | 286 ms |
| G (D + rerank), total | 1,242 ms | 1,942 ms |
| G, rerank stage only | 1,191 ms | 1,848 ms |

**What I took from it.** Hybrid search beat vector-only search by a small margin and semantic chunking gave no gain; the cross-encoder reranker gave the largest gain, but it costs about 1.2 s per query on this CPU, so it was not adopted. The later frozen configuration (R4 above) got its gain from better embeddings, title and section headers in the chunks, and HyDE instead.

### What is measured is what is served

The app serves the frozen arm R4: the same embeddings, chunk text, HyDE rewrite, fusion settings and answer model, and five passages sent to the model, as in the official test run. One thing differs, the corpus: the app searches the 281 development papers (`dev281_arctic_headers`), while the test run searched the 416 test papers in a collection built the same way (`test416_frozen`).

---

## How it works

```mermaid
flowchart LR
    UI[Streamlit UI] -->|POST /v1/ask, SSE| Q[Question]
    Q --> G[Guards: validation, rate limit, daily budget]
    G --> C{Answer cache}
    C -- hit --> A
    C -- miss --> H[HyDE rewrite: Claude Haiku on Snowflake]
    H --> E[Embed: Arctic on Snowflake]
    E --> V[Qdrant vector search]
    G --> L[Qdrant BM25 keyword search]
    V --> F[Weighted RRF fusion]
    L --> F
    F --> X[Token-budgeted context]
    X --> LLM[LLM gateway: Claude Sonnet 5.5 on Snowflake]
    LLM --> A[Structured claims with quotes, checked; or abstention]
    A -->|sources, token..., done| UI
```

- **Ingestion** ([rag/ingestion.py](rag/ingestion.py), [scripts/ingest.py](scripts/ingest.py)): offset-preserving chunking, deterministic chunk ids, incremental upserts, an ingest signature that refuses a store built with different chunking code, and a post-run check that the vector and lexical indexes hold the same ids.
- **Retrieval** ([rag/retriever.py](rag/retriever.py), [rag/fusion.py](rag/fusion.py)): one `Retriever` class used by both the service and the evaluation runner. The served store, embeddings and query rewrite are the ones measured on the official test set (see [What is measured is what is served](#what-is-measured-is-what-is-served)). Reports per-stage latency.
- **Generation** ([rag_core/](rag_core)): `LLMGateway` with a per-call timeout, bounded retry with backoff and jitter, a circuit breaker, and typed errors. It accepts an ordered provider list (failover only before the first streamed token), but only the Snowflake SQL provider is configured, so no failover is in use. That route does not stream: the answer arrives as one piece. The long answer is requested with a per-request JSON schema whose source ids are exactly the ids that were sent ([rag_core/claims.py](rag_core/claims.py)); a reply that does not follow it is reported as invalid output and the passages are shown instead. Prompts are versioned with a local fallback. Only complete, cited, non-degraded answers are cached; the cache key includes the retrieval config, index version, embedder revision, prompt hash and model.
- **Safety and cost**: prompt-injection escaping of questions and passages, a daily answer budget, per-key rate limits, masked tracing by default. API keys are read from the environment only and are never logged. The injection tests ([test_prompt_injection.py](tests/unit/test_prompt_injection.py), [test_rag_core_prompts.py](tests/unit/test_rag_core_prompts.py)) check the trust boundaries around the model; they do not show that a real model resists an injection.
- **Tracing**: optional OpenTelemetry tracing ([rag_core/otel_tracing.py](rag_core/otel_tracing.py)), exported over OTLP to Langfuse, which shows it as an LLM trace, and optionally to any other OTLP backend (`tracing.exporters`). Generation spans carry the OpenTelemetry GenAI attributes. The tracer is wrapped so that a tracing failure can never change an answer.
- **API** ([api/](api)): FastAPI over the same `RagService`; see [API](#api).
- **App** ([app/](app)): Streamlit with chat, evaluation, observability and about tabs. It is a **client of the API**: it opens no index and holds no model or key ([app/remote.py](app/remote.py) adapts the API to the interfaces the UI uses). The evaluation tab reads only `app_data/results.json`, which is built from the claims log and refuses a number with no run folder.

## API

Interactive docs at `/docs` (OpenAPI at `/openapi.json`) once the server is running. Errors are `{"error": {"code", "message"}}`.

| Method and path | What it does |
|---|---|
| `POST /v1/ask` | the answer as server-sent events: `sources`, then `token` events, then `done` (the full `AnswerResult`); a typed `error` event may precede `done` |
| `POST /v1/answer` | the same pipeline as one JSON body (`AnswerResult`) |
| `POST /v1/retrieve` | retrieval only: the best passages, no model call |
| `POST /v1/feedback` | a thumbs up or down for an answer (saved locally, forwarded to Langfuse when the answer was traced) |
| `GET /v1/health` | liveness |
| `GET /v1/ready` | readiness with the self-check (index, models, keys) |
| `GET /v1/meta` | what is running, the limits and the daily budget |
| `GET /v1/observability` | the shared Langfuse metrics snapshot |

- **Order of checks for a query:** authentication, readiness, per-key rate limit (429), question validation (422), queue limit (503), daily budget. A question over the daily budget is still answered with HTTP 200: the retrieved passages and a `daily_budget_reached` error, never a model call.
- **Concurrency and backpressure** ([rag/concurrency.py](rag/concurrency.py)): the vector and lexical legs run at the same time; query embedding and reranking run in bounded worker pools, store reads in another (with the local store, one pooled SQLite connection per database worker). When `app.retrieval_max_in_flight` requests are already in retrieval, the next one gets HTTP 503 `overloaded` with `Retry-After`. With the local Chroma store, on one 8-CPU machine, the sustained rate of `/v1/retrieve` at p95 <= 300 ms went from 20 requests/s to 35 to 50 across two repeats ([claims log](docs/CLAIMS_LOG.md); [scripts/load_test.py](scripts/load_test.py)). Against Qdrant Cloud from one machine, at p95 <= 1000 ms, it was 5 requests/s with 4 database workers (two runs) and 10 to 30 with 16 (four runs; same claims log).
- **Rate limiting** ([api/limits.py](api/limits.py), `slowapi`): keyed by the `X-Session-Id` header when it is a well-formed id, else by client address. `ask`, `answer` and `retrieve` share one bucket per key; feedback has its own. The client chooses that header, so a higher ceiling per client address applies as well (60 queries a minute and 500 a day by default; the UI sends all its visitors from one address; set `app.address_rate_limit_requests: 0` for a load test). The numbers come from `app.*` in [config.yaml](config.yaml). Limits are in memory and per process.
- **Validation** ([api/schemas.py](api/schemas.py)): request bodies refuse unknown fields; paper, session, request and trace ids must be plain tokens; bodies over 16 KB are refused before they are read. Control and invisible characters are removed from the question.
- **Authentication:** none by default. Set `ADVRAG_API_TOKEN` on the server to require `Authorization: Bearer <token>` on everything except `/v1/health`.

Example (server-sent events; with the Snowflake SQL route the answer text arrives in one piece):

```powershell
curl.exe -N -X POST http://127.0.0.1:8000/v1/ask -H "Content-Type: application/json" -d '{\"question\": \"What dataset do they use?\"}'
```

## Evaluation method

Written down before the test run in [eval/PREREGISTRATION.md](eval/PREREGISTRATION.md) (its sha256 is checked by the runner):

- Dev/test split by **paper**, not by question.
- Arms, metrics, comparisons and the decision rule fixed in advance; deviations are appended, never rewritten.
- The test split runs only with an explicit flag and a frozen config, and is recorded in a ledger. It has been run once.
- The official Qasper test set has its own pre-registration ([eval/PREREGISTRATION_final.md](eval/PREREGISTRATION_final.md)) and is opened only by [eval/heldout.py](eval/heldout.py), once, after the freeze.
- Paired per-question bootstrap, 5,000 resamples, no multiplicity correction ([eval/compare.py](eval/compare.py)). The project's own TEST-split comparisons were pre-registered with paper-clustered intervals and Holm; the switch is a dated deviation in [eval/PREREGISTRATION.md](eval/PREREGISTRATION.md) and the earlier numbers are archived.
- Retrieval evaluation calls only `Retriever.retrieve`: no LLM, no network.

## Technology

Python 3.13, FastAPI and uvicorn, Streamlit, Qdrant Cloud (or Chroma with SQLite FTS5 offline), Snowflake Cortex (Arctic embeddings and
Claude), sentence-transformers (MiniLM and a cross-encoder, offline evaluation only), OpenTelemetry with Langfuse and Grafana Cloud, pytest with Hypothesis, ruff, mypy, Docker.

## Design decisions

- **Fusion in project code**, not in the database, so every store ranks the same way.
- **The UI is only a client**: models, index and keys live in the API process.
- **Citations are structured output**, checked against the passages sent. A found quote does not show that it supports the claim.
- **Snowflake and Qdrant only when serving**: every model call goes to Cortex and Qdrant is the only index, so the API loads no model.
- **No reranker** in the served configuration: it helped on the earlier held-out slice but costs over a second per query on CPU.

## Quick start (Windows, local)

Requires Python 3.13. The environment below follows the standing rules in [CLAUDE.md](CLAUDE.md): a venv outside OneDrive, packages from the configured index, and models loaded from the local HuggingFace cache only (pinned revisions in [config.yaml](config.yaml); the code never downloads them).

```powershell
python -m venv "$env:LOCALAPPDATA\advrag\venv"
& "$env:LOCALAPPDATA\advrag\venv\Scripts\python.exe" -m pip install -r requirements.lock
& "$env:LOCALAPPDATA\advrag\venv\Scripts\python.exe" -m pip install -e . --no-deps

# only if the served Qdrant collection does not exist yet: build it (needs the QDRANT_* and SNOWFLAKE_* variables; resumable;
# never clears a collection). For an offline local store instead, set $env:ADVRAG_STORE = "chroma" and $env:CHROMA_LOCAL_PATH.
& "$env:LOCALAPPDATA\advrag\venv\Scripts\python.exe" scripts\ingest.py --strategy recursive

# 1) start the API (opens the Qdrant collection, loads no model; needs SNOWFLAKE_ACCOUNT_URL and SNOWFLAKE_PAT in the environment or in .env)
& "$env:LOCALAPPDATA\advrag\venv\Scripts\python.exe" -m uvicorn api.main:app --host 127.0.0.1 --port 8000
#    docs: http://127.0.0.1:8000/docs    readiness: http://127.0.0.1:8000/v1/ready

# 2) in a second terminal: the Streamlit UI, a client of the API
& "$env:LOCALAPPDATA\advrag\venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py
```

Without Snowflake credentials the API still retrieves and the app shows the passages. If the UI cannot reach the API it shows an error screen with the failed check. Keep the API bound to 127.0.0.1 unless `ADVRAG_API_TOKEN` is set.

On macOS or Linux:

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e . --no-deps
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000   # terminal 1
.venv/bin/python -m streamlit run app/streamlit_app.py                  # terminal 2
.venv/bin/python -m pytest --fast -p no:cacheprovider -q -rs            # tests
```

`APP_ACCESS_CODE`, `ADVRAG_API_TOKEN`, `ADVRAG_API_URL`, `ADVRAG_STORE` and `ADVRAG_INDEX_DIR` are **not** read from `.env` by the Python
entry points (only Docker Compose and Streamlit secrets supply them that way): export them in the shell.

### Configuration

Settings live in [config.yaml](config.yaml). Environment variables (values are never printed; `.env.example` lists names only):

| Variable | Read by | Purpose |
|---|---|---|
| `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY` | API | the served index ([runbook](docs/runbook_qdrant.md)) |
| `ADVRAG_STORE` | ingestion, evaluation | optional: `qdrant` (default, from `config.yaml`) or `chroma` (offline only; the API serves Qdrant only) |
| `ADVRAG_INDEX_DIR` or `CHROMA_LOCAL_PATH` | ingestion, evaluation | `chroma` only: folder of the store (no default: nothing opens a store you did not name) |
| `SNOWFLAKE_ACCOUNT_URL`, `SNOWFLAKE_PAT` | API | query embeddings (`AI_EMBED`), the HyDE rewrite and answers (`AI_COMPLETE`); answers arrive at once, not streamed |
| `SNOWFLAKE_WAREHOUSE` | API | optional; otherwise the user's default warehouse |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | API | optional tracing and metrics |
| `ADVRAG_API_TOKEN` | API and UI | optional shared bearer token |
| `ADVRAG_API_URL` | UI | where the API is (default `http://127.0.0.1:8000`) |
| `APP_ACCESS_CODE` | UI | optional access code for the page |

### Tests

```powershell
pytest --fast -p no:cacheprovider -q -rs   # everyday run, skips tests marked slow
pytest -p no:cacheprovider -q -rs          # full run, more Hypothesis examples
```

The suite is hermetic: it blocks non-loopback network access and `chromadb.CloudClient`, and uses fake providers instead of real keys.

## Continuous integration

Every push and pull request runs [ci.yml](.github/workflows/ci.yml): ruff, mypy on `rag_core`, the fast test subset (slow and model tests are skipped), the Qdrant and Postgres integration tests against service containers, a Docker build with a smoke test that starts the API and the UI with no key, model or index and checks that `/v1/ready` names the failing Snowflake and Qdrant checks and that no local model was loaded, and `pip-audit` on the runtime lock. Advisories that are ignored are listed with their reasons in [pip-audit-ignore.txt](.github/pip-audit-ignore.txt). The badge does not cover answer quality: no model is called. CI also rebuilds [runs/index.jsonl](runs/index.jsonl), one row per saved run (code fingerprint, config hash, split, metrics), and fails if the committed file is out of date; after adding a run, run `python scripts/runs_index.py`.

## Docker

`compose.yaml` runs the API and the UI from one image. The build uses public PyPI at the locked versions plus PyTorch's public CPU wheel index; it needs no credentials. The image holds code and packages only: the index and API keys are supplied at run time.

```bash
# only if the served collection does not exist yet (it lives in Qdrant Cloud, so normally it does): build it.
# Builds `dev281_arctic_headers` (store.qdrant.serving) with Arctic vectors from Snowflake Cortex, so it needs the QDRANT_*
# and SNOWFLAKE_* variables, plus the MiniLM tokenizer in your HuggingFace cache (it decides the chunk boundaries).
# Resumable: papers already stored are skipped and vectors are cached in the data volume.
docker compose run --rm --build ingest

# API on http://127.0.0.1:8000/docs, UI on http://127.0.0.1:8501
docker compose up --build

docker compose down        # stop (the index is in Qdrant Cloud; the data volume keeps ingest manifests, the vector cache and feedback)
```

- **Models:** the API and the UI load none and need no HuggingFace cache: queries are embedded (Arctic), rewritten (a HyDE passage by Claude Haiku) and answered by Snowflake Cortex, and the index is Qdrant Cloud. Only the one-shot `ingest` tool mounts the host's HuggingFace cache read-only, for the chunking tokenizer (default `~/.cache/huggingface`; set `HF_CACHE_DIR` to the folder that holds `hub/`); nothing downloads.
- **Keys:** put `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY`, `SNOWFLAKE_ACCOUNT_URL`, `SNOWFLAKE_PAT` (and optionally `SNOWFLAKE_WAREHOUSE`, the Langfuse names, `ADVRAG_API_TOKEN`, `APP_ACCESS_CODE`) in your shell or a `.env` file; only the names listed in `compose.yaml` reach a container. Without Snowflake credentials the API reports not ready: queries cannot be embedded, so neither retrieval nor answers work. `docker compose config` prints the values, so check the file with `docker compose config --quiet`.
- Ports are published on `127.0.0.1` only (`API_PORT`, `UI_PORT` change them).
- `ADVRAG_STORE=chroma` makes `ingest` build a local Chroma store in the data volume, for offline evaluation only: the API serves from Qdrant only and reports not ready with any other store.

## Postgres store (optional)

[db/postgres.py](db/postgres.py) puts Postgres behind the same `VectorStore` and `LexicalIndex` protocols as Chroma and FTS5: pgvector with an HNSW index for dense search, and either ParadeDB's `pg_search` (BM25) or Postgres full-text search (`ts_rank_cd`) for keywords. The app does not serve from Postgres. Only a server on this machine is accepted.

```bash
docker compose --env-file /dev/null -f compose.postgres.yaml up -d --wait          # 127.0.0.1:5433, data in a volume
CHROMA_LOCAL_PATH=<store> python scripts/copy_store_to_postgres.py                 # same chunks and vectors; embeds nothing

# integration tests against two throwaway containers (5434: pgvector, 5435: ParadeDB)
docker compose --env-file /dev/null -f compose.postgres.yaml --profile test up -d --wait
ADVRAG_TEST_PG_DSN="host=127.0.0.1 port=5434 dbname=advrag user=postgres" \
ADVRAG_TEST_PARADEDB_DSN="host=127.0.0.1 port=5435 dbname=advrag user=postgres" pytest tests/integration -q -rs
```

The comparison of the two stores is pre-registered in [eval/PREREGISTRATION_h7.md](eval/PREREGISTRATION_h7.md) and runs on the development split only.

[scripts/reindex_gemini.py](scripts/reindex_gemini.py) writes the same chunks with Gemini Embedding 2 vectors into separate Postgres tables, within the quota set in `config.yaml` (`embedding.gemini`). It sends the public corpus text to the Gemini API and needs `GEMINI_API_KEY`. Run it with `--dry-run` first; if the daily quota runs out it saves its progress and a rerun resumes.

## Repository map

| Path | What it holds |
|---|---|
| [rag/](rag) | chunking, embedders, lexical (FTS5) index, fusion, retriever, reranker, ingestion |
| [rag_core/](rag_core) | answer path: service, gateway, prompts, structured claims, cache, tracing (OpenTelemetry) |
| [api/](api) | FastAPI service (SSE streaming, schemas, rate limits) and its Python client |
| [db/](db) | the stores: Qdrant (served), local Chroma, and Postgres (experiment) |
| [observability/](observability) | logging setup and the Grafana dashboard and alert rules |
| [utils/](utils) | the code fingerprint used by the claims log |
| [app/](app) | Streamlit app (a client of the API) |
| [eval/](eval) | pre-registration, runners, metrics, paired comparison, datasets and the split |
| [scripts/](scripts) | ingestion, lexical index build, artifact builder, diagnostics |
| [tests/](tests) | unit and property tests, Postgres integration tests |
| [docs/](docs) | the claims log and working notes |

A hosted copy can run on Streamlit Community Cloud from `app/cloud_app.py`, serving the same frozen configuration through Snowflake Cortex: see [docs/deploy_streamlit.md](docs/deploy_streamlit.md).

## Limitations

- **Answer quality is measured once, on one benchmark.** The official Answer-F1 and Evidence-F1 are token-overlap metrics. The judged-correct rate relies on a judge corrected with human labels from the development papers, not from the test papers; the claim-support check did not agree with human labels and is not quoted. Repeating a run does not reproduce the answers exactly.
- **One process.** Retrieval runs concurrently, but in one process whose throughput is bounded by query embedding on the CPU. The queue limit covers retrieval only, not the number of answers being streamed by the model. Rate limits and the daily budget are in memory and per process. There is a single optional shared token and no accounts. The load test covers retrieval only, on one machine.
- **Prompt injection** is handled by escaping and delimiting untrusted text and by validating what comes back (the structured answer, its citations and quotes, abstention). That is tested with scripted providers; it has not been measured against a real model.
- **Corpus scale.** The served corpus is small (281 papers; the test run used 416). Behaviour at a larger scale has no saved measurement.
- **Semantic chunking** did not beat recursive chunking on the held-out slice. The served index uses recursive chunks.
- **Docker** was run without API keys; a live answer was not exercised in a container.
- **HyDE costs latency.** The Claude Haiku call that writes the hypothetical passage takes 1.8 s at p50 (2.4 s at p95), plus 0.6 s to embed it, before the search can start. On the official test run, retrieval with HyDE took 3.7 s at p50 (4.8 s at p95) against 1.2 s (2.2 s) without the HyDE steps (per-call times measured once and summed, from one Mac; not end-to-end answer latency).

## License

Code: MIT ([LICENSE](LICENSE)). Data: Qasper (Dasigi et al., 2021, Allen Institute for AI), CC BY 4.0; the Qasper files in `eval/datasets/` keep that license.
