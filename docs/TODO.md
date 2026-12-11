# TODO

Rewritten 2026-12-11 to show what is finished and what is not. Numbers are in [CLAIMS_LOG.md](CLAIMS_LOG.md); decisions in `PROJECT_CONTEXT.md` (local).

## Finished

| Date | What | Where |
|---|---|---|
| 2026-11-22 | Retrieval on the project's own TEST split (arms A, D, F, G), run once | `runs/eval/20261122T144233Z_3afc204d_test_paper` |
| 2026-11-30 | Generation moved to Snowflake Cortex (`claude-sonnet-5-5`, judge `gemini-4-argon`); dev baselines B0, B1, B1k10, B4 and RAGAS | `runs/gen/20261130T104752Z_d8f7c24a_dev_baseline`, `runs/gen/20261130T105619Z_d8f7c24a_dev_ragas` |
| 2026-11-30 to 12-01 | Pre-registered dev experiments H1, H7, H11, H13; store switched to Qdrant Cloud | claims log (DEV rows), PRs #9-#16 |
| 2026-12-01 | Grafana Cloud metrics, dashboard and five alerts | `docs/runbook_observability.md`, PRs #17, #18 |
| 2026-12-09 | Serving is Snowflake and Qdrant only: Arctic embeddings via Cortex, HyDE, `dev281_arctic_headers`; no model in the API | `config.yaml`, `docs/runbook_qdrant.md` |
| 2026-12-09 to 12-10 | Judge calibration: human labels on the dev sheet (used for the PPI correction) | `eval/labels/20261209T211053Z_e6dac544_dev_baseline` |
| 2026-12-10 | **Final evaluation on Qasper's official test set**, opened once: retrieval R0 and R4, frozen RAG and whole paper, PPI, cost per correct answer, LED and human references (run cost 144.73 USD) | `runs/final/`, `eval/heldout_ledger.jsonl`, PR #29 |
| 2026-12-10 | Qdrant clean-up: `test416_minilm_raw` and `dev281_minilm_raw` deleted; cluster holds `dev281_arctic_headers` and `test416_frozen` | `docs/runbook_qdrant.md` |
| 2026-12-10 | App Evaluation tab and README lead with the official test results | PRs #30, #31 |
| 2026-12-10 | Docker `ingest` builds the served collection again; Docker section rewritten | PR #32 |
| 2026-12-11 | TEST-split comparisons and official rows reported with per-question intervals, no Holm (old numbers archived); 1,451 vs 1,450 explained; human reference row; per-leg dev rows filled in; HyDE latency stated; LICENSE (MIT, Qasper CC BY 4.0); architecture diagram | `runs/analysis/20261211T102721Z_3e2d67f9_readme_addenda`, `docs/archive/2026-12-11_clustered_holm_numbers.md` |
| 2026-12-11 | Checked: no official test question or paragraph text in the repository or its git history (1,496 files scanned; the only 2 matches are test questions contained word for word in longer public dev questions) | scan run locally, counts only |

## Not finished

**Evaluation**
- Hand-label a sample of official-test answers. The PPI correction now uses a rectifier fitted on dev labels; test labels would make it direct, and could make the whole-paper (B5) correctness figure quotable (its judge agreement was kappa 0.53, below the 0.6 bar).
- Claim support: the judge's support check did not agree with human labels at all, so no support rate is quoted. It needs a better judge prompt or model, then a new calibration.
- Exact repeatability: generation runs are not identical when repeated (Cortex `AI_COMPLETE`); only documented, not solved.

**Serving and deployment**
- Hosted copy on Streamlit Community Cloud: guide ready (`docs/deploy_streamlit.md`); the owner creates the app and enters the secrets. Not confirmed live.
- `docker compose run ingest` has only a routing test; a real container build of the collection has not been run (it would call Cortex and write to Qdrant).
- HyDE adds about 2.4 s before the search at p50 (Limitations in the README). Options not yet tried: run the plain query's search while the HyDE call runs, or cache by question.
- Async Qdrant client: deferred; revisit only with evidence of what limits throughput.

**Operations**
- Grafana: four of the five alerts have not been seen firing; notification delivery unchecked; the 10 USD daily spend limit is an assumption the owner has not confirmed.
- Langfuse keys for `--trace`; a least-privilege Snowflake role; a `DEMO_URL` secret; making the Qdrant CI job a required check (today: ruff, mypy, pytest (fast), Docker smoke, pip-audit).
- `CLAUDE.md` "STATE" note still says the switch to Snowflake and Qdrant may not be done; it is done.
- Pin the repository on the GitHub profile (no API for profile pins: github.com > profile > Customize your pins).

## Snowflake trial

- Recorded 2026-12-09: about 21 days left (ends about 2026-12-30), balance 300 USD. The final evaluation cost 144.73 USD on 2026-12-10, so roughly 155 USD remained before other usage; check the account before any paid run.

## Reference: measured Snowflake costs (2026-11-30)

Source: `runs/measurements/cost_reconciliation_20261130T135708Z` (billed credits). AI credits are 2.00 USD, warehouse credits 3.60 USD (the account's rate sheet). Warehouse = compute
attributed to the queries; idle time is extra. Per question: four-arm baseline 0.02868 AI + 0.00309 warehouse; RAGAS 0.04535 AI +
0.01386 warehouse.

| Task | Basis | Est. Snowflake credit (AI + warehouse) | Est. USD |
|---|---|---|---|
| Pilot after a model or prompt change (`--limit 10`, with RAGAS) | measured, `pilot-20261130b` tags | 0.67 + 0.09 = 0.76 | 1.68 |
| 50-question repeat | measured | 1.42 + 0.10 = 1.52 | 3.20 |
| Full dev baseline, 222 questions | measured | 6.37 + 0.69 = 7.05 | 15.21 |
| RAGAS on a full dev baseline | measured | 10.07 + 3.08 = 13.15 | 31.21 |
