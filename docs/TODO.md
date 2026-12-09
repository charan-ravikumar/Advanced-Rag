# TODO

## Snowflake trial status (recorded 2026-12-09, owner's statement)

- Trial end: 21 days left as of 2026-12-09 (about 2026-12-30).
- Remaining balance: $300.
- The prompt that asked for this left both values as `[FILL IN]`; these are the figures the owner gave earlier the same day. Correct them if they changed.
- Plan paid work against this balance and date; the cost table at the end of this file gives the measured estimates.

## Baseline generation evaluation (hallucination and abstention): deferred until paid model quota is available

Deferred by the owner on 2026-11-28. **Return point:** commit `cbf0897` (main when it was deferred:
`git checkout cbf0897` to see that state; run on the then-current main unless there is a reason not to).

**Task.** Measure the current generator for baselines B0, B1, B4: Answer-F1, abstention recall on the unanswerable
questions, false-abstention rate on answerable questions, citation label validity (cited labels exist in the
context that was sent). LLM judge. One run folder with config, metrics, bootstrap confidence intervals and n; claims-log
rows labelled DEV/EXPLORATORY; run it twice to check determinism.

| Baseline | Meaning |
|---|---|
| B0 | no retrieval: the question only |
| B1 | the frozen retrieval configuration D with the current generator |
| B4 | oracle context: the gold evidence paragraphs |

**Decided by the owner**
- Judge: `gemini-3.8-flash` (same Gemini family as the generator, so the row's "different family" requirement is
  NOT met: label every result accordingly).
- Unanswerable questions: all 48 (19 dev + 29 from the old test split of `split.json`), **for this generation
  evaluation only**. This does not allow any other use of the test split. The official held-out set is not involved.
- Do not run it on free-tier quota.

**Still to build or settle**
- B0 does not exist. `eval/gen_arms.py` has R (= B1) and O (= B4). Without sources the structured long-answer
  schema cannot be used (`answer_schema` needs source labels), so B0 needs its own prompt.
- `eval/run_generation_eval.py` samples only answerable dev questions and refuses the test split: it needs the
  unanswerable set, abstention recall and false abstention, and a recorded exception for the 29.
- The original row described B1 with free-text answers. Long answers are structured claims since 2026-11-27;
  say which one is measured.
- Append a dated Deviation to `eval/PREREGISTRATION_gen.md` before the run.
- Determinism: the generation cache would make a repeat identical by construction. The second run needs its own
  empty cache, which doubles the cost.
- Verify the judge settings live (`scripts/check_model_ids.py`: failed with HTTP 503/504 on 2026-11-27) and replace
  the unverified pacing values in `run_generation_eval.py` with the paid quota's limits.
- Build the index on the machine that runs it (this Mac has the Docker volume only, no local `chroma_v2`).
- Do a pilot of about 10 questions first and show the owner the projected cost.

**Update 2026-11-30:** run with the NEW generator (`claude-sonnet-5-5`, judge `gemini-4-argon`) instead of Gemini: see `docs/CLAIMS_LOG.md` and the
last entry of `PROJECT_CONTEXT.md`. A Gemini baseline was NOT run. Open: the placeholder "x" answers, judge calibration, exact repeatability.
The placeholder "x" answers were fixed on 2026-11-30 (`runs/measurements/placeholder_claims_20261130T065100Z`); the baseline has NOT been re-run since.

Re-run on 2026-11-30 after the fix, with B1k10 and RAGAS: `runs/gen/20261130T104752Z_d8f7c24a_dev_baseline`, `runs/gen/20261130T105619Z_d8f7c24a_dev_ragas`. Open: judge calibration (the owner fills in `eval/labels/20261130T104752Z_d8f7c24a_dev_baseline/sheet.csv`, then `eval/label_sheet.py score`), Langfuse keys for `--trace`, a least-privilege Snowflake role.

## Remaining paid tasks: estimated Snowflake credits (from measured cost, 2026-11-30)

Source: `runs/measurements/cost_reconciliation_20261130T135708Z` (billed credits). AI credits are 2.00 USD, warehouse credits 3.60 USD (the account's rate sheet). Warehouse = compute
attributed to the queries; idle time is extra. Per question: four-arm baseline 0.02868 AI + 0.00309 warehouse; RAGAS 0.04535 AI +
0.01386 warehouse.

| Task | Basis | Est. Snowflake credit (AI + warehouse) | Est. USD |
|---|---|---|---|
| Judge calibration (`eval/label_sheet.py score`) | no model call | 0 | 0 |
| Pilot after a model or prompt change (`--limit 10`, with RAGAS) | measured, `pilot-20261130b` tags | 0.67 + 0.09 = 0.76 | 1.68 |
| 50-question repeat | measured | 1.42 + 0.10 = 1.52 | 3.20 |
| Full baseline, 222 questions (re-run or full repeat) | measured | 6.37 + 0.69 = 7.05 | 15.21 |
| RAGAS on a full baseline | measured | 10.07 + 3.08 = 13.15 | 31.21 |
| Baseline plus RAGAS | sum of the two rows above | 16.44 + 3.76 = 20.20 | 46.42 |
| Final held-out evaluation, per 100 questions, baseline | per-question rate x 100 | 2.87 + 0.31 = 3.18 | 6.85 |
| Final held-out evaluation, per 100 questions, RAGAS | per-question rate x 100 | 4.54 + 1.39 = 5.92 | 14.06 |

The held-out rows assume the dev mix of answerable and unanswerable questions and the same prompts, arms and passage counts. Its question
count is not read here (rule 28). Arms cost differently: see `unit_costs` in the run folder. A task that has never run on Snowflake (the
arctic embedder comparison) has no measured cost and no estimate.
