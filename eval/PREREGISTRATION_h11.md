# Pre-registration: H11-lite (is a cheaper Cortex generator non-inferior to Sonnet 5.5 on this task?)

Written 2026-11-30, BEFORE any evaluation question was sent to the cheaper model. Do not edit this text after its sha256 was recorded
(`eval/PREREGISTRATION_h11.sha256`). A deviation goes in an appended, dated `## Deviations` section, written before the run it affects.
`eval/run_h11.py` refuses to run if the original text changed.

## 0. What already exists and what has been seen

- **The Sonnet arm already exists.** It is the `B1` arm of the completed dev baseline
  `runs/gen/20261130T104752Z_d8f7c24a_dev_baseline` (generator `claude-sonnet-5-5`, judge `gemini-4-argon`, cache tag `v2-20261130-run1`). Its
  answers and judge verdicts are reused as saved. Its results (and a partial repeat, `runs/gen/20261130T083006Z_d8f7c24a_dev_baseline`) were seen
  before this text was written, and the margins below were chosen after seeing them and an estimate of the interval width from those runs.
- The Sonnet arm has **one** repeat on these questions. The cheaper arm gets two.
- Before writing, with no evaluation question: the current code was checked to build the same `B1` contexts and cache keys as the Sonnet run, and
  one made-up sentence was sent to `claude-haiku-5-5` to confirm that the account serves it with the structured response schema.

## 1. Hypothesis and arms

H11-lite: `claude-haiku-5-5` is non-inferior to `claude-sonnet-5-5` as the answer generator.

| Arm | Model | Repeats | Source |
|---|---|---|---|
| S | `claude-sonnet-5-5` | 1 | the saved run above |
| H | `claude-haiku-5-5` | 2 (`h1`, `h2`), each with its own empty cache | new |

Both are called through `AI_COMPLETE`. List prices (`eval/h11_prices.json`, from Snowflake's Service Consumption Table) are 1/20 for Haiku
(input and output). Both models are marked Preview in that table.

Identical between arms, checked by the runner against the Sonnet run's `config.json` and rows before any call: question, retrieved passages
(per-question context hash), served retrieval (`B1`: hybrid, top 5, no reranker), prompt templates, claims schema version, temperature, output
caps, judge model, judge prompts and judge version. A mismatch refuses the run. The one change is the generator model. No prompt or setting is
tuned for Haiku.

## 2. Questions

**Dev only: the 174 answerable and 19 unanswerable dev questions** (the owner's choice, 2026-11-30). The 29 unanswerable questions of the old
test split that the Sonnet run also holds are NOT sent to Haiku and are dropped from the Sonnet rows. No test-split question is read into any
call. The official held-out set is not involved.

## 3. Metrics

Per arm; for H the two repeats are combined as stated (each repeat is also reported separately, descriptively).

- **Answer-F1** (short mode, the 174 answerable questions; an abstention or invalid reply scores 0). H: the mean of the two repeats per question.
- **Unsupported-claim rate** (long mode, all 193 questions): 1 - claims the judge found supported by the sent sources / claims judged, pooled over
  claims. H: claims of both repeats pooled. Answers that abstain or are invalid contribute no claim (so abstention and JSON validity are reported
  next to it).
- **Cost per verified correct answer** (the headline cost figure): generator cost of ALL short-mode requests over the 193 questions / answerable
  short answers the judge marked `correct`. "Verified" means that judge, which is uncalibrated. Cost = reported tokens x list price, for both
  arms; it leaves out attempts that failed or were cut off, the judge and warehouse compute. H: both repeats summed. Billed credits are looked up
  later (`scripts/reconcile_costs.py`) as a check, if the usage view has them; they do not change the decision.
- Secondary: judged correct over all answerable questions; abstention recall (19 unanswerable) and false-abstention rate (174 answerable), short
  and long; JSON validity (long mode: share of final replies that are not `invalid_output`, `truncated` or `answer_too_long`; retries are also
  counted); long-mode generator cost per answer; p95 latency.

**p95 latency** cannot come from the saved run (batched requests). A separate probe sends a seeded sample (seed 0) of 50 of the 193 questions to
BOTH models, one request at a time, short and long `B1` answers, the models alternating in order from question to question. Latency is the wall
time of one answer through `RagService` over the SQL API, retries included. The probe's answers are not judged and enter no other metric.

## 4. Decision rule

Margin: **0.03** on both primary tests. Differences are H - S. Interval: 95% **paper-clustered paired bootstrap** (papers resampled, 5,000
resamples, seed 0). For the unsupported-claim rate both pooled rates are recomputed in each resample.

Serve `claude-haiku-5-5` only if ALL of:
1. **Answer-F1:** the lower bound of the interval of the difference is above -0.03;
2. **Unsupported-claim rate:** the upper bound of the interval of the difference is below +0.03 (this is the ceiling: Sonnet's rate plus 0.03);
3. its cost per verified correct answer is lower than Sonnet's.

Otherwise **keep Sonnet 5.5** and record the measured gaps with their intervals. A failed test means "not shown non-inferior", not "shown worse";
the report says "worse" only if the whole interval is on the worse side of zero. Both conditions 1 and 2 must hold, so no multiplicity correction
is needed for the primary rule (intersection-union). As a sensitivity analysis the two one-sided non-inferiority bootstrap p-values are also
Holm-corrected (alpha 0.025); if that disagrees with the interval rule, both are reported and the interval rule decides.

**Power is limited.** With this many questions the interval is expected to be wider than the margin allows for two equal models more often than
not, so "keep Sonnet" is a likely outcome even if Haiku is as good. No question, margin or repeat is added after the results are seen.

Secondary comparisons (two-sided paper-clustered bootstrap p-values, Holm over all of them at alpha 0.05, descriptive: they decide nothing):
judged correct; abstention recall short and long; false-abstention rate short and long; long JSON validity; p95 latency short and long.

## 5. Procedure and failures

1. Pilot: 10 questions (`eval/run_h11.py run --limit 10`), its own cache, to project the cost and show it to the owner. Its answers are not part of
   any repeat. If the pilot shows that the model cannot be run with these settings, any change is a dated Deviation written before the full run.
2. Repeats `h1` and `h2`, then the latency probe. `.py` and `.yaml` files are not edited between `h1` and `h2`.
3. A run with a missing generation or judge reply is incomplete: it is rerun with the same tag (only the missing calls are sent). A generation that
   still fails after two such reruns is counted as an invalid reply (Answer-F1 0, not correct, not abstained, JSON invalid, no claim) and the
   number of such replies is reported. A judge reply is never imputed.
4. `eval/h11_decision.py` applies section 4 to the saved runs and writes `runs/analysis/..._h11_decision`.
5. Changing the served model is a separate step that the owner approves; the decision script changes nothing.

## 6. Limitations stated in advance

Dev only, exploratory, one uncalibrated judge of a different family from both generators; judge noise between the Sonnet run's verdicts and the
new ones is part of the measured difference. Answers are not exactly repeatable. One Sonnet repeat against two Haiku repeats. The prompts and the
output caps were developed with Sonnet. Cost is list price, not the bill. The latency probe is small and runs on one day.
