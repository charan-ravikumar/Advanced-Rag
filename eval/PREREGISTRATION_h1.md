# Pre-registration: H1, adaptive and ONNX int8 reranking (DEV split only)

Written 2026-12-01, BEFORE any H1 code was run or any H1 metric was computed; approved by the owner the same day. This file must not be edited after its
sha256 was recorded (`eval/PREREGISTRATION_h1.sha256`); deviations are appended in a dated `## Deviations` section. Every H1 run records the hash,
and the runner refuses a changed text.

Scope: DEV split only. The TEST split and the official Qasper test set are not touched. Nothing measured here goes into README.md.

## 0. What had been seen before writing

`runs/analysis/20261121T_stage2a_compare/P1_paper_primary_nDCG10.txt` (dev, paper mode, 174 questions, 71 papers):

- D minus G on nDCG@10 is +0.019, paper-clustered 95% CI [-0.023, +0.061]. **On dev, always-rerank (G) did not gain over D on the primary
  metric**; its point estimate is lower. HitRate@5 was higher for G (0.718 against 0.655; not Holm-significant).

So the hypothesis "keeps at least 80% of the always-rerank nDCG@10 gain" may have no gain to keep, and non-inferiority to G could be passed by an
arm that simply reranks nothing. Condition 3 of the rule (section 4) was added for this reason. No margin of the fused list, no ONNX score and no
H1 metric had been computed.

## 1. Arms

| Arm | Definition |
|---|---|
| D | recursive, hybrid RRF (k=60, 1.0 / 0.7), no reranker |
| G | D + `cross-encoder/ms-marco-MiniLM-L-6-v2` (pinned revision, PyTorch) over the first 20 fused candidates |
| G-adaptive | G, applied only when the fused list is ambiguous and the latency budget allows it; otherwise D's order |
| G-onnx | G with the same model exported to ONNX and dynamically quantized to int8 (onnxruntime, CPU); same tokenizer, max length 512, batch 16 |

- Paper mode, `top_k=10`, `candidate_k=20`, `rerank_k=20`, local Chroma store `chroma_v2` (`ADVRAG_STORE=chroma`).
- **Ambiguity:** with fused RRF scores s1 >= s2, margin = (s1 - s2) / s1. Rerank when margin <= tau. A list with one candidate is not reranked.
- **Latency budget:** 2,000 ms of total retrieval time. Rerank only if (time already spent + median of the earlier rerank times in this process,
  seeded by the warm-up calls) <= budget. A running call is never cancelled. Skips are counted by cause (margin or budget).
- **Export check, before any scoring:** the fp32 ONNX export must match PyTorch scores within 1e-4 on 200 dev (question, passage) pairs. If it
  does not, G-onnx is not run. The int8 file's size and sha256 are recorded.

## 2. Choosing tau

- 5-fold cross-fitting by paper (dev papers shuffled with seed 0). For each fold, tau is chosen on the other four and applied to that fold, so
  every question is scored with a tau chosen without its paper.
- Candidates: the quantiles of the training folds' margins at trigger rates 0.05, 0.10, ... 0.40. Chosen: the highest mean training nDCG@10; ties go
  to the lower trigger rate. The 0.40 limit follows the latency criterion; because margins repeat, the actual trigger rate is reported.
- Tuning runs with the budget off; the evaluation of G-adaptive runs with it on.
- If adopted, the served tau is chosen by the same rule on all dev papers, and its dev metrics are not reported as an evaluation.

## 3. Metrics

- **Primary:** nDCG@10 (paper mode), and rerank latency.
- **Latency:** a separate run on the owner's Mac, one request at a time, arms alternating per question, 4 inference threads for both PyTorch and
  onnxruntime, 5 warm-up requests discarded, 2 repeats (repeat 1 analysed). **Added latency** of an arm is its mean rerank time per question,
  counting 0 when it skipped. p50 and p95 of rerank and total time are also reported.
- Secondary, descriptive: MRR, HitRate@5, EvidenceRecall@10, trigger rate, nDCG@10 gain on triggered and skipped questions, model size.

## 4. Decision rules

Differences are paired, with the 95% paper-clustered bootstrap (5,000 resamples, seed 0). "Non-inferior to X" means the lower bound of
(arm minus X) is above -0.015. Quality comparisons: G-adaptive vs G, G-adaptive vs D, G-onnx vs G, D vs G (Holm flags reported).

**Adopt G-adaptive** only if ALL of:
1. non-inferior to G on nDCG@10;
2. mean added latency <= 40% of G's;
3. its nDCG@10 is above D's with a lower bound of (G-adaptive minus D) above 0.

**The hypothesis** is reported separately: retained gain = (G-adaptive - D) / (G - D), supported if >= 0.80 and condition 2 holds. If G - D <= 0 it
is reported as **not testable**.

**Adopt G-onnx** (as the reranker's runtime, not as "rerank on") only if it is non-inferior to G on nDCG@10 and its mean rerank latency is lower.

If both pass, the combination has no arm here: it is NOT adopted without a further run, which needs its own dated Deviation before it starts.

## 5. Generation arm B1-rr

- Run **only if G-adaptive is adopted**. Otherwise the served setting is D, which B1 already measures, and no credit is spent.
- B1 with the adopted rerank setting: same questions, Sonnet generator, judge and prompts. One pass, after a `--limit 10` pilot whose projected
  cost the owner sees first. A dated Deviation is appended to `eval/PREREGISTRATION_gen.md` before the run.
- Compared with the saved B1 run only if model, prompts, claims schema and context budget are identical; otherwise B1 is re-run beside it.
- Metrics: Answer-F1 (short mode, answerable questions) and unsupported-claim rate (1 - pooled judged claim support, long mode), paired and
  paper-clustered. Descriptive: it does not change the decision of section 4. The judge is uncalibrated.

## 6. Limits stated in advance

- Dev only, 174 questions from 71 papers, already used for earlier decisions.
- Power is low: the D vs G interval was about +/-0.04 wide on each side, far more than the 0.015 margin. Failing to show non-inferiority does not
  show inferiority.
- The int8 result and all latencies are for this Mac's CPU (arm64). They do not describe the x86 deployment machines.
- RRF scores depend only on ranks, so the margin takes few distinct values and may carry little information about ambiguity.
- Shipping the model in the deployment image is not decided here (it needs a change to the rule that images hold no models).
- The Cohere rerank arm is dropped (it was an Azure arm).
