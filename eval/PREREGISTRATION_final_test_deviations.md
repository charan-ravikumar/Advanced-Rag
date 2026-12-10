# Deviations written after the freeze, before the official test set was opened

`eval/PREREGISTRATION_final.md` is pinned by `eval/heldout_freeze.json` (sha256 of its text), so it cannot take more entries after the freeze.
Further dated entries go here. All are written BEFORE `python -m eval.final_test prepare` opened the official test set (no test question, paper or
score existed when they were written); the opening itself is recorded in `eval/heldout_ledger.jsonl`.

## 2026-12-10 (f) Code written after the freeze

`eval/heldout.open_heldout` checks that the code fingerprint equals the frozen one. The runners of the final run (`eval/final_test.py`,
`scripts/final_run.py`, `scripts/final_report.py`, `scripts/build_test416.py`, their tests) did not exist at the freeze, so they cannot be in that fingerprint.
`eval.final_test.frozen_code_check` proves instead: (1) a commit of this repository reproduces the frozen fingerprint exactly (`python -m eval.final_test check`
prints it), (2) since that commit only NEW .py/.yaml files were added, plus one changed test (`tests/unit/test_heldout.py`, which asserted that no freeze
exists), and no file was deleted or changed otherwise. `prepare` hands the frozen fingerprint to `open_heldout` only when both hold; the ledger entry
therefore carries the frozen fingerprint, and every run folder carries the fingerprint of the tree that really ran it. `config.yaml` is unchanged: the
two test collections are named in code, not in the config.

## 2026-12-10 (g) Questions, arms and spend (the owner's instruction of this date: run it irrespective of cost)

- Questions: every question of the official test file: answerable (with a usable reference), unanswerable and "disputed" (annotators disagree on
  answerability). Disputed questions are generated and enter the OFFICIAL Answer-F1 / Evidence-F1 (section 7: "every test question") but not the judged or
  abstention metrics (section 5). No cap per paper, no sample.
- Arms: frozen RAG (B1: the retrieval of arm R4 on `test416_frozen`, top 10 retrieved, the first 5 sent, short and long answers) and B5 (the whole paper, short and
  long) on ALL those questions. B5 is not sampled (this replaces the sample of dev Deviation (d) for the test only). R0 (`test416_minilm_raw`) and R4 are
  scored for retrieval only (answerable questions). B0 and B4 are not run on test.
- The section-6 spend guard ("a stage projected above one third of the balance waits for the owner") is waived by the owner for this run. Generation is resumed
  across days from the on-disk caches when the Cortex daily limit stops it, and must finish before the trial end date in `docs/TODO.md`.

## 2026-12-10 (h) Test text stays out of the public repository

The repository is public. Papers, questions, answers, quotes and HyDE passages of the test set are kept only in the private folder
`~/.local/share/advrag/final_test` (derived inputs and full run folders). `runs/final/` receives the same run folders with every text field removed
(metrics, ids, counts, costs, sha256 of the HyDE text). The app's Evaluation tab shows aggregates only.

## 2026-12-10 (i) Judge metrics on test: PPI by transferred rectifier

PPI needs human labels. No test question has been labelled by a human, so the rectifier of `eval/ppi.py` is estimated from the 200 DEV human labels
(`eval/labels/20261209T211053Z_e6dac544_dev_baseline`) and applied to the test judge scores. This assumes the judge errs on test as it did on dev; the report
says so next to every corrected number, and flags a metric "not quotable" when its dev kappa is below 0.6 (as on dev). A hand-labelled test sheet
(`eval/label_sheet.py`) would replace the assumption with real PPI; none exists.

## 2026-12-10 (j) Cost per correct answer and the published baseline

Cost per correct answer = (generator + judge cost of the arm's short-answer rows) / (answerable questions judged correct), reported with its bootstrap
interval over questions; the cost figures are the token-based ones of `generation.prices` (warehouse compute and failed attempts are not included). The
published LED baseline is quoted from the Qasper paper (Dasigi et al., 2021) for reference only, with its table and page; no comparison test is run.
