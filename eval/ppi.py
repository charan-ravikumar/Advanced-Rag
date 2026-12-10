"""Prediction-powered inference for judge-based means (Angelopoulos et al. 2023, "Prediction-powered inference"; the estimator ARES uses).

    python eval/ppi.py RUN_FOLDER LABELLED_SHEET.csv KEY.json [--out FILE]

The LLM judge labels every item of an arm (N items); a person labelled a small subset (n items). The judge's mean f-bar is biased wherever the judge is.
PPI adds the average judge error measured on the labelled subset (the "rectifier" Y - f), which makes the estimate unbiased:

    theta = mean(f over the N judged items) + mean(Y - f over the n labelled items)
    variance = var(f over N) / N + var(Y - f over n) / n            (normal 95% interval)

The label sheet is NOT a random sample: ``eval/label_sheet.py make --stratified`` draws about the same number of items from every (arm, kind, judge
verdict) cell. A plain rectifier mean would then over-weight rare verdicts. With ``strata`` the rectifier is the stratified mean
sum_s (N_s / N) * mean_s(Y - f), and its variance sum_s (N_s / N)^2 * var_s / n_s, with N_s the number of judged items of the stratum in the arm.
This uses the post-stratified estimator; it is unbiased for any labelled sample that is random within each stratum. A stratum with fewer than two
labels gets the largest possible variance of a 0/1 error (0.25) so that a thin cell widens the interval instead of hiding.

What is estimated, per arm:
  correctness  share of judged answers (answerable questions, not abstained) that are correct. Y = the human said "correct" (partial counts as not correct);
               f = the judge said "correct".
  support      share of claims of the long answers that the sources support. Y, f = yes.
Abstention is not a judged label (the model's structured output says whether it abstained, and a rule reads it), so there is nothing to correct and
no Cohen's kappa to report; the sheet has no abstention items.

Quotability rule: Cohen's kappa between judge and human below 0.6 means "NOT QUOTABLE" (the number is shown, flagged). The kappa is computed on the
quantity that is estimated (judge-says-correct against human-says-correct, binary), over all arms pooled for the metric AND for the arm alone; both must reach 0.6.
The three-class kappa of the correctness labels is reported next to it; it is stricter (partially_correct is a separate label)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

Z95 = 1.959963984540054
KAPPA_FLOOR = 0.6
MAX_BERNOULLI_VARIANCE = 0.25


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _var(xs: Sequence[float]) -> float:
    """Sample variance (n - 1); 0 for fewer than two values."""
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def ppi_mean(f_unlabeled: Sequence[float], y_labeled: Sequence[float], f_labeled: Sequence[float], *, strata_labeled: Sequence[Hashable] | None = None,
             strata_sizes: dict[Hashable, int] | None = None, z: float = Z95) -> dict:
    """The PPI estimate of the mean of Y over the population the ``f_unlabeled`` predictions describe.

    ``f_labeled`` are the predictions for the labelled items and ``y_labeled`` their human labels. Without strata the labelled items are a simple random
    sample. With ``strata_labeled`` (one id per labelled item) and ``strata_sizes`` (items of each stratum among the N predicted ones) the stratified
    rectifier is used instead."""
    N, n = len(f_unlabeled), len(y_labeled)
    if not N or not n or len(f_labeled) != n:
        raise ValueError("need predictions for N items, and labels with predictions for n items")
    f_bar = _mean(f_unlabeled)
    errors = [y - f for y, f in zip(y_labeled, f_labeled, strict=True)]
    if strata_labeled is None:
        rectifier, rect_var = _mean(errors), _var(errors) / n
    else:
        if strata_sizes is None or len(strata_labeled) != n:
            raise ValueError("strata_labeled needs strata_sizes and one id per labelled item")
        by: dict[Hashable, list[float]] = defaultdict(list)
        for s, e in zip(strata_labeled, errors, strict=True):
            by[s].append(e)
        total = sum(strata_sizes[s] for s in by)
        missing = [s for s in strata_sizes if s not in by and strata_sizes[s]]
        if missing:
            raise ValueError(f"strata without any label: {missing}; the stratified rectifier would be biased")
        rectifier = rect_var = 0.0
        for s, es in by.items():
            w = strata_sizes[s] / total
            rectifier += w * _mean(es)
            rect_var += w * w * (_var(es) if len(es) >= 2 else MAX_BERNOULLI_VARIANCE) / len(es)
    theta = f_bar + rectifier
    se = math.sqrt(_var(f_unlabeled) / N + rect_var)
    return {"estimate": theta, "ci_low": theta - z * se, "ci_high": theta + z * se, "se": se, "judge_mean": f_bar, "rectifier": rectifier, "n_judged": N, "n_labelled": n}


def kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    from eval.label_sheet import kappa as cohen

    return cohen(pairs)


def quotable(k: float | None) -> bool:
    return k is not None and k >= KAPPA_FLOOR


def analyse(rows: Sequence[dict], references: dict[str, list[str]], key: dict, human: dict[str, str], baselines: Sequence[str] = ("B0", "B1", "B4", "B5")) -> dict:
    """PPI per arm and metric from the run's rows (the judged population), the sheet's key (arm, kind, judge label) and the human labels by item."""
    from eval.label_sheet import candidates

    out: dict = {"kappa_floor": KAPPA_FLOOR, "arms": {}, "pooled_kappa": {}}
    positive = {"correctness": "correct", "support": "yes"}
    judged = {b: candidates([r for r in rows if r["baseline"] == b], references, (b,)) for b in baselines}
    all_pairs: dict[str, list[tuple[str, str]]] = {"correctness": [], "support": []}
    for item, k in key.items():
        if human.get(item):
            all_pairs[k["kind"]].append((human[item], k["judge_label"]))
    for kind, pairs in all_pairs.items():
        binary = [(h == positive[kind], j == positive[kind]) for h, j in pairs]
        out["pooled_kappa"][kind] = {"items": len(pairs), "kappa_labels": kappa(pairs), "kappa_binary": kappa([(str(a), str(b)) for a, b in binary]),
                                     "agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None}
    for b in baselines:
        cell: dict = {}
        for kind in ("correctness", "support"):
            pool = [verdict for _, verdict in judged[b][kind]]
            items = [(i, k) for i, k in key.items() if k["arm"] == b and k["kind"] == kind and human.get(i)]
            if not pool or not items:
                cell[kind] = None
                continue
            pos = positive[kind]
            f_all = [float(v == pos) for v in pool]
            y = [float(human[i] == pos) for i, _ in items]
            f_lab = [float(k["judge_label"] == pos) for _, k in items]
            strata = [k["judge_label"] for _, k in items]
            sizes = dict(Counter(pool))
            pairs = [(human[i], k["judge_label"]) for i, k in items]
            kb = kappa([(str(h == pos), str(j == pos)) for h, j in pairs])
            res = ppi_mean(f_all, y, f_lab, strata_labeled=strata, strata_sizes=sizes)
            res["estimate"], res["ci_low"], res["ci_high"] = (min(1.0, max(0.0, res[k])) for k in ("estimate", "ci_low", "ci_high"))  # a share stays inside [0, 1]
            pooled = out["pooled_kappa"][kind]["kappa_binary"]
            cell[kind] = res | {"kappa_labels": kappa(pairs), "kappa_binary": kb, "agreement": sum(h == j for h, j in pairs) / len(pairs),
                                "pooled_kappa_binary": pooled, "quotable": quotable(kb) and quotable(pooled)}
        out["arms"][b] = cell
    return out


def format_report(result: dict) -> str:
    lines = [f"{'arm':4} {'metric':11} {'judged N':>8} {'labelled':>8} {'judge mean':>10} {'PPI mean [95% CI]':>26} {'kappa bin':>9} {'kappa lab':>9}  quotable"]
    for arm, cell in result["arms"].items():
        for kind, r in cell.items():
            if not r:
                lines.append(f"{arm:4} {kind:11} (no items)")
                continue
            kb = "n/a" if r["kappa_binary"] is None else f"{r['kappa_binary']:.2f}"
            kl = "n/a" if r["kappa_labels"] is None else f"{r['kappa_labels']:.2f}"
            lines.append(f"{arm:4} {kind:11} {r['n_judged']:8d} {r['n_labelled']:8d} {r['judge_mean']:10.3f} "
                         f"{r['estimate']:8.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] {kb:>9} {kl:>9}  {'yes' if r['quotable'] else 'NOT QUOTABLE'}")
    lines.append("abstention: a rule on the structured output, not a judged label; nothing to correct, kappa not defined (no human labels)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run")
    parser.add_argument("sheet", help="the labelled sheet.csv")
    parser.add_argument("key", help="key.json written with the sheet")
    parser.add_argument("--golden", default=str(ROOT / "eval" / "datasets" / "qasper_dev" / "golden_set_v3.json"))
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    from eval.gen_arms import usable_references
    from eval.run_baseline_eval import load_run

    _, rows, _ = load_run(Path(args.run))
    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))["questions"]
    references = {q["id"]: [str(r["answer"]) for r in usable_references(q.get("references") or [])] for q in golden}
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        human = {row["item"]: row["human_label"].strip().lower() for row in csv.DictReader(f)}
    result = analyse(rows, references, key, human)
    print(format_report(result))
    print(json.dumps(result["pooled_kappa"], indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
