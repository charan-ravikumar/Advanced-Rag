"""The support checker against the human claim-support labels, and the unsupported-claim rate per arm with PPI intervals.

    python eval/support_eval.py RUN_FOLDER SUPPORT_DIR LABELLED_SHEET.csv KEY.json [--out FILE]

Inputs: the generation run (its saved long answers and the gemini judge's per-claim verdicts), the ``support_verdicts.jsonl`` that
``scripts/run_support.py`` wrote for that run, and the human labels of the claim-support items (``eval/label_sheet.py``).

1. Agreement on "not supported": the human label "no" is the reference; the prediction is the checker's NOT_SUPPORTED (strict), and also
   NOT_SUPPORTED-or-PARTIAL ("not fully supported", loose). Precision, recall and Cohen's kappa over the labelled claims. The label sheet is stratified by
   arm and the gemini verdict, so these are counts over the labelled items, not population rates.
2. Unsupported-claim rate per arm = the share of the arm's claims that are not supported. The checker's verdict is the prediction f for EVERY claim of the
   arm; the human labels correct it (``eval/ppi.py``, stratified by the gemini verdict, whose size in the arm is known for every claim).
   Claims the checker could not settle (verdict None) are left out of the pool and counted.
A metric with kappa below 0.6 is flagged NOT QUOTABLE (eval/ppi.py)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STRICT = {"NOT_SUPPORTED"}
LOOSE = {"NOT_SUPPORTED", "PARTIAL"}


def confusion(pairs: list[tuple[bool, bool]]) -> dict:
    """``pairs`` are (human says not supported, checker says not supported)."""
    tp = sum(h and p for h, p in pairs)
    fp = sum((not h) and p for h, p in pairs)
    fn = sum(h and (not p) for h, p in pairs)
    tn = sum((not h) and (not p) for h, p in pairs)
    from eval.ppi import kappa

    return {"n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "human_not_supported": tp + fn,
            "kappa": kappa([(str(h), str(p)) for h, p in pairs])}


def pool_for(rows: list[dict], verdicts: dict, arm: str) -> list[dict]:
    """Every claim of the arm's saved long answers: the checker's verdict and the gemini judge's, joined by (question, claim text)."""
    out = []
    for r in rows:
        if r["baseline"] != arm or r["mode"] != "long" or not r.get("judge") or not r.get("claims"):
            continue
        for judged in r["judge"]["claims"]:
            text = r["claims"][judged["claim"] - 1]["text"]
            out.append({"arm": arm, "question_id": r["question_id"], "claim": text, "gemini": "yes" if judged["supported"] else "no",
                        "checker": verdicts.get((arm, r["question_id"], text))})
    return out


def analyse(rows: list[dict], verdicts: dict, key: dict, sheet: dict[str, dict], arms=("B1", "B4", "B5")) -> dict:
    from eval.ppi import KAPPA_FLOOR, ppi_mean

    labelled = []
    for item, k in key.items():
        if k["kind"] != "support" or not sheet.get(item, {}).get("human_label"):
            continue
        v = verdicts.get((k["arm"], k["question_id"], sheet[item]["answer_or_claim"]))
        labelled.append({"arm": k["arm"], "gemini": k["judge_label"], "human": sheet[item]["human_label"].strip().lower(), "checker": v})
    out: dict = {"kappa_floor": KAPPA_FLOOR, "labelled_items": len(labelled), "labelled_without_checker_verdict": sum(x["checker"] is None for x in labelled)}
    usable = [x for x in labelled if x["checker"] is not None]
    for name, positive in (("strict", STRICT), ("loose", LOOSE)):
        pairs = [(x["human"] == "no", x["checker"] in positive) for x in usable]
        out[f"agreement_{name}"] = confusion(pairs) | {"gemini_judge_for_comparison": confusion([(x["human"] == "no", x["gemini"] == "no") for x in usable])}
        out[f"agreement_{name}"]["quotable"] = (out[f"agreement_{name}"]["kappa"] or 0.0) >= KAPPA_FLOOR
    out["checker_verdicts_on_labelled"] = {f"{x}/{y}": n for (x, y), n in sorted(Counter((x["human"], x["checker"]) for x in usable).items())}
    out["arms"] = {}
    for arm in arms:
        pool = pool_for(rows, verdicts, arm)
        settled = [p for p in pool if p["checker"] is not None]
        sizes = dict(Counter(p["gemini"] for p in settled))
        cell: dict = {"claims": len(pool), "checker_unknown": len(pool) - len(settled),
                      "verdicts": dict(Counter(p["checker"] for p in pool)), "gemini_unsupported_share": sum(p["gemini"] == "no" for p in pool) / len(pool) if pool else None}
        lab = [x for x in usable if x["arm"] == arm]
        for name, positive in (("strict", STRICT), ("loose", LOOSE)):
            if not settled or not lab or any(s not in {x["gemini"] for x in lab} for s in sizes):
                cell[name] = None
                continue
            f_all = [float(p["checker"] in positive) for p in settled]
            res = ppi_mean(f_all, [float(x["human"] == "no") for x in lab], [float(x["checker"] in positive) for x in lab],
                           strata_labeled=[x["gemini"] for x in lab], strata_sizes=sizes)
            for k in ("estimate", "ci_low", "ci_high"):
                res[k] = min(1.0, max(0.0, res[k]))
            cell[name] = res | {"labelled": len(lab)}
        out["arms"][arm] = cell
    return out


def load_verdicts(folder: Path) -> dict:
    out = {}
    for line in (folder / "support_verdicts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[(r["arm"], r["question_id"], r["claim"])] = r["verdict"]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run")
    parser.add_argument("support_dir")
    parser.add_argument("sheet")
    parser.add_argument("key")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    from eval.run_baseline_eval import load_run

    _, rows, _ = load_run(Path(args.run))
    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        sheet = {row["item"]: row for row in csv.DictReader(f)}
    result = analyse(rows, load_verdicts(Path(args.support_dir)), json.loads(Path(args.key).read_text(encoding="utf-8")), sheet)
    print(json.dumps({k: v for k, v in result.items() if k != "arms"}, indent=1))
    for arm, c in result["arms"].items():
        print(arm, {k: v for k, v in c.items() if k not in ("strict", "loose")})
        for name in ("strict", "loose"):
            r = c[name]
            print(f"   unsupported ({name}): " + ("n/a" if not r else f"PPI {r['estimate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  checker mean {r['judge_mean']:.3f}  labelled {r['labelled']}"))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
