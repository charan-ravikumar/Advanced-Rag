"""Apply the decision rule of eval/PREREGISTRATION_final.md (section 4) MECHANICALLY and write ``eval/final_freeze.json``.

    python eval/final_decision.py --run runs/eval/<run folder> [--out eval/final_freeze.json]

Adopted: the 95% interval of the mean nDCG@10 difference (per-question paired bootstrap, 5,000 resamples, seed 0, no correction) lies entirely above zero
AND the mean OfficialEvidenceF1@10 difference is >= 0. Frozen: the arm with the highest mean nDCG@10 among R0 and the adopted arms (ties: the lower arm number).
Refuses to overwrite an existing freeze file. This file is NOT ``eval/heldout_freeze.json`` (the official test set's freeze) and never touches it."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COMPARISONS = (("R1", "R0"), ("R2", "R1"), ("R3", "R2"), ("R4", "R2"))
PRIMARY, SECONDARY = "nDCG@10", "OfficialEvidenceF1@10"


def decide(report: dict, means: dict[str, float]) -> dict:
    by = {(r["arm_x"], r["arm_y"], r["metric"]): r for r in report["results"]}
    steps, adopted = [], []
    for x, y in COMPARISONS:
        p, s = by[(x, y, PRIMARY)], by[(x, y, SECONDARY)]
        ok = p["ci_low"] > 0 and s["mean_diff"] >= 0
        steps.append({"comparison": f"{x} vs {y}", "nDCG@10_diff": p["mean_diff"], "nDCG@10_ci": [p["ci_low"], p["ci_high"]], "OfficialEvidenceF1@10_diff": s["mean_diff"],
                      "wins_losses_ties": [p["wins"], p["losses"], p["ties"]], "adopted": bool(ok)})
        if ok:
            adopted.append(x)
    eligible = ["R0"] + adopted
    frozen = max(eligible, key=lambda a: (means[a], -int(a[1:])))
    return {"steps": steps, "adopted": adopted, "eligible": eligible, "frozen_arm": frozen, "mean_nDCG@10": {a: means[a] for a in eligible}}


def main(argv=None) -> int:
    from eval.compare import compare, load_rows
    from eval.run_retrieval_eval import ARMS

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=str(ROOT / "eval" / "final_freeze.json"))
    args = ap.parse_args(argv)
    out, run = Path(args.out), Path(args.run)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists; a freeze is never recreated.")
    rows, config = load_rows(run), json.loads((run / "config.json").read_text(encoding="utf-8"))
    pairs = list(COMPARISONS)
    report = compare(rows, pairs, (PRIMARY, SECONDARY), 5000, 0, cluster=False, holm=False)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))["arms"]
    means = {a: summary[a]["means"][PRIMARY] for a in summary}
    decision = decide(report, means)
    arm = ARMS[decision["frozen_arm"]]
    from dataclasses import asdict

    freeze = {"created_utc": datetime.now(timezone.utc).isoformat(), "preregistration": config["preregistration"], "run_folder": str(run),
              "run_per_question_sha256": hashlib.sha256((run / "per_question.jsonl").read_bytes()).hexdigest(), "code_fingerprint": config["code_fingerprint"],
              "decision": decision, "frozen_configuration": {"arm": asdict(arm), "top_k": config["top_k"], "candidate_k": config["candidate_k"],
                                                            "collection_of_arm": config["stores"].get(f"recursive@{arm.backend}", {}).get("vector_collection"),
                                                            "query_prefix": config["stores"].get(f"recursive@{arm.backend}", {}).get("query_prefix")},
              "note": "Applied mechanically by eval/final_decision.py. The rule changes nothing after results; generation arms never change this configuration."}
    out.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
