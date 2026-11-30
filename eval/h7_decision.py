"""Apply the pre-registered H7 decision rule (``eval/PREREGISTRATION_h7.md`` section 4) to a paper run and a corpus run.

    python eval/h7_decision.py --paper runs/eval/<run> --corpus runs/eval/<run>

Reads saved runs only. Writes runs/analysis/<UTC>_<fingerprint8>_h7_decision/ with results.json and report.txt.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.compare import (  # noqa: E402
    RESAMPLES,
    SEED,
    clustered_bootstrap,
    load_rows,
    metric_by_question,
    paper_by_question,
)

MARGIN = -0.02
PRIMARY = {"paper": "nDCG@10", "corpus": "Recall@50"}
SECONDARY = {"paper": ("MRR", "HitRate@5", "EvidenceRecall@10"), "corpus": ("nDCG@10", "DocHit@10")}
BASELINE = "chroma"
CANDIDATES = ("pg_bm25", "pg_tsv")
ALPHAS = {"primary": 0.05, "sensitivity": 0.025}  # 95% intervals; 97.5% = Bonferroni over the two Postgres arms


def difference(rows: list[dict], x: str, y: str, metric: str, alpha: float) -> dict:
    """x minus y on ``metric``: mean difference and the paper-clustered interval."""
    mx, my = metric_by_question(rows, x, metric), metric_by_question(rows, y, metric)
    if not mx or set(mx) != set(my):
        raise ValueError(f"arms {x} and {y} were not scored on the same questions for {metric}")
    ids = sorted(mx)
    papers = paper_by_question(rows)
    res = clustered_bootstrap([mx[i] - my[i] for i in ids], [papers[i] for i in ids], RESAMPLES, SEED, alpha)
    return {"x": x, "y": y, "metric": metric, "n_questions": res["n"], "n_papers": res["n_clusters"],
            "mean_x": sum(mx.values()) / len(ids), "mean_y": sum(my.values()) / len(ids), "mean_diff": res["mean_diff"],
            "ci_low": res["ci_low"], "ci_high": res["ci_high"], "confidence": 1 - alpha}


def passes(intervals: list[dict], margin: float = MARGIN) -> bool:
    """An arm passes when EVERY lower bound is strictly above the margin."""
    return bool(intervals) and all(i["ci_low"] > margin for i in intervals)


def choose(passing: list[str], head_to_head: list[dict]) -> str | None:
    """``head_to_head``: (pg_bm25 - pg_tsv) on each primary metric. Rule 3 of the pre-registration."""
    if len(passing) < 2:
        return passing[0] if passing else None
    better = any(i["ci_low"] > 0 for i in head_to_head)
    worse = any(i["ci_high"] < 0 for i in head_to_head)
    return "pg_bm25" if better and not worse else "pg_tsv"


def decide(rows: dict[str, list[dict]]) -> dict:
    """``rows``: mode -> per-question rows of that run."""
    out: dict = {"margin": MARGIN, "baseline": BASELINE, "resamples": RESAMPLES, "seed": SEED}
    for label, alpha in ALPHAS.items():
        arms = {}
        for arm in CANDIDATES:
            found = [difference(rows[mode], arm, BASELINE, metric, alpha) for mode, metric in PRIMARY.items()]
            arms[arm] = {"intervals": found, "passes": passes(found)}
        passing = [a for a in CANDIDATES if arms[a]["passes"]]
        head = [difference(rows[mode], "pg_bm25", "pg_tsv", metric, alpha) for mode, metric in PRIMARY.items()]
        out[label] = {"arms": arms, "supported": bool(passing), "chosen": choose(passing, head), "pg_bm25_minus_pg_tsv": head}
    out["secondary_descriptive"] = [difference(rows[mode], arm, BASELINE, metric, 0.05)
                                    for mode, metrics in SECONDARY.items() for metric in metrics for arm in CANDIDATES]
    out["sensitivity_agrees"] = (out["primary"]["supported"], out["primary"]["chosen"]) == (out["sensitivity"]["supported"],
                                                                                            out["sensitivity"]["chosen"])
    return out


def _line(i: dict) -> str:
    return (f"{i['x'] + ' - ' + i['y']:18} {i['metric']:17} n={i['n_questions']:>3} papers={i['n_papers']:>3}  "
            f"{i['mean_x']:.4f} vs {i['mean_y']:.4f}  diff {i['mean_diff']:+.4f}  "
            f"{i['confidence']:.1%} CI [{i['ci_low']:+.4f}, {i['ci_high']:+.4f}]")


def report(result: dict) -> str:
    lines = [f"H7 (DEV, pre-registered). Pass rule: lower CI bound > {result['margin']} on nDCG@10 (paper) AND Recall@50 (corpus).",
             "Paper-clustered paired bootstrap."]
    for label in ALPHAS:
        block = result[label]
        lines += ["", f"[{label}]"]
        for arm, data in block["arms"].items():
            lines += [_line(i) for i in data["intervals"]]
            lines.append(f"  -> {arm}: {'PASS' if data['passes'] else 'FAIL'}")
        lines += [_line(i) for i in block["pg_bm25_minus_pg_tsv"]]
        lines.append(f"  H7 {'SUPPORTED' if block['supported'] else 'NOT SUPPORTED'}; chosen store: {block['chosen'] or BASELINE}")
    lines += ["", "[secondary, descriptive only]"] + [_line(i) for i in result["secondary_descriptive"]]
    return "\n".join(lines) + "\n"


def check_runs(configs: dict[str, dict]) -> None:
    """The two runs must be dev runs of H7 on the same data, code and pre-registration."""
    for mode, config in configs.items():
        if (config.get("experiment"), config.get("split"), config.get("eval_mode")) != ("H7", "dev", mode):
            raise SystemExit(f"REFUSED: the {mode} run is not an H7 dev run of that mode")
    a, b = configs["paper"], configs["corpus"]
    same = {"code fingerprint": lambda c: c["code_fingerprint"],
            "pre-registration": lambda c: c["preregistration"]["sha256_original_text"],
            "store digests": lambda c: {k: v["store_digest"] for k, v in c["stores"].items()},
            "golden set": lambda c: c["golden_set"]["sha256"]}
    for name, get in same.items():
        if get(a) != get(b):
            raise SystemExit(f"REFUSED: the two runs differ in their {name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paper", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs" / "analysis"))
    args = ap.parse_args(argv)
    folders = {"paper": Path(args.paper), "corpus": Path(args.corpus)}
    configs = {m: json.loads((f / "config.json").read_text(encoding="utf-8")) for m, f in folders.items()}
    check_runs(configs)
    result = decide({m: load_rows(f) for m, f in folders.items()})

    from utils.fingerprint import code_fingerprint

    started = datetime.now(timezone.utc)
    result = {"created_utc": started.isoformat(), "experiment": "H7", "split": "dev", "code_fingerprint": code_fingerprint(),
              "preregistration_sha256": configs["paper"]["preregistration"]["sha256_original_text"],
              "source_run": {m: f"runs/eval/{f.resolve().name}" for m, f in folders.items()}, **result}
    run_dir = Path(args.out) / f"{started.strftime('%Y%m%dT%H%M%SZ')}_{result['code_fingerprint'][:8]}_h7_decision"
    run_dir.mkdir(parents=True, exist_ok=False)
    text = report(result)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (run_dir / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
