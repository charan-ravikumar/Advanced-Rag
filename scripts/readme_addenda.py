"""Numbers the README states from saved run folders, recomputed or summarised without running any model (2026-12-11).

    python scripts/readme_addenda.py      # writes runs/analysis/<UTC>_<fp8>_readme_addenda/results.json

1. Arms A, D, F and G of the project's own TEST split (runs/eval/20261122T144233Z_3afc204d_test_paper): nDCG@10 per arm with a 95%
   per-question bootstrap interval, and the three pre-registered differences with a paired per-question bootstrap (5,000 resamples,
   seed 0) and NO multiplicity correction. This replaces the paper-clustered intervals with Holm correction that were reported first;
   those are archived in docs/archive/2026-12-11_clustered_holm_numbers.md.
2. The latency the HyDE rewrite adds, from the official test retrieval run of the frozen arm R4: per-call times measured once, when each
   result was first made and cached (the Claude Haiku call, the extra Cortex embedding of the hypothetical passage), and the sequential
   sum query embedding + HyDE call + extra embedding + Qdrant search, against the same sum without the HyDE parts.

Reads saved per-question rows only (numbers, no text); sends nothing.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_SPLIT_RUN = "runs/eval/20261122T144233Z_3afc204d_test_paper"
OFFICIAL_RETRIEVAL_RUN = "runs/final/20261210T100529Z_15bc2e90_test_paper"
ARMS = ("A", "D", "F", "G")
PAIRS = (("A", "D"), ("F", "D"), ("D", "G"))  # the pre-registered comparisons, first arm minus second
METRIC = "nDCG@10"


def arm_interval(values: list[float], resamples: int, seed: int) -> dict:
    from eval.compare import paired_bootstrap

    b = paired_bootstrap(values, resamples, seed)  # the bootstrap of a mean: the values play the role of the differences
    return {"mean": b["mean_diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"], "n": b["n"]}


def test_split_section(rows: list[dict]) -> dict:
    from eval.compare import RESAMPLES, SEED, compare, metric_by_question

    arms = {a: arm_interval(list(metric_by_question(rows, a, METRIC).values()), RESAMPLES, SEED) for a in ARMS}
    report = compare(rows, list(PAIRS), (METRIC,), RESAMPLES, SEED, cluster=False, holm=False)
    diffs = {f"{r['arm_x']}-{r['arm_y']}": {k: r[k] for k in ("mean_diff", "ci_low", "ci_high", "p_value", "wins", "losses", "ties", "n")}
             for r in report["results"]}
    return {"source_run": TEST_SPLIT_RUN, "metric": METRIC, "interval": f"95% per-question bootstrap, {RESAMPLES} resamples, seed {SEED}",
            "correction": "none", "arms": arms, "differences": diffs}


def _pct(xs: list[float]) -> dict:
    return {"p50": float(np.percentile(xs, 50)), "p95": float(np.percentile(xs, 95)), "n": len(xs)}


def hyde_latency_section(rows: list[dict]) -> dict:
    r4 = [r for r in rows if r["arm"] == "R4"]
    extra = [r["latency_extra_ms"] for r in r4]
    with_hyde = [e["query_embedding_cached_ms"] + (e.get("transform_cached_ms") or 0.0) + (e.get("extra_embedding_cached_ms") or 0.0)
                 + r["retrieval_latency_ms"]["total"] for r, e in zip(r4, extra)]
    without = [e["query_embedding_cached_ms"] + r["retrieval_latency_ms"]["total"] for r, e in zip(r4, extra)]
    return {"source_run": OFFICIAL_RETRIEVAL_RUN, "arm": "R4",
            "note": "per-call times measured once when each result was first made and cached; sums are sequential, from one Mac; ms",
            "hyde_call_ms": _pct([e["transform_cached_ms"] for e in extra if e.get("transform_cached_ms") is not None]),
            "hyde_failed": sum(bool(e.get("transform_failed")) for e in extra),
            "extra_embedding_ms": _pct([e["extra_embedding_cached_ms"] for e in extra if e.get("extra_embedding_cached_ms") is not None]),
            "retrieval_with_hyde_ms": _pct(with_hyde), "retrieval_without_hyde_parts_ms": _pct(without)}


def load(rel: str) -> list[dict]:
    with open(ROOT / rel / "per_question.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    from utils.fingerprint import code_fingerprint

    fp = code_fingerprint()
    now = datetime.now(timezone.utc)
    results = {"test_split_per_question": test_split_section(load(TEST_SPLIT_RUN)), "official_test_hyde_latency": hyde_latency_section(load(OFFICIAL_RETRIEVAL_RUN))}
    out = ROOT / "runs" / "analysis" / f"{now.strftime('%Y%m%dT%H%M%SZ')}_{fp[:8]}_readme_addenda"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({"created_utc": now.isoformat(), "code_fingerprint": fp, "source_run": TEST_SPLIT_RUN,
                                                 "sources": [TEST_SPLIT_RUN, OFFICIAL_RETRIEVAL_RUN], "script": "scripts/readme_addenda.py"}, indent=2), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
