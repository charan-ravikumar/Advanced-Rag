"""Apply the pre-registered H11-lite decision rule (``eval/PREREGISTRATION_h11.md`` section 4) to saved runs. Reads only; changes no model.

    python eval/h11_decision.py --haiku runs/gen/<h1> runs/gen/<h2> --latency runs/measurements/<probe> [--count-failures-as-invalid]

Writes runs/analysis/<UTC>_<fingerprint8>_h11_decision/ with results.json and report.txt. Differences are H (cheaper) minus S (Sonnet), on the
same questions, with paper-clustered paired bootstrap intervals."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eval.compare import RESAMPLES, SEED, holm_significant  # noqa: E402
from eval.run_baseline_eval import INVALID_OUTPUT_ERRORS, load_run  # noqa: E402
from eval.run_h11 import CHEAP, SONNET, SONNET_RUN  # noqa: E402

MARGIN = 0.03
ALPHA, ONE_SIDED_ALPHA = 0.05, 0.025
SAME_IN_BOTH_REPEATS = ("generator", "judge", "retrieval", "prompts", "prices", "store", "golden_set_sha256", "code_fingerprint", "sonnet_run")


# ---- one bootstrap for every comparison -------------------------------------------------------------------------------------

def clustered_difference(values: np.ndarray, clusters: Sequence[str], statistic: Callable[[np.ndarray], np.ndarray],
                         n_resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, np.ndarray]:
    """``values``: one row of sufficient statistics per observation. They are summed per paper, papers are resampled (same draws as
    ``eval.compare.clustered_bootstrap``), and ``statistic`` maps summed rows to H - S. Returns the observed value and the resampled values."""
    names = sorted(set(clusters))
    index = {c: i for i, c in enumerate(names)}
    sums = np.zeros((len(names), values.shape[1]))
    for row, cluster in zip(values, clusters, strict=True):
        sums[index[cluster]] += row
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(names), size=(n_resamples, len(names)))
    with np.errstate(invalid="ignore", divide="ignore"):
        observed = float(statistic(sums.sum(axis=0, keepdims=True))[0])
        samples = statistic(sums[draw].sum(axis=1))
    return observed, samples[np.isfinite(samples)]  # a resample with an empty denominator is dropped


def ratio_difference(s: np.ndarray) -> np.ndarray:
    """Columns: S numerator, S denominator, H numerator, H denominator."""
    return s[:, 2] / s[:, 3] - s[:, 0] / s[:, 1]


def summarize_difference(observed: float, samples: np.ndarray, alpha: float = ALPHA) -> dict:
    low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    n = len(samples)
    p = min(1.0, 2 * min((np.sum(samples <= 0) + 1) / (n + 1), (np.sum(samples >= 0) + 1) / (n + 1)))
    return {"difference": observed, "ci_low": float(low), "ci_high": float(high), "p_two_sided": float(p)}


def p_beyond(samples: np.ndarray, margin: float, higher_is_better: bool) -> float:
    """One-sided non-inferiority p-value: the share of resamples at or beyond the margin."""
    beyond = np.sum(samples <= -margin) if higher_is_better else np.sum(samples >= margin)
    return float((beyond + 1) / (len(samples) + 1))


def paired_ratio(rows_s: dict, rows_h: Sequence[dict], parts: Callable[[dict], tuple[float, float]]) -> tuple[dict, np.ndarray]:
    """H - S of the pooled ratio ``sum(num) / sum(den)``. ``rows_s``: question -> row; ``rows_h``: one such mapping per repeat (pooled)."""
    ids = sorted(rows_s)
    values = np.array([[*parts(rows_s[q]), *map(sum, zip(*(parts(h[q]) for h in rows_h)))] for q in ids], dtype=float)
    used = values.any(axis=1)  # a question with a numerator but no denominator (cost without a correct answer) still counts
    values, papers = values[used], [rows_s[q]["paper_id"] for q, keep in zip(ids, used) if keep]
    observed, samples = clustered_difference(values, papers, ratio_difference)
    total = values.sum(axis=0)
    out = {"S": float(total[0] / total[1]), "H": float(total[2] / total[3]), "S_den": float(total[1]), "H_den": float(total[3]),
           "n_questions": len(papers), "n_papers": len(set(papers))}
    return out | summarize_difference(observed, samples), samples


def paired_mean(rows_s: dict, rows_h: Sequence[dict], value: Callable[[dict], float | None]) -> tuple[dict, np.ndarray]:
    """H - S of a per-question value; H is the mean of its repeats on that question. Questions where it is undefined are left out."""
    ids = [q for q in sorted(rows_s) if value(rows_s[q]) is not None and all(value(h[q]) is not None for h in rows_h)]
    values = np.array([[value(rows_s[q]), 1.0, float(np.mean([value(h[q]) for h in rows_h])), 1.0] for q in ids], dtype=float)
    papers = [rows_s[q]["paper_id"] for q in ids]
    observed, samples = clustered_difference(values, papers, ratio_difference)
    means = values.mean(axis=0)
    out = {"S": float(means[0]), "H": float(means[2]), "n_questions": len(ids), "n_papers": len(set(papers))}
    return out | summarize_difference(observed, samples), samples


# ---- what is compared -------------------------------------------------------------------------------------------------------

def metric(name: str) -> Callable[[dict], float | None]:
    return lambda r: None if r["metrics"].get(name) is None else float(r["metrics"][name])


def unsupported_parts(r: dict) -> tuple[float, float]:
    judged = r["counts"].get("judged_claims", 0)
    return float(judged - r["counts"].get("supported_claims", 0)), float(judged)


def cost_per_correct_parts(r: dict) -> tuple[float, float]:
    if r["cost_usd"] is None:
        raise ValueError(f"no cost for {r['question_id']} ({r['arm']}): a price or a token count is missing")
    return float(r["cost_usd"]), float(r["metrics"].get("JudgeCorrect_all") == 1.0)


def valid_json(r: dict) -> float:
    return float(not set(r["errors"]) & INVALID_OUTPUT_ERRORS)


def abstained_if(answerable: bool) -> Callable[[dict], float | None]:
    return lambda r: float(bool(r["abstained"])) if r["answerable"] is answerable else None


def invalid_row(template: dict) -> dict:
    """Pre-registration 5.3: a generation that never succeeded counts as an invalid reply."""
    metrics: dict = {}
    if template["mode"] == "short" and template["answerable"]:
        metrics = {"AnswerF1": 0.0, "JudgeCorrect_all": 0.0}
    return {**{k: template[k] for k in ("question_id", "paper_id", "arm", "baseline", "mode", "answerable")},
            "metrics": metrics, "counts": {}, "abstained": False, "errors": ["invalid_output"], "cost_usd": 0.0, "attempts": None, "imputed": True}


def decide(sonnet: Sequence[dict], repeats: Sequence[Sequence[dict]], probe: Sequence[dict]) -> dict:
    """``sonnet`` and every repeat: ``B1`` rows over the same questions. ``probe``: the latency rows (arms ``S_short`` ... ``H_long``)."""
    by_mode = {m: {r["question_id"]: r for r in sonnet if r["mode"] == m} for m in ("short", "long")}
    h = {m: [{r["question_id"]: r for r in rows if r["mode"] == m} for rows in repeats] for m in ("short", "long")}
    for mode in by_mode:
        if any(set(repeat) != set(by_mode[mode]) for repeat in h[mode]):
            raise ValueError(f"the repeats and the Sonnet rows do not cover the same questions ({mode})")
    f1, f1_samples = paired_mean(by_mode["short"], h["short"], metric("AnswerF1"))
    unsupported, unsupported_samples = paired_ratio(by_mode["long"], h["long"], unsupported_parts)
    cost, _ = paired_ratio(by_mode["short"], h["short"], cost_per_correct_parts)
    f1["passes"] = f1["ci_low"] > -MARGIN
    f1["p_non_inferiority"] = p_beyond(f1_samples, MARGIN, higher_is_better=True)
    f1["shown_worse"] = f1["ci_high"] < 0
    unsupported["passes"] = unsupported["ci_high"] < MARGIN
    unsupported["p_non_inferiority"] = p_beyond(unsupported_samples, MARGIN, higher_is_better=False)
    unsupported["shown_worse"] = unsupported["ci_low"] > 0
    unsupported["ceiling"] = unsupported["S"] + MARGIN
    cost["passes"] = cost["H"] < cost["S"]
    holm = holm_significant([f1["p_non_inferiority"], unsupported["p_non_inferiority"]], ONE_SIDED_ALPHA)
    serve = bool(f1["passes"] and unsupported["passes"] and cost["passes"])
    holm_serve = bool(all(holm) and cost["passes"])

    secondary = {
        "judged_correct_short": paired_mean(by_mode["short"], h["short"], metric("JudgeCorrect_all"))[0],
        **{f"abstention_recall_{m}": paired_mean(by_mode[m], h[m], abstained_if(False))[0] for m in ("short", "long")},
        **{f"false_abstention_rate_{m}": paired_mean(by_mode[m], h[m], abstained_if(True))[0] for m in ("short", "long")},
        "json_validity_long": paired_mean(by_mode["long"], h["long"], valid_json)[0],
        **{f"latency_p95_ms_{m}": latency_difference(probe, m) for m in ("short", "long")},
    }
    for entry, flag in zip(secondary.values(), holm_significant([v["p_two_sided"] for v in secondary.values()])):
        entry["holm_significant"] = flag
    descriptive = {
        "long_cost_per_answer_usd": paired_mean(by_mode["long"], h["long"], lambda r: None if r.get("imputed") else r["cost_usd"])[0],
        "per_repeat": [{"answer_f1": paired_mean(by_mode["short"], [h["short"][i]], metric("AnswerF1"))[0],
                        "unsupported_claim_rate": paired_ratio(by_mode["long"], [h["long"][i]], unsupported_parts)[0],
                        "cost_per_verified_correct_usd": paired_ratio(by_mode["short"], [h["short"][i]], cost_per_correct_parts)[0]}
                       for i in range(len(repeats))],
        "H_replies_with_retries": sum((r.get("attempts") or 1) > 1 for rows in repeats for r in rows),
        "H_imputed_invalid_replies": sum(bool(r.get("imputed")) for rows in repeats for r in rows),
    }
    return {"margin": MARGIN, "resamples": RESAMPLES, "seed": SEED,
            "primary": {"answer_f1": f1, "unsupported_claim_rate": unsupported, "cost_per_verified_correct_usd": cost},
            "decision": "serve the cheaper model" if serve else "keep Sonnet",
            "serve_cheaper_model": serve,
            "sensitivity_holm": {"significant": {"answer_f1": holm[0], "unsupported_claim_rate": holm[1]}, "alpha_one_sided": ONE_SIDED_ALPHA,
                                 "serve_cheaper_model": holm_serve, "agrees": holm_serve == serve},
            "secondary": secondary, "descriptive": descriptive}


def latency_difference(probe: Sequence[dict], mode: str) -> dict:
    """H - S of the p95 latency of one mode, papers resampled, over the questions both models answered."""
    s, h = ({r["question_id"]: r for r in probe if r["arm"] == f"{arm}_{mode}"} for arm in ("S", "H"))
    ids = sorted(set(s) & set(h))
    groups: dict[str, list[tuple[float, float]]] = {}
    for q in ids:
        groups.setdefault(s[q]["paper_id"], []).append((s[q]["latency_ms"], h[q]["latency_ms"]))
    papers = [np.array(groups[p]) for p in sorted(groups)]
    p95 = lambda parts: np.percentile(np.concatenate(parts), 95, axis=0)  # noqa: E731
    observed = p95(papers)
    rng = np.random.default_rng(SEED)
    draws = [p95([papers[i] for i in rng.integers(0, len(papers), len(papers))]) for _ in range(RESAMPLES)]
    samples = np.array([d[1] - d[0] for d in draws])
    return {"S": float(observed[0]), "H": float(observed[1]), "n_questions": len(ids), "n_papers": len(papers),
            **summarize_difference(float(observed[1] - observed[0]), samples)}


# ---- runs, report, files ----------------------------------------------------------------------------------------------------

def check_runs(sonnet: dict, repeats: Sequence[dict], probe: dict) -> None:
    def refuse(reason: str):
        raise SystemExit(f"REFUSED: {reason}")

    if sonnet["generator"]["model"] != SONNET or not sonnet["complete"]:
        refuse("the Sonnet run is not complete")
    if len(repeats) != 2:
        refuse("two repeats of the cheaper model are needed")
    first = repeats[0]
    for c in repeats:
        if c.get("experiment") != "H11" or c.get("pilot") or c["split"] != "dev" or c["generator"]["model"] != CHEAP:
            refuse("not an H11 run of the cheaper model")
        if c["questions"]["unanswerable_from_old_test_split"] or c["questions"]["ids"] != first["questions"]["ids"]:
            refuse("the repeats must cover the same dev questions")
        for key in SAME_IN_BOTH_REPEATS:
            if c[key] != first[key]:
                refuse(f"the repeats differ in {key}")
    if first["cache_tag"] == repeats[1]["cache_tag"]:
        refuse("the repeats share a cache, so they are not independent")
    if probe.get("experiment") != "H11" or not probe.get("complete") or probe.get("models") != {"S": SONNET, "H": CHEAP}:
        refuse("the latency folder is not a complete H11 probe")
    hashes = {c["preregistration"]["sha256_original_text"] for c in [*repeats, probe]}
    if len(hashes) != 1:
        refuse("the runs were made under different pre-registrations")


def repeat_rows(rows: list[dict], summary: dict, sonnet: Sequence[dict], impute: bool) -> list[dict]:
    """A repeat's rows, with the pre-registered stand-in for generations that never succeeded."""
    if summary["judge_failures"]:
        raise SystemExit("REFUSED: judge replies are missing; rerun the same tag (a judge reply is never imputed)")
    have = {(r["question_id"], r["arm"]) for r in rows}
    missing = [r for r in sonnet if (r["question_id"], r["arm"]) not in have]
    if missing and not impute:
        raise SystemExit(f"REFUSED: {len(missing)} replies are missing; rerun the same tag. After two reruns, pass --count-failures-as-invalid")
    return rows + [invalid_row(r) for r in missing]


def _line(name: str, d: dict) -> str:
    extra = f"  Holm {'yes' if d['holm_significant'] else 'no'}" if "holm_significant" in d else ""
    return (f"{name:34} S {d['S']:.5f}  H {d['H']:.5f}  H-S {d['difference']:+.5f}  95% CI [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]  "
            f"n={d['n_questions']} papers={d['n_papers']}{extra}")


def report(result: dict) -> str:
    p = result["primary"]
    lines = [f"H11-lite (DEV/EXPLORATORY, pre-registered). S = {SONNET} (saved run), H = {CHEAP} (mean/pool of two repeats).",
             f"Serve H only if: Answer-F1 CI lower bound > -{result['margin']}, unsupported-claim rate CI upper bound < +{result['margin']}, "
             "and H's cost per verified correct answer is lower.", "", "[primary]"]
    for name, d in p.items():
        lines.append(_line(name, d) + f"  -> {'PASS' if d['passes'] else 'FAIL'}" + (" (shown worse)" if d.get("shown_worse") else ""))
    sensitivity = result["sensitivity_holm"]
    lines += ["", f"DECISION: {result['decision']}.",
              f"Holm sensitivity on the two one-sided non-inferiority p-values: {'agrees' if sensitivity['agrees'] else 'DISAGREES'}.", "",
              "[secondary, descriptive; two-sided p-values, Holm over this block]"]
    lines += [_line(n, d) for n, d in result["secondary"].items()]
    lines += ["", "[descriptive]", _line("long_cost_per_answer_usd", result["descriptive"]["long_cost_per_answer_usd"])]
    for i, repeat in enumerate(result["descriptive"]["per_repeat"], 1):
        lines += [_line(f"h{i} {n}", d) for n, d in repeat.items()]
    lines += [f"H replies that needed a retry: {result['descriptive']['H_replies_with_retries']}; "
              f"counted as invalid because they never succeeded: {result['descriptive']['H_imputed_invalid_replies']}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--haiku", nargs=2, required=True, metavar=("H1", "H2"))
    ap.add_argument("--latency", required=True)
    ap.add_argument("--count-failures-as-invalid", action="store_true", help="only after two reruns of the same tag (pre-registration 5.3)")
    ap.add_argument("--out", default=str(ROOT / "runs" / "analysis"))
    args = ap.parse_args(argv)
    sonnet_config, sonnet_rows, _ = load_run(SONNET_RUN)
    loaded = [load_run(Path(f)) for f in args.haiku]
    probe_config, probe_rows, _ = load_run(Path(args.latency))
    check_runs(sonnet_config, [c for c, _, _ in loaded], probe_config)
    ids = set(loaded[0][0]["questions"]["ids"])
    sonnet = [r for r in sonnet_rows if r["baseline"] == "B1" and r["question_id"] in ids]
    if len(sonnet) != 2 * len(ids):
        raise SystemExit("REFUSED: the Sonnet run does not hold every question")
    repeats = [repeat_rows(rows, summary, sonnet, args.count_failures_as_invalid) for _, rows, summary in loaded]
    contexts = {(r["question_id"], r["arm"]): r["context_hash"] for r in sonnet}
    if any(r["context_hash"] != contexts[(r["question_id"], r["arm"])] for rows in repeats for r in rows if not r.get("imputed")):
        raise SystemExit("REFUSED: a repeat used other passages than the Sonnet run")
    result = decide(sonnet, repeats, probe_rows)

    from utils.fingerprint import code_fingerprint

    started = datetime.now(timezone.utc)
    result = {"created_utc": started.isoformat(), "experiment": "H11", "split": "dev", "code_fingerprint": code_fingerprint(),
              "preregistration_sha256": loaded[0][0]["preregistration"]["sha256_original_text"],
              "source_run": {"S": f"runs/gen/{SONNET_RUN.name}", "h1": f"runs/gen/{Path(args.haiku[0]).resolve().name}",
                             "h2": f"runs/gen/{Path(args.haiku[1]).resolve().name}",
                             "latency": f"runs/measurements/{Path(args.latency).resolve().name}"}, **result}
    run_dir = Path(args.out) / f"{started.strftime('%Y%m%dT%H%M%SZ')}_{result['code_fingerprint'][:8]}_h11_decision"
    run_dir.mkdir(parents=True, exist_ok=False)
    text = report(result)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (run_dir / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
