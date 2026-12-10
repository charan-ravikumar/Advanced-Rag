"""Metrics of the baseline generation evaluation (B0, B1, B4). Pure: no network, no store, no SDK.

A ROW is one (question, baseline, mode) answer: ``question_id, paper_id, baseline ("B0"|"B1"|"B4"), mode ("short"|"long"), answerable,
abstained, metrics{...}``. Every interval is a 95% bootstrap over PAPERS (a paper's questions stay together).

Abstention, with "positive" = the question is unanswerable (per mode):
* abstention recall     = abstained unanswerable / unanswerable
* false-abstention rate = abstained answerable / answerable
* abstention precision  = abstained unanswerable / all abstained
* abstention F1         = harmonic mean of precision and recall
* balanced accuracy     = (abstention recall + (1 - false-abstention rate)) / 2"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

RESAMPLES, SEED = 5000, 0
SHORT_METRICS = ("JudgeCorrect_all", "AnswerF1", "YesNoAccuracy", "JudgeCorrect", "JudgeCorrectOrPartial", "AnswerF1_when_answered")
LONG_METRICS = ("CitationValidity", "HasCitation", "QuoteVerified", "ClaimSupported", "ClaimSupportedByCited", "AnswerFullySupported")
OPERATIONAL = ("latency_ms", "prompt_tokens", "completion_tokens", "cost_usd")
# Qasper's official metrics (eval/official_metrics.py), over EVERY row with references: unanswerable questions included, as officially.
# Evidence-F1 exists for long answers only (their cited passages); the repository's own AnswerF1 above is a different metric.
OFFICIAL_METRICS = ("OfficialAnswerF1", "OfficialEvidenceF1", "OfficialEvidenceF1TextOnly")
OFFICIAL_TYPES = ("extractive", "abstractive", "boolean", "none")  # the type of the best-matching reference


BOOTSTRAP_UNIT = "paper"  # "paper": the PRIMARY paper-clustered bootstrap; "question": rows resampled as independent (a second reading of the same numbers)


def _unit(row: dict) -> str:
    return row["paper_id"] if BOOTSTRAP_UNIT == "paper" else row["question_id"]


def ratio_interval(pairs: Sequence[tuple[float, float]], clusters: Sequence[str], *, n_resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """``sum(numerator) / sum(denominator)`` with a paper-clustered bootstrap interval. ``pairs`` holds one (numerator, denominator) per row.
    A mean is the case denominator = 1. ``n`` is the denominator total; a resample with a zero denominator is dropped."""
    totals: dict[str, list[float]] = {}
    for (num, den), cluster in zip(pairs, clusters, strict=True):
        t = totals.setdefault(cluster, [0.0, 0.0])
        t[0] += num
        t[1] += den
    data = np.array([totals[c] for c in sorted(totals)], dtype=float).reshape(-1, 2)
    denominator = float(data[:, 1].sum()) if len(data) else 0.0
    used = int((data[:, 1] > 0).sum()) if len(data) else 0
    out = {"value": None, "ci_low": None, "ci_high": None, "n": int(denominator), "n_papers": used}
    if denominator <= 0:
        return out
    out["value"] = float(data[:, 0].sum() / denominator)
    if used >= 2:
        rng = np.random.default_rng(seed)
        sample = data[rng.integers(0, len(data), size=(n_resamples, len(data)))].sum(axis=1)
        keep = sample[:, 1] > 0
        values = sample[keep, 0] / sample[keep, 1]
        low, high = np.percentile(values, [2.5, 97.5])
        out["ci_low"], out["ci_high"] = float(low), float(high)
    return out


def metric_interval(rows: Sequence[dict], metric: str, **kw) -> dict:
    """Mean of ``row["metrics"][metric]`` over the rows where it is defined."""
    defined = [r for r in rows if r["metrics"].get(metric) is not None]
    return ratio_interval([(float(r["metrics"][metric]), 1.0) for r in defined], [_unit(r) for r in defined], **kw)


def _rate(rows: Sequence[dict], num: Callable[[dict], bool], den: Callable[[dict], bool], **kw) -> dict:
    return ratio_interval([(float(den(r) and num(r)), float(den(r))) for r in rows], [_unit(r) for r in rows], **kw)


def abstention_metrics(rows: Sequence[dict], **kw) -> dict:
    unanswerable = lambda r: not r["answerable"]  # noqa: E731
    answerable = lambda r: r["answerable"]  # noqa: E731
    abstained = lambda r: bool(r["abstained"])  # noqa: E731
    every = lambda r: True  # noqa: E731
    clusters = [_unit(r) for r in rows]
    recall = _rate(rows, abstained, unanswerable, **kw)
    false_rate = _rate(rows, abstained, answerable, **kw)
    scorable = rows if any(unanswerable(r) for r in rows) else []  # without an unanswerable question precision and F1 mean nothing (B4)
    precision = _rate(scorable, unanswerable, abstained, **kw) if scorable else ratio_interval([], [], **kw)
    # F1 = 2 TP / (abstained + unanswerable): a ratio of sums, so it can be bootstrapped the same way
    f1 = ratio_interval([(2.0 * (abstained(r) and unanswerable(r)), float(abstained(r)) + float(unanswerable(r))) for r in scorable],
                        clusters if scorable else [], **kw)
    out = {"abstention_recall": recall, "false_abstention_rate": false_rate, "abstention_precision": precision, "abstention_f1": f1,
           "answered_on_unanswerable": _rate(rows, lambda r: not abstained(r), unanswerable, **kw),
           "abstention_rate_overall": _rate(rows, abstained, every, **kw)}
    if recall["value"] is not None and false_rate["value"] is not None:
        out["balanced_accuracy"] = (recall["value"] + 1.0 - false_rate["value"]) / 2.0
    return out


def pooled(rows: Sequence[dict], numerator: str, denominator: str, **kw) -> dict:
    """Pooled rate from per-row counts in ``row["counts"]`` (for example valid cited labels / cited labels)."""
    return ratio_interval([(float(r.get("counts", {}).get(numerator, 0)), float(r.get("counts", {}).get(denominator, 0))) for r in rows],
                          [_unit(r) for r in rows], **kw)


def _percentiles(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p95": None, "mean": None, "total": None}
    a = np.array(values, dtype=float)
    return {"n": len(values), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean()), "total": float(a.sum())}


def summarize_cell(rows: Sequence[dict], mode: str, **kw) -> dict:
    """Every metric of one (baseline, mode)."""
    answerable = [r for r in rows if r["answerable"]]
    out: dict = {"n_rows": len(rows), "n_answerable": len(answerable), "n_unanswerable": len(rows) - len(answerable),
                 "invalid_or_truncated_replies": sum(1 for r in rows if r.get("errors")), "abstention": abstention_metrics(rows, **kw)}
    if mode == "short":
        out["answerable"] = {m: metric_interval(answerable, m, **kw) for m in SHORT_METRICS}
        retrieved = [r for r in answerable if r.get("gold_evidence_in_context") is not None]
        if retrieved:
            out["AnswerF1_when_gold_evidence_in_context"] = metric_interval([r for r in retrieved if r["gold_evidence_in_context"]], "AnswerF1", **kw)
            out["AnswerF1_when_gold_evidence_missing"] = metric_interval([r for r in retrieved if not r["gold_evidence_in_context"]], "AnswerF1", **kw)
            out["gold_evidence_in_context_rate"] = ratio_interval([(float(r["gold_evidence_in_context"]), 1.0) for r in retrieved],
                                                                  [_unit(r) for r in retrieved], **kw)
    else:
        out["citation_label_validity_pooled"] = pooled(rows, "valid_citations", "citations", **kw)
        out["quote_verified_pooled"] = pooled(rows, "verified_quotes", "quotes", **kw)
        out["claim_supported_pooled"] = pooled(rows, "supported_claims", "judged_claims", **kw)
        out["claim_supported_by_cited_pooled"] = pooled(rows, "cited_supported_claims", "judged_claims", **kw)
        out["per_answer"] = {m: metric_interval(rows, m, **kw) for m in LONG_METRICS}
        out["unanswerable_answered_but_fully_supported"] = metric_interval([r for r in rows if not r["answerable"]], "AnswerFullySupported", **kw)
    split = {name: [r for r in answerable if r.get("table_evidence") is flag] for name, flag in (("table_or_figure_evidence", True), ("text_evidence_only", False))}
    names = ("JudgeCorrect_all", "AnswerF1") if mode == "short" else ("ClaimSupported", "QuoteVerified")
    out["by_evidence_type"] = {name: {"false_abstention_rate": abstention_metrics(subset, **kw)["false_abstention_rate"],
                                      **{m: metric_interval(subset, m, **kw) for m in names}} for name, subset in split.items() if subset}
    out["official"] = {m: metric_interval(rows, m, **kw) for m in OFFICIAL_METRICS}
    out["official"]["OfficialAnswerF1_by_type"] = {t: metric_interval([r for r in rows if r.get("official_answer_type") == t], "OfficialAnswerF1", **kw)
                                                   for t in OFFICIAL_TYPES}
    values = lambda key: [r[key] for r in rows if r.get(key) is not None]  # noqa: E731
    out["operational"] = {key: _percentiles(values(key)) for key in OPERATIONAL}
    cost = sum(values("cost_usd"))
    correct = sum(1 for r in answerable if r["metrics"].get("JudgeCorrect") == 1.0)
    out["operational"]["generator_cost_per_judged_correct_answer_usd"] = None if mode != "short" or not correct else cost / correct
    return out


PAIRED = (("B1k10", "B1"), ("B4", "B1"), ("B4", "B1k10"), ("B1", "B0"), ("B5", "B1"), ("B5", "B0"), ("B4", "B5"))
PAIRED_METRICS = {"short": ("JudgeCorrect_all", "AnswerF1", "Abstained"), "long": ("ClaimSupported", "AnswerFullySupported", "Abstained")}


def paired_differences(rows: Sequence[dict], **kw) -> dict:
    """First minus second on the SAME questions (answerable and unanswerable separately for abstention), with a paper-clustered interval on the
    per-question differences. A question counts only when both baselines define the metric."""
    index: dict[tuple, dict] = {(r["baseline"], r["mode"], r["question_id"]): r for r in rows}
    out: dict = {}
    for first, second in PAIRED:
        for mode, metrics in PAIRED_METRICS.items():
            pairs = [(index[(first, mode, q)], r) for (b, m, q), r in index.items() if b == second and m == mode and (first, mode, q) in index]
            for metric in metrics:
                for group, keep in (("answerable", True), ("unanswerable", False)):
                    if metric != "Abstained" and not keep:
                        continue
                    defined = [(x, y) for x, y in pairs if x["answerable"] is keep and x["metrics"].get(metric) is not None and y["metrics"].get(metric) is not None]
                    if not defined:
                        continue
                    diff = ratio_interval([(x["metrics"][metric] - y["metrics"][metric], 1.0) for x, y in defined], [_unit(x) for x, _ in defined], **kw)
                    out[f"{first} - {second} | {mode} | {metric} | {group}"] = diff
    return out


def determinism(first: Sequence[dict], second: Sequence[dict]) -> dict:
    """How well two independent runs agree, per (baseline, mode), over the rows both have."""
    key = lambda r: (r["baseline"], r["mode"], r["question_id"])  # noqa: E731
    a, b = {key(r): r for r in first}, {key(r): r for r in second}
    out: dict = {"only_in_first": len(set(a) - set(b)), "only_in_second": len(set(b) - set(a)), "cells": {}}
    for cell in sorted({(k[0], k[1]) for k in set(a) & set(b)}):
        pairs = [(a[k], b[k]) for k in sorted(set(a) & set(b)) if k[:2] == cell]
        entry: dict = {"n": len(pairs),
                       "identical_answer_text": sum(x["answer"] == y["answer"] for x, y in pairs),
                       "same_abstention": sum(x["abstained"] == y["abstained"] for x, y in pairs),
                       "same_context": sum(x.get("context_hash") == y.get("context_hash") for x, y in pairs), "metrics": {}}
        for metric in SHORT_METRICS + LONG_METRICS:
            both = [(x["metrics"][metric], y["metrics"][metric]) for x, y in pairs
                    if x["metrics"].get(metric) is not None and y["metrics"].get(metric) is not None]
            if both:
                entry["metrics"][metric] = {"n": len(both), "rows_that_differ": sum(abs(p - q) > 1e-9 for p, q in both),
                                            "mean_first": float(np.mean([p for p, _ in both])), "mean_second": float(np.mean([q for _, q in both]))}
        out["cells"][f"{cell[0]}_{cell[1]}"] = entry
    # a repeat over a SAMPLE of the questions is compared on what it covers; rows missing from the first run are still a mismatch
    out["deterministic"] = bool(out["cells"]) and not out["only_in_second"] and all(
        c["identical_answer_text"] == c["n"] and all(m["rows_that_differ"] == 0 for m in c["metrics"].values()) for c in out["cells"].values())
    return out
