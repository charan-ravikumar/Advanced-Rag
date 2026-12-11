"""The Evaluation tab. It reads ONLY the committed artifact (``app_data/results.json``, built from saved run folders by ``scripts/build_app_artifacts.py``) and never runs anything:
no retrieval, no model call, no network. Every table carries a scope caption (TEST / DEV / EXPLORATORY, split, setting, n, run folder, fingerprint); every number is formatted from the
artifact and from nothing else. A missing or partly invalid artifact shows a notice and whatever sections are valid.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from app.artifacts import fmt_ms, scope_caption

METRIC_COLUMNS = [("nDCG@10", "nDCG@10"), ("MRR", "MRR"), ("HitRate@5", "HitRate@5"), ("EvidenceRecall@10", "EvidenceRecall@10"), ("EvidenceF1@5", "EvidenceF1@5")]
LABEL_HELP = {"TEST": "final split, run once", "DEV": "development split: configurations were chosen on it, so it is optimistic", "EXPLORATORY": "small sample, not a result"}

NOT_SHOWN = (
    "**The official test set was used once, for the frozen configuration only.** The other generation numbers below are on the dev split and are exploratory; the older \"TEST split\" "
    "is a slice of the dev set, measured for retrieval only.",
    "**The judge is uncalibrated.** Judged correctness, claim support and the RAGAS scores come from an LLM that has not been compared with human labels: they are its opinion, "
    "not a measurement of correctness.",
    "**Generation is not exactly repeatable.** The same question and passages can give a differently worded answer.",
    "**Answer-F1 is word overlap.** A correct answer in other words scores low; a long answer that happens to contain the reference words scores high. A valid citation shows which passage was "
    "pointed at, not that it supports the claim.",
    "**Retrieval metrics are about finding evidence paragraphs, not about answer quality.** A better retrieval number does not by itself mean better answers.",
    "**One dataset.** Qasper: English NLP papers, questions written from the title and abstract. Text evidence only (tables and figures are excluded). Results do not transfer to other domains or languages.",
    "**Latency is measured on one machine's CPU, retrieval only** (not end-to-end, not under load). The language-model call adds its own time.",
    "**No comparison with other systems and no user study.**",
)


def _fmt(entry: dict | None, with_ci: bool = True) -> str:
    if not entry or entry.get("mean") is None:
        return "—"
    if with_ci and entry.get("ci_low") is not None:
        return f"{entry['mean']:.3f} [{entry['ci_low']:.3f}, {entry['ci_high']:.3f}]"
    return f"{entry['mean']:.3f}"


def _caption(section: dict) -> None:
    scope = section["scope"]
    st.caption(f":blue-background[{scope['label']}] {LABEL_HELP.get(scope['label'], '')}")
    st.caption(scope_caption(scope))
    if scope.get("note"):
        st.caption(scope["note"])


def arms_dataframe(arms: list[dict], with_ci: bool) -> pd.DataFrame:
    rows = []
    for a in arms:
        row = {"Arm": a["arm"], "Configuration": a["description"]}
        for key, label in METRIC_COLUMNS:
            row[label] = _fmt(a["metrics"].get(key), with_ci)
        lat = a.get("latency") or {}
        row["Retrieval latency p50 / p95"] = f"{fmt_ms(lat['total_p50_ms'])} / {fmt_ms(lat['total_p95_ms'])}" if lat else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def comparisons_dataframe(comparisons: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"Comparison": c["pair"], "Metric": c["metric"], "Mean first": f"{c['mean_x']:.3f}", "Mean second": f"{c['mean_y']:.3f}",
                          "Difference (first − second)": f"{c['diff']:+.3f}", "95% CI (per question)": f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]",
                          "CI excludes 0": "yes" if c["ci_excludes_zero"] else "no", "Wins / losses / ties": f"{c['wins']} / {c['losses']} / {c['ties']}",
                          "Questions / papers": f"{c['n']} / {c['n_papers']}"} for c in comparisons])


def _interval_chart(df: pd.DataFrame, category: str, mean: str, lo: str, hi: str, title: str, zero_line: bool = False):
    base = alt.Chart(df)
    bars = base.mark_rule().encode(y=alt.Y(f"{category}:N", sort=None, title=None), x=alt.X(f"{lo}:Q", title=title), x2=f"{hi}:Q")
    points = base.mark_point(filled=True, size=80).encode(y=alt.Y(f"{category}:N", sort=None), x=f"{mean}:Q", tooltip=[category, mean, lo, hi])
    layers = bars + points
    if zero_line:
        layers = layers + alt.Chart(pd.DataFrame({"zero": [0.0]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="zero:Q")
    return layers.properties(height=max(120, 46 * len(df)))


def _ppi_cell(p: dict | None) -> str:
    if not p:
        return "—"
    flag = "" if p["quotable"] else " (NOT QUOTABLE)"
    return f"{p['mean']:.3f} [{p['ci_low']:.3f}, {p['ci_high']:.3f}]{flag}"


def _official_test(section: dict) -> None:
    st.markdown("#### Final result on Qasper's official test set (run once)")
    _caption(section)
    st.markdown("##### Retrieval (answerable questions, the question's paper is given)")
    st.dataframe(pd.DataFrame([{"Arm": r["arm"], "Configuration": r["description"], "nDCG@10": _fmt(r["metrics"]["nDCG@10"]),
                                "Official Evidence-F1@10": _fmt(r["metrics"]["OfficialEvidenceF1@10"]), "Questions": r["n"]} for r in section["retrieval"]]),
                 hide_index=True, width="stretch")
    d = section["retrieval_difference"]["nDCG@10"]
    st.caption(f"R4 minus R0, nDCG@10: {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] (paired; R4 better on {d['wins']}, worse on {d['losses']}, tied on {d['ties']} questions).")
    df = pd.DataFrame([{"Arm": r["arm"], "mean": r["metrics"]["nDCG@10"]["mean"], "low": r["metrics"]["nDCG@10"]["ci_low"], "high": r["metrics"]["nDCG@10"]["ci_high"]}
                       for r in section["retrieval"]])
    st.altair_chart(_interval_chart(df, "Arm", "mean", "low", "high", "nDCG@10 with 95% interval"), width="stretch")
    st.markdown("##### Answers (every test question)")
    st.caption(f"Generator: {section['generator']}; judge: {section['judge']}. Answer-F1 and Evidence-F1 are Qasper's official metrics (0-100). "
               "Evidence-F1 scores the passages a long answer cites; the whole-paper arm cites no passages, so it has none.")
    rows = []
    for g in section["generation"]:
        rows.append({"Arm": g["arm"], "Configuration": g["description"], "Official Answer-F1": _fmt(g["official_answer_f1"]), "Official Evidence-F1": _fmt(g["official_evidence_f1"]),
                     "Judged correct (raw judge)": _fmt(g["judged_correct_raw"]), "Judged correct, PPI-corrected": _ppi_cell(g["judged_correct_ppi"]),
                     "Cost per correct answer, USD (short / short + long)": f"{_fmt(g['usd_per_correct_short'])} / {_fmt(g['usd_per_correct_all_modes'])}",
                     "Abstained on unanswerable / on answerable": f"{g['abstention']['recall_on_unanswerable']:.2f} / {g['abstention']['false_abstention_on_answerable']:.2f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    gd = section["generation_difference"]
    st.caption(f"Frozen RAG minus whole paper, official Answer-F1: {gd['mean']:+.2f} points [{gd['ci_low']:+.2f}, {gd['ci_high']:+.2f}] (paired; {gd['wins']} wins, "
               f"{gd['losses']} losses, {gd['ties']} ties). The whole paper scores higher; retrieval costs about a third as much per correct answer.")
    st.caption("PPI: the judge's correct share corrected with the owner's 200 human labels. Those labels are on DEV answers (no test answer was labelled), so the correction assumes the "
               "judge errs on test as it did on dev. A value with judge-human kappa below 0.6 is NOT QUOTABLE. "
               + ("" if section["claim_support_quotable"] else "Claim support is not shown: its judge-human kappa was about 0.06."))
    pb = section["published_baseline"]
    st.caption(f"For reference only (not compared by a test): the published LED-base baseline on the same test set scores Answer-F1 {pb['answer_f1']} and Evidence-F1 "
               f"{pb['evidence_f1']} (LED-large Evidence-F1 {pb['evidence_f1_led_large']}); {pb['source']}. Cost of this run: about {section['run_cost_usd']:.0f} USD. "
               f"{section['interval']}.")


def _retrieval_test(section: dict) -> None:
    st.markdown("#### Earlier retrieval result on the project's own TEST split (2026-11-22, older configuration)")
    st.caption("\"TEST split\" is a held-out slice of the Qasper dev set made by this project, not Qasper's official test set.")
    _caption(section)
    st.dataframe(arms_dataframe(section["arms"], with_ci=True), hide_index=True, width="stretch")
    st.caption("Mean per arm with a 95% per-question bootstrap interval (questions are resampled).")
    df = pd.DataFrame([{"Arm": a["arm"], "mean": a["metrics"]["nDCG@10"]["mean"], "low": a["metrics"]["nDCG@10"]["ci_low"], "high": a["metrics"]["nDCG@10"]["ci_high"]}
                       for a in section["arms"]])
    st.altair_chart(_interval_chart(df, "Arm", "mean", "low", "high", "nDCG@10 with 95% interval"), width="stretch")
    st.markdown("##### Pre-registered comparisons")
    method = section["comparison_method"]
    st.caption(f"Difference = first arm minus second arm; {method['interval']} ({method['resamples']} resamples, seed {method['seed']}); no correction for the "
               f"{method['comparisons']} comparisons. The comparisons were fixed before the test split was run.")
    st.dataframe(comparisons_dataframe(section["comparisons"]), hide_index=True, width="stretch")
    cdf = pd.DataFrame([{"Comparison": c["pair"], "mean": c["diff"], "low": c["ci_low"], "high": c["ci_high"]} for c in section["comparisons"]])
    st.altair_chart(_interval_chart(cdf, "Comparison", "mean", "low", "high", "Difference in nDCG@10 (first − second), 95% interval", zero_line=True), width="stretch")
    st.markdown("##### Retrieval latency (retrieval only, this machine's CPU)")
    lat_rows = []
    for a in section["arms"]:
        lat = a["latency"]
        lat_rows.append({"Arm": a["arm"], "Total p50": fmt_ms(lat["total_p50_ms"]), "Total p95": fmt_ms(lat["total_p95_ms"]),
                         "Rerank stage p50": fmt_ms(lat["rerank_p50_ms"]) if "rerank_p50_ms" in lat else "—",
                         "Rerank stage p95": fmt_ms(lat["rerank_p95_ms"]) if "rerank_p95_ms" in lat else "—", "Queries measured": lat.get("n_measured") or "—"})
    st.dataframe(pd.DataFrame(lat_rows), hide_index=True, width="stretch")


def _retrieval_dev(section: dict) -> None:
    st.markdown("#### Development ablation (all configurations tried)")
    _caption(section)
    st.dataframe(arms_dataframe(section["arms"], with_ci=False), hide_index=True, width="stretch")


def _setting_comparison(section: dict) -> None:
    st.markdown("#### One paper given vs all papers searched")
    _caption(section)
    rows = [{"Setting": e["setting"], "Arm": e["arm"], **{k: f"{v['mean']:.3f}" for k, v in e["metrics"].items()}} for e in section["entries"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("DocHit@5 is the share of questions for which a passage of the right paper was among the top 5 results (it is 1 by construction when the paper is given).")


def _arm_table(section: dict) -> pd.DataFrame:
    """One row per metric, one column per baseline."""
    return pd.DataFrame([{"Metric": row["metric"], **{arm: _fmt(row["arms"].get(arm)) for arm in section["arms"]}} for row in section["rows"]])


def _generation(section: dict, ragas: dict | None) -> None:
    st.markdown("#### Generation (exploratory)")
    _caption(section)
    st.caption(f"Generator: {section['generator']['model']}; judge: {section['judge']['model']} (uncalibrated). "
               "B0 = question only; B1 = the served retrieval (5 passages); B1k10 = 10 passages; B4 = the gold evidence passages. Intervals: 95% paper-clustered bootstrap.")
    st.dataframe(_arm_table(section), hide_index=True, width="stretch")
    st.markdown("##### RAGAS (faithfulness, answer relevancy, context precision and recall)")
    if not ragas:
        st.info("No complete RAGAS scoring run exists for this baseline run.")
    else:
        st.caption(scope_caption(ragas["scope"]))
        st.dataframe(_arm_table(ragas), hide_index=True, width="stretch")
        st.caption("UNCALIBRATED judge: these are the judge's scores, not a measurement of correctness.")


def _chunker(rows: list[dict]) -> None:
    st.markdown("#### Chunker findings")
    st.caption("Measurements of the chunking step, quoted from `docs/CLAIMS_LOG.md` (each row names its run folder and the code fingerprint).")
    st.dataframe(pd.DataFrame([{"Finding": r["metric"], "Value": r["value"], "Run folder": ", ".join(r["run_folders"]), "Fingerprint": r["code_fingerprint"][:12], "Scope": r["scope_note"]}
                               for r in rows]), hide_index=True, width="stretch")


def render_evaluation(res) -> None:
    arts = res.artifacts
    st.subheader("Evaluation")
    st.caption("This tab only displays saved results: it reads `app_data/results.json`, built from the run folders by `scripts/build_app_artifacts.py`. It never runs an evaluation.")
    for problem in arts.problems:
        st.warning(problem)
    results: dict[str, Any] | None = arts.results
    if not results:
        st.info("No evaluation results are available. Build them with `python scripts/build_app_artifacts.py`.")
    else:
        if results.get("official_test"):
            _official_test(results["official_test"])
        with st.expander("Development experiments (not the final claim)"):
            if results.get("retrieval_test"):
                _retrieval_test(results["retrieval_test"])
            if results.get("retrieval_dev"):
                _retrieval_dev(results["retrieval_dev"])
            if results.get("setting_comparison"):
                _setting_comparison(results["setting_comparison"])
            if results.get("generation"):
                _generation(results["generation"], results.get("ragas"))
            if results.get("chunker_findings"):
                _chunker(results["chunker_findings"])
    st.markdown("#### What the data does NOT show")
    for item in NOT_SHOWN:
        st.markdown(f"- {item}")
