"""Report of the single final evaluation (eval/PREREGISTRATION_final.md section 7; eval/PREREGISTRATION_final_test_deviations.md).

    python -m scripts.final_report report [--retrieval FOLDER] [--generation FOLDER]    # reads the PRIVATE run folders, writes runs/final/<UTC>_report/ (numbers only)
    python -m scripts.final_report claims REPORT_FOLDER                                 # append the rows to docs/CLAIMS_LOG.md, labelled OFFICIAL TEST

What it reports (never anything but aggregates; no test text leaves the private folder):
* retrieval:  nDCG@10 and Qasper's official Evidence-F1@10 for R0 and the frozen arm R4, 95% bootstrap over QUESTIONS (and, as a sensitivity column, over papers),
  and the paired difference R4 - R0.
* generation: official Answer-F1 (short answers, every question) and official Evidence-F1 (long answers, every question) for frozen RAG (B1) and B5 with 95% bootstrap
  intervals over questions (paper-clustered alongside), the paired difference B1 - B5 with win/loss/tie counts, the judged-correct share, abstention.
* PPI-corrected judge metrics: the rectifier of ``eval/ppi.py`` from the 200 DEV human labels, applied to the test judge scores (Deviation (i): transferred, because
  no test item is human-labelled); a metric whose dev kappa is below 0.6 is flagged NOT QUOTABLE.
* cost per correct answer: (generator + judge cost of the short-answer rows) / (answerable questions judged correct), with a bootstrap interval, and the same
  with the PPI-corrected number of correct answers.
* the published LED baseline of the Qasper paper, for reference only."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.final_test import PRIVATE_DIR, load_private  # noqa: E402

PRIVATE_RUNS, PUBLIC_RUNS = PRIVATE_DIR / "runs", ROOT / "runs" / "final"
RESAMPLES, SEED = 5000, 0
DEV_LABELS = ROOT / "eval" / "labels" / "20261209T211053Z_e6dac544_dev_baseline"
CLAIMS_LOG = ROOT / "docs" / "CLAIMS_LOG.md"
LED = {"source": "Dasigi et al., 2021, 'A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers' (arXiv 2105.03011), Tables 2 and 3",
       "answer_f1_test": {"LED-base, full text with evidence scaffold": 33.63, "human lower bound": 60.92},
       "answer_f1_dev": {"LED-base, full text with evidence scaffold": 28.01},
       "evidence_f1_test": {"LED-base": 29.85, "LED-large": 39.37, "TF-IDF": 9.20, "human lower bound": 71.62},
       "note": "published on the official test set with the authors' own pipeline (a fine-tuned model reading the full paper); quoted for reference, not compared by a test"}


# ---- bootstrap -------------------------------------------------------------------------------------------------------------------

def _resample(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, len(groups), size=len(groups))


def interval(values: list[float], units: list[str], *, by: str = "question", paper_of: dict[str, str] | None = None) -> dict:
    """Mean with a 95% percentile bootstrap. ``units`` are question ids; ``by="paper"`` resamples papers (clusters) instead of questions."""
    v = np.asarray(values, dtype=float)
    if not len(v):
        return {"value": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(SEED)
    if by == "question":
        idx = rng.integers(0, len(v), size=(RESAMPLES, len(v)))
        means = v[idx].mean(axis=1)
    else:
        papers = sorted({paper_of[u] for u in units})
        members = [np.array([i for i, u in enumerate(units) if paper_of[u] == p]) for p in papers]
        sums = np.array([v[m].sum() for m in members])
        counts = np.array([len(m) for m in members])
        pick = rng.integers(0, len(papers), size=(RESAMPLES, len(papers)))
        means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return {"value": float(v.mean()), "ci_low": float(np.percentile(means, 2.5)), "ci_high": float(np.percentile(means, 97.5)), "n": len(v)}


def both(values: list[float], units: list[str], paper_of: dict[str, str]) -> dict:
    return {"per_question": interval(values, units), "paper_clustered": interval(values, units, by="paper", paper_of=paper_of)}


def paired(a: dict[str, float], b: dict[str, float], paper_of: dict[str, str]) -> dict:
    ids = sorted(set(a) & set(b))
    diff = [a[i] - b[i] for i in ids]
    return {"difference": both(diff, ids, paper_of), "wins": sum(d > 0 for d in diff), "losses": sum(d < 0 for d in diff), "ties": sum(d == 0 for d in diff)}


def ratio_interval(pairs: list[tuple[float, float]]) -> dict:
    """sum(cost) / sum(correct) with a bootstrap over questions."""
    a = np.asarray(pairs, dtype=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(a), size=(RESAMPLES, len(a)))
    num, den = a[idx, 0].sum(axis=1), a[idx, 1].sum(axis=1)
    ok = den > 0
    r = num[ok] / den[ok]
    return {"value": float(a[:, 0].sum() / a[:, 1].sum()) if a[:, 1].sum() else None, "ci_low": float(np.percentile(r, 2.5)), "ci_high": float(np.percentile(r, 97.5)), "n": len(a)}


# ---- run folders -----------------------------------------------------------------------------------------------------------------

def newest(kind: str, root: Path = PRIVATE_RUNS) -> Path:
    folders = sorted(p for p in root.glob(f"*_test_{kind}") if (p / "config.json").exists())
    if kind == "generation":
        folders = [p for p in folders if json.loads((p / "config.json").read_text(encoding="utf-8")).get("complete")]
    if not folders:
        raise SystemExit(f"REFUSED: no complete {kind} run in {root}")
    return folders[-1]


def load(folder: Path) -> tuple[dict, list[dict], dict]:
    from eval.run_retrieval_eval import verify_checksums

    if not verify_checksums(folder):
        raise SystemExit(f"REFUSED: checksums of {folder} do not match")
    rows = [json.loads(line) for line in (folder / "per_question.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads((folder / "config.json").read_text(encoding="utf-8")), rows, json.loads((folder / "summary.json").read_text(encoding="utf-8"))


def by_question(rows: list[dict], metric: str) -> dict[str, float]:
    return {r["question_id"]: r["metrics"][metric] for r in rows if r["metrics"].get(metric) is not None}


# ---- sections --------------------------------------------------------------------------------------------------------------------

def retrieval_section(rows: list[dict], paper_of: dict[str, str]) -> dict:
    out: dict = {"arms": {}}
    for arm in ("R0", "R4"):
        mine = [r for r in rows if r["arm"] == arm]
        out["arms"][arm] = {m: both(list(by_question(mine, m).values()), list(by_question(mine, m)), paper_of) | {"n_questions": len(by_question(mine, m))}
                            for m in ("nDCG@10", "OfficialEvidenceF1@10")}
    out["paired_R4_minus_R0"] = {m: paired(by_question([r for r in rows if r["arm"] == "R4"], m), by_question([r for r in rows if r["arm"] == "R0"], m), paper_of)
                                 for m in ("nDCG@10", "OfficialEvidenceF1@10")}
    return out


def generation_section(rows: list[dict], paper_of: dict[str, str]) -> dict:
    out: dict = {"arms": {}}
    arm_rows = {(b, m): [r for r in rows if r["baseline"] == b and r["mode"] == m] for b in ("B1", "B5") for m in ("short", "long")}
    for b in ("B1", "B5"):
        short, long_ = arm_rows[(b, "short")], arm_rows[(b, "long")]
        af1, ef1 = by_question(short, "OfficialAnswerF1"), by_question(long_, "OfficialEvidenceF1")
        scored = [r for r in short if r["answerable"] and not r.get("disputed")]
        correct = [float(r["metrics"].get("JudgeCorrect_all") or 0.0) for r in scored]
        abst = [r for r in short if not r.get("disputed")]
        out["arms"][b] = {
            "official_answer_f1_all_questions": both(list(af1.values()), list(af1), paper_of),
            "official_evidence_f1_long_all_questions": both(list(ef1.values()), list(ef1), paper_of) if ef1 and b != "B5" else None,
            "judged_correct_over_answerable_raw_judge": both(correct, [r["question_id"] for r in scored], paper_of),
            "abstention": {"recall_on_unanswerable": float(np.mean([bool(r["abstained"]) for r in abst if not r["answerable"]])) if any(not r["answerable"] for r in abst) else None,
                           "false_abstention_on_answerable": float(np.mean([bool(r["abstained"]) for r in abst if r["answerable"]])) if any(r["answerable"] for r in abst) else None},
            "questions": {"all": len(short), "answerable_judged": len(scored), "disputed": sum(bool(r.get("disputed")) for r in short)},
        }
    out["paired_B1_minus_B5_official_answer_f1"] = paired(by_question(arm_rows[("B1", "short")], "OfficialAnswerF1"), by_question(arm_rows[("B5", "short")], "OfficialAnswerF1"), paper_of)
    return out


def cost_section(rows: list[dict], ppi: dict) -> dict:
    out: dict = {}
    for b in ("B1", "B5"):
        for scope, modes in (("short_answers", ("short",)), ("all_modes", ("short", "long"))):
            mine = [r for r in rows if r["baseline"] == b and r["mode"] in modes]
            per_q: dict[str, list[float]] = {}
            for r in mine:
                cost = (r.get("cost_usd") or 0.0) + ((r.get("judge") or {}).get("cost_usd") or 0.0)
                per_q.setdefault(r["question_id"], [0.0, 0.0])[0] += cost
            for r in rows:
                if r["baseline"] == b and r["mode"] == "short" and r["answerable"] and not r.get("disputed"):
                    per_q.setdefault(r["question_id"], [0.0, 0.0])[1] = float(r["metrics"].get("JudgeCorrect_all") or 0.0)
            pairs = [(c, k) for c, k in per_q.values()]
            cell = {"usd_per_judged_correct_answer": ratio_interval(pairs), "total_cost_usd": sum(c for c, _ in pairs), "judged_correct": sum(k for _, k in pairs)}
            est = (ppi["arms"].get(b) or {}).get("correctness")
            if est:
                correct_ppi = est["estimate"] * est["n_judged"]  # the corrected share of the judged (answered) answers, times how many there were
                cell["usd_per_correct_answer_ppi_corrected"] = {"value": cell["total_cost_usd"] / correct_ppi if correct_ppi else None, "quotable": est["quotable"],
                                                                 "note": "correct share is of judged (answered) answers; abstentions count as not correct"}
            out[f"{b}_{scope}"] = cell
    return out


def ppi_section(rows: list[dict], golden: list[dict]) -> dict:
    from eval import ppi
    from eval.gen_arms import usable_references

    references = {q["id"]: [str(r["answer"]) for r in usable_references(q.get("references") or [])] for q in golden}
    key = json.loads((DEV_LABELS / "key.json").read_text(encoding="utf-8"))
    with open(DEV_LABELS / "qasper_sheet_labeled.csv", encoding="utf-8-sig", newline="") as f:
        human = {row["item"]: row["human_label"].strip().lower() for row in csv.DictReader(f)}
    scored = [r for r in rows if not r.get("disputed")]
    result = ppi.analyse(scored, references, key, human, baselines=("B1", "B5"))
    result["transfer_note"] = ("rectifier estimated on the 200 DEV human labels and applied to the TEST judge scores (Deviation (i)): it assumes the judge errs on test as on dev; "
                               "a metric below kappa 0.6 is NOT QUOTABLE")
    return result


# ---- report and claims -----------------------------------------------------------------------------------------------------------

def build_report(retrieval_dir: Path, generation_dir: Path) -> dict:
    data = load_private()
    golden = data["golden"]["questions"]
    paper_of = {q["id"]: q["paper_id"] for q in golden}
    r_config, r_rows, _ = load(retrieval_dir)
    g_config, g_rows, g_summary = load(generation_dir)
    ppi_result = ppi_section(g_rows, golden)
    return {"label": "OFFICIAL TEST (opened once)", "created_utc": datetime.now(timezone.utc).isoformat(),
            "runs": {"retrieval": retrieval_dir.name, "generation": generation_dir.name},
            "code_fingerprints": {"retrieval": r_config["code_fingerprint"], "generation": g_config["code_fingerprint"]},
            "questions": g_config["questions"], "retrieval": retrieval_section(r_rows, paper_of), "generation": generation_section(g_rows, paper_of),
            "ppi_judge_metrics": ppi_result, "cost_per_correct_answer": cost_section(g_rows, ppi_result), "run_cost_usd": g_summary["cost_usd"],
            "published_baseline_led": LED, "interval": f"95% percentile bootstrap, {RESAMPLES} resamples, seed {SEED}; per_question resamples questions, paper_clustered resamples papers"}


def _f(x: dict | None, scale: float = 1.0, digits: int = 3) -> str:
    return "n/a" if not x or x.get("value") is None else f"{x['value'] * scale:.{digits}f} [{x['ci_low'] * scale:.{digits}f}, {x['ci_high'] * scale:.{digits}f}]"


def claims_rows(name: str, report: dict) -> list[str]:
    folder = f"`runs/final/{name}`"
    fp = report["code_fingerprints"]["generation"]
    scope = ("OFFICIAL TEST (Qasper official test file, opened once on 2026-12-10 through eval/heldout.py; frozen arms R0 and R4 of eval/final_freeze.json; "
             f"{report['questions']['n']} questions of {report['questions']['papers']} papers incl. {report['questions']['disputed']} disputed; "
             "intervals: 95% bootstrap over questions; the frozen code fingerprint is in eval/heldout_freeze.json)")
    rows: list[tuple[str, str]] = []
    for arm, tag in (("R0", "R0 (MiniLM, raw chunks)"), ("R4", "frozen R4 (Arctic headers, HyDE)")):
        for m, label in (("nDCG@10", "nDCG@10"), ("OfficialEvidenceF1@10", "official Evidence-F1@10")):
            c = report["retrieval"]["arms"][arm][m]
            rows.append((f"OFFICIAL TEST retrieval {tag}: {label}", f"{_f(c['per_question'])} over {c['n_questions']} answerable questions"))
    for b, tag in (("B1", "frozen RAG"), ("B5", "B5 whole paper")):
        a = report["generation"]["arms"][b]
        rows.append((f"OFFICIAL TEST {tag}: official Answer-F1 (short answers, all questions)", f"{_f(a['official_answer_f1_all_questions']['per_question'], 100, 2)}"))
        if a["official_evidence_f1_long_all_questions"]:
            rows.append((f"OFFICIAL TEST {tag}: official Evidence-F1 (long answers, cited passages, all questions)", f"{_f(a['official_evidence_f1_long_all_questions']['per_question'], 100, 2)}"))
        est = (report["ppi_judge_metrics"]["arms"].get(b) or {}).get("correctness")
        if est:
            flag = "" if est["quotable"] else "NOT QUOTABLE: "
            rows.append((f"{flag}OFFICIAL TEST {tag}: judged correct, PPI-corrected (transferred dev rectifier)",
                         f"judge {est['judge_mean']:.3f}, PPI {est['estimate']:.3f} [{est['ci_low']:.3f}, {est['ci_high']:.3f}]; kappa binary {est['kappa_binary']:.2f}, pooled {est['pooled_kappa_binary']:.2f}"))
        for scope_key in ("short_answers", "all_modes"):
            c = report["cost_per_correct_answer"][f"{b}_{scope_key}"]["usd_per_judged_correct_answer"]
            rows.append((f"OFFICIAL TEST {tag}: cost per judged-correct answer ({scope_key.replace('_', ' ')})", f"{_f(c, 1, 4)} USD"))
    d = report["generation"]["paired_B1_minus_B5_official_answer_f1"]
    rows.append(("OFFICIAL TEST frozen RAG minus B5: official Answer-F1 difference (paired)",
                 f"{_f(d['difference']['per_question'], 100, 2)} points; wins {d['wins']}, losses {d['losses']}, ties {d['ties']}"))
    led = report["published_baseline_led"]
    rows.append(("Published LED-base reference (Dasigi et al. 2021), official test", f"Answer-F1 {led['answer_f1_test']['LED-base, full text with evidence scaffold']}, Evidence-F1 {led['evidence_f1_test']['LED-base']} (LED-large Evidence-F1 {led['evidence_f1_test']['LED-large']})"))
    rows.append(("Published human performance reference (Dasigi et al. 2021, a second annotator scored against the others: a lower bound), official test",
                 f"Answer-F1 {led['answer_f1_test']['human lower bound']}, Evidence-F1 {led['evidence_f1_test']['human lower bound']}"))
    return [f"| {m} | {v} | {folder} | `{fp}` | {scope} |" for m, v in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("report")
    r.add_argument("--retrieval")
    r.add_argument("--generation")
    c = sub.add_parser("claims")
    c.add_argument("folder")
    args = ap.parse_args(argv)
    if args.command == "report":
        report = build_report(Path(args.retrieval) if args.retrieval else newest("paper"), Path(args.generation) if args.generation else newest("generation"))
        out = PUBLIC_RUNS / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_report"
        out.mkdir(parents=True)
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2)[:6000])
        print(f"wrote {out}")
        return 0
    folder = Path(args.folder)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    rows = claims_rows(folder.name, report)
    text = CLAIMS_LOG.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    rows = [row for row in rows if folder.name not in text or row.split("|")[1] not in text]
    CLAIMS_LOG.write_bytes((text.rstrip("\r\n") + newline + newline.join(rows) + newline).encode("utf-8"))
    print(f"appended {len(rows)} rows to {CLAIMS_LOG.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
