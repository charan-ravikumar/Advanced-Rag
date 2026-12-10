"""Human calibration of the judge: make a sheet of 40 judged items, then compare the human labels with the judge.

    python eval/label_sheet.py make RUN_FOLDER            # writes eval/labels/<run>/sheet.csv (fill the human_label column) and key.json
    python eval/label_sheet.py score eval/labels/<run>    # agreement and Cohen's kappa

20 "correctness" items (B1 short answers against the references; labels: correct, partially_correct, incorrect) and 20 "support" items (one B1
long-answer claim against the sources it was given; labels: yes, no). Seeded. The judge's verdicts are kept in key.json, NOT in the sheet:
label without looking at it."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PER_KIND, SEED = 20, 0
LABELS = {"correctness": ("correct", "partially_correct", "incorrect"), "support": ("yes", "no")}
COLUMNS = ("item", "kind", "question", "references_or_sources", "answer_or_claim", "allowed_labels", "human_label")


def candidates(rows: Sequence[dict], references: dict[str, list[str]], baselines: Sequence[str] = ("B1",)) -> dict[str, list[tuple[dict, str]]]:
    correctness, support = [], []
    for r in sorted(rows, key=lambda r: (r["arm"], r["question_id"])):
        if r["baseline"] not in baselines or not r.get("judge"):
            continue
        if r["mode"] == "short" and r["answerable"]:
            correctness.append(({"question": r["question"], "references_or_sources": "\n".join(f"- {a}" for a in references[r["question_id"]]),
                                 "answer_or_claim": r["short_answer"], "question_id": r["question_id"], "arm": r["baseline"]}, r["judge"]["verdict"]))
        elif r["mode"] == "long":
            sources = "\n\n".join(f"[{s['label']}] {s['text']}" for s in r["used_sources"])
            for verdict in r["judge"]["claims"]:
                claim = r["claims"][verdict["claim"] - 1]
                support.append(({"question": r["question"], "references_or_sources": sources, "answer_or_claim": claim["text"], "question_id": r["question_id"], "arm": r["baseline"]},
                                "yes" if verdict["supported"] else "no"))
    return {"correctness": correctness, "support": support}


def make(rows: Sequence[dict], references: dict[str, list[str]], out: Path, *, per_kind: int = PER_KIND, seed: int = SEED) -> int:
    if (out / "sheet.csv").exists():
        raise SystemExit(f"REFUSED: {out / 'sheet.csv'} exists; it may hold labels.")
    rng, items = random.Random(seed), []
    for kind, pool in candidates(rows, references).items():
        items += [(kind, data, verdict) for data, verdict in rng.sample(pool, min(per_kind, len(pool)))]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sheet.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for i, (kind, data, _) in enumerate(items, 1):
            writer.writerow({"item": i, "kind": kind, "allowed_labels": " | ".join(LABELS[kind]), "human_label": "",
                             **{k: data[k] for k in ("question", "references_or_sources", "answer_or_claim")}})
    key = {str(i): {"kind": kind, "question_id": data["question_id"], "judge_label": verdict} for i, (kind, data, verdict) in enumerate(items, 1)}
    (out / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    return len(items)


def make_stratified(rows: Sequence[dict], references: dict[str, list[str]], out: Path, *, total: int = 200, baselines: Sequence[str] = ("B0", "B1", "B4", "B5"),
                    seed: int = SEED) -> int:
    """``total`` items spread as evenly as the pools allow over (arm, kind, judge verdict); the sheet is shuffled and hides arm and verdict.
    The arm and verdict stay in key.json. A stratum with fewer items than its share gives the rest to the others."""
    if (out / "sheet.csv").exists():
        raise SystemExit(f"REFUSED: {out / 'sheet.csv'} exists; it may hold labels.")
    rng, strata = random.Random(seed), {}
    for kind, pool in candidates(rows, references, baselines).items():
        for data, verdict in pool:
            strata.setdefault((data["arm"], kind, verdict), []).append((kind, data, verdict))
    for pool in strata.values():
        rng.shuffle(pool)
    items: list[tuple[str, dict, str]] = []
    while len(items) < total and any(strata.values()):
        for key in sorted(strata):  # one item per stratum per round: equal shares, small strata run dry first
            if strata[key] and len(items) < total:
                items.append(strata[key].pop())
    rng.shuffle(items)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sheet.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for i, (kind, data, _) in enumerate(items, 1):
            writer.writerow({"item": i, "kind": kind, "allowed_labels": " | ".join(LABELS[kind]), "human_label": "",
                             **{k: data[k] for k in ("question", "references_or_sources", "answer_or_claim")}})
    key = {str(i): {"kind": kind, "question_id": data["question_id"], "arm": data["arm"], "judge_label": verdict} for i, (kind, data, verdict) in enumerate(items, 1)}
    (out / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    return len(items)


def kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Cohen's kappa; None without items or when chance agreement is 1 (both raters used one identical label throughout)."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[label] * second[label] for label in first) / (n * n)
    return None if expected == 1.0 else (observed - expected) / (1.0 - expected)


def score(folder: Path) -> dict:
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    with open(folder / "sheet.csv", encoding="utf-8-sig", newline="") as f:
        labels = {row["item"]: row["human_label"].strip().lower() for row in csv.DictReader(f)}
    out: dict = {}
    for kind, allowed in LABELS.items():
        ids = [i for i, k in key.items() if k["kind"] == kind]
        bad = [i for i in ids if labels.get(i) and labels[i] not in allowed]
        if bad:
            raise SystemExit(f"REFUSED: items {bad} have a label outside {allowed}")
        pairs = [(labels[i], key[i]["judge_label"]) for i in ids if labels.get(i)]
        out[kind] = {"items": len(ids), "labelled": len(pairs), "agreement": None if not pairs else sum(a == b for a, b in pairs) / len(pairs),
                     "cohen_kappa": kappa(pairs), "confusion_human_vs_judge": {f"{a} / {b}": n for (a, b), n in sorted(Counter(pairs).items())}}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["make", "score"])
    parser.add_argument("folder")
    parser.add_argument("--stratified", type=int, metavar="N", help="make: N items stratified by arm and verdict over B0, B1, B4, B5")
    parser.add_argument("--golden", default=str(ROOT / "eval" / "datasets" / "qasper_dev" / "golden_set_v2.json"))
    args = parser.parse_args(argv)
    if args.action == "score":
        print(json.dumps(score(Path(args.folder)), indent=2))
        return 0
    from eval.gen_arms import usable_references
    from eval.run_baseline_eval import load_run

    run = Path(args.folder)
    _, rows, _ = load_run(run)
    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))["questions"]
    references = {q["id"]: [str(r["answer"]) for r in usable_references(q.get("references") or [])] for q in golden}
    out = ROOT / "eval" / "labels" / run.name
    n = make_stratified(rows, references, out, total=args.stratified) if args.stratified else make(rows, references, out)
    print(f"wrote {n} items to {out / 'sheet.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
