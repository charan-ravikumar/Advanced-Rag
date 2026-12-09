"""Build the development question set over ALL 281 papers of the official Qasper v0.3 dev file (2026-12-09).

    python scripts/build_golden_v3.py [--out-dir eval/datasets/qasper_dev]

Input (read-only): .cache/qasper/qasper-dev-v0.3.json, from the public train+dev archive (never the official test set).
Outputs, NEW files (the 200-paper ``corpus.json``, ``golden_set*.json`` and ``split.json`` are not touched):

* ``corpus_dev281.json``  every paper (title, abstract, full_text, figures_and_tables); questions stripped.
* ``golden_set_v3.json``  every question (see ``eval.gold_spans.question_record``), each with the flags
  ``answerable``, ``unanswerable``, ``needs_float`` and ``multi_paragraph``; counts per flag at the top.

Nothing is sampled and nothing is dropped: unanswerable questions, questions whose annotators disagree on answerability
(``answerability == "disputed"``) and questions whose evidence is a table/figure caption are all kept. Evidence that is
neither a body paragraph nor a caption (for example a section heading) is kept as ``not_found`` and counted.

Split: ALL papers are dev (``eval.split``). The 124 papers of the old 60% "test" slice, spent in the single run recorded
in ``eval/test_ledger.jsonl``, are folded into dev; ``eval/test_freeze.json`` and the ledger are history and stay unchanged.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from eval.gold_spans import question_record  # noqa: E402
from rag.ingestion import file_sha256  # noqa: E402

RAW = ROOT / ".cache" / "qasper" / "qasper-dev-v0.3.json"
DATASET_DIR = ROOT / "eval" / "datasets" / "qasper_dev"
FLAGS = ("answerable", "unanswerable", "needs_float", "multi_paragraph")


def build(raw: dict) -> tuple[dict, dict]:
    corpus = {
        pid: {k: p.get(k, [] if k in ("full_text", "figures_and_tables") else "") for k in ("title", "abstract", "full_text", "figures_and_tables")}
        for pid, p in sorted(raw.items())
    }
    questions: list[dict] = []
    for pid in sorted(raw):
        for qa in raw[pid].get("qas", []):
            rec = question_record(pid, raw[pid], qa)
            if rec is not None:
                questions.append(rec)
    questions.sort(key=lambda q: q["id"])
    assert len({q["id"] for q in questions}) == len(questions), "duplicate question ids"

    n_raw = sum(len(p.get("qas", [])) for p in raw.values())
    counts = {f: sum(q[f] for q in questions) for f in FLAGS}
    counts["answerability_disputed"] = sum(q["answerability"] == "disputed" for q in questions)
    counts["without_any_gold_evidence"] = sum(q["answerable"] and not q["gold_evidence"] for q in questions)
    golden = {
        "dataset": "qasper-v0.3",
        "split": "dev: ALL 281 papers of the official dev file (the old dev/test slices of split.json are folded together; "
                 "recorded 2026-12-09, eval/test_freeze.json and eval/test_ledger.jsonl unchanged)",
        "version": 3,
        "inputs": {"raw_dev_sha256": file_sha256(RAW)},
        "n_papers": len(corpus),
        "n_questions": len(questions),
        "n_questions_in_raw_file": n_raw,
        "counts_per_flag": counts,
        "flag_definitions": {
            "answerable": "every annotator gave an answer",
            "unanswerable": "every annotator marked the question unanswerable",
            "needs_float": "an answering annotator's evidence is a FLOAT SELECTED table/figure caption",
            "multi_paragraph": "an answering annotator's evidence has 2 or more distinct items (paragraphs or captions)",
            "answerability_disputed": "annotators disagree on answerability: neither answerable nor unanswerable",
        },
        "answerability": dict(Counter(q["answerability"] for q in questions)),
        "evidence_location": dict(Counter(c for q in questions for c in q["evidence_location"])),
        "float_evidence_location": dict(Counter(
            c for q in questions for e, c in zip(q["gold_evidence"], q["evidence_location"]) if e.startswith("FLOAT SELECTED")
        )),
        "questions": questions,
    }
    return corpus, golden


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(DATASET_DIR))
    args = ap.parse_args()
    out = Path(args.out_dir)
    corpus, golden = build(json.loads(RAW.read_text(encoding="utf-8")))
    (out / "corpus_dev281.json").write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    golden["inputs"]["corpus_sha256"] = file_sha256(out / "corpus_dev281.json")
    (out / "golden_set_v3.json").write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: golden[k] for k in ("n_papers", "n_questions", "counts_per_flag", "answerability",
                                              "evidence_location", "float_evidence_location")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
