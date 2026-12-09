"""Qasper's OFFICIAL Answer-F1 and Evidence-F1 (max over references), for any generation or retrieval run folder.

    python -m eval.official_metrics --run runs/eval/<retrieval run> [--ks 1 3 5 10]
    python -m eval.official_metrics --run runs/gen/<generation run>

``normalize_answer``, ``token_f1_score``, ``paragraph_f1_score``, the reference construction and ``evaluate`` are a line-for-line
port of ``qasper_evaluator.py`` (public source: github.com/allenai/qasper-led-baseline, ``scripts/evaluator.py``; Apache-2.0). Where
this module differs from that script it is in the ADAPTERS only (how a run's rows become ``predicted_answer`` / ``predicted_evidence``):

* ``eval.answer_metrics`` (the repository's own "official-style" Answer-F1) is NOT this metric: it also widens the punctuation set,
  drops unanswerable references and annotators without evidence, and ignores tables. Numbers from the two must not be mixed.
* A reference's evidence is the raw annotation strings (a body paragraph, or ``FLOAT SELECTED: <caption>``); a section heading chosen as
  evidence can never be matched and counts against recall, as officially. ``text_evidence_only`` drops the FLOAT strings from the
  REFERENCES (the official ``--text_evidence_only`` flag); predictions are never filtered.
* An abstention is the prediction ``"Unanswerable"`` with no evidence (the official convention); an unanswerable question with an empty
  predicted evidence list scores Evidence-F1 1.0 whatever the answer says (``paragraph_f1_score``), so that mean is only
  meaningful over a run whose questions are all answerable (retrieval runs) or read together with Answer-F1.
* Retrieval: the top-k chunks are mapped to the source paragraphs their offsets overlap (>= 1 character); a caption paragraph is
  written ``FLOAT SELECTED: <caption>`` so it can match a gold caption. No answer is predicted, so only Evidence-F1 is reported.
* Generation: SHORT answers carry no evidence (Evidence-F1 is None for them); a LONG answer's evidence is the paragraphs of the
  passages it CITES (``citations``), located in the paper by their text. Predicted answer: the answer with ``[S1]`` markers removed.

Pure: no network, no model, no store. The references come from the raw Qasper dev file (``.cache/qasper/qasper-dev-v0.3.json``); the
official test set is never read here.
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
RAW_DEV = ROOT / ".cache" / "qasper" / "qasper-dev-v0.3.json"
DATASET_DIR = ROOT / "eval" / "datasets" / "qasper_dev"
FLOAT_PREFIX = "FLOAT SELECTED:"
FLOAT_SECTION_TITLE = "Figures and tables"  # rag.chunk_adapter.FLOAT_SECTION_TITLE (kept literal so this module stays import-light)
UNANSWERABLE_ANSWER = "Unanswerable"
ANSWER_TYPES = ("extractive", "abstractive", "boolean", "none")
KS = (1, 5, 10)  # the same depths as rag.eval_metrics.KS

# ---- the official functions (verbatim logic) --------------------------------------------------------------------------


def normalize_answer(s: str) -> str:
    """SQuAD v1.1: lowercase, remove (ASCII) punctuation, remove the articles a/an/the, collapse whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def token_f1_score(prediction: str, ground_truth: str):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def paragraph_f1_score(prediction: Sequence[str], ground_truth: Sequence[str]) -> float:
    if not ground_truth and not prediction:
        # The question is unanswerable and the prediction is empty.
        return 1.0
    num_same = len(set(ground_truth).intersection(set(prediction)))
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction)
    recall = num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def references_of(qa_info: dict, text_evidence_only: bool = False) -> list[dict]:
    """The official references of one question: ``{"answer", "evidence", "type"}`` per annotation."""
    references = []
    for annotation_info in qa_info["answers"]:
        answer_info = annotation_info["answer"]
        if answer_info["unanswerable"]:
            references.append({"answer": "Unanswerable", "evidence": [], "type": "none"})
        else:
            if answer_info["extractive_spans"]:
                answer = ", ".join(answer_info["extractive_spans"])
                answer_type = "extractive"
            elif answer_info["free_form_answer"]:
                answer = answer_info["free_form_answer"]
                answer_type = "abstractive"
            elif answer_info["yes_no"]:
                answer = "Yes"
                answer_type = "boolean"
            elif answer_info["yes_no"] is not None:
                answer = "No"
                answer_type = "boolean"
            else:
                raise RuntimeError(f"Annotation {answer_info.get('annotation_id')} does not contain an answer")
            if text_evidence_only:
                evidence = [text for text in answer_info["evidence"] if "FLOAT SELECTED" not in text]
            else:
                evidence = answer_info["evidence"]
            references.append({"answer": answer, "evidence": evidence, "type": answer_type})
    return references


def get_answers_and_evidence(data: dict, text_evidence_only: bool = False) -> dict[str, list[dict]]:
    """``{question_id: references}`` over a whole Qasper file (the official layout, keyed by the bare ``question_id``)."""
    return {qa["question_id"]: references_of(qa, text_evidence_only) for paper in data.values() for qa in paper["qas"]}


def evaluate(gold: dict, predicted: dict) -> dict:
    """The official ``evaluate``: ``predicted[qid] = {"answer": str, "evidence": [str]}``; a missing prediction scores 0 on both."""
    max_answer_f1s: list[float] = []
    max_evidence_f1s: list[float] = []
    by_type: dict[str, list[float]] = {t: [] for t in ANSWER_TYPES}
    num_missing_predictions = 0
    for question_id, references in gold.items():
        if question_id not in predicted:
            num_missing_predictions += 1
            max_answer_f1s.append(0.0)
            max_evidence_f1s.append(0.0)
            continue
        answer_f1s_and_types = [(token_f1_score(predicted[question_id]["answer"], reference["answer"]), reference["type"]) for reference in references]
        max_answer_f1, answer_type = sorted(answer_f1s_and_types, key=lambda x: x[0], reverse=True)[0]
        max_answer_f1s.append(max_answer_f1)
        by_type[answer_type].append(max_answer_f1)
        evidence_f1s = [paragraph_f1_score(predicted[question_id]["evidence"], reference["evidence"]) for reference in references]
        max_evidence_f1s.append(max(evidence_f1s))

    def mean(x):
        return sum(x) / len(x) if x else 0.0

    return {"Answer F1": mean(max_answer_f1s), "Answer F1 by type": {k: mean(v) for k, v in by_type.items()},
            "Evidence F1": mean(max_evidence_f1s), "Missing predictions": num_missing_predictions}


# ---- one question ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OfficialScore:
    answer_f1: float | None  # None when no answer was predicted (retrieval)
    answer_type: str | None  # the type of the best-matching reference (the first of a tie)
    evidence_f1: float | None  # None when no evidence was predicted (short answers)


def score_question(references: Sequence[dict], answer: str | None = None, evidence: Sequence[str] | None = None) -> OfficialScore:
    """Max over references of each metric, exactly as ``evaluate``; either side may be skipped with ``None``."""
    a_f1 = a_type = e_f1 = None
    if answer is not None:
        scored = [(token_f1_score(answer, r["answer"]), r["type"]) for r in references]
        a_f1, a_type = sorted(scored, key=lambda x: x[0], reverse=True)[0]
        a_f1 = float(a_f1)
    if evidence is not None:
        e_f1 = max(paragraph_f1_score(list(dict.fromkeys(evidence)), r["evidence"]) for r in references)
    return OfficialScore(a_f1, a_type, e_f1)


def load_references(raw_path: Path | str = RAW_DEV, text_evidence_only: bool = False) -> dict[str, list[dict]]:
    """``{"<paper_id>:<question_id>": references}`` (the id format of the golden sets) from the raw Qasper DEV file."""
    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    return {f"{pid}:{qa['question_id']}": references_of(qa, text_evidence_only) for pid, paper in raw.items() for qa in paper["qas"]}


# ---- adapters: chunks and passages -> predicted evidence strings -------------------------------------------------------------


def paragraph_string(paragraph) -> str:
    """The evidence string of a paragraph: its text, or ``FLOAT SELECTED: <caption>`` for a caption paragraph."""
    return f"{FLOAT_PREFIX} {paragraph.text}" if paragraph.section == FLOAT_SECTION_TITLE else paragraph.text


def chunk_evidence(chunks: Iterable, paragraphs: Sequence) -> list[str]:
    """Evidence strings (unique, first-seen order) of the paragraphs the chunks overlap. ``chunks`` need ``section``, ``char_start``, ``char_end``."""
    from rag.eval_metrics import paragraphs_of_chunk

    out: dict[str, None] = {}
    for c in chunks:
        for p in paragraphs_of_chunk(c, paragraphs):
            out.setdefault(paragraph_string(p), None)
    return list(out)


def source_paragraphs(source: dict, paragraphs: Sequence) -> list:
    """The paragraphs a passage sent to the generator covers, found by its text. An oracle passage (``oracle:<paper>:<section>:<paragraph>``) is its
    paragraph; any other passage is located in the sections that carry its title (whitespace-normalised search)."""
    from rag.chunk_adapter import locate
    from rag.eval_metrics import overlap_chars

    cid = str(source.get("chunk_id", ""))
    if cid.startswith("oracle:"):
        _, _, si, pi = cid.rsplit(":", 3)
        return [p for p in paragraphs if p.section_idx == int(si) and p.para_idx == int(pi)]
    text = source.get("text") or ""
    found: list = []
    for si in sorted({p.section_idx for p in paragraphs if p.section == source.get("section")}):
        in_section = [p for p in paragraphs if p.section_idx == si]
        region = "\n\n".join(p.text for p in in_section)
        s, e, conf = locate(text, region)
        if conf != "not_found":
            found += [p for p in in_section if overlap_chars(s, e, p.char_start, p.char_end) >= 1]
            break
    return found


def cited_evidence(row: dict, paragraphs: Sequence) -> list[str]:
    """Evidence strings of a LONG answer: the paragraphs of the sources whose label the answer cites."""
    cited = set(row.get("citations") or [])
    out: dict[str, None] = {}
    for src in row.get("used_sources") or []:
        if src.get("label") in cited:
            for p in source_paragraphs(src, paragraphs):
                out.setdefault(paragraph_string(p), None)
    return list(out)


_MARKER = re.compile(r"[\[【［]\s*S\d+(?:\s*,\s*S\d+)*\s*[\]】］]", re.IGNORECASE)


def predicted_answer(row: dict) -> str:
    """The prediction text of a generation row: ``"Unanswerable"`` for an abstention, else the answer without ``[S1]`` markers."""
    if row.get("abstained"):
        return UNANSWERABLE_ANSWER
    text = row.get("short_answer") if row.get("mode") == "short" else row.get("answer")
    return _MARKER.sub(" ", text or "").strip()


# ---- the runners' hooks ------------------------------------------------------------------------------------------------------


def evidence_f1_at_ks(hits: Sequence, paragraphs: Sequence, references: Sequence[dict], ks: Sequence[int]) -> dict[int, float]:
    """Official Evidence-F1 of the top-k hits for each k (``references`` from ``references_of``)."""
    return {k: score_question(references, evidence=chunk_evidence(hits[:k], paragraphs)).evidence_f1 for k in ks}


def annotate_generation_rows(rows: Sequence[dict], refs: dict, refs_text: dict, paragraphs_for: Callable[[str], Sequence]) -> None:
    """Add ``OfficialAnswerF1``, ``OfficialEvidenceF1`` and ``OfficialEvidenceF1TextOnly`` to ``row["metrics"]`` and ``official_answer_type`` to the row.

    Every row with references is scored (unanswerable questions too, as officially). Evidence is scored only for long answers; short answers get None.
    """
    for row in rows:
        qid = row["question_id"]
        m = row["metrics"]
        if qid not in refs:
            m.update(OfficialAnswerF1=None, OfficialEvidenceF1=None, OfficialEvidenceF1TextOnly=None)
            row["official_answer_type"] = None
            continue
        evidence = cited_evidence(row, paragraphs_for(row["paper_id"])) if row.get("mode") == "long" else None
        if row.get("mode") == "long" and row.get("abstained"):
            evidence = []
        full = score_question(refs[qid], predicted_answer(row), evidence)
        text_only = score_question(refs_text[qid], None, evidence)
        m["OfficialAnswerF1"], m["OfficialEvidenceF1"], m["OfficialEvidenceF1TextOnly"] = full.answer_f1, full.evidence_f1, text_only.evidence_f1
        row["official_answer_type"] = full.answer_type


# ---- run folders ---------------------------------------------------------------------------------------------------------


def _mean(values: Iterable[float | None]) -> float | None:
    v = [x for x in values if x is not None]
    return sum(v) / len(v) if v else None


def _read_run(folder: Path) -> tuple[dict, list[dict]]:
    from eval.run_retrieval_eval import verify_checksums

    if not verify_checksums(folder):
        raise SystemExit(f"REFUSED: checksums of {folder.name} do not match")
    rows = [json.loads(line) for line in (folder / "per_question.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads((folder / "config.json").read_text(encoding="utf-8")), rows


def score_retrieval_rows(rows: Sequence[dict], refs: dict, refs_text: dict, paragraphs_for: Callable[[str], Sequence], ks: Sequence[int] = KS) -> dict:
    """Per arm: mean official Evidence-F1@k (all references, and text-only references) over the arm's questions that have references."""
    out: dict = {}
    for arm in sorted({r["arm"] for r in rows}):
        arm_rows = [r for r in rows if r["arm"] == arm and r["question_id"] in refs]
        full: dict[int, list] = {k: [] for k in ks}
        text: dict[int, list] = {k: [] for k in ks}
        for r in arm_rows:
            hits = [SimpleNamespace(**{f: h[f] for f in ("section", "char_start", "char_end")}) for h in r["retrieved"]]
            paragraphs = paragraphs_for(r["paper_id"])
            for k in ks:
                evidence = chunk_evidence(hits[:k], paragraphs)
                full[k].append(score_question(refs[r["question_id"]], evidence=evidence).evidence_f1)
                text[k].append(score_question(refs_text[r["question_id"]], evidence=evidence).evidence_f1)
        out[arm] = {"n_questions": len(arm_rows),
                    "OfficialEvidenceF1": {f"@{k}": _mean(full[k]) for k in ks},
                    "OfficialEvidenceF1TextOnly": {f"@{k}": _mean(text[k]) for k in ks}}
    return out


def score_generation_rows(rows: Sequence[dict], refs: dict, refs_text: dict, paragraphs_for: Callable[[str], Sequence]) -> dict:
    """Per (baseline, mode) cell: official Answer-F1 (all questions, by type) and, for long answers, Evidence-F1."""
    rows = [dict(r, metrics=dict(r.get("metrics") or {})) for r in rows]
    annotate_generation_rows(rows, refs, refs_text, paragraphs_for)
    out: dict = {}
    for cell in sorted({(r["baseline"], r["mode"]) for r in rows}):
        sub = [r for r in rows if (r["baseline"], r["mode"]) == cell and r["metrics"].get("OfficialAnswerF1") is not None]
        by_type = {t: _mean(r["metrics"]["OfficialAnswerF1"] for r in sub if r["official_answer_type"] == t) for t in ANSWER_TYPES}
        out[f"{cell[0]}_{cell[1]}"] = {
            "n_questions": len(sub), "n_unanswerable": sum(not r["answerable"] for r in sub),
            "OfficialAnswerF1": _mean(r["metrics"]["OfficialAnswerF1"] for r in sub), "OfficialAnswerF1_by_type": by_type,
            "OfficialEvidenceF1": _mean(r["metrics"].get("OfficialEvidenceF1") for r in sub),
            "OfficialEvidenceF1TextOnly": _mean(r["metrics"].get("OfficialEvidenceF1TextOnly") for r in sub)}
    return out


def score_run(folder: Path | str, raw_path: Path | str = RAW_DEV, corpus_path: Path | str | None = None, ks: Sequence[int] = KS) -> dict:
    """Official metrics of a retrieval run folder (rows with ``retrieved``) or a generation run folder (rows with ``baseline``)."""
    from eval.gold_spans import paragraph_index
    from eval.heldout import refuse_heldout_inputs

    folder = Path(folder)
    refuse_heldout_inputs([Path(raw_path)] + ([Path(corpus_path)] if corpus_path else []))
    config, rows = _read_run(folder)
    corpus_path = Path(corpus_path or (config.get("corpus") or {}).get("path") or DATASET_DIR / "corpus.json")
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    cache: dict = {}

    def paragraphs_for(pid: str):
        if pid not in cache:
            cache[pid] = paragraph_index(pid, corpus[pid])
        return cache[pid]

    refs, refs_text = load_references(raw_path), load_references(raw_path, text_evidence_only=True)
    if not rows:
        raise SystemExit(f"REFUSED: {folder.name} has no rows")
    if "retrieved" in rows[0]:
        kind = "retrieval"
    elif "baseline" in rows[0] and "mode" in rows[0]:
        kind = "generation"
    else:
        raise SystemExit(f"REFUSED: {folder.name} is neither a retrieval run (rows with 'retrieved') nor a baseline generation run "
                         "(rows with 'baseline' and 'mode'); the older Phase 4 generation runs are not supported.")
    body = (score_generation_rows(rows, refs, refs_text, paragraphs_for) if kind == "generation"
            else score_retrieval_rows(rows, refs, refs_text, paragraphs_for, ks))
    return {"run": folder.name, "kind": kind, "metric": "Qasper official (eval/official_metrics.py): max over references",
            "raw_dev_file": str(raw_path), "corpus": str(corpus_path), "cells" if kind == "generation" else "arms": body}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="a run folder under runs/eval (retrieval) or runs/gen (generation)")
    ap.add_argument("--raw", default=str(RAW_DEV), help="the raw Qasper DEV file")
    ap.add_argument("--corpus", default=None, help="corpus the run was made on (default: the run's config, else the 200-paper corpus)")
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    args = ap.parse_args(argv)
    if not Path(args.raw).exists():
        raise SystemExit(f"REFUSED: {args.raw} is missing (python scripts/build_qasper_eval_set.py downloads the public dev file).")
    print(json.dumps(score_run(args.run, args.raw, args.corpus, args.ks), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
