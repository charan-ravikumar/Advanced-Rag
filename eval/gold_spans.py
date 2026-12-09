"""Qasper question classification and gold-span location (pure: no network, no model, no store).

``classify_question`` applies EXACTLY the builder's filters (scripts/build_qasper_eval_set.parse_question)
but says why a question was dropped. ``locate_evidence`` finds an evidence paragraph in the sections the
chunkers see (``qasper_to_document``), so a gold span uses the same coordinates as a chunk:
(doc_id, section title, section-relative char_start, char_end).

Location confidence per evidence paragraph:
  exact       found verbatim, exactly once in the document
  normalised  found only after whitespace normalisation, exactly once
  ambiguous   found more than once (every occurrence is kept as a span: any of them is acceptable evidence)
  not_found   not found
Nothing is dropped silently: ``not_found`` evidence is reported with the question id.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from pathlib import Path

from rag.chunk_adapter import (
    FLOAT_SECTION_TITLE,
    _normalise_with_map,
    _occurrences,
    float_captions,
    qasper_to_document,
)

ROOT = Path(__file__).resolve().parents[1]
_BUILDER = None


def _builder():
    """Load scripts/build_qasper_eval_set.py by path (scripts/ is not a package). Import has no side effects."""
    global _BUILDER
    if _BUILDER is None:
        spec = importlib.util.spec_from_file_location("build_qasper_eval_set", ROOT / "scripts" / "build_qasper_eval_set.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BUILDER = module
    return _BUILDER


@dataclass(frozen=True)
class GoldSpan:
    doc_id: str
    section: str
    section_idx: int  # index into Document.sections (disambiguates duplicate titles)
    char_start: int
    char_end: int
    evidence_idx: int  # which evidence paragraph of the question this span belongs to
    confidence: str

    def to_dict(self) -> dict:
        return asdict(self)


FLOAT_PREFIX = "FLOAT SELECTED:"  # Qasper marks a table/figure evidence as "FLOAT SELECTED: <caption text>"


def is_float_evidence(evidence: str) -> bool:
    return evidence.strip().startswith(FLOAT_PREFIX)


def float_caption_text(evidence: str) -> str:
    """The caption text of a FLOAT SELECTED evidence string (the evidence itself when it has no prefix)."""
    ev = evidence.strip()
    return ev[len(FLOAT_PREFIX):].strip() if ev.startswith(FLOAT_PREFIX) else ev


# Question-level statuses
UNANSWERABLE = "unanswerable"
ANSWERABLE = "answerable"
DROPPED = "dropped"


def classify_question(paper_id: str, paper: dict, qa: dict) -> tuple[str, str, dict | None]:
    """Return ``(status, reason, record)``; ``record`` is the golden-set record (as the builder writes it)
    for kept questions. Mirrors ``parse_question`` branch by branch."""
    b = _builder()
    question = (qa.get("question") or "").strip()
    annotations = [a.get("answer", {}) for a in qa.get("answers", [])]
    if not question or not annotations:
        return DROPPED, "no_question_text_or_no_annotations", None

    record = b.parse_question(paper_id, paper, qa)
    unanswerable_flags = [a.get("unanswerable", False) for a in annotations]
    if all(unanswerable_flags):
        return UNANSWERABLE, "all_annotators_unanswerable", record
    if any(unanswerable_flags):
        return DROPPED, "annotators_disagree_on_answerability", None
    if record is not None:
        return ANSWERABLE, "kept", record

    # dropped inside the answerable branch: find out why
    paragraphs = b._paper_paragraphs(paper)
    answers = [t for t in (b._answer_text(a) for a in annotations) if t]
    evidence_raw = [e.strip() for a in annotations for e in (a.get("evidence") or []) if e and e.strip()]
    if not answers:
        return DROPPED, "no_answer_text", None
    if not evidence_raw:
        return DROPPED, "no_evidence_given", None
    non_float = [e for e in evidence_raw if not e.startswith("FLOAT SELECTED")]
    if not non_float:
        return DROPPED, "evidence_is_table_or_figure_only", None
    if not any(e in paragraphs for e in non_float):
        return DROPPED, "evidence_not_a_verbatim_paragraph", None
    return DROPPED, "other", None  # cannot happen if parse_question and this mirror agree


def locate_evidence(doc, doc_id: str, evidence: str, evidence_idx: int = 0) -> tuple[list[GoldSpan], str]:
    """Locate one evidence paragraph in ``doc`` (a Document from ``qasper_to_document``).

    A ``FLOAT SELECTED: <caption>`` evidence is looked up by its caption text, and ONLY in the ``Figures and tables``
    section (a body paragraph that happens to repeat a caption is not that evidence).
    """
    if not evidence or not evidence.strip():
        return [], "not_found"
    sections = list(enumerate(doc.sections))
    if is_float_evidence(evidence):
        evidence = float_caption_text(evidence)
        sections = [(si, sec) for si, sec in sections if sec.section_title == FLOAT_SECTION_TITLE]
        if not evidence:
            return [], "not_found"
    exact: list[tuple[int, int]] = []
    for si, sec in sections:
        for pos in _occurrences(sec.content, evidence, 0):
            exact.append((si, pos))
    if exact:
        conf = "exact" if len(exact) == 1 else "ambiguous"
        spans = [GoldSpan(doc_id, doc.sections[si].section_title, si, pos, pos + len(evidence), evidence_idx, conf) for si, pos in exact]
        return spans, conf

    norm_ev, _ = _normalise_with_map(evidence)
    if not norm_ev:
        return [], "not_found"
    found: list[tuple[int, int, int]] = []
    for si, sec in sections:
        norm_sec, smap = _normalise_with_map(sec.content)
        for pos in _occurrences(norm_sec, norm_ev, 0):
            found.append((si, smap[pos], smap[pos + len(norm_ev) - 1] + 1))
    if not found:
        return [], "not_found"
    conf = "normalised" if len(found) == 1 else "ambiguous"
    spans = [GoldSpan(doc_id, doc.sections[si].section_title, si, s, e, evidence_idx, conf) for si, s, e in found]
    return spans, conf


def gold_spans_for_question(paper_id: str, paper: dict, evidence: list[str]) -> dict:
    """Locate every evidence paragraph of one question.

    Returns ``{"spans": [GoldSpan...], "per_evidence": [confidence...], "all_lost": bool}``.
    """
    doc = qasper_to_document(paper_id, paper)
    spans: list[GoldSpan] = []
    per_evidence: list[str] = []
    for i, ev in enumerate(evidence):
        s, conf = locate_evidence(doc, paper_id, ev, i)
        spans.extend(s)
        per_evidence.append(conf)
    return {"spans": spans, "per_evidence": per_evidence, "all_lost": bool(per_evidence) and all(c == "not_found" for c in per_evidence)}


# ---- annotator references: answers with their type and evidence -------------------------------------------------------

ANSWER_TYPES = ("extractive", "abstractive", "yes_no", "unanswerable")


def answer_type(answer: dict) -> tuple[str, bool]:
    """``(type, mixed)`` for one annotator's answer. Qasper gives each answer exactly one type; ``mixed`` is True
    if more than one answer field is populated (reported, never silently resolved). Priority when mixed:
    unanswerable, extractive, yes_no, abstractive."""
    flags = {
        "unanswerable": bool(answer.get("unanswerable")),
        "extractive": bool(answer.get("extractive_spans")),
        "yes_no": answer.get("yes_no") is not None,
        "abstractive": bool(answer.get("free_form_answer")),
    }
    present = [t for t in ("unanswerable", "extractive", "yes_no", "abstractive") if flags[t]]
    return (present[0] if present else "none"), len(present) > 1


def reference_records(paper: dict, qa: dict, include_floats: bool = False) -> list[dict]:
    """One record per annotator: ``{answer, type, mixed_types, evidence, n_evidence_not_retrievable}``.

    ``evidence`` holds the annotator's evidence PARAGRAPHS that exist verbatim in the paper's text (what a
    retriever over abstract + body can return). Table/figure evidence ("FLOAT SELECTED") and anything that is not a
    verbatim paragraph is counted in ``n_evidence_not_retrievable`` but not listed.
    With ``include_floats`` (the 2026-12-09 corpus, whose documents have a ``Figures and tables`` section) a
    ``FLOAT SELECTED`` evidence whose caption is one of the paper's captions is listed (prefix kept) instead.
    """
    b = _builder()
    paragraphs = b._paper_paragraphs(paper)
    captions = set(float_captions(paper)) if include_floats else set()
    out = []
    for a in (x.get("answer", {}) for x in qa.get("answers", [])):
        typ, mixed = answer_type(a)
        evidence, lost = [], 0
        for ev in a.get("evidence") or []:
            ev = ev.strip()
            if not ev:
                continue
            if (not ev.startswith("FLOAT SELECTED") and ev in paragraphs) or (is_float_evidence(ev) and float_caption_text(ev) in captions):
                if ev not in evidence:
                    evidence.append(ev)
            else:
                lost += 1
        out.append({"answer": None if typ == "unanswerable" else b._answer_text(a), "type": typ, "mixed_types": mixed,
                    "evidence": evidence, "n_evidence_not_retrievable": lost})
    return out


def question_record(paper_id: str, paper: dict, qa: dict) -> dict | None:
    """Every question, with flags (the 2026-12-09 development set, ``scripts/build_golden_v3.py``).

    Nothing is dropped for its evidence or its annotators; only a question with no text at all returns ``None``.
    Flags (booleans, all derived from the annotations):

    ``answerable``    every annotator gave an answer.
    ``unanswerable``  every annotator marked it unanswerable.
    (neither: the annotators disagree; ``answerability`` is ``"disputed"``, and ``gold_*`` come from those who answered.)
    ``needs_float``   some answering annotator's evidence is a ``FLOAT SELECTED`` table/figure caption.
    ``multi_paragraph``  some answering annotator's evidence has 2 or more distinct items (paragraphs or captions).

    ``gold_evidence`` is the ordered union of the answering annotators' evidence strings (``FLOAT SELECTED:`` prefix
    kept) and ``gold_spans`` locates each of them (``evidence_location`` gives the confidence, same order).
    """
    b = _builder()
    question = (qa.get("question") or "").strip()
    if not question:
        return None
    annotations = [a.get("answer", {}) for a in qa.get("answers", [])]
    flags = [bool(a.get("unanswerable")) for a in annotations]
    all_un = bool(annotations) and all(flags)
    answerable = bool(annotations) and not any(flags)
    answering = [a for a, u in zip(annotations, flags) if not u]
    evidence_by_annotator = [list(dict.fromkeys(e.strip() for e in (a.get("evidence") or []) if e and e.strip())) for a in answering]
    gold_evidence = list(dict.fromkeys(e for ev in evidence_by_annotator for e in ev))
    answers = [t for t in (b._answer_text(a) for a in answering) if t]
    res = gold_spans_for_question(paper_id, paper, gold_evidence)
    return {
        "id": f"{paper_id}:{qa.get('question_id', '')}",
        "paper_id": paper_id,
        "paper_title": paper.get("title", ""),
        "question": question,
        "answerability": "unanswerable" if all_un else "answerable" if answerable else "disputed" if annotations else "no_annotations",
        "answerable": answerable,
        "unanswerable": all_un,
        "needs_float": any(is_float_evidence(e) for e in gold_evidence),
        "multi_paragraph": any(len(ev) >= 2 for ev in evidence_by_annotator),
        "gold_answer": b.UNANSWERABLE_REFERENCE if all_un else (answers[0] if answers else ""),
        "gold_answers": [b.UNANSWERABLE_REFERENCE] if all_un else answers,
        "gold_evidence": gold_evidence,
        "n_evidence_by_annotator": [len(ev) for ev in evidence_by_annotator],
        "evidence_location": res["per_evidence"],
        "gold_spans": [s.to_dict() for s in res["spans"]],
        "references": reference_records(paper, qa, include_floats=True),
    }


def paragraph_index(paper_id: str, paper: dict) -> list:
    """Every paragraph of the document as ``Paragraph`` records in the coordinates chunks use.

    Mirrors ``qasper_to_document``: the abstract is a section of one paragraph; every other section is its
    non-empty paragraphs (stripped) joined by a blank line, so the paragraphs of a section start at 0 and each next
    one starts 2 characters after the previous one ends. The last section, when the paper has captions, is
    ``Figures and tables`` with one paragraph per caption.
    """
    from rag.eval_metrics import Paragraph

    out: list = []
    doc = qasper_to_document(paper_id, paper)
    abstract = (paper.get("abstract") or "").strip()
    sources: list[list[str]] = []
    if abstract:
        sources.append([abstract])
    for section in paper.get("full_text", []):
        paras = [p.strip() for p in section.get("paragraphs", []) if p.strip()]
        if paras:
            sources.append(paras)
    captions = float_captions(paper)
    if captions:
        sources.append(captions)
    assert len(sources) == len(doc.sections), "paragraph index and document sections disagree"
    for si, (paras, sec) in enumerate(zip(sources, doc.sections)):
        pos = 0
        for pi, text in enumerate(paras):
            out.append(Paragraph(sec.section_title, si, pi, pos, pos + len(text), text))
            pos += len(text) + 2
        assert pos - 2 == len(sec.content), "section content is not the joined paragraphs"
    return out
