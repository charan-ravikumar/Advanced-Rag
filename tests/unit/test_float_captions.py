"""Caption sections ("Figures and tables"), FLOAT SELECTED gold mapping, per-question flags and the all-dev split.

Synthetic papers (no data, no model, no network) plus, when the files exist, checks against the real dev file and the
built ``golden_set_v3.json``.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from eval.gold_spans import (
    FLOAT_PREFIX,
    float_caption_text,
    gold_spans_for_question,
    is_float_evidence,
    locate_evidence,
    paragraph_index,
    question_record,
    reference_records,
)
from rag.chunk_adapter import (
    FLOAT_SECTION_TITLE,
    adapt_document,
    float_captions,
    qasper_to_document,
)
from rag.embedders import HashEmbedder

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / ".cache" / "qasper" / "qasper-dev-v0.3.json"
GOLDEN_V3 = ROOT / "eval" / "datasets" / "qasper_dev" / "golden_set_v3.json"
EMB = HashEmbedder()

CAP1 = "Table 1: Results on the test set; best scores in bold."
CAP2 = "Figure 2: The architecture of the encoder-decoder model with attention."


def _paper(captions=(CAP1, CAP2), body_repeats_caption=False):
    body = ["We describe the model in detail.", "Second paragraph about training."]
    if body_repeats_caption:
        body.append(CAP1)
    return {
        "title": "T",
        "abstract": "An abstract sentence.",
        "full_text": [{"section_name": "Intro", "paragraphs": body}, {"section_name": "Results", "paragraphs": ["Scores are high."]}],
        "figures_and_tables": [{"file": f"{i}.png", "caption": c} for i, c in enumerate(captions)],
    }


def _qa(answers, qid="q1", question="What is the result?"):
    return {"question": question, "question_id": qid, "answers": [{"answer": a} for a in answers]}


def _ans(evidence, text="yes", unanswerable=False):
    return {"unanswerable": unanswerable, "extractive_spans": [text] if not unanswerable else [], "yes_no": None,
            "free_form_answer": "", "evidence": evidence, "highlighted_evidence": []}


# ---- the caption section ---------------------------------------------------------------------------------

def test_captions_become_one_last_section_with_one_paragraph_each():
    doc = qasper_to_document("p", _paper())
    assert [s.section_title for s in doc.sections] == ["Abstract", "Intro", "Results", FLOAT_SECTION_TITLE]
    last = doc.sections[-1]
    assert FLOAT_SECTION_TITLE == "Figures and tables"
    assert last.content == CAP1 + "\n\n" + CAP2
    assert last.metadata["section_index"] == 3  # len(full_text) + 1
    assert doc.content.endswith(last.content)


def test_other_sections_are_unchanged_by_captions():
    with_caps = qasper_to_document("p", _paper())
    without = qasper_to_document("p", _paper(captions=()))
    assert [(s.section_title, s.content) for s in with_caps.sections[:-1]] == [(s.section_title, s.content) for s in without.sections]


def test_no_captions_means_no_section_and_blank_captions_are_skipped():
    assert FLOAT_SECTION_TITLE not in [s.section_title for s in qasper_to_document("p", _paper(captions=())).sections]
    paper = _paper(captions=("  ", ""))
    assert float_captions(paper) == []
    no_key = {k: v for k, v in _paper().items() if k != "figures_and_tables"}
    assert FLOAT_SECTION_TITLE not in [s.section_title for s in qasper_to_document("p", no_key).sections]
    assert float_captions({"figures_and_tables": [{"caption": f"  {CAP1}  "}, {"caption": ""}]}) == [CAP1]


@pytest.mark.parametrize("strategy", ["recursive", "layout"])
def test_a_caption_is_retrievable_as_a_chunk_of_the_float_section(strategy):
    doc = qasper_to_document("p", _paper())
    res = adapt_document(doc, "p", strategy, embedder=EMB)
    caption_chunks = [c for c in res.chunks if c.section == FLOAT_SECTION_TITLE]
    assert caption_chunks, "no chunk came from the caption section"
    joined = " ".join(c.text for c in caption_chunks)
    assert "Results on the test set" in joined and "encoder-decoder model" in joined
    assert all(res.offset_info[c.chunk_id].confidence in ("exact", "normalised") for c in caption_chunks)
    assert not any(FLOAT_SECTION_TITLE == c.section and c.text.strip() == "" for c in res.chunks)


# ---- FLOAT SELECTED gold mapping --------------------------------------------------------------------------

def test_float_evidence_helpers():
    assert is_float_evidence(f"{FLOAT_PREFIX} {CAP1}") and not is_float_evidence(CAP1)
    assert float_caption_text(f"FLOAT SELECTED: {CAP1}") == CAP1 and float_caption_text(CAP1) == CAP1


def test_float_evidence_maps_to_its_caption_chunk_span():
    doc = qasper_to_document("p", _paper())
    spans, conf = locate_evidence(doc, "p", f"FLOAT SELECTED: {CAP2}")
    assert conf == "exact" and len(spans) == 1
    s = spans[0]
    assert s.section == FLOAT_SECTION_TITLE and doc.sections[s.section_idx].content[s.char_start:s.char_end] == CAP2
    # and the span lies inside a caption chunk
    res = adapt_document(doc, "p", "recursive", embedder=EMB)
    inside = [c for c in res.chunks if c.section == FLOAT_SECTION_TITLE and c.char_start <= s.char_start and s.char_end <= c.char_end]
    assert inside


def test_float_evidence_is_only_matched_in_the_caption_section():
    doc = qasper_to_document("p", _paper(body_repeats_caption=True))  # the body repeats CAP1 verbatim
    spans, conf = locate_evidence(doc, "p", f"FLOAT SELECTED: {CAP1}")
    assert conf == "exact" and [s.section for s in spans] == [FLOAT_SECTION_TITLE]
    body_spans, body_conf = locate_evidence(doc, "p", CAP1)  # without the prefix it is a body paragraph search
    assert body_conf == "ambiguous" and {s.section for s in body_spans} == {"Intro", FLOAT_SECTION_TITLE}


def test_float_evidence_without_such_a_caption_is_not_found():
    doc = qasper_to_document("p", _paper())
    assert locate_evidence(doc, "p", "FLOAT SELECTED: Table 9: Not in this paper.") == ([], "not_found")
    assert locate_evidence(doc, "p", "FLOAT SELECTED:") == ([], "not_found")
    no_caps = qasper_to_document("p", _paper(captions=()))
    assert locate_evidence(no_caps, "p", f"FLOAT SELECTED: {CAP1}") == ([], "not_found")


def test_gold_spans_for_question_mixes_paragraphs_and_captions():
    res = gold_spans_for_question("p", _paper(), ["We describe the model in detail.", f"FLOAT SELECTED: {CAP1}", "Section heading"])
    assert res["per_evidence"] == ["exact", "exact", "not_found"] and not res["all_lost"]
    assert [(s.section, s.evidence_idx) for s in res["spans"]] == [("Intro", 0), (FLOAT_SECTION_TITLE, 1)]


def test_paragraph_index_includes_the_captions_in_chunk_coordinates():
    paper = _paper()
    doc = qasper_to_document("p", paper)
    paras = [p for p in paragraph_index("p", paper) if p.section == FLOAT_SECTION_TITLE]
    assert [p.text for p in paras] == [CAP1, CAP2]
    sec = doc.sections[paras[0].section_idx]
    assert all(sec.content[p.char_start:p.char_end] == p.text for p in paras)


def test_reference_records_list_caption_evidence_only_when_asked():
    qa = _qa([_ans([f"FLOAT SELECTED: {CAP1}", "We describe the model in detail."])])
    old = reference_records(_paper(), qa)[0]
    new = reference_records(_paper(), qa, include_floats=True)[0]
    assert old["evidence"] == ["We describe the model in detail."] and old["n_evidence_not_retrievable"] == 1
    assert new["evidence"] == [f"FLOAT SELECTED: {CAP1}", "We describe the model in detail."] and new["n_evidence_not_retrievable"] == 0


# ---- per-question flags -----------------------------------------------------------------------------------

def _flags(rec):
    return {f: rec[f] for f in ("answerable", "unanswerable", "needs_float", "multi_paragraph")}


def test_flags_for_a_single_paragraph_answer():
    rec = question_record("p", _paper(), _qa([_ans(["We describe the model in detail."])]))
    assert _flags(rec) == {"answerable": True, "unanswerable": False, "needs_float": False, "multi_paragraph": False}
    assert rec["answerability"] == "answerable" and rec["id"] == "p:q1" and rec["gold_answers"] == ["yes"]


def test_a_float_only_question_is_kept_with_needs_float_and_a_caption_span():
    rec = question_record("p", _paper(), _qa([_ans([f"FLOAT SELECTED: {CAP1}"])]))
    assert rec is not None and rec["needs_float"] and rec["answerable"] and not rec["multi_paragraph"]
    assert rec["evidence_location"] == ["exact"] and [s["section"] for s in rec["gold_spans"]] == [FLOAT_SECTION_TITLE]


def test_multi_paragraph_counts_distinct_evidence_of_one_annotator():
    two = question_record("p", _paper(), _qa([_ans(["We describe the model in detail.", "Second paragraph about training."])]))
    assert two["multi_paragraph"] and two["n_evidence_by_annotator"] == [2]
    dup = question_record("p", _paper(), _qa([_ans(["Scores are high.", "Scores are high."])]))
    assert not dup["multi_paragraph"]
    caption_and_paragraph = question_record("p", _paper(), _qa([_ans([f"FLOAT SELECTED: {CAP2}", "Scores are high."])]))
    assert caption_and_paragraph["multi_paragraph"] and caption_and_paragraph["needs_float"]


def test_two_annotators_with_one_paragraph_each_are_not_multi_paragraph():
    rec = question_record("p", _paper(), _qa([_ans(["We describe the model in detail."]), _ans(["Scores are high."])]))
    assert not rec["multi_paragraph"] and len(rec["gold_evidence"]) == 2


def test_unanswerable_question_is_kept_without_evidence_flags():
    rec = question_record("p", _paper(), _qa([_ans([], unanswerable=True), _ans([], unanswerable=True)]))
    assert _flags(rec) == {"answerable": False, "unanswerable": True, "needs_float": False, "multi_paragraph": False}
    assert rec["answerability"] == "unanswerable" and rec["gold_evidence"] == [] and rec["gold_spans"] == []


def test_disagreement_on_answerability_is_kept_as_disputed():
    rec = question_record("p", _paper(), _qa([_ans([], unanswerable=True), _ans([f"FLOAT SELECTED: {CAP1}"])]))
    assert rec["answerability"] == "disputed" and not rec["answerable"] and not rec["unanswerable"]
    assert rec["needs_float"]  # taken from the annotator who answered
    assert question_record("p", _paper(), _qa([_ans(["x"])], question="  ")) is None


# ---- the all-dev split ------------------------------------------------------------------------------------

def test_the_split_module_documents_the_fold_and_keeps_the_legacy_rule():
    import eval.split as sp

    assert "2026-12-09" in sp.__doc__ and "test_freeze.json" in sp.__doc__
    assert sp.split_of("any") == "dev" and sp.legacy_split_of("1601.02403") in ("dev", "test")


# ---- the real data ----------------------------------------------------------------------------------------

@pytest.mark.skipif(not RAW.exists(), reason="raw Qasper dev split is not cached")
def test_every_float_evidence_in_the_real_dev_file_maps_to_exactly_one_caption():
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    assert len(raw) == 281
    seen = Counter()
    for pid, paper in raw.items():
        for qa in paper["qas"]:
            for a in qa["answers"]:
                floats = [e.strip() for e in a["answer"].get("evidence") or [] if e.strip().startswith(FLOAT_PREFIX)]
                if floats:
                    seen.update(gold_spans_for_question(pid, paper, floats)["per_evidence"])
    assert sum(seen.values()) == 253 and set(seen) == {"exact"}


@pytest.mark.skipif(not (GOLDEN_V3.exists() and RAW.exists()), reason="golden_set_v3.json not built or raw dev file not cached")
def test_golden_set_v3_keeps_every_question_and_its_flag_counts_match_the_questions():
    golden = json.loads(GOLDEN_V3.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    qs = golden["questions"]
    assert golden["n_papers"] == 281 and len(qs) == golden["n_questions"] == sum(len(p["qas"]) for p in raw.values()) == 1005
    assert len({q["id"] for q in qs}) == len(qs)
    for flag in ("answerable", "unanswerable", "needs_float", "multi_paragraph"):
        assert golden["counts_per_flag"][flag] == sum(q[flag] for q in qs)
    assert golden["counts_per_flag"]["answerable"] + golden["counts_per_flag"]["unanswerable"] + golden["counts_per_flag"]["answerability_disputed"] == len(qs)
    assert not any(q["answerable"] and q["unanswerable"] for q in qs)
    assert golden["float_evidence_location"] == {"exact": 203}
    float_questions = [q for q in qs if q["needs_float"]]
    assert float_questions and all(any(s["section"] == FLOAT_SECTION_TITLE for s in q["gold_spans"]) for q in float_questions)
    assert golden["split"].startswith("dev: ALL 281 papers")
