"""Qasper's official Answer-F1 / Evidence-F1 (eval/official_metrics.py): hand-computed values, the adapters, run folders, and an
oracle check on 20 real dev questions (skipped when the raw dev file is not cached)."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import official_metrics as om
from eval.gold_spans import paragraph_index
from rag.chunk_adapter import FLOAT_SECTION_TITLE

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / ".cache" / "qasper" / "qasper-dev-v0.3.json"

CAP = "Table 1: Accuracy of the model on the test set."
P1 = "We train a BERT model on the training data."
P2 = "The results improve over the baseline."
P3 = "Hyperparameters were tuned on the development set."


def _ans(*, spans=(), free="", yes_no=None, unanswerable=False, evidence=()):
    return {"answer": {"unanswerable": unanswerable, "extractive_spans": list(spans), "free_form_answer": free, "yes_no": yes_no,
                       "evidence": list(evidence), "highlighted_evidence": [], "annotation_id": "a"}}


def _qa(qid, *answers):
    return {"question_id": qid, "question": f"question {qid}?", "answers": list(answers)}


def _paper(qas=()):
    return {"title": "T", "abstract": "An abstract about BERT.",
            "full_text": [{"section_name": "Intro", "paragraphs": [P1, P2]}, {"section_name": "Method", "paragraphs": [P3]}],
            "figures_and_tables": [{"file": "1.png", "caption": CAP}], "qas": list(qas)}


# ---- the official functions, on values worked out by hand --------------------------------------------------------------------------

def test_normalize_answer_is_the_squad_one():
    assert om.normalize_answer("The  Quick, brown FOX!") == "quick brown fox"
    assert om.normalize_answer("An apple a day") == "apple day"
    assert om.normalize_answer("“quoted”") == "“quoted”"  # official: ASCII punctuation only (unlike eval.answer_metrics)


def test_token_f1_values():
    assert om.token_f1_score("bert model", "the BERT model, GPT-2") == pytest.approx(0.8)  # 2 shared of 2 and of 3 tokens
    assert om.token_f1_score("a b", "c d") == 0
    assert om.token_f1_score("same words", "Same words.") == pytest.approx(1.0)
    assert om.token_f1_score("a a b", "a b b") == pytest.approx(2 / 3)  # multiset overlap: 2 shared


def test_paragraph_f1_values_including_the_empty_empty_case():
    assert om.paragraph_f1_score([], []) == 1.0  # unanswerable and nothing predicted
    assert om.paragraph_f1_score(["x"], []) == 0.0 and om.paragraph_f1_score([], ["x"]) == 0.0
    assert om.paragraph_f1_score(["P1", "P3"], ["P1", "P2"]) == pytest.approx(0.5)
    assert om.paragraph_f1_score(["P1", "P3"], ["P3"]) == pytest.approx(2 / 3)
    assert om.paragraph_f1_score(["P1", "P1"], ["P1"]) == pytest.approx(2 / 3)  # official: precision divides by the LIST length


def test_references_follow_the_official_construction():
    qa = _qa("q", _ans(spans=["the BERT model", "GPT-2"], evidence=[P1, P2]), _ans(yes_no=False, evidence=[P3]),
             _ans(free="It depends.", evidence=[f"FLOAT SELECTED: {CAP}"]), _ans(yes_no=True), _ans(unanswerable=True))
    refs = om.references_of(qa)
    assert refs == [{"answer": "the BERT model, GPT-2", "evidence": [P1, P2], "type": "extractive"},
                    {"answer": "No", "evidence": [P3], "type": "boolean"},
                    {"answer": "It depends.", "evidence": [f"FLOAT SELECTED: {CAP}"], "type": "abstractive"},
                    {"answer": "Yes", "evidence": [], "type": "boolean"},
                    {"answer": "Unanswerable", "evidence": [], "type": "none"}]
    assert om.references_of(qa, text_evidence_only=True)[2]["evidence"] == []
    with pytest.raises(RuntimeError):
        om.references_of(_qa("bad", _ans()))


def _gold():
    return {
        "q1": om.references_of(_qa("q1", _ans(spans=["the BERT model", "GPT-2"], evidence=[P1, P2]), _ans(yes_no=False, evidence=[P3]))),
        "q2": om.references_of(_qa("q2", _ans(unanswerable=True))),
        "q3": om.references_of(_qa("q3", _ans(yes_no=True, evidence=["x"]))),
    }


def test_evaluate_on_a_hand_made_example():
    predicted = {"q1": {"answer": "BERT model", "evidence": [P1, P3]},  # answer F1 0.8 (vs ref 1), evidence max(0.5, 2/3)
                 "q2": {"answer": "Unanswerable", "evidence": []}}  # 1.0 and 1.0; q3 has no prediction
    out = om.evaluate(_gold(), predicted)
    assert out["Answer F1"] == pytest.approx((0.8 + 1.0 + 0.0) / 3)
    assert out["Evidence F1"] == pytest.approx((2 / 3 + 1.0 + 0.0) / 3)
    assert out["Missing predictions"] == 1
    assert out["Answer F1 by type"] == {"extractive": pytest.approx(0.8), "abstractive": 0.0, "boolean": 0.0, "none": 1.0}


def test_an_answer_to_an_unanswerable_question_with_no_evidence_still_gets_evidence_credit():
    score = om.score_question(_gold()["q2"], "Yes, it did.", [])
    assert score.answer_f1 == 0.0 and score.evidence_f1 == 1.0 and score.answer_type == "none"


def test_score_question_takes_the_max_over_references_and_the_first_of_a_tie():
    refs = [{"answer": "red", "evidence": ["a"], "type": "extractive"}, {"answer": "red", "evidence": ["b"], "type": "abstractive"}]
    s = om.score_question(refs, "red", ["b"])
    assert (s.answer_f1, s.answer_type, s.evidence_f1) == (1.0, "extractive", 1.0)
    assert om.score_question(refs, None, None) == om.OfficialScore(None, None, None)


# ---- chunks and passages -> predicted evidence strings -------------------------------------------------------------------------

def test_chunk_evidence_maps_chunks_to_paragraphs_and_marks_captions():
    paper = _paper()
    paras = paragraph_index("p", paper)
    intro = next(p for p in paras if p.text == P1)
    method_chunk = SimpleNamespace(section="Method", char_start=5, char_end=20)  # inside P3
    partial = SimpleNamespace(section="Intro", char_start=intro.char_end - 3, char_end=intro.char_end + 8)  # tail of P1 + start of P2
    cap = SimpleNamespace(section=FLOAT_SECTION_TITLE, char_start=0, char_end=10)
    lost = SimpleNamespace(section="Intro", char_start=-1, char_end=-1)
    assert om.chunk_evidence([partial], paras) == [P1, P2]
    assert om.chunk_evidence([method_chunk, cap, lost, method_chunk], paras) == [P3, f"FLOAT SELECTED: {CAP}"]
    refs = om.references_of(_qa("q", _ans(spans=["x"], evidence=[P1, f"FLOAT SELECTED: {CAP}"])))
    # gold {P1, caption}: k=1 predicts {P1, P2} (precision 1/2, recall 1/2 -> 0.5); k=2 adds the caption (precision 2/3, recall 1 -> 0.8)
    assert om.evidence_f1_at_ks([partial, cap], paras, refs, (1, 2)) == {1: pytest.approx(0.5), 2: pytest.approx(0.8)}


def test_source_paragraphs_locate_a_passage_by_its_text_and_an_oracle_passage_by_its_id():
    paras = paragraph_index("p", _paper())
    both = {"label": "S1", "chunk_id": "x", "section": "Intro", "text": f"{P1}\n\n{P2}"}
    assert [p.text for p in om.source_paragraphs(both, paras)] == [P1, P2]
    assert [p.text for p in om.source_paragraphs({"chunk_id": "oracle:p:2:0", "section": "Method", "text": P3}, paras)] == [P3]
    assert om.source_paragraphs({"chunk_id": "x", "section": "Intro", "text": "not in the paper"}, paras) == []


def _row(qid, mode, *, answer="", short="", abstained=False, citations=(), sources=(), answerable=True, baseline="B1"):
    return {"question_id": qid, "paper_id": "p", "baseline": baseline, "mode": mode, "arm": f"{baseline}_{mode}", "answerable": answerable,
            "answer": answer, "short_answer": short, "abstained": abstained, "citations": list(citations),
            "used_sources": [{"label": "S1", "chunk_id": "c1", "section": "Intro", "text": P1, "rank": 1},
                             {"label": "S2", "chunk_id": "c2", "section": "Method", "text": P3, "rank": 2}] if sources else [],
            "metrics": {}}


def test_generation_rows_are_annotated_with_official_metrics():
    refs = {"p:q1": om.references_of(_qa("q1", _ans(yes_no=True, evidence=[P1]))), "p:q2": om.references_of(_qa("q2", _ans(unanswerable=True)))}
    refs_text = {k: v for k, v in refs.items()}
    paras = paragraph_index("p", _paper())
    rows = [_row("p:q1", "short", short="Yes [S1]", sources=True),
            _row("p:q1", "long", answer="Yes, BERT was trained [S1].", citations=["S1"], sources=True),
            _row("p:q2", "short", abstained=True, answerable=False),
            _row("p:q2", "long", abstained=True, answerable=False),
            _row("p:q2", "short", short="Yes", answerable=False)]
    om.annotate_generation_rows(rows, refs, refs_text, lambda pid: paras)
    m = [r["metrics"] for r in rows]
    assert m[0]["OfficialAnswerF1"] == 1.0 and m[0]["OfficialEvidenceF1"] is None  # short answers carry no evidence
    assert m[1]["OfficialAnswerF1"] == pytest.approx(2 / 5) and m[1]["OfficialEvidenceF1"] == 1.0  # {yes, bert, was, trained} vs {yes}: F1 = 2/5
    assert (m[2]["OfficialAnswerF1"], m[2]["OfficialEvidenceF1"]) == (1.0, None)
    assert (m[3]["OfficialAnswerF1"], m[3]["OfficialEvidenceF1"]) == (1.0, 1.0)  # abstention on an unanswerable question
    assert m[4]["OfficialAnswerF1"] == 0.0
    assert rows[0]["official_answer_type"] == "boolean" and rows[2]["official_answer_type"] == "none"
    unknown = [_row("p:zzz", "short", short="x")]
    om.annotate_generation_rows(unknown, refs, refs_text, lambda pid: paras)
    assert unknown[0]["metrics"]["OfficialAnswerF1"] is None


# ---- whole run folders ---------------------------------------------------------------------------------------------------------

def _write_run(folder: Path, config: dict, rows: list[dict]) -> Path:
    from eval.run_retrieval_eval import write_run

    return write_run(folder, {"code_fingerprint": "f" * 64, **config}, rows, {}, started=datetime(2026, 12, 9, tzinfo=timezone.utc), split="dev", eval_mode="paper")


@pytest.fixture
def raw_and_corpus(tmp_path):
    qas = [_qa("q1", _ans(spans=["BERT"], evidence=[P1, f"FLOAT SELECTED: {CAP}"])), _qa("q2", _ans(unanswerable=True))]
    raw = {"p": _paper(qas)}
    corpus = {"p": {k: v for k, v in raw["p"].items() if k != "qas"}}
    (tmp_path / "raw.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
    return tmp_path / "raw.json", tmp_path / "corpus.json"


def test_score_run_on_a_retrieval_folder(tmp_path, raw_and_corpus):
    raw, corpus = raw_and_corpus
    paras = paragraph_index("p", json.loads(corpus.read_text())["p"])
    p1, cap = next(p for p in paras if p.text == P1), next(p for p in paras if p.section == FLOAT_SECTION_TITLE)
    hit = lambda p: {"section": p.section, "char_start": p.char_start, "char_end": p.char_end}  # noqa: E731
    rows = [{"question_id": "p:q1", "paper_id": "p", "arm": "D", "retrieved": [hit(p1), hit(cap)]},
            {"question_id": "p:q1", "paper_id": "p", "arm": "A", "retrieved": [hit(cap)]}]
    run = _write_run(tmp_path / "runs", {"corpus": {"path": str(corpus)}}, rows)
    out = om.score_run(run, raw, corpus, ks=(1, 2))
    assert out["kind"] == "retrieval"
    assert out["arms"]["D"]["OfficialEvidenceF1"] == {"@1": pytest.approx(2 / 3), "@2": 1.0}  # P1 alone: precision 1, recall 1/2
    assert out["arms"]["D"]["OfficialEvidenceF1TextOnly"] == {"@1": 1.0, "@2": pytest.approx(2 / 3)}  # caption is no longer gold
    assert out["arms"]["A"]["OfficialEvidenceF1"]["@1"] == pytest.approx(2 / 3) and out["arms"]["A"]["OfficialEvidenceF1TextOnly"]["@1"] == 0.0


def test_score_run_on_a_generation_folder(tmp_path, raw_and_corpus):
    raw, corpus = raw_and_corpus
    rows = [_row("p:q1", "short", short="BERT"), _row("p:q2", "short", abstained=True, answerable=False),
            _row("p:q1", "long", answer="BERT [S1]", citations=["S1"], sources=True)]
    run = _write_run(tmp_path / "runs", {}, rows)
    out = om.score_run(run, raw, corpus)
    assert out["kind"] == "generation"
    short, long = out["cells"]["B1_short"], out["cells"]["B1_long"]
    assert short["n_questions"] == 2 and short["n_unanswerable"] == 1 and short["OfficialAnswerF1"] == 1.0
    assert short["OfficialEvidenceF1"] is None
    assert long["OfficialAnswerF1"] == 1.0 and long["OfficialEvidenceF1"] == pytest.approx(2 / 3)  # cited P1 only; gold P1 + caption
    assert long["OfficialEvidenceF1TextOnly"] == 1.0 and long["OfficialAnswerF1_by_type"]["extractive"] == 1.0


def test_a_run_whose_checksums_do_not_match_is_refused(tmp_path, raw_and_corpus):
    raw, corpus = raw_and_corpus
    run = _write_run(tmp_path / "runs", {}, [{"question_id": "p:q1", "paper_id": "p", "arm": "A", "retrieved": []}])
    (run / "per_question.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="checksums"):
        om.score_run(run, raw, corpus)


def test_an_unsupported_run_format_is_refused_with_a_message(tmp_path, raw_and_corpus):
    raw, corpus = raw_and_corpus
    old_phase4 = _write_run(tmp_path / "old", {}, [{"question_id": "p:q1", "paper_id": "p", "arm": "R_long", "mode": "long", "answer": "x"}])
    with pytest.raises(SystemExit, match="Phase 4"):
        om.score_run(old_phase4, raw, corpus)
    empty = _write_run(tmp_path / "empty", {}, [])
    with pytest.raises(SystemExit, match="no rows"):
        om.score_run(empty, raw, corpus)


# ---- oracle answers on 20 real dev questions ------------------------------------------------------------------------------------

def _oracle_questions(raw: dict, n_text: int = 14, n_float: int = 6):
    """20 deterministic answerable dev questions (sha256 order): ``n_text`` whose first usable reference has text evidence only and
    ``n_float`` whose evidence includes a caption. The reference's evidence must be non-empty and every item a paragraph or caption."""
    found = {"text": [], "float": []}
    for pid in sorted(raw):
        paras = paragraph_index(pid, raw[pid])
        known = {om.paragraph_string(p) for p in paras}
        for qa in raw[pid]["qas"]:
            refs = om.references_of(qa)
            ok = [r for r in refs if r["type"] != "none" and r["evidence"] and all(e in known for e in r["evidence"])]
            if ok and len(ok) == len(refs):
                kind = "float" if any(e.startswith(om.FLOAT_PREFIX) for e in ok[0]["evidence"]) else "text"
                found[kind].append((hashlib.sha256(f"{pid}:{qa['question_id']}".encode()).hexdigest(), pid, qa, ok[0]))
    pick = sorted(found["text"])[:n_text] + sorted(found["float"])[:n_float]
    return [(pid, qa, ref) for _, pid, qa, ref in pick]


@pytest.mark.skipif(not RAW.exists(), reason="raw Qasper dev split is not cached")
def test_oracle_answers_and_evidence_score_one_on_20_dev_questions():
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    questions = _oracle_questions(raw)
    assert len(questions) == 20 and any(om.FLOAT_PREFIX in " ".join(ref["evidence"]) for _, _, ref in questions)
    gold, oracle, retrieved, wrong = {}, {}, {}, {}
    for pid, qa, ref in questions:
        qid = f"{pid}:{qa['question_id']}"
        gold[qid] = om.references_of(qa)
        paras = paragraph_index(pid, raw[pid])
        oracle[qid] = {"answer": ref["answer"], "evidence": list(ref["evidence"])}  # the annotator's own answer and evidence
        by_string = {om.paragraph_string(p): p for p in paras}
        chunks = [SimpleNamespace(section=by_string[e].section, char_start=by_string[e].char_start, char_end=by_string[e].char_end)
                  for e in ref["evidence"]]  # a perfect retriever: one chunk per gold paragraph or caption
        retrieved[qid] = {"answer": ref["answer"], "evidence": om.chunk_evidence(chunks, paras)}
        wrong[qid] = {"answer": "no idea", "evidence": [om.paragraph_string(paras[0])]}  # the abstract's paragraph only
    for predictions in (oracle, retrieved):
        out = om.evaluate(gold, predictions)
        assert out["Answer F1"] == pytest.approx(1.0) and out["Evidence F1"] == pytest.approx(1.0) and out["Missing predictions"] == 0
    bad = om.evaluate(gold, wrong)
    assert bad["Evidence F1"] < 0.3 and bad["Answer F1"] < 0.2
    # the same predictions through the per-question helper agree with evaluate()
    qid = next(iter(gold))
    s = om.score_question(gold[qid], retrieved[qid]["answer"], retrieved[qid]["evidence"])
    assert s.answer_f1 == pytest.approx(1.0) and s.evidence_f1 == pytest.approx(1.0)


@pytest.mark.skipif(not RAW.exists(), reason="raw Qasper dev split is not cached")
def test_the_port_agrees_with_load_references_on_the_real_file():
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    refs = om.load_references(RAW)
    assert len(refs) == sum(len(p["qas"]) for p in raw.values()) == 1005
    assert refs == {f"{pid}:{qid}": r for pid, p in raw.items() for qid, r in ((qa["question_id"], om.references_of(qa)) for qa in p["qas"])}
    only_text = om.load_references(RAW, text_evidence_only=True)
    assert all("FLOAT SELECTED" not in e for rs in only_text.values() for r in rs for e in r["evidence"])
