"""The data side and drivers of the single final evaluation, on a SYNTHETIC Qasper-format file. The official test set is never read here."""

import json

import pytest

from eval import final_test, heldout
from scripts import final_run


def _answer(**kw):
    base = {"unanswerable": False, "extractive_spans": [], "yes_no": None, "free_form_answer": "", "evidence": [], "highlighted_evidence": []}
    return {"answer": base | kw, "annotation_id": "a", "worker_id": "w"}


PARA1, PARA2 = "The model is trained with a learning rate of 0.001 for ten epochs.", "Results improve by two points on the benchmark."


def raw_file():
    paper = {"title": "A Paper", "abstract": "An abstract.", "full_text": [{"section_name": "Intro", "paragraphs": [PARA1, PARA2]}], "figures_and_tables": [],
             "qas": [
                 {"question": "What learning rate?", "question_id": "q1", "answers": [_answer(free_form_answer="0.001", evidence=[PARA1])]},
                 {"question": "Who funded it?", "question_id": "q2", "answers": [_answer(unanswerable=True)]},
                 {"question": "Is it better?", "question_id": "q3", "answers": [_answer(yes_no=True, evidence=[PARA2]), _answer(unanswerable=True)]},
             ]}
    return {"1234.5678": paper}


def test_derive_builds_the_corpus_the_golden_set_and_the_official_references():
    d = final_test.derive(raw_file())
    assert set(d["corpus"]) == {"1234.5678"} and "qas" not in d["corpus"]["1234.5678"]
    flags = {q["id"]: q["answerability"] for q in d["golden"]["questions"]}
    assert flags == {"1234.5678:q1": "answerable", "1234.5678:q2": "unanswerable", "1234.5678:q3": "disputed"}
    assert d["references"]["1234.5678:q1"] == [{"answer": "0.001", "evidence": [PARA1], "type": "abstractive"}]
    assert d["references"]["1234.5678:q2"][0]["answer"] == "Unanswerable"


def test_derived_files_round_trip_and_a_changed_file_is_refused(tmp_path):
    source = tmp_path / "test.json"
    source.write_text(json.dumps(raw_file()), encoding="utf-8")
    info = final_test.write_derived(source, raw_file(), directory=tmp_path / "private")
    assert info["questions"] == 3 and info["papers"] == 1 and set(info["files_sha256"]) == set(final_test.FILES)
    loaded = final_test.load_private(tmp_path / "private")
    assert len(loaded["golden"]["questions"]) == 3 and loaded["info"]["test_file_sha256"] == info["test_file_sha256"]
    (tmp_path / "private" / "references.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since it was derived"):
        final_test.load_private(tmp_path / "private")


def test_nothing_is_loaded_before_prepare(tmp_path):
    with pytest.raises(SystemExit, match="prepare"):
        final_test.load_private(tmp_path)


def test_prepare_refuses_without_the_confirmation_and_never_derives(tmp_path, monkeypatch):
    monkeypatch.setattr(final_test, "frozen_code_check", lambda: {"frozen_fingerprint": "x", "commit": "c", "added": [], "modified": []})
    monkeypatch.setattr(heldout, "data_dir", lambda: tmp_path / "held")
    with pytest.raises(SystemExit, match="final"):
        final_test.prepare(confirmed=False, directory=tmp_path / "private")
    assert not (tmp_path / "private").exists()


def test_the_frozen_code_check_refuses_changed_or_deleted_frozen_files(monkeypatch):
    freeze = json.loads(heldout.FREEZE_FILE.read_text(encoding="utf-8"))
    monkeypatch.setattr(final_test, "fingerprint_at", lambda rev: freeze["code_fingerprint"])
    monkeypatch.setattr(final_test, "_git", lambda *a: "abc123\n")
    monkeypatch.setattr(final_test, "changed_since", lambda rev: {"added": ["eval/new.py"], "modified": ["rag/retriever.py"], "deleted": []})
    with pytest.raises(SystemExit, match="rag/retriever.py"):
        final_test.frozen_code_check()
    monkeypatch.setattr(final_test, "changed_since", lambda rev: {"added": ["eval/new.py"], "modified": ["tests/unit/test_heldout.py"], "deleted": []})
    assert final_test.frozen_code_check()["added"] == ["eval/new.py"]
    monkeypatch.setattr(final_test, "fingerprint_at", lambda rev: "0" * 64)
    with pytest.raises(SystemExit, match="reproduces"):
        final_test.frozen_code_check()


def test_the_final_arms_are_the_frozen_arms_on_the_test_collections():
    frozen = json.loads((final_run.ROOT / "eval" / "final_freeze.json").read_text(encoding="utf-8"))["frozen_configuration"]["arm"]
    arms = final_run.final_arms()
    assert arms["R4"].backend == "test416_frozen" and arms["R0"].backend == "test416_minilm_raw"
    assert {k: v for k, v in arms["R4"].__dict__.items() if k != "backend"} == {k: v for k, v in frozen.items() if k != "backend"}
    assert arms["R0"].transform is None and not arms["R0"].rerank and not arms["R4"].rerank


def test_public_rows_carry_no_text_from_the_test_set():
    row = {"question_id": "p:q", "question": "secret?", "answer": "secret", "short_answer": "secret", "claims": [{"text": "secret"}], "used_sources": [{"text": "secret"}],
           "metrics": {"AnswerF1": 0.5}, "judge": {"claims": [{"claim": 1, "reason": "secret"}], "cost_usd": 0.01},
           "transformed_query": {"text": "secret passage", "role": "document", "failed": False, "reason": None}}
    out = final_run.public_rows([row])[0]
    assert "secret" not in json.dumps(out) and out["metrics"] == {"AnswerF1": 0.5} and out["judge"]["claims_judged"] == 1
    assert len(out["transformed_query"]["sha256"]) == 64


def test_every_test_question_is_selected_disputed_ones_included():
    golden = final_test.derive(raw_file())["golden"]["questions"]
    chosen = final_run.select_test_questions(golden)
    assert [q["answerability"] for q in chosen] == ["answerable", "unanswerable", "disputed"]
    pilot = final_run.select_test_questions(golden, 2)
    assert len(pilot) == 2 and any(not q["answerable"] for q in pilot)
