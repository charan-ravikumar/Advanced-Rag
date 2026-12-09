"""eval/run_baseline_eval.py and eval/baseline_metrics.py with a fake gateway and a fake judge: no network, no store, no credential."""

import json

import pytest

from eval import baseline_metrics as bm
from eval import run_baseline_eval as run
from eval.disk_cache import DiskCache
from eval.judge_core import CachingJudge, JudgeSettings, JudgeStats, RawJudgeResult
from rag_core.config import RagConfig
from rag_core.gateway import Delta, Final, LLMGateway
from rag_core.prompt_store import LocalPromptStore
from rag_core.prompts import INSUFFICIENT_CONTEXT
from tests.unit.rag_core_fakes import answer_json


def row(qid, answerable, abstained, paper="p", **extra):
    return {"question_id": qid, "paper_id": paper, "answerable": answerable, "abstained": abstained, "baseline": "B1", "mode": "short",
            "answer": "x", "metrics": {}, "counts": {}} | extra


def test_abstention_metrics_by_hand():
    rows = [row("u1", False, True, "a"), row("u2", False, False, "b"), row("a1", True, True, "a"), row("a2", True, False, "b"),
            row("a3", True, False, "c"), row("a4", True, False, "c")]
    m = bm.abstention_metrics(rows)
    assert m["abstention_recall"]["value"] == 0.5 and m["abstention_recall"]["n"] == 2
    assert m["false_abstention_rate"]["value"] == 0.25 and m["false_abstention_rate"]["n"] == 4
    assert m["abstention_precision"]["value"] == 0.5 and m["abstention_f1"]["value"] == 0.5 and m["balanced_accuracy"] == 0.625
    assert m["abstention_recall"]["ci_low"] <= 0.5 <= m["abstention_recall"]["ci_high"]
    assert bm.abstention_metrics(rows) == m  # seeded


def test_an_empty_denominator_gives_none_not_zero():
    m = bm.abstention_metrics([row("a", True, False)])
    assert m["abstention_recall"]["value"] is None and "balanced_accuracy" not in m
    only = bm.abstention_metrics([row("a", True, True)])  # B4: no unanswerable question, so precision and F1 are undefined, not 0
    assert only["abstention_precision"]["value"] is None and only["abstention_f1"]["value"] is None


def test_determinism_is_claimed_only_when_everything_agrees():
    a = [row("q1", True, False, metrics={"AnswerF1": 1.0}), row("q2", True, False, metrics={"AnswerF1": 0.0})]
    assert bm.determinism(a, [dict(r) for r in a])["deterministic"] is True
    b = [dict(a[0]), a[1] | {"answer": "y"}]
    report = bm.determinism(a, b)
    assert report["deterministic"] is False and report["cells"]["B1_short"]["identical_answer_text"] == 1
    assert bm.determinism(a[:1], a)["deterministic"] is False  # the repeat has a row the first run lacks


def ref(answer="red green", evidence=("The colours are red and green.",)):
    return {"type": "extractive", "answer": answer, "evidence": list(evidence), "n_evidence_not_retrievable": 0}


QUESTIONS = [{"id": "a", "paper_id": "p1", "question": "Which colours?", "answerable": True, "references": [ref()]},
             {"id": "u", "paper_id": "p2", "question": "Which year?", "answerable": False, "references": [{"type": "unanswerable", "answer": None}]}]


def test_selection_takes_unanswerable_questions_from_test_but_never_an_answerable_one():
    golden = QUESTIONS + [{"id": "t_ans", "paper_id": "p3", "question": "q", "answerable": True, "references": [ref()]},
                          {"id": "t_un", "paper_id": "p3", "question": "q", "answerable": False, "references": []}]
    split = {"dev": ["a", "u"], "test": ["t_ans", "t_un"]}
    assert [q["id"] for q in run.select_questions(golden, split)] == ["a", "t_un", "u"]
    assert [q["id"] for q in run.select_questions(golden, split, limit=2)] == ["a", "u"]


class FakeProvider:
    name, model = "snowflake_sql", "claude-sonnet-5-5"

    def __init__(self):
        self.calls = []

    def stream(self, messages, *, timeout_s, max_output_tokens, temperature, response_schema=None):
        self.calls.append(messages)
        user = messages[-1]["content"]
        if "Which year" in user:
            text = INSUFFICIENT_CONTEXT if response_schema is None else json.dumps({"status": "insufficient_context", "claims": []})
        elif response_schema is not None:
            text = answer_json(("The colours are red and green.", ["S1"]))
        else:
            text = "red green"
        yield Delta(text)
        yield Final("stop", 100, 10)


async def fake_judge(prompt, model):
    if model is run.Correctness:
        return RawJudgeResult(json.dumps({"verdict": "correct"}), 50, 5)
    return RawJudgeResult(json.dumps({"claims": [{"claim": 1, "supported": True, "supported_by_cited": False}]}), 50, 5)


def evaluate(tmp_path, provider):
    generator = run.Generator(LLMGateway([provider]), RagConfig(), DiskCache(tmp_path / "gen"), LocalPromptStore(), "v1")
    settings, stats, cache = JudgeSettings(model="gemini-4-argon"), JudgeStats(), DiskCache(tmp_path / "judge")
    judges = {m: CachingJudge(fake_judge, cache, settings, m, "t", stats) for m in ("correctness", "support")}
    hit = run.oracle_context("p1", [ref()], [_paragraph("The colours are red and green.")]).hits
    prices = {"claude-sonnet-5-5": {"input": 1.0, "output": 1.0}, "gemini-4-argon": {"input": 1.0, "output": 1.0}}
    return run.evaluate(QUESTIONS, lambda q: hit, lambda q: hit, generator, judges, prices, workers=2, log=lambda m: None)


def _paragraph(text):
    from types import SimpleNamespace

    return SimpleNamespace(text=text, section="S", section_idx=0, para_idx=0)


def test_the_runner_covers_every_baseline_scores_judges_and_resumes_from_its_cache(tmp_path):
    provider = FakeProvider()
    session = evaluate(tmp_path, provider)
    arms = sorted((r["arm"], r["question_id"]) for r in session["rows"])
    assert arms == [("B0_short", "a"), ("B0_short", "u"), ("B1_long", "a"), ("B1_long", "u"), ("B1_short", "a"), ("B1_short", "u"),
                    ("B1k10_long", "a"), ("B1k10_long", "u"), ("B1k10_short", "a"), ("B1k10_short", "u"), ("B4_long", "a"), ("B4_short", "a")]
    assert session["expected"] == 12 and not session["generation_failures"] and not session["judge_failures"]
    b0 = next(c for c in provider.calls if "NOT given the paper" in c[0]["content"])
    assert "<source" not in b0[1]["content"]
    summary = run.summarize(session)
    cells = summary["cells"]
    assert cells["B1_short"]["answerable"]["AnswerF1"]["value"] == 1.0 and cells["B1_short"]["answerable"]["JudgeCorrect"]["value"] == 1.0
    assert cells["B1_short"]["abstention"]["abstention_recall"]["value"] == 1.0 and cells["B1_short"]["abstention"]["false_abstention_rate"]["value"] == 0.0
    assert cells["B4_long"]["abstention"]["abstention_recall"]["value"] is None
    assert cells["B1_long"]["citation_label_validity_pooled"]["value"] == 1.0 and cells["B1_long"]["claim_supported_pooled"]["value"] == 1.0
    assert cells["B1_long"]["claim_supported_by_cited_pooled"]["value"] == 0.0 and summary["cost_usd"]["judge"] > 0
    calls = len(provider.calls)
    again = evaluate(tmp_path, provider)
    assert len(provider.calls) == calls and all(r["from_cache"] for r in again["rows"])
    assert bm.determinism(session["rows"], again["rows"])["deterministic"]


def test_claims_come_only_from_a_complete_run_and_are_labelled(tmp_path):
    session = evaluate(tmp_path, FakeProvider())
    config = {"generator": {"model": "g"}, "judge": {"model": "j"},
              "questions": {"answerable_dev": 1, "unanswerable": 1, "unanswerable_from_old_test_split": 0}}
    lines = run.claims_rows("folder", "f" * 64, config, run.summarize(session), "; note")
    assert lines and all(line.startswith("| DEV/EXPLORATORY ") and "runs/gen/folder" in line and "n=" in line for line in lines)
    from eval.app_results import parse_claims_log

    parsed = parse_claims_log("\n".join(lines))
    assert len(parsed) == len(lines) and all(p["run_folders"] == ["runs/gen/folder"] and p["code_fingerprint"] == "f" * 64 for p in parsed)
    assert any("citation label validity" in line for line in lines) and not any("B4 short: abstention recall" in line for line in lines)


def test_a_judge_reply_that_skips_a_claim_is_rejected():
    r = row("a", True, False, mode="long", claims=[{}, {}])
    with pytest.raises(run.JudgeError):
        run.apply_verdict(r, "support", run.Support(claims=[run.ClaimVerdict(claim=1, supported=True, supported_by_cited=True)]))


def test_judged_correct_counts_an_abstention_as_wrong_and_pairs_are_compared_on_shared_questions(tmp_path):
    session = evaluate(tmp_path, FakeProvider())
    summary = run.summarize(session)
    assert summary["cells"]["B1_short"]["answerable"]["JudgeCorrect_all"]["value"] == 1.0
    diff = summary["paired_differences"]["B4 - B1 | short | JudgeCorrect_all | answerable"]
    assert diff["value"] == 0.0 and diff["n"] == 1
    r = run.build_row(QUESTIONS[0], "B1", "short", [], run.AnswerResult(question="q", mode="short", answer="no", abstained=True), False, {})
    assert r["metrics"]["JudgeCorrect_all"] == 0.0 and r["table_evidence"] is False


def test_the_repeat_sample_is_seeded_keeps_unanswerable_questions_and_compares_on_what_it_covers():
    pool = [{"id": f"a{i:02}", "answerable": True} for i in range(40)] + [{"id": f"u{i:02}", "answerable": False} for i in range(10)]
    sample = run.sample_questions(pool, 10)
    assert sample == run.sample_questions(pool, 10) and len(sample) == 10 and sum(not q["answerable"] for q in sample) == 2
    first = [row("q1", True, False, metrics={"AnswerF1": 1.0}), row("q2", True, False, metrics={"AnswerF1": 0.0})]
    report = bm.determinism(first, [dict(first[0])])
    assert report["deterministic"] is True and report["only_in_first"] == 1


def test_the_cache_key_changes_with_the_claims_schema_and_the_wide_arm_gets_ten_passages(tmp_path, monkeypatch):
    generator = run.Generator(LLMGateway([FakeProvider()]), RagConfig(), DiskCache(tmp_path), LocalPromptStore(), "v1")
    before = generator.key("B1", "long", "q", "h", "p")
    assert generator.config_for("B1k10").top_k == 10 and generator.config_for("B1").top_k == 5 and generator.key("B1k10", "long", "q", "h", "p") != before
    monkeypatch.setattr(run, "CLAIMS_SCHEMA_VERSION", "claims-next")
    assert generator.key("B1", "long", "q", "h", "p") != before


def test_retrieval_uses_the_service_arguments_without_the_reranker():
    seen = {}

    class Retriever:
        def retrieve(self, query, **kw):
            seen.update(kw)
            return run.AnswerResult(question="q", answer="") and type("R", (), {"hits": []})()

    cfg = RagConfig()
    run.build_retrieve(Retriever(), cfg, 10)({"question": "q", "paper_id": "p"})
    assert seen["top_k"] == 10 and seen["rerank"] is False and seen["candidate_k"] == cfg.candidate_k and seen["doc_ids"] == ["p"]
    assert (seen["rrf_k"], seen["vector_weight"], seen["lexical_weight"]) == (cfg.rrf_k, cfg.vector_weight, cfg.lexical_weight)


# ---- Qasper's official Answer-F1 / Evidence-F1 in the cell summary and in the runner (eval/official_metrics.py) ----------------------------------

def _official_row(qid, answerable, f1, atype, evidence=None, paper="p", mode="short"):
    return row(qid, answerable, False, paper, mode=mode, official_answer_type=atype,
               metrics={"OfficialAnswerF1": f1, "OfficialEvidenceF1": evidence, "OfficialEvidenceF1TextOnly": evidence})


def test_a_cell_summary_reports_the_official_metrics_over_every_row_unanswerable_included():
    rows = [_official_row("a1", True, 0.5, "extractive", paper="a"), _official_row("a2", True, 1.0, "boolean", paper="b"),
            _official_row("u1", False, 1.0, "none", paper="c")]
    cell = bm.summarize_cell(rows, "short")
    official = cell["official"]
    assert official["OfficialAnswerF1"]["value"] == pytest.approx(2.5 / 3) and official["OfficialAnswerF1"]["n"] == 3
    assert official["OfficialEvidenceF1"]["value"] is None and official["OfficialEvidenceF1"]["n"] == 0  # short answers carry no evidence
    by_type = official["OfficialAnswerF1_by_type"]
    assert by_type["extractive"]["value"] == 0.5 and by_type["boolean"]["value"] == 1.0 and by_type["none"]["value"] == 1.0
    assert by_type["abstractive"]["value"] is None
    assert cell["answerable"]["AnswerF1"]["n"] == 0  # the repository's own metric is a separate, unchanged block


def test_add_official_metrics_scores_the_rows_and_records_the_raw_file(tmp_path):
    paper = {"title": "T", "abstract": "abs", "full_text": [{"section_name": "Intro", "paragraphs": ["The colours are red and green."]}],
             "figures_and_tables": [], "qas": [
                 {"question_id": "a", "question": "Which?", "answers": [{"answer": {"unanswerable": False, "extractive_spans": ["red green"], "free_form_answer": "",
                                                                                     "yes_no": None, "evidence": ["The colours are red and green."],
                                                                                     "highlighted_evidence": []}}]},
                 {"question_id": "u", "question": "Year?", "answers": [{"answer": {"unanswerable": True, "extractive_spans": [], "free_form_answer": "",
                                                                                    "yes_no": None, "evidence": [], "highlighted_evidence": []}}]}]}
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"p": paper}), encoding="utf-8")
    sha = __import__("hashlib").sha256(raw.read_bytes()).hexdigest()
    rows = [row("p:a", True, False, short_answer="Red green [S1]", metrics={"AnswerF1": 1.0}),
            row("p:u", False, True, short_answer="", metrics={}),
            row("p:a", True, False, mode="long", answer="They are red and green [S1].", citations=["S1"], metrics={},
                used_sources=[{"label": "S1", "chunk_id": "c", "section": "Intro", "text": "The colours are red and green.", "rank": 1}]),
            row("p:zzz", True, False, short_answer="x", metrics={})]
    from eval.gold_spans import paragraph_index

    info = run.add_official_metrics(rows, raw, sha, lambda pid: paragraph_index(pid, paper))
    assert info["raw_dev"]["sha256"] == sha and "qasper_evaluator.py" in info["definition"]
    assert rows[0]["metrics"]["OfficialAnswerF1"] == 1.0 and rows[0]["metrics"]["AnswerF1"] == 1.0 and rows[0]["official_answer_type"] == "extractive"
    assert rows[1]["metrics"]["OfficialAnswerF1"] == 1.0  # an abstention on an unanswerable question is the right answer
    assert rows[2]["metrics"]["OfficialEvidenceF1"] == 1.0 and rows[2]["metrics"]["OfficialAnswerF1"] == pytest.approx(4 / 7)  # {they are red and green} vs {red green}: precision 2/5, recall 1
    assert rows[3]["metrics"]["OfficialAnswerF1"] is None  # no references for this id
    assert run.add_official_metrics([], tmp_path / "missing.json", sha, lambda pid: []).startswith("not computed")
    with pytest.raises(SystemExit, match="raw dev file"):
        run.add_official_metrics(rows, raw, "0" * 64, lambda pid: [])
