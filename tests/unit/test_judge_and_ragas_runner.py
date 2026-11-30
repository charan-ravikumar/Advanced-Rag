"""eval/judge_core.py and eval/run_ragas.py with a FAKE judge and scorer: cache key, cached calls, retries, usage, what is scored and how it is
summarised. No ragas, no network."""

import ast
import asyncio
import json
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

import eval.run_ragas as rr
from eval.disk_cache import DiskCache
from eval.judge_core import (
    CachingJudge,
    JudgeError,
    JudgeQuotaExhausted,
    JudgeRateLimited,
    JudgeSettings,
    JudgeStats,
    RawJudgeResult,
    judge_cache_key,
    parse_reply,
)

SETTINGS = JudgeSettings(model="judge-model", temperature=0.0, max_output_tokens=4096)


class Verdict(BaseModel):
    verdict: int


class Other(BaseModel):
    verdict: int
    reason: str


@pytest.fixture(autouse=True)
def _fast_environment_probes(monkeypatch):
    monkeypatch.setattr("utils.fingerprint.code_fingerprint", lambda *a, **k: "f" * 64)
    monkeypatch.setattr("eval.run_retrieval_eval.hardware_info", lambda: {"stub": True})


class FakeRaw:
    """An async raw judge: returns canned JSON, counts calls, can fail on chosen call numbers."""

    def __init__(self, replies=None, fail_on=None, tokens=(100, 20, 50)):
        self.replies, self.fail_on, self.tokens, self.calls = replies or [], dict(fail_on or {}), tokens, []

    async def __call__(self, prompt, response_model):
        self.calls.append(prompt)
        n = len(self.calls)
        if n in self.fail_on:
            raise self.fail_on[n]
        text = self.replies[n - 1] if n - 1 < len(self.replies) else json.dumps({"verdict": 1})
        return RawJudgeResult(text=text, prompt_tokens=self.tokens[0], output_tokens=self.tokens[1], thinking_tokens=self.tokens[2], finish_reason="STOP")


def judge(raw, tmp_path, metric="faithfulness", version="0.4.4", settings=SETTINGS, stats=None, **kw):
    stats = stats or JudgeStats()
    return CachingJudge(raw, DiskCache(tmp_path / "jc"), settings, metric, version, stats, sleep=kw.pop("sleep", lambda s: None), **kw), stats


# ---- the cache key ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change", [dict(settings=JudgeSettings("other-model")), dict(settings=JudgeSettings("judge-model", temperature=0.2)),
                                    dict(settings=JudgeSettings("judge-model", max_output_tokens=2048)), dict(metric="answer_relevancy"), dict(ragas_version="0.4.5"),
                                    dict(prompt="another prompt"), dict(response_model=Other)])
def test_every_ingredient_changes_the_judge_cache_key(change):
    base = dict(settings=SETTINGS, metric="faithfulness", ragas_version="0.4.4", prompt="p", response_model=Verdict)
    assert judge_cache_key(**{**base, **change}) != judge_cache_key(**base)
    assert judge_cache_key(**base) == judge_cache_key(**dict(base))


# ---- caching ------------------------------------------------------------------------------------------------------------------------

def test_a_second_identical_call_is_served_from_the_disk_cache_even_by_a_new_judge_object(tmp_path):
    raw = FakeRaw()
    j, stats = judge(raw, tmp_path)
    assert asyncio.run(j.agenerate("prompt", Verdict)).verdict == 1 and len(raw.calls) == 1
    assert j.generate("prompt", Verdict).verdict == 1 and len(raw.calls) == 1 and stats.usage("faithfulness").cache_hits == 1
    j2, stats2 = judge(raw, tmp_path)  # a later session: new objects, same directory
    assert j2.generate("prompt", Verdict).verdict == 1 and len(raw.calls) == 1 and stats2.usage("faithfulness").cache_hits == 1 and stats2.total_calls == 0


@pytest.mark.parametrize("kw", [dict(metric="answer_relevancy"), dict(version="0.4.5"), dict(settings=JudgeSettings("another-judge"))])
def test_changing_the_metric_the_ragas_version_or_the_judge_is_a_cache_miss(tmp_path, kw):
    raw = FakeRaw()
    judge(raw, tmp_path)[0].generate("prompt", Verdict)
    judge(raw, tmp_path, **kw)[0].generate("prompt", Verdict)
    assert len(raw.calls) == 2  # the first verdict was NOT reused for another metric, ragas version or judge


def test_a_different_response_schema_for_the_same_prompt_is_a_miss(tmp_path):
    raw = FakeRaw([json.dumps({"verdict": 1}), json.dumps({"verdict": 0, "reason": "x"})])
    j, _ = judge(raw, tmp_path)
    j.generate("prompt", Verdict)
    assert j.generate("prompt", Other).reason == "x" and len(raw.calls) == 2


def test_only_valid_replies_are_cached_and_invalid_ones_are_retried(tmp_path):
    raw = FakeRaw(["not json at all", json.dumps({"verdict": 1})])
    j, stats = judge(raw, tmp_path)
    assert j.generate("prompt", Verdict).verdict == 1 and len(raw.calls) == 2 and stats.usage("faithfulness").retries == 1
    assert len(DiskCache(tmp_path / "jc")) == 1  # the invalid reply was never stored
    judge(raw, tmp_path)[0].generate("prompt", Verdict)
    assert len(raw.calls) == 2


def test_a_judge_that_never_gives_a_usable_reply_raises_after_the_attempts_and_caches_nothing(tmp_path):
    raw = FakeRaw(["", "```", '{"verdict": "x"}', "{}"])
    j, _ = judge(raw, tmp_path, max_attempts=4)
    with pytest.raises(JudgeError, match="no usable reply after 4 attempts"):
        j.generate("prompt", Verdict)
    assert len(raw.calls) == 4 and len(DiskCache(tmp_path / "jc")) == 0


def test_a_reply_wrapped_in_a_code_fence_parses():
    assert parse_reply('```json\n{"verdict": 1}\n```', Verdict).verdict == 1
    with pytest.raises(JudgeError, match="empty"):
        parse_reply("  ", Verdict)


def test_a_damaged_cache_entry_is_a_miss(tmp_path):
    raw = FakeRaw()
    j, _ = judge(raw, tmp_path)
    key = j.key("prompt", Verdict)
    DiskCache(tmp_path / "jc").set(key, {"text": "garbage"})
    assert j.generate("prompt", Verdict).verdict == 1 and len(raw.calls) == 1


# ---- quota ------------------------------------------------------------------------------------------------------------------------------

def test_a_per_minute_429_is_waited_out_with_the_delay_the_api_named_and_then_succeeds(tmp_path):
    slept = []
    raw = FakeRaw(fail_on={1: JudgeRateLimited(12.0)})
    j, stats = judge(raw, tmp_path, sleep=slept.append)
    assert j.generate("prompt", Verdict).verdict == 1 and slept == [13.0] and stats.usage("faithfulness").retries == 1 and len(raw.calls) == 2


def test_a_judge_that_stays_rate_limited_is_a_clean_quota_exhaustion_not_a_crash(tmp_path):
    raw = FakeRaw(fail_on={i: JudgeRateLimited(1.0) for i in range(1, 10)})
    j, _ = judge(raw, tmp_path, max_attempts=3)
    with pytest.raises(JudgeQuotaExhausted, match="rate limited"):
        j.generate("prompt", Verdict)
    assert len(DiskCache(tmp_path / "jc")) == 0


def test_the_session_call_budget_stops_before_a_network_call_but_cached_replies_stay_free(tmp_path):
    raw = FakeRaw()
    stats = JudgeStats(max_calls=2)
    j, _ = judge(raw, tmp_path, stats=stats)
    j.generate("a", Verdict)
    j.generate("b", Verdict)
    with pytest.raises(JudgeQuotaExhausted, match="budget"):
        j.generate("c", Verdict)
    assert len(raw.calls) == 2 and j.generate("a", Verdict).verdict == 1  # cached: allowed even after the budget


def test_a_daily_quota_error_propagates_and_is_not_cached(tmp_path):
    raw = FakeRaw(fail_on={1: JudgeQuotaExhausted("per-day limit")})
    j, _ = judge(raw, tmp_path)
    with pytest.raises(JudgeQuotaExhausted, match="per-day"):
        j.generate("prompt", Verdict)
    assert len(DiskCache(tmp_path / "jc")) == 0


def test_usage_is_accumulated_per_metric_from_the_replies(tmp_path):
    raw = FakeRaw(tokens=(100, 20, 50))
    stats = JudgeStats()
    judge(raw, tmp_path, "faithfulness", stats=stats)[0].generate("a", Verdict)
    judge(raw, tmp_path, "faithfulness", stats=stats)[0].generate("b", Verdict)
    judge(raw, tmp_path, "answer_relevancy", stats=stats)[0].generate("a", Verdict)
    d = stats.as_dict()
    assert d["faithfulness"]["calls"] == 2 and d["faithfulness"]["prompt_tokens"] == 200 and d["faithfulness"]["thinking_tokens"] == 100
    assert d["answer_relevancy"]["calls"] == 1 and d["_total_network_calls"] == 3


# ---- the RAGAS runner (pure parts) ----------------------------------------------------------------------------------------------------

def row(qid, baseline, mode="long", *, abstained=False, answerable=True, errors=(), paper="p"):
    return {"question_id": qid, "paper_id": paper, "baseline": baseline, "arm": f"{baseline}_{mode}", "mode": mode, "answerable": answerable,
            "abstained": abstained, "errors": list(errors), "answer": "Red and green. [S1]", "question": "Which?",
            "used_sources": [{"label": "S1", "text": "passage"}]}


GOLD = {q: {"references": [{"type": "yes_no", "answer": "Yes", "evidence": ["e"]}, {"type": "extractive", "answer": "red green", "evidence": ["e"]}]} for q in "abc"}


def test_answer_metrics_cover_given_answers_and_context_metrics_cover_answerable_questions():
    rows = [row("a", "B1"), row("b", "B1", abstained=True), row("c", "B1", answerable=False), row("a", "B1", "short"), row("a", "B0"),
            row("b", "B4", errors=["invalid_output"])]
    items = {(i["baseline"], i["question_id"]): i for i in rr.build_items(rows, GOLD)}
    assert set(items) == {("B1", "a"), ("B1", "b"), ("B1", "c"), ("B4", "b")}
    assert items[("B1", "a")]["metrics"] == ["Faithfulness", "AnswerRelevancy", "ContextPrecision", "ContextRecall"]
    assert items[("B1", "b")]["metrics"] == ["ContextPrecision", "ContextRecall"] == items[("B4", "b")]["metrics"]
    assert items[("B1", "c")]["metrics"] == ["Faithfulness", "AnswerRelevancy"]
    assert items[("B1", "a")]["answer"] == "Red and green." and items[("B1", "a")]["reference"] == "red green"


def test_the_summary_gives_each_arm_its_means_and_paired_differences_on_shared_questions():
    class Scorer:
        def score_all(self, items, *, log):
            return [{m: (1.0 if i["baseline"] == "B1k10" else 0.5) for m in i["metrics"]} for i in items], [{"item": 0, "metric": "Faithfulness", "error": "x"}]

    rows = [row(q, b, paper=q) for q in "abc" for b in ("B1", "B1k10")]
    scored, errors = rr.run(rr.build_items(rows, GOLD), Scorer(), log=lambda m: None)
    assert errors == [{"question_id": "a", "baseline": "B1", "metric": "Faithfulness", "error": "x"}]
    summary = rr.summarize(scored)
    assert summary["arms"]["B1"]["Faithfulness"]["value"] == 0.5 and summary["arms"]["B4"]["Faithfulness"]["value"] is None
    diff = summary["paired_differences"]["B1k10 - B1 | ContextRecall"]
    assert diff["value"] == 0.5 and diff["n"] == 3


def test_ragas_claims_rows_name_the_run_the_arm_and_the_judge_and_parse():
    from eval.app_results import parse_claims_log

    config = {"ragas_version": "0.4.4", "code_fingerprint": "f" * 64, "judge": {"model": "j"}, "source_run": {"folder": "src", "generator": {"model": "g"}}}
    summary = {"arms": {"B1": {"Faithfulness": {"value": 0.5, "ci_low": 0.4, "ci_high": 0.6, "n": 3, "n_papers": 2}, "ContextRecall": {"value": None}}}}
    (line,) = rr.claims_rows("folder", config, summary)
    (parsed,) = parse_claims_log(line)
    assert "B1 RAGAS Faithfulness" in parsed["metric"] and parsed["run_folders"] == ["runs/gen/folder"] and "UNCALIBRATED" in parsed["scope_note"]


def test_every_ragas_entry_point_disables_ragas_analytics_before_any_non_standard_library_import():
    for name in ("run_ragas.py", "ragas_adapter.py"):
        tree = ast.parse((Path(__file__).resolve().parents[2] / "eval" / name).read_text(encoding="utf-8"))

        def third_party(node):
            mods = [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            return any(m.split(".")[0] not in sys.stdlib_module_names for m in mods)

        first = next(i for i, n in enumerate(tree.body) if isinstance(n, (ast.Import, ast.ImportFrom)) and third_party(n))
        setdefaults = [i for i, n in enumerate(tree.body) if isinstance(n, ast.Expr) and "RAGAS_DO_NOT_TRACK" in ast.dump(n)]
        assert setdefaults and setdefaults[0] < first, name


def test_the_configured_judge_is_a_different_family_from_the_generator():
    from config import cfg
    from rag_core.config import RagConfig

    rc = RagConfig.from_config(cfg)
    assert rc.judge["model"] == "gemini-4-argon" and rc.primary_model == "claude-sonnet-5-5"
