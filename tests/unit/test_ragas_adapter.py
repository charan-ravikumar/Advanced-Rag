"""eval/ragas_adapter.py against the REAL ragas 0.4.4 collections metrics, with a fake judge and a fake embedder (no network, no keys).

Runs only where ragas is installed (the evaluation venv); in the main venv the whole module is skipped:

    & "$env:LOCALAPPDATA\\advrag\\venv_eval\\Scripts\\python.exe" -m pytest tests/unit/test_ragas_adapter.py -p no:cacheprovider -q -o addopts=""
"""

import json

import pytest

pytest.importorskip("ragas", reason="ragas is installed only in the evaluation venv (venv_eval)")

from ragas.embeddings.base import BaseRagasEmbedding  # noqa: E402
from ragas.llms.base import InstructorBaseRagasLLM  # noqa: E402

from eval.disk_cache import DiskCache  # noqa: E402
from eval.judge_core import CachingJudge, JudgeSettings, JudgeStats, RawJudgeResult  # noqa: E402
from eval.ragas_adapter import RagasScorer, make_minilm_embedding, make_ragas_llm, package_version  # noqa: E402

SETTINGS = JudgeSettings(model="judge-model", temperature=0.0, max_output_tokens=4096)


class FakeEmbedder:
    """encode_query like the local sentence embedder: a deterministic vector from character counts."""

    def encode_query(self, text):
        return [float(text.lower().count(c)) for c in "aeiou"] + [float(len(text) % 7)]


class FakeRaw:
    def __init__(self, verdicts=(1, 0), noncommittal=0):
        self.verdicts, self.noncommittal, self.calls = verdicts, noncommittal, []

    async def __call__(self, prompt, response_model):
        name = response_model.__name__
        self.calls.append(name)
        if name == "StatementGeneratorOutput":
            body = {"statements": [f"statement {i}" for i in range(len(self.verdicts))]}
        elif name == "NLIStatementOutput":
            body = {"statements": [{"statement": f"statement {i}", "reason": "because", "verdict": v} for i, v in enumerate(self.verdicts)]}
        elif name == "AnswerRelevanceOutput":
            body = {"question": "What does the attention mechanism compute?", "noncommittal": self.noncommittal}
        else:
            raise AssertionError(f"unexpected response model {name}")
        return RawJudgeResult(text=json.dumps(body), prompt_tokens=100, output_tokens=10, thinking_tokens=5, finish_reason="STOP")


def scorer(tmp_path, raw, stats=None):
    stats = stats or JudgeStats()
    return RagasScorer(raw, DiskCache(tmp_path / "jc"), SETTINGS, stats, make_minilm_embedding(FakeEmbedder()), version=package_version("ragas"),
                       sleep=lambda s: None, concurrency=4), stats


def item(metrics=("Faithfulness", "AnswerRelevancy"), question="What does the attention mechanism compute?"):
    return {"metrics": list(metrics), "question": question, "answer": "Attention computes a weighted sum of values.", "contexts": ["Passage one.", "Passage two."],
            "reference": "a weighted sum"}


def test_the_adapter_objects_are_what_the_collections_metrics_require(tmp_path):
    judge = CachingJudge(FakeRaw(), DiskCache(tmp_path / "x"), SETTINGS, "m", "v", JudgeStats())
    assert isinstance(make_ragas_llm(judge), InstructorBaseRagasLLM) and isinstance(make_minilm_embedding(FakeEmbedder()), BaseRagasEmbedding)
    assert package_version("ragas") == "0.4.4" and package_version("not-a-package-xyz") is None
    assert set(scorer(tmp_path, FakeRaw())[0].metrics) == {"Faithfulness", "AnswerRelevancy", "ContextPrecision", "ContextRecall"}


def test_faithfulness_is_the_share_of_supported_statements_and_relevancy_is_the_cosine_to_the_generated_question(tmp_path):
    raw = FakeRaw(verdicts=(1, 0))
    s, stats = scorer(tmp_path, raw)
    (out,), errors = s.score_all([item()])
    assert errors == [] and out["Faithfulness"] == pytest.approx(0.5) and out["AnswerRelevancy"] == pytest.approx(1.0)
    assert sorted(raw.calls) == ["AnswerRelevanceOutput", "NLIStatementOutput", "StatementGeneratorOutput"]
    assert stats.as_dict()["faithfulness"]["calls"] == 2
    again, _ = scorer(tmp_path, raw)[0].score_all([item()])
    assert again == [out] and len(raw.calls) == 3  # every judge reply came from the disk cache


def test_a_metric_the_judge_cannot_answer_is_none_with_an_error_and_the_others_are_scored(tmp_path):
    class Broken(FakeRaw):
        async def __call__(self, prompt, response_model):
            if response_model.__name__ == "AnswerRelevanceOutput":
                return RawJudgeResult(text="nonsense")
            return await super().__call__(prompt, response_model)

    (out,), errors = scorer(tmp_path, Broken())[0].score_all([item()])
    assert out["AnswerRelevancy"] is None and out["Faithfulness"] == pytest.approx(0.5) and [e["metric"] for e in errors] == ["AnswerRelevancy"]


def test_context_precision_and_recall_run_against_the_reference(tmp_path):
    class Context(FakeRaw):
        async def __call__(self, prompt, response_model):
            self.calls.append(response_model.__name__)
            fields = response_model.model_fields
            if "classifications" in fields:
                body = {"classifications": [{"statement": "a weighted sum", "reason": "r", "attributed": 1}]}
            else:
                body = {"reason": "r", "verdict": 1}
            return RawJudgeResult(text=json.dumps(body))

    (out,), errors = scorer(tmp_path, Context())[0].score_all([item(("ContextPrecision", "ContextRecall"))])
    assert errors == [] and out["ContextRecall"] == pytest.approx(1.0) and out["ContextPrecision"] == pytest.approx(1.0)


def test_the_local_embedding_wrapper_returns_plain_float_lists_sync_and_async():
    import asyncio

    emb = make_minilm_embedding(FakeEmbedder())
    assert emb.embed_text("Hello") == FakeEmbedder().encode_query("Hello") and all(isinstance(x, float) for x in emb.embed_text("Hello"))
    assert asyncio.run(emb.aembed_text("Hello")) == emb.embed_text("Hello")
