"""Unit tests for the eval metric helpers and the Qasper golden set."""

import json
from pathlib import Path

import pytest

from eval.metrics import answer_f1, is_relevant

GOLDEN_SET = Path(__file__).resolve().parents[2] / "eval" / "datasets" / "qasper_dev" / "golden_set.json"


class TestRetrievalMetrics:
    def test_a_chunk_matches_a_gold_passage_by_token_overlap(self):
        gold = ["the quick brown fox jumps over the lazy dog"]
        assert is_relevant(gold, "a quick brown fox jumps over a lazy dog")
        assert not is_relevant(gold, "unrelated text about databases")


class TestAnswerMetrics:
    def test_f1_partial_overlap(self):
        assert answer_f1("a large language model", "language model") == pytest.approx(0.8)

    def test_f1_no_overlap(self):
        assert answer_f1("cats", "dogs") == 0.0


@pytest.mark.skipif(not GOLDEN_SET.exists(), reason="golden set not built")
class TestGoldenSet:
    def test_schema_and_counts(self):
        data = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
        questions = data["questions"]
        assert data["n_questions"] == len(questions)
        for q in questions:
            assert q["gold_answers"] and q["gold_answer"] == q["gold_answers"][0]
            assert bool(q["gold_evidence"]) == q["answerable"]
