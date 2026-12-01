"""H1: the adaptive gate, the Retriever's use of it, tau selection and the decision rule. No model."""

from __future__ import annotations

import pytest

from eval.run_h1 import choose_tau, decide, paper_folds
from rag.rerank_gate import AdaptiveGate, fused_margin
from rag.retriever import Retriever


def test_margin():
    assert fused_margin([1.0, 0.75]) == pytest.approx(0.25)
    assert fused_margin([1.0]) is None
    assert fused_margin([]) is None


def test_gate_margin_and_budget():
    gate = AdaptiveGate(0.1, budget_ms=100)
    assert gate([1.0, 0.95], 10)
    assert not gate([1.0, 0.5], 10)
    assert not gate([1.0], 10)
    gate.observe(80)
    assert not gate([1.0, 0.95], 30)
    assert gate([1.0, 0.95], 20)
    assert AdaptiveGate(0.1)([1.0, 0.95], 1e9)


class _Chunk:
    def __init__(self, cid):
        self.chunk_id, self.doc_id, self.text, self.section, self.char_start, self.char_end = cid, "p", cid, "", 0, 1


class _Lexical:
    def search(self, query, k, doc_ids=None):
        return [("a", 2.0), ("b", 1.0)]


class _Store:
    def get_chunks(self, ids):
        return [_Chunk(i) for i in ids]


@pytest.mark.parametrize(("allow", "order"), [(True, ["b"]), (False, ["a"])])
def test_retriever_asks_the_gate(allow, order):
    calls = []
    retriever = Retriever(_Store(), None, _Lexical(), reranker=lambda q, t: calls.append(t) or [0.0, 1.0],
                          rerank_gate=lambda scores, elapsed: allow)
    result = retriever.retrieve("q", mode="lexical", top_k=1, rerank=True, rerank_k=2)
    assert [h.chunk_id for h in result.hits] == order
    assert result.reranked is allow and bool(calls) is allow


def test_folds_are_by_paper_and_reproducible():
    papers = [f"p{i}" for i in range(11)] * 2
    folds = paper_folds(papers)
    assert folds == paper_folds(list(reversed(papers)))
    assert sorted(set(folds.values())) == list(range(5))


def test_choose_tau_prefers_the_gain_and_then_the_lower_rate():
    ids = [str(i) for i in range(10)]
    margins = {i: int(i) / 10 for i in ids}
    d = {i: 0.5 for i in ids}
    assert choose_tau(ids, margins, d, d) == 0.0
    g = d | {"1": 1.0}
    assert choose_tau(ids, margins, d, g) == pytest.approx(0.1)


def _rows(values):
    return [{"arm": arm, "question_id": str(i), "paper_id": str(i), "metrics": {"nDCG@10": v}} for arm, vs in values.items() for i, v in enumerate(vs)]


def test_an_adaptive_arm_equal_to_d_is_not_adopted():
    flat = [0.5] * 20
    latency = {"G": {"mean_rerank_ms": 100.0}, "G-adaptive": {"mean_rerank_ms": 10.0}, "G-onnx": {"mean_rerank_ms": 50.0}}
    result = decide(_rows({"D": flat, "G": flat, "G-adaptive": flat, "G-onnx": flat}), latency)
    assert result["conditions"] == {"non_inferior_to_G": True, "latency_share_at_most_40pct": True, "above_D": False}
    assert not result["adopt_adaptive"] and result["adopt_onnx"]
    assert result["hypothesis"].startswith("not testable")


def test_adoption_when_all_conditions_hold():
    latency = {"G": {"mean_rerank_ms": 100.0}, "G-adaptive": {"mean_rerank_ms": 30.0}}
    result = decide(_rows({"D": [0.4] * 20, "G": [0.6] * 20, "G-adaptive": [0.6] * 20}), latency)
    assert result["adopt_adaptive"] and result["hypothesis"] == "supported" and not result["adopt_onnx"]
