"""eval/run_h13.py with in-memory Qdrant, hash embedders and made-up rows. No network, no credential."""

import pytest

from db.qdrant import model_id
from eval import run_h13 as h13
from eval.run_retrieval_eval import preregistration_info
from rag.embedders import HashEmbedder
from rag.schemas_ingest import Chunk


def test_the_preregistration_matches_its_hash_and_names_the_limit_and_the_start_date():
    info = preregistration_info(h13.PREREG_FILE, h13.PREREG_HASH_FILE)
    assert info["recorded_sha256"] == info["sha256_original_text"]
    text = h13.PREREG_FILE.read_text(encoding="utf-8")
    assert "re-index starts 2026-11-30" in text and "1,500 ms" in text and h13.SLO_MS == 1500.0


class Named(HashEmbedder):
    def __init__(self, name, dim):
        super().__init__(dim=dim)
        self.name = name


def pair(client, name, embedder, chunks):
    from db import qdrant as q

    q.ensure_collection(client, name, dims=embedder.dim, avglen=2.0)
    store = q.QdrantStore(client, name, embed_model=model_id(embedder))
    store.upsert(chunks, embedder.encode([c.text for c in chunks]))
    store.stamp_embed_model(model_id(embedder))
    return store, q.QdrantLexicalIndex(store)


def chunk(i, text="two words"):
    return Chunk(chunk_id=f"c{i}", doc_id="d", section="s", chunk_idx=i, char_start=0, char_end=9, strategy="recursive", text_hash="h",
                 doc_version="v", text=text)


def test_the_two_collections_must_hold_the_same_chunks_with_their_own_model():
    from qdrant_client import QdrantClient

    client = QdrantClient(":memory:")
    embedders = {"minilm": Named("a", 8), "qwen3": Named("b", 16)}
    stores = {arm: pair(client, arm, embedders[arm], [chunk(0), chunk(1)]) for arm in h13.ARMS}
    info = h13.check_same_chunks(stores, embedders)
    assert info["minilm"]["chunks_sha256"] == info["qwen3"]["chunks_sha256"] and info["qwen3"]["embed_model"] == "b@n/a"
    with pytest.raises(SystemExit, match="does not hold the vectors of"):
        h13.check_same_chunks(stores, {"minilm": embedders["qwen3"], "qwen3": embedders["minilm"]})
    other = pair(client, "other", embedders["qwen3"], [chunk(0), chunk(1, "changed text")])
    with pytest.raises(SystemExit, match="same chunks"):
        h13.check_same_chunks(stores | {"qwen3": other}, embedders)


class FakeRetriever:
    def __init__(self, arm, order, slow=False, down=False):
        self.arm, self.order, self.slow, self.down = arm, order, slow, down

    def retrieve(self, question, **options):
        from types import SimpleNamespace

        assert options["doc_ids"] and options["top_k"] == 10 and options["candidate_k"] == 20
        self.order.append(self.arm)
        return SimpleNamespace(lexical_only=self.down, latency_ms={"embed": 5.0, "total": 2000.0 if self.slow else 100.0}, hits=[1])


def test_the_probe_alternates_the_arms_and_skips_the_warm_up():
    order = []
    questions = [{"id": f"q{i}", "paper_id": "p", "question": "?"} for i in range(3)]
    rows = h13.measure(questions, {a: FakeRetriever(a, order) for a in h13.ARMS}, warmup=1, log=lambda m: None)
    assert order == ["minilm", "qwen3", "qwen3", "minilm", "minilm", "qwen3", "qwen3", "minilm"] and len(rows) == 6
    down = h13.measure(questions, {"qwen3": FakeRetriever("qwen3", [], down=True)}, warmup=0)
    cell = h13.probe_summary(down)["qwen3"]
    assert cell["fell_back_to_keywords"] == 3 and cell["total_ms"]["p95"] > h13.SLO_MS  # a fallback counts as over the limit


def eval_rows(metric, minilm, qwen3):
    names = {metric} | {m for ms in h13.SECONDARY.values() for m in ms}
    return [{"arm": arm, "question_id": f"q{i}", "paper_id": f"p{i % 10}", "metrics": {m: value + (i % 3) * 0.001 for m in names}}
            for arm, value in (("minilm", minilm), ("qwen3", qwen3)) for i in range(40)]


STATS = [{"query_attempts": 11, "query_failures": 1, "query_estimated_tokens": 500}]


@pytest.mark.parametrize("paper,corpus,p95,adopt", [
    (0.6, 0.9, 900.0, True), (0.6, 0.9, 1600.0, False), (0.6, 0.8, 900.0, False), (0.4, 0.9, 900.0, False), (0.5, 0.8, 900.0, False)])
def test_the_decision_needs_both_gains_and_the_latency_limit(paper, corpus, p95, adopt):
    probe = {a: {"requests": 40, "fell_back_to_keywords": 0, "embed_ms": {"p50": 1.0, "p95": 2.0}, "total_ms": {"p50": 1.0, "p95": p95}} for a in h13.ARMS}
    result = h13.decide({"paper": eval_rows("nDCG@10", 0.5, paper), "corpus": eval_rows("Recall@50", 0.8, corpus)}, probe, STATS)
    assert result["adopt_qwen3"] is adopt and "DECISION" in h13.report(result)


def test_error_rate_and_cost_per_thousand_queries():
    c = h13.costs(STATS)
    assert c["error_rate"] == pytest.approx(1 / 11) and c["estimated_tokens_per_query"] == 50
    assert c["neurons_per_1000_queries"] == pytest.approx(50 * 1000 * 1075 / 1e6) and c["usd_per_1000_queries"] == pytest.approx(53.75 / 1000 * 0.011)
    assert h13.costs([{"query_attempts": 0, "query_failures": 0, "query_estimated_tokens": 0}])["usd_per_1000_queries"] is None
