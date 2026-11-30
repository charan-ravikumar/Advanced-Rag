"""db/qdrant.py against Qdrant's in-memory mode (always) and against a real Qdrant server (the CI service container).

    ADVRAG_TEST_QDRANT_URL    a server on this machine; its tests are skipped without it, unless ADVRAG_REQUIRE_QDRANT=1 (CI), where they fail

Every test works in a collection of its own (``advrag_test_<random>``) and drops only that collection. HashEmbedder: no model, no cloud.
"""

import os
import uuid

import numpy as np
import pytest

from config import cfg
from db import qdrant as q
from db.store import build_store
from rag import sparse
from rag.chunk_adapter import adapt_document, qasper_to_document
from rag.concurrency import RetrievalExecutors
from rag.embedders import HashEmbedder
from rag.ingestion import IngestConfigMismatch, ingest_corpus
from rag.lexical import SqliteFtsIndex
from rag.retriever import Retriever
from scripts.build_qdrant import CopyMismatch, copy_into, verify_copy

DIMS = 64
EMB = HashEmbedder(dim=DIMS)


def _paper(tag: str, extra: str = "") -> dict:
    return {
        "title": f"Paper {tag}",
        "abstract": f"Abstract about {tag} datasets and models. " * 3,
        "full_text": [
            {"section_name": "Intro", "paragraphs": [f"Introduction {tag} sentence one about training. " * 5]},
            {"section_name": "Methods", "paragraphs": [f"Methods {tag} alpha beta gamma. {extra}" * 8]},
        ],
    }


CORPUS = {f"p{i}": _paper(f"topic{i}") for i in range(6)}


def _chunks(doc_id: str, paper: dict):
    return adapt_document(qasper_to_document(doc_id, paper), doc_id, "layout", embedder=EMB).chunks


ALL = [c for d, p in CORPUS.items() for c in _chunks(d, p)]
AVGLEN = sparse.average_length([c.text for c in ALL])


@pytest.fixture(params=["memory", "server"])
def client(request):
    if request.param == "server":
        url = os.environ.get("ADVRAG_TEST_QDRANT_URL")
        if not url:
            if os.environ.get("ADVRAG_REQUIRE_QDRANT") == "1":
                pytest.fail("ADVRAG_TEST_QDRANT_URL is not set")
            pytest.skip("ADVRAG_TEST_QDRANT_URL is not set")
        made = q.build_qdrant_client(url)
    else:
        from qdrant_client import QdrantClient

        made = QdrantClient(":memory:")
    names: list[str] = []
    made.test_collections = names
    yield made
    for name in names:
        assert name.startswith("advrag_test_")
        made.delete_collection(name)
    made.close()


@pytest.fixture
def pair(client):
    name = f"advrag_test_{uuid.uuid4().hex[:12]}"
    assert q.ensure_collection(client, name, dims=DIMS, avglen=AVGLEN) is True
    client.test_collections.append(name)
    store = q.QdrantStore(client, name, batch_size=4)
    return store, q.QdrantLexicalIndex(store)


def _load(store, lexical):
    for doc_id, paper in CORPUS.items():
        chunks = _chunks(doc_id, paper)
        store.upsert(chunks, EMB.encode([c.text for c in chunks]))
        lexical.upsert(chunks)


def test_ensure_collection_is_idempotent_and_refuses_another_layout(client, pair):
    store, _ = pair
    assert q.ensure_collection(client, store.name, dims=DIMS, avglen=999.0) is False
    assert store.avglen == pytest.approx(AVGLEN)  # the value of the creation, not of the later call
    with pytest.raises(q.QdrantStoreError, match="another layout"):
        q.ensure_collection(client, store.name, dims=DIMS + 1, avglen=AVGLEN)


def test_chunks_come_back_unchanged_and_the_store_answers_the_ingestion_questions(pair):
    store, lexical = pair
    _load(store, lexical)
    assert store.count() == lexical.count() == len(ALL)
    assert sorted(store.get_all(), key=lambda c: c.chunk_id) == sorted(ALL, key=lambda c: c.chunk_id)
    assert store.get_chunks([ALL[0].chunk_id]) == [ALL[0]]
    mine = _chunks("p2", CORPUS["p2"])
    assert store.doc_chunk_ids("p2") == lexical.doc_chunk_ids("p2") == {c.chunk_id for c in mine}
    assert store.is_doc_complete("p2") and store.get_doc_versions("p2") == {mine[0].doc_version}
    assert store.doc_ids() == lexical.doc_ids() == set(CORPUS)
    assert store.get_signature() is None
    store.set_signature("abc")
    assert store.get_signature() == "abc" and store.avglen == pytest.approx(AVGLEN)


def test_vector_search_filters_by_paper_and_returns_cosine_distance(pair):
    store, lexical = pair
    _load(store, lexical)
    target = _chunks("p3", CORPUS["p3"])[0]
    vector = EMB.encode(target.text)
    top = store.query(vector, 3)[0]
    assert top["chunk_id"] == target.chunk_id and top["distance"] == pytest.approx(0.0, abs=1e-5)
    assert top["text"] == target.text and top["metadata"] == target.to_metadata()
    other = store.query(vector, 50, where={"doc_id": {"$in": ["p1", "p2"]}})
    assert {r["metadata"]["doc_id"] for r in other} == {"p1", "p2"} and len(other) == len(store.doc_chunk_ids("p1") | store.doc_chunk_ids("p2"))
    assert {r["metadata"]["section"] for r in store.query(vector, 50, where={"section": "Methods"})} == {"Methods"}
    with pytest.raises(ValueError):
        store.query(vector, 3, where={"strategy": "layout"})


def test_lexical_search_ranks_like_fts5_and_respects_the_filter(pair, tmp_path):
    store, lexical = pair
    _load(store, lexical)
    fts = SqliteFtsIndex(tmp_path / "lex.sqlite3")
    fts.upsert(ALL)
    for query in ("topic4 methods", "introduction training topic1", "alpha gamma topic5"):
        ours, theirs = lexical.search(query, 3), fts.search(query, 3)
        assert ours[0][0] == theirs[0][0]
        assert [s for _, s in ours] == sorted((s for _, s in ours), reverse=True)
    assert {cid for cid, _ in lexical.search("training", 50, doc_ids=["p0"])} <= store.doc_chunk_ids("p0")
    assert lexical.search("trained", 5)  # stemmed like FTS5's porter tokenizer
    assert lexical.search("?!", 5) == [] and lexical.search("training", 5, doc_ids=[]) == [] and lexical.search("zebra", 5) == []


def test_deleting_from_the_lexical_index_never_deletes_a_point(pair):
    store, lexical = pair
    _load(store, lexical)
    n = len(store.doc_chunk_ids("p1"))
    assert lexical.delete_by_doc("p1") == n and lexical.delete_by_doc("p1") == 0
    assert store.count() == len(ALL) and lexical.count() == len(ALL) - n and lexical.search("topic1", 5) == []
    lexical.upsert(store.get_chunks(sorted(store.doc_chunk_ids("p1"))))
    assert lexical.count() == len(ALL)
    assert store.delete_by_doc("p1") == n and store.count() == lexical.count() == len(ALL) - n


def test_ingestion_runs_unchanged_is_idempotent_and_refuses_another_signature(pair):
    store, lexical = pair
    first = ingest_corpus(CORPUS, "layout", store=store, embedder=EMB, cfg=cfg, lexical=lexical, log=lambda m: None)
    again = ingest_corpus(CORPUS, "layout", store=store, embedder=EMB, cfg=cfg, lexical=lexical, log=lambda m: None)
    assert first["verification"]["ok"] and again["chunks"]["written_this_run"] == 0 and again["docs"]["skipped_unchanged"] == len(CORPUS)
    changed = CORPUS | {"p2": _paper("topic2", "new sentence. ")}
    third = ingest_corpus(changed, "layout", store=store, embedder=EMB, cfg=cfg, lexical=lexical, log=lambda m: None)
    assert third["docs"]["replaced_old_version"] == 1 and third["verification"]["ok"]
    with pytest.raises(IngestConfigMismatch):
        ingest_corpus(CORPUS, "recursive", store=store, embedder=EMB, cfg=cfg, lexical=lexical, log=lambda m: None)


def test_the_retriever_runs_unchanged_also_from_several_threads(pair):
    store, lexical = pair
    _load(store, lexical)
    options = {"mode": "hybrid", "fusion": "rrf", "top_k": 5, "candidate_k": 10, "doc_ids": ["p4"]}
    plain = Retriever(store, EMB, lexical, cfg=cfg).retrieve("methods topic4 alpha", **options)
    executors = RetrievalExecutors(embed_workers=2, rerank_workers=1, db_workers=4)
    try:
        threaded = Retriever(store, EMB, lexical, cfg=cfg, executors=executors).retrieve("methods topic4 alpha", **options)
    finally:
        executors.shutdown()
    assert [h.chunk_id for h in plain.hits] == [h.chunk_id for h in threaded.hits] and plain.hits
    assert {h.doc_id for h in plain.hits} == {"p4"} and any(len(h.legs) == 2 for h in plain.hits)


def test_copying_a_chroma_store_is_verified_resumable_and_catches_differences(pair, tmp_path):
    store, lexical = pair
    source = build_store(cfg, "layout", path=tmp_path / "chroma")
    ingest_corpus(CORPUS, "layout", store=source, embedder=EMB, cfg=cfg, log=lambda m: None)
    assert copy_into(source, store, lexical, log=lambda m: None) == len(ALL)
    assert copy_into(source, store, lexical, log=lambda m: None) == 0
    chunks = source.get_all()
    vectors = source.get_vectors([c.chunk_id for c in chunks])
    assert verify_copy(chunks, vectors, store, lexical)["chunks"] == len(ALL)
    store.delete_by_doc("p5")
    with pytest.raises(CopyMismatch, match="chunks differ"):
        verify_copy(chunks, vectors, store, lexical)
    assert copy_into(source, store, lexical, log=lambda m: None) == len([c for c in ALL if c.doc_id == "p5"])
    wrong = dict(vectors)
    wrong[chunks[0].chunk_id] = np.roll(vectors[chunks[0].chunk_id], 1)
    with pytest.raises(CopyMismatch, match="vectors differ"):
        verify_copy(chunks, wrong, store, lexical)
