"""Integration tests of db/postgres.py against real Postgres containers (compose.postgres.yaml, profile ``test``; CI service containers).

    ADVRAG_TEST_PG_DSN        stock Postgres + pgvector: the vector store and the tsvector ranking
    ADVRAG_TEST_PARADEDB_DSN  ParadeDB: the vector store and the bm25 ranking

A test whose server is not configured is skipped, unless ADVRAG_REQUIRE_PG=1 (CI), where it fails. Every test works in a schema of its
own (``advrag_test_<random>``) and drops only that schema. HashEmbedder: no model, no network.
"""

import os
import uuid

import numpy as np
import pytest

from config import cfg
from db.postgres import PgPool, PostgresLexicalIndex, PostgresStore, build_postgres_store
from db.store import build_store
from rag.chunk_adapter import adapt_document, qasper_to_document
from rag.concurrency import RetrievalExecutors
from rag.embedders import HashEmbedder
from rag.ingestion import IngestConfigMismatch, backfill_lexical, ingest_corpus
from rag.retriever import Retriever
from rag.schemas_ingest import Chunk

DIMS = 64
EMB = HashEmbedder(dim=DIMS)
SERVERS = {"tsvector": "ADVRAG_TEST_PG_DSN", "bm25": "ADVRAG_TEST_PARADEDB_DSN"}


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


@pytest.fixture(params=list(SERVERS))
def backend(request):
    """(ranking, pool, schema): a throwaway schema on the server that offers this ranking."""
    ranking = request.param
    dsn = os.environ.get(SERVERS[ranking])
    if not dsn:
        message = f"{SERVERS[ranking]} is not set (docker compose -f compose.postgres.yaml --profile test up -d --wait)"
        if os.environ.get("ADVRAG_REQUIRE_PG") == "1":
            pytest.fail(message)
        pytest.skip(message)
    pool = PgPool(dsn, size=4)
    schema = f"advrag_test_{uuid.uuid4().hex[:12]}"
    yield ranking, pool, schema
    assert schema.startswith("advrag_test_")
    with pool.connection() as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    pool.close()


@pytest.fixture
def pair(backend):
    ranking, pool, schema = backend
    return build_postgres_store(cfg, "layout", dims=DIMS, ranking=ranking, pool=pool, schema=schema)


def _chunks(doc_id: str, paper: dict):
    return adapt_document(qasper_to_document(doc_id, paper), doc_id, "layout", embedder=EMB).chunks


def _load(store, lexical, corpus=CORPUS):
    for doc_id, paper in corpus.items():
        chunks = _chunks(doc_id, paper)
        store.upsert(chunks, EMB.encode([c.text for c in chunks]))
        lexical.upsert(chunks)
    return [c for d, p in corpus.items() for c in _chunks(d, p)]


def _chunk(doc_id: str, idx: int, text: str) -> Chunk:
    return Chunk.create(doc_id=doc_id, section="S", chunk_idx=idx, char_start=0, char_end=len(text), strategy="layout", text=text,
                        doc_version="v")


# ---- vector store ---------------------------------------------------------------------------

def test_upsert_is_idempotent_and_round_trips_every_field(pair):
    store, lexical = pair
    chunks = _load(store, lexical)
    n = store.count()
    _load(store, lexical)
    assert store.count() == n == len(chunks) == lexical.count()
    back = {c.chunk_id: c for c in store.get_chunks([c.chunk_id for c in chunks])}
    assert back == {c.chunk_id: c for c in chunks}
    assert sorted(store.get_all(), key=lambda c: c.chunk_id) == sorted(chunks, key=lambda c: c.chunk_id)
    assert [c.chunk_id for c in store.iter_chunks(batch_size=3)] == sorted(c.chunk_id for c in chunks)
    assert store.doc_ids() == lexical.doc_ids() == set(CORPUS)
    assert store.get_chunks([]) == []


def test_per_document_reads(pair):
    store, lexical = pair
    _load(store, lexical)
    chunks = _chunks("p1", CORPUS["p1"])
    ids = {c.chunk_id for c in chunks}
    assert store.doc_chunk_ids("p1") == ids == lexical.doc_chunk_ids("p1")
    assert store.doc_chunk_idxs("p1") == list(range(len(chunks))) and store.is_doc_complete("p1")
    assert store.get_doc_versions("p1") == {chunks[0].doc_version}
    assert not store.is_doc_complete("absent") and store.get_doc_versions("absent") == set()


def test_query_returns_exact_cosine_distance_best_first(pair):
    store, lexical = pair
    chunks = _load(store, lexical)
    q = EMB.encode("Methods topic3 alpha beta gamma")
    res = store.query(q, k=5)
    assert [r["distance"] for r in res] == sorted(r["distance"] for r in res)
    assert res[0]["metadata"]["doc_id"] == "p3"
    by_id = {c.chunk_id: c for c in chunks}
    for r in res:
        v = EMB.encode(by_id[r["chunk_id"]].text)
        assert r["distance"] == pytest.approx(1 - float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v))), abs=1e-5)
        assert r["text"] == by_id[r["chunk_id"]].text and r["metadata"] == by_id[r["chunk_id"]].to_metadata()


def test_a_selective_filter_still_returns_every_match_it_can(pair):
    """One paper among many: a post-filtered HNSW scan would return too few rows."""
    store, lexical = pair
    many = {f"d{i}": _paper(f"filler{i}") for i in range(60)}
    _load(store, lexical, many)
    expected = len(_chunks("d7", many["d7"]))
    q = EMB.encode("unrelated question about something else")
    res = store.query(q, k=50, where={"doc_id": {"$in": ["d7"]}})
    assert len(res) == expected and {r["metadata"]["doc_id"] for r in res} == {"d7"}
    assert [r["chunk_id"] for r in store.query(q, k=50, where={"doc_id": "d7"})] == [r["chunk_id"] for r in res]
    two = store.query(q, k=50, where={"doc_id": {"$in": ["d7", "d8"]}})
    assert {r["metadata"]["doc_id"] for r in two} == {"d7", "d8"}
    assert store.query(q, k=5, where={"doc_id": {"$in": []}}) == [] and store.query(q, k=0) == []
    with pytest.raises(ValueError, match="doc_id"):
        store.query(q, k=5, where={"section": "S"})


def test_the_unfiltered_search_uses_the_hnsw_index_and_goes_deeper_than_ef_search(pair):
    store, lexical = pair
    many = {f"d{i}": _paper(f"filler{i}") for i in range(80)}
    chunks = _load(store, lexical, many)
    store.analyze()
    assert len(chunks) > 150
    q = EMB.encode("filler3 methods")
    assert any(f"{store.name}_hnsw" in line for line in store.explain(q, k=10))
    assert not any(f"{store.name}_hnsw" in line for line in store.explain(q, k=10, where={"doc_id": "d3"}))
    deep = store.query(q, k=150)  # above ef_search = 100: without raising it pgvector returns at most 100
    assert len(deep) == 150 and len({r["chunk_id"] for r in deep}) == 150


def test_vector_results_match_chroma_on_the_same_vectors(pair, tmp_path):
    import chromadb
    from chromadb.config import Settings

    store, lexical = pair
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"), settings=Settings(anonymized_telemetry=False))
    chroma = build_store(cfg, "layout", client=client)
    for doc_id, paper in CORPUS.items():
        chunks = _chunks(doc_id, paper)
        chroma.upsert(chunks, EMB.encode([c.text for c in chunks]))
    _load(store, lexical)
    for text in ("Introduction topic2 training", "Methods topic5 gamma", "Abstract datasets"):
        for where in (None, {"doc_id": {"$in": ["p2"]}}, {"doc_id": {"$in": ["p0", "p5"]}}):
            ours = store.query(EMB.encode(text), k=8, where=where)
            theirs = chroma.query(EMB.encode(text), k=8, where=where)
            assert [round(r["distance"], 5) for r in ours] == [round(r["distance"], 5) for r in theirs]
            cut = ours[-1]["distance"] - 1e-5  # chunks tied at the cut-off may differ between two stores; everything nearer must agree
            assert {r["chunk_id"] for r in ours if r["distance"] < cut} == {r["chunk_id"] for r in theirs if r["distance"] < cut}


def test_stored_vectors_come_back(pair):
    store, lexical = pair
    chunks = _load(store, lexical)
    got = store.get_vectors([c.chunk_id for c in chunks])
    for c in chunks:
        np.testing.assert_allclose(got[c.chunk_id], EMB.encode(c.text), rtol=0, atol=1e-6)


def test_delete_by_doc_removes_only_that_document(pair):
    store, lexical = pair
    chunks = _load(store, lexical)
    mine = len(_chunks("p1", CORPUS["p1"]))
    assert store.delete_by_doc("p1") == mine and store.count() == len(chunks) - mine
    assert lexical.delete_by_doc("p1") == mine and lexical.count() == store.count()
    assert "p1" not in store.doc_ids() and all(r["metadata"]["doc_id"] != "p1" for r in store.query(EMB.encode("topic1"), k=100))


def test_a_bad_vector_writes_nothing(pair):
    store, _ = pair
    chunks = _chunks("p0", CORPUS["p0"])
    vectors = list(EMB.encode([c.text for c in chunks]))
    vectors[-1] = np.full(DIMS, np.nan)
    with pytest.raises(ValueError, match="NaN"):
        store.upsert(chunks, vectors)
    with pytest.raises(ValueError, match="dimensions"):
        store.upsert(chunks, [np.zeros(DIMS + 1)] * len(chunks))
    with pytest.raises(ValueError, match="same length"):
        store.upsert(chunks, vectors[:-1])
    assert store.count() == 0
    store.upsert([], [])


def test_signature_and_dimension_are_kept_with_the_collection(pair, backend):
    store, _ = pair
    _, pool, schema = backend
    assert store.get_signature() is None
    store.set_signature("a")
    store.set_signature("b")
    assert store.get_signature() == "b"
    again = PostgresStore(pool, store.name, DIMS, schema=schema)
    assert again.get_signature() == "b"
    with pytest.raises(RuntimeError, match="dimensional"):
        PostgresStore(pool, store.name, DIMS * 2, schema=schema)


def test_the_pool_replaces_a_connection_the_server_dropped(pair, backend):
    store, _ = pair
    _, pool, _ = backend
    for _ in range(pool.size):  # kill every pooled backend
        with pool.connection() as conn:
            try:
                conn.execute("SELECT pg_terminate_backend(pg_backend_pid())")
            except Exception:
                pass
    assert store.count() == 0


# ---- lexical --------------------------------------------------------------------------------

def test_lexical_search_stems_ranks_and_filters_before_the_limit(pair):
    _, lexical = pair
    lexical.upsert([
        _chunk("a", 0, "We train the models on several datasets."),
        _chunk("a", 1, "Cats sit on mats."),
        _chunk("b", 0, "training training training datasets datasets"),
        _chunk("b", 1, "A naïve Bayes baseline with BERT-based F1 scores."),
        _chunk("c", 0, "Nothing relevant here."),
    ])
    hits = lexical.search("training dataset", k=10)
    ids = [cid for cid, _ in hits]
    expected = {c for d in ("a", "b") for c in lexical.doc_chunk_ids(d)}
    assert len(ids) == 2 and set(ids) <= expected  # "train"/"training" and "dataset"/"datasets" match by stem; the others do not
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)
    assert len(lexical.search("training dataset", k=1)) == 1
    only_a = lexical.search("training dataset", k=1, doc_ids=["a"])  # filtered BEFORE the limit: a's chunk wins although b ranks higher
    assert len(only_a) == 1 and only_a[0][0] in lexical.doc_chunk_ids("a")
    assert lexical.search("training", k=5, doc_ids=[]) == [] and lexical.search("training", k=0) == []
    assert lexical.search("zebra quantum", k=5) == []


def test_any_text_is_a_safe_query(pair):
    _, lexical = pair
    lexical.upsert([_chunk("a", 0, "BERT: a score of 90% (F1) and OR gates")])
    for query in ('what is the "score" (F1)? a:b AND * | & ! <->', "'; DROP TABLE x; --", "NOT NEAR OR", "\\ % _ ::tsquery", "é ünïcode 中文"):
        lexical.search(query, k=5)  # must not raise
    assert lexical.search('the "score" (F1)!', k=5)
    assert lexical.search("???  ---", k=5) == [] and lexical.search("", k=5) == []
    assert lexical.count() == 1


def test_equal_scores_are_ordered_by_chunk_id(pair):
    _, lexical = pair
    chunks = [_chunk(f"d{i}", 0, "identical words in every chunk") for i in range(8)]
    lexical.upsert(chunks)
    assert [cid for cid, _ in lexical.search("identical words", k=8)] == sorted(c.chunk_id for c in chunks)


def test_lexical_upsert_replaces_the_text(pair):
    _, lexical = pair
    c = _chunk("a", 0, "apples")
    lexical.upsert([c])
    lexical.upsert([Chunk(**{**c.__dict__, "text": "oranges"})])
    assert lexical.count() == 1 and not lexical.search("apples", k=5) and lexical.search("orange", k=5)


# ---- callers do not change ------------------------------------------------------------------

def test_ingestion_works_unchanged_and_is_incremental(pair):
    store, lexical = pair
    first = ingest_corpus(CORPUS, "layout", store, EMB, cfg, lexical=lexical, log=lambda *_: None)
    assert first["verification"]["ok"] and first["docs"]["ingested"] == len(CORPUS) and first["lexical"]["path"].startswith("postgres:")
    second = ingest_corpus(CORPUS, "layout", store, EMB, cfg, lexical=lexical, log=lambda *_: None)
    assert second["docs"]["skipped_unchanged"] == len(CORPUS) and second["chunks"]["written_this_run"] == 0
    changed = {**CORPUS, "p2": _paper("topic2", extra="A new sentence. ")}
    third = ingest_corpus(changed, "layout", store, EMB, cfg, lexical=lexical, log=lambda *_: None)
    assert third["docs"]["replaced_old_version"] == 1 and third["docs"]["ingested"] == 1 and third["verification"]["ok"]
    with pytest.raises(IngestConfigMismatch):
        ingest_corpus(changed, "layout", store, HashEmbedder(dim=DIMS, max_seq_length=128), cfg, lexical=lexical, log=lambda *_: None)


def test_the_lexical_index_can_be_rebuilt_from_the_store(pair):
    store, lexical = pair
    _load(store, lexical)
    lexical.delete_by_doc("p4")
    report = backfill_lexical(store, lexical)
    assert report["parity"]["ok"] and lexical.count() == store.count()


@pytest.mark.parametrize("parallel", [False, True])
def test_the_retriever_runs_unchanged_on_postgres(pair, parallel):
    store, lexical = pair
    _load(store, lexical)
    executors = RetrievalExecutors(embed_workers=2, db_workers=4) if parallel else None
    try:
        retriever = Retriever(store, EMB, lexical, cfg=cfg, executors=executors)
        for mode in ("hybrid", "vector", "lexical"):
            hits = retriever.retrieve("Methods topic4 alpha beta", mode=mode, top_k=5).hits
            assert hits and hits[0].doc_id == "p4" and all(h.text and h.section for h in hits)
        inside = retriever.retrieve("Methods topic4 alpha beta", doc_ids=["p1"], top_k=5).hits
        assert inside and {h.doc_id for h in inside} == {"p1"}
        if parallel:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(lambda i: retriever.retrieve(f"topic{i % 6} methods", top_k=3), range(40)))
            assert all(r.hits for r in results)
    finally:
        if executors is not None:
            executors.shutdown()


def test_the_bm25_ranking_is_refused_without_pg_search(backend):
    ranking, pool, schema = backend
    if ranking != "tsvector":
        pytest.skip("only a server without pg_search can show this")
    with pool.connection() as conn:
        if conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'pg_search'").fetchone():
            pytest.skip("this server has pg_search")
    with pytest.raises(RuntimeError, match="pg_search"):
        PostgresLexicalIndex(pool, "rag_layout", ranking="bm25", schema=schema)
