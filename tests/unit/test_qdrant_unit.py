"""The BM25 encoder, the URL guard, retries, the Cloudflare embedder, the corpus reader, the ping script, the H7-Qdrant decision and the files
around them. Fakes only: no network, no credential."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from db import qdrant as q
from eval import run_h7_qdrant as h7
from eval.run_retrieval_eval import preregistration_info
from rag import sparse
from rag.cloudflare_embedder import CloudflareEmbedder, CloudflareError, CloudflareQuotaExhausted
from rag.rate_limit import QuotaExhausted
from scripts import build_qdrant, qdrant_ping

ROOT = Path(__file__).resolve().parents[2]


# ---- BM25 ------------------------------------------------------------------------------------------------------------------

def test_term_weights_are_the_bm25_term_frequency_part_with_fts5_tokens():
    assert sparse.term_counts(["Training trained TRAINS, data-sets"]) == [{"train": 3, "data": 1, "set": 1}]
    (ids, values), = sparse.document_vectors(["apple apple pear"], avglen=3.0)
    weights = dict(zip(ids, values))
    assert weights[sparse.term_id("appl")] == pytest.approx(2 * 2.2 / (2 + 1.2))
    assert weights[sparse.term_id("pear")] == pytest.approx(2.2 / 2.2) and ids == sorted(ids)


def test_query_weights_count_the_distinct_words_that_give_a_term():
    ids, values = sparse.query_vector("train Train training the?")
    assert dict(zip(ids, values))[sparse.term_id("train")] == 2.0  # "train" and "training"; "Train" is the same word
    assert sparse.query_vector("?! --") == ([], [])


def test_a_chunk_without_tokens_still_gets_a_vector_and_bad_input_is_refused():
    assert sparse.document_vectors(["--"], 5.0) == [([sparse.EMPTY_TERM_ID], [0.0])]
    with pytest.raises(ValueError):
        sparse.document_vectors(["a"], 0.0)
    assert sparse.average_length(["a b c", "a"]) == 2.0 and sparse.collisions(["a b c"]) == 0


# ---- where the store may connect ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("url", ["https://abc.eu-central.aws.cloud.qdrant.io", "abc.cloud.qdrant.io:6333", "http://127.0.0.1:6333", "http://localhost:6333"])
def test_allowed_urls(url):
    assert q.check_qdrant_url(url)


@pytest.mark.parametrize("url", ["http://abc.cloud.qdrant.io", "https://example.com", "https://cloud.qdrant.io.evil.com", "https://u:p@abc.cloud.qdrant.io"])
def test_refused_urls_do_not_appear_in_the_message(url):
    with pytest.raises(q.QdrantStoreError) as exc:
        q.check_qdrant_url(url)
    assert url not in str(exc.value) and "evil" not in str(exc.value)


def test_the_client_needs_a_url_and_a_key_from_the_environment(monkeypatch):
    for name in (q.URL_VARIABLE, q.KEY_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(q.QdrantStoreError, match=q.URL_VARIABLE):
        q.build_qdrant_client()
    monkeypatch.setenv(q.URL_VARIABLE, "https://abc.cloud.qdrant.io")
    with pytest.raises(q.QdrantStoreError, match=q.KEY_VARIABLE):
        q.build_qdrant_client()


def test_transport_errors_are_retried_and_reported_without_an_address():
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ResponseHandlingException(ConnectionError("https://secret.cloud.qdrant.io"))
        return "ok"

    assert q.call(flaky, sleep=waits.append) == "ok" and waits == [2.0, 4.0]
    with pytest.raises(q.QdrantStoreError) as exc:
        q.call(lambda: (_ for _ in ()).throw(UnexpectedResponse(403, "Forbidden", b"nope", None)), sleep=waits.append)
    assert "403" in str(exc.value) and len(waits) == 2  # not retried


# ---- Cloudflare ----------------------------------------------------------------------------------------------------------------

class Reply:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        return self._payload


class FakeHttp:
    def __init__(self, replies=()):
        self.replies, self.calls = list(replies), []

    def post(self, path, headers, json, timeout=None):  # noqa: A002
        self.calls.append((path, headers, json))
        if self.replies:
            return self.replies.pop(0)
        n = len(json.get("documents") or json.get("queries"))
        return Reply(200, {"success": True, "result": {"data": [[3.0, 4.0, 0.0, 0.0]] * n}})


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a" * 32)
    monkeypatch.setenv("CLOUDFLARE_WORKERS_AI_TOKEN", "token-value")


def embedder(http, **kw):
    return CloudflareEmbedder(model="@cf/x", dims=4, instruction="Find passages", batch_size=2, client=http, sleep=lambda s: None, **kw)


def test_documents_are_batched_normalised_and_queries_carry_the_instruction(credentials):
    http = FakeHttp()
    e = embedder(http)
    out = e.encode_documents(["a", "b", "c"])
    assert out.shape == (3, 4) and np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert [c[2] for c in http.calls] == [{"documents": ["a", "b"]}, {"documents": ["c"]}]
    e.encode_query("why?")
    assert http.calls[-1][2] == {"queries": ["why?"], "instruction": "Find passages"}
    assert http.calls[-1][0] == f"/client/v4/accounts/{'a' * 32}/ai/run/@cf/x" and e.stats()["requests"] == 3


def test_a_wrong_dimension_a_refusal_and_a_used_up_allowance(credentials):
    with pytest.raises(CloudflareError, match="expected 1 finite vectors of 4"):
        embedder(FakeHttp([Reply(200, {"result": {"data": [[1.0, 2.0]]}})])).encode_query("q")
    http = FakeHttp([Reply(401, {"success": False, "errors": [{"message": "bad token"}]})])
    with pytest.raises(CloudflareError, match="401"):
        embedder(http).encode_query("q")
    assert len(http.calls) == 1
    used = Reply(429, {"success": False, "errors": [{"message": "you have used up your daily free allocation of 10,000 neurons"}]})
    with pytest.raises(CloudflareQuotaExhausted):
        embedder(FakeHttp([used])).encode_query("q")
    assert issubclass(CloudflareError, QuotaExhausted)  # ingestion stops and a rerun resumes
    busy = [Reply(503, {}), Reply(200, {"result": {"data": [[1.0, 0, 0, 0]]}})]
    assert embedder(FakeHttp(busy)).encode_query("q")[0] == 1.0


def test_no_request_without_credentials(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    http = FakeHttp()
    with pytest.raises(CloudflareError, match="must be set"):
        embedder(http).encode_query("q")
    assert http.calls == []


# ---- the corpus of the full collections --------------------------------------------------------------------------------------

def archive(files: dict) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, payload in files.items():
            data = json.dumps(payload).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def paper(tag):
    return {"title": tag, "abstract": "a", "full_text": [], "qas": [{"question": "secret"}], "figures_and_tables": []}


def test_the_corpus_holds_train_and_dev_without_questions_and_refuses_a_test_file():
    data = archive({"qasper-train-v0.3.json": {"b": paper("B")}, "qasper-dev-v0.3.json": {"a": paper("A")}})
    corpus = build_qdrant.corpus_from_archive(data)
    assert list(corpus) == ["a", "b"] and set(corpus["a"]) == {"title", "abstract", "full_text"}
    with pytest.raises(build_qdrant.CopyMismatch, match="test file"):
        build_qdrant.corpus_from_archive(archive({"qasper-test-v0.3.json": {}}))


def test_the_pinned_archive_is_the_train_and_dev_one():
    assert build_qdrant.ARCHIVE_URL.endswith("qasper-train-dev-v0.3.tgz")
    assert build_qdrant.ARCHIVE_SHA256 and len(build_qdrant.ARCHIVE_SHA256) == 64


# ---- the keep-alive ------------------------------------------------------------------------------------------------------------

def cluster(collections=("c1",), hits=3, calls=None, demo=None):
    def request(method, url, headers, body=None):
        (calls if calls is not None else []).append((method, url, headers, body))
        if url.endswith("/v1/ready"):
            if demo is None:
                raise qdrant_ping.PingError("HTTP 503")
            return demo
        if url.endswith("/collections"):
            return {"result": {"collections": [{"name": n} for n in collections]}}
        if url.endswith("/points/query"):
            return {"result": {"points": [{}] * hits}}
        return {"result": {"config": {"params": {"vectors": {"dense": {"size": 4}}}}}}

    return request


ENV = {"QDRANT_CLUSTER_ENDPOINT": "https://abc.cloud.qdrant.io", "QDRANT_API_KEY": "super-secret"}


def test_the_ping_searches_every_collection_with_a_fixed_vector(capsys):
    calls = []
    assert qdrant_ping.main(["--require", "c1"], ENV, cluster(("c1", "c2"), calls=calls)) == 0
    searches = [c for c in calls if c[0] == "POST"]
    assert len(searches) == 2 and searches[0][3] == {"query": [1.0, 0.0, 0.0, 0.0], "using": "dense", "limit": 3, "with_payload": False}
    out = capsys.readouterr().out
    assert "::warning title=Demo not checked::" in out and "super-secret" not in out and "abc.cloud" not in out


@pytest.mark.parametrize("request_,args,env", [
    (cluster(hits=0), [], ENV), (cluster(()), [], ENV), (cluster(("c1",)), ["--require", "other"], ENV), (cluster(), [], {}),
    (cluster(), [], ENV | {"DEMO_URL": "https://demo.example.org"}),
    (cluster(), [], ENV | {"QDRANT_CLUSTER_ENDPOINT": "https://example.com"}),
])
def test_the_ping_fails_loudly(request_, args, env, capsys):
    assert qdrant_ping.main(args, env, request_) == 1
    out = capsys.readouterr().out
    assert "::error" in out and "super-secret" not in out


def test_a_ready_demo_passes():
    env = ENV | {"DEMO_URL": "https://demo.example.org"}
    assert qdrant_ping.main([], env, cluster(demo={"ready": True})) == 0
    assert qdrant_ping.main([], env, cluster(demo={"ready": False})) == 1


def test_the_workflow_runs_every_two_days_and_requires_the_configured_collection():
    from config import cfg

    text = (ROOT / ".github" / "workflows" / "qdrant-ping.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    on = workflow.get("on") or workflow[True]  # YAML 1.1 reads the key "on" as true
    assert on["schedule"][0]["cron"].split()[2] == "*/2" and "workflow_dispatch" in on
    for served in (cfg.store.qdrant.collections.dev200_minilm, cfg.store.qdrant.collections.dev200_qwen3):
        assert f"--require {served}" in text
    for secret in ("QDRANT_CLUSTER_ENDPOINT", "QDRANT_API_KEY", "DEMO_URL"):
        assert "secrets." + secret in text


# ---- H7 ------------------------------------------------------------------------------------------------------------------------

def test_the_preregistration_matches_its_recorded_hash():
    info = preregistration_info(h7.PREREG_FILE, h7.PREREG_HASH_FILE)
    assert info["recorded_sha256"] == info["sha256_original_text"]


def eval_rows(metric, chroma, qdrant):
    return [{"arm": arm, "question_id": f"q{i}", "paper_id": f"p{i % 5}", "metrics": {metric: value, **{m: value for ms in h7.SECONDARY.values() for m in ms}}}
            for arm, value in (("chroma", chroma), ("qdrant", qdrant)) for i in range(20)]


@pytest.mark.parametrize("paper_q,corpus_q,adopt", [(0.5, 0.8, True), (0.49, 0.8, True), (0.45, 0.8, False), (0.5, 0.7, False)])
def test_the_decision_needs_both_metrics_inside_the_margin(paper_q, corpus_q, adopt):
    result = h7.decide({"paper": eval_rows("nDCG@10", 0.5, paper_q), "corpus": eval_rows("Recall@50", 0.8, corpus_q)})
    assert result["adopt_qdrant"] is adopt and "DECISION" in h7.report(result)


# ---- the query cache and the keyword-only fallback --------------------------------------------------------------------------

def test_query_vectors_are_cached_and_failures_are_not(credentials):
    from rag.embedders import CachedQueryEmbedder, EmbeddingUnavailable

    http = FakeHttp([Reply(500, {}), Reply(500, {})])
    cached = CachedQueryEmbedder(embedder(http, query_attempts=2), size=2)
    with pytest.raises(EmbeddingUnavailable):
        cached.encode_query("a")
    assert cached.inner.query_failures == 2 and cached.inner.query_attempts == 2
    for q_ in ("a", "a", "b", "c", "a"):  # "a" is evicted by "b" and "c" (size 2)
        cached.encode_query(q_)
    assert (cached.hits, cached.misses) == (1, 4) and cached.dims == 4 and cached.inner.query_attempts == 6


class Down:
    name, revision, max_seq_length = "remote", "r", 10

    def encode_query(self, text):
        from rag.cloudflare_embedder import CloudflareError

        raise CloudflareError("down")


class Words:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k, doc_ids=None):
        return [(c.chunk_id, 1.0) for c in self.chunks][:k]

    def get_chunks(self, ids):
        return [c for c in self.chunks if c.chunk_id in ids]

    def query(self, embedding, k, where=None):
        raise AssertionError("the vector store must not be searched without a vector")


def test_a_search_falls_back_to_keywords_and_says_so():
    from rag.embedders import EmbeddingUnavailable, HashEmbedder
    from rag.retriever import Retriever
    from rag.schemas_ingest import Chunk

    chunk = Chunk(chunk_id="c1", doc_id="d", section="s", chunk_idx=0, char_start=0, char_end=4, strategy="recursive", text_hash="h",
                  doc_version="v", text="text")
    store = Words([chunk])
    result = Retriever(store, Down(), store).retrieve("question", mode="hybrid", top_k=3, candidate_k=3)
    assert result.lexical_only is True and [h.chunk_id for h in result.hits] == ["c1"] and set(result.hits[0].legs) == {"lexical"}
    with pytest.raises(EmbeddingUnavailable):  # a vector-only search has nothing to fall back to
        Retriever(store, Down(), store).retrieve("question", mode="vector", top_k=3)

    class Fine(Words):
        def query(self, embedding, k, where=None):
            return [{"chunk_id": "c1", "text": "text", "distance": 0.1, "metadata": chunk.to_metadata()}]

    ok = Fine([chunk])
    assert Retriever(ok, HashEmbedder(), ok).retrieve("question", mode="hybrid", top_k=3, candidate_k=3).lexical_only is False


def test_every_point_and_collection_carry_the_embedding_model():
    from qdrant_client import QdrantClient

    from rag.schemas_ingest import Chunk

    client = QdrantClient(":memory:")
    q.ensure_collection(client, "c", dims=2, avglen=1.0)
    chunks = [Chunk(chunk_id=f"c{i}", doc_id="d", section="s", chunk_idx=i, char_start=0, char_end=1, strategy="recursive", text_hash="h",
                    doc_version="v", text="word") for i in range(3)]
    q.QdrantStore(client, "c").upsert(chunks[:2], [[1, 0], [0, 1]])  # written without a model
    store = q.QdrantStore(client, "c", embed_model="m@1")
    store.upsert(chunks[2:], [[1, 1]])
    store.stamp_embed_model("m@1")
    store.mark_verified(3)
    assert store.get_embed_model() == "m@1" and store.count_embed_model("m@1") == 3 and store.verified_chunks() == 3
    assert sorted(store.get_all(), key=lambda c: c.chunk_id) == chunks
    with pytest.raises(q.QdrantStoreError, match="holds vectors of"):
        store.stamp_embed_model("other")


# ---- serving limits --------------------------------------------------------------------------------------------------------

class _DownClient:
    """Every request fails in transport; ``collection_exists`` can be made to answer."""

    def __init__(self, exists=False):
        self.exists, self.calls = exists, 0

    def collection_exists(self, name):
        if self.exists:
            return True
        return self._fail()

    def _fail(self, *args, **kwargs):
        from qdrant_client.http.exceptions import ResponseHandlingException

        self.calls += 1
        raise ResponseHandlingException(TimeoutError("timed out"))

    query_points = retrieve = count = get_collection = _fail


@pytest.mark.parametrize("read", [
    lambda store, lexical: store.query([0.0], k=1),
    lambda store, lexical: store.get_chunks(["a"]),
    lambda store, lexical: store.count(),
    lambda store, lexical: store.get_signature(),
    lambda store, lexical: lexical.search("training data", 1),
])
def test_every_read_of_the_served_store_uses_the_serving_limits(monkeypatch, read):
    from config import load_config
    from db import serving

    cfg, waits = load_config(), []
    monkeypatch.setattr(q.call, "__kwdefaults__", q.call.__kwdefaults__ | {"sleep": waits.append})
    client = _DownClient(exists=True)
    store, lexical = serving.open_qdrant(cfg, {}, client=client)
    with pytest.raises(q.QdrantStoreError):
        read(store, lexical)
    s = cfg.store.qdrant
    assert client.calls == s.serving_attempts == 2 and waits == [s.serving_retry_wait_s]
    assert s.serving_timeout_s * s.serving_attempts < s.timeout_s


def test_opening_the_served_store_gives_up_quickly_and_a_build_store_keeps_the_long_retries(monkeypatch):
    from config import load_config
    from db import serving

    cfg, waits = load_config(), []
    monkeypatch.setattr(q.call, "__kwdefaults__", q.call.__kwdefaults__ | {"sleep": waits.append})
    client = _DownClient()
    with pytest.raises(q.QdrantStoreError):
        serving.open_qdrant(cfg, {}, client=client)
    assert client.calls == 2 and waits == [cfg.store.qdrant.serving_retry_wait_s]

    client, waits[:] = _DownClient(), []
    with pytest.raises(q.QdrantStoreError):
        q.QdrantStore(client, "c").count()
    assert client.calls == 4 and waits == [2.0, 4.0, 8.0]
