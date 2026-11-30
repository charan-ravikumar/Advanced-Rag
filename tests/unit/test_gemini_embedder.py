"""The Gemini embedder, its cache, the quota limiter and the reindex script: a fake API, a fake clock, no network, no key."""

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from config import cfg
from rag.embedders import Embedder
from rag.embedding_cache import EmbeddingCache, cache_key
from rag.gemini_embedder import (
    EmbeddingError,
    GeminiEmbedder,
    MissingEmbedding,
    batch_cap,
    next_batch,
    project,
    quota_details,
)
from rag.rate_limit import PACIFIC, DailyQuotaExhausted, QuotaExhausted, QuotaLimiter


class Clock:
    def __init__(self, start: str = "2026-11-30T09:00:00"):
        self.t = datetime.fromisoformat(start).replace(tzinfo=PACIFIC).timestamp()
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds


class ApiError(Exception):
    def __init__(self, code, details=None, message="boom"):
        super().__init__(message)
        self.code, self.details, self.message = code, details or {}, message


def quota_error(quota_id: str, delay: str | None = None) -> ApiError:
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota_id, "quotaValue": "100"}]}]
    if delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    return ApiError(429, {"error": {"code": 429, "details": details}})


class FakeClient:
    """Answers like ``client.models.embed_content``; ``failures`` are raised first, one per call."""

    def __init__(self, dims=768, failures=(), reply=None):
        self.models = self
        self.dims, self.failures, self.reply, self.calls = dims, list(failures), reply, []

    def embed_content(self, *, model, contents, config):
        texts = [c.parts[0].text for c in contents]
        assert all(len(c.parts) == 1 for c in contents), "each text must be its own Content, or the API aggregates them"
        self.calls.append({"model": model, "texts": texts, "dims": config.output_dimensionality, "task_type": config.task_type})
        if self.failures:
            raise self.failures.pop(0)
        if self.reply is not None:
            return self.reply(texts)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=self.vector(t)) for t in texts])

    def vector(self, text):
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return (rng.standard_normal(self.dims) * 3).tolist()


def limiter(clock, tmp_path=None, **kwargs):
    defaults = dict(requests_per_minute=100, tokens_per_minute=30000, requests_per_day=1000, working_fraction=0.8)
    return QuotaLimiter(**(defaults | kwargs), clock=clock, sleep=clock.sleep,
                        state_path=None if tmp_path is None else tmp_path / "quota.json")


def embedder(tmp_path, client=None, clock=None, lim=None, **kwargs):
    clock = clock or Clock()
    return GeminiEmbedder(model="gemini-embedding-2", dims=768, cache=EmbeddingCache(tmp_path / "v.sqlite3"),
                          limiter=lim or limiter(clock, tmp_path), client=client or FakeClient(), sleep=clock.sleep, jitter=lambda: 0.0,
                          **kwargs)


# ---- limiter -----------------------------------------------------------------------------------

def test_the_working_limits_are_80_percent_of_the_configured_quota():
    g = cfg.embedding.gemini
    assert (g.requests_per_minute, g.tokens_per_minute, g.requests_per_day, g.working_fraction) == (100, 30000, 1000, 0.8)
    lim = QuotaLimiter(requests_per_minute=g.requests_per_minute, tokens_per_minute=g.tokens_per_minute,
                       requests_per_day=g.requests_per_day, working_fraction=g.working_fraction)
    assert (lim.rpm, lim.tpm, lim.rpd) == (80, 24000, 800)
    assert g.output_dimensionality in (768, 1536) and g.target_tokens_per_request == 12000


def test_the_minute_limits_make_the_caller_wait():
    clock = Clock()
    lim = limiter(clock)
    start = clock()
    lim.acquire(40, 12000)
    lim.acquire(40, 12000)
    assert clock() == start and not clock.slept
    lim.acquire(1, 1)  # requests and tokens are both full
    assert 60 <= clock() - start < 62
    lim.acquire(1, 23999)
    lim.acquire(1, 100)  # tokens alone are the limit
    assert 120 <= clock() - start < 124
    assert lim.waited_s == pytest.approx(sum(clock.slept))


def test_the_daily_limit_stops_and_resets_at_midnight_pacific():
    clock = Clock("2026-11-30T23:00:00")
    lim = limiter(clock, requests_per_day=100)  # 80 working
    lim.acquire(80, 10)
    with pytest.raises(DailyQuotaExhausted) as err:
        lim.acquire(1, 1)
    assert err.value.resets_at.isoformat() == "2026-12-01T00:00:00-08:00" and lim.remaining_today() == 0
    clock.t = err.value.resets_at.timestamp() + 1
    assert lim.remaining_today() == 80
    lim.acquire(1, 1)


def test_the_state_survives_a_restart_so_a_rerun_cannot_spend_it_twice(tmp_path):
    clock = Clock()
    limiter(clock, tmp_path).acquire(80, 20000)
    again = limiter(clock, tmp_path)
    assert again.remaining_today() == 720
    again.acquire(1, 5000)
    assert clock.slept  # the minute window was remembered too
    (tmp_path / "quota.json").write_text("not json")
    with pytest.raises(RuntimeError, match="unreadable"):
        limiter(clock, tmp_path)


def test_a_call_that_can_never_fit_is_an_error_not_a_hang():
    lim = limiter(Clock())
    for requests, tokens in ((81, 1), (1, 24001), (0, 1)):
        with pytest.raises(ValueError):
            lim.acquire(requests, tokens)


# ---- batching ------------------------------------------------------------------------------------

def test_batches_fill_up_to_the_token_target_and_the_input_cap():
    queue = [("t", 5000)] * 5
    assert next_batch(queue, 12000, 100) == 2 and next_batch(queue, 12000, 1) == 1 and next_batch(queue, 100, 100) == 1
    assert next_batch([("t", 100)] * 500, 12000, 100) == 100
    assert batch_cap(100, 80, True) == 40 and batch_cap(100, 80, False) == 100 and batch_cap(10, 80, True) == 10


# ---- embedder ------------------------------------------------------------------------------------

def test_documents_and_queries_use_the_documented_prefixes_and_no_task_type(tmp_path):
    client = FakeClient()
    emb = embedder(tmp_path, client)
    assert isinstance(emb, Embedder)
    docs = emb.encode_documents(["first chunk", "second chunk"])
    query = emb.encode_query("what is it?")
    assert client.calls[0]["texts"] == ["title: none | text: first chunk", "title: none | text: second chunk"]
    assert client.calls[1]["texts"] == ["task: search result | query: what is it?"]
    assert all(c["task_type"] is None and c["dims"] == 768 and c["model"] == "gemini-embedding-2" for c in client.calls)
    assert docs.shape == (2, 768) and query.shape == (768,)
    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), 1.0, rtol=1e-5)


def test_only_texts_that_are_not_cached_are_sent_and_the_order_is_kept(tmp_path):
    client = FakeClient()
    emb = embedder(tmp_path, client)
    first = emb.encode_documents(["a", "b"])
    again = embedder(tmp_path, client)
    got = again.encode_documents(["c", "b", "a", "c"])
    assert client.calls[-1]["texts"] == ["title: none | text: c"] and len(client.calls) == 2
    np.testing.assert_array_equal(got[1], first[1])
    np.testing.assert_array_equal(got[2], first[0])
    np.testing.assert_array_equal(got[0], got[3])
    assert again.stats()["cache_hits"] == 2


def test_the_cache_key_depends_on_the_model_dimension_and_text():
    assert len({cache_key("m", 768, "a"), cache_key("m", 1536, "a"), cache_key("n", 768, "a"), cache_key("m", 768, "b")}) == 4


def test_batches_follow_the_token_target(tmp_path):
    client = FakeClient()
    emb = embedder(tmp_path, client, count_each_input=False)
    texts = [f"{i} " + "word " * 1000 for i in range(30)]
    emb.encode_documents(texts)
    sizes = [sum(emb.count_tokens(t) for t in c["texts"]) for c in client.calls]
    assert all(s <= 12000 for s in sizes) and len(client.calls) < len(texts) and sum(len(c["texts"]) for c in client.calls) == 30


def test_a_429_waits_for_the_servers_delay_and_retries(tmp_path):
    clock = Clock()
    client = FakeClient(failures=[quota_error("EmbedContentRequestsPerMinutePerProject", "37s"), ApiError(503)])
    seen = []
    emb = embedder(tmp_path, client, clock=clock, log=seen.append)
    assert emb.encode_documents(["a"]).shape == (1, 768)
    assert clock.slept == [37.0, 4.0] and len(client.calls) == 3
    assert emb.stats()["http_429"] == 1 and emb.stats()["retries"] == 2 and any("PerMinute" in m for m in seen)
    assert emb.limiter.remaining_today() == 797  # every attempt was counted


def test_backoff_grows_and_gives_up_keeping_what_was_cached(tmp_path):
    clock = Clock()
    client = FakeClient()
    emb = embedder(tmp_path, client, clock=clock, max_retries=3, max_inputs=1)
    emb.encode_documents(["kept"])
    client.failures = [ApiError(429)] * 10
    with pytest.raises(EmbeddingError, match="HTTP 429"):
        emb.encode_documents(["kept", "lost"])
    assert clock.slept == [2.0, 4.0, 8.0]
    assert [t for t, _ in emb.pending([emb.format_document("kept"), emb.format_document("lost")])] == ["title: none | text: lost"]


def test_a_daily_quota_violation_stops_at_once_and_is_remembered(tmp_path):
    clock = Clock()
    client = FakeClient(failures=[quota_error("EmbedContentRequestsPerDayPerProjectPerModel-FreeTier", "20s")])
    emb = embedder(tmp_path, client, clock=clock)
    with pytest.raises(DailyQuotaExhausted):
        emb.encode_documents(["a"])
    assert len(client.calls) == 1 and not clock.slept
    with pytest.raises(DailyQuotaExhausted):  # a rerun the same day sends nothing
        embedder(tmp_path, client, clock=clock).encode_documents(["a"])
    assert len(client.calls) == 1


def test_the_daily_budget_is_used_exactly_then_a_rerun_resumes_the_next_day(tmp_path):
    clock = Clock()
    client = FakeClient()
    texts = [f"text {i}" for i in range(25)]
    first = embedder(tmp_path, client, clock=clock, lim=limiter(clock, tmp_path, requests_per_day=20), max_inputs=7)  # 16 a day
    sent = [first.format_document(t) for t in texts]
    with pytest.raises(QuotaExhausted):
        first.embed_missing(sent)
    assert [len(c["texts"]) for c in client.calls] == [7, 7, 2] and len(first.pending(sent)) == 9
    clock.t = first.limiter.resets_at().timestamp() + 1
    second = embedder(tmp_path, client, clock=clock, lim=limiter(clock, tmp_path, requests_per_day=20), max_inputs=7)
    assert second.embed_missing(sent) == 9 and second.pending(sent) == []
    assert sum(len(c["texts"]) for c in client.calls) == 25


def test_counting_calls_instead_of_texts_needs_fewer_quota_requests(tmp_path):
    emb = embedder(tmp_path, count_each_input=False, max_inputs=100)
    emb.encode_documents([f"t{i}" for i in range(50)])
    assert emb.limiter.remaining_today() == 799


@pytest.mark.parametrize("reply", [
    lambda texts: SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768)]),  # one aggregated vector for two texts
    lambda texts: SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 10)] * len(texts)),
    lambda texts: SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0] * 768)] * len(texts)),
    lambda texts: SimpleNamespace(embeddings=None),
])
def test_a_wrong_reply_is_refused_and_nothing_is_cached(tmp_path, reply):
    emb = embedder(tmp_path, FakeClient(reply=reply))
    with pytest.raises(EmbeddingError):
        emb.encode_documents(["a", "b"])
    assert len(emb.cache) == 0


def test_the_key_never_appears_in_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-very-secret")
    emb = embedder(tmp_path, FakeClient(failures=[ApiError(400, message="bad key AIza-very-secret")]))
    with pytest.raises(EmbeddingError) as err:
        emb.encode_documents(["a"])
    assert "very-secret" not in str(err.value) and "[redacted]" in str(err.value)
    assert err.value.__cause__ is None and err.value.__suppress_context__


def test_without_a_key_nothing_is_sent_and_offline_mode_never_sends(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "must-not-be-used")
    emb = embedder(tmp_path)
    emb._client = None
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY is not set"):
        emb.encode_documents(["a"])
    client = FakeClient()
    with pytest.raises(MissingEmbedding):
        embedder(tmp_path, client, offline=True).encode_documents(["a"])
    assert client.calls == []


def test_the_sdk_sends_one_batch_entry_per_text(tmp_path):
    """The real SDK, offline: two texts must become two requests in one batchEmbedContents call."""
    import json

    from google import genai
    from google.genai import types

    client = genai.Client(api_key="offline-test-key", vertexai=False)
    seen = []

    def fake(method, path, body, http_options=None):
        seen.append((path, body))
        return types.HttpResponse(body=json.dumps({"embeddings": [{"values": [1.0] * 768}] * len(body["requests"])}), headers={})

    client._api_client.request = fake
    emb = embedder(tmp_path, client)
    assert emb.encode_documents(["a", "b"]).shape == (2, 768)
    path, body = seen[0]
    assert path.endswith("gemini-embedding-2:batchEmbedContents")
    assert [r["content"]["parts"][0]["text"] for r in body["requests"]] == ["title: none | text: a", "title: none | text: b"]
    assert all(r["outputDimensionality"] == 768 and "taskType" not in r for r in body["requests"])


@pytest.mark.parametrize("dims", [3072, 128, 2048])
def test_only_dimensions_pgvector_can_index_are_allowed(tmp_path, dims):
    with pytest.raises(ValueError):
        GeminiEmbedder(model="m", dims=dims, cache=EmbeddingCache(tmp_path / "v"), limiter=limiter(Clock()))


def test_the_error_body_is_parsed_defensively():
    assert quota_details(None) == ([], None) and quota_details({"error": "x"}) == ([], None)
    violations, delay = quota_details(quota_error("PerDay", "1.5s").details)
    assert violations[0]["quotaId"] == "PerDay" and delay == 1.5


# ---- projection and the script ---------------------------------------------------------------------

def test_the_projection_spreads_work_over_days_when_each_text_is_a_request():
    clock = Clock()
    sent = [(f"t{i}", 200) for i in range(2000)]
    kwargs = {"requests_per_minute": 80, "tokens_per_minute": 24000, "requests_per_day": 800, "working_fraction": 1.0}
    state = {"day": "", "day_requests": 0, "window": []}
    each = project(sent, limiter_kwargs=kwargs, state=state, now=clock(), target_tokens=12000, max_inputs=40, count_each_input=True)
    assert [s["inputs"] for s in each["sessions"]] == [800, 800, 400] and each["quota_requests"] == 2000
    calls = project(sent, limiter_kwargs=kwargs, state=state, now=clock(), target_tokens=12000, max_inputs=100, count_each_input=False)
    assert len(calls["sessions"]) == 1 and calls["quota_requests"] == calls["http_calls"] == 34
    assert 16 * 60 <= calls["active_seconds"] <= 18 * 60  # 400,000 tokens at 24,000 a minute
    empty = project([], limiter_kwargs=kwargs, state=state, now=clock(), target_tokens=12000, max_inputs=40, count_each_input=True)
    assert empty["sessions"] == [] and empty["finish_epoch"] == clock()


def test_the_dry_run_prints_a_projection_without_a_key_or_a_request(tmp_path):
    from scripts.reindex_gemini import chunk_corpus, dry_run_report, embedded_documents

    corpus = {"p1": {"title": "T", "abstract": "About datasets. " * 20, "full_text": [{"section_name": "A", "paragraphs": ["More. " * 50]}]}}
    from rag.embedders import HashEmbedder

    client = FakeClient()
    emb = embedder(tmp_path, client)
    texts = chunk_corpus(corpus, "recursive", HashEmbedder())
    sent = [emb.format_document(t) for t in texts["p1"]]
    text = dry_run_report(emb, sent, 1, emb.limiter._clock())
    assert "nothing is sent" in text and "(configured)" in text and "for comparison only" in text and client.calls == []
    assert len(emb.cache) == 0 and emb.limiter.remaining_today() == 800
    assert embedded_documents(emb, texts) == []
    emb.embed_missing(sent)
    assert embedded_documents(emb, texts) == ["p1"]


def test_ingestion_stores_the_gemini_vectors_for_the_same_chunks(tmp_path):
    import chromadb
    from chromadb.config import Settings

    from db.store import build_store
    from rag.embedders import HashEmbedder
    from rag.ingestion import ingest_corpus

    corpus = {"p1": {"title": "T", "abstract": "About datasets. " * 20, "full_text": []}}
    store = build_store(cfg, "layout", client=chromadb.PersistentClient(path=str(tmp_path / "c"), settings=Settings(anonymized_telemetry=False)))
    emb = embedder(tmp_path, FakeClient())
    manifest = ingest_corpus(corpus, "layout", store, HashEmbedder(), cfg, vector_embedder=emb, log=lambda *_: None)
    assert manifest["vector_embedder"]["name"] == "gemini-embedding-2" and manifest["vector_embedder"]["dims"] == 768
    chunk = next(store.iter_chunks())
    np.testing.assert_allclose(store.get_vectors([chunk.chunk_id])[chunk.chunk_id], emb.encode_documents([chunk.text])[0], atol=1e-6)
