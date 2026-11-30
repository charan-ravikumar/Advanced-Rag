"""Gemini Embedding 2 behind the ``Embedder`` protocol, with a disk cache and a quota limiter.

What the API documentation requires of this model (https://ai.google.dev/gemini-api/docs/embeddings, read 2026-11-30):
  * There is NO ``task_type`` parameter. The task goes into the text: a query is ``task: search result | query: <q>`` and a document is
    ``title: <title> | text: <chunk>``, with ``title: none`` when there is no title. Chunks are sent with ``title: none``, so the vectors
    see exactly the text the other embedders see.
  * A plain list of strings returns ONE aggregated vector. Each text is therefore wrapped in its own ``Content``, and a reply with
    another number of vectors is refused.
  * The default is 3072 dimensions; truncated dimensions (768, 1536) come back normalised. We normalise again (harmless), because
    cosine search is the only use.
  * At most 8,192 input tokens per text.

Quota: every attempt is counted by ``rag.rate_limit.QuotaLimiter`` before it is sent. A 429 waits (the server's ``retryDelay`` or an
exponential backoff) and retries; a daily quota violation stops with ``DailyQuotaExhausted``. Every batch is cached as soon as it
arrives, so a rerun sends only what is missing.

Key: ``GEMINI_API_KEY`` from the environment, read at the first request; never printed, logged or written. This module reads no ``.env``.
Only public text may be sent (CLAUDE.md rule 3). Import-safe: the SDK is imported at the first request.
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Sequence

from rag.embedding_cache import EmbeddingCache, cache_key
from rag.rate_limit import DailyQuotaExhausted, QuotaExhausted, QuotaLimiter
from rag.tokens import estimate_token_count

KEY_VARIABLE = "GEMINI_API_KEY"
ALLOWED_DIMS = (768, 1536)  # recommended sizes that pgvector's HNSW index (at most 2000) can hold
MAX_INPUT_TOKENS = 8192
DOCUMENT_TEMPLATE = "title: none | text: {content}"
QUERY_TEMPLATE = "task: search result | query: {content}"
FORMAT_VERSION = "title-none;task-search-result"  # part of the ingest signature: a wording change means other vectors
_TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})
_TRANSPORT_MODULES = ("httpx", "httpx2", "httpcore", "httpcore2", "requests", "urllib3")


class EmbeddingError(QuotaExhausted):
    """The API refused or kept failing. Cached work is kept; a rerun resumes. (A ``QuotaExhausted``: ingestion stops the same way.)"""


class MissingEmbedding(QuotaExhausted):
    """Offline mode and a text is not in the cache."""


def quota_details(details) -> tuple[list[dict], float | None]:
    """(quota violations, retry delay in seconds) from the error body of a 429."""
    error = details.get("error", details) if isinstance(details, dict) else {}
    violations: list[dict] = []
    delay = None
    for item in error.get("details", []) if isinstance(error, dict) else []:
        kind = str(item.get("@type", ""))
        if kind.endswith("QuotaFailure"):
            violations += [v for v in item.get("violations", []) if isinstance(v, dict)]
        elif kind.endswith("RetryInfo"):
            try:
                delay = float(str(item.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                delay = None
    return violations, delay


def next_batch(queue: Sequence[tuple[str, int]], target_tokens: int, max_inputs: int) -> int:
    """How many items from the head of ``queue`` (``(text, tokens)``) go into one request: as many as fit ``target_tokens`` and
    ``max_inputs``, and always at least one."""
    total = n = 0
    for _, tokens in queue:
        if n and (total + tokens > target_tokens or n >= max_inputs):
            break
        total += tokens
        n += 1
        if n >= max_inputs:
            break
    return n


def batch_cap(max_inputs: int, working_rpm: int, count_each_input: bool) -> int:
    """Texts per request. When each text is a request, at most half the minute quota, so that two batches fit in every minute
    (one batch of more than half would leave the rest of the minute unused)."""
    return min(max_inputs, max(1, working_rpm // 2)) if count_each_input else max_inputs


class GeminiEmbedder:
    token_counter = "estimate"
    max_seq_length = MAX_INPUT_TOKENS

    def __init__(self, *, model: str, dims: int, cache: EmbeddingCache, limiter: QuotaLimiter, target_tokens: int = 12000,
                 max_inputs: int = 100, count_each_input: bool = True, max_retries: int = 6, offline: bool = False, client=None,
                 sleep: Callable[[float], None] = time.sleep, jitter: Callable[[], float] = random.random,
                 log: Callable[[str], None] = lambda _message: None):
        if dims not in ALLOWED_DIMS:
            raise ValueError(f"output_dimensionality must be one of {ALLOWED_DIMS}, got {dims}")
        if target_tokens > limiter.tpm:
            raise ValueError(f"target_tokens_per_request ({target_tokens}) is above the working tokens per minute ({limiter.tpm})")
        if max_inputs < 1:
            raise ValueError("max_inputs_per_request must be at least 1")
        self.name, self.dims = model, int(dims)
        self.revision = f"dims={dims};{FORMAT_VERSION}"
        self.cache, self.limiter = cache, limiter
        self.target_tokens, self.count_each_input = int(target_tokens), bool(count_each_input)
        self.max_inputs = batch_cap(int(max_inputs), limiter.rpm, self.count_each_input)
        self.configured_max_inputs = int(max_inputs)
        self.max_retries, self.offline = int(max_retries), offline
        self._client, self._sleep, self._jitter, self.log = client, sleep, jitter, log
        self.calls = self.inputs_sent = self.tokens_estimated = self.cache_hits = self.retries = self.rate_limited = 0
        self.backoff_s = 0.0

    @classmethod
    def from_config(cls, cfg, *, cache_dir=None, **kwargs) -> GeminiEmbedder:
        from db.store import resolve_store_path

        g = cfg.embedding.gemini
        root = resolve_store_path(str(cache_dir or g.cache_dir))
        limiter = kwargs.pop("limiter", None) or QuotaLimiter(
            requests_per_minute=g.requests_per_minute, tokens_per_minute=g.tokens_per_minute, requests_per_day=g.requests_per_day,
            working_fraction=g.working_fraction, state_path=root / f"quota_{g.model}.json")
        return cls(model=g.model, dims=g.output_dimensionality, cache=kwargs.pop("cache", None) or EmbeddingCache(root / "vectors.sqlite3"),
                   limiter=limiter, target_tokens=g.target_tokens_per_request, max_inputs=g.max_inputs_per_request,
                   count_each_input=g.count_each_input_as_request, max_retries=g.max_retries, **kwargs)

    # -- text ---------------------------------------------------------------------------------
    @staticmethod
    def format_document(text: str) -> str:
        return DOCUMENT_TEMPLATE.format(content=text)

    @staticmethod
    def format_query(text: str) -> str:
        return QUERY_TEMPLATE.format(content=text)

    def count_tokens(self, text: str) -> int:
        """A deliberately high estimate (no tokenizer is called): the limiter must not undercount."""
        return estimate_token_count(text)

    def _key(self, sent: str) -> str:
        return cache_key(self.name, self.dims, sent)

    def pending(self, sent: Sequence[str]) -> list[tuple[str, int]]:
        """``(text, tokens)`` for the distinct texts that are not cached, in order."""
        distinct = list(dict.fromkeys(sent))
        have = self.cache.get(self._key(t) for t in distinct)
        todo = [(t, self.count_tokens(t)) for t in distinct if self._key(t) not in have]
        too_long = sum(tokens > min(MAX_INPUT_TOKENS, self.limiter.tpm) for _, tokens in todo)
        if too_long:
            raise ValueError(f"{too_long} texts are too long for one request")
        return todo

    # -- API ----------------------------------------------------------------------------------
    def _sdk_client(self):
        if self._client is None:
            key = os.environ.get(KEY_VARIABLE)
            if not key:
                raise EmbeddingError(f"{KEY_VARIABLE} is not set")
            from google import genai
            from google.genai import types

            # api_key is passed explicitly (the SDK would prefer GOOGLE_API_KEY); no automatic retries: the limiter must see each one
            self._client = genai.Client(api_key=key, vertexai=False, http_options=types.HttpOptions(timeout=120_000))
        return self._client

    def _request(self, texts: list[str]):
        from google.genai import types

        contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]  # one Content = one vector
        return self._sdk_client().models.embed_content(model=self.name, contents=contents,
                                                       config=types.EmbedContentConfig(output_dimensionality=self.dims))

    @staticmethod
    def _scrub(message: object) -> str:
        text = str(message)[:300]
        key = os.environ.get(KEY_VARIABLE)
        return text.replace(key, "[redacted]") if key else text

    def _vectors(self, response, expected: int) -> list:
        import numpy as np

        got = list(getattr(response, "embeddings", None) or [])
        if len(got) != expected:
            raise EmbeddingError(f"asked for {expected} vectors, got {len(got)} (an aggregated reply?): nothing was cached")
        out = []
        for item in got:
            vector = np.asarray(item.values, dtype=np.float32)
            norm = float(np.linalg.norm(vector)) if vector.shape == (self.dims,) else 0.0
            if not np.isfinite(norm) or norm == 0.0:
                raise EmbeddingError(f"the API returned a vector that is not {self.dims} finite, non-zero numbers: nothing was cached")
            out.append(vector / norm)
        return out

    def _send(self, texts: list[str], tokens: int) -> list:
        """One batch, with retries. Every attempt is counted against the quota first."""
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire(len(texts) if self.count_each_input else 1, tokens)
            self.calls += 1
            try:
                response = self._request(texts)
            except QuotaExhausted:
                raise
            except Exception as exc:
                code = getattr(exc, "code", None)
                transport = type(exc).__module__.split(".")[0] in _TRANSPORT_MODULES or isinstance(exc, (ConnectionError, TimeoutError))
                server_delay = None
                if code == 429:
                    self.rate_limited += 1
                    violations, server_delay = quota_details(getattr(exc, "details", None))
                    for v in violations:
                        self.log(f"429 quota violation: id={v.get('quotaId')} limit={v.get('quotaValue')}")
                    if any("perday" in str(v.get("quotaId", "")).lower() for v in violations):
                        raise self.limiter.mark_day_exhausted() from None
                if not (code in _TRANSIENT_CODES or transport) or attempt >= self.max_retries:
                    what = f"HTTP {code}" if code else type(exc).__name__
                    raise EmbeddingError(f"the embedding request failed ({what}) after {attempt + 1} attempt(s): "
                                         f"{self._scrub(getattr(exc, 'message', None) or '')}") from None
                backoff = min(120.0, 2.0 ** (attempt + 1)) * (1 + 0.25 * self._jitter())
                delay = max(backoff, server_delay or 0.0)
                self.retries += 1
                self.backoff_s += delay
                self.log(f"{'HTTP ' + str(code) if code else type(exc).__name__}: waiting {delay:.1f}s, then retry {attempt + 1}")
                self._sleep(delay)
                continue
            vectors = self._vectors(response, len(texts))
            self.inputs_sent += len(texts)
            self.tokens_estimated += tokens
            return vectors
        raise AssertionError("unreachable")

    def embed_missing(self, sent: Sequence[str], progress: Callable[[int, int], None] | None = None) -> int:
        """Embed and cache every text of ``sent`` (already formatted) that is missing. Returns how many were embedded. Raises
        ``DailyQuotaExhausted`` or ``EmbeddingError``; everything embedded before that stays cached."""
        todo = self.pending(sent)
        done = 0
        while done < len(todo):
            if self.offline:
                raise MissingEmbedding(f"{len(todo) - done} texts are not in the cache")
            limit = self.max_inputs
            if self.count_each_input:  # fill the day's budget exactly; with nothing left, acquire() raises
                limit = max(1, min(limit, self.limiter.remaining_today()))
            n = next_batch(todo[done : done + limit], self.target_tokens, limit)
            batch = todo[done : done + n]
            texts = [t for t, _ in batch]
            vectors = self._send(texts, sum(k for _, k in batch))
            self.cache.put([(self._key(t), v) for t, v in zip(texts, vectors)])
            done += n
            if progress:
                progress(done, len(todo))
        return done

    def _embed(self, sent: list[str]):
        import numpy as np

        if not sent:
            return np.zeros((0, self.dims), dtype=np.float32)
        todo = {t for t, _ in self.pending(sent)}
        self.cache_hits += sum(t not in todo for t in sent)
        self.embed_missing(sent)
        have = self.cache.get(self._key(t) for t in sent)
        return np.stack([have[self._key(t)] for t in sent])

    # -- the Embedder protocol ------------------------------------------------------------------
    def encode_documents(self, texts: Sequence[str]):
        return self._embed([self.format_document(t) for t in texts])

    def encode_query(self, text: str):
        return self._embed([self.format_query(text)])[0]

    def encode(self, texts, show_progress_bar: bool = False, **_kwargs):
        """Passages (the protocol's symmetric entry point); a question must go through ``encode_query``."""
        if isinstance(texts, str):
            return self.encode_documents([texts])[0]
        return self.encode_documents(list(texts))

    def stats(self) -> dict:
        return {"calls": self.calls, "inputs_embedded": self.inputs_sent, "tokens_estimated": self.tokens_estimated,
                "cache_hits": self.cache_hits, "retries": self.retries, "http_429": self.rate_limited,
                "backoff_wait_s": round(self.backoff_s, 1), "quota_wait_s": round(self.limiter.waited_s, 1),
                "count_each_input_as_request": self.count_each_input}


def project(sent: Sequence[tuple[str, int]], *, limiter_kwargs: dict, state: dict, now: float, target_tokens: int, max_inputs: int,
            count_each_input: bool) -> dict:
    """Simulate sending ``sent`` (``(text, tokens)``, the texts still missing) with the real limiter on a fake clock: sessions, calls
    and waiting time, assuming instant replies, no 429 and a rerun as soon as the daily quota resets."""
    clock = [now]
    limiter = QuotaLimiter(**limiter_kwargs, clock=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    limiter.restore(state)
    done = calls = 0
    sessions: list[dict] = []
    session_start, session_done = now, 0
    while done < len(sent):
        limit = max_inputs
        if count_each_input:
            limit = max(1, min(limit, limiter.remaining_today()))
        n = next_batch(sent[done : done + limit], target_tokens, limit)
        try:
            limiter.acquire(n if count_each_input else 1, sum(k for _, k in sent[done : done + n]))
        except DailyQuotaExhausted as exc:
            if session_done:
                sessions.append({"inputs": session_done, "seconds": clock[0] - session_start})
            clock[0] = exc.resets_at.timestamp() + 1
            session_start, session_done = clock[0], 0
            continue
        done += n
        calls += 1
        session_done += n
    if session_done:
        sessions.append({"inputs": session_done, "seconds": clock[0] - session_start})
    return {"inputs": len(sent), "tokens_estimated": sum(k for _, k in sent), "http_calls": calls,
            "quota_requests": len(sent) if count_each_input else calls, "sessions": sessions,
            "active_seconds": sum(s["seconds"] for s in sessions), "finish_epoch": clock[0] if sent else now}
