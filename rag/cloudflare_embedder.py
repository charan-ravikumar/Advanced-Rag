"""``@cf/qwen/qwen3-embedding-0.6b`` on Cloudflare Workers AI, behind the ``Embedder`` protocol.

API (developers.cloudflare.com/workers-ai/models/qwen3-embedding-0.6b, read 2026-11-30): ``POST /client/v4/accounts/<id>/ai/run/<model>``
with ``{"documents": [...]}`` (at most 32 texts) or ``{"queries": ..., "instruction": ...}``; the reply is ``{"data": [[...]], "shape": ...}``.
The model's native size is 1024 (its model card: up to 1024). Vectors are checked for that size and L2-normalised here.

Free allowance: 10,000 neurons a day, 1,075 neurons per million input tokens (the pricing page, same date). When Cloudflare refuses further
work, ``CloudflareQuotaExhausted`` is raised: what was already written to the store stays, and a rerun continues from there.

Credentials: ``CLOUDFLARE_ACCOUNT_ID`` and ``CLOUDFLARE_WORKERS_AI_TOKEN`` from the environment, read at the first request, never printed or
logged. Only the host api.cloudflare.com is contacted, and only public text may be sent (CLAUDE.md rule 3). Import-safe: httpx is imported at
the first request."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from rag.embedders import EmbeddingUnavailable
from rag.rate_limit import QuotaExhausted
from rag.tokens import estimate_token_count
from rag_core import metrics

ACCOUNT_VARIABLE, TOKEN_VARIABLE = "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_WORKERS_AI_TOKEN"
BASE_URL = "https://api.cloudflare.com"
MAX_BATCH = 32
NEURONS_PER_MILLION_TOKENS = 1075
FREE_NEURONS_PER_DAY = 10_000
_ACCOUNT = re.compile(r"[0-9a-f]{32}")


class CloudflareError(QuotaExhausted, EmbeddingUnavailable):
    """The API refused or kept failing. (A ``QuotaExhausted``: ingestion stops the same way and a rerun resumes. An
    ``EmbeddingUnavailable``: a search falls back to keywords.)"""


class CloudflareQuotaExhausted(CloudflareError):
    """The daily allowance is used up."""


class CloudflareEmbedder:
    max_seq_length = 8192

    def __init__(self, *, model: str, dims: int, instruction: str, batch_size: int = MAX_BATCH, client: Any = None, max_attempts: int = 5,
                 query_attempts: int = 2, query_timeout_s: float = 5.0, sleep: Callable[[float], None] = time.sleep):
        if not 1 <= batch_size <= MAX_BATCH:
            raise ValueError(f"batch_size must be between 1 and {MAX_BATCH}")
        self.name, self.dims, self.instruction, self.batch_size = model, int(dims), instruction, batch_size
        self.revision = f"workers-ai;dims={dims};documents-without-instruction"  # part of the ingest signature
        self._client, self._max_attempts, self._sleep = client, max_attempts, sleep
        self._query_attempts, self._query_timeout_s = query_attempts, query_timeout_s
        self._requests = self._tokens = 0
        self.query_attempts = self.query_failures = self.query_tokens = 0  # HTTP attempts for questions, those that failed, their tokens

    @classmethod
    def from_config(cls, cfg, **kwargs) -> CloudflareEmbedder:
        q = cfg.embedding.qwen3
        return cls(model=q.model, dims=q.dims, instruction=q.query_instruction, batch_size=q.batch_size, query_attempts=q.query_attempts,
                   query_timeout_s=q.query_timeout_s, **kwargs)

    @property
    def dim(self) -> int:
        return self.dims

    def stats(self) -> dict:
        return {"requests": self._requests, "estimated_tokens": self._tokens, "query_attempts": self.query_attempts,
                "query_failures": self.query_failures, "query_estimated_tokens": self.query_tokens,
                "estimated_neurons": round(self._tokens * NEURONS_PER_MILLION_TOKENS / 1e6, 1)}

    def _path_and_headers(self) -> tuple[str, dict]:
        account, token = os.environ.get(ACCOUNT_VARIABLE, "").strip(), os.environ.get(TOKEN_VARIABLE, "").strip()
        if not account or not token:
            raise CloudflareError(f"{ACCOUNT_VARIABLE} and {TOKEN_VARIABLE} must be set")
        if not _ACCOUNT.fullmatch(account):
            raise CloudflareError(f"{ACCOUNT_VARIABLE} is not a 32-character account id")
        return f"/client/v4/accounts/{account}/ai/run/{self.name}", {"Authorization": f"Bearer {token}"}

    @metrics.dependency("cloudflare")
    def _post(self, body: dict, expected: int, *, query: bool = False) -> Any:
        import numpy as np

        path, headers = self._path_and_headers()
        if self._client is None:
            import logging

            import httpx

            logging.getLogger("httpx").setLevel(logging.WARNING)  # the URL names the account
            self._client = httpx.Client(base_url=BASE_URL, timeout=120)
        attempts = self._query_attempts if query else self._max_attempts
        extra = {"timeout": self._query_timeout_s} if query else {}  # a search must not wait as long as an indexing batch
        for attempt in range(1, attempts + 1):
            self.query_attempts += query
            try:
                reply = self._client.post(path, headers=headers, json=body, **extra)
                status = reply.status_code
            except Exception as exc:  # noqa: BLE001: a transport failure; the message may hold the account id
                status, reason = 0, type(exc).__name__
            else:
                try:
                    payload = reply.json()
                except ValueError:
                    payload = {}
                if status == 200 and payload.get("success", True):
                    vectors = np.asarray((payload.get("result") or {}).get("data") or [], dtype=np.float32)
                    norms = np.linalg.norm(vectors, axis=1, keepdims=True) if vectors.ndim == 2 else None
                    if vectors.shape != (expected, self.dims) or not np.isfinite(vectors).all() or not (norms > 0).all():
                        self.query_failures += query
                        raise CloudflareError(f"expected {expected} finite vectors of {self.dims} numbers, got shape {vectors.shape}")
                    self._requests += 1
                    return vectors / norms
                reason = "; ".join(str(e.get("message", ""))[:200] for e in payload.get("errors") or []) or f"HTTP {status}"
                self.query_failures += query
                if "daily free allocation" in reason.lower() or "4006" in reason:
                    raise CloudflareQuotaExhausted(reason)
                if status not in (408, 429, 500, 502, 503, 504):
                    raise CloudflareError(f"HTTP {status}: {reason}")
            if status == 0:
                self.query_failures += query
            if attempt == attempts:
                raise (CloudflareQuotaExhausted if status == 429 else CloudflareError)(f"gave up after {attempt} attempts: {reason}")
            self._sleep(min(60.0, 2.0**attempt))
        raise AssertionError("unreachable")

    def encode_documents(self, texts: Sequence[str]):
        import numpy as np

        texts = list(texts)
        out = []
        for i in range(0, len(texts), self.batch_size):
            part = texts[i : i + self.batch_size]
            out.append(self._post({"documents": part}, len(part)))
            self._tokens += sum(estimate_token_count(t) for t in part)
        return np.concatenate(out) if out else np.zeros((0, self.dims), dtype=np.float32)

    def encode_query(self, text: str):
        vector = self._post({"queries": [text], "instruction": self.instruction}, 1, query=True)[0]
        tokens = estimate_token_count(f"{self.instruction} {text}")
        self._tokens += tokens
        self.query_tokens += tokens
        return vector

    def encode(self, texts, show_progress_bar: bool = False, **_kwargs):
        return self.encode_documents([texts])[0] if isinstance(texts, str) else self.encode_documents(texts)
