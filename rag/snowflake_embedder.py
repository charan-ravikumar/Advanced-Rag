"""Snowflake Cortex embeddings (``AI_EMBED``) through the SQL API. Import-safe: no client, no network and no environment at import.

``SnowflakeEmbedder`` implements the ``rag.embedders`` protocol (``encode``, ``encode_documents``, ``encode_query``) for
``snowflake-arctic-embed-l-v2.0`` (1024 dimensions). Texts travel as ONE bound JSON array per statement
(``FLATTEN(PARSE_JSON(?))``), never rendered into SQL. Credentials belong to the ``SqlApi`` the caller passes in; this module reads no
environment and never logs a text, a URL or a key. A transient failure (rate limit, server error, timeout, connection) is retried with
exponential backoff; an auth, quota or bad-request failure is raised at once. Vectors are cached on disk (SQLite) by the hash of the model
and the exact embedded text, so a repeated build, pilot or query costs nothing the second time.

The query prefix (``query_prefix``, for example ``"query: "``) is applied to QUERIES only, as in the model card. Which prefix is used is an
evaluation decision recorded in ``eval/PREREGISTRATION_final.md`` (Deviations), not a default of this module (the default is none).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rag_core.errors import ProviderError

_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
MODEL = "snowflake-arctic-embed-l-v2.0"
DIMS = 1024
CONTEXT_TOKENS = 512  # the window Cortex applies to this model (the "-8k" variant is a different, dearer model)
REVISION = "cortex-ai_embed"


def embed_body(model: str, texts: Sequence[str], *, timeout_s: float, warehouse: str | None = None) -> dict:
    """One statement embedding many texts: the texts are ONE bound JSON array; each result row is ``(index, vector)``."""
    if not _MODEL_NAME.fullmatch(model):  # AI_EMBED takes the model as a string LITERAL (a bound parameter is refused), so it is checked, then rendered
        raise ValueError(f"not a model name: {model!r}")
    body: dict[str, Any] = {
        "statement": f"SELECT f.index, AI_EMBED('{model}', f.value::string)::ARRAY FROM TABLE(FLATTEN(INPUT => PARSE_JSON(?))) f",
        "timeout": max(1, int(timeout_s)),
        "bindings": {"1": {"type": "TEXT", "value": json.dumps(list(texts))}},
    }
    if warehouse:
        body["warehouse"] = warehouse
    return body


def parse_vector(cell: Any) -> list[float]:
    """A vector cell as the SQL API returns it: a JSON array in a string (possibly multi-line) or an already parsed list."""
    values = json.loads(cell) if isinstance(cell, str) else cell
    return [float(x) for x in values]


class VectorCache:
    """Vectors on disk: one SQLite file, key = sha256(model, text), value = float32 bytes. Thread-safe."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (k TEXT PRIMARY KEY, dims INTEGER NOT NULL, v BLOB NOT NULL)")
        self._lock = threading.Lock()

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(model.encode("utf-8") + b"\0" + text.encode("utf-8")).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                marks = ",".join("?" * len(part))
                for k, v in self._db.execute(f"SELECT k, v FROM vectors WHERE k IN ({marks})", part):  # noqa: S608: only placeholders are formatted
                    found[k] = np.frombuffer(v, dtype=np.float32).copy()
        return found

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO vectors (k, dims, v) VALUES (?, ?, ?)",
                                 [(k, len(v), np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()])
            self._db.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()


class SnowflakeEmbedder:
    """``AI_EMBED(model, text)``. ``encode_documents`` embeds the text as given; ``encode_query`` puts ``query_prefix`` in front of it."""

    token_counter = "none"  # this class does not chunk; the chunker's embedder counts tokens

    def __init__(self, api, *, model: str = MODEL, dims: int = DIMS, batch_size: int = 32, query_prefix: str = "", cache_path: str | Path | None = None,
                 attempts: int = 5, wait_s: float = 2.0, timeout_s: float = 300.0, warehouse: str | None = None,
                 sleep: Callable[[float], None] = time.sleep, max_seq_length: int = CONTEXT_TOKENS):
        if batch_size < 1 or attempts < 1:
            raise ValueError("batch_size and attempts must be >= 1")
        self.api, self.dims, self.batch_size, self.query_prefix = api, dims, batch_size, query_prefix
        self.attempts, self.wait_s, self.timeout_s, self.warehouse, self._sleep = attempts, wait_s, timeout_s, warehouse, sleep
        self.name, self.revision, self.max_seq_length = model, REVISION, max_seq_length
        self.cache = None if cache_path is None else VectorCache(cache_path)
        self.calls = self.texts_sent = self.cache_hits = self.retries = 0

    # -- the protocol ----------------------------------------------------------------------
    def encode(self, texts, show_progress_bar: bool = False, **_kwargs):
        if isinstance(texts, str):
            return self._embed([texts])[0]
        return self._embed(list(texts))

    def encode_documents(self, texts):
        return self._embed(list(texts))

    def encode_query(self, text: str):
        return self._embed([self.query_prefix + text])[0]

    def stats(self) -> dict:
        return {"statements": self.calls, "texts_sent": self.texts_sent, "cache_hits": self.cache_hits, "retries": self.retries,
                "query_prefix": self.query_prefix, "batch_size": self.batch_size}

    # -- internals -------------------------------------------------------------------------
    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dims), dtype=np.float32)
        keys = [VectorCache.key(self.name, t) for t in texts]
        cached = {} if self.cache is None else self.cache.get_many(list(dict.fromkeys(keys)))
        missing = [i for i, k in enumerate(keys) if k not in cached]
        self.cache_hits += len(texts) - len(missing)
        fresh: dict[str, np.ndarray] = {}
        todo = list(dict.fromkeys(keys[i] for i in missing))  # one request per distinct text
        by_key = {keys[i]: texts[i] for i in missing}
        for start in range(0, len(todo), self.batch_size):
            part = todo[start : start + self.batch_size]
            vectors = self._batch([by_key[k] for k in part])
            got = dict(zip(part, vectors, strict=True))
            fresh |= got
            if self.cache is not None:
                self.cache.put_many(got)  # after every batch: an interrupted build keeps what it paid for
        lookup = cached | fresh
        return np.stack([lookup[k] for k in keys]).astype(np.float32)

    def _batch(self, texts: list[str]) -> list[np.ndarray]:
        body = embed_body(self.name, texts, timeout_s=self.timeout_s, warehouse=self.warehouse)
        last: ProviderError | None = None
        for attempt in range(self.attempts):
            self.calls += 1
            try:
                rows = self.api.rows(body, timeout_s=self.timeout_s + 30)
                return self._ordered(rows, len(texts))
            except ProviderError as exc:
                last = exc
                if not exc.retryable or attempt == self.attempts - 1:
                    raise
                self.retries += 1
                self._sleep(exc.retry_after_s if exc.retry_after_s else self.wait_s * 2**attempt)
        raise last if last else RuntimeError("unreachable")  # pragma: no cover

    def _ordered(self, rows: list[list], n: int) -> list[np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for index, cell in rows:
            if cell is None:
                raise ProviderError("other", "AI_EMBED returned NULL for a text (over the window, or refused)", error_class="NullEmbedding")
            vector = np.asarray(parse_vector(cell), dtype=np.float32)
            if vector.shape != (self.dims,):
                raise ProviderError("other", f"AI_EMBED returned {vector.shape[0]} dimensions, expected {self.dims}", error_class="DimensionMismatch")
            out[int(index)] = vector
        if sorted(out) != list(range(n)):
            raise ProviderError("other", f"AI_EMBED returned {len(out)} rows for {n} texts", error_class="RowCountMismatch")
        self.texts_sent += n
        return [out[i] for i in range(n)]
