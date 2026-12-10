"""Query vectors computed once, kept on disk and replayed offline.

``CachedEmbedder`` wraps an embedder (Cortex ``SnowflakeEmbedder`` or local MiniLM). A text is embedded ONE AT A TIME the first time (so the
measured time is the latency of one query embedding, not of a batch), and the vector and that time are stored in a SQLite file. In
``offline`` mode a missing vector is an error (``CacheMiss``): an evaluation run then cannot call the service, and every arm reads identical
vectors. The key holds the model, its revision, the query prefix, the role (``query`` or ``document``) and the exact text.
Import-safe: no network and no model at import."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

DEFAULT_CACHE = Path.home() / ".local" / "share" / "advrag" / "eval_cache" / "query_vectors.sqlite"  # paid work: never deleted without asking


class CacheMiss(KeyError):
    """A vector that the offline cache does not hold."""


class QueryVectorCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS qvec (k TEXT PRIMARY KEY, role TEXT NOT NULL, ms REAL NOT NULL, v BLOB NOT NULL)")
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[np.ndarray, float] | None:
        with self._lock:
            row = self._db.execute("SELECT v, ms FROM qvec WHERE k = ?", (key,)).fetchone()
        return None if row is None else (np.frombuffer(row[0], dtype=np.float32).copy(), float(row[1]))

    def put(self, key: str, role: str, vector, ms: float) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO qvec (k, role, ms, v) VALUES (?, ?, ?, ?)",
                             (key, role, float(ms), np.asarray(vector, dtype=np.float32).tobytes()))
            self._db.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM qvec").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()


class CachedEmbedder:
    """The embedder protocol over a cache. ``prefix`` is only part of the key (the wrapped embedder applies its own query prefix)."""

    def __init__(self, inner, cache: QueryVectorCache, *, offline: bool = False, prefix: str = ""):
        self.inner, self.cache, self.offline, self.prefix = inner, cache, offline, prefix
        self.name, self.revision, self.max_seq_length = inner.name, inner.revision, inner.max_seq_length
        self.dims = getattr(inner, "dims", None)
        self.hits = self.misses = 0

    def key(self, text: str, role: str) -> str:
        return hashlib.sha256("\0".join((self.name, str(self.revision), self.prefix, role, text)).encode("utf-8")).hexdigest()

    def _get(self, text: str, role: str) -> np.ndarray:
        key = self.key(text, role)
        found = self.cache.get(key)
        if found is not None:
            self.hits += 1
            return found[0]
        if self.offline:
            raise CacheMiss(f"no cached {role} vector for a text of {len(text)} characters (model {self.name})")
        t = time.perf_counter()
        vector = self.inner.encode_query(text) if role == "query" else self.inner.encode_documents([text])[0]
        self.cache.put(key, role, vector, (time.perf_counter() - t) * 1000)
        self.misses += 1
        return np.asarray(vector, dtype=np.float32)

    def encode_query(self, text: str):
        return self._get(text, "query")

    def encode_documents(self, texts):
        return np.stack([self._get(t, "document") for t in texts]) if len(texts) else np.zeros((0, self.dims or 0), dtype=np.float32)

    def encode(self, texts, show_progress_bar: bool = False, **kwargs):
        return self.encode_query(texts) if isinstance(texts, str) else self.encode_documents(list(texts))

    def latency_ms(self, text: str, role: str = "query") -> float | None:
        found = self.cache.get(self.key(text, role))
        return None if found is None else found[1]

    def stats(self) -> dict:
        return {"cache_hits": self.hits, "computed": self.misses, "offline": self.offline, "prefix": self.prefix}
