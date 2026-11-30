"""Embeddings on disk, keyed by a hash of the model, the dimension and the exact text sent. One SQLite file; every batch is committed
as soon as it arrives, so an interrupted run loses nothing it paid for. Never deleted by the code.

Import-safe: no I/O at import.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path


def cache_key(model: str, dims: int, text: str) -> str:
    return hashlib.sha256(f"{model}\0{dims}\0{text}".encode()).hexdigest()


class EmbeddingCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, dims INTEGER NOT NULL, vector BLOB NOT NULL)")
        self._conn.commit()

    def get(self, keys: Iterable[str]) -> dict:
        """key -> float32 vector, for the keys that are cached (a row of the wrong size counts as missing)."""
        import numpy as np

        keys = list(keys)
        out: dict = {}
        for i in range(0, len(keys), 500):
            part = keys[i : i + 500]
            marks = ",".join("?" * len(part))
            for key, dims, blob in self._conn.execute(f"SELECT key, dims, vector FROM vectors WHERE key IN ({marks})", part):
                if len(blob) == 4 * dims:
                    out[key] = np.frombuffer(blob, dtype="<f4").copy()
        return out

    def put(self, items: Sequence[tuple[str, object]]) -> None:
        import numpy as np

        rows = [(key, len(vector), np.asarray(vector, dtype="<f4").tobytes()) for key, vector in items]  # type: ignore[arg-type]
        with self._conn:
            self._conn.executemany("INSERT OR REPLACE INTO vectors (key, dims, vector) VALUES (?, ?, ?)", rows)

    def __len__(self) -> int:
        return self._conn.execute("SELECT count(*) FROM vectors").fetchone()[0]

    def close(self) -> None:
        self._conn.close()
