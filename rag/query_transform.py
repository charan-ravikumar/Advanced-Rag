"""Optional query transformation before the two retrieval legs (arms R3 and R4 of eval/PREREGISTRATION_final.md).

Mode ``rewrite``: one search query in the paper's own vocabulary (from the question, the title and the abstract). Mode ``hyde``: a 2-3 sentence
hypothetical passage that would answer the question (from the question only). The Retriever then searches with the ORIGINAL query and the transformed
one and fuses all four ranked lists (dense and bm25 of each) with the existing weighted RRF (``Retriever.retrieve(..., extra_queries=...)``).

The model is called through the Snowflake gateway provider (``rag_core.gateway.SnowflakeSqlProvider``, AI_COMPLETE), temperature 0, one sample. Every
transformation is computed ONCE and kept in a SQLite cache keyed by mode, model, prompt version and the exact inputs; ``offline`` mode never calls the
model (a miss is an error). A failed, empty or truncated transformation is replaced by the original question (the lists then duplicate) and counted.
Import-safe: no client and no network at import; credentials come from the environment only inside the provider."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from rag_core import prompts

DEFAULT_CACHE = Path.home() / ".local" / "share" / "advrag" / "eval_cache" / "query_transforms.sqlite"  # paid work: never deleted without asking
MODEL = "claude-haiku-5-5"
MODES = ("rewrite", "hyde")
ROLE = {"rewrite": "query", "hyde": "document"}  # how the transformed text is embedded: a rewrite is a query, a hypothetical passage a document
MAX_OUTPUT_TOKENS = 1024  # hidden reasoning counts toward the cap
MAX_WORDS = {"rewrite": 40, "hyde": 120}  # a longer reply is taken as a failure of the instruction and replaced


class TransformMiss(KeyError):
    """A transformation the offline cache does not hold."""


@dataclass
class Transformed:
    text: str  # what is searched with (the original question when ``failed``)
    role: str
    failed: bool
    reason: str = ""
    usage: dict = field(default_factory=dict)
    ms: float = 0.0
    cached: bool = False


class TransformCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS tr (k TEXT PRIMARY KEY, record TEXT NOT NULL)")
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT record FROM tr WHERE k = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, key: str, record: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO tr (k, record) VALUES (?, ?)", (key, json.dumps(record, ensure_ascii=False)))
            self._db.commit()

    def all(self) -> list[dict]:
        with self._lock:
            return [json.loads(r[0]) for r in self._db.execute("SELECT record FROM tr")]

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM tr").fetchone()[0])


def cache_key(mode: str, model: str, question: str, title: str, abstract: str) -> str:
    material = "\0".join((mode, model, prompts.TRANSFORM_PROMPT_VERSION, question, title if mode == "rewrite" else "", abstract if mode == "rewrite" else ""))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def clean(mode: str, text: str) -> tuple[str, str]:
    """``(usable text, "")`` or ``("", reason)``."""
    text = " ".join(str(text or "").split())
    if not text:
        return "", "empty"
    if len(text.split()) > MAX_WORDS[mode]:
        return "", "too_long"
    return text, ""


class QueryTransformer:
    def __init__(self, provider=None, cache: TransformCache | None = None, *, model: str = MODEL, offline: bool = False,
                 max_output_tokens: int = MAX_OUTPUT_TOKENS):
        if cache is None:
            raise ValueError("a TransformCache is required: a transformation is computed once")
        self.provider, self.cache, self.model, self.offline, self.max_output_tokens = provider, cache, model, offline, max_output_tokens
        self.calls = 0

    def _call(self, messages: list[dict]) -> tuple[str, dict]:
        from rag_core.gateway import Delta, Final

        text, usage = "", {}
        for item in self.provider.stream(messages, timeout_s=120, max_output_tokens=self.max_output_tokens, temperature=0.0):
            if isinstance(item, Delta):
                text += item.text
            elif isinstance(item, Final):
                usage = {"prompt_tokens": item.prompt_tokens, "completion_tokens": item.completion_tokens, "finish_reason": item.finish_reason}
        return text, usage

    def transform(self, mode: str, question: str, title: str = "", abstract: str = "") -> Transformed:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        key = cache_key(mode, self.model, question, title, abstract)
        record = self.cache.get(key)
        cached = record is not None
        if record is None:
            if self.offline or self.provider is None:
                raise TransformMiss(f"no cached {mode} transformation for this question (model {self.model})")
            t = time.perf_counter()
            try:
                reply, usage = self._call(prompts.transform_messages(mode, question, title, abstract))
                error = ""
            except Exception as exc:  # noqa: BLE001 - a failed call is recorded and replaced by the question, as pre-registered
                reply, usage, error = "", {}, f"{type(exc).__name__}"
            self.calls += 1
            text, reason = clean(mode, reply)
            if not error and usage.get("finish_reason") == "length":
                text, reason = "", "truncated"
            record = {"mode": mode, "model": self.model, "prompt_version": prompts.TRANSFORM_PROMPT_VERSION, "question_sha256":
                      hashlib.sha256(question.encode("utf-8")).hexdigest(), "text": text, "failed": not text, "reason": error or reason,
                      "usage": usage, "ms": (time.perf_counter() - t) * 1000}
            if not error:  # an outage is not cached: the next run tries again
                self.cache.put(key, record)
        failed = bool(record["failed"])
        return Transformed(question if failed else record["text"], "query" if failed else ROLE[mode], failed, record.get("reason", ""),
                           record.get("usage") or {}, float(record.get("ms", 0.0)), cached)

    def extra_queries(self, mode: str, question: str, title: str = "", abstract: str = "") -> list[tuple[str, str]]:
        """What ``Retriever.retrieve(extra_queries=...)`` takes: one ``(text, role)``."""
        t = self.transform(mode, question, title, abstract)
        return [(t.text, t.role)]


class ServingExpander:
    """The served form of the frozen configuration's transform: ``expander(question) -> [(text, role)]`` for ``Retriever.retrieve(extra_queries=...)``.

    One call of the model per NEW question (the in-memory cache answers a repeat). A failed or unusable transformation gives the question itself, as in
    the pre-registered runs (the lists then duplicate); an error that is not a failed call gives no extra query, and the search is the plain hybrid one."""

    def __init__(self, transformer: QueryTransformer, mode: str):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.transformer, self.mode = transformer, mode

    @property
    def identity(self) -> str:
        """Part of an answer's cache key: an answer found with another transform is not the same answer."""
        return f"{self.mode}:{self.transformer.model}:{prompts.TRANSFORM_PROMPT_VERSION}"

    def __call__(self, question: str) -> list[tuple[str, str]]:
        try:
            return self.transformer.extra_queries(self.mode, question)
        except Exception:  # noqa: BLE001 - optional enrichment: never fail a search because of it
            return []
