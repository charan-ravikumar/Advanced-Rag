"""Client-side BM25 term weights for a sparse vector index that applies IDF itself (Qdrant's ``Modifier.IDF``).

Tokens are exactly those of SQLite's FTS5 ``porter unicode61`` tokenizer (the one the FTS5 index uses), obtained from a throwaway in-memory
table: nothing is written to disk. A document's weight for a term is the term-frequency part of Okapi BM25,
``tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avglen))`` with FTS5's k1 and b; the server multiplies it by the term's IDF at query time.
A query's weight for a term is the number of its distinct words that give that term (FTS5 searches for every distinct word).

``avglen`` is fixed per collection when it is created, so the same text always gets the same vector. Term ids are 32-bit hashes.
Import-safe; thread-safe (every call uses its own connection)."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence

from rag.lexical import query_words

K1, B = 1.2, 0.75
EMPTY_TERM_ID = 0  # a chunk without any token gets this id with weight 0, so that every chunk has a sparse vector

Sparse = tuple[list[int], list[float]]


def term_id(term: str) -> int:
    return int.from_bytes(hashlib.sha1(term.encode("utf-8")).digest()[:4], "big")  # noqa: S324: an id, not a security hash


def term_counts(texts: Sequence[str]) -> list[dict[str, int]]:
    """For every text, term -> number of occurrences, as FTS5 ``porter unicode61`` tokenizes it."""
    out: list[dict[str, int]] = [{} for _ in texts]
    if not texts:
        return out
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='porter unicode61')")
        conn.execute("CREATE VIRTUAL TABLE v USING fts5vocab(t, 'instance')")
        conn.executemany("INSERT INTO t(rowid, x) VALUES (?, ?)", enumerate(texts, 1))
        for doc, term, n in conn.execute("SELECT doc, term, count(*) FROM v GROUP BY doc, term"):
            out[doc - 1][term] = n
    finally:
        conn.close()
    return out


def average_length(texts: Sequence[str]) -> float:
    """Mean number of tokens per text (``avglen``)."""
    if not texts:
        raise ValueError("no texts")
    return sum(sum(c.values()) for c in term_counts(texts)) / len(texts)


def _vector(weights: dict[str, float]) -> Sparse:
    by_id: dict[int, float] = {}
    for term, weight in weights.items():
        key = term_id(term)
        by_id[key] = by_id.get(key, 0.0) + weight  # two terms sharing a hash share a slot
    ids = sorted(by_id)
    return ids, [by_id[i] for i in ids]


def document_vectors(texts: Sequence[str], avglen: float) -> list[Sparse]:
    if avglen <= 0:
        raise ValueError("avglen must be positive")
    out = []
    for counts in term_counts(texts):
        length = sum(counts.values())
        norm = K1 * (1 - B + B * length / avglen)
        weights = {t: tf * (K1 + 1) / (tf + norm) for t, tf in counts.items()}
        out.append(_vector(weights) if weights else ([EMPTY_TERM_ID], [0.0]))
    return out


def query_vector(query: str) -> Sparse:
    """``([], [])`` when the query has no searchable word."""
    weights: dict[str, float] = {}
    for counts in term_counts(query_words(query)):
        for term in counts:
            weights[term] = weights.get(term, 0.0) + 1.0
    return _vector(weights)


def collisions(texts: Sequence[str]) -> int:
    """Number of distinct terms of ``texts`` that share their id with another term."""
    by_id: dict[int, set[str]] = {}
    for counts in term_counts(texts):
        for term in counts:
            by_id.setdefault(term_id(term), set()).add(term)
    return sum(len(terms) for terms in by_id.values() if len(terms) > 1)
