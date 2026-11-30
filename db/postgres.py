"""Postgres behind the ``VectorStore`` and ``LexicalIndex`` protocols, so callers do not change.

* Dense search: pgvector with an HNSW index (cosine distance).
* Lexical search, one of two rankings over the same table:
    ``tsvector``  Postgres full-text search (``to_tsvector('english', ...)``, GIN index, ``ts_rank_cd``): stock Postgres.
    ``bm25``      ParadeDB's ``pg_search`` extension (Okapi BM25, Porter stemmer): needs an image that ships it.

Importing this module does no I/O and does not import psycopg.

Local only: ``check_local_dsn`` refuses any host that is not this machine, including one that would come from the libpq environment
variables. Like the Chroma store, there is deliberately no "clear collection" method: the only deletion is ``delete_by_doc``.

Layout, in one schema (``store.postgres.schema``), one pair of tables per collection:
  <collection>       one row per chunk with its metadata and ``embedding vector(<dims>)``; HNSW index and a btree on doc_id
  <collection>_lex   chunk_id, doc_id, text, tsv (generated); GIN index, plus a bm25 index when the ranking is ``bm25``
  ingest_state       collection -> ingest signature
The two tables are separate on purpose: ``ingest_corpus`` deletes a document from the lexical index before it writes the vectors,
which must never touch the vector rows.

Vector search has two paths. With a ``doc_id`` filter the matching rows are selected first and ranked EXACTLY (an HNSW scan that
filters afterwards returns too few rows when the filter is selective, for example one paper of 200). Without a filter the HNSW index
is used, with ``ef_search`` raised to at least ``k``.
"""

from __future__ import annotations

import math
import os
import queue
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from rag.lexical import query_words
from rag.schemas_ingest import Chunk

LEXICAL_RANKINGS = ("tsvector", "bm25")
DSN_VARIABLE = "ADVRAG_PG_DSN"
MAX_HNSW_DIMS = 2000  # pgvector's HNSW limit for the vector type
MAX_EF_SEARCH = 1000  # pgvector's upper bound for hnsw.ef_search
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]{0,50}")
_META_COLUMNS = ("chunk_id", "doc_id", "section", "chunk_idx", "char_start", "char_end", "strategy", "text_hash", "doc_version")
BM25_TOKENIZER = "pdb.simple('stemmer=english', 'ascii_folding=true')"  # the nearest to FTS5's 'porter unicode61'


# ---- connection --------------------------------------------------------------------------------

def check_local_dsn(dsn: str) -> str:
    """``dsn`` unchanged if every server it can reach is on this machine, else ``RuntimeError``. The message never repeats the DSN
    (it may hold a password)."""
    from psycopg.conninfo import conninfo_to_dict

    try:
        info = conninfo_to_dict(dsn)
    except Exception:
        raise RuntimeError("the Postgres connection string could not be parsed") from None
    if info.get("service") or os.environ.get("PGSERVICE"):
        raise RuntimeError("a Postgres 'service' is refused: it can point anywhere; give an explicit local host")
    host = str(info.get("host") or "")
    hostaddr = str(info.get("hostaddr") or os.environ.get("PGHOSTADDR") or "")
    if not host:
        raise RuntimeError("the Postgres connection string must name a local host (otherwise PGHOST decides where it goes)")
    hosts = host.split(",") + (hostaddr.split(",") if hostaddr else [])
    if not all(h in _LOCAL_HOSTS or h.startswith("/") for h in hosts):
        raise RuntimeError("only a Postgres server on this machine is allowed (localhost, 127.0.0.1, ::1 or a Unix socket)")
    return dsn


def resolve_dsn(cfg, dsn: str | None = None) -> str:
    """The ``dsn`` argument, else ``ADVRAG_PG_DSN``, else ``store.postgres.dsn``; always checked to be local."""
    raw = dsn or os.environ.get(DSN_VARIABLE) or cfg.store.postgres.dsn
    return check_local_dsn(raw)


def describe_dsn(dsn: str) -> str:
    """``host:port/dbname`` for manifests and logs: never the user or the password."""
    from psycopg.conninfo import conninfo_to_dict

    info = conninfo_to_dict(dsn)
    return f"{info.get('host', '')}:{info.get('port', 5432)}/{info.get('dbname', '')}"


class PgPool:
    """A fixed pool of autocommit connections, opened on first use; a broken one is replaced. A caller waits when all are busy, so the
    store and the index are safe to use from several threads."""

    def __init__(self, dsn: str, size: int = 4):
        if size < 1:
            raise ValueError("the pool needs at least one connection")
        self.dsn, self.size = check_local_dsn(dsn), size
        self._free: queue.Queue = queue.Queue()
        for _ in range(size):
            self._free.put(None)

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.dsn, autocommit=True, connect_timeout=10)
        try:
            try:
                register_vector(conn)
            except psycopg.ProgrammingError:  # a new database: the extension is not there yet
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                register_vector(conn)
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def connection(self) -> Iterator[Any]:
        conn = self._free.get()
        try:
            if conn is None or conn.closed or conn.broken:
                conn = None
                conn = self._connect()
            yield conn
        finally:
            self._free.put(conn)

    def close(self) -> None:
        held = [self._free.get() for _ in range(self.size)]
        for conn in held:
            if conn is not None:
                conn.close()
            self._free.put(None)


def _identifier(name: str) -> str:
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError(f"not a valid table or schema name: {name!r}")
    return name


def _doc_filter(where: dict | None) -> list[str] | None:
    """The doc ids a Chroma-style ``where`` asks for (``None`` = no filter). Only the doc_id forms the callers use are understood;
    anything else raises, because ignoring a filter would return other papers' text."""
    if where is None:
        return None
    if set(where) != {"doc_id"}:
        raise ValueError(f"only a doc_id filter is supported, got {sorted(where)}")
    value = where["doc_id"]
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict) and len(value) == 1:
        op, operand = next(iter(value.items()))
        if op == "$eq" and isinstance(operand, str):
            return [operand]
        if op == "$in" and not isinstance(operand, str):
            return list(operand)
    raise ValueError(f"unsupported doc_id filter: {value!r}")


class _Table:
    """What the vector store and the lexical index share: a pool, a table and per-document reads."""

    def __init__(self, pool: PgPool, schema: str, table: str):
        self.pool = pool
        self.schema = _identifier(schema)
        self._table_name = _identifier(table)
        self._t = f'"{self.schema}"."{self._table_name}"'  # both parts are validated identifiers

    def _rows(self, sql: str, params: Any = None) -> list[tuple]:
        with self.pool.connection() as conn:
            return conn.execute(sql, params).fetchall()

    def _ensure(self, statements: Sequence[str]) -> None:
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (self.schema,))  # two processes may create it at once
            for statement in statements:
                conn.execute(statement)

    def count(self) -> int:
        return self._rows(f"SELECT count(*) FROM {self._t}")[0][0]

    def doc_chunk_ids(self, doc_id: str) -> set[str]:
        return {r[0] for r in self._rows(f"SELECT chunk_id FROM {self._t} WHERE doc_id = %s", (doc_id,))}

    def doc_ids(self) -> set[str]:
        return {r[0] for r in self._rows(f"SELECT DISTINCT doc_id FROM {self._t}")}

    def delete_by_doc(self, doc_id: str) -> int:
        with self.pool.connection() as conn:
            return conn.execute(f"DELETE FROM {self._t} WHERE doc_id = %s", (doc_id,)).rowcount


# ---- vector store ------------------------------------------------------------------------------

class PostgresStore(_Table):
    """``db.store.VectorStore`` over one pgvector table."""

    def __init__(self, pool: PgPool, collection: str, dims: int, *, schema: str = "advrag", m: int = 16, ef_construction: int = 100,
                 ef_search: int = 100, force_index: bool = True):
        """``force_index``: unfiltered searches use the HNSW index even when the planner would rather scan a small table."""
        if not 1 <= dims <= MAX_HNSW_DIMS:
            raise ValueError(f"pgvector HNSW supports 1 to {MAX_HNSW_DIMS} dimensions, got {dims}")
        super().__init__(pool, schema, collection)
        self.name, self.dims = collection, int(dims)
        self.m, self.ef_construction, self.ef_search, self.force_index = int(m), int(ef_construction), int(ef_search), bool(force_index)
        self._state = f'"{self.schema}"."ingest_state"'
        self._create()

    def _create(self) -> None:
        self._ensure([
            "CREATE EXTENSION IF NOT EXISTS vector",
            f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"',
            f"CREATE TABLE IF NOT EXISTS {self._state} (collection text PRIMARY KEY, signature text NOT NULL)",
            f"CREATE TABLE IF NOT EXISTS {self._t} (chunk_id text PRIMARY KEY, doc_id text NOT NULL, section text NOT NULL, "
            "chunk_idx integer NOT NULL, char_start integer NOT NULL, char_end integer NOT NULL, strategy text NOT NULL, "
            f"text_hash text NOT NULL, doc_version text NOT NULL, text text NOT NULL, embedding vector({self.dims}) NOT NULL)",
            f'CREATE INDEX IF NOT EXISTS "{self.name}_doc" ON {self._t} (doc_id)',
            f'CREATE INDEX IF NOT EXISTS "{self.name}_hnsw" ON {self._t} USING hnsw (embedding vector_cosine_ops) '
            f"WITH (m = {self.m}, ef_construction = {self.ef_construction})",
        ])
        found = self._rows("SELECT atttypmod FROM pg_attribute WHERE attrelid = %s::regclass AND attname = 'embedding'", (self._t,))[0][0]
        if found != self.dims:
            raise RuntimeError(f"{self.name} holds {found}-dimensional vectors, not {self.dims}: use another collection for another embedder")

    # -- signature ----------------------------------------------------------------------------
    def get_signature(self) -> str | None:
        rows = self._rows(f"SELECT signature FROM {self._state} WHERE collection = %s", (self.name,))
        return rows[0][0] if rows else None

    def set_signature(self, signature: str) -> None:
        with self.pool.connection() as conn:
            conn.execute(f"INSERT INTO {self._state} (collection, signature) VALUES (%s, %s) "
                         "ON CONFLICT (collection) DO UPDATE SET signature = EXCLUDED.signature", (self.name, signature))

    # -- writes -------------------------------------------------------------------------------
    def _vector(self, values: Sequence[float]):
        import numpy as np

        vec = np.asarray(values, dtype=np.float32)
        if vec.shape != (self.dims,):
            raise ValueError(f"expected a vector of {self.dims} dimensions, got shape {vec.shape}")
        if not np.isfinite(vec).all():
            raise ValueError("a vector holds NaN or infinity")
        return vec

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Insert or replace the chunks in ONE transaction: a crash leaves the previous state."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        columns = (*_META_COLUMNS, "text", "embedding")
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns[1:])
        sql = (f"INSERT INTO {self._t} ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))}) "
               f"ON CONFLICT (chunk_id) DO UPDATE SET {updates}")
        rows = [(*(c.to_metadata()[k] for k in _META_COLUMNS), c.text, self._vector(e)) for c, e in zip(chunks, embeddings)]
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(sql, rows)

    # -- search -------------------------------------------------------------------------------
    def _search_sql(self, filtered: bool) -> str:
        columns = ", ".join((*_META_COLUMNS, "text"))
        if filtered:  # MATERIALIZED: filter first, then rank exactly; the HNSW index cannot be used and rows cannot be lost
            return (f"WITH f AS MATERIALIZED (SELECT {columns}, embedding FROM {self._t} WHERE doc_id = ANY(%(docs)s)) "
                    f"SELECT {columns}, embedding <=> %(q)s AS distance FROM f ORDER BY distance, chunk_id LIMIT %(k)s")
        # ORDER BY must be the distance alone for the index to serve it (the retriever breaks ties by chunk_id)
        return f"SELECT {columns}, embedding <=> %(q)s AS distance FROM {self._t} ORDER BY embedding <=> %(q)s LIMIT %(k)s"

    def _prepare_ann(self, conn, k: int) -> None:
        conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(min(max(self.ef_search, k), MAX_EF_SEARCH)),))
        if self.force_index:
            for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
                conn.execute("SELECT set_config(%s, 'off', true)", (setting,))

    def query(self, embedding: Sequence[float], k: int, where: dict | None = None) -> list[dict[str, Any]]:
        docs = _doc_filter(where)
        if k <= 0 or (docs is not None and not docs):
            return []
        if docs is None and k > MAX_EF_SEARCH:
            raise ValueError(f"an HNSW search returns at most {MAX_EF_SEARCH} rows, got k={k}")
        params = {"q": self._vector(embedding), "k": int(k), "docs": docs}
        with self.pool.connection() as conn, conn.transaction():
            if docs is None:
                self._prepare_ann(conn, k)
            rows = conn.execute(self._search_sql(docs is not None), params).fetchall()
        n = len(_META_COLUMNS)
        return [{"chunk_id": r[0], "text": r[n], "metadata": dict(zip(_META_COLUMNS, r[:n])), "distance": float(r[n + 1])} for r in rows]

    def explain(self, embedding: Sequence[float], k: int, where: dict | None = None) -> list[str]:
        """The plan of the same search (recorded by evaluation runs: it shows whether the HNSW index served it)."""
        docs = _doc_filter(where)
        params = {"q": self._vector(embedding), "k": int(k), "docs": docs}
        with self.pool.connection() as conn, conn.transaction():
            if docs is None:
                self._prepare_ann(conn, k)
            rows = conn.execute("EXPLAIN (COSTS OFF) " + self._search_sql(docs is not None), params).fetchall()
        # the query vector is printed inside the plan: cut it out
        return [re.sub(r"'\[[^']*\]'", "'[...]'", r[0]) for r in rows]

    # -- reads --------------------------------------------------------------------------------
    def get_doc_versions(self, doc_id: str) -> set[str]:
        return {r[0] for r in self._rows(f"SELECT DISTINCT doc_version FROM {self._t} WHERE doc_id = %s", (doc_id,))}

    def doc_chunk_idxs(self, doc_id: str) -> list[int]:
        return [r[0] for r in self._rows(f"SELECT chunk_idx FROM {self._t} WHERE doc_id = %s ORDER BY chunk_idx", (doc_id,))]

    def is_doc_complete(self, doc_id: str) -> bool:
        idxs = self.doc_chunk_idxs(doc_id)
        return bool(idxs) and idxs == list(range(len(idxs)))

    def get_chunks(self, ids: Sequence[str]) -> list[Chunk]:
        columns = (*_META_COLUMNS, "text")
        rows = self._rows(f"SELECT {', '.join(columns)} FROM {self._t} WHERE chunk_id = ANY(%s)", (list(ids),))
        return [Chunk(**dict(zip(columns, r))) for r in rows]

    def get_vectors(self, ids: Sequence[str]) -> dict[str, Any]:
        """chunk_id -> stored vector (numpy float32), for parity checks after a copy."""
        import numpy as np

        rows = self._rows(f"SELECT chunk_id, embedding FROM {self._t} WHERE chunk_id = ANY(%s)", (list(ids),))
        return {r[0]: np.asarray(r[1].to_numpy() if hasattr(r[1], "to_numpy") else r[1], dtype=np.float32) for r in rows}

    def iter_chunks(self, batch_size: int = 1000) -> Iterator[Chunk]:
        columns = (*_META_COLUMNS, "text")
        last = ""
        while True:
            rows = self._rows(f"SELECT {', '.join(columns)} FROM {self._t} WHERE chunk_id > %s ORDER BY chunk_id LIMIT %s", (last, batch_size))
            if not rows:
                return
            for r in rows:
                yield Chunk(**dict(zip(columns, r)))
            last = rows[-1][0]

    def get_all(self) -> list[Chunk]:
        return list(self.iter_chunks())

    def analyze(self) -> None:
        """Refresh the planner statistics (after a bulk load)."""
        with self.pool.connection() as conn:
            conn.execute(f"VACUUM ANALYZE {self._t}")


# ---- lexical index -----------------------------------------------------------------------------

def tsquery_text(query: str) -> str | None:
    """The same words as the FTS5 leg, OR-ed, as ``to_tsquery`` input. Words hold letters and digits only (``query_words``), so a
    quoted word can neither break the syntax nor act as an operator. ``None`` when there is no word."""
    words = query_words(query)
    return " | ".join(f"'{w}'" for w in words) if words else None


def finite_score(value: Any) -> float:
    score = float(value)
    return score if math.isfinite(score) else 0.0


class PostgresLexicalIndex(_Table):
    """``rag.lexical.LexicalIndex`` over one Postgres table; ``ranking`` picks ``ts_rank_cd`` or BM25. Scores: higher is better."""

    def __init__(self, pool: PgPool, collection: str, *, ranking: str, schema: str = "advrag", ts_rank_normalization: int = 1):
        if ranking not in LEXICAL_RANKINGS:
            raise ValueError(f"ranking must be one of {LEXICAL_RANKINGS}, got {ranking!r}")
        super().__init__(pool, schema, f"{collection}_lex")
        self.ranking, self.ts_rank_normalization = ranking, int(ts_rank_normalization)
        self.path = f"postgres:{self.schema}.{self._table_name} ({ranking})"
        self._create()

    def _create(self) -> None:
        statements = [
            f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"',
            f"CREATE TABLE IF NOT EXISTS {self._t} (chunk_id text PRIMARY KEY, doc_id text NOT NULL, text text NOT NULL, "
            "tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED)",
            f'CREATE INDEX IF NOT EXISTS "{self._table_name}_doc" ON {self._t} (doc_id)',
            f'CREATE INDEX IF NOT EXISTS "{self._table_name}_tsv" ON {self._t} USING gin (tsv)',
        ]
        if self.ranking == "bm25":
            if not self._rows("SELECT 1 FROM pg_available_extensions WHERE name = 'pg_search'"):
                raise RuntimeError("this Postgres server has no pg_search extension (use a ParadeDB image, or ranking 'tsvector')")
            statements += [
                "CREATE EXTENSION IF NOT EXISTS pg_search",
                f'CREATE INDEX IF NOT EXISTS "{self._table_name}_bm25" ON {self._t} USING bm25 '
                f"(chunk_id, (doc_id::pdb.literal), (text::{BM25_TOKENIZER}))",
            ]
        self._ensure(statements)

    def upsert(self, chunks) -> None:
        rows = [(c.chunk_id, c.doc_id, c.text) for c in chunks]
        if not rows:
            return
        sql = (f"INSERT INTO {self._t} (chunk_id, doc_id, text) VALUES (%s, %s, %s) "
               "ON CONFLICT (chunk_id) DO UPDATE SET doc_id = EXCLUDED.doc_id, text = EXCLUDED.text")
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(sql, rows)

    def search(self, query: str, k: int, doc_ids: Sequence[str] | None = None) -> list[tuple[str, float]]:
        """Top-``k`` ``(chunk_id, score)``, best first, ties by chunk_id. ``doc_ids`` restricts the candidates BEFORE the limit."""
        words = query_words(query)
        if not words or k <= 0:
            return []
        params: dict[str, Any] = {"k": int(k)}
        extra = ""
        if doc_ids is not None:
            params["docs"] = list(dict.fromkeys(doc_ids))
            if not params["docs"]:
                return []
            extra = " AND doc_id = ANY(%(docs)s)"
        if self.ranking == "bm25":
            params["q"] = " ".join(words)  # ||| = "any of these words", tokenised like the column
            sql = (f"SELECT chunk_id, pdb.score(chunk_id) AS s FROM {self._t} WHERE text ||| %(q)s::text{extra} "
                   "ORDER BY s DESC, chunk_id LIMIT %(k)s")
        else:
            params["q"], params["n"] = tsquery_text(query), self.ts_rank_normalization
            sql = (f"SELECT chunk_id, ts_rank_cd(tsv, q, %(n)s) AS s FROM {self._t}, to_tsquery('english', %(q)s) AS q "
                   f"WHERE tsv @@ q{extra} ORDER BY s DESC, chunk_id LIMIT %(k)s")
        with self.pool.connection() as conn, conn.transaction():
            if self.ranking == "bm25":
                conn.execute("SELECT set_config('paradedb.planner_warnings', 'off', true)")
            rows = conn.execute(sql, params).fetchall()
        return [(r[0], finite_score(r[1])) for r in rows]

    def chunk_ids(self) -> set[str]:
        return {r[0] for r in self._rows(f"SELECT chunk_id FROM {self._t}")}

    def analyze(self) -> None:
        with self.pool.connection() as conn:
            conn.execute(f"VACUUM ANALYZE {self._t}")

    def close(self) -> None:
        """The pool belongs to whoever built it."""


def collection_name(cfg, strategy: str, variant: str = "") -> str:
    """``rag_<strategy>`` for the MiniLM vectors; ``rag_<strategy>_<variant>`` for another embedder (its own tables)."""
    from db.store import STRATEGIES

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy!r}")
    return f"{cfg.store.collection_prefix}{strategy}" + (f"_{variant}" if variant else "")


def build_postgres_store(cfg, strategy: str, *, dims: int, variant: str = "", ranking: str | None = None, dsn: str | None = None,
                         pool: PgPool | None = None, schema: str | None = None) -> tuple[PostgresStore, PostgresLexicalIndex]:
    """The vector store and the lexical index for ``strategy`` (both on one pool; close it with ``store.pool.close()``)."""
    pg = cfg.store.postgres
    pool = pool or PgPool(resolve_dsn(cfg, dsn), size=pg.pool_size)
    name, schema = collection_name(cfg, strategy, variant), schema or pg.schema
    store = PostgresStore(pool, name, dims, schema=schema, m=pg.hnsw_m, ef_construction=pg.hnsw_ef_construction,
                          ef_search=pg.hnsw_ef_search, force_index=pg.force_hnsw)
    lexical = PostgresLexicalIndex(pool, name, ranking=ranking or pg.lexical_ranking, schema=schema,
                                   ts_rank_normalization=pg.ts_rank_normalization)
    return store, lexical
