"""Which retrieval store the app, ingestion and evaluation use, and how the Qdrant one is opened.

``store.backend`` in config.yaml (the environment variable ``ADVRAG_STORE`` overrides it): ``qdrant`` (Qdrant Cloud, the owner's choice of
2026-11-30, made although H7-Qdrant did not pass) or ``chroma`` (the local Chroma store and SQLite FTS5 index; kept, used by CI's Docker smoke
test and by runs that must match earlier ones). ``store.qdrant.serving`` names the collection that is served (``ADVRAG_SERVING`` overrides it;
the Streamlit Cloud entry point sets it to the Qwen3 collection); its suffix says which model made its vectors, so the query embedder always
matches the collection.

Importing this module does no I/O."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

BACKENDS = ("qdrant", "chroma")
STORE_VARIABLE = "ADVRAG_STORE"
SERVING_VARIABLE = "ADVRAG_SERVING"


def backend(cfg, env: Mapping | None = None) -> str:
    env = os.environ if env is None else env
    chosen = (env.get(STORE_VARIABLE) or cfg.store.backend).strip().lower()
    if chosen not in BACKENDS:
        raise ValueError(f"the store backend must be one of {BACKENDS}, got {chosen!r}")
    return chosen


def serving_target(cfg, env: Mapping | None = None) -> str:
    env = os.environ if env is None else env
    target = (env.get(SERVING_VARIABLE) or cfg.store.qdrant.serving).strip()
    if not hasattr(cfg.store.qdrant.collections, target) or not target.endswith(("minilm", "qwen3")):
        raise ValueError(f"store.qdrant.serving must name a collection ending in minilm or qwen3, got {target!r}")
    return target


def uses_remote_embedder(cfg, env: Mapping | None = None) -> bool:
    return serving_target(cfg, env).endswith("qwen3")


def open_qdrant(cfg, env: Mapping | None = None, *, client: Any = None):
    """``(store, lexical index)`` of the served collection, which must exist. URL and key come from ``env`` (default: the environment).
    A search must not wait as long as a build, so the timeout and retries are the ``serving_*`` settings."""
    from db import qdrant

    env = os.environ if env is None else env
    q = cfg.store.qdrant
    name = getattr(q.collections, serving_target(cfg, env))
    if client is None:
        client = qdrant.build_qdrant_client(env.get(qdrant.URL_VARIABLE), env.get(qdrant.KEY_VARIABLE), timeout=q.serving_timeout_s)
    if not qdrant.call(lambda: client.collection_exists(name), attempts=q.serving_attempts, wait_s=q.serving_retry_wait_s):
        raise qdrant.QdrantStoreError(f"collection {name!r} does not exist: build it with scripts/build_qdrant.py (docs/runbook_qdrant.md)")
    store = qdrant.QdrantStore(client, name, batch_size=q.upsert_batch_size, ef_search=q.hnsw_ef_search,
                               attempts=q.serving_attempts, retry_wait_s=q.serving_retry_wait_s)
    return store, qdrant.QdrantLexicalIndex(store)


def query_embedder(cfg, local: Any = None, remote: Any = None):
    """The embedder of questions for the served collection, with its in-memory cache. ``local`` / ``remote``: factories ``(cfg) -> embedder``."""
    from rag.embedders import CachedQueryEmbedder, SentenceTransformerEmbedder

    if uses_remote_embedder(cfg):
        from rag.cloudflare_embedder import CloudflareEmbedder

        inner = (remote or CloudflareEmbedder.from_config)(cfg)
    else:
        inner = (local or SentenceTransformerEmbedder.from_config)(cfg)
    return CachedQueryEmbedder(inner, size=cfg.embedding.qwen3.query_cache_size)
