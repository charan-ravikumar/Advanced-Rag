"""Qdrant behind the ``VectorStore`` and ``LexicalIndex`` protocols, so callers do not change.

One collection per corpus and embedder. One point per chunk, holding
  * the named dense vector ``dense`` (cosine),
  * the named sparse vector ``bm25`` with the IDF modifier (term weights from ``rag.sparse``),
  * the chunk text and metadata as payload (on disk), with keyword indexes on ``doc_id`` and ``section``.
The point id is a UUIDv5 of the chunk id. The ingest signature and the BM25 average length are collection metadata. Fusion is NOT done by the
server: the retriever fuses the two legs itself, the same way for every store.

``QdrantStore.upsert`` writes both vectors of a point at once. ``QdrantLexicalIndex`` therefore only adds or removes the ``bm25`` vector;
it never deletes a point, because ``ingest_corpus`` deletes a document from the lexical index around its vector writes.

Where it may connect: an https Qdrant Cloud host, or a server on this machine (the CI service container). The URL and API key come from
``QDRANT_CLUSTER_ENDPOINT`` and ``QDRANT_API_KEY`` and are never printed or logged. As with the other stores there is deliberately no
"clear collection" method: the only deletion is ``delete_by_doc``, and an existing collection with another layout is refused, not replaced.

Importing this module does no I/O and does not import qdrant_client."""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from typing import Any
from urllib.parse import urlsplit

from rag import sparse
from rag.schemas_ingest import Chunk
from rag_core import metrics

URL_VARIABLE, KEY_VARIABLE = "QDRANT_CLUSTER_ENDPOINT", "QDRANT_API_KEY"
DENSE, SPARSE = "dense", "bm25"
SIGNATURE_KEY, AVGLEN_KEY = "ingest_signature", "bm25_avglen"
MODEL_KEY, VERIFIED_KEY = "embed_model", "verified_chunks"  # the model of the dense vectors (also on every point); the size last verified
PAYLOAD_INDEXES = ("doc_id", "section")
CLOUD_SUFFIX = ".cloud.qdrant.io"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_NAMESPACE = uuid.UUID("6f1c1a3e-4b7d-5c0a-9f55-3d2a6f0f7e11")
TIE_MARGIN = 16  # lexical hits fetched beyond k, so that ties at the cut are ordered by chunk id


class QdrantStoreError(RuntimeError):
    """The server refused or the collection is not the expected one. The message never holds the URL or the key."""


def model_id(embedder) -> str:
    """What is stored as ``embed_model``: the model name and the pinned revision (or the settings that decide its vectors)."""
    return f"{embedder.name}@{embedder.revision}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def check_qdrant_url(url: str) -> str:
    """``url`` unchanged if it is an https Qdrant Cloud host or a server on this machine, else ``QdrantStoreError`` (without the URL)."""
    parts = urlsplit(url if "://" in url else "https://" + url)
    host = parts.hostname or ""
    if host in _LOCAL_HOSTS:
        return parts.geturl()
    if parts.scheme != "https" or not host.endswith(CLOUD_SUFFIX) or parts.username or parts.password:
        raise QdrantStoreError(f"only an https *{CLOUD_SUFFIX} host or a server on this machine is allowed")
    return parts.geturl()


def build_qdrant_client(url: str | None = None, api_key: str | None = None, *, timeout: int = 60):
    """A client from the arguments, else from the environment. Nothing is sent here."""
    url = url or os.environ.get(URL_VARIABLE, "").strip()
    if not url:
        raise QdrantStoreError(f"{URL_VARIABLE} is not set")
    url = check_qdrant_url(url)
    local = (urlsplit(url).hostname or "") in _LOCAL_HOSTS
    api_key = api_key or (None if local else os.environ.get(KEY_VARIABLE, "").strip() or None)
    if not local and not api_key:
        raise QdrantStoreError(f"{KEY_VARIABLE} is not set")
    from qdrant_client import QdrantClient

    logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs name the cluster
    return QdrantClient(url=url, api_key=api_key, timeout=timeout, check_compatibility=False)


def call(fn: Callable[[], Any], *, attempts: int = 4, wait_s: float | None = None, sleep: Callable[[float], None] = time.sleep) -> Any:
    """``fn()``, retried on transport failures, 429 and 5xx (every operation of this module is idempotent). The wait before a retry is
    ``wait_s``, or 2, 4, 8 ... seconds without it. Errors are re-raised as ``QdrantStoreError`` without the server address."""
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except ResponseHandlingException as exc:
            reason, retry = type(exc.source).__name__ if getattr(exc, "source", None) else "transport failure", True
        except UnexpectedResponse as exc:
            status = exc.status_code
            reason, retry = f"HTTP {status}: {bytes(exc.content or b'')[:200].decode('utf-8', 'replace')}", status == 429 or (status or 0) >= 500
        if not retry or attempt == attempts:
            raise QdrantStoreError(f"Qdrant request failed ({reason})") from None
        sleep(2.0**attempt if wait_s is None else wait_s)
    raise AssertionError("unreachable")


def ensure_collection(client, name: str, *, dims: int, avglen: float, hnsw_m: int = 16, hnsw_ef_construct: int = 100,
                      int8: bool = False) -> bool:
    """Create ``name`` if it is missing and make sure its payload indexes exist; True when it was created. An existing collection with
    another vector size, distance or sparse modifier is refused. Idempotent. ``avglen`` only matters at creation (it is then stored)."""
    from qdrant_client import models

    created = False
    if not call(lambda: client.collection_exists(name)):
        quantization = models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)) if int8 else None
        call(lambda: client.create_collection(
            name,
            vectors_config={DENSE: models.VectorParams(size=dims, distance=models.Distance.COSINE, on_disk=int8)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            hnsw_config=models.HnswConfigDiff(m=hnsw_m, ef_construct=hnsw_ef_construct),
            quantization_config=quantization, on_disk_payload=True,
            metadata={AVGLEN_KEY: float(avglen)}))
        created = True
    info = call(lambda: client.get_collection(name))
    dense = (info.config.params.vectors or {}).get(DENSE)
    lexical = (info.config.params.sparse_vectors or {}).get(SPARSE)
    if dense is None or dense.size != dims or dense.distance != models.Distance.COSINE or lexical is None or lexical.modifier != models.Modifier.IDF:
        raise QdrantStoreError(f"collection {name!r} exists with another layout (wanted cosine {dims} and an IDF sparse vector); it is left as it is")
    if not (info.config.metadata or {}).get(AVGLEN_KEY):
        raise QdrantStoreError(f"collection {name!r} has no BM25 average length; it was not created by this project")
    for field in (*PAYLOAD_INDEXES, MODEL_KEY):
        create_keyword_index(client, name, field)
    return created


def create_keyword_index(client, name: str, field: str) -> None:
    """Idempotent. A Qdrant Cloud cluster refuses a filter on a payload field without an index (a local server does not)."""
    from qdrant_client import models

    call(lambda: client.create_payload_index(name, field, field_schema=models.PayloadSchemaType.KEYWORD, wait=True))


def to_filter(where: dict | None):
    """The retriever's filter (``{"doc_id": x}`` or ``{"doc_id": {"$in": [...]}}``, also for ``section``) as a Qdrant filter."""
    if where is None:
        return None
    from qdrant_client import models

    conditions = []
    for key, value in where.items():
        if key not in PAYLOAD_INDEXES:
            raise ValueError(f"unsupported filter field {key!r}")
        if isinstance(value, dict):
            if set(value) != {"$in"}:
                raise ValueError(f"unsupported filter operator {sorted(value)}")
            match: Any = models.MatchAny(any=list(value["$in"]))
        else:
            match = models.MatchValue(value=value)
        conditions.append(models.FieldCondition(key=key, match=match))
    return models.Filter(must=conditions)


def _chunk(payload: dict) -> Chunk:
    return Chunk.from_metadata_and_text({k: v for k, v in payload.items() if k != "text"}, payload["text"])


class QdrantStore:
    """VectorStore over one Qdrant collection (made by ``ensure_collection``)."""

    def __init__(self, client, collection: str, *, batch_size: int = 128, ef_search: int = 100, embed_model: str | None = None,
                 attempts: int = 4, retry_wait_s: float | None = None, index_text: Callable[[Chunk], str] | None = None):
        """``embed_model`` names the model of the vectors this store writes; it is stored on every point. ``attempts`` and
        ``retry_wait_s`` are those of ``call`` for every request of this store and its lexical index (the defaults suit a build).
        ``index_text`` (optional) maps a chunk to the text its BM25 sparse vector is made from (``rag.contextual.HeaderText``); the payload text
        stays the raw chunk. Without it the sparse vector is made from the chunk text."""
        self.index_text = index_text
        self.attempts, self.retry_wait_s = attempts, retry_wait_s
        self.client, self._name, self._batch, self.ef_search, self.embed_model = client, collection, batch_size, ef_search, embed_model
        self._avglen: float | None = None

    def _call(self, fn: Callable[[], Any]) -> Any:
        return metrics.dependency("qdrant")(call)(fn, attempts=self.attempts, wait_s=self.retry_wait_s)

    def sparse_text(self, chunk: Chunk) -> str:
        return chunk.text if self.index_text is None else self.index_text(chunk)

    @property
    def name(self) -> str:
        return self._name

    def info(self):
        return self._call(lambda: self.client.get_collection(self._name))

    def _metadata(self) -> dict:
        return dict(self.info().config.metadata or {})

    @property
    def avglen(self) -> float:
        if self._avglen is None:
            self._avglen = float(self._metadata()[AVGLEN_KEY])
        return self._avglen

    def get_signature(self) -> str | None:
        return self._metadata().get(SIGNATURE_KEY)

    def set_signature(self, signature: str) -> None:
        self._set_metadata({SIGNATURE_KEY: signature})

    def _set_metadata(self, values: dict) -> None:
        metadata = self._metadata() | values
        self._call(lambda: self.client.update_collection(self._name, metadata=metadata))

    def get_embed_model(self) -> str | None:
        return self._metadata().get(MODEL_KEY)

    def verified_chunks(self) -> int | None:
        value = self._metadata().get(VERIFIED_KEY)
        return None if value is None else int(value)

    def mark_verified(self, chunks: int) -> None:
        self._set_metadata({VERIFIED_KEY: int(chunks)})

    def count_embed_model(self, model: str) -> int:
        from qdrant_client import models

        return self.count_where(models.Filter(must=[models.FieldCondition(key=MODEL_KEY, match=models.MatchValue(value=model))]))

    def stamp_embed_model(self, model: str) -> None:
        """Record ``model`` on the collection and on every point that has none. A collection already stamped with another model is refused."""
        from qdrant_client import models

        create_keyword_index(self.client, self._name, MODEL_KEY)  # also on a collection made before this field existed
        current = self.get_embed_model()
        if current not in (None, model):
            raise QdrantStoreError(f"collection {self._name!r} holds vectors of {current!r}, not {model!r}")
        missing = models.Filter(must=[models.IsEmptyCondition(is_empty=models.PayloadField(key=MODEL_KEY))])
        if self.count_where(missing):
            self._call(lambda: self.client.set_payload(self._name, payload={MODEL_KEY: model}, points=models.FilterSelector(filter=missing), wait=True))
        if self.count_embed_model(model) != self.count():
            raise QdrantStoreError(f"collection {self._name!r} holds points of another embedding model")
        self._set_metadata({MODEL_KEY: model})

    # -- writes ----------------------------------------------------------------------------
    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Batches are written LAST first, as in ``ChromaStore.upsert``: a crash leaves a document that ``is_doc_complete`` refuses."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        from qdrant_client import models

        for i in reversed(range(0, len(chunks), self._batch)):
            part = chunks[i : i + self._batch]
            terms = sparse.document_vectors([self.sparse_text(c) for c in part], self.avglen)
            points = [models.PointStruct(id=point_id(c.chunk_id),
                                         vector={DENSE: [float(x) for x in e], SPARSE: models.SparseVector(indices=ids, values=values)},
                                         payload=c.to_metadata() | {"text": c.text} | ({} if self.embed_model is None else {MODEL_KEY: self.embed_model}))
                      for c, e, (ids, values) in zip(part, embeddings[i : i + self._batch], terms, strict=True)]
            self._call(lambda points=points: self.client.upsert(self._name, points=points, wait=True))

    def delete_by_doc(self, doc_id: str) -> int:
        from qdrant_client import models

        selector = to_filter({"doc_id": doc_id})
        n = self.count_where(selector)
        if n:
            self._call(lambda: self.client.delete(self._name, points_selector=models.FilterSelector(filter=selector), wait=True))
        return n

    # -- reads -----------------------------------------------------------------------------
    def scroll(self, scroll_filter=None, *, fields: Sequence[str] | bool = True, vectors: Sequence[str] | bool = False,
               batch_size: int = 256) -> Iterator[Any]:
        offset = None
        while True:
            points, offset = self._call(lambda offset=offset: self.client.scroll(
                self._name, scroll_filter=scroll_filter, limit=batch_size, offset=offset,
                with_payload=fields if isinstance(fields, bool) else list(fields),
                with_vectors=vectors if isinstance(vectors, bool) else list(vectors)))
            yield from points
            if offset is None:
                return

    def count_where(self, count_filter=None) -> int:
        return self._call(lambda: self.client.count(self._name, count_filter=count_filter, exact=True)).count

    def count(self) -> int:
        return self.count_where()

    def query(self, embedding: Sequence[float], k: int, where: dict | None = None) -> list[dict[str, Any]]:
        from qdrant_client import models

        reply = self._call(lambda: self.client.query_points(
            self._name, query=[float(x) for x in embedding], using=DENSE, query_filter=to_filter(where), limit=k, with_payload=True,
            search_params=models.SearchParams(hnsw_ef=max(self.ef_search, k))))
        out = []
        for p in reply.points:
            metadata = {key: v for key, v in p.payload.items() if key != "text"}
            out.append({"chunk_id": metadata["chunk_id"], "text": p.payload["text"], "metadata": metadata, "distance": 1.0 - p.score})
        return out

    def _of_doc(self, doc_id: str, field: str) -> list:
        return [p.payload[field] for p in self.scroll(to_filter({"doc_id": doc_id}), fields=[field])]

    def get_doc_versions(self, doc_id: str) -> set[str]:
        return set(self._of_doc(doc_id, "doc_version"))

    def doc_chunk_idxs(self, doc_id: str) -> list[int]:
        return sorted(int(i) for i in self._of_doc(doc_id, "chunk_idx"))

    def doc_chunk_ids(self, doc_id: str) -> set[str]:
        return set(self._of_doc(doc_id, "chunk_id"))

    def is_doc_complete(self, doc_id: str) -> bool:
        idxs = self.doc_chunk_idxs(doc_id)
        return bool(idxs) and idxs == list(range(len(idxs)))

    def doc_ids(self) -> set[str]:
        return {p.payload["doc_id"] for p in self.scroll(fields=["doc_id"])}

    def iter_chunks(self, batch_size: int = 256) -> Iterator[Chunk]:
        for p in self.scroll(batch_size=batch_size):
            yield _chunk(p.payload)

    def get_all(self) -> list[Chunk]:
        return list(self.iter_chunks())

    def _retrieve(self, ids: Sequence[str], *, vectors: bool) -> Iterator[Any]:
        ids = list(ids)
        for i in range(0, len(ids), self._batch):
            part = [point_id(c) for c in ids[i : i + self._batch]]
            yield from self._call(lambda part=part: self.client.retrieve(
                self._name, ids=part, with_payload=True, with_vectors=[DENSE] if vectors else False))

    def get_chunks(self, ids: Sequence[str]) -> list[Chunk]:
        return [_chunk(p.payload) for p in self._retrieve(ids, vectors=False)]

    def get_vectors(self, ids: Sequence[str]) -> dict[str, Any]:
        """chunk_id -> the stored dense vector (L2-normalised by the server), numpy float32."""
        import numpy as np

        return {p.payload["chunk_id"]: np.asarray(p.vector[DENSE], dtype=np.float32) for p in self._retrieve(ids, vectors=True)}


class QdrantLexicalIndex:
    """LexicalIndex over the ``bm25`` sparse vectors of the same points."""

    def __init__(self, store: QdrantStore):
        self.store = store

    @property
    def path(self) -> str:
        return f"qdrant:{self.store.name}"

    def _filter(self, doc_ids: Sequence[str] | None = None):
        """Points that have a sparse vector, optionally of these documents."""
        from qdrant_client import models

        must: list[Any] = [models.HasVectorCondition(has_vector=SPARSE)]
        if doc_ids is not None:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids))))
        return models.Filter(must=must)

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        """(Re)write the sparse vector of chunks whose points already exist."""
        from qdrant_client import models

        chunks = list(chunks)
        size = self.store._batch
        for i in range(0, len(chunks), size):
            part = chunks[i : i + size]
            terms = sparse.document_vectors([self.store.sparse_text(c) for c in part], self.store.avglen)
            points = [models.PointVectors(id=point_id(c.chunk_id), vector={SPARSE: models.SparseVector(indices=ids, values=values)})
                      for c, (ids, values) in zip(part, terms, strict=True)]
            self.store._call(lambda points=points: self.store.client.update_vectors(self.store.name, points=points, wait=True))

    def delete_by_doc(self, doc_id: str) -> int:
        from qdrant_client import models

        selector = self._filter([doc_id])
        n = self.store.count_where(selector)
        if n:
            self.store._call(lambda: self.store.client.delete_vectors(self.store.name, vectors=[SPARSE], points=models.FilterSelector(filter=selector),
                                                          wait=True))
        return n

    def search(self, query: str, k: int, doc_ids: Sequence[str] | None = None) -> list[tuple[str, float]]:
        """Top-``k`` ``(chunk_id, score)``, best first, ties by chunk id. ``doc_ids`` restricts the candidates before ranking."""
        from qdrant_client import models

        ids, values = sparse.query_vector(query)
        if not ids or k <= 0 or (doc_ids is not None and not doc_ids):
            return []
        where = None if doc_ids is None else to_filter({"doc_id": {"$in": list(dict.fromkeys(doc_ids))}})
        reply = self.store._call(lambda: self.store.client.query_points(
            self.store.name, query=models.SparseVector(indices=ids, values=values), using=SPARSE, query_filter=where, limit=k + TIE_MARGIN,
            with_payload=["chunk_id"]))
        hits = sorted(((p.payload["chunk_id"], float(p.score)) for p in reply.points if p.score > 0), key=lambda h: (-h[1], h[0]))
        return hits[:k]

    def count(self) -> int:
        return self.store.count_where(self._filter())

    def chunk_ids(self) -> set[str]:
        return {p.payload["chunk_id"] for p in self.store.scroll(self._filter(), fields=["chunk_id"])}

    def doc_chunk_ids(self, doc_id: str) -> set[str]:
        return {p.payload["chunk_id"] for p in self.store.scroll(self._filter([doc_id]), fields=["chunk_id"])}

    def doc_ids(self) -> set[str]:
        return {p.payload["doc_id"] for p in self.store.scroll(self._filter(), fields=["doc_id"])}
