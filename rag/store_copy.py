"""Copy one vector store into another (same chunks, same vectors) and prove the copy: nothing is embedded and nothing is deleted.

``store_digest`` is one sha256 over every chunk (id, metadata, text) and its float32 vector, so two stores with the same digest hold the
same data. Used by ``scripts/copy_store_to_postgres.py`` and by the store comparison (``eval/run_store_eval.py``).

Import-safe: no I/O at import.
"""

from __future__ import annotations

import hashlib
import json

BATCH = 500


class CopyError(RuntimeError):
    """The target does not hold exactly what the source holds."""


def read_store(store) -> tuple[list, dict]:
    """Every chunk (sorted by chunk_id) and its vector."""
    chunks = sorted(store.get_all(), key=lambda c: c.chunk_id)
    vectors = store.get_vectors([c.chunk_id for c in chunks]) if chunks else {}
    missing = [c.chunk_id for c in chunks if c.chunk_id not in vectors]
    if missing:
        raise CopyError(f"{len(missing)} chunks have no stored vector, e.g. {missing[:3]}")
    return chunks, vectors


def digest(chunks: list, vectors: dict) -> str:
    import numpy as np

    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c.chunk_id):
        h.update(json.dumps([c.to_metadata(), c.text], sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(np.asarray(vectors[c.chunk_id], dtype="<f4").tobytes())
    return h.hexdigest()


def store_digest(store) -> str:
    return digest(*read_store(store))


def copy_store(source, target, lexical) -> dict:
    """Make ``target`` and ``lexical`` hold the chunks and vectors of ``source``.

    Idempotent: when the target already matches, nothing is written. A target holding chunks the source does not have, or built with
    another signature, is refused (nothing is ever deleted here).
    """
    chunks, vectors = read_store(source)
    if not chunks:
        raise CopyError("the source store is empty")
    signature = source.get_signature()
    if signature is None:
        raise CopyError("the source store has no ingest signature")
    ids = {c.chunk_id for c in chunks}
    if target.count() and target.get_signature() != signature:
        raise CopyError("the target collection was built with another chunking or embedding setup; use a new collection")
    extra = sorted(({c.chunk_id for c in target.iter_chunks()} | lexical.chunk_ids()) - ids)
    if extra:
        raise CopyError(f"the target holds {len(extra)} chunks the source does not have, e.g. {extra[:3]}; nothing was written")

    wanted = digest(chunks, vectors)
    written = lexical_written = 0
    if target.count() != len(chunks) or store_digest(target) != wanted:
        target.set_signature(signature)
        for i in range(0, len(chunks), BATCH):
            part = chunks[i : i + BATCH]
            target.upsert(part, [vectors[c.chunk_id] for c in part])
            written += len(part)
    if lexical.chunk_ids() != ids or written:
        for i in range(0, len(chunks), BATCH):
            lexical.upsert(chunks[i : i + BATCH])
            lexical_written += len(chunks[i : i + BATCH])

    got = store_digest(target)
    if got != wanted:
        raise CopyError("the copy differs from the source (chunk ids, metadata, text or vectors)")
    if lexical.chunk_ids() != ids or lexical.count() != len(chunks):
        raise CopyError("the lexical index does not hold the same chunk ids as the source")
    return {"chunks": len(chunks), "docs": len({c.doc_id for c in chunks}), "vector_rows_written": written,
            "lexical_rows_written": lexical_written, "digest": wanted, "signature": signature}
