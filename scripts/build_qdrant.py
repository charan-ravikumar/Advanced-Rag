"""(Re)create the Qdrant collections from their sources. Idempotent and resumable: nothing is ever cleared or dropped, a rerun writes only what is
missing, and an existing collection with another layout or ingest signature is refused.

    python scripts/build_qdrant.py --target dev200_minilm   # the 200 evaluation papers; vectors COPIED from the local Chroma store (H7)
    python scripts/build_qdrant.py --target dev200_minilm --from-source   # the same collection rebuilt from the corpus (after a cluster loss)
    python scripts/build_qdrant.py --target dev200_qwen3    # the 200 papers, Qwen3 (embedded by Cloudflare; H13 and, if adopted, serving)
    python scripts/build_qdrant.py --target full_minilm     # Qasper train + dev, MiniLM (embedded locally)
    python scripts/build_qdrant.py --target full_minilm --stamp-only       # only record embed_model and the verified size; writes no vector
    python scripts/build_qdrant.py --target full_qwen3      # Qasper train + dev, Qwen3 (embedded by Cloudflare)
    python scripts/build_qdrant.py --target full_qwen3 --dry-run   # chunks, tokens and Cloudflare neurons; sends nothing

Sources: the repository's ``eval/datasets/qasper_dev/corpus.json`` for the 200 papers; for ``full_*`` the public Qasper train+dev archive,
downloaded into memory (nothing is written to disk) and checked against its pinned sha256. The official Qasper TEST set is a different
archive: it is never downloaded or uploaded here.

Chunks are always made by the recursive chunker with the local MiniLM tokenizer, so every collection holds the same chunk ids for a paper.
Only public paper text is sent (CLAUDE.md rule 3). A manifest is written to runs/ingest_qdrant/<target>_<UTC>/manifest.json.
Exit codes: 0 complete and verified, 3 stopped by the Cloudflare quota or an API failure (rerun to resume), 1 verification failed."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

STRATEGY = "recursive"
DEV200_CORPUS = ROOT / "eval" / "datasets" / "qasper_dev" / "corpus.json"
ARCHIVE_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
ARCHIVE_SHA256: str | None = "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"  # fetched 2026-11-30; 888 train + 281 dev papers
MEMBERS = ("qasper-train-v0.3.json", "qasper-dev-v0.3.json")
PAPER_FIELDS = ("title", "abstract", "full_text")
TARGETS = ("dev200_minilm", "dev200_qwen3", "full_minilm", "full_qwen3")
VECTOR_TOLERANCE = 1e-6


class CopyMismatch(RuntimeError):
    """The collection does not hold what the source holds."""


def corpus_from_archive(data: bytes) -> dict:
    """paper id -> {title, abstract, full_text} from the train and dev files of the archive (questions are not kept)."""
    corpus: dict = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        by_name = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        if any("test" in name.lower() for name in by_name if name.endswith(".json")):
            raise CopyMismatch("the archive holds a test file: refused")
        for name in MEMBERS:
            papers = json.load(tar.extractfile(by_name[name]))
            overlap = set(corpus) & set(papers)
            if overlap:
                raise CopyMismatch(f"{len(overlap)} paper ids appear in two files")
            corpus.update({pid: {k: p[k] for k in PAPER_FIELDS} for pid, p in papers.items()})
    return dict(sorted(corpus.items()))


def download_archive(url: str = ARCHIVE_URL, expected: str | None = ARCHIVE_SHA256) -> tuple[bytes, str]:
    import httpx  # not urllib: python.org builds for macOS ship without root certificates; httpx brings its own

    reply = httpx.get(url, headers={"User-Agent": "dataset-fetcher/1.0"}, timeout=300, follow_redirects=True)
    reply.raise_for_status()
    data = reply.content
    digest = hashlib.sha256(data).hexdigest()
    if expected and digest != expected:
        raise CopyMismatch(f"the downloaded archive has sha256 {digest}, expected {expected}")
    return data, digest


def chunk_texts(corpus: dict, embedder) -> list[str]:
    from rag.chunk_adapter import adapt_document, qasper_to_document

    return [c.text for doc_id, paper in corpus.items()
            for c in adapt_document(qasper_to_document(doc_id, paper), doc_id, STRATEGY, embedder=embedder).chunks]


def verify_copy(source_chunks: list, source_vectors: dict, store, lexical) -> dict:
    """Same chunk ids, text and metadata (one hash) and every vector equal within ``VECTOR_TOLERANCE`` after L2 normalisation."""
    import numpy as np

    def text_digest(chunks) -> str:
        h = hashlib.sha256()
        for c in sorted(chunks, key=lambda c: c.chunk_id):
            h.update(json.dumps([c.to_metadata(), c.text], sort_keys=True, ensure_ascii=False).encode("utf-8"))
        return h.hexdigest()

    stored = store.get_all()
    wanted = text_digest(source_chunks)
    if len(stored) != len(source_chunks) or text_digest(stored) != wanted:
        raise CopyMismatch(f"chunks differ: {len(stored)} stored, {len(source_chunks)} in the source, or their text or metadata differ")
    ids = [c.chunk_id for c in source_chunks]
    got = store.get_vectors(ids)
    if set(got) != set(ids):
        raise CopyMismatch("some chunks have no stored vector")
    a = np.stack([source_vectors[i] for i in ids]).astype(np.float64)
    b = np.stack([got[i] for i in ids]).astype(np.float64)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    largest = float(np.abs(a - b).max())
    if largest > VECTOR_TOLERANCE:
        raise CopyMismatch(f"vectors differ by up to {largest:.2e} (tolerance {VECTOR_TOLERANCE:.0e})")
    if lexical.chunk_ids() != set(ids):
        raise CopyMismatch("the sparse vectors do not cover the same chunk ids")
    return {"chunks": len(ids), "docs": len({c.doc_id for c in source_chunks}), "text_and_metadata_sha256": wanted,
            "largest_vector_difference": largest, "vector_tolerance": VECTOR_TOLERANCE}


def copy_into(source, store, lexical, log=print) -> int:
    """Write the documents of ``source`` that ``store`` does not hold completely. Returns the number of chunks written."""
    chunks = source.get_all()
    signature = source.get_signature()
    if not chunks or signature is None:
        raise CopyMismatch("the source store is empty or has no ingest signature")
    if store.count() and store.get_signature() != signature:
        raise CopyMismatch("the collection was built with another chunking or embedding setup; use a new collection name")
    store.set_signature(signature)
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    present: dict[str, set] = {}
    for p in store.scroll(fields=["doc_id", "chunk_id"]):
        present.setdefault(p.payload["doc_id"], set()).add(p.payload["chunk_id"])
    extra = set(present) - set(by_doc)
    if extra:
        raise CopyMismatch(f"the collection holds {len(extra)} papers the source does not have; nothing was written")
    todo = [c for d, part in by_doc.items() if present.get(d) != {c.chunk_id for c in part} for c in sorted(part, key=lambda c: c.chunk_idx)]
    vectors = source.get_vectors([c.chunk_id for c in todo])
    for i in range(0, len(todo), 512):
        part = todo[i : i + 512]
        store.upsert(part, [vectors[c.chunk_id] for c in part])
        log(f"  copied {min(i + 512, len(todo))}/{len(todo)} chunks")
    return len(todo)


def server_memory() -> dict | None:
    """Memory figures the server reports at ``/metrics`` (bytes), or None when it does not offer them."""
    import httpx

    from db.qdrant import KEY_VARIABLE, URL_VARIABLE, check_qdrant_url

    try:
        url = check_qdrant_url(os.environ[URL_VARIABLE].strip()).rstrip("/")
        reply = httpx.get(f"{url}/metrics", headers={"api-key": os.environ.get(KEY_VARIABLE, "").strip()}, timeout=30)
        reply.raise_for_status()
    except Exception:  # noqa: BLE001: optional information; nothing of the request is shown
        return None
    out = {}
    for line in reply.text.splitlines():
        if line.startswith(("memory_", "process_resident")) and " " in line:
            key, value = line.rsplit(" ", 1)
            out[key] = float(value)
    return out or None


def collection_summary(store) -> dict:
    info = store.info()
    return {"points": info.points_count, "indexed_vectors": info.indexed_vectors_count, "segments": info.segments_count,
            "status": str(getattr(info.status, "value", info.status))}


def main(argv=None) -> int:
    from config import cfg
    from db.qdrant import (
        QdrantLexicalIndex,
        QdrantStore,
        build_qdrant_client,
        call,
        ensure_collection,
        model_id,
    )
    from rag import sparse
    from rag.embedders import SentenceTransformerEmbedder
    from rag.ingestion import file_sha256, ingest_corpus, ingest_signature
    from rag.rate_limit import QuotaExhausted
    from rag_core.env import load_env
    from utils.fingerprint import code_fingerprint

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", required=True, choices=TARGETS)
    ap.add_argument("--from-source", action="store_true", help="dev200_minilm: chunk and embed the corpus instead of copying the Chroma store")
    ap.add_argument("--dry-run", action="store_true", help="count chunks and tokens; send nothing")
    ap.add_argument("--stamp-only", action="store_true", help="record embed_model and the size on an existing, completely built collection")
    args = ap.parse_args(argv)
    q = cfg.store.qdrant
    name = getattr(q.collections, args.target)
    started, t0 = datetime.now(timezone.utc), time.perf_counter()
    embedder = SentenceTransformerEmbedder.from_config(cfg)  # decides the chunks (local model, no download)
    vector_embedder = None
    dims = embedder.dim
    if args.target.endswith("qwen3"):
        from rag.cloudflare_embedder import CloudflareEmbedder

        vector_embedder = CloudflareEmbedder.from_config(cfg)
        dims = vector_embedder.dims

    if args.stamp_only:
        load_env()
        client = build_qdrant_client(timeout=q.timeout_s)
        if not call(lambda: client.collection_exists(name)):
            print(f"collection {name} does not exist", file=sys.stderr)
            return 1
        store = QdrantStore(client, name, batch_size=q.upsert_batch_size)
        store.stamp_embed_model(model_id(vector_embedder or embedder))
        count, lexical_count = store.count(), QdrantLexicalIndex(store).count()
        if count != lexical_count:
            print(f"{count} points but {lexical_count} with a sparse vector: not marked", file=sys.stderr)
            return 1
        store.mark_verified(count)
        print(f"{name}: embed_model={store.get_embed_model()} on {count} points")
        return 0

    source_info: dict
    if args.target.startswith("dev200"):
        corpus = json.loads(DEV200_CORPUS.read_text(encoding="utf-8"))
        source_info = {"path": DEV200_CORPUS.relative_to(ROOT).as_posix(), "sha256": file_sha256(DEV200_CORPUS)}
    else:
        data, digest = download_archive()
        corpus = corpus_from_archive(data)
        source_info = {"url": ARCHIVE_URL, "sha256": digest, "members": list(MEMBERS)}
    source_info["papers"] = len(corpus)
    texts = chunk_texts(corpus, embedder)
    avglen = sparse.average_length(texts)
    source_info |= {"chunks": len(texts), "bm25_avglen": avglen, "term_id_collisions": sparse.collisions(texts)}
    print(json.dumps(source_info, indent=2))
    if args.dry_run:
        from rag.cloudflare_embedder import FREE_NEURONS_PER_DAY, NEURONS_PER_MILLION_TOKENS
        from rag.tokens import estimate_token_count

        tokens = sum(estimate_token_count(t) for t in texts)
        neurons = tokens * NEURONS_PER_MILLION_TOKENS / 1e6
        print(f"DRY RUN: nothing sent. estimated tokens (a high estimate) {tokens:,}; Cloudflare neurons {neurons:,.0f}; "
              f"free allowance {FREE_NEURONS_PER_DAY:,}/day -> {neurons / FREE_NEURONS_PER_DAY:.1f} days")
        return 0

    load_env()
    client = build_qdrant_client(timeout=q.timeout_s)
    created = ensure_collection(client, name, dims=dims, avglen=avglen, hnsw_m=q.hnsw_m, hnsw_ef_construct=q.hnsw_ef_construction,
                                int8=q.int8_quantization)
    store = QdrantStore(client, name, batch_size=q.upsert_batch_size, ef_search=q.hnsw_ef_search, embed_model=model_id(vector_embedder or embedder))
    lexical = QdrantLexicalIndex(store)
    copy = args.target == "dev200_minilm" and not args.from_source
    report: dict = {"mode": "copy from the local Chroma store" if copy else "chunk and embed the source"}
    complete, code = False, 0
    try:
        if copy:
            from db.store import build_store

            source = build_store(cfg, STRATEGY)
            if abs(sparse.average_length([c.text for c in source.get_all()]) - store.avglen) > 1e-9:
                raise CopyMismatch("the Chroma store's chunks are not the chunks of the corpus file (average length differs)")
            report["chunks_written"] = copy_into(source, store, lexical)
            chunks = source.get_all()
            report["verification"] = verify_copy(chunks, source.get_vectors([c.chunk_id for c in chunks]), store, lexical)
            report["ingest_signature"] = source.get_signature()
        else:
            if abs(avglen - store.avglen) > 1e-9:
                raise CopyMismatch("the collection's BM25 average length belongs to other chunks; use a new collection name")
            manifest = ingest_corpus(corpus, STRATEGY, store=store, embedder=embedder, cfg=cfg, lexical=lexical, vector_embedder=vector_embedder,
                                     store_location="qdrant", corpus_path=source_info.get("path") or source_info.get("url"),
                                     dataset_sha256=source_info["sha256"], code_fingerprint=code_fingerprint())
            report |= {k: manifest[k] for k in ("ingest_signature", "docs", "chunks", "verification")}
        store.stamp_embed_model(store.embed_model)
        store.mark_verified(store.count())
        complete = True
    except QuotaExhausted as exc:
        report["stopped"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        code = 3
    except CopyMismatch as exc:
        report["failed"] = str(exc)
        code = 1
    manifest = {"kind": "build qdrant collection", "target": args.target, "collection": name, "complete": complete, "created_this_run": created,
                "started_utc": started.isoformat(), "code_fingerprint": code_fingerprint(), "source": source_info,
                "embedder": {"chunker": [embedder.name, embedder.revision],
                             "vectors": [vector_embedder.name, vector_embedder.revision] if vector_embedder else [embedder.name, embedder.revision],
                             "dims": dims, "stats": vector_embedder.stats() if vector_embedder else None},
                "server": {"version": call(client.info).version, "collection": collection_summary(store), "memory_bytes": server_memory(),
                           "collections": sorted(c.name for c in call(client.get_collections).collections)},
                "report": report, "duration_s": round(time.perf_counter() - t0, 2)}
    if not copy and complete:
        manifest["signature_check"] = ingest_signature(STRATEGY, embedder, cfg, vector_embedder) == store.get_signature()
    run_dir = ROOT / "runs" / "ingest_qdrant" / f"{args.target}_{started.strftime('%Y%m%dT%H%M%S%fZ')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("complete", "server", "report", "duration_s")}, indent=2)[:3000])
    print(f"wrote {run_dir.relative_to(ROOT)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
