"""Build the two Qdrant collections of the single final evaluation over the official test papers (eval/PREREGISTRATION_final.md, Deviation (e)).

    python scripts/build_test416.py --target test416_frozen --dry-run     # chunks and token estimate; sends nothing
    python scripts/build_test416.py --target test416_minilm_raw           # arm R0: local MiniLM vectors, raw chunks, BM25 over the raw text
    python scripts/build_test416.py --target test416_frozen               # arm R4: Cortex AI_EMBED (Arctic) vectors, '<title> | <section>\\n<chunk>' embedded and BM25-indexed
    python scripts/build_test416.py --verify                              # read-only: counts, chunk-id parity, memory

The SAME builder as step 5 (``scripts/build_dev281.py``: its chunker call, header text, Cortex embedder and cache, ``ingest_corpus``, verification,
manifest), over the papers that ``python -m eval.final_test prepare`` derived into the private folder. ``test416_frozen`` is built exactly like
``dev281_arctic_headers`` (the collection arm R4 was measured on). Resumable; a collection that exists with another ingest signature is refused;
nothing is ever deleted. The manifest written under ``runs/ingest_qdrant/`` holds counts, ids and hashes, never test text."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_dev281 import CACHE, QUERY_TAG, STRATEGY, chunk_report, make_chunks, sql_api  # noqa: E402

TARGETS = ("test416_minilm_raw", "test416_frozen")
HEADED = {"test416_frozen"}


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
    from eval.final_test import load_private
    from rag import sparse
    from rag.contextual import HeaderText, titles_of
    from rag.embedders import SentenceTransformerEmbedder
    from rag.ingestion import ingest_corpus, ingest_signature
    from rag.snowflake_embedder import SnowflakeEmbedder
    from scripts.build_qdrant import collection_summary, server_memory
    from utils.fingerprint import code_fingerprint

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", choices=TARGETS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true", help="read-only: counts, id parity, memory")
    args = ap.parse_args(argv)
    if not (args.target or args.verify):
        ap.error("give --target or --verify")
    q = cfg.store.qdrant
    private = load_private()
    corpus = private["corpus"]
    embedder = SentenceTransformerEmbedder.from_config(cfg)  # decides the chunks (local model, no download)
    chunks = make_chunks(corpus, embedder)
    raw = [c.text for c in chunks]
    header = HeaderText(titles_of(corpus), separator=q.header_separator)
    headed = [header(c) for c in chunks]
    source = {"corpus_file": "corpus_test.json (private folder, not in the repository)", "sha256": private["info"]["files_sha256"]["corpus_test.json"],
              "papers": len(corpus), "chunks": len(chunks)}

    if args.verify:
        from rag_core.env import load_env

        load_env()
        client = build_qdrant_client(timeout=q.timeout_s)
        want = {c.chunk_id for c in chunks}
        result: dict = {"expected_chunks": len(want)}
        for t in TARGETS:
            if not call(lambda t=t: client.collection_exists(t)):
                result[t] = "missing"
                continue
            store = QdrantStore(client, t, batch_size=q.upsert_batch_size)
            ids = {p.payload["chunk_id"] for p in store.scroll(fields=["chunk_id"])}
            result[t] = {**collection_summary(store), "chunk_ids_equal_expected": ids == want, "sparse_ids_equal_expected": QdrantLexicalIndex(store).chunk_ids() == want,
                         "verified_chunks": store.verified_chunks(), "embed_model": store.get_embed_model(), "signature": (store.get_signature() or "")[:12]}
        result["memory_bytes"] = server_memory()
        print(json.dumps(result, indent=2))
        return 0 if all(isinstance(v, dict) and v["chunk_ids_equal_expected"] and v["sparse_ids_equal_expected"] and v["points"] == len(want)
                        for k, v in result.items() if k in TARGETS) else 1

    target = args.target
    name = target  # the collection is named like its target (not a config entry: the frozen config.yaml is unchanged)
    index_text = header if target in HEADED else None
    texts = headed if index_text else raw
    avglen = sparse.average_length(texts)
    info = source | {"target": target, "collection": name, "bm25_avglen": avglen, "term_id_collisions": sparse.collisions(texts),
                     "chunk_report_raw": chunk_report(chunks, raw, embedder), "chunk_report_embedded_text": chunk_report(chunks, texts, embedder)}
    print(json.dumps(info, indent=2))
    if args.dry_run:
        print("DRY RUN: nothing sent.")
        return 0

    started, t0 = datetime.now(timezone.utc), time.perf_counter()
    vector_embedder, dims = None, embedder.dim
    if target != "test416_minilm_raw":
        vector_embedder = SnowflakeEmbedder(sql_api(QUERY_TAG.format(target=target)), cache_path=CACHE, batch_size=32)
        dims = vector_embedder.dims
    from rag_core.env import load_env

    load_env()
    client = build_qdrant_client(timeout=q.timeout_s)
    memory = server_memory()
    created = ensure_collection(client, name, dims=dims, avglen=avglen, hnsw_m=q.hnsw_m, hnsw_ef_construct=q.hnsw_ef_construction, int8=q.int8_quantization)
    store = QdrantStore(client, name, batch_size=q.upsert_batch_size, ef_search=q.hnsw_ef_search, embed_model=model_id(vector_embedder or embedder), index_text=index_text)
    lexical = QdrantLexicalIndex(store)
    report: dict = {}
    complete, code = False, 0
    try:
        if abs(avglen - store.avglen) > 1e-9:
            raise RuntimeError("the collection's BM25 average length belongs to other chunks; use a new collection name")
        manifest = ingest_corpus(corpus, STRATEGY, store=store, embedder=embedder, cfg=cfg, lexical=lexical, vector_embedder=vector_embedder, index_text=index_text,
                                 store_location="qdrant", corpus_path="test416 private corpus", dataset_sha256=source["sha256"], code_fingerprint=code_fingerprint())
        report |= {k: manifest[k] for k in ("ingest_signature", "docs", "chunks", "verification")}
        store.stamp_embed_model(store.embed_model)
        store.mark_verified(store.count())
        ids = {p.payload["chunk_id"] for p in store.scroll(fields=["chunk_id"])}
        report["chunk_ids_equal_expected"] = ids == {c.chunk_id for c in chunks}
        report["sparse_ids_equal_expected"] = lexical.chunk_ids() == ids
        report["signature_check"] = ingest_signature(STRATEGY, embedder, cfg, vector_embedder, index_text) == store.get_signature()
        complete = bool(report["chunk_ids_equal_expected"] and report["sparse_ids_equal_expected"] and report["signature_check"])
        code = 0 if complete else 1
    except Exception as exc:  # noqa: BLE001 - reported, written to the manifest, resumable
        report["stopped"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        code = 3
    out = {"kind": "build test416 collection", "target": target, "collection": name, "complete": complete, "created_this_run": created,
           "started_utc": started.isoformat(), "code_fingerprint": code_fingerprint(), "source": info,
           "embedder": {"chunker": [embedder.name, embedder.revision], "vectors": [(vector_embedder or embedder).name, (vector_embedder or embedder).revision], "dims": dims,
                        "stats": vector_embedder.stats() if vector_embedder else None, "query_tag": QUERY_TAG.format(target=target) if vector_embedder else None},
           "server": {"collection": collection_summary(store), "memory_bytes_before": memory, "memory_bytes": server_memory()}, "report": report,
           "duration_s": round(time.perf_counter() - t0, 2)}
    run_dir = ROOT / "runs" / "ingest_qdrant" / f"{target}_{started.strftime('%Y%m%dT%H%M%S%fZ')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("complete", "server", "report", "duration_s")}, indent=2)[:3000])
    print(f"wrote {run_dir.relative_to(ROOT)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
