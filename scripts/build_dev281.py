"""Build the three Qdrant collections of the final evaluation over the 281 dev papers (caption sections included).

    python scripts/build_dev281.py --target dev281_arctic_raw --dry-run          # chunks, longest chunk, token estimate; sends nothing
    python scripts/build_dev281.py --pilot 10                                    # embeds 10 chunks through Cortex (no Qdrant write); prints the query tag
    python scripts/build_dev281.py --target dev281_minilm_raw                    # local MiniLM vectors (the R0 arm only)
    python scripts/build_dev281.py --target dev281_arctic_raw                    # Cortex AI_EMBED vectors, BM25 over the raw chunk text
    python scripts/build_dev281.py --target dev281_arctic_headers                # '<title> | <section>\\n<chunk>' embedded and BM25-indexed
    python scripts/build_dev281.py --verify                                      # point counts, chunk-id parity across the three, memory

Every target uses the chunks of ``corpus_dev281.json`` made by the recursive chunker with the local MiniLM tokenizer, so all three collections hold
the same chunk ids; the payload text is always the raw chunk. Idempotent and resumable (documents already stored are skipped); a collection that
exists with another ingest signature is refused; nothing is ever deleted. Cortex vectors are cached on disk (``~/.local/share/advrag/eval_cache/``),
so a rerun or the second Cortex target never pays twice for a text it has already embedded. Only public Qasper dev text is sent.
Exit codes: 0 complete and verified, 1 verification failed, 3 stopped by a Snowflake failure (rerun to resume)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

STRATEGY = "recursive"
CORPUS = ROOT / "eval" / "datasets" / "qasper_dev" / "corpus_dev281.json"
TARGETS = ("dev281_minilm_raw", "dev281_arctic_raw", "dev281_arctic_headers")
CACHE = Path.home() / ".local" / "share" / "advrag" / "eval_cache" / "cortex_embed_arctic_l_v2.sqlite"
QUERY_TAG = "advrag-embed/{target}"


def make_chunks(corpus: dict, embedder) -> list:
    from rag.chunk_adapter import adapt_document, qasper_to_document

    return [c for doc_id, paper in corpus.items()
            for c in adapt_document(qasper_to_document(doc_id, paper), doc_id, STRATEGY, embedder=embedder).chunks]


def chunk_report(chunks: list, texts: list[str], embedder) -> dict:
    """Sizes in MiniLM tokens (the chunker's counter) and characters; the longest chunk is named by id only (no text is printed)."""
    tokens = [embedder.count_tokens(t) for t in texts]
    longest = max(range(len(texts)), key=lambda i: len(texts[i]))
    return {"chunks": len(chunks), "minilm_tokens": {"max": max(tokens), "mean": round(sum(tokens) / len(tokens), 1)},
            "chars": {"max": max(map(len, texts)), "mean": round(sum(map(len, texts)) / len(texts), 1)},
            "longest_chunk": {"chunk_id": chunks[longest].chunk_id, "chars": len(texts[longest]), "minilm_tokens": tokens[longest]}}


def sql_api(query_tag: str):
    from rag_core.env import load_env, present
    from rag_core.gateway import snowflake_base_url
    from rag_core.snowflake_sql import SqlApi

    load_env()
    if not all(present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT").values()):
        raise SystemExit("SKIPPED: Snowflake credentials are not set (names checked, values never read).")
    return SqlApi(snowflake_base_url(os.environ["SNOWFLAKE_ACCOUNT_URL"]), os.environ["SNOWFLAKE_PAT"], query_tag=query_tag)


def cortex_token_counts(api, texts: list[str], model: str, batch: int = 100) -> list[int | None]:
    """Tokens of each text as Snowflake counts them for this model (AI_COUNT_TOKENS, which runs no model and bills no AI credits), or None where it refuses.
    Texts travel as bound JSON arrays, ``batch`` per statement."""
    out: list[int | None] = []
    for i in range(0, len(texts), batch):
        body = {"statement": f"SELECT f.index, AI_COUNT_TOKENS('ai_embed', '{model}', f.value::string) FROM TABLE(FLATTEN(INPUT => PARSE_JSON(?))) f",
                "timeout": 120, "bindings": {"1": {"type": "TEXT", "value": json.dumps(texts[i : i + batch])}}}
        rows = {int(r[0]): (None if r[1] is None else int(r[1])) for r in api.rows(body, timeout_s=150)}
        out += [rows.get(j) for j in range(len(texts[i : i + batch]))]
    return out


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
    from rag.contextual import HeaderText, titles_of
    from rag.embedders import SentenceTransformerEmbedder
    from rag.ingestion import file_sha256, ingest_corpus, ingest_signature
    from rag.snowflake_embedder import SnowflakeEmbedder
    from scripts.build_qdrant import collection_summary, server_memory
    from utils.fingerprint import code_fingerprint

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", choices=TARGETS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pilot", type=int, metavar="N", help="embed the first N chunks through Cortex and stop (nothing is written to Qdrant)")
    ap.add_argument("--token-check", type=int, metavar="N", help="count Cortex tokens (AI_COUNT_TOKENS, no model call) of the N longest embedded texts, raw and headed; -1 = every chunk")
    ap.add_argument("--verify", action="store_true", help="read-only: counts, id parity, memory")
    ap.add_argument("--query-prefix", default="", help="prefix of QUERIES (documents never get one); decided in the pre-registration Deviations")
    args = ap.parse_args(argv)
    if not (args.target or args.pilot or args.verify or args.token_check):
        ap.error("give --target, --pilot or --verify")
    q = cfg.store.qdrant
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder.from_config(cfg)  # decides the chunks (local model, no download)
    chunks = make_chunks(corpus, embedder)
    raw = [c.text for c in chunks]
    header = HeaderText(titles_of(corpus), separator=q.header_separator)
    headed = [header(c) for c in chunks]
    source = {"path": CORPUS.relative_to(ROOT).as_posix(), "sha256": file_sha256(CORPUS), "papers": len(corpus), "chunks": len(chunks)}

    if args.token_check:
        api = sql_api(QUERY_TAG.format(target="tokencheck"))
        report = {}
        for label, texts_ in (("raw", raw), ("headed", headed)):
            order = list(range(len(texts_))) if args.token_check < 0 else sorted(range(len(texts_)), key=lambda i: -len(texts_[i]))[: args.token_check]
            counts = cortex_token_counts(api, [texts_[i] for i in order], "snowflake-arctic-embed-l-v2.0")
            known = [c for c in counts if c is not None]
            report[label] = {"checked": len(order), "counted": len(known), "mean_tokens": round(sum(known) / len(known), 1) if known else None, "max_tokens": max(known) if known else None,
                             "longest": {"chunk_id": chunks[order[counts.index(max(known))]].chunk_id, "chars": len(texts_[order[counts.index(max(known))]])} if known else None,
                             "over_512": sum(c > 512 for c in known)}
        print(json.dumps(report, indent=2))
        return 0

    if args.pilot:
        tag = QUERY_TAG.format(target="pilot")
        api = sql_api(tag)
        e = SnowflakeEmbedder(api, cache_path=CACHE, batch_size=32)
        part = raw[: args.pilot]
        t0 = time.perf_counter()
        vectors = e.encode_documents(part)
        import numpy as np

        norms = np.linalg.norm(vectors, axis=1)
        counts = cortex_token_counts(api, part, e.name)
        print(json.dumps({"query_tag": tag, "model": e.name, "texts": len(part), "dims": int(vectors.shape[1]), "norm_min_max": [float(norms.min()), float(norms.max())],
                          "cortex_tokens": counts, "minilm_tokens": [embedder.count_tokens(t) for t in part], "stats": e.stats(),
                          "seconds": round(time.perf_counter() - t0, 2)}, indent=2))
        return 0

    if args.verify:
        from db.qdrant import build_qdrant_client as bc
        from rag_core.env import load_env

        load_env()
        client = bc(timeout=q.timeout_s)
        want = {c.chunk_id for c in chunks}
        result: dict = {"expected_chunks": len(want)}
        for t in TARGETS:
            name = getattr(q.collections, t)
            if not call(lambda: client.collection_exists(name)):
                result[t] = "missing"
                continue
            store = QdrantStore(client, name, batch_size=q.upsert_batch_size)
            ids = {p.payload["chunk_id"] for p in store.scroll(fields=["chunk_id"])}
            sparse_ids = QdrantLexicalIndex(store).chunk_ids()
            result[t] = {**collection_summary(store), "chunk_ids_equal_expected": ids == want, "sparse_ids_equal_expected": sparse_ids == want,
                         "verified_chunks": store.verified_chunks(), "embed_model": store.get_embed_model(), "signature": (store.get_signature() or "")[:12]}
        result["memory_bytes"] = server_memory()
        print(json.dumps(result, indent=2))
        return 0 if all(isinstance(v, dict) and v["chunk_ids_equal_expected"] and v["sparse_ids_equal_expected"] and v["points"] == len(want)
                        for k, v in result.items() if k in TARGETS) else 1

    target = args.target
    name = getattr(q.collections, target)
    index_text = header if target.endswith("headers") else None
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
    if target != "dev281_minilm_raw":
        vector_embedder = SnowflakeEmbedder(sql_api(QUERY_TAG.format(target=target)), cache_path=CACHE, batch_size=32, query_prefix=args.query_prefix)
        dims = vector_embedder.dims
    from rag_core.env import load_env

    load_env()
    client = build_qdrant_client(timeout=q.timeout_s)
    created = ensure_collection(client, name, dims=dims, avglen=avglen, hnsw_m=q.hnsw_m, hnsw_ef_construct=q.hnsw_ef_construction, int8=q.int8_quantization)
    store = QdrantStore(client, name, batch_size=q.upsert_batch_size, ef_search=q.hnsw_ef_search, embed_model=model_id(vector_embedder or embedder),
                        index_text=index_text)
    lexical = QdrantLexicalIndex(store)
    report: dict = {}
    complete, code = False, 0
    try:
        if abs(avglen - store.avglen) > 1e-9:
            raise RuntimeError("the collection's BM25 average length belongs to other chunks; use a new collection name")
        manifest = ingest_corpus(corpus, STRATEGY, store=store, embedder=embedder, cfg=cfg, lexical=lexical, vector_embedder=vector_embedder,
                                 index_text=index_text, store_location="qdrant", corpus_path=source["path"], dataset_sha256=source["sha256"],
                                 code_fingerprint=code_fingerprint())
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
    out = {"kind": "build dev281 collection", "target": target, "collection": name, "complete": complete, "created_this_run": created,
           "started_utc": started.isoformat(), "code_fingerprint": code_fingerprint(), "source": info,
           "embedder": {"chunker": [embedder.name, embedder.revision], "vectors": [(vector_embedder or embedder).name, (vector_embedder or embedder).revision], "dims": dims,
                        "stats": vector_embedder.stats() if vector_embedder else None, "query_tag": QUERY_TAG.format(target=target) if vector_embedder else None},
           "server": {"collection": collection_summary(store), "memory_bytes": server_memory()}, "report": report,
           "duration_s": round(time.perf_counter() - t0, 2)}
    run_dir = ROOT / "runs" / "ingest_qdrant" / f"{target}_{started.strftime('%Y%m%dT%H%M%S%fZ')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("complete", "server", "report", "duration_s")}, indent=2)[:3000])
    print(f"wrote {run_dir.relative_to(ROOT)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
