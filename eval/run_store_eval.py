"""H7: the same retrieval over two stores. DEV split only; retrieval only (``Retriever.retrieve``), no LLM, no network beyond the local
Postgres server. Pre-registered in ``eval/PREREGISTRATION_h7.md``.

    CHROMA_LOCAL_PATH=<chroma_v2> python eval/run_store_eval.py --mode paper      # nDCG@10 (primary)
    CHROMA_LOCAL_PATH=<chroma_v2> python eval/run_store_eval.py --mode corpus     # Recall@50 (EXTENSION: corpus-wide)
    python eval/h7_decision.py --paper runs/eval/<run> --corpus runs/eval/<run>

Arms: ``chroma`` (Chroma + SQLite FTS5), ``pg_bm25`` and ``pg_tsv`` (pgvector + pg_search BM25 / full-text search), each with arm D's
retrieval configuration. Before anything is scored the runner proves that every store holds the same chunks and the same document
vectors, and it embeds each question once for all arms. There is no option to evaluate the test split.

Output: runs/eval/<UTC>_<fingerprint8>_dev_<mode>/ with config.json, per_question.jsonl, summary.json and SHA256SUMS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from eval.gold_spans import paragraph_index  # noqa: E402
from eval.run_retrieval_eval import (  # noqa: E402
    DATASET_DIR,
    LATENCY_LABEL,
    SETTING_LABELS,
    Arm,
    evaluate_arm,
    hardware_info,
    library_versions,
    preregistration_info,
    query_for,
    summarize,
    write_run,
)
from rag.eval_metrics import DEEP_KS  # noqa: E402

PREREG_FILE = ROOT / "eval" / "PREREGISTRATION_h7.md"
PREREG_HASH_FILE = ROOT / "eval" / "PREREGISTRATION_h7.sha256"
STORE_ARMS = ("chroma", "pg_bm25", "pg_tsv")
SETTINGS = {"paper": (10, 20), "corpus": (50, 100)}  # mode -> (top_k, candidate_k)
STRATEGY = "recursive"
SEED, WARMUP = 0, 5


def h7_arm(name: str) -> Arm:
    """Arm D's retrieval configuration; the name says which store it reads."""
    return Arm(name, STRATEGY, "hybrid", "rrf", 60, 1.0, 0.7)


class FixedQueryEmbedder:
    """Every question is embedded once, before any arm runs; the arms get that one vector. So the arms cannot differ in their query
    vectors, and none of them pays (or is spared) the embedding time."""

    def __init__(self, inner, queries: list[str]):
        self.name, self.revision, self.max_seq_length = inner.name, inner.revision, inner.max_seq_length
        self._vectors = {q: inner.encode_query(q) for q in dict.fromkeys(queries)}

    def encode_query(self, text: str):
        return self._vectors[text]

    def digest(self) -> str:
        import numpy as np

        h = hashlib.sha256()
        for q in sorted(self._vectors):
            h.update(q.encode("utf-8") + b"\0" + np.asarray(self._vectors[q], dtype="<f4").tobytes())
        return h.hexdigest()


def check_same_data(stores: dict) -> dict:
    """``{arm: info}``. Refuses unless every arm's vector store holds the same chunks, metadata, text and vectors, and every lexical
    index holds the same chunk ids. ``stores``: arm -> (vector store, lexical index)."""
    from rag.store_copy import digest, read_store

    out, seen, digests = {}, {}, {}
    for arm, (store, lexical) in stores.items():
        if id(store) not in seen:
            chunks, vectors = read_store(store)
            seen[id(store)] = (chunks, digest(chunks, vectors))
        chunks, digests[arm] = seen[id(store)]
        ids = {c.chunk_id for c in chunks}
        if lexical.chunk_ids() != ids:
            raise SystemExit(f"REFUSED: the lexical index of arm {arm} does not hold the same chunk ids as its vector store")
        out[arm] = {"vector_collection": store.name, "vector_count": len(chunks), "lexical": str(getattr(lexical, "path", "")),
                    "ingest_signature": store.get_signature(), "store_digest": digests[arm]}
    if len(set(digests.values())) != 1:
        raise SystemExit(f"REFUSED: the arms do not hold the same chunks and vectors: {digests}")
    for arm in out:  # paths under the home folder are recorded without the user's name
        out[arm]["lexical"] = out[arm]["lexical"].replace(str(Path.home()), "~")
    return out


def build_real_stores(queries: list[str], candidate_k: int):
    """(stores, embedder, server description) from config.yaml: the local Chroma store and the local Postgres copy of it."""
    from config import cfg
    from db.postgres import PostgresLexicalIndex, build_postgres_store, describe_dsn
    from db.store import build_store
    from rag.embedders import SentenceTransformerEmbedder
    from rag.lexical import SqliteFtsIndex, lexical_index_path

    embedder = SentenceTransformerEmbedder.from_config(cfg)
    chroma = build_store(cfg, STRATEGY)
    fts = SqliteFtsIndex(lexical_index_path(cfg, STRATEGY))
    pg, bm25 = build_postgres_store(cfg, STRATEGY, dims=embedder.dim, ranking="bm25")
    tsv = PostgresLexicalIndex(pg.pool, pg.name, ranking="tsvector", schema=pg.schema,
                               ts_rank_normalization=cfg.store.postgres.ts_rank_normalization)
    stores = {"chroma": (chroma, fts), "pg_bm25": (pg, bm25), "pg_tsv": (pg, tsv)}
    fixed = FixedQueryEmbedder(embedder, queries)
    probe = fixed.encode_query(queries[0])
    plan = pg.explain(probe, candidate_k)
    if not any(f"{pg.name}_hnsw" in line for line in plan):
        raise SystemExit("REFUSED: the unfiltered Postgres search is not served by the HNSW index:\n" + "\n".join(plan))
    with pg.pool.connection() as conn:
        server = {"server": describe_dsn(pg.pool.dsn), "version": conn.execute("SHOW server_version").fetchone()[0],
                  "extensions": dict(conn.execute("SELECT extname, extversion FROM pg_extension").fetchall()),
                  "hnsw": {"m": pg.m, "ef_construction": pg.ef_construction, "ef_search": pg.ef_search, "force_index": pg.force_index},
                  "ts_rank_normalization": tsv.ts_rank_normalization, "plan_unfiltered": plan,
                  "plan_filtered": pg.explain(probe, candidate_k, where={"doc_id": "x"})}
    return stores, fixed, server


def main(argv=None, *, stores_builder=build_real_stores, prereg=PREREG_FILE, prereg_hash=PREREG_HASH_FILE) -> int:
    # no abbreviations: "--split test" must not be read as "--split-file test"
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=list(SETTINGS), required=True)
    ap.add_argument("--out", default=str(ROOT / "runs" / "eval"))
    ap.add_argument("--golden", default=str(DATASET_DIR / "golden_set_v2.json"))
    ap.add_argument("--corpus", default=str(DATASET_DIR / "corpus.json"))
    ap.add_argument("--split-file", default=str(DATASET_DIR / "split.json"))
    args = ap.parse_args(argv)

    from eval.heldout import refuse_heldout_inputs
    from utils.fingerprint import code_fingerprint

    golden_path, split_path, corpus_path = Path(args.golden), Path(args.split_file), Path(args.corpus)
    refuse_heldout_inputs([golden_path, split_path, corpus_path])
    prereg_info = preregistration_info(Path(prereg), Path(prereg_hash))
    if prereg_info is None or prereg_info["recorded_sha256"] is None:
        raise SystemExit("REFUSED: H7 needs its pre-registration file and the recorded sha256")
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    golden_sha = hashlib.sha256(golden_path.read_bytes()).hexdigest()
    if split.get("golden_set_sha256") != golden_sha:
        raise SystemExit("REFUSED: split.json was made for a different golden set (sha256 mismatch).")
    by_id = {q["id"]: q for q in golden["questions"]}
    questions = [by_id[i] for i in sorted(split["dev"]) if by_id[i]["answerable"]]
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    paragraphs = {p: paragraph_index(p, corpus[p]) for p in {q["paper_id"] for q in questions}}
    top_k, candidate_k = SETTINGS[args.mode]
    arms = [h7_arm(n) for n in STORE_ARMS]
    fingerprint = code_fingerprint()
    started = datetime.now(timezone.utc)

    from config import cfg
    from rag.retriever import Retriever

    stores, embedder, server = stores_builder([query_for(q, args.mode, None) for q in questions], candidate_k)
    info = check_same_data(stores)

    rows: list[dict] = []
    for arm in arms:
        store, lexical = stores[arm.name]
        index: dict[str, list] = {}
        for c in store.get_all():
            index.setdefault(c.doc_id, []).append(c)
        print(f"arm {arm.name} on {len(questions)} dev questions, mode={args.mode}, top_k={top_k}, candidate_k={candidate_k}")
        rows += evaluate_arm(arm, Retriever(store, embedder, lexical, cfg=cfg), index, questions, eval_mode=args.mode, warmup=WARMUP,
                             seed=SEED, top_k=top_k, candidate_k=candidate_k, paragraphs=paragraphs,
                             deep_ks=tuple(k for k in DEEP_KS if k <= top_k))

    config = {
        "created_utc": started.isoformat(),
        "experiment": "H7",
        "split": "dev",
        "eval_mode": args.mode,
        "setting": SETTING_LABELS[args.mode],
        "preregistration": {**prereg_info, "path": "eval/" + Path(prereg_info["path"]).name},
        "arms": {a.name: asdict(a) for a in arms},
        "top_k": top_k,
        "candidate_k": candidate_k,
        "seed": SEED,
        "warmup_requests_discarded_per_arm": WARMUP,
        "scored_questions": len(questions),
        "scored_papers": len({q["paper_id"] for q in questions}),
        "relevance_rule": "same doc_id and section, character overlap >= 0.5 * min(len(span), len(chunk))",
        "latency_label": LATENCY_LABEL + "; query embedding is precomputed; Postgres arms reach a local container over TCP",
        "embedder": {"name": embedder.name, "revision": embedder.revision, "max_seq_length": embedder.max_seq_length,
                     "query_vectors_sha256": embedder.digest()},
        "stores": info,
        "postgres": server,
        "code_fingerprint": fingerprint,
        "golden_set": {"path": "eval/datasets/qasper_dev/" + golden_path.name, "sha256": golden_sha},
        "split_file": {"path": "eval/datasets/qasper_dev/" + split_path.name,
                       "sha256": hashlib.sha256(split_path.read_bytes()).hexdigest()},
        "corpus": {"path": "eval/datasets/qasper_dev/" + corpus_path.name, "sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest()},
        "hardware": hardware_info(),
        "libraries": library_versions() | _database_libraries(),
    }
    run_dir = write_run(Path(args.out), config, rows, summarize(rows, arms, warmup=WARMUP, eval_mode=args.mode), started=started,
                        split="dev", eval_mode=args.mode)
    print(f"wrote {run_dir}")
    return 0


def _database_libraries() -> dict:
    from importlib import metadata

    out = {}
    for package in ("psycopg", "pgvector"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = None
    return out


if __name__ == "__main__":
    sys.exit(main())
