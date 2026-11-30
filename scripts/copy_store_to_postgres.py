"""Copy one strategy's local Chroma store (chunks and vectors) into Postgres, and check the copy.

    docker compose --env-file /dev/null -f compose.postgres.yaml up -d --wait
    CHROMA_LOCAL_PATH=<store> python scripts/copy_store_to_postgres.py --strategy recursive

Reads the Chroma store only. Nothing is embedded, nothing is deleted in either store, and a rerun writes nothing when the copy is already
complete. The Postgres lexical table gets both indexes (tsvector and, on a server with pg_search, bm25).
A manifest is written to runs/ingest_pg/<strategy>_<UTC timestamp>/manifest.json. Exit code 1 if the copy cannot be proven.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from config import cfg
    from db.postgres import LEXICAL_RANKINGS, build_postgres_store, describe_dsn
    from db.store import STRATEGIES, build_store, resolve_store_path
    from rag.store_copy import CopyError, copy_store
    from utils.fingerprint import code_fingerprint

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", default="recursive", choices=STRATEGIES)
    ap.add_argument("--ranking", default=cfg.store.postgres.lexical_ranking, choices=LEXICAL_RANKINGS,
                    help="bm25 builds both lexical indexes (needs pg_search); tsvector only the full-text one")
    args = ap.parse_args(argv)

    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    source = build_store(cfg, args.strategy)
    dims = len(source.get_vectors([next(source.iter_chunks()).chunk_id]).popitem()[1])
    target, lexical = build_postgres_store(cfg, args.strategy, dims=dims, ranking=args.ranking)
    try:
        report = copy_store(source, target, lexical)
        target.analyze()
        lexical.analyze()
        with target.pool.connection() as conn:
            server = {"version": conn.execute("SHOW server_version").fetchone()[0],
                      "extensions": dict(conn.execute("SELECT extname, extversion FROM pg_extension").fetchall())}
    except CopyError as exc:
        print(f"COPY FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        target.pool.close()
    manifest = {
        "kind": "copy chroma -> postgres",
        "strategy": args.strategy,
        "started_utc": started.isoformat(),
        "code_fingerprint": code_fingerprint(),
        "source": {"location": str(resolve_store_path(os.environ.get("CHROMA_LOCAL_PATH") or cfg.store.chroma_dir)),
                   "collection": source.name},
        "target": {"server": describe_dsn(target.pool.dsn), "schema": target.schema, "collection": target.name, "dims": dims,
                   "hnsw": {"m": target.m, "ef_construction": target.ef_construction, "ef_search": target.ef_search},
                   "lexical": lexical.path, **server},
        "ingest_signature": report["signature"],
        "chunks": {"total": report["chunks"], "docs": report["docs"], "vector_rows_written": report["vector_rows_written"],
                   "lexical_rows_written": report["lexical_rows_written"]},
        "store_digest": report["digest"],
        "verification": {"ok": True, "same_chunks_text_metadata_and_vectors": True, "same_lexical_chunk_ids": True},
        "duration_s": round(time.perf_counter() - t0, 2),
    }
    home = str(Path.home())
    manifest["source"]["location"] = manifest["source"]["location"].replace(home, "~")
    run_dir = ROOT / "runs" / "ingest_pg" / f"{args.strategy}_{started.strftime('%Y%m%dT%H%M%S%fZ')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"wrote {run_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
