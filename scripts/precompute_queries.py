"""Compute, ONCE, everything a retrieval run needs from a model, and keep it on disk (eval/PREREGISTRATION_final.md, section 6).

    python scripts/precompute_queries.py --vectors                  # query vectors of every dev question: Cortex (Arctic, with the query prefix) and local MiniLM
    python scripts/precompute_queries.py --transform-pilot 10       # 10 questions through claude-haiku-5-5, both modes; prints tokens and projected cost
    python scripts/precompute_queries.py --transforms               # rewrite and HyDE for every dev question, then the vectors of the transformed texts

Each text is embedded ONE AT A TIME (so the stored millisecond figure is the latency of one query embedding), in the order of the golden set.
Caches: ``rag.query_vectors.DEFAULT_CACHE`` and ``rag.query_transform.DEFAULT_CACHE`` (paid work; never deleted without asking). Rerunning
only fills what is missing. Only public Qasper dev text goes to Snowflake. A Snowflake failure stops the script; rerun to resume (the daily limit)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DATASET = ROOT / "eval" / "datasets" / "qasper_dev"
GOLDEN = DATASET / "golden_set_v3.json"
CORPUS = DATASET / "corpus_dev281.json"
TAG = "advrag-eval/precompute-{what}"


def load() -> tuple[list[dict], dict]:
    questions = json.loads(GOLDEN.read_text(encoding="utf-8"))["questions"]
    return questions, json.loads(CORPUS.read_text(encoding="utf-8"))


def sql_api(tag: str):
    from rag_core.env import load_env, present
    from rag_core.gateway import snowflake_base_url
    from rag_core.snowflake_sql import SqlApi

    load_env()
    if not all(present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT").values()):
        raise SystemExit("SKIPPED: Snowflake credentials are not set (names checked; values never read).")
    return SqlApi(snowflake_base_url(os.environ["SNOWFLAKE_ACCOUNT_URL"]), os.environ["SNOWFLAKE_PAT"], query_tag=tag)


def cortex_cached(prefix: str, tag: str):
    from rag.query_vectors import DEFAULT_CACHE, CachedEmbedder, QueryVectorCache
    from rag.snowflake_embedder import SnowflakeEmbedder

    return CachedEmbedder(SnowflakeEmbedder(sql_api(tag), query_prefix=prefix), QueryVectorCache(DEFAULT_CACHE), prefix=prefix)


def vectors(questions: list[dict]) -> dict:
    from config import cfg
    from rag.embedders import SentenceTransformerEmbedder
    from rag.query_vectors import DEFAULT_CACHE, CachedEmbedder, QueryVectorCache

    out = {}
    minilm = CachedEmbedder(SentenceTransformerEmbedder.from_config(cfg), QueryVectorCache(DEFAULT_CACHE))
    for q in questions:
        minilm.encode_query(q["question"])
    out["minilm"] = minilm.stats()
    arctic = cortex_cached(cfg.store.qdrant.query_prefix, TAG.format(what="queries"))
    for i, q in enumerate(questions, 1):
        arctic.encode_query(q["question"])
        if i % 100 == 0:
            print(f"  arctic query vectors {i}/{len(questions)}", flush=True)
    out["arctic"] = arctic.stats()
    return out


def provider():
    from rag.query_transform import MODEL
    from rag_core.gateway import SnowflakeSqlProvider

    api = sql_api(TAG.format(what="transforms"))
    return SnowflakeSqlProvider(MODEL, api_factory=lambda base_url, token: api)


def transforms(questions: list[dict], corpus: dict, *, limit: int | None, threads: int) -> dict:
    from config import cfg
    from rag.query_transform import DEFAULT_CACHE, MODES, QueryTransformer, TransformCache

    transformer = QueryTransformer(provider(), TransformCache(DEFAULT_CACHE))
    todo = questions[:limit] if limit else questions
    arctic = cortex_cached(cfg.store.qdrant.query_prefix, TAG.format(what="queries"))
    stats: dict = {}

    def one(job):
        mode, q = job
        paper = corpus[q["paper_id"]]
        return mode, transformer.transform(mode, q["question"], paper.get("title", ""), paper.get("abstract", ""))

    for mode in MODES:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            done = list(pool.map(one, [(mode, q) for q in todo]))
        results = [t for _, t in done]
        for t in results:
            if not t.failed:
                (arctic.encode_query if t.role == "query" else lambda x: arctic.encode_documents([x]))(t.text)
        usage = [t.usage for t in results if t.usage and not t.cached]
        stats[mode] = {"questions": len(results), "failed": sum(t.failed for t in results), "reasons": sorted({t.reason for t in results if t.failed}),
                       "called_this_run": len(usage), "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in usage),
                       "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage),
                       "ms": sorted(round(t.ms) for t in results if not t.failed and t.ms)[:: max(1, len(results) // 10)]}
    stats["query_tag"] = TAG.format(what="transforms")
    stats["price_per_million"] = cfg.generation.prices.get(transformer.model) if isinstance(cfg.generation.prices, dict) else None
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vectors", action="store_true")
    ap.add_argument("--transform-pilot", type=int, metavar="N")
    ap.add_argument("--transforms", action="store_true")
    ap.add_argument("--threads", type=int, default=2, help="concurrent model calls for the transformations (latency is measured per call)")
    args = ap.parse_args(argv)
    questions, corpus = load()
    t0 = time.perf_counter()
    report: dict = {"questions": len(questions)}
    if args.vectors:
        report["vectors"] = vectors(questions)
    if args.transform_pilot:
        report["transform_pilot"] = transforms(questions, corpus, limit=args.transform_pilot, threads=1)
    if args.transforms:
        report["transforms"] = transforms(questions, corpus, limit=None, threads=args.threads)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
