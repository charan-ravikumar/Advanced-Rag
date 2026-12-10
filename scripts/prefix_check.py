"""Sanity check of the Arctic query prefix on 20 dev questions (eval/PREREGISTRATION_final.md, Deviations). NOT a selection: the prefix is the one the
model card documents ('query: ' on queries only); this script only shows whether leaving it out would have changed anything visible.

    python scripts/prefix_check.py        # dense leg only, dev281_arctic_raw, 20 answerable dev questions (every 43rd by id); prints a table"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main() -> int:
    import numpy as np

    from config import cfg
    from db.qdrant import QdrantLexicalIndex, QdrantStore, build_qdrant_client
    from eval.run_retrieval_eval import ARMS, evaluate_arm
    from rag.query_vectors import DEFAULT_CACHE, CachedEmbedder, QueryVectorCache
    from rag.retriever import Retriever
    from rag.snowflake_embedder import SnowflakeEmbedder
    from rag_core.env import load_env
    from scripts.precompute_queries import sql_api

    load_env()
    golden = json.loads((ROOT / "eval/datasets/qasper_dev/golden_set_v3.json").read_text(encoding="utf-8"))
    questions = sorted((q for q in golden["questions"] if q["answerable"]), key=lambda q: q["id"])[::43][:20]
    q = cfg.store.qdrant
    store = QdrantStore(build_qdrant_client(timeout=q.timeout_s), q.collections.dev281_arctic_raw, ef_search=q.hnsw_ef_search)
    index: dict[str, list] = {}
    for c in store.get_all():
        index.setdefault(c.doc_id, []).append(c)
    api, cache, out = sql_api("advrag-eval/prefix-check"), QueryVectorCache(DEFAULT_CACHE), {}
    for label, prefix in (("query: ", "query: "), ("none", "")):
        embedder = CachedEmbedder(SnowflakeEmbedder(api, query_prefix=prefix), cache, prefix=prefix)
        retriever = Retriever(store, embedder, QdrantLexicalIndex(store), cfg=cfg)
        rows = evaluate_arm(ARMS["R1V"], retriever, index, questions, eval_mode="paper", warmup=0, seed=0)
        out[label] = {m: float(np.mean([r["metrics"][m] for r in rows])) for m in ("nDCG@10", "HitRate@5", "EvidenceRecall@10", "MRR")}
        out[label]["top1_chunks"] = [r["retrieved"][0]["chunk_id"] if r["retrieved"] else None for r in rows]
    same = sum(a == b for a, b in zip(out["query: "]["top1_chunks"], out["none"]["top1_chunks"]))
    for v in out.values():
        v.pop("top1_chunks")
    print(json.dumps({"questions": len(questions), "dense_leg_only": True, "results": out, "top1_identical": f"{same}/{len(questions)}"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
