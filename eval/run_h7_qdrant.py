"""H7-Qdrant: the same retrieval over the old store (Chroma + SQLite FTS5) and over Qdrant. DEV split only; retrieval only, no LLM.
Pre-registered in ``eval/PREREGISTRATION_h7_qdrant.md``.

    CHROMA_LOCAL_PATH=<chroma_v2> python eval/run_h7_qdrant.py run --mode paper      # nDCG@10 (primary)
    CHROMA_LOCAL_PATH=<chroma_v2> python eval/run_h7_qdrant.py run --mode corpus     # Recall@50 (EXTENSION: corpus-wide)
    python eval/run_h7_qdrant.py decide --paper runs/eval/<run> --corpus runs/eval/<run>

Before anything is scored the runner proves that both stores hold the same chunks and (within the pre-registered tolerance) the same document
vectors, and it embeds each question once for both arms. There is no option to evaluate the test split. Only the question vectors and the
questions' search terms reach Qdrant (public Qasper text)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from eval.compare import RESAMPLES, SEED, load_rows  # noqa: E402
from eval.gold_spans import paragraph_index  # noqa: E402
from eval.h7_decision import _line, difference, passes  # noqa: E402
from eval.run_retrieval_eval import (  # noqa: E402
    DATASET_DIR,
    LATENCY_LABEL,
    SETTING_LABELS,
    evaluate_arm,
    hardware_info,
    library_versions,
    preregistration_info,
    query_for,
    summarize,
    write_run,
)
from eval.run_store_eval import SETTINGS, STRATEGY, WARMUP, FixedQueryEmbedder, h7_arm  # noqa: E402
from rag.eval_metrics import DEEP_KS  # noqa: E402

PREREG_FILE = ROOT / "eval" / "PREREGISTRATION_h7_qdrant.md"
PREREG_HASH_FILE = ROOT / "eval" / "PREREGISTRATION_h7_qdrant.sha256"
EXPERIMENT = "H7-qdrant"
ARMS = ("chroma", "qdrant")
MARGIN = -0.02
PRIMARY = {"paper": "nDCG@10", "corpus": "Recall@50"}
SECONDARY = {"paper": ("MRR", "HitRate@5", "EvidenceRecall@10"), "corpus": ("nDCG@10", "DocHit@10")}


def check_same_data(stores: dict) -> dict:
    """``{arm: info}``. Refuses unless the Qdrant arm holds the chunks, text, metadata and (within tolerance) vectors of the Chroma arm, and
    each lexical index holds the same chunk ids."""
    from rag.store_copy import digest, read_store
    from scripts.build_qdrant import CopyMismatch, verify_copy

    (chroma, fts), (qdrant, lexical) = stores["chroma"], stores["qdrant"]
    chunks, vectors = read_store(chroma)
    if fts.chunk_ids() != {c.chunk_id for c in chunks}:
        raise SystemExit("REFUSED: the FTS5 index does not hold the same chunk ids as the Chroma store")
    try:
        copy = verify_copy(chunks, vectors, qdrant, lexical)
    except CopyMismatch as exc:
        raise SystemExit(f"REFUSED: the arms do not hold the same data: {exc}") from None
    if qdrant.get_signature() != chroma.get_signature():
        raise SystemExit("REFUSED: the two stores have different ingest signatures")
    return {"chroma": {"vector_collection": chroma.name, "vector_count": len(chunks), "lexical": str(getattr(fts, "path", "")).replace(str(Path.home()), "~"),
                       "ingest_signature": chroma.get_signature(), "store_digest": digest(chunks, vectors)},
            "qdrant": {"vector_collection": qdrant.name, "vector_count": copy["chunks"], "lexical": lexical.path,
                       "ingest_signature": qdrant.get_signature(), "copy_check": copy}}


def build_real_stores(queries: list[str]):
    """(stores, embedder, server description): the local Chroma store and the Qdrant collection copied from it."""
    from config import cfg
    from db.qdrant import QdrantLexicalIndex, QdrantStore, build_qdrant_client, call
    from db.store import build_store
    from rag.embedders import SentenceTransformerEmbedder
    from rag.lexical import SqliteFtsIndex, lexical_index_path
    from rag_core.env import load_env
    from scripts.build_qdrant import collection_summary, server_memory

    load_env()
    embedder = SentenceTransformerEmbedder.from_config(cfg)
    q = cfg.store.qdrant
    client = build_qdrant_client(timeout=q.timeout_s)
    name = q.collections.dev200_minilm
    if not call(lambda: client.collection_exists(name)):
        raise SystemExit(f"REFUSED: collection {name} does not exist (scripts/build_qdrant.py --target dev200_minilm)")
    store = QdrantStore(client, name, batch_size=q.upsert_batch_size, ef_search=q.hnsw_ef_search)
    stores = {"chroma": (build_store(cfg, STRATEGY), SqliteFtsIndex(lexical_index_path(cfg, STRATEGY))),
              "qdrant": (store, QdrantLexicalIndex(store))}
    info = store.info()
    server = {"version": call(client.info).version, "collection": collection_summary(store), "memory_bytes": server_memory(),
              "hnsw": {"m": info.config.hnsw_config.m, "ef_construct": info.config.hnsw_config.ef_construct, "ef_search": store.ef_search,
                       "full_scan_threshold_kb": info.config.hnsw_config.full_scan_threshold},
              "indexing_threshold_kb": info.config.optimizer_config.indexing_threshold, "quantization": None if info.config.quantization_config is None else "set",
              "bm25_avglen": store.avglen}
    return stores, FixedQueryEmbedder(embedder, queries), server


def run(args, *, stores_builder=build_real_stores, prereg=PREREG_FILE, prereg_hash=PREREG_HASH_FILE) -> int:
    from config import cfg
    from eval.heldout import refuse_heldout_inputs
    from rag.retriever import Retriever
    from utils.fingerprint import code_fingerprint

    golden_path, split_path, corpus_path = (DATASET_DIR / n for n in ("golden_set_v2.json", "split.json", "corpus.json"))
    refuse_heldout_inputs([golden_path, split_path, corpus_path])
    prereg_info = preregistration_info(Path(prereg), Path(prereg_hash))
    if prereg_info is None or prereg_info["recorded_sha256"] is None:
        raise SystemExit("REFUSED: H7-Qdrant needs its pre-registration file and the recorded sha256")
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
    arms = [h7_arm(n) for n in ARMS]
    fingerprint = code_fingerprint()
    started = datetime.now(timezone.utc)

    stores, embedder, server = stores_builder([query_for(q, args.mode, None) for q in questions])
    info = check_same_data(stores)
    rows: list[dict] = []
    for arm in arms:
        store, lexical = stores[arm.name]
        index: dict[str, list] = {}
        for c in store.get_all():
            index.setdefault(c.doc_id, []).append(c)
        print(f"arm {arm.name} on {len(questions)} dev questions, mode={args.mode}, top_k={top_k}, candidate_k={candidate_k}")
        rows += evaluate_arm(arm, Retriever(store, embedder, lexical, cfg=cfg), index, questions, eval_mode=args.mode, warmup=WARMUP,
                             seed=0, top_k=top_k, candidate_k=candidate_k, paragraphs=paragraphs, deep_ks=tuple(k for k in DEEP_KS if k <= top_k))
    config = {
        "created_utc": started.isoformat(), "experiment": EXPERIMENT, "split": "dev", "eval_mode": args.mode, "setting": SETTING_LABELS[args.mode],
        "preregistration": {**prereg_info, "path": "eval/" + Path(prereg_info["path"]).name},
        "arms": {a.name: asdict(a) for a in arms}, "top_k": top_k, "candidate_k": candidate_k, "seed": 0,
        "warmup_requests_discarded_per_arm": WARMUP, "scored_questions": len(questions),
        "scored_papers": len({q["paper_id"] for q in questions}),
        "relevance_rule": "same doc_id and section, character overlap >= 0.5 * min(len(span), len(chunk))",
        "latency_label": LATENCY_LABEL + "; query embedding is precomputed; the qdrant arm is a cloud service reached over the internet",
        "embedder": {"name": embedder.name, "revision": embedder.revision, "max_seq_length": embedder.max_seq_length,
                     "query_vectors_sha256": embedder.digest()},
        "stores": info, "qdrant": server, "code_fingerprint": fingerprint,
        "golden_set": {"path": "eval/datasets/qasper_dev/" + golden_path.name, "sha256": golden_sha},
        "split_file": {"path": "eval/datasets/qasper_dev/" + split_path.name, "sha256": hashlib.sha256(split_path.read_bytes()).hexdigest()},
        "corpus": {"path": "eval/datasets/qasper_dev/" + corpus_path.name, "sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest()},
        "hardware": hardware_info(), "libraries": library_versions() | {"qdrant-client": metadata.version("qdrant-client")},
    }
    run_dir = write_run(Path(args.out), config, rows, summarize(rows, arms, warmup=WARMUP, eval_mode=args.mode), started=started, split="dev",
                        eval_mode=args.mode)
    print(f"wrote {run_dir}")
    return 0


# ---- the decision rule (pre-registration section 4) --------------------------------------------------------------------------

def decide(rows: dict[str, list[dict]]) -> dict:
    """``rows``: mode -> per-question rows of that run."""
    primary = [difference(rows[mode], "qdrant", "chroma", metric, 0.05) for mode, metric in PRIMARY.items()]
    for interval in primary:
        interval["passes"] = passes([interval], MARGIN)
        interval["shown_worse"] = interval["ci_high"] < 0
    adopt = passes(primary, MARGIN)
    return {"margin": MARGIN, "resamples": RESAMPLES, "seed": SEED, "primary": primary, "adopt_qdrant": adopt,
            "decision": "adopt Qdrant" if adopt else "keep Chroma + FTS5",
            "secondary_descriptive": [difference(rows[mode], "qdrant", "chroma", metric, 0.05)
                                      for mode, metrics in SECONDARY.items() for metric in metrics]}


def check_runs(configs: dict[str, dict]) -> None:
    for mode, config in configs.items():
        if (config.get("experiment"), config.get("split"), config.get("eval_mode")) != (EXPERIMENT, "dev", mode):
            raise SystemExit(f"REFUSED: the {mode} run is not an H7-Qdrant dev run of that mode")
    a, b = configs["paper"], configs["corpus"]
    same = {"code fingerprint": lambda c: c["code_fingerprint"], "pre-registration": lambda c: c["preregistration"]["sha256_original_text"],
            "store digest": lambda c: c["stores"]["chroma"]["store_digest"], "golden set": lambda c: c["golden_set"]["sha256"]}
    for name, get in same.items():
        if get(a) != get(b):
            raise SystemExit(f"REFUSED: the two runs differ in their {name}")


def report(result: dict) -> str:
    lines = [f"H7-Qdrant (DEV, pre-registered). Adopt if the lower CI bound of qdrant - chroma > {result['margin']} on nDCG@10 (paper) AND "
             "Recall@50 (corpus). Paper-clustered paired bootstrap.", ""]
    for i in result["primary"]:
        lines.append(_line(i) + f"  -> {'PASS' if i['passes'] else 'FAIL'}" + (" (shown worse)" if i["shown_worse"] else ""))
    lines += ["", f"DECISION: {result['decision']}.", "", "[secondary, descriptive only]"]
    lines += [_line(i) for i in result["secondary_descriptive"]]
    return "\n".join(lines) + "\n"


def run_decide(args) -> int:
    from utils.fingerprint import code_fingerprint

    folders = {"paper": Path(args.paper), "corpus": Path(args.corpus)}
    configs = {m: json.loads((f / "config.json").read_text(encoding="utf-8")) for m, f in folders.items()}
    check_runs(configs)
    started = datetime.now(timezone.utc)
    result = {"created_utc": started.isoformat(), "experiment": EXPERIMENT, "split": "dev", "code_fingerprint": code_fingerprint(),
              "preregistration_sha256": configs["paper"]["preregistration"]["sha256_original_text"],
              "source_run": {m: f"runs/eval/{f.resolve().name}" for m, f in folders.items()},
              **decide({m: load_rows(f) for m, f in folders.items()})}
    run_dir = Path(args.out) / f"{started.strftime('%Y%m%dT%H%M%SZ')}_{result['code_fingerprint'][:8]}_h7_qdrant_decision"
    run_dir.mkdir(parents=True, exist_ok=False)
    text = report(result)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (run_dir / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {run_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # no abbreviations: "--split test" must not be read as another option
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", allow_abbrev=False)
    p.add_argument("--mode", choices=list(SETTINGS), required=True)
    p.add_argument("--out", default=str(ROOT / "runs" / "eval"))
    d = sub.add_parser("decide", allow_abbrev=False)
    d.add_argument("--paper", required=True)
    d.add_argument("--corpus", required=True)
    d.add_argument("--out", default=str(ROOT / "runs" / "analysis"))
    args = ap.parse_args(argv)
    return run(args) if args.command == "run" else run_decide(args)


if __name__ == "__main__":
    sys.exit(main())
