"""H13: MiniLM against Qwen3 on Cloudflare, same Qdrant store, same chunks, same fusion. DEV split only; retrieval only, no LLM.
Pre-registered in ``eval/PREREGISTRATION_h13.md``.

    python eval/run_h13.py run --mode paper        # nDCG@10 (primary)
    python eval/run_h13.py run --mode corpus       # Recall@50 (EXTENSION: corpus-wide)
    python eval/run_h13.py latency                 # the latency probe: live embedding, no cache, arms alternating
    python eval/run_h13.py decide --paper runs/eval/<run> --corpus runs/eval/<run> --latency runs/measurements/<probe>

Before anything is scored the runner proves that both collections hold the same chunks with the same keyword settings and that every point
carries its arm's embedding model. There is no option to evaluate the test split. Only public Qasper text and questions are sent."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402

from eval.compare import RESAMPLES, SEED, holm_significant, load_rows  # noqa: E402
from eval.gold_spans import paragraph_index  # noqa: E402
from eval.h7_decision import _line, difference  # noqa: E402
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
from eval.run_store_eval import SETTINGS, WARMUP, FixedQueryEmbedder, h7_arm  # noqa: E402
from rag.eval_metrics import DEEP_KS  # noqa: E402

PREREG_FILE = ROOT / "eval" / "PREREGISTRATION_h13.md"
PREREG_HASH_FILE = ROOT / "eval" / "PREREGISTRATION_h13.sha256"
EXPERIMENT = "H13"
ARMS = ("minilm", "qwen3")
PRIMARY = {"paper": "nDCG@10", "corpus": "Recall@50"}
SECONDARY = {"paper": ("MRR", "HitRate@5", "EvidenceRecall@10"), "corpus": ("nDCG@10", "DocHit@10")}
SLO_MS = 1500.0
OVER_LIMIT_MS = 1e9  # a request that fell back to keywords counts as over any limit (pre-registration section 4)
NEURONS_PER_MILLION_TOKENS, USD_PER_1000_NEURONS = 1075, 0.011


def inputs():
    """(golden sha, split bytes, dev answerable questions, corpus), after the held-out guard."""
    from eval.heldout import refuse_heldout_inputs

    golden_path, split_path, corpus_path = (DATASET_DIR / n for n in ("golden_set_v2.json", "split.json", "corpus.json"))
    refuse_heldout_inputs([golden_path, split_path, corpus_path])
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    golden_sha = hashlib.sha256(golden_path.read_bytes()).hexdigest()
    if split.get("golden_set_sha256") != golden_sha:
        raise SystemExit("REFUSED: split.json was made for a different golden set (sha256 mismatch).")
    by_id = {q["id"]: q for q in golden["questions"]}
    questions = [by_id[i] for i in sorted(split["dev"]) if by_id[i]["answerable"]]
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    shas = {"golden_set_sha256": golden_sha, "split_file_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
            "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest()}
    return shas, questions, corpus


def prereg_checked(path=PREREG_FILE, hash_file=PREREG_HASH_FILE) -> dict:
    info = preregistration_info(Path(path), Path(hash_file))
    if info is None or info["recorded_sha256"] is None:
        raise SystemExit("REFUSED: H13 needs its pre-registration file and the recorded sha256")
    return {**info, "path": "eval/" + Path(info["path"]).name}


def check_same_chunks(stores: dict, embedders: dict) -> dict:
    """``{arm: info}``. Refuses unless both collections hold the same chunks, text, metadata and keyword settings, each point carries the
    model of its arm's embedder, and every point has a sparse vector."""
    from db.qdrant import model_id

    out, digests, lengths = {}, {}, {}
    for arm in ARMS:
        store, lexical = stores[arm]
        chunks = store.get_all()
        h = hashlib.sha256()
        for c in sorted(chunks, key=lambda c: c.chunk_id):
            h.update(json.dumps([c.to_metadata(), c.text], sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digests[arm], lengths[arm] = h.hexdigest(), store.avglen
        model = model_id(embedders[arm])
        if store.get_embed_model() != model or store.count_embed_model(model) != len(chunks):
            raise SystemExit(f"REFUSED: the {arm} collection does not hold the vectors of {model} on every point")
        if lexical.chunk_ids() != {c.chunk_id for c in chunks}:
            raise SystemExit(f"REFUSED: the {arm} collection has points without a sparse vector")
        out[arm] = {"collection": store.name, "chunks": len(chunks), "chunks_sha256": digests[arm], "embed_model": model,
                    "bm25_avglen": store.avglen, "ingest_signature": store.get_signature()}
    if len(set(digests.values())) != 1 or abs(lengths["minilm"] - lengths["qwen3"]) > 1e-9:
        raise SystemExit("REFUSED: the two collections do not hold the same chunks and keyword settings")
    return out


def build_real() -> tuple[dict, dict, dict]:
    """(stores, embedders, server description) of the two collections."""
    from config import cfg
    from db.qdrant import QdrantLexicalIndex, QdrantStore, build_qdrant_client, call
    from rag.cloudflare_embedder import CloudflareEmbedder
    from rag.embedders import SentenceTransformerEmbedder
    from rag_core.env import load_env
    from scripts.build_qdrant import collection_summary, server_memory

    load_env()
    q = cfg.store.qdrant
    client = build_qdrant_client(timeout=q.timeout_s)
    embedders = {"minilm": SentenceTransformerEmbedder.from_config(cfg), "qwen3": CloudflareEmbedder.from_config(cfg)}
    stores = {}
    for arm in ARMS:
        name = getattr(q.collections, f"dev200_{arm}")
        if not call(lambda name=name: client.collection_exists(name)):
            raise SystemExit(f"REFUSED: collection {name} does not exist (scripts/build_qdrant.py --target dev200_{arm})")
        store = QdrantStore(client, name, batch_size=q.upsert_batch_size, ef_search=q.hnsw_ef_search)
        stores[arm] = (store, QdrantLexicalIndex(store))
    server = {"version": call(client.info).version, "memory_bytes": server_memory(),
              "collections": {arm: collection_summary(stores[arm][0]) for arm in ARMS}}
    return stores, embedders, server


def cloudflare_stats(embedder) -> dict | None:
    return embedder.stats() if hasattr(embedder, "stats") else None


def base_config(prereg: dict, shas: dict, mode: str, server: dict, info: dict, embedders: dict, fingerprint: str, started: datetime) -> dict:
    return {"created_utc": started.isoformat(), "experiment": EXPERIMENT, "split": "dev", "eval_mode": mode, "setting": SETTING_LABELS[mode],
            "preregistration": prereg, **shas, "stores": info, "qdrant": server, "code_fingerprint": fingerprint, "hardware": hardware_info(),
            "libraries": library_versions() | {"qdrant-client": metadata.version("qdrant-client")},
            "embedders": {arm: {"name": e.name, "revision": e.revision} for arm, e in embedders.items()}}


def run(args, *, builder: Callable = build_real) -> int:
    from config import cfg
    from rag.retriever import Retriever
    from utils.fingerprint import code_fingerprint

    prereg = prereg_checked()
    shas, questions, corpus = inputs()
    paragraphs = {p: paragraph_index(p, corpus[p]) for p in {q["paper_id"] for q in questions}}
    top_k, candidate_k = SETTINGS[args.mode]
    arms = [h7_arm(n) for n in ARMS]
    fingerprint, started = code_fingerprint(), datetime.now(timezone.utc)
    stores, embedders, server = builder()
    info = check_same_chunks(stores, embedders)
    queries = [query_for(q, args.mode, None) for q in questions]
    rows, query_vectors = [], {}
    for arm in arms:
        store, lexical = stores[arm.name]
        index: dict[str, list] = {}
        for c in store.get_all():
            index.setdefault(c.doc_id, []).append(c)
        fixed = FixedQueryEmbedder(embedders[arm.name], queries)  # a failure here stops the run: nothing is written
        query_vectors[arm.name] = fixed.digest()
        print(f"arm {arm.name} on {len(questions)} dev questions, mode={args.mode}, top_k={top_k}, candidate_k={candidate_k}")
        rows += evaluate_arm(arm, Retriever(store, fixed, lexical, cfg=cfg), index, questions, eval_mode=args.mode, warmup=WARMUP, seed=0,
                             top_k=top_k, candidate_k=candidate_k, paragraphs=paragraphs, deep_ks=tuple(k for k in DEEP_KS if k <= top_k))
    config = base_config(prereg, shas, args.mode, server, info, embedders, fingerprint, started) | {
        "arms": {a.name: asdict(a) for a in arms}, "top_k": top_k, "candidate_k": candidate_k, "seed": 0,
        "warmup_requests_discarded_per_arm": WARMUP, "scored_questions": len(questions),
        "scored_papers": len({q["paper_id"] for q in questions}),
        "relevance_rule": "same doc_id and section, character overlap >= 0.5 * min(len(span), len(chunk))",
        "latency_label": LATENCY_LABEL + "; query embedding is precomputed",
        "query_vectors_sha256": query_vectors, "cloudflare": cloudflare_stats(embedders["qwen3"])}
    run_dir = write_run(Path(args.out), config, rows, summarize(rows, arms, warmup=WARMUP, eval_mode=args.mode), started=started, split="dev",
                        eval_mode=args.mode)
    print(f"wrote {run_dir}")
    return 0


# ---- the latency probe -----------------------------------------------------------------------------------------------------

def measure(questions: list[dict], retrievers: dict, *, warmup: int = WARMUP, log: Callable[[str], None] = print) -> list[dict]:
    """One request at a time, paper mode, the arm that goes first alternating by question. Warm-up requests are not recorded."""
    top_k, candidate_k = SETTINGS["paper"]
    rows: list[dict] = []
    for i, q in enumerate(questions[:warmup] + questions):
        order = list(retrievers) if i % 2 == 0 else list(retrievers)[::-1]
        for arm in order:
            result = retrievers[arm].retrieve(q["question"], mode="hybrid", fusion="rrf", top_k=top_k, candidate_k=candidate_k, rrf_k=60,
                                              vector_weight=1.0, lexical_weight=0.7, doc_ids=[q["paper_id"]])
            if i < warmup:
                continue
            rows.append({"arm": arm, "question_id": q["id"], "paper_id": q["paper_id"], "lexical_only": result.lexical_only,
                         "latency_ms": dict(result.latency_ms), "n_retrieved": len(result.hits)})
        if (i + 1) % 25 == 0:
            log(f"  probe: {i + 1}/{len(questions) + warmup}")
    return rows


def probe_summary(rows: list[dict]) -> dict:
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]
        total = [OVER_LIMIT_MS if r["lexical_only"] else r["latency_ms"]["total"] for r in mine]
        embed = [r["latency_ms"]["embed"] for r in mine]
        out[arm] = {"requests": len(mine), "fell_back_to_keywords": sum(r["lexical_only"] for r in mine),
                    "embed_ms": {"p50": float(np.percentile(embed, 50)), "p95": float(np.percentile(embed, 95))},
                    "total_ms": {"p50": float(np.percentile(total, 50)), "p95": float(np.percentile(total, 95))}}
    return out


def latency(args, *, builder: Callable = build_real) -> int:
    from config import cfg
    from rag.retriever import Retriever
    from utils.fingerprint import code_fingerprint

    prereg = prereg_checked()
    shas, questions, _ = inputs()
    fingerprint, started = code_fingerprint(), datetime.now(timezone.utc)
    stores, embedders, server = builder()
    info = check_same_chunks(stores, embedders)
    retrievers = {arm: Retriever(stores[arm][0], embedders[arm], stores[arm][1], cfg=cfg) for arm in ARMS}  # live embedders, no cache
    embedders["minilm"].encode_query("warm up")  # the local model's load time is not a query
    rows = measure(questions, retrievers)
    summary = {"experiment": EXPERIMENT, "slo_ms": SLO_MS, "cells": probe_summary(rows)}
    config = base_config(prereg, shas, "paper", server, info, embedders, fingerprint, started) | {
        "probe": True, "requests_per_arm": len(questions), "warmup_requests": WARMUP, "cloudflare": cloudflare_stats(embedders["qwen3"]),
        "latency_label": "one request at a time from the machine in 'hardware' to Qdrant Cloud and Cloudflare; no query cache"}
    run_dir = write_run(Path(args.measurements), config, rows, summary, started=started, split="dev", eval_mode="h13_latency")
    print(f"wrote {run_dir}\n{json.dumps(summary['cells'], indent=2)}")
    return 0


# ---- the decision rule (pre-registration section 3) --------------------------------------------------------------------------

def costs(stats: list[dict]) -> dict:
    """Cloudflare error rate and cost per 1,000 queries over every query call of the given runs."""
    attempts = sum(s["query_attempts"] for s in stats)
    failures = sum(s["query_failures"] for s in stats)
    answered = attempts - failures
    tokens = sum(s["query_estimated_tokens"] for s in stats)
    per_query = tokens / answered if answered else None
    neurons = None if per_query is None else per_query * 1000 * NEURONS_PER_MILLION_TOKENS / 1e6
    return {"query_attempts": attempts, "query_failures": failures, "error_rate": failures / attempts if attempts else None,
            "estimated_tokens_per_query": per_query, "neurons_per_1000_queries": neurons,
            "usd_per_1000_queries": None if neurons is None else neurons / 1000 * USD_PER_1000_NEURONS}


def decide(rows: dict[str, list[dict]], probe: dict, cloudflare: list[dict]) -> dict:
    """``rows``: mode -> per-question rows of that run; ``probe``: ``probe_summary``."""
    from eval.compare import clustered_bootstrap, metric_by_question, paper_by_question

    primary = []
    for mode, metric in PRIMARY.items():
        interval = difference(rows[mode], "qwen3", "minilm", metric, 0.05)
        x, y = (metric_by_question(rows[mode], arm, metric) for arm in ("qwen3", "minilm"))
        papers, ids = paper_by_question(rows[mode]), sorted(x)
        interval["p_value"] = clustered_bootstrap([x[i] - y[i] for i in ids], [papers[i] for i in ids], RESAMPLES, SEED)["p_value"]
        primary.append(interval)
    for interval, flag in zip(primary, holm_significant([i["p_value"] for i in primary])):
        interval["holm_significant"] = flag
        interval["passes"] = bool(flag and interval["mean_diff"] > 0)
    p95 = probe["qwen3"]["total_ms"]["p95"]
    within = p95 <= SLO_MS
    adopt = within and all(i["passes"] for i in primary)
    return {"slo_ms": SLO_MS, "resamples": RESAMPLES, "seed": SEED, "primary": primary,
            "latency": {"probe": probe, "qwen3_total_p95_ms": p95, "within_slo": within},
            "adopt_qwen3": adopt, "decision": "adopt Qwen3" if adopt else "keep MiniLM", "cloudflare": costs(cloudflare),
            "secondary_descriptive": [difference(rows[mode], "qwen3", "minilm", metric, 0.05)
                                      for mode, metrics in SECONDARY.items() for metric in metrics]}


def check_runs(configs: dict[str, dict]) -> None:
    for mode in PRIMARY:
        c = configs[mode]
        if (c.get("experiment"), c.get("split"), c.get("eval_mode"), c.get("probe")) != (EXPERIMENT, "dev", mode, None):
            raise SystemExit(f"REFUSED: the {mode} run is not an H13 dev quality run of that mode")
    if configs["latency"].get("experiment") != EXPERIMENT or not configs["latency"].get("probe"):
        raise SystemExit("REFUSED: the latency folder is not an H13 probe")
    same = {"code fingerprint": lambda c: c["code_fingerprint"], "pre-registration": lambda c: c["preregistration"]["sha256_original_text"],
            "chunks": lambda c: c["stores"]["minilm"]["chunks_sha256"], "embedders": lambda c: c["embedders"], "golden set": lambda c: c["golden_set_sha256"]}
    for name, get in same.items():
        if len({json.dumps(get(c), sort_keys=True) for c in configs.values()}) != 1:
            raise SystemExit(f"REFUSED: the runs differ in their {name}")


def report(result: dict) -> str:
    lines = [f"H13 (DEV, pre-registered). Adopt Qwen3 only if qwen3 - minilm is positive and Holm-significant on nDCG@10 (paper) AND Recall@50 "
             f"(corpus), and its p95 total retrieval time is at most {result['slo_ms']:.0f} ms.", ""]
    for i in result["primary"]:
        lines.append(_line(i) + f"  p={i['p_value']:.4f} Holm {'yes' if i['holm_significant'] else 'no'}  -> {'PASS' if i['passes'] else 'FAIL'}")
    for arm, cell in result["latency"]["probe"].items():
        lines.append(f"{arm:7} embed p50 {cell['embed_ms']['p50']:.1f} p95 {cell['embed_ms']['p95']:.1f} ms | total p50 {cell['total_ms']['p50']:.1f} "
                     f"p95 {cell['total_ms']['p95']:.1f} ms | keyword fallbacks {cell['fell_back_to_keywords']}/{cell['requests']}")
    c = result["cloudflare"]
    lines += [f"latency limit: {'within' if result['latency']['within_slo'] else 'EXCEEDED'}",
              f"Cloudflare query calls: {c['query_failures']} of {c['query_attempts']} attempts failed; estimated "
              f"{c['usd_per_1000_queries']} USD per 1,000 queries", "", f"DECISION: {result['decision']}.", "", "[secondary, descriptive only]"]
    lines += [_line(i) for i in result["secondary_descriptive"]]
    return "\n".join(lines) + "\n"


def run_decide(args) -> int:
    from utils.fingerprint import code_fingerprint

    folders = {"paper": Path(args.paper), "corpus": Path(args.corpus), "latency": Path(args.latency)}
    configs = {m: json.loads((f / "config.json").read_text(encoding="utf-8")) for m, f in folders.items()}
    check_runs(configs)
    probe = probe_summary(load_rows(folders["latency"]))
    started = datetime.now(timezone.utc)
    result = {"created_utc": started.isoformat(), "experiment": EXPERIMENT, "split": "dev", "code_fingerprint": code_fingerprint(),
              "preregistration_sha256": configs["paper"]["preregistration"]["sha256_original_text"],
              "source_run": {m: f"{f.resolve().parent.parent.name}/{f.resolve().parent.name}/{f.resolve().name}" for m, f in folders.items()},
              **decide({m: load_rows(folders[m]) for m in PRIMARY}, probe, [c["cloudflare"] for c in configs.values()])}
    run_dir = Path(args.out) / f"{started.strftime('%Y%m%dT%H%M%SZ')}_{result['code_fingerprint'][:8]}_h13_decision"
    run_dir.mkdir(parents=True, exist_ok=False)
    text = report(result)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (run_dir / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {run_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", allow_abbrev=False)
    p.add_argument("--mode", choices=list(SETTINGS), required=True)
    p.add_argument("--out", default=str(ROOT / "runs" / "eval"))
    lat = sub.add_parser("latency", allow_abbrev=False)
    lat.add_argument("--measurements", default=str(ROOT / "runs" / "measurements"))
    d = sub.add_parser("decide", allow_abbrev=False)
    for name in ("paper", "corpus", "latency"):
        d.add_argument(f"--{name}", required=True)
    d.add_argument("--out", default=str(ROOT / "runs" / "analysis"))
    args = ap.parse_args(argv)
    return {"run": run, "latency": latency, "decide": run_decide}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
