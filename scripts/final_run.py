"""The runs of the single final evaluation (eval/PREREGISTRATION_final.md section 7 and Deviation (e)). Needs ``python -m eval.final_test prepare`` first.

    python -m scripts.final_run queries --vectors                 # query vectors of every test question: Cortex (Arctic, with the prefix) and local MiniLM
    python -m scripts.final_run queries --transform-pilot 10      # 10 HyDE passages: tokens and projected cost
    python -m scripts.final_run queries --transforms              # HyDE (frozen arm R4) for every test question, then the vectors of the passages
    python -m scripts.final_run retrieval                         # R0 on test416_minilm_raw and R4 on test416_frozen: nDCG@10, Evidence-F1
    python -m scripts.final_run generation --limit 10             # a pilot: shows the cost (private folder only)
    python -m scripts.final_run generation                        # frozen RAG (B1 = R4 retrieval, 5 passages) and B5 (whole paper), short and long, judged
    python -m scripts.final_run generation --claims RUN           # append the claims-log rows (labelled TEST)

Everything is a thin driver over the dev machinery (``eval.run_retrieval_eval``, ``eval.run_baseline_eval``): the same retriever, arms, metrics, generator,
prompts, judge and caches; only the questions, the papers, the references and the two collections differ. Caches make every step resumable: a stop by the
Cortex daily limit is continued by running the same command again (the test set is never opened a second time).

PRIVACY: the repository is public, so test text never goes into ``runs/``. The full run folders (answers, quotes, questions, HyDE passages) are written to
the private folder; ``runs/final/`` receives the same folder with every text field removed (metrics, ids, counts, costs, hashes)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.final_test import PREREG, PRIVATE_DIR, load_private  # noqa: E402

PUBLIC_OUT = ROOT / "runs" / "final"
PRIVATE_OUT = PRIVATE_DIR / "runs"
CACHE_TAG = "final-test"
LABEL = "TEST (official Qasper test set, opened once; eval/PREREGISTRATION_final.md section 7)"
COLLECTIONS = {"R0": "test416_minilm_raw", "R4": "test416_frozen"}
TEXT_KEYS = frozenset({"question", "answer", "short_answer", "claims", "used_sources", "transformed_query"})


def final_arms():
    """The two frozen retrieval arms of eval/final_freeze.json on the test collections (Deviation (e): only the collection names differ)."""
    from eval.run_retrieval_eval import ARMS

    return {name: replace(ARMS[name], backend=COLLECTIONS[name]) for name in COLLECTIONS}


def component(target: str, minilm, cfg) -> dict:
    """A Retriever over one test collection, like ``eval.run_retrieval_eval._dev281_component`` (cached query vectors only; no model call at query time)."""
    from db.qdrant import QdrantLexicalIndex, QdrantStore, build_qdrant_client
    from eval.run_retrieval_eval import DB_WORKERS
    from rag.concurrency import RetrievalExecutors
    from rag.query_vectors import DEFAULT_CACHE, CachedEmbedder, QueryVectorCache
    from rag.retriever import Retriever
    from rag.snowflake_embedder import SnowflakeEmbedder
    from rag_core.env import load_env

    load_env()
    q = cfg.store.qdrant
    cache = QueryVectorCache(DEFAULT_CACHE)
    if target == "test416_minilm_raw":
        embedder = CachedEmbedder(minilm, cache, offline=True)
    else:
        embedder = CachedEmbedder(SnowflakeEmbedder(None, query_prefix=q.query_prefix), cache, offline=True, prefix=q.query_prefix)
    store = QdrantStore(build_qdrant_client(timeout=q.timeout_s), target, ef_search=q.hnsw_ef_search)
    lex = QdrantLexicalIndex(store)
    index: dict[str, list] = {}
    for c in store.get_all():
        index.setdefault(c.doc_id, []).append(c)
    retriever = Retriever(store, embedder, lex, cfg=cfg, executors=RetrievalExecutors(embed_workers=1, db_workers=DB_WORKERS))
    return {"retriever": retriever, "chunk_index": index,
            "info": {"vector_collection": target, "vector_count": store.count(), "lexical_count": lex.count(), "ingest_signature": store.get_signature(),
                     "vector_embedder": embedder.name, "vector_embedder_revision": embedder.revision, "embed_model_stamp": store.get_embed_model(),
                     "query_prefix": getattr(embedder, "prefix", ""), "db_workers": DB_WORKERS}}


def public_rows(rows: list[dict]) -> list[dict]:
    """The rows of a run without any text that comes from the test set (questions, answers, quotes, passages, HyDE text, judge reasons)."""
    out = []
    for r in rows:
        keep = {k: v for k, v in r.items() if k not in TEXT_KEYS}
        if isinstance(keep.get("judge"), dict):  # a verdict, never the judge's words about a claim
            j = keep["judge"]
            keep["judge"] = {k: v for k, v in j.items() if k in ("verdict", "prompt_tokens", "output_tokens", "cost_usd")} | (
                {"claims_judged": len(j["claims"])} if "claims" in j else {})
        if "transformed_query" in r:
            keep["transformed_query"] = {"sha256": hashlib.sha256(r["transformed_query"]["text"].encode()).hexdigest(), "role": r["transformed_query"]["role"],
                                         "failed": r["transformed_query"]["failed"]}
        out.append(keep)
    return out


def write_both(config: dict, rows: list[dict], summary: dict, *, started: datetime, kind: str) -> tuple[Path, Path]:
    from eval.run_retrieval_eval import verify_checksums, write_run

    private = write_run(PRIVATE_OUT, config, rows, summary, started=started, split="test", eval_mode=kind)
    public = write_run(PUBLIC_OUT, config, public_rows(rows), summary, started=started, split="test", eval_mode=kind)
    assert verify_checksums(private) and verify_checksums(public)
    return private, public


# ---- queries ---------------------------------------------------------------------------------------------------------------------

def cmd_queries(args) -> int:
    from scripts import precompute_queries as pq

    data = load_private()
    questions, corpus = data["golden"]["questions"], data["corpus"]
    report: dict = {"questions": len(questions)}
    if args.vectors:
        report["vectors"] = pq.vectors(questions)
    if args.transform_pilot:
        report["transform_pilot"] = pq.transforms(questions, corpus, limit=args.transform_pilot, threads=1)
    if args.transforms:
        report["transforms"] = pq.transforms(questions, corpus, limit=None, threads=args.threads)
    print(json.dumps(report, indent=2))
    return 0


# ---- retrieval -------------------------------------------------------------------------------------------------------------------

def cmd_retrieval(args) -> int:
    from config import cfg
    from eval.gold_spans import paragraph_index
    from eval.run_retrieval_eval import (
        CANDIDATE_K,
        SETTING_LABELS,
        TOP_K,
        evaluate_arm,
        hardware_info,
        library_versions,
        summarize,
    )
    from rag.embedders import SentenceTransformerEmbedder
    from rag.query_transform import DEFAULT_CACHE as TRANSFORM_CACHE
    from rag.query_transform import QueryTransformer, TransformCache
    from utils.fingerprint import code_fingerprint

    data = load_private()
    golden, corpus = data["golden"], data["corpus"]
    questions = [q for q in golden["questions"] if q["answerable"]]
    paragraphs = {pid: paragraph_index(pid, corpus[pid]) for pid in {q["paper_id"] for q in questions}}
    paper_info = {pid: {"title": corpus[pid].get("title", ""), "abstract": corpus[pid].get("abstract", "")} for pid in paragraphs}
    transformer = QueryTransformer(None, TransformCache(args.transform_cache or TRANSFORM_CACHE), offline=True)
    arms = final_arms()
    minilm = SentenceTransformerEmbedder.from_config(cfg)
    started, fingerprint = datetime.now(timezone.utc), code_fingerprint()
    rows: list[dict] = []
    components = {}
    for name, arm in arms.items():
        components[name] = component(arm.backend, minilm, cfg)
        print(f"arm {name} on {len(questions)} test questions (paper mode), collection {arm.backend}")
        rows += evaluate_arm(arm, components[name]["retriever"], components[name]["chunk_index"], questions, eval_mode="paper", warmup=args.warmup, seed=0,
                             top_k=TOP_K, candidate_k=CANDIDATE_K, paragraphs=paragraphs, official=(data["references"], data["references_text_only"]),
                             transformer=transformer, paper_info=paper_info)
    summary = summarize(rows, list(arms.values()), warmup=args.warmup, eval_mode="paper")
    config = {"created_utc": started.isoformat(), "label": LABEL, "split": "official_test", "eval_mode": "paper", "setting": SETTING_LABELS["paper"],
              "preregistration": {"path": PREREG.relative_to(ROOT).as_posix(), "sha256_normalised": hashlib.sha256(PREREG.read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
              "arms": {n: a.__dict__ for n, a in arms.items()}, "top_k": TOP_K, "candidate_k": CANDIDATE_K, "rerank": False, "seed": 0,
              "warmup_requests_discarded_per_arm": args.warmup, "scored_questions": len(questions), "scored_papers": len(paragraphs),
              "unanswerable_questions_not_scored": sum(q["unanswerable"] for q in golden["questions"]), "inputs": data["info"],
              "stores": {n: c["info"] for n, c in components.items()}, "code_fingerprint": fingerprint, "hardware": hardware_info(), "libraries": library_versions()}
    private, public = write_both(config, rows, summary, started=started, kind="paper")
    print(f"wrote {private}\nwrote {public}")
    for name, a in summary["arms"].items():
        print(name, {k: round(v, 4) for k, v in a["means"].items() if k in ("nDCG@10", "OfficialEvidenceF1@10", "EvidenceRecall@10", "HitRate@5")}, "questions", a["n_questions"])
    return 0


# ---- generation ------------------------------------------------------------------------------------------------------------------

def cmd_generation(args) -> int:
    if args.claims:
        raise SystemExit("--claims: use `python -m eval.final_report claims RUN` (after the report has been reviewed)")

    from config import cfg as project_cfg
    from eval import run_baseline_eval as rb
    from eval.disk_cache import DiskCache
    from eval.gold_spans import paragraph_index
    from eval.judge_core import CachingJudge, JudgeSettings, JudgeStats
    from eval.official_metrics import annotate_generation_rows
    from eval.run_log import RunLog
    from eval.run_retrieval_eval import _retrieve, hardware_info
    from eval.snowflake_judge import build_snowflake_raw
    from rag.embedders import SentenceTransformerEmbedder
    from rag.query_transform import DEFAULT_CACHE as TRANSFORM_CACHE
    from rag.query_transform import QueryTransformer, TransformCache
    from rag_core.config import RagConfig
    from rag_core.env import load_env, present
    from rag_core.gateway import build_gateway, snowflake_base_url
    from rag_core.prompt_store import LocalPromptStore, describe_prompts
    from rag_core.service import index_version_for
    from rag_core.snowflake_sql import MicroBatcher, SqlApi
    from utils.fingerprint import code_fingerprint

    data = load_private()
    golden, papers = data["golden"], data["corpus"]
    frozen = json.loads((ROOT / "eval" / "final_freeze.json").read_text(encoding="utf-8"))
    frozen_k, frozen_cand = frozen["frozen_configuration"]["top_k"], frozen["frozen_configuration"]["candidate_k"]
    arm = final_arms()["R4"]
    baselines = {b: rb.BASELINES[b] for b in args.baselines.split(",")}
    questions = select_test_questions(golden["questions"], args.limit)
    if args.sample:
        questions = rb.sample_questions(questions, args.sample)
    disputed = {q["id"] for q in questions if q["answerability"] == "disputed"}

    logging_off()
    load_env()
    if not all(present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT").values()):
        raise SystemExit("REFUSED: SNOWFLAKE_ACCOUNT_URL and SNOWFLAKE_PAT are needed; nothing was sent anywhere.")
    comp = component(arm.backend, SentenceTransformerEmbedder.from_config(project_cfg), project_cfg)
    retriever = comp["retriever"]
    rag_cfg = RagConfig.from_config(project_cfg)
    rag_cfg.max_attempts, rag_cfg.timeout_s = 4, 120.0
    gateway = build_gateway(rag_cfg)
    gateway.deadline_s = 600.0
    for breaker in gateway.breakers.values():
        breaker.threshold = 25
    paragraphs: dict = {}

    def paragraphs_for(pid: str):
        if pid not in paragraphs:
            paragraphs[pid] = paragraph_index(pid, papers[pid])
        return paragraphs[pid]

    transformer = QueryTransformer(None, TransformCache(args.transform_cache or TRANSFORM_CACHE), offline=True)

    def retrieve(q: dict):  # the frozen configuration, exactly as eval/run_baseline_eval.py --freeze does for dev
        paper = papers[q["paper_id"]]
        extra = transformer.extra_queries(arm.transform, q["question"], paper.get("title", ""), paper.get("abstract", ""))
        return _retrieve(retriever, arm, q["question"], [q["paper_id"]], frozen_k, frozen_cand, None, extra).hits

    def whole_paper(q: dict):
        from eval.gen_arms import whole_paper_context

        paper = papers[q["paper_id"]]
        return whole_paper_context(q["paper_id"], paper.get("title", ""), paper.get("abstract", ""), paragraphs_for(q["paper_id"]))

    def oracle(q: dict):
        return []

    cache_dir = Path(args.cache_root) / CACHE_TAG
    prompts = LocalPromptStore()
    generator = rb.Generator(gateway, rag_cfg, DiskCache(cache_dir / "generations"), prompts, index_version_for(retriever.store))
    run_log = RunLog(query_tag=f"advrag-eval/{CACHE_TAG}")
    provider = gateway.providers[0]
    if provider.name != "snowflake_sql":
        raise SystemExit("REFUSED: the final run needs the snowflake_sql provider.")
    api = SqlApi(snowflake_base_url(os.environ["SNOWFLAKE_ACCOUNT_URL"]), os.environ["SNOWFLAKE_PAT"], query_tag=run_log.query_tag)
    batcher = MicroBatcher(api, max_batch=args.batch_size, warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"), on_statement=run_log.statement)
    provider.batcher = batcher
    gateway.timeout_s = 360.0
    judge_settings = JudgeSettings.from_config(rag_cfg.judge)
    raw, stats, judge_cache = build_snowflake_raw(judge_settings, batcher=batcher), JudgeStats(), DiskCache(cache_dir / "judge")
    judges = {m: CachingJudge(raw, judge_cache, judge_settings, m, rb.JUDGE_VERSION, stats) for m in ("correctness", "support")}
    started, fingerprint = datetime.now(timezone.utc), code_fingerprint()
    print(LABEL)
    try:
        session = rb.evaluate(questions, retrieve, oracle, generator, judges, rag_cfg.prices, workers=args.workers or 2 * args.batch_size, baselines=baselines,
                              whole_paper=whole_paper)
    finally:
        batcher.close()
    rows = session["rows"]
    for r in rows:
        r["disputed"] = r["question_id"] in disputed
    annotate_generation_rows(rows, data["references"], data["references_text_only"], paragraphs_for)
    scored = [r for r in rows if not r["disputed"]]  # judged and abstention metrics exclude the questions the annotators disagree on (section 5)
    summary = rb.summarize({**session, "rows": scored}, baselines)
    summary["official_all_questions"] = rb.summarize({**session, "rows": rows}, baselines)["cells"]
    complete = not args.limit and not args.sample and len(rows) == session["expected"] and not session["judge_failures"]
    if code_fingerprint() != fingerprint:
        raise SystemExit("REFUSED: .py or .yaml files changed during the run; nothing was written (the caches are kept).")
    config = {"created_utc": started.isoformat(), "label": LABEL, "split": "official_test", "pilot": bool(args.limit), "sample": args.sample, "complete": complete,
              "cache_tag": CACHE_TAG, "preregistration": {"path": PREREG.relative_to(ROOT).as_posix(),
                                                         "sha256_normalised": hashlib.sha256(PREREG.read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
              "frozen_retrieval": {"file": "eval/final_freeze.json", "arm": "R4", "collection": arm.backend, "top_k_used_by_B1": rag_cfg.top_k,
                                   "retrieved_top_k": frozen_k, "candidate_k": frozen_cand},
              "questions": {"n": len(questions), "answerable": sum(q["answerable"] for q in questions), "unanswerable": sum(q["unanswerable"] for q in questions),
                            "disputed": len(disputed), "papers": len({q["paper_id"] for q in questions})},
              "baselines": {b: list(m) for b, m in baselines.items()},
              "generator": {"provider": gateway.primary_name, "model": gateway.primary_model, "temperature": rag_cfg.temperature,
                            "max_output_tokens": {"short": rag_cfg.short_max_output_tokens, "long": rag_cfg.max_output_tokens}, "max_attempts": rag_cfg.max_attempts},
              "judge": {**judge_settings.as_dict(), "version": rb.JUDGE_VERSION, "calibration": "NOT calibrated; see the PPI section of the report"},
              "retrieval": rag_cfg.retrieval_settings(False), "prompts": describe_prompts(prompts), "claims_schema_version": rb.CLAIMS_SCHEMA_VERSION,
              "prices_usd_per_million": rag_cfg.prices, "store": comp["info"], "inputs": data["info"], "code_fingerprint": fingerprint, "hardware": hardware_info()}
    private, public = write_both(config, rows, summary, started=started, kind="generation_pilot" if args.limit else "generation")
    run_log.write(private, rows, summary, traced=None)
    print(f"wrote {private}\nwrote {public}")
    print(f"rows {summary['n_rows']}/{summary['n_expected']}; generation failures {len(session['generation_failures'])}; judge failures {len(session['judge_failures'])}; "
          f"cost USD generator {summary['cost_usd']['generator']:.2f} judge {summary['cost_usd']['judge']:.2f}")
    return 0 if len(rows) == session["expected"] and not session["judge_failures"] else rb.EXIT_INCOMPLETE


def select_test_questions(golden: list[dict], limit: int | None = None) -> list[dict]:
    """Every test question: the answerable ones with a usable reference, the unanswerable ones, and the disputed ones (kept for the official metrics only)."""
    from eval.gen_arms import usable_references

    kept = [q for q in golden if (q["answerable"] and usable_references(q.get("references") or [])) or q["unanswerable"] or q["answerability"] == "disputed"]
    kept.sort(key=lambda q: q["id"])
    if limit:
        un = [q for q in kept if not q["answerable"]]
        n_un = min(max(1, limit // 5), len(un))
        return [q for q in kept if q["answerable"]][: limit - n_un] + un[:n_un]
    return kept


def logging_off() -> None:
    import logging

    logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs contain the account identifier


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    q = sub.add_parser("queries")
    q.add_argument("--vectors", action="store_true")
    q.add_argument("--transform-pilot", type=int, metavar="N")
    q.add_argument("--transforms", action="store_true")
    q.add_argument("--threads", type=int, default=2)
    r = sub.add_parser("retrieval")
    r.add_argument("--warmup", type=int, default=5)
    r.add_argument("--transform-cache", default=None)
    g = sub.add_parser("generation")
    g.add_argument("--baselines", default="B1,B5")
    g.add_argument("--limit", type=int)
    g.add_argument("--sample", type=int)
    g.add_argument("--batch-size", type=int, default=48)
    g.add_argument("--workers", type=int, default=None)
    g.add_argument("--cache-root", default=str(Path.home() / ".local" / "share" / "advrag" / "eval_cache"))
    g.add_argument("--transform-cache", default=None)
    g.add_argument("--claims", default=None)
    args = ap.parse_args(argv)
    return {"queries": cmd_queries, "retrieval": cmd_retrieval, "generation": cmd_generation}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
