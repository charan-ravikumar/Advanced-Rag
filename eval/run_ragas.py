"""RAGAS metrics for a baseline run (DEV/EXPLORATORY; the judge is NOT calibrated against human labels).

    # in the EVALUATION venv (ragas lives only there; build it from requirements-eval.lock):
    ~/.venvs/advrag_eval/bin/python eval/run_ragas.py --run runs/gen/<baseline run folder> --tag <name> [--limit 10]

For the arms with retrieved or oracle passages (B1, B1k10, B4):
* Faithfulness and AnswerRelevancy of every long answer that was given (not an abstention, not an invalid reply); citation markers removed,
  contexts = exactly the passages that were sent;
* ContextPrecision (with reference) and ContextRecall of the passages of every ANSWERABLE question, against one reference answer (the first
  extractive or abstractive one, else the first usable one).
The judge is ``generation.judge`` through batched Snowflake AI_COMPLETE; answer relevancy embeds locally with the pinned MiniLM. Every judge
reply is cached under ``--cache-root/<tag>/ragas``, so an interrupted run resumes. Only public Qasper text is sent."""

from __future__ import annotations

import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # first, before anything can import ragas
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.answer_metrics import strip_citation_markers  # noqa: E402
from eval.baseline_metrics import metric_interval, ratio_interval  # noqa: E402
from eval.disk_cache import DiskCache  # noqa: E402
from eval.gen_arms import usable_references  # noqa: E402
from eval.judge_core import JudgeSettings, JudgeStats  # noqa: E402
from eval.ragas_adapter import ANSWER_METRICS, CONTEXT_METRICS  # noqa: E402
from rag_core.tracing import cost_details  # noqa: E402

LABEL = "DEV/EXPLORATORY: RAGAS metrics of a baseline run, judged by an UNCALIBRATED LLM: the scores are the judge's opinion"
ARMS = ("B1", "B1k10", "B4")
PAIRS = (("B1k10", "B1"), ("B4", "B1"))
JUDGE_VERSION_PREFIX = "ragas"


def pick_reference(references: Sequence[dict]) -> str | None:
    usable = usable_references(references)
    preferred = [r for r in usable if r.get("type") in ("extractive", "abstractive")] or usable
    return str(preferred[0]["answer"]) if preferred else None


def build_items(rows: Sequence[dict], golden: dict[str, dict]) -> list[dict]:
    """One item per (long row) with the metrics that apply to it."""
    items = []
    for r in sorted(rows, key=lambda r: (r["arm"], r["question_id"])):
        if r["mode"] != "long" or r["baseline"] not in ARMS or not r.get("used_sources"):
            continue
        q = golden[r["question_id"]]
        reference = pick_reference(q.get("references") or []) if r["answerable"] else None
        answer = strip_citation_markers(r.get("answer")).strip()
        metrics = []
        if not r["abstained"] and not r["errors"] and answer:
            metrics += list(ANSWER_METRICS)
        if reference is not None:
            metrics += list(CONTEXT_METRICS)
        if metrics:
            items.append({"question_id": r["question_id"], "paper_id": r["paper_id"], "baseline": r["baseline"], "answerable": r["answerable"],
                          "question": r["question"], "answer": answer, "reference": reference, "contexts": [s["text"] for s in r["used_sources"]],
                          "metrics": metrics})
    return items


def summarize(rows: Sequence[dict]) -> dict:
    arms = {}
    for arm in ARMS:
        v = [r for r in rows if r["baseline"] == arm]
        arms[arm] = {m: metric_interval(v, m) for m in ANSWER_METRICS + CONTEXT_METRICS} | {
            f"{m} (answerable only)": metric_interval([r for r in v if r["answerable"]], m) for m in ANSWER_METRICS}
    index = {(r["baseline"], r["question_id"]): r for r in rows}
    paired = {}
    for first, second in PAIRS:
        for m in ANSWER_METRICS + CONTEXT_METRICS:
            both = [(index[(first, q)], r) for (b, q), r in index.items() if b == second and (first, q) in index
                    and index[(first, q)]["metrics"].get(m) is not None and r["metrics"].get(m) is not None]
            if both:
                paired[f"{first} - {second} | {m}"] = ratio_interval([(x["metrics"][m] - y["metrics"][m], 1.0) for x, y in both], [x["paper_id"] for x, _ in both])
    return {"arms": arms, "paired_differences": paired}


def run(items: Sequence[dict], scorer, log: Callable[[str], None] = print) -> tuple[list[dict], list[dict]]:
    scores, errors = scorer.score_all(items, log=log)
    rows = [{"question_id": i["question_id"], "paper_id": i["paper_id"], "baseline": i["baseline"], "arm": f"{i['baseline']}_long", "mode": "long",
             "answerable": i["answerable"], "n_contexts": len(i["contexts"]), "metrics": s} for i, s in zip(items, scores, strict=True)]
    return rows, [{"question_id": items[e["item"]]["question_id"], "baseline": items[e["item"]]["baseline"], "metric": e["metric"], "error": e["error"]}
                  for e in errors]


def claims_rows(folder_name: str, config: dict, summary: dict) -> list[str]:
    """One claims-log row per (arm, metric) of a complete RAGAS run."""
    out = []
    scope = ("DEV/EXPLORATORY (not a published result): RAGAS " + str(config["ragas_version"]) + " on the baseline run runs/gen/" + config["source_run"]["folder"]
             + "; judge UNCALIBRATED; 95% paper-clustered bootstrap.")
    for arm, metrics in summary["arms"].items():
        for name in ANSWER_METRICS + CONTEXT_METRICS:
            v = metrics.get(name) or {}
            if v.get("value") is None:
                continue
            interval = "" if v["ci_low"] is None else f" [95% CI {v['ci_low']:.3f}, {v['ci_high']:.3f}]"
            metric = f"DEV/EXPLORATORY {arm} RAGAS {name}; generator {config['source_run']['generator']['model']}, judge {config['judge']['model']} (uncalibrated)"
            out.append(f"| {metric} | {v['value']:.3f}{interval}, n={v['n']}, {v['n_papers']} papers | `runs/gen/{folder_name}` | `{config['code_fingerprint']}` | {scope} |")
    return out


def append_claims(folder: Path, claims_log: Path = ROOT / "docs" / "CLAIMS_LOG.md") -> int:
    from eval.run_baseline_eval import load_run

    config, _, summary = load_run(folder)
    if config.get("pilot") or not config.get("complete"):
        raise SystemExit("REFUSED: claims are logged only from a complete, non-pilot run")
    text = claims_log.read_bytes().decode("utf-8")
    if Path(folder).name in text:
        raise SystemExit("REFUSED: this run already has rows in the claims log")
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = claims_rows(Path(folder).name, config, summary)
    claims_log.write_bytes((text.rstrip("\r\n") + newline + newline.join(lines) + newline).encode("utf-8"))
    return len(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--claims", metavar="RAGAS_RUN", help="append claims-log rows from a complete RAGAS run folder (any environment)")
    ap.add_argument("--run", help="a baseline run folder")
    ap.add_argument("--tag", help="names the judge cache and the query tag")
    ap.add_argument("--limit", type=int, help="a pilot: the first LIMIT questions per arm (never logged as a claim)")
    ap.add_argument("--out", default=str(ROOT / "runs" / "gen"))
    ap.add_argument("--cache-root", default=str(Path.home() / ".local" / "share" / "advrag" / "eval_cache"))
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args(argv)
    if args.claims:
        print(f"appended {append_claims(Path(args.claims))} rows to docs/CLAIMS_LOG.md")
        return 0
    if not args.run or not args.tag:
        ap.error("--run and --tag are required")

    import logging

    from config import cfg
    from eval.ragas_adapter import RagasScorer, make_minilm_embedding, package_version
    from eval.run_baseline_eval import load_run
    from eval.run_log import RunLog
    from eval.run_retrieval_eval import (
        hardware_info,
        preregistration_info,
        verify_checksums,
        write_run,
    )
    from eval.snowflake_judge import build_snowflake_raw
    from rag.embedders import SentenceTransformerEmbedder
    from rag_core.config import RagConfig
    from rag_core.env import load_env, present
    from rag_core.gateway import snowflake_base_url
    from rag_core.snowflake_sql import MicroBatcher, SqlApi
    from utils.fingerprint import code_fingerprint

    logging.getLogger("httpx").setLevel(logging.WARNING)
    prereg = preregistration_info(ROOT / "eval" / "PREREGISTRATION_gen.md", ROOT / "eval" / "PREREGISTRATION_gen.sha256")
    source_config, source_rows, _ = load_run(Path(args.run))
    golden_path = ROOT / "eval" / "datasets" / "qasper_dev" / "golden_set_v2.json"
    golden = {q["id"]: q for q in json.loads(golden_path.read_text(encoding="utf-8"))["questions"]}
    items = build_items(source_rows, golden)
    if args.limit:
        keep = set()
        for arm in ARMS:
            keep |= {(arm, q) for q in sorted({i["question_id"] for i in items if i["baseline"] == arm})[: args.limit]}
        items = [i for i in items if (i["baseline"], i["question_id"]) in keep]
    load_env()
    if not all(present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT").values()):
        raise SystemExit("REFUSED: SNOWFLAKE_ACCOUNT_URL and SNOWFLAKE_PAT are needed; nothing was sent anywhere.")
    rag_cfg = RagConfig.from_config(cfg)
    settings = JudgeSettings.from_config(rag_cfg.judge)
    run_log = RunLog(query_tag=f"advrag-eval/{args.tag}-ragas")
    api = SqlApi(snowflake_base_url(os.environ["SNOWFLAKE_ACCOUNT_URL"]), os.environ["SNOWFLAKE_PAT"], query_tag=run_log.query_tag)
    batcher = MicroBatcher(api, max_batch=args.batch_size, warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"), on_statement=run_log.statement)
    cache = DiskCache(Path(args.cache_root) / args.tag / "ragas")
    stats = JudgeStats()
    version = f"{JUDGE_VERSION_PREFIX}-{package_version('ragas')}"
    embedder = SentenceTransformerEmbedder.from_config(cfg)
    scorer = RagasScorer(build_snowflake_raw(settings, batcher=batcher), cache, settings, stats, make_minilm_embedding(embedder), version=version,
                         concurrency=2 * args.batch_size)
    started, fingerprint = datetime.now(timezone.utc), code_fingerprint()
    print(f"{LABEL}\n{len(items)} items, {sum(len(i['metrics']) for i in items)} scores")
    try:
        rows, errors = run(items, scorer)
    finally:
        batcher.close()
    usage = stats.as_dict()
    totals = {k: sum(v[k] for name, v in usage.items() if not name.startswith("_")) for k in ("calls", "cache_hits", "prompt_tokens", "output_tokens")}
    cost = cost_details(rag_cfg.prices, settings.model, totals["prompt_tokens"], totals["output_tokens"])
    summary = {"label": LABEL, **summarize(rows), "n_items": len(rows), "errors": errors, "judge_usage": usage,
               "cost_usd": {"judge": None if cost is None else cost["input"] + cost["output"],
                            "note": "new judge calls of this session only, from reported tokens; warehouse compute not included"},
               "interval": "95% paper-clustered bootstrap, 5,000 resamples, seed 0"}
    config = {"created_utc": started.isoformat(), "label": LABEL, "kind": "ragas_scoring", "pilot": bool(args.limit), "complete": not args.limit and not errors,
              "preregistration": prereg | {"path": "eval/PREREGISTRATION_gen.md"},
              "source_run": {"folder": Path(args.run).name, "per_question_sha256": hashlib.sha256((Path(args.run) / "per_question.jsonl").read_bytes()).hexdigest(),
                             "generator": source_config.get("generator"), "code_fingerprint": source_config.get("code_fingerprint")},
              "judge": {**settings.as_dict(), "provider": rag_cfg.judge["provider"], "calibration": "NOT calibrated against human labels", "strictness": 1},
              "ragas_version": package_version("ragas"), "metrics": list(ANSWER_METRICS + CONTEXT_METRICS),
              "reference_rule": "first extractive or abstractive reference, else the first usable one",
              "embeddings": "local all-MiniLM-L6-v2 at its pinned revision (answer relevancy)", "query_tag": run_log.query_tag, "batch_size": args.batch_size,
              "code_fingerprint": fingerprint, "hardware": hardware_info()}
    if code_fingerprint() != fingerprint:
        raise SystemExit("REFUSED: .py or .yaml files changed during the run; nothing was written (the cache is kept).")
    folder = write_run(Path(args.out), config, rows, summary, started=started, split="dev", eval_mode="ragas_pilot" if args.limit else "ragas")
    run_log.write(folder, [], summary)
    print(f"wrote {folder}  (checksums ok: {verify_checksums(folder)}); items {len(rows)}; metric errors {len(errors)}; judge cost USD {summary['cost_usd']['judge']}")
    return 0 if not errors else 3


if __name__ == "__main__":
    sys.exit(main())
