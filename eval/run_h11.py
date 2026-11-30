"""H11-lite (``eval/PREREGISTRATION_h11.md``): the cheaper generator on the same dev questions and passages as the saved Sonnet run. DEV/EXPLORATORY.

    export CHROMA_LOCAL_PATH="$HOME/.local/share/advrag/chroma_v2"
    python eval/run_h11.py run --tag h11-pilot --limit 10        # pilot: shows the cost
    python eval/run_h11.py run --tag h11-haiku-r1                # repeat h1 (rerun the same command to resume)
    python eval/run_h11.py run --tag h11-haiku-r2                # repeat h2
    python eval/run_h11.py latency --tag h11-latency             # both models, one request at a time
    python eval/h11_decision.py --haiku RUN1 RUN2 --latency RUN  # the decision rule

Only the ``B1`` arm (the served retrieval) of ``eval/run_baseline_eval.py`` is run. The Sonnet answers are never regenerated for quality: they are
read from the saved run. Before any call, the settings and every question's context hash are checked against that run. Dev questions only. Only
public Qasper questions and paper text are sent."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import run_baseline_eval as base  # noqa: E402
from eval.baseline_metrics import OPERATIONAL, _percentiles  # noqa: E402
from eval.gen_arms import context_hash  # noqa: E402

LABEL = "DEV/EXPLORATORY: H11-lite (cheaper generator against the saved Sonnet baseline), uncalibrated LLM judge; not a published result"
SONNET, CHEAP = "claude-sonnet-5-5", "claude-haiku-5-5"
SONNET_RUN = ROOT / "runs" / "gen" / "20261130T104752Z_d8f7c24a_dev_baseline"
PREREG_FILE = ROOT / "eval" / "PREREGISTRATION_h11.md"
PREREG_HASH_FILE = ROOT / "eval" / "PREREGISTRATION_h11.sha256"
PRICES_FILE = ROOT / "eval" / "h11_prices.json"
ARMS = {"B1": ("short", "long")}
LATENCY_QUESTIONS = 50


def dev_questions(golden: Sequence[dict], split: dict, limit: int | None = None) -> list[dict]:
    """The baseline's questions cut to the dev split (no question of the test split, answerable or not). ``limit``: a pilot, one in five
    unanswerable."""
    dev = set(split["dev"])
    chosen = [q for q in base.select_questions(golden, split) if q["id"] in dev]
    if not limit:
        return chosen
    answerable, unanswerable = [q for q in chosen if q["answerable"]], [q for q in chosen if not q["answerable"]]
    n_unanswerable = min(max(1, limit // 5), len(unanswerable))
    return answerable[: limit - n_unanswerable] + unanswerable[:n_unanswerable]


def expected_settings(rag_cfg, prompts: dict, store: dict, golden_sha: str) -> dict:
    """What must be identical to the Sonnet run (keys are paths in its ``config.json``)."""
    return {
        "generator.provider": "snowflake_sql",
        "generator.temperature": rag_cfg.temperature,
        "generator.max_output_tokens": {"short": rag_cfg.short_max_output_tokens, "long": rag_cfg.max_output_tokens},
        "retrieval": rag_cfg.retrieval_settings(False),
        "claims_schema_version": base.CLAIMS_SCHEMA_VERSION,
        "prompts": {name: p["sha256"] for name, p in prompts.items()},
        "judge.model": rag_cfg.judge["model"],
        "judge.temperature": rag_cfg.judge["temperature"],
        "judge.max_output_tokens": rag_cfg.judge["max_output_tokens"],
        "judge.version": base.JUDGE_VERSION,
        "judge.prompts_sha256": {"correctness": hashlib.sha256(base.CORRECTNESS_PROMPT.encode()).hexdigest(),
                                 "support": hashlib.sha256(base.SUPPORT_PROMPT.encode()).hexdigest()},
        "store.ingest_signature": store["ingest_signature"],
        "store.vector_count": store["vector_count"],
        "golden_set_sha256": golden_sha,
    }


def settings_mismatches(expected: dict, saved: dict) -> list[str]:
    out = []
    for path, wanted in expected.items():
        value = saved
        for key in path.split("."):
            value = value[key]
        if path == "prompts":
            value = {name: p["sha256"] for name, p in value.items()}
        if value != wanted:
            out.append(path)
    return out


def context_mismatches(questions: Sequence[dict], hits: dict[str, list], saved_rows: Sequence[dict], top_k: int) -> list[str]:
    """Questions whose ``B1`` passages differ from those of the saved run (or that the run does not hold)."""
    saved = {(r["question_id"], r["mode"]): r["context_hash"] for r in saved_rows if r["baseline"] == "B1"}
    return [q["id"] for q in questions
            if any(saved.get((q["id"], mode)) != context_hash(hits[q["id"]][:top_k]) for mode in ARMS["B1"])]


def load_prices(path: Path = PRICES_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Setup:
    """The real components. Nothing is contacted until a call is made."""

    def __init__(self):
        from config import cfg as project_cfg
        from eval.heldout import refuse_heldout_inputs
        from eval.run_retrieval_eval import build_real_components, preregistration_info
        from rag_core.config import RagConfig
        from rag_core.env import load_env, present
        from rag_core.prompt_store import LocalPromptStore, describe_prompts
        from rag_core.service import index_version_for

        self.prereg = preregistration_info(PREREG_FILE, PREREG_HASH_FILE)
        if not self.prereg or not self.prereg["recorded_sha256"]:
            raise SystemExit("REFUSED: the H11 pre-registration or its recorded sha256 is missing.")
        paths = [base.DATASET_DIR / n for n in ("golden_set_v2.json", "split.json", "corpus.json")]
        refuse_heldout_inputs(paths)
        self.golden = json.loads(paths[0].read_text(encoding="utf-8"))["questions"]
        self.split = json.loads(paths[1].read_text(encoding="utf-8"))
        self.golden_sha, self.split_sha = hashlib.sha256(paths[0].read_bytes()).hexdigest(), hashlib.sha256(paths[1].read_bytes()).hexdigest()
        if self.split["golden_set_sha256"] != self.golden_sha:
            raise SystemExit("REFUSED: split.json was made for a different golden set (sha256 mismatch).")
        logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs contain the account identifier
        load_env()
        if not all(present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT").values()):
            raise SystemExit("REFUSED: SNOWFLAKE_ACCOUNT_URL and SNOWFLAKE_PAT are needed; nothing was sent anywhere.")
        if not os.environ.get("CHROMA_LOCAL_PATH"):
            raise SystemExit("REFUSED: set CHROMA_LOCAL_PATH to the chroma_v2 store.")
        components, self.embedder = build_real_components({"recursive"}, backend="chroma")  # the store the Sonnet run searched
        self.retriever = components["recursive"]["retriever"]
        self.store = {k: v for k, v in components["recursive"]["info"].items() if k != "lexical_path"}
        self.prices = load_prices()
        self.rag_cfg = RagConfig.from_config(project_cfg)
        self.rag_cfg.max_attempts, self.rag_cfg.timeout_s = 4, 120.0  # as in the baseline run
        self.rag_cfg.prices = self.prices["prices"]
        if self.rag_cfg.providers != ["snowflake_sql"]:
            raise SystemExit("REFUSED: H11 runs on the snowflake_sql provider only.")
        self.prompts = LocalPromptStore()
        self.described_prompts = describe_prompts(self.prompts)
        self.index_version = index_version_for(self.retriever.store)

    def model_config(self, model: str):
        return replace(self.rag_cfg, snowflake_model=model)

    def gateway(self, model: str):
        from rag_core.gateway import build_gateway

        gateway = build_gateway(self.model_config(model))
        gateway.deadline_s = 600.0
        for breaker in gateway.breakers.values():
            breaker.threshold = 25
        return gateway

    def retrieve_checked(self, questions: Sequence[dict]) -> dict[str, list]:
        """Retrieval for every question, refused unless settings and contexts equal the saved Sonnet run's."""
        saved_config, saved_rows, _ = base.load_run(SONNET_RUN)
        if not saved_config["complete"] or saved_config["generator"]["model"] != SONNET:
            raise SystemExit("REFUSED: the Sonnet run is not a complete Sonnet run.")
        wrong = settings_mismatches(expected_settings(self.rag_cfg, self.described_prompts, self.store, self.golden_sha), saved_config)
        if wrong:
            raise SystemExit(f"REFUSED: settings differ from the Sonnet run: {wrong}")
        retrieve = base.build_retrieve(self.retriever, self.rag_cfg, base.WIDE_TOP_K)  # the depth of the saved run; B1 takes the first top_k
        hits = {q["id"]: list(retrieve(q)) for q in questions}
        differing = context_mismatches(questions, hits, saved_rows, self.rag_cfg.top_k)
        if differing:
            raise SystemExit(f"REFUSED: {len(differing)} questions get other passages than in the Sonnet run, for example {differing[:3]}")
        return hits

    def config(self, questions: Sequence[dict], tag: str, fingerprint: str, started: datetime, **extra) -> dict:
        from eval.run_retrieval_eval import hardware_info

        return {
            "created_utc": started.isoformat(), "label": LABEL, "experiment": "H11", "split": "dev", "eval_mode_detail": "paper",
            "cache_tag": tag, "preregistration": self.prereg | {"path": PREREG_FILE.relative_to(ROOT).as_posix()},
            "sonnet_run": f"runs/gen/{SONNET_RUN.name}",
            "questions": {"n": len(questions), "answerable_dev": sum(q["answerable"] for q in questions),
                          "unanswerable": sum(not q["answerable"] for q in questions),
                          "unanswerable_from_old_test_split": sum(q["id"] in set(self.split["test"]) for q in questions),
                          "ids": [q["id"] for q in questions]},
            "retrieval": self.rag_cfg.retrieval_settings(False), "prompts": self.described_prompts,
            "claims_schema_version": base.CLAIMS_SCHEMA_VERSION, "prices": self.prices, "store": self.store,
            "embedder": {"name": self.embedder.name, "revision": self.embedder.revision},
            "golden_set_sha256": self.golden_sha, "split_file_sha256": self.split_sha,
            "code_fingerprint": fingerprint, "hardware": hardware_info(), **extra,
        }


def run(args) -> int:
    from eval.disk_cache import DiskCache
    from eval.judge_core import CachingJudge, JudgeSettings, JudgeStats
    from eval.run_log import RunLog
    from eval.run_retrieval_eval import verify_checksums, write_run
    from eval.snowflake_judge import build_snowflake_raw
    from rag_core.gateway import snowflake_base_url
    from rag_core.snowflake_sql import MicroBatcher, SqlApi
    from utils.fingerprint import code_fingerprint

    setup = Setup()
    questions = dev_questions(setup.golden, setup.split, args.limit)
    fingerprint = code_fingerprint()
    hits = setup.retrieve_checked(questions)
    print(f"{LABEL}\nsettings and contexts of {len(questions)} questions equal the Sonnet run's")
    model_cfg, gateway = setup.model_config(CHEAP), setup.gateway(CHEAP)
    cache_dir = Path(args.cache_root) / args.tag
    generator = base.Generator(gateway, model_cfg, DiskCache(cache_dir / "generations"), setup.prompts, setup.index_version)
    run_log = RunLog(query_tag=f"advrag-eval/{args.tag}")
    api = SqlApi(snowflake_base_url(os.environ["SNOWFLAKE_ACCOUNT_URL"]), os.environ["SNOWFLAKE_PAT"], query_tag=run_log.query_tag)
    batcher = MicroBatcher(api, max_batch=args.batch_size, warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"), on_statement=run_log.statement)
    gateway.providers[0].batcher = batcher
    gateway.timeout_s = 360.0
    settings = JudgeSettings.from_config(model_cfg.judge)
    raw, stats, judge_cache = build_snowflake_raw(settings, batcher=batcher), JudgeStats(), DiskCache(cache_dir / "judge")
    judges = {m: CachingJudge(raw, judge_cache, settings, m, base.JUDGE_VERSION, stats) for m in ("correctness", "support")}
    started = datetime.now(timezone.utc)
    try:
        session = base.evaluate(questions, lambda q: hits[q["id"]], lambda q: [], generator, judges, model_cfg.prices,
                                workers=2 * args.batch_size, baselines=ARMS)
    finally:
        batcher.close()
    summary = base.summarize(session, ARMS) | {"label": LABEL}
    if code_fingerprint() != fingerprint:
        raise SystemExit("REFUSED: .py or .yaml files changed during the run; nothing was written (the caches are kept).")
    finished = len(session["rows"]) == session["expected"] and not session["judge_failures"]
    config = setup.config(
        questions, args.tag, fingerprint, started, pilot=bool(args.limit), complete=finished and not args.limit,
        batching={"batch_size": args.batch_size, "query_tag": run_log.query_tag, "latency_note": "per-answer latency includes waiting for the batch"},
        generator={"provider": gateway.primary_name, "model": gateway.primary_model, "temperature": model_cfg.temperature,
                   "max_output_tokens": {"short": model_cfg.short_max_output_tokens, "long": model_cfg.max_output_tokens},
                   "max_attempts": model_cfg.max_attempts},
        judge={**settings.as_dict(), "provider": model_cfg.judge["provider"], "version": base.JUDGE_VERSION,
               "calibration": "NOT calibrated against human labels",
               "prompts_sha256": {"correctness": hashlib.sha256(base.CORRECTNESS_PROMPT.encode()).hexdigest(),
                                  "support": hashlib.sha256(base.SUPPORT_PROMPT.encode()).hexdigest()}})
    folder = write_run(Path(args.out), config, session["rows"], summary, started=started, split="dev",
                       eval_mode="h11_pilot" if args.limit else "h11_haiku")
    run_log.write(folder, session["rows"], summary)
    cost = summary["cost_usd"]
    print(f"wrote {folder}  (checksums ok: {verify_checksums(folder)})")
    print(f"rows {summary['n_rows']}/{summary['n_expected']}; generation failures {len(session['generation_failures'])}; "
          f"judge failures {len(session['judge_failures'])}; cost USD generator {cost['generator']:.4f} judge {cost['judge']:.4f}")
    return 0 if finished else base.EXIT_INCOMPLETE


def latency(args) -> int:
    from eval.disk_cache import DiskCache
    from eval.run_retrieval_eval import verify_checksums, write_run
    from utils.fingerprint import code_fingerprint

    setup = Setup()
    questions = base.sample_questions(dev_questions(setup.golden, setup.split), LATENCY_QUESTIONS)
    fingerprint = code_fingerprint()
    hits = setup.retrieve_checked(questions)
    cache = DiskCache(Path(args.cache_root) / args.tag / "generations")
    generators = {arm: base.Generator(setup.gateway(model), setup.model_config(model), cache, setup.prompts, setup.index_version)
                  for arm, model in (("S", SONNET), ("H", CHEAP))}
    started = datetime.now(timezone.utc)
    rows, failures = measure(questions, hits, generators, setup.rag_cfg.top_k, setup.rag_cfg.prices)
    summary = {"label": LABEL, "n_rows": len(rows), "n_expected": len(questions) * 4, "failures": failures,
               "cells": latency_cells(rows)}
    if code_fingerprint() != fingerprint:
        raise SystemExit("REFUSED: .py or .yaml files changed during the run; nothing was written (the caches are kept).")
    config = setup.config(questions, args.tag, fingerprint, started, complete=len(rows) == summary["n_expected"], pilot=False,
                          models={"S": SONNET, "H": CHEAP}, batching="none: one request at a time, models alternating by question")
    folder = write_run(Path(args.measurements), config, rows, summary, started=started, split="dev", eval_mode="h11_latency")
    print(f"wrote {folder}  (checksums ok: {verify_checksums(folder)})\n{json.dumps(summary['cells'], indent=2)}")
    return 0 if config["complete"] else base.EXIT_INCOMPLETE


def measure(questions: Sequence[dict], hits: dict, generators: dict, top_k: int, prices: dict,
            log: Callable[[str], None] = print) -> tuple[list[dict], list[dict]]:
    """One request at a time; which model goes first alternates from question to question."""
    rows, failures = [], []
    for i, q in enumerate(questions):
        order = list(generators) if i % 2 == 0 else list(generators)[::-1]
        for mode in ARMS["B1"]:
            for arm in order:
                context = hits[q["id"]][:top_k]
                result, failure, from_cache = generators[arm].answer("B1", mode, q, context)
                if result is None:
                    failures.append({"question_id": q["id"], "arm": f"{arm}_{mode}", "reason": failure})
                    continue
                rows.append(base.build_row(q, "B1", mode, context, result, from_cache, prices) | {"arm": f"{arm}_{mode}"})
        if (i + 1) % 10 == 0:
            log(f"  latency: {i + 1}/{len(questions)} questions")
    return rows, failures


def latency_cells(rows: Sequence[dict]) -> dict:
    arms = sorted({r["arm"] for r in rows})
    return {a: {k: _percentiles([r[k] for r in rows if r["arm"] == a and r.get(k) is not None]) for k in OPERATIONAL} for a in arms}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "latency"):
        p = sub.add_parser(name)
        p.add_argument("--tag", required=True, help="names this run's caches: a new tag for an independent repeat")
        p.add_argument("--cache-root", default=str(Path.home() / ".local" / "share" / "advrag" / "eval_cache"))
    sub.choices["run"].add_argument("--limit", type=int, help="a pilot of this many questions")
    sub.choices["run"].add_argument("--batch-size", type=int, default=48)
    sub.choices["run"].add_argument("--out", default=str(ROOT / "runs" / "gen"))
    sub.choices["latency"].add_argument("--measurements", default=str(ROOT / "runs" / "measurements"))
    args = ap.parse_args(argv)
    return run(args) if args.command == "run" else latency(args)


if __name__ == "__main__":
    raise SystemExit(main())
