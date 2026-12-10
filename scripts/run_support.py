"""Run the support check (rag_core/support.py) over the long answers SAVED by a generation run; nothing is generated again.

    python scripts/run_support.py RUN_FOLDER --pilot 20 --out /tmp/support_pilot      # 20 answers: shows tokens and the projected cost
    python scripts/run_support.py RUN_FOLDER --out eval/support/<run name>            # every long answer of B1, B4 and B5

Writes ``support_verdicts.jsonl`` (one row per claim: arm, question id, claim text, verdict, the verdict of each verified quote) and ``stats.json``.
Verdicts are cached on disk (``~/.local/share/advrag/eval_cache/support_verdicts.sqlite``), so a repeat or a resumed run asks nothing twice.
Public Qasper text only goes to Snowflake. Prices come from config.yaml (``generation.prices``)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CACHE = Path.home() / ".local" / "share" / "advrag" / "eval_cache" / "support_verdicts.sqlite"
ARMS = ("B1", "B4", "B5")


def long_rows(rows: list[dict], arms=ARMS) -> list[dict]:
    """The saved long answers that have claims, in a fixed order."""
    keep = [r for r in rows if r["mode"] == "long" and r["baseline"] in arms and r.get("claims") and not r.get("abstained")]
    return sorted(keep, key=lambda r: (r["baseline"], r["question_id"]))


def pilot_rows(rows: list[dict], n: int) -> list[dict]:
    """``n`` answers spread evenly over the sorted list (so every arm is in the pilot), the same ones every time."""
    if n >= len(rows):
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]


def build_provider(tag: str):
    from rag_core.env import load_env, present
    from rag_core.gateway import SnowflakeSqlProvider, snowflake_base_url
    from rag_core.snowflake_sql import SqlApi
    from rag_core.support import MODEL

    load_env()
    if not all(present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT").values()):
        raise SystemExit("SKIPPED: Snowflake credentials are not set (names checked; values never read).")
    api = SqlApi(snowflake_base_url(os.environ["SNOWFLAKE_ACCOUNT_URL"]), os.environ["SNOWFLAKE_PAT"], query_tag=tag)
    return SnowflakeSqlProvider(MODEL, api_factory=lambda base_url, token: api)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run")
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--tag", default="support")
    args = parser.parse_args(argv)
    from config import cfg
    from eval.run_baseline_eval import load_run
    from rag_core import prompts
    from rag_core.config import RagConfig
    from rag_core.schemas import Claim
    from rag_core.support import MODEL, SupportChecker

    out = Path(args.out)
    if (out / "support_verdicts.jsonl").exists():
        raise SystemExit(f"REFUSED: {out / 'support_verdicts.jsonl'} exists")
    _, rows, _ = load_run(Path(args.run))
    answers = long_rows(rows)
    selected = pilot_rows(answers, args.pilot) if args.pilot else answers
    checker = SupportChecker(build_provider(f"advrag-eval/{args.tag}"), cache_path=args.cache, workers=args.workers)
    out.mkdir(parents=True, exist_ok=True)
    price = RagConfig.from_config(cfg).prices[MODEL]
    n_claims = 0
    with open(out / "support_verdicts.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(selected, 1):
            claims = [Claim.model_validate(c) for c in r["claims"]]
            details = checker.mark(claims)
            for j, (c, d) in enumerate(zip(claims, details, strict=True)):
                n_claims += 1
                f.write(json.dumps({"arm": r["baseline"], "question_id": r["question_id"], "claim_index": j + 1, "claim": c.text, "verdict": d.verdict,
                                    "reason": d.reason, "quotes": [{"source": q.source, "verdict": q.verdict, "cached": q.cached, "error": q.error} for q in d.quotes]}) + "\n")
            if i % 50 == 0:
                print(f"  {i}/{len(selected)} answers", flush=True)
    s = checker.stats
    cost = (s["prompt_tokens"] * float(price["input"]) + s["completion_tokens"] * float(price["output"])) / 1e6
    per_answer = cost / max(1, len(selected))
    stats = {"run": str(args.run), "model": MODEL, "prompt_version": prompts.SUPPORT_PROMPT_VERSION, "answers": len(selected), "answers_available": len(answers),
             "claims": n_claims, **s, "cost_usd": cost, "cost_usd_per_answer": per_answer, "projected_cost_usd_all_answers": per_answer * len(answers),
             "note": "tokens from the calls made in this run (cached verdicts cost nothing); price from generation.prices; warehouse compute not included"}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
