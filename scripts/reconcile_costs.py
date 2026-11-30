"""Reconcile an evaluation run's cost (reported tokens x ``generation.prices``) with what Snowflake billed, and save the evidence.

    python scripts/reconcile_costs.py --since 2026-11-30 \\
        --window runs/gen/<untagged run> 2026-11-30T05:04:57 2026-11-30T05:24:31 \\
        --tag runs/gen/<tagged run> advrag-eval/<tag>
    python scripts/reconcile_costs.py ... --billed runs/measurements/<folder>      # recompute from saved billing rows: no network

Read only. Source: SNOWFLAKE.ACCOUNT_USAGE (CORTEX_AI_FUNCTIONS_USAGE_HISTORY: tokens and AI credits per query; QUERY_ATTRIBUTION_HISTORY:
warehouse credits per query, idle time excluded; WAREHOUSE_METERING_HISTORY) and ORGANIZATION_USAGE.RATE_SHEET_DAILY (USD per credit). The
views lag by an hour or more. No user, role or account name is selected or saved. Writes a run folder under runs/measurements/.

A run is selected by its query tag, or (for runs made before tags existed) by a UTC time window over UNTAGGED queries."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_UTC = "TO_VARCHAR(CONVERT_TIMEZONE('UTC', {}), 'YYYY-MM-DD\"T\"HH24:MI:SS.FF3')"
CALLS_SQL = f"""WITH u AS (
  SELECT h.QUERY_ID, h.MODEL_NAME, h.QUERY_TAG, f.value:key.metric::string METRIC, f.value:value::number TOKENS, h.CREDITS, f.index I
  FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY h, LATERAL FLATTEN(INPUT => h.METRICS) f WHERE CONVERT_TIMEZONE('UTC', h.START_TIME)::timestamp_ntz >= ?::timestamp_ntz),
c AS (
  SELECT QUERY_ID, MODEL_NAME, QUERY_TAG, SUM(IFF(I = 0, CREDITS, 0)) CREDITS, OBJECT_AGG(METRIC, TOKENS::variant) TOKENS
  FROM (SELECT QUERY_ID, MODEL_NAME, QUERY_TAG, METRIC, I, SUM(TOKENS) TOKENS, SUM(CREDITS) CREDITS FROM u GROUP BY 1, 2, 3, 4, 5)
  GROUP BY 1, 2, 3)
SELECT c.QUERY_ID, {_UTC.format('q.START_TIME')}, c.MODEL_NAME, c.QUERY_TAG, c.CREDITS, TO_JSON(c.TOKENS), a.CREDITS_ATTRIBUTED_COMPUTE
FROM c LEFT JOIN SNOWFLAKE.ACCOUNT_USAGE.QUERY_HISTORY q ON q.QUERY_ID = c.QUERY_ID
LEFT JOIN SNOWFLAKE.ACCOUNT_USAGE.QUERY_ATTRIBUTION_HISTORY a ON a.QUERY_ID = c.QUERY_ID ORDER BY 2, 1, 3"""
RATES_SQL = ("SELECT TO_VARCHAR(DATE), SERVICE_TYPE, CURRENCY, EFFECTIVE_RATE FROM SNOWFLAKE.ORGANIZATION_USAGE.RATE_SHEET_DAILY "
             "WHERE DATE >= ? AND SERVICE_TYPE IN ('AI_FUNCTIONS', 'WAREHOUSE_METERING') ORDER BY 1, 2")
METERING_SQL = (f"SELECT {_UTC.format('START_TIME')}, WAREHOUSE_NAME, CREDITS_USED_COMPUTE FROM SNOWFLAKE.ACCOUNT_USAGE.WAREHOUSE_METERING_HISTORY "
                "WHERE CONVERT_TIMEZONE('UTC', START_TIME)::timestamp_ntz >= ?::timestamp_ntz ORDER BY 1, 2")


def call_record(row: Sequence) -> dict:
    query_id, start, model, tag, credits, tokens, warehouse = row
    return {"query_id": query_id, "start_utc": start, "model": model, "query_tag": tag or "", "ai_credits": float(credits or 0),
            "tokens": {k: int(v) for k, v in json.loads(tokens or "{}").items()},
            "warehouse_credits_attributed": None if warehouse is None else float(warehouse)}


def table_credits(prices: dict, credit_usd: float, model: str, input_tokens: int, output_tokens: int) -> float:
    entry = prices[model]
    return (input_tokens * entry["input"] + output_tokens * entry["output"]) / 1_000_000 / credit_usd


def totals(calls: Sequence[dict]) -> dict:
    out: dict = {}
    for c in calls:
        m = out.setdefault(c["model"], {"calls": 0, "tokens": Counter(), "ai_credits": 0.0})
        m["calls"] += 1
        m["tokens"].update(c["tokens"])
        m["ai_credits"] += c["ai_credits"]
    return {k: {**v, "tokens": dict(v["tokens"]), "ai_credits": round(v["ai_credits"], 9)} for k, v in sorted(out.items())}


def gateway_calls(rows: Sequence[dict], generator: str, judge: str) -> list[dict]:
    """One entry per call the run's cost figure counts: ``(role, model, input, output, usd)``."""
    out = []
    for r in rows:
        if r.get("prompt_tokens") is not None:
            out.append({"role": "generator", "arm": r["arm"], "model": r.get("model") or generator, "input": r["prompt_tokens"],
                        "output": r["completion_tokens"], "usd": r.get("cost_usd") or 0.0})
        j = r.get("judge") or {}
        if j.get("prompt_tokens") is not None:
            out.append({"role": "judge", "arm": r["arm"], "model": judge, "input": j["prompt_tokens"], "output": j["output_tokens"],
                        "usd": j.get("cost_usd") or 0.0})
    return out


def match_calls(gateway: Sequence[dict], billed: Sequence[dict]) -> dict:
    """Pair gateway entries with billed queries of the same model and token counts (valid for one-call-per-query runs). What is left over
    on each side explains the difference."""
    pool = Counter((c["model"], c["tokens"].get("input", 0), c["tokens"].get("output", 0)) for c in billed)
    unbilled = []
    for g in gateway:
        key = (g["model"], g["input"], g["output"])
        if pool[key] > 0:
            pool[key] -= 1
        else:
            unbilled.append(g)
    only_billed = [{"model": m, "input": i, "output": o} for m, i, o in sorted(pool.elements())]
    return {"matched": len(gateway) - len(unbilled), "counted_but_not_billed": unbilled, "billed_but_not_counted": only_billed}


def reconcile_run(rows: Sequence[dict], summary: dict, billed: Sequence[dict], prices: dict, credit_usd: float, generator: str, judge: str,
                  *, per_call: bool) -> dict:
    gateway = gateway_calls(rows, generator, judge)
    gateway_usd = summary["cost_usd"]["total"]
    billed_credits = sum(c["ai_credits"] for c in billed)
    attributed = [c["warehouse_credits_attributed"] for c in {c["query_id"]: c for c in billed}.values()]
    out = {"gateway_usd": gateway_usd, "billed_calls": len(billed), "billed_ai_credits": round(billed_credits, 9),
           "billed_ai_usd": round(billed_credits * credit_usd, 6), "billed_minus_gateway_usd": round(billed_credits * credit_usd - gateway_usd, 6),
           "billed_by_model": totals(billed),
           "largest_per_call_difference_from_table_credits": max(
               (abs(table_credits(prices, credit_usd, c["model"], c["tokens"].get("input", 0), c["tokens"].get("output", 0)) - c["ai_credits"])
                for c in billed if c["model"] in prices), default=None),
           "warehouse_credits_attributed": round(sum(a or 0 for a in attributed), 9),
           "queries_without_warehouse_attribution": sum(a is None for a in attributed)}
    if per_call:
        m = match_calls(gateway, billed)

        def usd(items: Sequence[dict], role_model: str) -> float:
            return round(sum(table_credits(prices, 1.0, i["model"], i["input"], i["output"]) for i in items if i["model"] == role_model), 6)

        out["per_call"] = {"gateway_calls": len(gateway), "matched": m["matched"],
                           "billed_but_not_counted": m["billed_but_not_counted"],
                           "billed_but_not_counted_usd": {x: usd(m["billed_but_not_counted"], x) for x in (generator, judge)},
                           "counted_but_not_billed": len(m["counted_but_not_billed"]),
                           "counted_but_not_billed_usd": {x: usd(m["counted_but_not_billed"], x) for x in (generator, judge)}}
    return out


def unit_costs(rows: Sequence[dict], prices: dict, credit_usd: float, generator: str, judge: str) -> dict:
    """AI credits per question and arm from a run's reported tokens (a cached duplicate judge call is counted, as the gateway counts it)."""
    arms: dict = {}
    for g in gateway_calls(rows, generator, judge):
        a = arms.setdefault(g["arm"], {"generator_calls": 0, "generator_input": 0, "generator_output": 0, "judge_calls": 0, "judge_input": 0,
                                       "judge_output": 0, "ai_credits": 0.0})
        a[f"{g['role']}_calls"] += 1
        a[f"{g['role']}_input"] += g["input"]
        a[f"{g['role']}_output"] += g["output"]
        a["ai_credits"] += table_credits(prices, credit_usd, g["model"], g["input"], g["output"])
    return {k: {**v, "ai_credits": round(v["ai_credits"], 9), "ai_credits_per_question": round(v["ai_credits"] / v["generator_calls"], 9)}
            for k, v in sorted(arms.items())}


def estimate_gap(billed: Sequence[dict], generator: str, judge: str, credit_usd: float, *, estimate_usd: float,
                 assumed_price: Sequence[float], class_price: Sequence[float]) -> dict:
    """Split ``billed - estimate`` into four additive parts. Prices are (input, output) USD per million tokens. Valid only when the class
    price is the same multiple of the assumed price for input and for output, so that the estimate can be repriced without knowing its
    token split."""
    ratio = class_price[0] / assumed_price[0]
    if abs(class_price[1] / assumed_price[1] - ratio) > 1e-9:
        raise ValueError("the class price must be one multiple of the assumed price for input and output")
    by = totals(billed)
    gen = by[generator]
    tokens_in, tokens_out = gen["tokens"].get("input", 0), gen["tokens"].get("output", 0)
    at_class = (tokens_in * class_price[0] + tokens_out * class_price[1]) / 1_000_000
    gen_usd = gen["ai_credits"] * credit_usd
    judge_usd = by.get(judge, {}).get("ai_credits", 0.0) * credit_usd
    parts = {"model_price_class": estimate_usd * (ratio - 1), "generator_tokens_beyond_estimate": at_class - estimate_usd * ratio,
             "billed_rate_above_class_price": gen_usd - at_class, "judge_calls": judge_usd}
    return {"assumed": {"estimate_usd": estimate_usd, "price_per_million": list(assumed_price), "class_price_per_million": list(class_price)},
            "estimate_at_class_price_usd": round(estimate_usd * ratio, 6), "generator_billed_tokens_at_class_price_usd": round(at_class, 6),
            "generator_billed_usd": round(gen_usd, 6), "judge_billed_usd": round(judge_usd, 6),
            "generator_calls": gen["calls"], "generator_mean_tokens_per_call": {"input": round(tokens_in / gen["calls"], 1),
                                                                            "output": round(tokens_out / gen["calls"], 1),
                                                                            "total": round((tokens_in + tokens_out) / gen["calls"], 1)},
            "parts_usd": {k: round(v, 6) for k, v in parts.items()}, "gap_usd": round(gen_usd + judge_usd - estimate_usd, 6)}


def fetch(since: str) -> dict:
    from rag_core.env import load_env, present
    from rag_core.gateway import snowflake_base_url
    from rag_core.snowflake_sql import SqlApi

    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env()
    if not all(present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT").values()):
        raise SystemExit("SKIPPED: Snowflake credentials are not set.")
    api = SqlApi(snowflake_base_url(os.environ["SNOWFLAKE_ACCOUNT_URL"]), os.environ["SNOWFLAKE_PAT"])

    def query(sql: str) -> list[list]:
        body = {"statement": sql, "timeout": 300, "bindings": {"1": {"type": "TEXT", "value": since}}}
        if os.environ.get("SNOWFLAKE_WAREHOUSE"):
            body["warehouse"] = os.environ["SNOWFLAKE_WAREHOUSE"]
        return api.rows(body, timeout_s=320)

    return {"calls": [call_record(r) for r in query(CALLS_SQL)],
            "rates": [{"date": d, "service": s, "currency": c, "per_credit": float(v)} for d, s, c, v in query(RATES_SQL)],
            "metering": [{"hour_utc": h, "warehouse": w, "credits": float(c)} for h, w, c in query(METERING_SQL)],
            "looked_up_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", required=True, help="first usage date to read, in UTC (YYYY-MM-DD)")
    parser.add_argument("--window", nargs=3, action="append", default=[], metavar=("RUN", "START_UTC", "END_UTC"))
    parser.add_argument("--tag", nargs=2, action="append", default=[], metavar=("RUN", "QUERY_TAG"))
    parser.add_argument("--billed", help="a saved folder of this script: use its billing rows instead of querying Snowflake")
    parser.add_argument("--estimate", nargs=5, type=float, metavar=("USD", "ASSUMED_IN", "ASSUMED_OUT", "CLASS_IN", "CLASS_OUT"),
                        help="explain the gap between an earlier estimate and each windowed run's bill")
    parser.add_argument("--out", default=str(ROOT / "runs" / "measurements"))
    args = parser.parse_args(argv)
    from config import cfg
    from rag_core.config import RagConfig
    from utils.fingerprint import code_fingerprint

    rag = RagConfig.from_config(cfg)
    if args.billed:
        saved = Path(args.billed)
        billing = json.loads((saved / "billing.json").read_text(encoding="utf-8"))
        billing["calls"] = [json.loads(line) for line in (saved / "billed_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    else:
        billing = fetch(args.since)
    ai_rates = sorted({r["per_credit"] for r in billing["rates"] if r["service"] == "AI_FUNCTIONS" and r["currency"] == "USD"})
    if len(ai_rates) != 1:
        raise SystemExit(f"REFUSED: expected one USD rate for AI_FUNCTIONS, the rate sheet has {ai_rates}")
    credit_usd, calls, runs = ai_rates[0], billing["calls"], {}
    selections = [(r, [c for c in calls if not c["query_tag"] and a <= (c["start_utc"] or "") < b], {"window_utc": [a, b]}, True) for r, a, b in args.window]
    selections += [(r, [c for c in calls if c["query_tag"] == t], {"query_tag": t}, False) for r, t in args.tag]
    for run, billed, how, per_call in selections:
        folder = Path(run)
        rows = [json.loads(line) for line in (folder / "per_question.jsonl").read_text(encoding="utf-8").splitlines()]
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        source = json.loads((folder / "config.json").read_text(encoding="utf-8")).get("source_run")
        counted = rows if not source else [json.loads(line) for line in (folder.parent / source["folder"] / "per_question.jsonl").read_text(
            encoding="utf-8").splitlines()]  # a scoring run: count the questions of the run it scores
        result = {"selected_by": how, "questions": len({r.get("question_id") for r in counted})}
        if "judge" in summary["cost_usd"] and "generator" not in summary["cost_usd"]:  # a RAGAS run: totals only
            credits = sum(c["ai_credits"] for c in billed)
            warehouse = [c["warehouse_credits_attributed"] for c in billed]
            result.update(billed_calls=len(billed), billed_ai_credits=round(credits, 9), billed_ai_usd=round(credits * credit_usd, 6),
                          billed_by_model=totals(billed), warehouse_credits_attributed=round(sum(a or 0 for a in warehouse), 9),
                          this_folders_gateway_usd=summary["cost_usd"]["judge"], note="a resumed run: the folder's cost covers its own new calls")
        else:
            result.update(reconcile_run(rows, summary, billed, rag.prices, credit_usd, rag.snowflake_model, rag.judge["model"], per_call=per_call))
            result["unit_costs"] = unit_costs(rows, rag.prices, credit_usd, rag.snowflake_model, rag.judge["model"])
        if args.estimate and per_call and billed:
            usd, assumed_in, assumed_out, class_in, class_out = args.estimate
            result["estimate_gap"] = estimate_gap(billed, rag.snowflake_model, rag.judge["model"], credit_usd, estimate_usd=usd,
                                                  assumed_price=(assumed_in, assumed_out), class_price=(class_in, class_out))
        result["per_question"] = {"ai_credits": round(result["billed_ai_credits"] / result["questions"], 9),
                                  "warehouse_credits_attributed": round(result["warehouse_credits_attributed"] / result["questions"], 9)}
        runs[folder.name] = result
    by_tag: dict = {}
    for c in calls:
        t = by_tag.setdefault(c["query_tag"] or "(untagged)", {"calls": 0, "ai_credits": 0.0, "warehouse_credits_attributed": 0.0})
        t["calls"] += 1
        t["ai_credits"] = round(t["ai_credits"] + c["ai_credits"], 9)
        t["warehouse_credits_attributed"] = round(t["warehouse_credits_attributed"] + (c["warehouse_credits_attributed"] or 0), 9)
    results = {"usd_per_ai_credit": credit_usd, "rates": billing["rates"], "token_keys_billed": sorted({k for c in calls for k in c["tokens"]}),
               "runs": runs, "by_query_tag": dict(sorted(by_tag.items())), "ai_credits_total": round(sum(c["ai_credits"] for c in calls), 9),
               "warehouse_metered_credits_total": round(sum(m["credits"] for m in billing["metering"]), 9),
               "warehouse_metering": billing["metering"]}
    started = datetime.now(timezone.utc)
    config = {"created_utc": started.isoformat(), "kind": "cost_reconciliation", "since": args.since, "looked_up_utc": billing["looked_up_utc"],
              "from_saved_billing": None if not args.billed else Path(args.billed).name, "prices_usd_per_million": rag.prices,
              "code_fingerprint": code_fingerprint()}
    folder = Path(args.out) / f"cost_reconciliation_{started.strftime('%Y%m%dT%H%M%SZ')}"
    folder.mkdir(parents=True)
    files = {"config.json": json.dumps(config, indent=2), "results.json": json.dumps(results, indent=2),
             "billing.json": json.dumps({k: v for k, v in billing.items() if k != "calls"}, indent=2),
             "billed_calls.jsonl": "".join(json.dumps(c) + "\n" for c in calls)}
    for name, text in files.items():
        (folder / name).write_bytes(text.encode("utf-8"))
    (folder / "SHA256SUMS").write_bytes("".join(f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}\n" for n in files).encode())
    print(f"wrote {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
