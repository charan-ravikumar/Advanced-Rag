"""What Snowflake billed for one evaluation run, looked up by its query tag.

    python scripts/run_usage.py advrag-eval/<tag> [--write RUN_FOLDER]

Reads SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY (read only; it can lag by an hour or more, so zero rows means "not there yet").
AI credits only: warehouse compute is billed separately. Needs SNOWFLAKE_ACCOUNT_URL and SNOWFLAKE_PAT with access to ACCOUNT_USAGE."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

QUERY = ("SELECT MODEL_NAME, COUNT(*), SUM(CREDITS) FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY "
         "WHERE QUERY_TAG = ? GROUP BY MODEL_NAME ORDER BY MODEL_NAME")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query_tag")
    parser.add_argument("--write", help="also write billed_usage.json into this run folder")
    args = parser.parse_args(argv)
    from rag_core.env import load_env, present
    from rag_core.errors import ProviderError
    from rag_core.gateway import snowflake_base_url
    from rag_core.snowflake_sql import SqlApi

    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env()
    if not all(present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT").values()):
        print("SKIPPED: Snowflake credentials are not set.")
        return 2
    api = SqlApi(snowflake_base_url(os.environ["SNOWFLAKE_ACCOUNT_URL"]), os.environ["SNOWFLAKE_PAT"])
    try:
        rows = api.rows({"statement": QUERY, "timeout": 120, "bindings": {"1": {"type": "TEXT", "value": args.query_tag}}}, timeout_s=150)
    except ProviderError as exc:
        print(f"ERROR: {exc.error_class} (HTTP {exc.status}): {exc}")
        return 1
    usage = {"query_tag": args.query_tag, "looked_up_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "by_model": {model: {"calls": int(n), "ai_credits": float(credits or 0)} for model, n, credits in rows},
             "note": "AI credits only; the usage view lags; warehouse compute is separate"}
    print(json.dumps(usage, indent=2))
    if args.write:
        (Path(args.write) / "billed_usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
