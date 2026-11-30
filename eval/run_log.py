"""Observability of an evaluation run: what was sent to Snowflake, how long it took, what it cost, and (optionally) Langfuse scores.

``RunLog.statement`` receives one record per batch statement from ``rag_core.snowflake_sql.MicroBatcher``. ``write`` adds to the run folder
``calls.jsonl`` (those records, with the token usage of every call) and ``observability.json`` (totals, per-arm tokens, cost and errors) and appends their checksums. Nothing here
contains a prompt, a credential or the account name. Billed credits can later be looked up by the query tag
(``scripts/run_usage.py``). ``push_scores`` attaches each traced answer's metrics to its Langfuse trace; it never raises."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path


class RunLog:
    def __init__(self, query_tag: str):
        self.query_tag, self.statements = query_tag, []
        self._lock = threading.Lock()

    def statement(self, record: dict) -> None:
        with self._lock:
            self.statements.append({"utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **record})

    def report(self, rows: Sequence[dict], summary: dict, traced: dict | None = None) -> dict:
        by_model: dict = {}
        for s in self.statements:
            m = by_model.setdefault(s["model"], {"statements": 0, "rows": 0, "null_rows": 0, "failed_statements": 0, "statement_seconds": 0.0})
            m["statements"] += 1
            m["rows"] += s["rows"]
            m["null_rows"] += s["null_rows"]
            m["failed_statements"] += bool(s["error"])
            m["statement_seconds"] = round(m["statement_seconds"] + s["seconds"], 3)
            for usage in s.get("usage") or []:  # one entry per row (call); None when Cortex reported nothing for it
                if usage is None:
                    m["calls_without_usage"] = m.get("calls_without_usage", 0) + 1
                    continue
                for key, value in usage.items():
                    if isinstance(value, (int, float)):
                        m.setdefault("tokens", {})[key] = m.get("tokens", {}).get(key, 0) + value
        arms: dict = {}
        for r in rows:
            a = arms.setdefault(r["arm"], {"answers": 0, "prompt_tokens": 0, "completion_tokens": 0, "generator_cost_usd": 0.0, "judge_cost_usd": 0.0,
                                           "from_cache": 0, "invalid_replies": 0, "finish_reasons": Counter()})
            a["answers"] += 1
            a["prompt_tokens"] += r.get("prompt_tokens") or 0
            a["completion_tokens"] += r.get("completion_tokens") or 0
            a["generator_cost_usd"] += r.get("cost_usd") or 0.0
            a["judge_cost_usd"] += (r.get("judge") or {}).get("cost_usd") or 0.0
            a["from_cache"] += bool(r.get("from_cache"))
            a["invalid_replies"] += bool(r.get("errors"))
            a["finish_reasons"][str(r.get("finish_reason"))] += 1
        return {"query_tag": self.query_tag, "statements": len(self.statements), "by_model": by_model,
                "errors": dict(Counter(s["error"] for s in self.statements if s["error"])), "by_arm": arms,
                "cost_usd": summary.get("cost_usd"), "langfuse": traced}

    def write(self, folder: Path, rows: Sequence[dict], summary: dict, *, traced: dict | None = None) -> None:
        folder = Path(folder)
        (folder / "calls.jsonl").write_text("".join(json.dumps(s) + "\n" for s in self.statements), encoding="utf-8")
        (folder / "observability.json").write_text(json.dumps(self.report(rows, summary, traced), indent=2), encoding="utf-8")
        with open(folder / "SHA256SUMS", "a", encoding="utf-8") as sums:
            for name in ("calls.jsonl", "observability.json"):
                sums.write(f"{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}\n")


def push_scores(rows: Sequence[dict], tracer, *, client_factory=None) -> dict:
    """Send every numeric metric of every traced row to Langfuse as a score of its trace. Fail-open: returns counts."""
    sent = failed = 0
    traced = sum(1 for r in rows if r.get("trace_id"))
    try:
        if client_factory is None:
            from rag_core.langfuse_client import get_langfuse_client as client_factory
        client = client_factory()
    except Exception:  # noqa: BLE001: tracing must never fail a run
        return {"traced_answers": traced, "scores_sent": 0, "scores_failed": 0, "client": "unavailable"}
    for r in rows:
        if not r.get("trace_id") or client is None:
            continue
        for name, value in r.get("metrics", {}).items():
            if value is None:
                continue
            try:
                client.create_score(trace_id=r["trace_id"], name=name, value=float(value), data_type="NUMERIC", comment=r["arm"])
                sent += 1
            except Exception:  # noqa: BLE001
                failed += 1
    for method in ("flush",):
        try:
            getattr(client, method)()
        except Exception:  # noqa: BLE001
            pass
    flush = getattr(tracer, "flush", None)
    if flush is not None:
        try:
            flush(30)
        except Exception:  # noqa: BLE001
            pass
    return {"traced_answers": traced, "scores_sent": sent, "scores_failed": failed}
