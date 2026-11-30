"""Per-call token records and the cost reconciliation. Pure data: no network."""

import json

import pytest

from eval.run_log import RunLog
from rag_core.snowflake_sql import reply_usage
from scripts.reconcile_costs import (
    call_record,
    estimate_gap,
    match_calls,
    reconcile_run,
    unit_costs,
)

PRICES = {"gen": {"input": 2.4, "output": 12.0}, "judge": {"input": 2.4, "output": 12.0}}


def billed(model, i, o, query_id="q", warehouse=0.001):
    return call_record([query_id, "2026-11-30T05:00:00.000", model, "", str((1.2 * i + 6 * o) / 1e6), json.dumps({"input": i, "output": o}),
                        None if warehouse is None else str(warehouse)])


def row(i, o, judge=None):
    cost = (2.4 * i + 12 * o) / 1e6
    j = None if judge is None else {"prompt_tokens": judge[0], "output_tokens": judge[1], "cost_usd": (2.4 * judge[0] + 12 * judge[1]) / 1e6}
    return {"arm": "B1_short", "question_id": f"q{i}", "model": "gen", "prompt_tokens": i, "completion_tokens": o, "cost_usd": cost, "judge": j}


def test_usage_is_kept_as_cortex_reports_it():
    cell = json.dumps({"usage": {"prompt_tokens": 5, "completion_tokens": 2, "reasoning_tokens": 1}})
    assert reply_usage(cell) == {"prompt_tokens": 5, "completion_tokens": 2, "reasoning_tokens": 1}
    assert reply_usage(None) is None and reply_usage("not json") is None and reply_usage('{"choices": []}') is None


def test_the_run_log_sums_tokens_per_model_and_counts_calls_without_usage():
    log = RunLog("t")
    log.statement({"model": "m", "rows": 3, "null_rows": 1, "seconds": 1.0, "error": None,
                   "usage": [{"prompt_tokens": 5, "completion_tokens": 2}, None, {"prompt_tokens": 1, "completion_tokens": 1}]})
    m = log.report([], {})["by_model"]["m"]
    assert m["tokens"] == {"prompt_tokens": 6, "completion_tokens": 3} and m["calls_without_usage"] == 1


def test_a_retry_is_billed_but_not_counted_and_a_cached_duplicate_is_counted_but_not_billed():
    rows = [row(100, 10, judge=(50, 5)), row(200, 20, judge=(50, 5))]
    calls = [billed("gen", 100, 10, "a"), billed("gen", 200, 20, "b"), billed("gen", 100, 512, "cut"), billed("judge", 50, 5, "j", None)]
    total = sum(r["cost_usd"] + r["judge"]["cost_usd"] for r in rows)
    out = reconcile_run(rows, {"cost_usd": {"total": total}}, calls, PRICES, 2.0, "gen", "judge", per_call=True)
    p = out["per_call"]
    assert p["matched"] == 3 and p["counted_but_not_billed"] == 1
    assert p["billed_but_not_counted"] == [{"model": "gen", "input": 100, "output": 512}]
    explained = p["billed_but_not_counted_usd"]["gen"] - p["counted_but_not_billed_usd"]["judge"]
    assert out["billed_minus_gateway_usd"] == pytest.approx(explained, abs=2e-6)
    assert out["largest_per_call_difference_from_table_credits"] < 1e-12
    assert out["queries_without_warehouse_attribution"] == 1 and out["warehouse_credits_attributed"] == pytest.approx(0.003)


def test_matching_needs_the_same_model_and_tokens():
    out = match_calls([{"model": "gen", "input": 1, "output": 1}], [billed("judge", 1, 1)])
    assert out["matched"] == 0 and len(out["counted_but_not_billed"]) == len(out["billed_but_not_counted"]) == 1


def test_unit_costs_are_credits_per_question():
    u = unit_costs([row(1_000_000, 0), row(0, 1_000_000)], PRICES, 2.0, "gen", "judge")["B1_short"]
    assert u["ai_credits"] == pytest.approx(7.2) and u["ai_credits_per_question"] == pytest.approx(3.6)


def test_the_estimate_gap_parts_add_up_to_the_gap():
    calls = [billed("gen", 1_000_000, 100_000, "a"), billed("judge", 500_000, 0, "j")]
    out = estimate_gap(calls, "gen", "judge", 2.0, estimate_usd=0.1, assumed_price=(0.1, 0.5), class_price=(2.0, 10.0))
    assert out["estimate_at_class_price_usd"] == pytest.approx(2.0)
    assert out["parts_usd"] == pytest.approx({"model_price_class": 1.9, "generator_tokens_beyond_estimate": 1.0,
                                              "billed_rate_above_class_price": 0.6, "judge_calls": 1.2})
    assert sum(out["parts_usd"].values()) == pytest.approx(out["gap_usd"])
    with pytest.raises(ValueError):
        estimate_gap(calls, "gen", "judge", 2.0, estimate_usd=0.1, assumed_price=(0.1, 0.5), class_price=(2.0, 5.0))
