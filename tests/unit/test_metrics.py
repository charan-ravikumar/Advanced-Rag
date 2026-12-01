"""rag_core.metrics, the text-free trace export, and the committed Grafana files. No network."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from rag_core import metrics
from rag_core.gateway import AttemptRecord
from rag_core.schemas import AnswerResult, ErrorInfo, Latency, Usage
from scripts.grafana_apply import FILES, check_url, ruler_group

PRICES = {"m": {"input": 2.0, "output": 10.0}}


@pytest.fixture
def reader():
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    reader = InMemoryMetricReader()
    assert metrics.configure({}, reader=reader)
    yield reader
    metrics.shutdown()


def points(reader) -> dict:
    data = reader.get_metrics_data()
    return {m.name: [(dict(p.attributes), getattr(p, "value", None), getattr(p, "count", None)) for p in m.data.data_points]
            for r in data.resource_metrics for s in r.scope_metrics for m in s.metrics}


def test_nothing_is_recorded_without_an_endpoint():
    assert metrics.configure({}) is False
    metrics.record_http("/v1/ask", 200, 1.0)
    metrics.record_answer(None, PRICES)


def test_dependency_times_both_outcomes_and_counts_errors(reader):
    @metrics.dependency("qdrant")
    def call(fail):
        if fail:
            raise OSError("down")
        return 1

    assert call(False) == 1
    with pytest.raises(OSError):
        call(True)
    got = points(reader)
    assert {a["outcome"]: n for a, _, n in got["advrag.dependency.duration"]} == {"ok": 1, "error": 1}
    errors = {a["dependency"]: v for a, v, _ in got["advrag.dependency.errors"]}
    assert errors == {"qdrant": 1, "snowflake": 0, "cloudflare": 0}  # the others exist at 0


def test_an_answer_records_tokens_cost_and_errors_and_a_cached_one_costs_nothing(reader):
    result = AnswerResult(mode="long", model="m", degraded=True, errors=[ErrorInfo(code="invalid_output", message="x")],
                          usage=Usage(prompt_tokens=1_000_000, completion_tokens=100_000), latency_ms=Latency(retrieve=100, total=1100),
                          attempts=[AttemptRecord(provider="p", model="m", attempt=1, latency_ms=1.0, outcome="error", error_kind="server")])
    metrics.record_answer(result, PRICES)
    result.cached = True
    metrics.record_answer(result, PRICES)
    got = points(reader)
    assert sum(v for a, v, _ in got["advrag.cost.usd"]) == pytest.approx(3.0)
    assert {a["kind"]: v for a, v, _ in got["advrag.tokens"]} == {"prompt": 1_000_000, "completion": 100_000}
    assert sum(v for _, v, _ in got["advrag.answers"]) == 2
    assert [v for a, v, _ in got["advrag.provider.errors"] if a["provider"] == "p"] == [1]


def test_a_recording_failure_changes_nothing(reader):
    metrics.record_answer(SimpleNamespace(degraded=False) and None, PRICES)
    metrics._add("no such counter", 1)


def test_http_requests_are_labelled_with_the_route_template(reader):
    from fastapi.testclient import TestClient

    from api.main import MetricsMiddleware

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 404, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    TestClient(MetricsMiddleware(app)).get("/secret/path?q=a question")
    assert [(a, v) for a, v, _ in points(reader)["advrag.http.requests"]] == [({"route": "other", "status": "404"}, 1)]


def test_the_generic_trace_export_carries_no_text():
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from rag_core.config import TracingConfig
    from rag_core.otel_tracing import otlp_exporter
    from rag_core.tracing import build_tracer

    memory = InMemorySpanExporter()
    tracer = build_tracer(TracingConfig(enabled=True, capture="full"), exporters=[otlp_exporter(memory)], simple=True)
    trace = tracer.start_request("rag.request", session_id="SECRET-session", input="SECRET question", metadata={"note": "SECRET"})
    with trace.generation("generation", model="m", provider="p", input="SECRET prompt") as generation:
        generation.update(output="SECRET answer", usage={"prompt_tokens": 3, "completion_tokens": 4}, level="ERROR", status_message="SECRET")
    trace.event("e", status_message="SECRET", metadata={"x": "SECRET"})
    trace.set_error("code", "SECRET message")
    trace.end(output="SECRET")
    spans = memory.get_finished_spans()
    assert len(spans) == 3
    assert "SECRET" not in "".join(str(dict(s.attributes)) + str(s.status.description) + str(s.events) for s in spans)
    generation = next(s for s in spans if s.name == "generation")
    assert generation.attributes["gen_ai.usage.input_tokens"] == 3 and generation.parent is not None


def test_the_dashboard_and_alerts_use_only_metrics_the_code_records():
    names = {f"advrag_{n.replace('.', '_')}_total" for n in metrics._COUNTERS}
    for n in metrics._HISTOGRAMS:
        names |= {f"advrag_{n.replace('.', '_')}_seconds_{s}" for s in ("bucket", "count", "sum")}
    dashboard = json.loads((FILES / "dashboard.json").read_text(encoding="utf-8"))
    group = json.loads((FILES / "alerts.json").read_text(encoding="utf-8"))
    expressions = [t["expr"] for p in dashboard["panels"] for t in p["targets"]] + [r["data"][0]["model"]["expr"] for r in group["rules"]]
    used = {m for e in expressions for m in re.findall(r"advrag_\w+", e)}
    assert used and used <= names
    assert [r["uid"] for r in group["rules"]] == [f"advrag-{n}" for n in ("high-p95", "error-ratio", "provider-errors", "qdrant-unreachable", "daily-spend")]


@pytest.mark.parametrize("url", ["http://x.grafana.net", "https://grafana.net.evil.com", "https://user@x.grafana.net", "https://example.com"])
def test_the_grafana_token_only_goes_to_a_grafana_cloud_host(url):
    with pytest.raises(SystemExit):
        check_url(url)


def test_the_ruler_form_keeps_the_uid_of_an_existing_rule_and_sends_none_for_a_new_one():
    group = json.loads((FILES / "alerts.json").read_text(encoding="utf-8"))
    out = ruler_group(group, {"Qdrant unreachable": "abc"})
    alerts = [r["grafana_alert"] for r in out["rules"]]
    assert out["interval"] == "60s" and [a.get("uid") for a in alerts] == [None, None, None, "abc", None]
    assert all(a["data"] and a["condition"] == "C" for a in alerts)
