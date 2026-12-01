"""OpenTelemetry metrics for the API server, exported over OTLP (Grafana Cloud). OPTIONAL and FAIL OPEN: nothing here may change a request.

Off until ``configure`` is called (the API server does, when ``OTEL_EXPORTER_OTLP_ENDPOINT`` or ``..._METRICS_ENDPOINT`` is set); every record
function is then a no-op otherwise, so evaluation runs and tests export nothing. A PRIVATE ``MeterProvider``, never the global one. Attributes
are small closed sets (route, status, stage, dependency, model, error code): never a question, a passage, a session or a key.
The OpenTelemetry SDK reads the endpoint and headers from the standard variables itself. Import-safe.

Instruments (Prometheus names in ``observability/grafana``): advrag.http.requests, advrag.http.duration, advrag.stage.duration,
advrag.dependency.duration, advrag.dependency.errors, advrag.answers, advrag.answer.errors, advrag.provider.errors, advrag.tokens, advrag.cost.usd.
"""

from __future__ import annotations

import functools
import os
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from rag_core.tracing import cost_details

ENDPOINT_VARIABLES = ("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT")
DEPENDENCIES = ("qdrant", "snowflake", "cloudflare")
# bucket bounds in seconds: from a cached lookup to a slow generation
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0)
_COUNTERS = ("http.requests", "dependency.errors", "answers", "answer.errors", "provider.errors", "tokens", "cost.usd")
_HISTOGRAMS = ("http.duration", "stage.duration", "dependency.duration")


class _Metrics:
    def __init__(self, reader: Any, service_name: str):
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
        from opentelemetry.sdk.resources import Resource

        views = [View(instrument_name=f"advrag.{n}", aggregation=ExplicitBucketHistogramAggregation(BUCKETS)) for n in _HISTOGRAMS]
        self.provider = MeterProvider(metric_readers=[reader], views=views,
                                      resource=Resource.create({"service.name": service_name, "service.instance.id": uuid.uuid4().hex[:12]}))
        meter = self.provider.get_meter("advrag")
        self.counters = {n: meter.create_counter(f"advrag.{n}") for n in _COUNTERS}
        self.histograms = {n: meter.create_histogram(f"advrag.{n}", unit="s") for n in _HISTOGRAMS}


_active: _Metrics | None = None


def configure(env: Mapping[str, str] | None = None, *, reader: Any = None, interval_s: float = 60.0) -> bool:
    """Start recording. ``reader`` replaces the OTLP exporter (tests). False when there is no endpoint or the SDK cannot be set up."""
    global _active
    env = os.environ if env is None else env
    if reader is None and not any(env.get(n) for n in ENDPOINT_VARIABLES):
        return False
    try:
        if reader is None:
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

            reader = PeriodicExportingMetricReader(OTLPMetricExporter(), export_interval_millis=int(interval_s * 1000))
        _active = _Metrics(reader, env.get("OTEL_SERVICE_NAME") or "advrag")
    except Exception:  # noqa: BLE001: fail open
        return False
    for dependency in DEPENDENCIES:  # a series must exist at 0 before its first error, or increase() cannot see that error
        _add("dependency.errors", 0, dependency=dependency)
    _add("provider.errors", 0, provider="snowflake_sql", kind="none")
    _add("cost.usd", 0.0, model="none")
    return True


def shutdown() -> None:
    """Export what is pending and stop recording."""
    global _active
    active, _active = _active, None
    if active is not None:
        try:
            active.provider.shutdown()
        except Exception:  # noqa: BLE001
            pass


def _add(name: str, value: float, **attributes: str) -> None:
    if _active is not None:
        try:
            _active.counters[name].add(value, attributes)
        except Exception:  # noqa: BLE001
            pass


def _observe(name: str, seconds: float, **attributes: str) -> None:
    if _active is not None:
        try:
            _active.histograms[name].record(seconds, attributes)
        except Exception:  # noqa: BLE001
            pass


def dependency(name: str) -> Callable:
    """Decorator for a call to an external service: its duration (retries inside it included) and whether it raised."""
    def wrap(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            started, outcome = time.perf_counter(), "error"
            try:
                result = fn(*args, **kwargs)
                outcome = "ok"
                return result
            finally:
                _observe("dependency.duration", time.perf_counter() - started, dependency=name, outcome=outcome)
                if outcome == "error":
                    _add("dependency.errors", 1, dependency=name)

        return run

    return wrap


def record_http(route: str, status: int, seconds: float) -> None:
    _add("http.requests", 1, route=route, status=str(status))
    _observe("http.duration", seconds, route=route)


def record_stages(latency_ms: Mapping[str, float]) -> None:
    """The Retriever's per-stage latencies. A stage that did not run (0) is left out."""
    for stage, ms in latency_ms.items():
        if ms > 0:
            _observe("stage.duration", ms / 1000.0, stage="retrieval_total" if stage == "total" else stage)


def record_answer(result: Any, prices: Mapping) -> None:
    """One finished ``AnswerResult``. A cached answer made no model call: no tokens, cost or provider errors. Cost uses the price table and leaves
    out calls that reported no usage (truncated or failed) and warehouse compute."""
    if _active is None or result is None:
        return
    outcome = "error" if result.degraded else "partial" if result.partial else "abstained" if result.abstained else "answered"
    _add("answers", 1, mode=result.mode, outcome=outcome, cached=str(bool(result.cached)).lower())
    for error in result.errors:
        _add("answer.errors", 1, code=error.code)
    if result.cached:
        return
    if result.latency_ms.total is not None:
        _observe("stage.duration", result.latency_ms.total / 1000.0, stage="answer_total")
        if result.attempts and result.latency_ms.retrieve is not None:
            _observe("stage.duration", max(0.0, result.latency_ms.total - result.latency_ms.retrieve) / 1000.0, stage="generate")
    for attempt in result.attempts:
        if attempt.error_kind:
            _add("provider.errors", 1, provider=attempt.provider, kind=attempt.error_kind)
    usage, model = result.usage, result.model
    if usage is None or model is None:
        return
    for kind, value in (("prompt", usage.prompt_tokens), ("completion", usage.completion_tokens), ("cached", usage.cached_tokens)):
        if value:
            _add("tokens", value, model=model, kind=kind)
    cost = cost_details(prices, model, usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens)
    if cost is not None:
        _add("cost.usd", sum(cost.values()), model=model)
