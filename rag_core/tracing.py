"""Tracing for the generation path. OPTIONAL and FAIL OPEN: an observability bug or outage never changes or breaks an answer.

Pieces
* ``Capture``: what is allowed to leave the process, decided BEFORE anything reaches a tracer. ``capture="masked"`` (default): the question is
  truncated to 200 characters with emails, URLs, long digit runs and key-like strings redacted; the answer is truncated to 500 characters (same
  redaction); sources are recorded as chunk_id, doc_id, section, rank, score only (no passage text). ``"full"``: untruncated question/answer
  and the compiled prompt (key-like strings are STILL redacted). ``"none"``: no question or answer text at all.
* ``Tracer`` / ``RequestTrace``: ``tracer.start_request(...)`` returns one per-request trace with ``span``, ``generation`` (context managers),
  ``event``, ``set_error``, ``trace_id``, ``end``; ``tracer.flush()``.
* ``NoopTracer`` (default), ``OtelTracer`` (``rag_core.otel_tracing``: OpenTelemetry spans with explicit parent contexts, exported over OTLP to
  Langfuse and/or any OTLP backend), ``FakeTracer`` (tests, UI development), ``SafeTracer`` (the fail-open wrapper the service always uses).
* ``build_tracer``: an OtelTracer only if ``tracing.enabled`` AND at least one configured exporter can be built (``langfuse`` needs both keys);
  ``sample_rate`` and an in-memory daily request cap. Beyond the cap (or when sampled out) a request is simply not traced.

Import-safe: the OpenTelemetry SDK is imported only when a tracer with an exporter is built.
"""

from __future__ import annotations

import os
import random
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timezone
from typing import Any, Protocol

from rag_core.config import TracingConfig

QUESTION_MAX_CHARS = 200
ANSWER_MAX_CHARS = 500

# ---- masking ---------------------------------------------------------------------------------------------------------
_KEY_PATTERNS = [
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JSON Web Tokens (Snowflake programmatic access tokens)
    re.compile(r"\bgsk_[A-Za-z0-9]{8,}"),  # Groq
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),  # Google
    re.compile(r"\b(?:sk|pk)-lf-[A-Za-z0-9\-]{6,}"),  # Langfuse
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),  # OpenAI-style
    re.compile(r"\bpk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\b(?:ghp|gho|ghs|xox[abp])_[A-Za-z0-9\-]{8,}"),
    re.compile(r"\b[A-Za-z0-9_\-]{40,}\b"),  # any other long opaque token
]
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_LONG_NUMBER = re.compile(r"\+?\d(?:[\d\s().\-]{5,}\d)")  # 7+ digits, possibly with separators (phone numbers, ids, card numbers)


def redact_keys(text: str) -> str:
    """Remove key-like strings. Applied in EVERY capture mode."""
    for pattern in _KEY_PATTERNS:
        text = pattern.sub("[REDACTED_KEY]", text)
    return text


def mask_text(text: Any, limit: int | None = None) -> str:
    """Redact keys, URLs, emails and long digit runs, THEN truncate (so a cut can never split a secret). ``None`` and ``""`` give ``""``."""
    if text is None:
        return ""
    out = redact_keys(str(text))
    out = _URL.sub("[URL]", out)
    out = _EMAIL.sub("[EMAIL]", out)
    out = _LONG_NUMBER.sub(lambda m: "[NUMBER]" if sum(c.isdigit() for c in m.group(0)) >= 7 else m.group(0), out)
    if limit is not None and len(out) > limit:
        out = out[:limit].rstrip() + "…"
    return out


def redact_deep(value: Any) -> Any:
    """``redact_keys`` over every string in nested dicts/lists/tuples (metadata is arbitrary)."""
    if isinstance(value, str):
        return redact_keys(value)
    if isinstance(value, dict):
        return {k: redact_deep(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_deep(v) for v in value]
    return value


class Capture:
    """What may be sent to the tracer, by mode. The service passes everything through this object before calling a tracer."""

    MODES = ("masked", "full", "none")

    def __init__(self, mode: str = "masked"):
        if mode not in self.MODES:
            raise ValueError(f"tracing.capture must be one of {self.MODES}, got {mode!r}")
        self.mode = mode

    def question(self, text: str) -> str | None:
        if self.mode == "none":
            return None
        return redact_keys(text) if self.mode == "full" else mask_text(text, QUESTION_MAX_CHARS)

    def answer(self, text: str) -> str | None:
        if self.mode == "none":
            return None
        return redact_keys(text) if self.mode == "full" else mask_text(text, ANSWER_MAX_CHARS)

    def sources(self, sources: Sequence) -> list[dict]:
        """Ids, section, rank and score; the passage text only in ``full`` mode."""
        rows = [{"chunk_id": s.chunk_id, "doc_id": s.doc_id, "section": s.section, "rank": s.rank, "score": round(float(s.score), 6),
                 **({"label": s.label} if getattr(s, "label", "") else {})} for s in sources]
        if self.mode == "full":
            for row, s in zip(rows, sources):
                row["text"] = redact_keys(s.text)
        return rows

    def messages(self, messages: Sequence[dict]) -> list[dict] | None:
        """The compiled prompt: only in ``full`` mode (it contains passage text and the question)."""
        return [{"role": m["role"], "content": redact_keys(m["content"])} for m in messages] if self.mode == "full" else None

    def generation_input(self, messages: Sequence[dict], question: str, sources: Sequence) -> dict | list:
        """What a generation observation records as its input: the compiled prompt (``full``), else the masked question and the source ids."""
        if self.mode == "full":
            return self.messages(messages) or []
        out: dict[str, Any] = {"source_ids": [s.chunk_id for s in sources]}
        masked = self.question(question)
        if masked is not None:
            out["question"] = masked
        return out

    def meta(self, data: dict) -> dict:
        return redact_deep(data)


def cost_details(prices: dict | None, model: str | None, prompt_tokens: int | None, completion_tokens: int | None,
                 cached_tokens: int | None = None) -> dict | None:
    """USD cost ``{"input", "output"}`` from ``generation.prices`` (per MILLION tokens) or ``None``. Never invents a price: no entry for the
    model, or no usage reported, means no cost. ``cached_tokens`` (part of ``prompt_tokens``) are billed at the entry's ``cached_input`` price
    when it has one, else at the input price; cache WRITE surcharges are not modelled (this project sends no cache breakpoints)."""
    entry = (prices or {}).get(model or "")
    if not entry or prompt_tokens is None or completion_tokens is None:
        return None
    try:
        cached = min(max(cached_tokens or 0, 0), prompt_tokens)
        cached_price = float(entry.get("cached_input", entry["input"]))
        return {"input": ((prompt_tokens - cached) * float(entry["input"]) + cached * cached_price) / 1_000_000,
                "output": completion_tokens * float(entry["output"]) / 1_000_000}
    except (KeyError, TypeError, ValueError):
        return None


# ---- handles and the protocol ----------------------------------------------------------------------------------------------
class SpanHandle(Protocol):
    def update(self, **attrs: Any) -> None: ...


class RequestTrace(Protocol):
    trace_id: str | None

    def span(self, name: str, **attrs: Any): ...  # context manager yielding a SpanHandle

    def generation(self, name: str, **attrs: Any): ...  # context manager yielding a SpanHandle

    def event(self, name: str, *, level: str = "DEFAULT", status_message: str | None = None, metadata: dict | None = None) -> None: ...

    def set_error(self, code: str, message: str, level: str = "ERROR") -> None: ...

    def end(self, *, output: Any = None, metadata: dict | None = None) -> None: ...


class Tracer(Protocol):
    def start_request(self, name: str, *, session_id: str | None = None, input: Any = None, metadata: dict | None = None) -> RequestTrace: ...

    def flush(self, timeout_s: float | None = None) -> None: ...


class _NoopHandle:
    def update(self, **attrs: Any) -> None:
        return None


class NoopTrace:
    trace_id: str | None = None

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[SpanHandle]:
        yield _NoopHandle()

    generation = span

    def event(self, name: str, **kw: Any) -> None:
        return None

    def set_error(self, code: str, message: str, level: str = "ERROR") -> None:
        return None

    def end(self, **kw: Any) -> None:
        return None


class NoopTracer:
    """The default: traces nothing, imports nothing."""

    enabled = False

    def start_request(self, name: str, *, session_id: str | None = None, input: Any = None, metadata: dict | None = None) -> NoopTrace:
        return NoopTrace()

    def flush(self, timeout_s: float | None = None) -> None:
        return None


# ---- the fail-open wrapper -----------------------------------------------------------------------------------------------------
class TraceStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.errors = 0  # tracer calls that raised (swallowed)
        self.traced = 0
        self.sampled_out = 0
        self.capped = 0
        self.flush_timeouts = 0

    def bump(self, field: str) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)

    def as_dict(self) -> dict:
        return {"errors": self.errors, "traced": self.traced, "sampled_out": self.sampled_out, "capped": self.capped, "flush_timeouts": self.flush_timeouts}


class _SafeHandle:
    def __init__(self, inner: Any, stats: TraceStats):
        self._inner, self._stats = inner, stats

    def update(self, **attrs: Any) -> None:
        try:
            self._inner.update(**attrs)
        except Exception:  # noqa: BLE001: observability must never break an answer
            self._stats.bump("errors")


class SafeTrace:
    """Wraps one request trace: every call is guarded, exceptions are swallowed and counted."""

    def __init__(self, inner: Any, stats: TraceStats):
        self._inner, self._stats = inner, stats
        try:
            self.trace_id = inner.trace_id
        except Exception:  # noqa: BLE001
            self.trace_id = None
            stats.bump("errors")

    def _guard(self, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            self._stats.bump("errors")

    def _scoped(self, opener: Callable[[], Any]):
        cm, handle = None, _NoopHandle()
        try:
            cm = opener()
            handle = cm.__enter__()
        except Exception:  # noqa: BLE001
            self._stats.bump("errors")
            cm, handle = None, _NoopHandle()
        return cm, _SafeHandle(handle, self._stats)

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[SpanHandle]:
        cm, handle = self._scoped(lambda: self._inner.span(name, **attrs))
        try:
            yield handle
        finally:
            if cm is not None:
                self._guard(lambda: cm.__exit__(None, None, None))

    @contextmanager
    def generation(self, name: str, **attrs: Any) -> Iterator[SpanHandle]:
        cm, handle = self._scoped(lambda: self._inner.generation(name, **attrs))
        try:
            yield handle
        finally:
            if cm is not None:
                self._guard(lambda: cm.__exit__(None, None, None))

    def event(self, name: str, *, level: str = "DEFAULT", status_message: str | None = None, metadata: dict | None = None) -> None:
        self._guard(lambda: self._inner.event(name, level=level, status_message=status_message, metadata=metadata))

    def set_error(self, code: str, message: str, level: str = "ERROR") -> None:
        self._guard(lambda: self._inner.set_error(code, message, level))

    def end(self, *, output: Any = None, metadata: dict | None = None) -> None:
        self._guard(lambda: self._inner.end(output=output, metadata=metadata))


class SafeTracer:
    """The wrapper ``RagService`` always uses. A tracer that raises on every call changes nothing about an answer."""

    def __init__(self, inner: Any | None = None):
        self._inner = inner if inner is not None else NoopTracer()
        self.stats = getattr(inner, "stats", None) or TraceStats()

    @property
    def enabled(self) -> bool:
        return bool(getattr(self._inner, "enabled", True))

    def start_request(self, name: str, *, session_id: str | None = None, input: Any = None, metadata: dict | None = None) -> SafeTrace:
        try:
            trace = self._inner.start_request(name, session_id=session_id, input=input, metadata=metadata)
        except Exception:  # noqa: BLE001
            self.stats.bump("errors")
            trace = NoopTrace()
        return SafeTrace(trace, self.stats)

    def flush(self, timeout_s: float | None = None) -> None:
        try:
            self._inner.flush(timeout_s)
        except Exception:  # noqa: BLE001
            self.stats.bump("errors")


# ---- the fake (tests and UI development) --------------------------------------------------------------------------------------------
class _FakeHandle:
    def __init__(self, obs: dict):
        self._obs = obs

    def update(self, **attrs: Any) -> None:
        if self._obs["_raise"]:
            raise RuntimeError("fake tracer failure")
        for key in ("level", "status_message", "model"):
            if key in attrs:
                self._obs[key] = attrs.pop(key)
        self._obs["attrs"].update(attrs)


class FakeTrace:
    def __init__(self, tracer: FakeTracer, trace_id: str, root: dict):
        self._tracer, self.trace_id, self.observations = tracer, trace_id, [root]

    def _add(self, name: str, otype: str, parent: str, attrs: dict, **extra: Any) -> dict:
        if self._tracer.raise_on_call:
            raise RuntimeError("fake tracer failure")
        obs = {"name": name, "type": otype, "parent": parent, "attrs": dict(attrs), "level": extra.get("level", "DEFAULT"),
               "status_message": extra.get("status_message"), "ended": False, "_raise": self._tracer.raise_on_call}
        self.observations.append(obs)
        return obs

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[SpanHandle]:
        obs = self._add(name, attrs.pop("as_type", "span"), "rag.request", attrs)
        try:
            yield _FakeHandle(obs)
        finally:
            obs["ended"] = True

    @contextmanager
    def generation(self, name: str, **attrs: Any) -> Iterator[SpanHandle]:
        obs = self._add(name, "generation", "rag.request", attrs)
        try:
            yield _FakeHandle(obs)
        finally:
            obs["ended"] = True

    def event(self, name: str, *, level: str = "DEFAULT", status_message: str | None = None, metadata: dict | None = None) -> None:
        self._add(name, "event", "rag.request", {"metadata": metadata or {}}, level=level, status_message=status_message)["ended"] = True

    def set_error(self, code: str, message: str, level: str = "ERROR") -> None:
        if self._tracer.raise_on_call:
            raise RuntimeError("fake tracer failure")
        root = self.observations[0]
        root["level"], root["status_message"] = level, f"{code}: {message}"
        root["attrs"]["error_code"] = code

    def end(self, *, output: Any = None, metadata: dict | None = None) -> None:
        if self._tracer.raise_on_call:
            raise RuntimeError("fake tracer failure")
        root = self.observations[0]
        root["attrs"]["output"] = output
        root["attrs"].update(metadata or {})
        root["ended"] = True

    # convenience for assertions
    def names(self) -> list[str]:
        return [o["name"] for o in self.observations]

    def get(self, name: str) -> dict:
        return next(o for o in self.observations if o["name"] == name)

    def has(self, name: str) -> bool:
        return any(o["name"] == name for o in self.observations)


class FakeTracer:
    """Records everything it is given. ``raise_on_call=True`` makes every call raise (to prove the service fails open)."""

    enabled = True

    def __init__(self, *, raise_on_call: bool = False):
        self.raise_on_call, self.flushes = raise_on_call, 0
        self.traces: list[FakeTrace] = []

    def start_request(self, name: str, *, session_id: str | None = None, input: Any = None, metadata: dict | None = None) -> FakeTrace:
        if self.raise_on_call:
            raise RuntimeError("fake tracer failure")
        root = {"name": name, "type": "span", "parent": None, "attrs": {"input": input, "session_id": session_id, **(metadata or {})},
                "level": "DEFAULT", "status_message": None, "ended": False, "_raise": self.raise_on_call}
        trace = FakeTrace(self, f"fake-trace-{len(self.traces) + 1}", root)
        self.traces.append(trace)
        return trace

    def flush(self, timeout_s: float | None = None) -> None:
        if self.raise_on_call:
            raise RuntimeError("fake tracer failure")
        self.flushes += 1


# ---- the daily cap and the factory ---------------------------------------------------------------------------------------------------------------------
class DailyCap:
    """At most ``limit`` requests per UTC day, counted in memory (a restart resets it; it is a cost guard, not an accounting system)."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.time):
        self.limit, self._clock, self._count, self._lock = limit, clock, 0, threading.Lock()
        self._day: date | None = None

    def allow(self) -> bool:
        day = datetime.fromtimestamp(self._clock(), tz=timezone.utc).date()
        with self._lock:
            if day != self._day:
                self._day, self._count = day, 0
            if self._count >= self.limit:
                return False
            self._count += 1
            return True


EXPORTER_NAMES = ("langfuse", "otlp")


def configured_exporters(cfg: TracingConfig, env: dict | None = None) -> list:
    """The span exporters named in ``tracing.exporters`` that can be built now: ``langfuse`` only with both keys; ``otlp`` only with an
    OTEL_EXPORTER_OTLP_ENDPOINT or ..._TRACES_ENDPOINT (the OpenTelemetry SDK reads it itself). An unknown name is a configuration error."""
    unknown = [name for name in cfg.exporters if name not in EXPORTER_NAMES]
    if unknown:
        raise ValueError(f"tracing.exporters: unknown exporter(s) {unknown}; choose from {list(EXPORTER_NAMES)}")
    out = []
    if "langfuse" in cfg.exporters:
        from rag_core.langfuse_client import keys_present, langfuse_span_exporter

        if keys_present(env):
            out.append(langfuse_span_exporter(env))
    values = os.environ if env is None else env
    if "otlp" in cfg.exporters and any(values.get(n) for n in ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT")):
        from rag_core.otel_tracing import otlp_exporter

        out.append(otlp_exporter())
    return out


def build_tracer(cfg: TracingConfig, *, env: dict | None = None, exporters: Sequence | None = None, simple: bool = False,
                 rng: Callable[[], float] = random.random, clock: Callable[[], float] = time.time) -> Tracer:
    """``OtelTracer`` if ``cfg.enabled`` and there is at least one exporter (``exporters`` replaces the configured ones: tests pass an in-memory
    exporter, with ``simple=True`` for synchronous export); otherwise ``NoopTracer`` (and the OpenTelemetry SDK is never imported)."""
    if not cfg.enabled:
        return NoopTracer()
    exporters = configured_exporters(cfg, env) if exporters is None else list(exporters)
    if not exporters:
        return NoopTracer()
    from rag_core.otel_tracing import OtelTracer, build_provider

    return OtelTracer(cfg, provider=build_provider(exporters, simple=simple), rng=rng, clock=clock)
