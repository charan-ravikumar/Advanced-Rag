"""LLM gateway: timeouts, bounded retries with backoff + jitter, a circuit breaker per provider, and failover.

Contract of ``LLMGateway.stream(messages)`` (an iterator of ``Delta`` and one final ``StreamDone``):

* a provider call that fails BEFORE it yielded any text is retried on the same provider (only 429/5xx/timeouts/connection errors,
  at most ``max_attempts`` times, exponential backoff with jitter, honouring a server ``Retry-After`` up to ``max_delay_s``);
  4xx errors (auth, not found, bad request) are not retried; then the next provider is tried (failover);
* a provider that fails AFTER it yielded text is never retried and never replaced: ``MidStreamError`` is raised with the partial
  text. Splicing a second model's answer onto a half-written first one would produce text no model wrote;
* each provider has a circuit breaker: it opens after ``breaker_threshold`` consecutive failed calls, rejects calls for
  ``breaker_cooldown_s``, then lets ONE trial call through (half-open): success closes it, failure re-opens it;
* every attempt (provider, model, attempt number, latency, error class and kind, whether a first token had been seen) is recorded
  and returned with the result or attached to the raised error.

The per-call timeout is passed to the provider, which hands it to its SDK (httpx timeouts: connect and between-chunk read). The
gateway also stops starting new attempts after ``deadline_s`` in total. Import-safe: SDKs are imported inside the providers.
"""

from __future__ import annotations

import json
import os
import random
import string
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlsplit

from rag_core.errors import (
    BREAKER_KINDS,
    AllProvidersFailed,
    AnswerTooLong,
    MidStreamError,
    ProviderError,
)
from rag_core.schemas import AttemptRecord
from rag_core.snowflake_sql import SqlApi, ai_complete_body

# A reply that stops with finish_reason "length" and no visible text spent its whole output budget on reasoning. It is retried ONCE on the same
# provider with the cap multiplied (no backoff: nothing is wrong with the provider), up to the ceiling; a second one is "answer too long".
LENGTH_RETRY_FACTOR = 2
LENGTH_RETRY_MAX_OUTPUT_TOKENS = 4096  # twice the long-answer cap


@dataclass(frozen=True)
class Delta:
    text: str


@dataclass(frozen=True)
class Final:
    """The last item a provider yields: why it stopped and the token usage it reported (None when not reported)."""

    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None  # visible answer tokens PLUS reasoning ("thought") tokens
    reasoning_tokens: int | None = None  # the part of completion_tokens spent on reasoning, when the API reports it separately
    cached_tokens: int | None = None  # the part of prompt_tokens the provider reports as served by (for Claude on Snowflake: also written to) its prompt cache


@dataclass(frozen=True)
class StreamDone:
    """The last item the GATEWAY yields."""

    provider: str
    model: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    attempts: list = field(default_factory=list)
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None


class Provider(Protocol):
    name: str
    model: str

    def stream(self, messages: list[dict], *, timeout_s: float, max_output_tokens: int, temperature: float,
               response_schema: dict | None = None) -> Iterator[Delta | Final]:
        """Yield ``Delta`` text pieces, then one ``Final``. Raise ``ProviderError`` (typed) on any failure. With ``response_schema`` (a JSON
        schema) the provider must constrain its reply to it (structured output); the deltas are then pieces of the JSON text."""


class CircuitBreaker:
    """closed -> (threshold consecutive failures) -> open -> (cooldown) -> half-open (one trial) -> closed | open."""

    def __init__(self, threshold: int = 3, cooldown_s: float = 30.0, clock: Callable[[], float] = time.monotonic):
        if threshold < 1:
            raise ValueError("threshold must be >= 1")
        self.threshold, self.cooldown_s, self._clock = threshold, cooldown_s, clock
        self._lock = threading.Lock()
        self._failures, self._trial = 0, False
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            return "half_open" if self._clock() - self._opened_at >= self.cooldown_s else "open"

    def allow(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            if self._clock() - self._opened_at < self.cooldown_s:
                return False
            if self._trial:  # half-open: exactly one trial call at a time
                return False
            self._trial = True
            return True

    def record_success(self) -> None:
        with self._lock:
            self._failures, self._opened_at, self._trial = 0, None, False

    def record_failure(self) -> None:
        with self._lock:
            if self._opened_at is not None:  # the half-open trial failed: open again for a full cooldown
                self._opened_at, self._trial = self._clock(), False
                return
            self._failures += 1
            if self._failures >= self.threshold:
                self._opened_at = self._clock()

    def release(self) -> None:
        """A call ended without saying anything about the provider's health (a 400 about this request): free the trial slot."""
        with self._lock:
            self._trial = False


def as_provider_error(exc: BaseException) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    return ProviderError("other", f"{type(exc).__name__}", error_class=type(exc).__name__)  # class name only: never leak details


class LLMGateway:
    def __init__(self, providers: Sequence[Provider], *, timeout_s: float = 30.0, max_attempts: int = 3, base_delay_s: float = 0.5,
                 max_delay_s: float = 8.0, jitter: float = 0.5, deadline_s: float = 90.0, breaker_threshold: int = 3,
                 breaker_cooldown_s: float = 30.0, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, rng: Callable[[], float] = random.random):
        if not providers:
            raise ValueError("at least one provider is required")
        if len({p.name for p in providers}) != len(providers):
            raise ValueError("provider names must be unique")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.providers = list(providers)
        self.timeout_s, self.max_attempts, self.base_delay_s, self.max_delay_s = timeout_s, max_attempts, base_delay_s, max_delay_s
        self.jitter, self.deadline_s = jitter, deadline_s
        self._sleep, self._clock, self._rng = sleep, clock, rng
        self.breakers = {p.name: CircuitBreaker(breaker_threshold, breaker_cooldown_s, clock) for p in self.providers}

    @property
    def primary_model(self) -> str:
        """The model a request goes to when nothing is wrong (used in cache keys)."""
        return self.providers[0].model

    @property
    def primary_name(self) -> str:
        return self.providers[0].name

    @property
    def primary_reasoning_effort(self) -> str | None:
        """The reasoning effort the primary provider sends (None if it has none): recorded on every result and part of the cache key."""
        return getattr(self.providers[0], "reasoning_effort", None)

    def backoff_s(self, attempt: int, retry_after_s: float | None = None) -> float:
        """Delay before attempt ``attempt + 1``: base * 2^(attempt-1), capped, scaled by jitter in [1 - jitter, 1]."""
        delay = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        delay *= (1.0 - self.jitter) + self.jitter * self._rng()
        if retry_after_s:
            delay = max(delay, retry_after_s)
        return min(delay, self.max_delay_s)

    def stream(self, messages: list[dict], *, max_output_tokens: int = 700, temperature: float = 0.0,
               response_schema: dict | None = None) -> Iterator[Delta | StreamDone]:
        attempts: list[AttemptRecord] = []
        started = self._clock()
        length_seen = other_failure = False
        for provider in self.providers:
            breaker = self.breakers[provider.name]
            if not breaker.allow():
                attempts.append(AttemptRecord(provider=provider.name, model=provider.model, attempt=0, latency_ms=0.0,
                                              outcome="skipped_circuit_open", error_class="CircuitOpen"))
                continue
            last_error: ProviderError | None = None
            cap, length_retried = max_output_tokens, False
            for attempt in range(1, self.max_attempts + 1):
                if self._clock() - started >= self.deadline_s:
                    attempts.append(AttemptRecord(provider=provider.name, model=provider.model, attempt=attempt, latency_ms=0.0,
                                                  outcome="skipped_deadline", error_class="DeadlineExceeded"))
                    break
                parts: list[str] = []
                final: Final | None = None
                t0 = self._clock()
                stream = None
                try:
                    stream = provider.stream(messages, timeout_s=self.timeout_s, max_output_tokens=cap, temperature=temperature,
                                             **({"response_schema": response_schema} if response_schema is not None else {}))
                    for item in stream:
                        if isinstance(item, Delta):
                            if self._clock() - started >= self.deadline_s:  # a slow drip must not hold this thread past the total deadline
                                raise ProviderError("timeout", "the total deadline passed while the answer was streaming", error_class="DeadlineExceeded")
                            if item.text:
                                parts.append(item.text)
                                yield item
                        elif isinstance(item, Final):
                            final = item
                    if not parts:
                        if final is not None and final.finish_reason == "length":  # the budget went into reasoning: about the question, not the provider
                            raise ProviderError("length", "the output budget was spent before any text was written", error_class="LengthWithoutText")
                        raise ProviderError("other", "the provider returned no text", error_class="EmptyResponse")
                except Exception as exc:  # noqa: BLE001: classified below; GeneratorExit/KeyboardInterrupt pass through
                    err = as_provider_error(exc)
                    attempts.append(AttemptRecord(provider=provider.name, model=provider.model, attempt=attempt,
                                                  latency_ms=(self._clock() - t0) * 1000, outcome="error", error_class=err.error_class,
                                                  error_kind=err.kind, status=err.status, first_token_seen=bool(parts)))
                    if parts:  # text was already yielded: never retry, never fail over
                        self._count_failure(breaker, err)
                        raise MidStreamError(provider.name, provider.model, "".join(parts), err, attempts) from None
                    last_error = err
                    if err.kind == "length" and not length_retried and attempt < self.max_attempts and cap < LENGTH_RETRY_MAX_OUTPUT_TOKENS:
                        length_retried, cap = True, min(cap * LENGTH_RETRY_FACTOR, LENGTH_RETRY_MAX_OUTPUT_TOKENS)
                        continue
                    if err.retryable and attempt < self.max_attempts and err.error_class != "DeadlineExceeded":
                        self._sleep(self.backoff_s(attempt, err.retry_after_s))
                        continue
                    break
                except BaseException:  # the consumer closed the stream (the client left) or an interrupt: no verdict on the provider,
                    breaker.release()  # but a half-open trial slot must not stay taken, or the provider is refused until a restart
                    raise
                finally:
                    close = getattr(stream, "close", None)  # release the provider's connection also when we stop early
                    if close is not None:
                        close()
                attempts.append(AttemptRecord(provider=provider.name, model=provider.model, attempt=attempt,
                                              latency_ms=(self._clock() - t0) * 1000, outcome="ok", first_token_seen=True))
                breaker.record_success()
                final = final or Final()
                yield StreamDone(provider.name, provider.model, final.finish_reason, final.prompt_tokens, final.completion_tokens, attempts,
                                 reasoning_tokens=final.reasoning_tokens, cached_tokens=final.cached_tokens)
                return
            if last_error is not None:
                self._count_failure(breaker, last_error)
                length_seen, other_failure = length_seen or last_error.kind == "length", other_failure or last_error.kind != "length"
            else:
                breaker.release()
                other_failure = True
        if length_seen and not other_failure:
            raise AnswerTooLong(attempts)
        raise AllProvidersFailed(attempts)

    @staticmethod
    def _count_failure(breaker: CircuitBreaker, err: ProviderError) -> None:
        if err.kind in BREAKER_KINDS:
            breaker.record_failure()
        else:
            breaker.release()


# ---- providers (thin SDK wrappers, created lazily) --------------------------------------------------------------------

def _read_key(env_name: str) -> str:
    key = os.environ.get(env_name)
    if not key:
        raise ProviderError("auth", f"{env_name} is not set in the environment", error_class="MissingApiKey")
    return key


def _scrub(text: object, key: str | None) -> str:
    text = str(text)[:300]
    return text.replace(key, "[redacted]") if key else text


def _retry_after(headers) -> float | None:
    try:
        value = headers.get("retry-after") if headers is not None else None
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _kind_for_status(status: int) -> str:
    if status == 429:
        return "rate_limit"
    if status >= 500:
        return "server"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "not_found"
    if status in (400, 413, 422):
        return "bad_request"
    return "other"


# ---- Snowflake Cortex ---------------------------------------------------------------------------------------------------

SNOWFLAKE_URL_ENV, SNOWFLAKE_TOKEN_ENV = "SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT"
SNOWFLAKE_HOST_SUFFIXES = (".snowflakecomputing.com", ".snowflakecomputing.cn")
SNOWFLAKE_API_PATH = "/api/v2/cortex/v1"
# JSON Schema keywords that Claude's structured output rejects with a 400 (platform.claude.com, structured outputs, "JSON Schema limitations").
_UNSUPPORTED_SCHEMA_KEYS = frozenset({"maxItems", "uniqueItems", "minLength", "maxLength", "pattern", "minimum", "maximum", "exclusiveMinimum",
                                      "exclusiveMaximum", "multipleOf", "minProperties", "maxProperties"})


def strict_json_schema(schema: Any) -> Any:
    """A copy of ``schema`` in the strict subset: every object gets ``additionalProperties: false`` and lists all its properties as required, and
    the keywords the model rejects are removed (a removed ``maxItems`` is kept as words in ``description``). ``enum``, ``type``, ``required`` and
    ``minItems`` 0 or 1 stay. The input is not changed; the reply is still checked in code (rag_core/claims.py)."""
    if isinstance(schema, list):
        return [strict_json_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS or (key == "minItems" and value not in (0, 1)):
            continue
        if key in ("properties", "$defs", "definitions"):  # the keys of these maps are NAMES, never keywords
            out[key] = {name: strict_json_schema(sub) for name, sub in value.items()}
        elif key in ("enum", "required", "const"):
            out[key] = value
        else:
            out[key] = strict_json_schema(value)
    if "maxItems" in schema:
        out["description"] = " ".join(p for p in (schema.get("description"), f"At most {schema['maxItems']} items.") if p)
    if out.get("type") == "object":
        out["additionalProperties"] = False
        out["required"] = list(out.get("properties", {}))
    return out


def snowflake_base_url(account_url: str) -> str:
    """The OpenAI-compatible base URL of an account. Only an https Snowflake host is accepted, so the token can never be sent anywhere else."""
    text = account_url.strip()
    parts = urlsplit(text if "://" in text else f"https://{text}")
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or not host.endswith(SNOWFLAKE_HOST_SUFFIXES) or parts.username or parts.password or parts.port not in (None, 443):
        raise ProviderError("auth", f"{SNOWFLAKE_URL_ENV} must be https://<account>.snowflakecomputing.com", error_class="BadAccountUrl")
    return f"https://{host}{SNOWFLAKE_API_PATH}"


class SnowflakeProvider:
    """Claude (and other models) through Snowflake Cortex's OpenAI-compatible Chat Completions endpoint, with the ``openai`` SDK.

    Facts of that API that shape this class (docs.snowflake.com, Cortex REST API, read 2026-11-30):
    * ``response_format`` accepts only ``json_schema`` for Claude and is IGNORED by non-OpenAI, non-Claude models;
    * Claude replies carry NO ``finish_reason``, so it is inferred: ``length`` when the reported completion tokens reached the cap, ``stop``
      when the stream ended normally below it, ``None`` when no usage was reported;
    * Claude reports NO reasoning-token count (``reasoning_tokens`` stays None), and its ``cached_tokens`` counts cache reads AND writes;
    * there is no ``retry-after`` header; a throttled request can come back as HTTP 400; 402 means the budget is exceeded;
    * ``max_tokens`` is rejected: the cap is ``max_completion_tokens``.

    ``temperature`` is sent only with ``send_temperature=True``: Anthropic's own API rejects a non-default value on Claude 5.5, and whether
    Cortex accepts it is unverified. The SDK does not retry (``max_retries=0``): retries belong to the gateway. The account URL and the token
    are read from the environment at the first request and removed from error messages."""

    name = "snowflake"

    def __init__(self, model: str, *, send_temperature: bool = False, reasoning_effort: str | None = None,
                 client_factory: Callable[[str, str], object] | None = None):
        self.model, self.send_temperature, self.reasoning_effort = model, send_temperature, reasoning_effort
        self._client_factory, self._client = client_factory, None

    def _get_client(self):
        if self._client is None:
            base_url, token = snowflake_base_url(_read_key(SNOWFLAKE_URL_ENV)), _read_key(SNOWFLAKE_TOKEN_ENV)
            if self._client_factory is not None:
                self._client = self._client_factory(base_url, token)
            else:
                import openai

                self._client = openai.OpenAI(api_key=token, base_url=base_url, max_retries=0)
        return self._client

    def build_request(self, messages: list[dict], timeout_s: float, max_output_tokens: int, temperature: float, response_schema: dict | None = None) -> dict:
        request: dict[str, Any] = {"model": self.model, "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                                   "max_completion_tokens": max_output_tokens, "stream": True, "stream_options": {"include_usage": True},
                                   "timeout": timeout_s}
        if self.send_temperature:
            request["temperature"] = temperature
        if response_schema is not None:
            request["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "answer", "strict": True, "schema": strict_json_schema(response_schema)}}
        if self.reasoning_effort is not None:
            request["extra_body"] = {"reasoning": {"effort": self.reasoning_effort}}
        return request

    def stream(self, messages, *, timeout_s, max_output_tokens, temperature, response_schema=None):
        secrets = (os.environ.get(SNOWFLAKE_TOKEN_ENV), os.environ.get(SNOWFLAKE_URL_ENV))
        stream = None
        try:
            stream = self._get_client().chat.completions.create(
                **self.build_request(messages, timeout_s, max_output_tokens, temperature, response_schema))
            finish, usage = None, None
            for chunk in stream:
                usage = getattr(chunk, "usage", None) or usage
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                finish = getattr(choices[0], "finish_reason", None) or finish
                text = getattr(getattr(choices[0], "delta", None), "content", None)
                if text:
                    yield Delta(text)
            completion = getattr(usage, "completion_tokens", None)
            reason = _normalise_finish(finish)
            if reason is None and completion is not None:
                reason = "length" if completion >= max_output_tokens else "stop"
            yield Final(reason, getattr(usage, "prompt_tokens", None), completion,
                        getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
                        getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None))
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self._convert(exc, *secrets) from None
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()

    @staticmethod
    def _convert(exc: BaseException, token: str | None, url: str | None) -> ProviderError:
        name = type(exc).__name__
        message = _scrub(_scrub(exc, token), url)
        host = urlsplit(url if url and "://" in url else f"https://{url or ''}").hostname
        message = _scrub(message, host)
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            kind = _kind_for_status(status)
            if status == 400 and "throttled" in message.lower():  # Cortex reports some throttling as a 400
                kind = "rate_limit"
            if status == 402:
                kind = "quota"
            response = getattr(exc, "response", None)
            return ProviderError(kind, message, status=status, retry_after_s=_retry_after(getattr(response, "headers", None)), error_class=name)
        lowered = name.lower()
        if "timeout" in lowered or isinstance(exc, TimeoutError):
            return ProviderError("timeout", message, error_class=name)
        if any(w in lowered for w in ("connect", "network", "protocol", "remoteclose", "readerror")) or isinstance(exc, OSError):
            return ProviderError("connection", message, error_class=name)
        return ProviderError("other", name, error_class=name)


class SnowflakeSqlProvider:
    """Snowflake's AI_COMPLETE function over the SQL API: the route for accounts whose Cortex REST endpoint is closed (HTTP 403), and for
    models that are SQL-only.

    Facts that shape this class (docs.snowflake.com and live probes on 2026-11-30):
    * NOT streamed: the whole reply arrives as one ``Delta``, so the first token comes when the answer is complete;
    * AI_COMPLETE takes ONE prompt string, so the system message and the user message are joined. The model therefore gets no separate system
      role; the escaping of untrusted text (rag_core/prompts.py) is unchanged;
    * a structured reply that hits the output limit comes back as NULL with no usage: reported as ``length``, so the gateway retries once with
      a larger cap;
    * no finish reason (inferred: ``length`` when completion tokens reached the cap, else ``stop``) and no reasoning-token count;
    * structured output is constrained by ``response_format`` built from ``strict_json_schema``;
    * Snowflake SORTS the keys of the schema, so the model would write ``claims`` before it has decided ``status`` and ``citations`` before the
      claim's text. That produced placeholder replies (a claim "x" quoting "x"). ``wire_schema`` therefore prefixes the keys on the wire so that
      sorted order IS the declared order, and the reply's keys are mapped back;

    A warehouse comes from the user's default unless ``SNOWFLAKE_WAREHOUSE`` is set."""

    name = "snowflake_sql"

    def __init__(self, model: str, *, api_factory: Callable[[str, str], Any] | None = None):
        self.model, self.reasoning_effort = model, None
        self._api_factory, self._api = api_factory, None
        self.batcher = None  # a ``MicroBatcher`` (offline evaluation only): requests are then answered in batch statements

    def _get_api(self):
        if self._api is None:
            base_url, token = snowflake_base_url(_read_key(SNOWFLAKE_URL_ENV)), _read_key(SNOWFLAKE_TOKEN_ENV)
            if self._api_factory is not None:
                self._api = self._api_factory(base_url, token)
            else:
                self._api = SqlApi(base_url, token)
        return self._api

    def stream(self, messages, *, timeout_s, max_output_tokens, temperature, response_schema=None):
        schema = None if response_schema is None else wire_schema(strict_json_schema(response_schema))
        prompt = "\n\n".join(m["content"] for m in messages)
        parameters = {"temperature": temperature, "max_tokens": max_output_tokens}
        if self.batcher is not None:
            cell = self.batcher.complete(self.model, prompt, parameters, schema)
        else:
            body = ai_complete_body(self.model, prompt, parameters, schema, timeout_s=timeout_s, warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"))
            cell = self._get_api().first_cell(body, timeout_s=timeout_s)
        if cell is None:
            if schema is not None:
                raise ProviderError("length", "no structured reply: the output limit was probably reached", error_class="NullStructuredReply")
            raise ProviderError("other", "AI_COMPLETE returned NULL", error_class="NullReply")
        try:
            text, usage = parse_ai_complete(cell, response_schema)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise ProviderError("other", "AI_COMPLETE returned an unexpected shape", error_class=type(exc).__name__) from None
        if text:
            yield Delta(text)
        completion = usage.get("completion_tokens")
        finish = None if completion is None else ("length" if completion >= max_output_tokens else "stop")
        yield Final(finish, usage.get("prompt_tokens"), completion, None, usage.get("prompt_cache_tokens"))


def _wire_names(properties: dict) -> dict[str, str]:
    """``{declared name: name on the wire}``: unchanged when the declared order is already sorted, else prefixed "a_", "b_", ... ."""
    names = list(properties)
    if names == sorted(names):
        return {n: n for n in names}
    return {n: f"{string.ascii_lowercase[i]}_{n}" for i, n in enumerate(names)}


def wire_schema(schema: Any) -> Any:
    """A copy of a (strict) schema whose object keys sort in their declared order (see ``SnowflakeSqlProvider``)."""
    if isinstance(schema, list):
        return [wire_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: v if k in ("enum", "const", "required", "properties") else wire_schema(v) for k, v in schema.items()}
    if "properties" in schema:
        names = _wire_names(schema["properties"])
        out["properties"] = {names[n]: wire_schema(sub) for n, sub in schema["properties"].items()}
        if "required" in schema:
            out["required"] = [names.get(n, n) for n in schema["required"]]
    return out


def from_wire(value: Any, schema: Any) -> Any:
    """``value`` (a reply that followed ``wire_schema(schema)``) with the declared key names, in the declared order. A reply that already
    uses the declared names is only re-ordered; unknown keys are kept."""
    if isinstance(value, dict) and isinstance(schema, dict):
        properties = schema.get("properties", {})
        out, used = {}, set()
        for name, wire in _wire_names(properties).items():
            key = wire if wire in value else name
            if key in value:
                out[name] = from_wire(value[key], properties[name])
                used.add(key)
        return out | {k: v for k, v in value.items() if k not in used}
    if isinstance(value, list) and isinstance(schema, dict):
        return [from_wire(v, schema.get("items")) for v in value]
    return value


def parse_ai_complete(cell: str, response_schema: dict | None) -> tuple[str, dict]:
    """``(reply text, usage)`` from the result of ``AI_COMPLETE(..., show_details => TRUE)``."""
    data = json.loads(cell)
    usage = data.get("usage") or {}
    if response_schema is not None:
        output = data["structured_output"][0]["raw_message"]
        if isinstance(output, str):
            return output, usage
        return json.dumps(from_wire(output, response_schema), ensure_ascii=False), usage
    return data["choices"][0]["messages"], usage


def _normalise_finish(reason) -> str | None:
    """'stop' | 'length' | other lower-case string | None."""
    if reason is None:
        return None
    text = str(getattr(reason, "name", reason)).lower()
    return {"max_tokens": "length"}.get(text, text)


def build_gateway(cfg) -> LLMGateway:
    """The production gateway from a ``RagConfig``: providers in the configured order (first = primary), created lazily, keys from
    the environment at the first request. Nothing is contacted here."""
    makers: dict[str, Callable[[], Provider]] = {
              "snowflake": lambda: SnowflakeProvider(cfg.snowflake_model, send_temperature=cfg.snowflake_send_temperature,
                                                     reasoning_effort=cfg.snowflake_reasoning_effort),
              "snowflake_sql": lambda: SnowflakeSqlProvider(cfg.snowflake_model)}
    unknown = [n for n in cfg.providers if n not in makers]
    if unknown:
        raise ValueError(f"unknown provider(s) {unknown}; choose from {sorted(makers)}")
    return LLMGateway([makers[n]() for n in cfg.providers], timeout_s=cfg.timeout_s, max_attempts=cfg.max_attempts,
                      breaker_threshold=cfg.breaker_threshold, breaker_cooldown_s=cfg.breaker_cooldown_s)
