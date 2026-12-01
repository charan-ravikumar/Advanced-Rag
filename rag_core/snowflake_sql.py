"""A minimal client of Snowflake's SQL API (``POST /api/v2/statements``) for the AI_COMPLETE function. Import-safe (httpx is imported lazily).

Used by ``rag_core/gateway.py::SnowflakeSqlProvider`` (answers) and ``eval/snowflake_judge.py`` (the offline judge). Values that come from
users or documents are always BOUND parameters; only constants written by this code (model parameters, response schemas) are rendered into SQL.
The caller supplies the account base URL (already checked to be an https Snowflake host) and the token; this module reads no environment."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

from rag_core import metrics
from rag_core.errors import ProviderError

POLL_SECONDS = 1.0


def sql_constant(value: Any) -> str:
    """``value`` (dicts, lists, strings, numbers, booleans) as a Snowflake semi-structured constant."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{sql_constant(str(k))}: {sql_constant(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(sql_constant(v) for v in value) + "]"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    raise TypeError(f"cannot render {type(value).__name__} as a SQL constant")


def ai_complete_body(model: str, prompt: str, parameters: dict, schema: dict | None, *, timeout_s: float, warehouse: str | None = None) -> dict:
    """The request body of one AI_COMPLETE call with ``show_details`` (so that usage is returned)."""
    arguments = ["model => ?", "prompt => ?", f"model_parameters => {sql_constant(parameters)}"]
    if schema is not None:
        arguments.append(f"response_format => {sql_constant({'type': 'json', 'schema': schema})}")
    arguments.append("show_details => TRUE")
    body: dict[str, Any] = {"statement": f"SELECT AI_COMPLETE({', '.join(arguments)})", "timeout": max(1, int(timeout_s)),
                            "bindings": {"1": {"type": "TEXT", "value": model}, "2": {"type": "TEXT", "value": prompt}}}
    if warehouse:
        body["warehouse"] = warehouse
    return body


def ai_complete_batch_body(model: str, prompts: Sequence[str], parameters: dict, schema: dict | None, *, timeout_s: float,
                           warehouse: str | None = None) -> dict:
    """One statement answering MANY prompts: the prompts travel as ONE bound JSON array; each result row is ``(index, result)``. All rows share
    the model, the parameters and the response schema. A row that fails inside AI_COMPLETE comes back as NULL."""
    arguments = ["model => ?", "prompt => f.value::string", f"model_parameters => {sql_constant(parameters)}"]
    if schema is not None:
        arguments.append(f"response_format => {sql_constant({'type': 'json', 'schema': schema})}")
    arguments.append("show_details => TRUE")
    body: dict[str, Any] = {"statement": f"SELECT f.index, AI_COMPLETE({', '.join(arguments)}) FROM TABLE(FLATTEN(INPUT => PARSE_JSON(?))) f",
                            "timeout": max(1, int(timeout_s)),
                            "bindings": {"1": {"type": "TEXT", "value": model}, "2": {"type": "TEXT", "value": json.dumps(list(prompts))}}}
    if warehouse:
        body["warehouse"] = warehouse
    return body


def kind_for_status(status: int, message: str) -> str:
    text = message.lower()
    if status == 429 or (status in (400, 422) and "throttl" in text):
        return "rate_limit"
    if status >= 500:
        return "server"
    if status == 402 or "budget exceeded" in text:
        return "quota"
    if status in (401, 403):
        return "auth"
    if status == 404 or "unknown model" in text or "is unavailable" in text:
        return "not_found"
    if status in (400, 408, 413, 422):
        return "timeout" if status == 408 else "bad_request"
    return "other"


class SqlApi:
    def __init__(self, base_url: str, token: str, *, client_factory: Callable[[str, dict], Any] | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic, query_tag: str | None = None):
        self.query_tag = query_tag  # shows up in Snowflake's usage history, so a run's billed credits can be looked up
        parts = urlsplit(base_url)
        self._host, self._token = parts.hostname or "", token
        self._base = f"{parts.scheme}://{self._host}"
        self._client_factory, self._client = client_factory, None
        self._sleep, self._clock = sleep, clock

    def _get_client(self):
        if self._client is None:
            headers = {"Authorization": f"Bearer {self._token}", "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
                       "Content-Type": "application/json", "Accept": "application/json", "User-Agent": "advrag/1.0"}
            if self._client_factory is not None:
                self._client = self._client_factory(self._base, headers)
            else:
                import httpx

                self._client = httpx.Client(base_url=self._base, headers=headers)
        return self._client

    def scrub(self, text: object) -> str:
        out = str(text)[:300]
        for secret, label in ((self._token, "[redacted]"), (self._host, "[account]")):
            out = out.replace(secret, label) if secret else out
        return out

    @metrics.dependency("snowflake")
    def rows(self, body: dict, *, timeout_s: float, info: dict | None = None) -> list[list]:
        """Run the statement and return ALL rows (every result partition). Raises a typed, scrubbed ``ProviderError``. ``info`` (if given)
        receives the ``statement_handle``."""
        if self.query_tag:
            body = body | {"parameters": {**body.get("parameters", {}), "query_tag": self.query_tag}}
        started = self._clock()
        reply = self._request("post", "/api/v2/statements", timeout_s, json=body)
        while reply[0] == 202:  # still running: poll until the deadline
            if self._clock() - started >= timeout_s:
                raise ProviderError("timeout", "the statement did not finish in time", error_class="StatementTimeout")
            self._sleep(POLL_SECONDS)
            reply = self._request("get", f"/api/v2/statements/{reply[1]['statementHandle']}", timeout_s)
        payload = self._checked(reply)
        if info is not None:
            info["statement_handle"] = payload.get("statementHandle")
        rows = list(payload.get("data") or [])
        partitions = len((payload.get("resultSetMetaData") or {}).get("partitionInfo") or [])
        for i in range(1, partitions):  # a large result is split; the first part came with the reply
            part = self._checked(self._request("get", f"/api/v2/statements/{payload['statementHandle']}?partition={i}", timeout_s))
            rows += part.get("data") or []
        return rows

    def first_cell(self, body: dict, *, timeout_s: float) -> str | None:
        """The first cell of the first row (None if it is NULL)."""
        rows = self.rows(body, timeout_s=timeout_s)
        if not rows:
            raise ProviderError("other", "the query returned no row", error_class="NoRow")
        return rows[0][0]

    def _request(self, method: str, path: str, timeout_s: float, **kw) -> tuple[int, dict]:
        try:
            reply = getattr(self._get_client(), method)(path, timeout=timeout_s, **kw)
            status = reply.status_code
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001: a transport failure
            name = type(exc).__name__
            kind = "timeout" if "timeout" in name.lower() else "connection" if any(w in name.lower() for w in ("connect", "network", "protocol", "read")) else "other"
            raise ProviderError(kind, self.scrub(exc), error_class=name) from None
        try:
            payload = reply.json()
        except (ValueError, json.JSONDecodeError):
            payload = {}
        return status, payload

    def _checked(self, reply: tuple[int, dict]) -> dict:
        status, payload = reply
        if status != 200:
            message = self.scrub(payload.get("message", ""))
            raise ProviderError(kind_for_status(status, message), message, status=status, error_class="SnowflakeSqlError")
        return payload


def reply_usage(cell: str | None) -> dict | None:
    """The token counts of one ``AI_COMPLETE(..., show_details => TRUE)`` result, exactly as Cortex reports them (whatever the keys, so that
    cached or reasoning counts are kept when a model reports them). None when the row is NULL or reports no usage."""
    try:
        usage = json.loads(cell or "")["usage"]
        return {str(k): v for k, v in usage.items() if isinstance(v, (int, float, dict))} or None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


class MicroBatcher:
    """Collects concurrent AI_COMPLETE requests into batch statements (offline use: evaluation).

    ``complete(...)`` blocks the calling thread until its row is back. Requests with the same model, parameters and schema are sent together,
    as soon as ``max_batch`` are waiting or the oldest has waited ``window_s``. A failed statement fails every request in it (the caller's
    retry then sends them again). ``on_statement(record)`` is called once per statement, for run logs."""

    def __init__(self, api: SqlApi, *, max_batch: int = 48, window_s: float = 1.0, statements: int = 3, timeout_s: float = 300.0,
                 warehouse: str | None = None, on_statement: Callable[[dict], None] | None = None, clock: Callable[[], float] = time.monotonic):
        if max_batch < 1:
            raise ValueError("max_batch must be >= 1")
        self.api, self.max_batch, self.window_s, self.timeout_s, self.warehouse = api, max_batch, window_s, timeout_s, warehouse
        self.on_statement, self._clock = on_statement, clock
        self._pool = ThreadPoolExecutor(max_workers=statements)
        self._pending: dict[str, list[tuple[float, str, Future]]] = {}
        self._groups: dict[str, tuple[str, dict, dict | None]] = {}
        self._wake = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._dispatch, daemon=True)
        self._thread.start()

    def complete(self, model: str, prompt: str, parameters: dict, schema: dict | None) -> str | None:
        key = json.dumps([model, parameters, schema])
        future: Future = Future()
        with self._wake:
            if self._closed:
                raise ProviderError("other", "the batcher is closed", error_class="BatcherClosed")
            self._groups[key] = (model, parameters, schema)
            self._pending.setdefault(key, []).append((self._clock(), prompt, future))
            self._wake.notify()
        return future.result()

    def close(self) -> None:
        with self._wake:
            self._closed = True
            self._wake.notify()
        self._thread.join()
        self._pool.shutdown(wait=True)

    def _dispatch(self) -> None:
        while True:
            with self._wake:
                now, ready = self._clock(), []
                for key, waiting in self._pending.items():
                    while waiting and (len(waiting) >= self.max_batch or now - waiting[0][0] >= self.window_s or self._closed):
                        ready.append((key, waiting[: self.max_batch]))
                        del waiting[: self.max_batch]
                if not ready:
                    if self._closed:
                        return
                    self._wake.wait(timeout=self.window_s / 4 if any(self._pending.values()) else None)
                    continue
            for key, batch in ready:
                self._pool.submit(self._run, self._groups[key], batch)

    def _run(self, group: tuple[str, dict, dict | None], batch: list) -> None:
        model, parameters, schema = group
        started = self._clock()
        info: dict[str, Any] = {}
        try:
            body = ai_complete_batch_body(model, [p for _, p, _ in batch], parameters, schema, timeout_s=self.timeout_s, warehouse=self.warehouse)
            cells = {int(row[0]): row[1] for row in self.api.rows(body, timeout_s=self.timeout_s, info=info)}
            missing = [i for i in range(len(batch)) if i not in cells]
            if missing:
                raise ProviderError("other", f"{len(missing)} rows are missing from the batch result", error_class="MissingRows")
        except Exception as exc:  # noqa: BLE001: every waiting caller must be released
            error = exc if isinstance(exc, ProviderError) else ProviderError("other", type(exc).__name__, error_class=type(exc).__name__)
            self._record(model, len(batch), started, info, error=error)
            for _, _, future in batch:
                future.set_exception(ProviderError(error.kind, str(error), status=error.status, error_class=error.error_class))
            return
        self._record(model, len(batch), started, info, null_rows=sum(v is None for v in cells.values()),
                     usage=[reply_usage(cells[i]) for i in range(len(batch))])
        for i, (_, _, future) in enumerate(batch):
            future.set_result(cells[i])

    def _record(self, model: str, rows: int, started: float, info: dict, *, null_rows: int = 0, error: ProviderError | None = None,
                usage: list | None = None) -> None:
        if self.on_statement is None:
            return
        try:
            self.on_statement({"model": model, "rows": rows, "seconds": round(self._clock() - started, 3), "statement_handle": info.get("statement_handle"),
                               "null_rows": null_rows, "usage": usage, "error": None if error is None else error.error_class,
                               "error_kind": None if error is None else error.kind})
        except Exception:  # noqa: BLE001: a logging fault must not fail the batch
            pass
