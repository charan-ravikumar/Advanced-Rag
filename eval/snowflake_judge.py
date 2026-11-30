"""The offline judge through Snowflake's SQL function AI_COMPLETE, called over the SQL API (``POST /api/v2/statements``).

The judge model is only offered through SQL, so it does not use the gateway. ``build_snowflake_raw(settings)`` returns the
``raw(prompt, response_model) -> RawJudgeResult`` callable that ``eval/judge_core.py::CachingJudge`` wraps (caching, retries, quota errors).

* The prompt and the model id are BOUND values, never spliced into the SQL. Only the response schema (written by this project's code) is
  rendered as a SQL constant, because AI_COMPLETE requires a constant there.
* ``model_parameters`` carries temperature and max_tokens (AI_COMPLETE has no thinking setting).
* With a ``batcher`` (``rag_core.snowflake_sql.MicroBatcher``) concurrent judge calls share batch statements.
* Credentials: ``SNOWFLAKE_ACCOUNT_URL`` and ``SNOWFLAKE_PAT`` from the environment, only an https Snowflake host, scrubbed from errors.
* A warehouse is taken from the user's ``DEFAULT_WAREHOUSE`` unless ``SNOWFLAKE_WAREHOUSE`` names one."""

from __future__ import annotations

import asyncio
import json
import os

from eval.judge_core import (
    JudgeError,
    JudgeQuotaExhausted,
    JudgeRateLimited,
    JudgeSettings,
    RawJudgeResult,
)
from rag_core.errors import ProviderError
from rag_core.gateway import SNOWFLAKE_TOKEN_ENV, SNOWFLAKE_URL_ENV, snowflake_base_url
from rag_core.snowflake_sql import SqlApi, ai_complete_body


def inline_schema(schema: dict) -> dict:
    """A pydantic JSON schema with ``$ref`` inlined, ``title``/``default`` removed and objects closed."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
        out = {}
        for key, value in node.items():
            if key in ("title", "default", "$defs"):
                continue
            out[key] = {name: walk(sub) for name, sub in value.items()} if key == "properties" else walk(value)
        if out.get("type") == "object":
            out["additionalProperties"] = False
            out["required"] = list(out.get("properties", {}))
        return out

    return walk(schema)


def parse_result(cell: str) -> RawJudgeResult:
    """The one result cell of an ``AI_COMPLETE(..., show_details => TRUE)`` query with a response schema."""
    data = json.loads(cell)
    output = data.get("structured_output")
    if isinstance(output, list):
        output = output[0].get("raw_message", output[0]) if output else None
    if output is None:
        output = (data.get("choices") or [{}])[0].get("messages")
    usage = data.get("usage") or {}
    text = output if isinstance(output, str) else ("" if output is None else json.dumps(output))
    return RawJudgeResult(text=text, prompt_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                          thinking_tokens=None, finish_reason=None)


def build_snowflake_raw(settings: JudgeSettings, *, api: SqlApi | None = None, timeout_s: float = 150.0, batcher=None):
    """``async raw(prompt, response_model) -> RawJudgeResult`` for ``eval/judge_core.py::CachingJudge``."""
    if api is None and batcher is None:
        url, token = os.environ.get(SNOWFLAKE_URL_ENV), os.environ.get(SNOWFLAKE_TOKEN_ENV)
        if not url or not token:
            raise JudgeError(f"{SNOWFLAKE_URL_ENV} and {SNOWFLAKE_TOKEN_ENV} must be set")
        api = SqlApi(snowflake_base_url(url), token)

    def call(prompt: str, schema: dict) -> RawJudgeResult:
        parameters = {"temperature": settings.temperature, "max_tokens": settings.max_output_tokens}
        try:
            if batcher is not None:
                cell = batcher.complete(settings.model, prompt, parameters, schema)
            else:
                body = ai_complete_body(settings.model, prompt, parameters, schema, timeout_s=timeout_s, warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"))
                cell = api.first_cell(body, timeout_s=timeout_s)
        except ProviderError as exc:
            if exc.kind == "quota":
                raise JudgeQuotaExhausted("Snowflake reports that the model budget is exceeded") from None
            if exc.retryable:
                raise JudgeRateLimited(10.0) from None
            raise JudgeError(f"{exc.error_class} (HTTP {exc.status}): {exc}") from None
        if cell is None:
            raise JudgeError("AI_COMPLETE returned NULL (the output limit was probably reached)")
        return parse_result(cell)

    async def raw(prompt: str, response_model) -> RawJudgeResult:
        return await asyncio.to_thread(call, prompt, inline_schema(response_model.model_json_schema()))

    return raw
