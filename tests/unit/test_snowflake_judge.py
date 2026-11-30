"""eval/snowflake_judge.py with a fake SQL API: no network, no real credential."""

import asyncio
import json

import pytest
from pydantic import BaseModel

from eval.judge_core import JudgeError, JudgeQuotaExhausted, JudgeRateLimited, JudgeSettings
from eval.snowflake_judge import build_snowflake_raw, inline_schema
from rag_core.errors import ProviderError


class Item(BaseModel):
    supported: bool


class Verdict(BaseModel):
    items: list[Item]


class Api:
    def __init__(self, step):
        self.step, self.bodies = step, []

    def first_cell(self, body, *, timeout_s):
        self.bodies.append(body)
        if isinstance(self.step, BaseException):
            raise self.step
        return self.step


def judge(step):
    api = Api(step)
    raw = build_snowflake_raw(JudgeSettings(model="gemini-4-argon", max_output_tokens=500), api=api)
    return asyncio.run(raw("PROMPT", Verdict)), api


def test_the_judge_sends_bound_values_and_a_closed_schema_and_reads_usage():
    cell = json.dumps({"structured_output": [{"raw_message": {"items": [{"supported": True}]}}], "usage": {"prompt_tokens": 5, "completion_tokens": 7}})
    reply, api = judge(cell)
    assert Verdict.model_validate_json(reply.text).items[0].supported and (reply.prompt_tokens, reply.output_tokens) == (5, 7)
    body = api.bodies[0]
    assert body["bindings"]["2"]["value"] == "PROMPT" and "PROMPT" not in body["statement"] and "'max_tokens': 500" in body["statement"]
    assert "$ref" not in body["statement"] and "'additionalProperties': FALSE" in body["statement"]


def test_the_inlined_schema_has_no_references_or_titles():
    text = json.dumps(inline_schema(Verdict.model_json_schema()))
    assert "$ref" not in text and "$defs" not in text and '"title"' not in text


@pytest.mark.parametrize("step,expected", [
    (ProviderError("quota", "x", status=402), JudgeQuotaExhausted), (ProviderError("rate_limit", "x", status=429), JudgeRateLimited),
    (ProviderError("auth", "x", status=403), JudgeError), (None, JudgeError)])
def test_failures_map_to_the_judge_exceptions(step, expected):
    with pytest.raises(expected):
        judge(step)
