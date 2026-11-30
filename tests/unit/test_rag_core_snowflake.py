"""The Snowflake providers (SQL API and Cortex REST) with fake transports: no network, no real credential."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from rag_core.cache import InMemoryTTLCache, is_cacheable
from rag_core.claims import StreamRenderer, answer_schema, parse_answer
from rag_core.config import RagConfig
from rag_core.errors import ProviderError
from rag_core.gateway import (
    Delta,
    Final,
    SnowflakeProvider,
    SnowflakeSqlProvider,
    build_gateway,
    from_wire,
    snowflake_base_url,
    strict_json_schema,
    wire_schema,
)
from rag_core.service import RagService
from rag_core.snowflake_sql import SqlApi, ai_complete_body, sql_constant
from rag_core.tracing import cost_details, redact_keys
from tests.unit.rag_core_fakes import FakeClock, FakeRetriever, answer_json
from tests.unit.test_rag_core_service import done_of, events

HOST = "org-acct.snowflakecomputing.com"
TOKEN = "eyJraWQiOiIxMjM0NTYifQ.eyJwIjoiMTIzNDU2Nzg5MCJ9.c2lnbmF0dXJlLXZhbHVl"
MESSAGES = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
REPLY = answer_json(("Attention weighs the tokens.", ["S1"]))


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT_URL", f"https://{HOST}")
    monkeypatch.setenv("SNOWFLAKE_PAT", TOKEN)
    monkeypatch.delenv("SNOWFLAKE_WAREHOUSE", raising=False)


# ---- strict schema and account URL ------------------------------------------------------------------------------------

def test_the_strict_schema_closes_every_object_drops_rejected_keywords_and_leaves_the_input_alone():
    original = answer_schema(["S1", "S2"])
    before = json.dumps(original)
    strict = strict_json_schema(original)
    assert json.dumps(original) == before
    claim = strict["properties"]["claims"]["items"]
    citation = claim["properties"]["citations"]["items"]
    for node in (strict, claim, citation):
        assert node["additionalProperties"] is False and node["required"] == list(node["properties"])
    assert "maxItems" not in strict["properties"]["claims"] and "At most 10 items." in strict["properties"]["claims"]["description"]
    assert claim["properties"]["citations"]["minItems"] == 1 and citation["properties"]["source"]["enum"] == ["S1", "S2"]


def test_a_property_named_like_a_keyword_survives_and_a_large_min_items_does_not():
    strict = strict_json_schema({"type": "object", "properties": {"pattern": {"type": "string", "maxLength": 3},
                                                                  "xs": {"type": "array", "items": {"type": "string"}, "minItems": 2}}})
    assert set(strict["properties"]) == {"pattern", "xs"} and "maxLength" not in strict["properties"]["pattern"]
    assert "minItems" not in strict["properties"]["xs"]


@pytest.mark.parametrize("url", [f"https://{HOST}", HOST, f"https://{HOST}/", f"https://{HOST}/some/path"])
def test_the_account_url_is_normalised_to_the_cortex_base_url(url):
    assert snowflake_base_url(url) == f"https://{HOST}/api/v2/cortex/v1"


@pytest.mark.parametrize("url", [f"http://{HOST}", "https://evil.example.com", f"https://{HOST}.evil.com", f"https://user:pw@{HOST}", f"https://{HOST}:8443"])
def test_a_url_that_is_not_an_https_snowflake_host_is_refused_so_the_token_goes_nowhere_else(url):
    with pytest.raises(ProviderError) as exc:
        snowflake_base_url(url)
    assert exc.value.kind == "auth" and "evil" not in str(exc.value)


def test_json_web_tokens_are_redacted_from_traced_text():
    assert TOKEN not in redact_keys(f"Authorization: Bearer {TOKEN}")


# ---- the SQL provider -------------------------------------------------------------------------------------------------

class Reply:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        return self._payload


class FakeHttp:
    def __init__(self, script):
        self.script, self.posts, self.gets = list(script), [], []

    def _next(self):
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, BaseException):
            raise step
        return step

    def post(self, path, json=None, timeout=None):
        self.posts.append((path, json, timeout))
        return self._next()

    def get(self, path, timeout=None):
        self.gets.append(path)
        return self._next()


def cell(output, *, completion=9, cached=None, structured=True):
    usage = {"prompt_tokens": 30, "completion_tokens": completion, "total_tokens": 30 + completion}
    if cached is not None:
        usage["prompt_cache_tokens"] = cached
    body = {"structured_output": [{"raw_message": output, "type": "json"}]} if structured else {"choices": [{"messages": output}]}
    return Reply(200, {"data": [[json.dumps(body | {"usage": usage, "model": "claude-sonnet-5-5"})]]})


def sorted_reply():
    """What the SQL route really returns: wire names (prefixed so that sorting keeps the declared order), sorted."""
    reply = json.loads(REPLY)
    wired = {"a_status": reply["status"], "b_claims": [{"a_text": c["text"], "b_citations": [{"a_source": s["source"], "b_quote": s["quote"]}
             for s in c["citations"]]} for c in reply["claims"]]}
    return cell(json.loads(json.dumps(wired, sort_keys=True)))


def sql_provider(script):
    http = FakeHttp(script)
    provider = SnowflakeSqlProvider("claude-sonnet-5-5", api_factory=lambda base, token: SqlApi(base, token, client_factory=lambda b, h: http, sleep=lambda s: None))
    return provider, http


def run(provider, schema=None, cap=100):
    return list(provider.stream(MESSAGES, timeout_s=30, max_output_tokens=cap, temperature=0.0, response_schema=schema))


def test_sql_sends_bound_model_and_prompt_the_strict_schema_and_reports_usage():
    provider, http = sql_provider([cell(json.loads(REPLY), cached=12)])
    delta, final = run(provider, answer_schema(["S1"]))
    path, body, _ = http.posts[0]
    assert path == "/api/v2/statements" and body["bindings"]["1"]["value"] == "claude-sonnet-5-5" and body["bindings"]["2"]["value"] == "SYS\n\nUSER"
    assert "SYS" not in body["statement"] and "'additionalProperties': FALSE" in body["statement"] and "show_details => TRUE" in body["statement"]
    assert "'temperature': 0.0" in body["statement"] and "'max_tokens': 100" in body["statement"] and "warehouse" not in body
    assert json.loads(delta.text) == json.loads(REPLY)  # a reply under the declared names parses too
    assert final == Final("stop", 30, 9, None, 12)  # no reasoning count exists on this route: it is never invented


def test_sql_keys_sort_in_the_declared_order_on_the_wire_and_come_back_under_their_names():
    """Snowflake sorts schema keys: without this the model writes claims before deciding status and replied with a placeholder "x"."""
    provider, http = sql_provider([sorted_reply()])
    delta = run(provider, answer_schema(["S1"]))[0]
    statement = http.posts[0][1]["statement"]
    wired = wire_schema(strict_json_schema(answer_schema(["S1"])))
    claim = wired["properties"]["b_claims"]["items"]
    for node, order in ((wired, ["a_status", "b_claims"]), (claim, ["a_text", "b_citations"]),
                        (claim["properties"]["b_citations"]["items"], ["a_source", "b_quote"])):
        assert list(node["properties"]) == sorted(node["properties"]) == node["required"] == order
    assert "'a_status'" in statement and "'status'" not in statement
    assert json.loads(delta.text) == json.loads(REPLY) and delta.text.index('"status"') < delta.text.index('"claims"')
    assert from_wire(json.loads(REPLY), answer_schema(["S1"])) == json.loads(REPLY)  # declared names are accepted too


def test_a_schema_already_in_sorted_order_is_sent_unchanged():
    schema = strict_json_schema({"type": "object", "properties": {"claim": {"type": "integer"}, "supported": {"type": "boolean"}}})
    assert wire_schema(schema) == schema


def test_sql_plain_reply_infers_length_from_the_token_count():
    provider, _ = sql_provider([cell("Red, blue,", completion=8, structured=False)])
    delta, final = run(provider, cap=8)
    assert delta.text == "Red, blue," and final.finish_reason == "length"


def test_sql_a_null_structured_reply_is_a_length_error_and_the_gateway_retries_with_a_larger_cap():
    provider, http = sql_provider([Reply(200, {"data": [[None]]}), sorted_reply()])
    gateway = build_gateway(RagConfig())
    gateway.providers, gateway.breakers = [provider], {provider.name: gateway.breakers["snowflake_sql"]}
    items = list(gateway.stream(MESSAGES, max_output_tokens=100, response_schema=answer_schema(["S1"])))
    assert isinstance(items[0], Delta) and items[-1].finish_reason == "stop"
    assert ["'max_tokens': 100" in http.posts[0][1]["statement"], "'max_tokens': 200" in http.posts[1][1]["statement"]] == [True, True]


def test_sql_polls_a_running_statement():
    provider, http = sql_provider([Reply(202, {"statementHandle": "h1"}), cell("yes", structured=False)])
    assert run(provider)[0].text == "yes" and http.gets == ["/api/v2/statements/h1"]


@pytest.mark.parametrize("status,message,kind", [
    (401, "bad token", "auth"), (403, "not allowed", "auth"), (429, "slow down", "rate_limit"), (503, "inference timed out", "server"),
    (402, "budget exceeded", "quota"), (422, "all requests were throttled by remote service", "rate_limit"), (422, "unknown model x", "not_found"),
    (422, "bad statement", "bad_request")])
def test_sql_errors_are_typed_and_scrubbed(status, message, kind):
    provider, _ = sql_provider([Reply(status, {"message": f"{message} {TOKEN} at {HOST}"})])
    with pytest.raises(ProviderError) as exc:
        run(provider)
    assert (exc.value.kind, exc.value.status) == (kind, status) and TOKEN not in str(exc.value) and HOST not in str(exc.value)


def test_sql_transport_failures_are_typed():
    provider, _ = sql_provider([httpx.ConnectError("no route")])
    with pytest.raises(ProviderError) as exc:
        run(provider)
    assert exc.value.kind == "connection"


def test_a_missing_credential_is_an_auth_error_naming_only_the_variable(monkeypatch):
    monkeypatch.delenv("SNOWFLAKE_PAT")
    provider, http = sql_provider([cell("yes", structured=False)])
    with pytest.raises(ProviderError) as exc:
        run(provider)
    assert exc.value.kind == "auth" and "SNOWFLAKE_PAT" in str(exc.value) and http.posts == []


def test_sql_constants_escape_quotes_and_backslashes():
    assert sql_constant({"a'b": "c\\d", "n": [1, True]}) == "{'a\\'b': 'c\\\\d', 'n': [1, TRUE]}"
    assert "warehouse" in ai_complete_body("m", "p", {}, None, timeout_s=1, warehouse="W")


def test_the_default_service_answers_through_snowflake_with_citations_usage_cost_and_a_cache_entry():
    provider, _ = sql_provider([sorted_reply()])
    cfg = RagConfig(prices={"claude-sonnet-5-5": {"input": 2.4, "output": 12.0}})
    gateway = build_gateway(cfg)
    gateway.providers[0]._api_factory = provider._api_factory
    clock = FakeClock()
    service = RagService(FakeRetriever(), gateway, InMemoryTTLCache(clock=clock), cfg)
    evs = events(service)
    result = done_of(evs)
    assert (result.provider, result.model, result.finish_reason, result.citations, result.degraded) == ("snowflake_sql", "claude-sonnet-5-5", "stop", ["S1"], False)
    assert "".join(e["text"] for e in evs if e["type"] == "token") == result.answer == "Attention weighs the tokens. [S1]"
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.reasoning_tokens, result.usage.cached_tokens) == (30, 9, None, None)
    assert is_cacheable(result, expected_model="claude-sonnet-5-5") and len(service.cache) == 1


def test_cost_bills_cached_tokens_at_the_cached_price_only_when_there_is_one():
    prices = {"m": {"input": 2.0, "output": 10.0, "cached_input": 0.2}}
    assert cost_details(prices, "m", 1000, 100, 400) == {"input": pytest.approx((600 * 2.0 + 400 * 0.2) / 1e6), "output": pytest.approx(0.001)}
    assert cost_details({"m": {"input": 2.0, "output": 10.0}}, "m", 1000, 100, 400)["input"] == pytest.approx(0.002)


# ---- the REST provider ------------------------------------------------------------------------------------------------

def chunk(text=None, usage=None, finish=None):
    choices = [] if text is None and finish is None else [SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish)]
    return SimpleNamespace(choices=choices, usage=usage)


def usage(completion=9, cached=4, reasoning=None):
    return SimpleNamespace(prompt_tokens=30, completion_tokens=completion, prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
                           completion_tokens_details=None if reasoning is None else SimpleNamespace(reasoning_tokens=reasoning))


def rest_provider(script, **kw):
    calls, built = [], []

    def create(**request):
        calls.append(request)
        if isinstance(script, BaseException):
            raise script
        return iter(script)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = SnowflakeProvider("claude-sonnet-5-5", client_factory=lambda base, token: built.append((base, token)) or client, **kw)
    return provider, calls, built


def test_rest_streams_with_a_strict_schema_and_usage_and_infers_the_missing_finish_reason():
    provider, calls, built = rest_provider([chunk('{"status"'), chunk(": 1}"), chunk(usage=usage())])
    items = run(provider, answer_schema(["S1"]))
    assert [i.text for i in items[:-1]] == ['{"status"', ": 1}"] and items[-1] == Final("stop", 30, 9, None, 4)
    request = calls[0]
    assert request["stream"] is True and request["stream_options"] == {"include_usage": True} and request["max_completion_tokens"] == 100
    assert "max_tokens" not in request and "temperature" not in request and "extra_body" not in request
    assert request["response_format"]["json_schema"]["strict"] is True and request["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert request["messages"] == MESSAGES and built == [(f"https://{HOST}/api/v2/cortex/v1", TOKEN)]


def test_rest_reports_length_at_the_cap_reasoning_when_given_and_sends_options_only_when_set():
    provider, calls, _ = rest_provider([chunk("a"), chunk(usage=usage(completion=100, reasoning=7))], send_temperature=True, reasoning_effort="low")
    final = run(provider)[-1]
    assert (final.finish_reason, final.reasoning_tokens) == ("length", 7)
    assert calls[0]["temperature"] == 0.0 and calls[0]["extra_body"] == {"reasoning": {"effort": "low"}} and "response_format" not in calls[0]


def test_rest_without_usage_invents_nothing():
    provider, _, _ = rest_provider([chunk("a")])
    assert run(provider)[-1] == Final(None, None, None, None, None)


@pytest.mark.parametrize("cls,status,message,kind", [
    (openai.PermissionDeniedError, 403, "This account is not allowed to access this endpoint", "auth"),
    (openai.RateLimitError, 429, "too many requests", "rate_limit"),
    (openai.BadRequestError, 400, "all requests were throttled by remote service", "rate_limit"),
    (openai.APIStatusError, 402, "budget exceeded", "quota"),
    (openai.InternalServerError, 503, "inference timed out", "server")])
def test_rest_errors_from_the_real_sdk_classes_are_typed_and_scrubbed(cls, status, message, kind):
    request = httpx.Request("POST", f"https://{HOST}/api/v2/cortex/v1/chat/completions")
    error = cls(f"{message} {TOKEN} {HOST}", response=httpx.Response(status, request=request), body=None)
    provider, _, _ = rest_provider(error)
    with pytest.raises(ProviderError) as exc:
        run(provider)
    assert (exc.value.kind, exc.value.status) == (kind, status) and TOKEN not in str(exc.value) and HOST not in str(exc.value)


def test_rest_the_real_openai_client_is_built_with_no_sdk_retries():
    client = SnowflakeProvider("claude-sonnet-5-5")._get_client()
    assert client.max_retries == 0 and str(client.base_url) == f"https://{HOST}/api/v2/cortex/v1/"


def test_build_gateway_knows_both_routes_and_rejects_removed_providers():
    gateway = build_gateway(RagConfig(providers=["snowflake_sql", "snowflake"]))
    assert [p.name for p in gateway.providers] == ["snowflake_sql", "snowflake"] and gateway.primary_model == "claude-sonnet-5-5"
    for name in ("gemini", "groq"):
        with pytest.raises(ValueError, match="unknown provider"):
            build_gateway(RagConfig(providers=[name]))
    assert isinstance(build_gateway(RagConfig(providers=["snowflake"])).providers[0], SnowflakeProvider)


@pytest.mark.parametrize("junk", ["x", "X", " - ", "...", "x."])
def test_a_placeholder_claim_is_never_shown_cited_or_cached(junk):
    reply = {"status": "answered", "claims": [{"text": junk, "citations": [{"source": "S1", "quote": junk}]}]}
    provider, _ = sql_provider([cell(reply)])
    cfg = RagConfig()
    gateway = build_gateway(cfg)
    gateway.providers[0]._api_factory = provider._api_factory
    clock = FakeClock()
    service = RagService(FakeRetriever(), gateway, InMemoryTTLCache(clock=clock), cfg)
    evs = events(service)
    result = done_of(evs)
    assert result.degraded and not result.abstained and result.claims == [] and result.citations == []
    assert [e.code for e in result.errors] == ["invalid_output"] and not [e for e in evs if e["type"] == "token"]
    assert len(service.cache) == 0 and len(result.retrieved_sources) == 5


def test_a_placeholder_beside_a_real_claim_is_dropped_and_the_real_claim_is_kept():
    reply = json.loads(REPLY)
    reply["claims"].insert(0, {"text": "x", "citations": [{"source": "S2", "quote": "x"}]})
    sources = FakeRetriever().retrieve("q", top_k=5).hits
    from rag_core.context import build_context

    parsed = parse_answer(json.dumps(reply), build_context(sources).sources)
    assert [c.text for c in parsed.claims] == ["Attention weighs the tokens."] and parsed.cited == ["S1"] and parsed.malformed_items == 1
    shown = StreamRenderer().feed(json.dumps(reply))
    assert shown.startswith("Attention weighs the tokens.") and "x [S2]" not in shown
