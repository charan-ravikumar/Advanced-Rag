"""rag_core.cortex_probe and GET /v1/ready: Snowflake Cortex reachability, checked live. Fake API only: no network, no key."""

import pytest
from fastapi.testclient import TestClient

from api import limits
from api.main import create_app
from app.bootstrap import Check, Resources, SelfCheck
from app.guards import AppConfig, DailyBudget
from rag_core.cortex_probe import CHECK_NAME, PROBE_STATEMENT, CortexProbe
from rag_core.errors import ProviderError
from tests.unit.test_rag_core_service import make


class FakeApi:
    def __init__(self, fail=None):
        self.fail, self.bodies = fail, []

    def rows(self, body, *, timeout_s):
        self.bodies.append((body, timeout_s))
        if self.fail:
            raise self.fail
        return [["1"]]


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_the_probe_sends_select_1_no_model_and_caches_the_answer_for_its_ttl():
    api, clock = FakeApi(), Clock()
    probe = CortexProbe(lambda: api, ttl_s=30, clock=clock, warehouse="WH")
    assert probe.check() == (True, "reachable (SELECT 1)") and probe.check()[0] and probe.statements == 1
    body, _ = api.bodies[0]
    assert body["statement"] == PROBE_STATEMENT == "SELECT 1" and body["warehouse"] == "WH" and "AI_" not in body["statement"]
    clock.t = 31
    probe.check()
    assert probe.statements == 2


def test_a_failure_is_reported_by_kind_only_never_by_message_and_is_retried_after_the_ttl():
    api, clock = FakeApi(ProviderError("auth", "token abc-SECRET rejected by https://acct.example.com")), Clock()
    probe = CortexProbe(lambda: api, ttl_s=10, clock=clock)
    ok, detail = probe.check()
    assert not ok and detail == "not reachable: auth" and "SECRET" not in detail and "acct" not in detail
    api.fail = None
    assert probe.check()[0] is False  # inside the ttl the answer is reused
    clock.t = 11
    assert probe.check()[0] is True
    boom = CortexProbe(lambda: (_ for _ in ()).throw(KeyError("SNOWFLAKE_PAT")), ttl_s=1)
    assert boom.check() == (False, "not reachable: KeyError")


def client_for(probe, *, startup_ok=True):
    limits.limiter.reset()
    svc = make()[0]
    checks = [Check("Index directory", True, "set and found"), Check(CHECK_NAME, startup_ok, "reachable (SELECT 1)" if startup_ok else "not reachable: network")]
    res = Resources(settings=AppConfig(), selfcheck=SelfCheck(checks), service=svc, daily=DailyBudget(10), version_info={"chunk_count": 3}, cortex_probe=probe)
    return TestClient(create_app(lambda: res, token=""))


class P:
    def __init__(self, ok, detail):
        self.ok, self.detail, self.calls = ok, detail, 0

    def check(self):
        self.calls += 1
        return self.ok, self.detail


def test_ready_asks_cortex_on_every_call_and_turns_unready_when_it_stops_answering():
    probe = P(True, "reachable (SELECT 1)")
    with client_for(probe) as client:
        first = client.get("/v1/ready")
        assert first.status_code == 200 and first.json()["ready"] is True
        assert [c["name"] for c in first.json()["checks"]].count(CHECK_NAME) == 1  # the live answer replaces the startup one, it is not added twice
        probe.ok, probe.detail = False, "not reachable: network"
        down = client.get("/v1/ready")
        body = down.json()
        assert down.status_code == 503 and body["ready"] is False and probe.calls == 2
        cortex = next(c for c in body["checks"] if c["name"] == CHECK_NAME)
        assert cortex == {"name": CHECK_NAME, "ok": False, "detail": "not reachable: network", "fatal": True}
        probe.ok, probe.detail = True, "reachable (SELECT 1)"
        assert client.get("/v1/ready").status_code == 200  # it recovers without a restart


def test_ready_adds_the_cortex_check_when_the_startup_list_has_none_and_never_hides_another_failed_check():
    probe = P(True, "reachable (SELECT 1)")
    limits.limiter.reset()
    res = Resources(settings=AppConfig(), selfcheck=SelfCheck([Check("Index directory", False, "not set")]), service=None, daily=DailyBudget(10), cortex_probe=probe)
    with TestClient(create_app(lambda: res, token="")) as client:
        body = client.get("/v1/ready").json()
    assert body["ready"] is False and [c["name"] for c in body["checks"]] == ["Index directory", CHECK_NAME]


@pytest.mark.parametrize("path", ["/v1/ask", "/v1/retrieve"])
def test_the_api_has_no_rerank_field_any_more(path):
    limits.limiter.reset()
    with client_for(P(True, "ok")) as client:
        assert client.post(path, json={"question": "What is attention?", "rerank": True}).status_code == 422
        assert "reranker_available" not in client.get("/v1/meta").json()["flags"]
        assert '"rerank"' not in client.get("/openapi.json").text
