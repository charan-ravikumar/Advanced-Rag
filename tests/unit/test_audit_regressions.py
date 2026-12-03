"""Regressions found by the audit of 2026-12-03. No network, no model, no real keys."""

from __future__ import annotations

import asyncio
import re
import threading

from app.ui_chat import escape_md
from rag_core.gateway import Delta, Final, LLMGateway
from rag_core.service import RefreshingIndexVersion


class _Provider:
    name, model = "p", "m"

    def __init__(self):
        self.fail = True

    def stream(self, messages, **kwargs):
        if self.fail:
            raise ConnectionError("down")
        yield Delta("a")
        yield Delta("b")
        yield Final("stop")


def test_closing_a_stream_during_the_half_open_trial_does_not_wedge_the_breaker():
    """A client that disconnects during the trial call must not leave the provider refused for ever."""
    now = [0.0]
    provider = _Provider()
    gateway = LLMGateway([provider], max_attempts=1, breaker_threshold=1, breaker_cooldown_s=10, clock=lambda: now[0], sleep=lambda s: None)
    try:
        list(gateway.stream([]))
    except Exception:  # noqa: BLE001: the failure that opens the breaker
        pass
    assert gateway.breakers["p"].state == "open"
    now[0] = 11.0
    provider.fail = False
    stream = gateway.stream([])
    assert next(stream) == Delta("a")
    stream.close()  # the client went away mid-answer
    assert gateway.breakers["p"].allow(), "the abandoned trial still holds the half-open slot"


def test_a_slow_index_version_recompute_does_not_block_other_requests():
    now = [0.0]
    started, release = threading.Event(), threading.Event()
    values = iter(["v1", "v2"])

    def compute():
        value = next(values)
        if value == "v2":
            started.set()
            assert release.wait(5)
        return value

    version = RefreshingIndexVersion(compute, ttl_s=30, clock=lambda: now[0])
    now[0] = 31.0
    refresher = threading.Thread(target=version)
    refresher.start()
    assert started.wait(5)
    other: list[str] = []
    reader = threading.Thread(target=lambda: other.append(version()))
    reader.start()
    reader.join(1)
    blocked = reader.is_alive()
    release.set()
    refresher.join(5)
    reader.join(5)
    assert not blocked and other == ["v1"]
    assert version() == "v2"


def test_retrieve_endpoint_reads_the_index_version_off_the_event_loop():
    from fastapi.testclient import TestClient

    from api.main import create_app
    from tests.unit.app_fakes import make_resources

    resources = make_resources()
    on_loop: list[bool] = []

    def index_version() -> str:
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return "idx"

    resources.service._index_version = index_version
    with TestClient(create_app(lambda: resources)) as client:
        reply = client.post("/v1/retrieve", json={"question": "What dataset do they use?"})
    assert reply.status_code == 200 and reply.json()["index_version"] == "idx"
    assert on_loop == [False]


def test_markdown_from_a_model_or_a_paper_cannot_load_a_remote_image():
    shown = escape_md("see ![x](https://example.invalid/?q=secret)")
    assert re.search(r"(?<!\\)!\[", shown) is None
    # and the same when the two characters arrive in different stream deltas
    assert re.search(r"(?<!\\)!\[", escape_md("see !") + escape_md("[x](https://example.invalid/)")) is None
    assert escape_md("Great! It works.") == "Great! It works."
