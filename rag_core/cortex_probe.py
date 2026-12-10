"""Is Snowflake Cortex reachable with the configured account and token? A cheap probe for ``GET /v1/ready``.

``SELECT 1`` through the SQL API: it proves the account URL, the token and the network path, and uses no model and no AI credit. The answer is cached for
``ttl_s`` seconds so that a load balancer polling readiness does not send a statement per poll. A failure is reported by error KIND only (never a
URL, a token or a message that could hold one). Import-safe: nothing is created or sent until ``check()``."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

PROBE_STATEMENT = "SELECT 1"
CHECK_NAME = "Snowflake Cortex reachable"  # the name of the self-check this probe feeds (app/bootstrap.py at startup, GET /v1/ready on every call)


class CortexProbe:
    def __init__(self, api_factory: Callable[[], Any], *, ttl_s: float = 30.0, timeout_s: float = 10.0, clock: Callable[[], float] = time.monotonic,
                 warehouse: str | None = None):
        self._api_factory, self.ttl_s, self.timeout_s, self._clock, self.warehouse = api_factory, ttl_s, timeout_s, clock, warehouse
        self._api: Any = None
        self._last: tuple[float, bool, str] | None = None
        self._lock = threading.Lock()
        self.statements = 0

    def check(self) -> tuple[bool, str]:
        """``(reachable, detail)``; the last answer is reused for ``ttl_s`` seconds."""
        with self._lock:
            now = self._clock()
            if self._last is not None and now - self._last[0] < self.ttl_s:
                return self._last[1], self._last[2]
            ok, detail = self._probe()
            self._last = (now, ok, detail)
            return ok, detail

    def _probe(self) -> tuple[bool, str]:
        try:
            if self._api is None:
                self._api = self._api_factory()
            body: dict[str, Any] = {"statement": PROBE_STATEMENT, "timeout": max(1, int(self.timeout_s))}
            if self.warehouse:
                body["warehouse"] = self.warehouse
            self.statements += 1
            self._api.rows(body, timeout_s=self.timeout_s)
            return True, "reachable (SELECT 1)"
        except Exception as exc:  # noqa: BLE001 - reported by kind, never by message
            kind = getattr(exc, "kind", None) or type(exc).__name__
            return False, f"not reachable: {kind}"
