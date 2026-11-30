"""A client-side limiter for an API quota of requests per minute, tokens per minute and requests per day.

The limiter works at ``working_fraction`` of each quota. The minute quotas use a sliding 60 second window (stricter than fixed
minutes); the daily quota counts per calendar day in Pacific time, which is when the Gemini API resets it. The state is kept in a small
JSON file, so a rerun cannot spend the same quota twice. One process at a time: the file is not locked across processes.

Import-safe: no I/O at import.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")
WINDOW_S = 60.0
WINDOW_MARGIN_S = 0.5  # the server's clock and ours are not the same


class QuotaExhausted(RuntimeError):
    """No more work can be sent now; what was done is saved and a rerun resumes."""


class DailyQuotaExhausted(QuotaExhausted):
    def __init__(self, message: str, resets_at: datetime):
        super().__init__(message)
        self.resets_at = resets_at


class QuotaLimiter:
    def __init__(self, *, requests_per_minute: int, tokens_per_minute: int, requests_per_day: int, working_fraction: float = 0.8,
                 state_path: str | Path | None = None, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        if not 0 < working_fraction <= 1:
            raise ValueError("working_fraction must be in (0, 1]")
        self.rpm = math.floor(requests_per_minute * working_fraction)
        self.tpm = math.floor(tokens_per_minute * working_fraction)
        self.rpd = math.floor(requests_per_day * working_fraction)
        if min(self.rpm, self.tpm, self.rpd) < 1:
            raise ValueError("every working limit must be at least 1")
        self.state_path = Path(state_path) if state_path else None
        self._clock, self._sleep = clock, sleep
        self.waited_s = 0.0
        self._state = self._load()

    # -- state ------------------------------------------------------------------------------
    def _load(self) -> dict:
        empty = {"day": "", "day_requests": 0, "window": []}
        if self.state_path is None or not self.state_path.exists():
            return empty
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return {"day": str(data["day"]), "day_requests": int(data["day_requests"]),
                    "window": [[float(t), int(r), int(k)] for t, r, k in data["window"]]}
        except (OSError, ValueError, KeyError, TypeError):
            raise RuntimeError(f"the quota state file {self.state_path} is unreadable: refusing to guess how much quota is left") from None

    def _save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = tempfile.mkstemp(dir=self.state_path.parent, suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            json.dump(self._state, f)
        os.replace(tmp, self.state_path)

    def snapshot(self) -> dict:
        self._roll()
        return {"day": self._state["day"], "day_requests": self._state["day_requests"], "window": [list(e) for e in self._state["window"]]}

    def restore(self, state: dict) -> None:
        """Start from a snapshot (the dry run simulates on a copy of the real state)."""
        self._state = {"day": state["day"], "day_requests": state["day_requests"], "window": [list(e) for e in state["window"]]}

    def _roll(self) -> None:
        now = self._clock()
        today = datetime.fromtimestamp(now, PACIFIC).date().isoformat()
        if self._state["day"] != today:
            self._state["day"], self._state["day_requests"] = today, 0
        self._state["window"] = [e for e in self._state["window"] if now - e[0] < WINDOW_S + WINDOW_MARGIN_S]

    def resets_at(self) -> datetime:
        """The next midnight in Pacific time."""
        now = datetime.fromtimestamp(self._clock(), PACIFIC)
        return datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), PACIFIC)

    # -- use --------------------------------------------------------------------------------
    def remaining_today(self) -> int:
        self._roll()
        return max(0, self.rpd - self._state["day_requests"])

    def _exhausted(self) -> DailyQuotaExhausted:
        resets = self.resets_at()
        return DailyQuotaExhausted(f"the daily request quota is used up ({self._state['day_requests']} of {self.rpd} working requests); "
                                   f"it resets at {resets.isoformat()}", resets)

    def acquire(self, requests: int, tokens: int) -> None:
        """Wait until ``requests`` and ``tokens`` fit the minute window, then count them. Raises ``DailyQuotaExhausted``."""
        if requests < 1 or requests > self.rpm or tokens > self.tpm:
            raise ValueError(f"one call of {requests} requests / {tokens} tokens can never fit the working limits ({self.rpm} / {self.tpm})")
        while True:
            self._roll()
            if self._state["day_requests"] + requests > self.rpd:
                raise self._exhausted()
            window = self._state["window"]
            if sum(e[1] for e in window) + requests <= self.rpm and sum(e[2] for e in window) + tokens <= self.tpm:
                break
            wait = max(0.05, window[0][0] + WINDOW_S + WINDOW_MARGIN_S - self._clock())
            self.waited_s += wait
            self._sleep(wait)
        self._state["window"].append([self._clock(), requests, tokens])
        self._state["day_requests"] += requests
        self._save()

    def mark_day_exhausted(self) -> DailyQuotaExhausted:
        """The server says the daily quota is gone (whatever our count says): remember it until the reset."""
        self._roll()
        self._state["day_requests"] = max(self._state["day_requests"], self.rpd)
        self._save()
        return self._exhausted()
