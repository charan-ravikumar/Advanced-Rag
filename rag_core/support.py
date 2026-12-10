"""Does the passage a claim quotes support the claim? An optional check of a structured long answer.

For each claim of an answer and each of its VERIFIED quotes (found word for word in the cited source; an unverified quote is not in any source and is
never sent), ``claude-haiku-5-5`` is asked, through the Snowflake gateway provider, whether the quoted passage SUPPORTS, PARTIALLY supports or does NOT
support the claim. The reply is one strict JSON object ``{"verdict": ...}`` (temperature 0; prompt text and version in ``rag_core/prompts.py``).

A claim's verdict combines its quotes: SUPPORTS if any quote supports it, else PARTIAL if any does, else NOT_SUPPORTED. A claim with no verified quote is
NOT_SUPPORTED (reason ``no_verified_quote``). If a call fails or the reply is not the schema, that quote has no verdict, and a claim whose other quotes do
not settle it gets ``None`` (unknown) rather than a guess. Verdicts are cached by (model, prompt version, claim, quote).

``RagService`` runs it only when it is given a checker (``support_checker=``); it marks each ``Claim.support``, so the app can flag unsupported claims.
Import-safe: no client and no network at import; credentials come from the environment only inside the provider."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_core import prompts
from rag_core.schemas import Claim

MODEL = "claude-haiku-5-5"
VERDICTS = prompts.SUPPORT_VERDICTS
SUPPORTS, PARTIAL, NOT_SUPPORTED = VERDICTS
MAX_OUTPUT_TOKENS = 512  # hidden reasoning counts toward the cap
TIMEOUT_S = 60


@dataclass
class QuoteVerdict:
    source: str
    quote: str
    verdict: str | None  # None: the call failed or the reply was not the schema
    cached: bool = False
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ClaimSupport:
    verdict: str | None  # SUPPORTS | PARTIAL | NOT_SUPPORTED | None (unknown: a call failed and nothing settled the claim)
    quotes: list[QuoteVerdict] = field(default_factory=list)
    reason: str = ""


def combine(verdicts: Sequence[str | None]) -> tuple[str | None, str]:
    """The verdict of a claim from the verdicts of its verified quotes (see the module docstring)."""
    if not verdicts:
        return NOT_SUPPORTED, "no_verified_quote"
    if SUPPORTS in verdicts:
        return SUPPORTS, ""
    if PARTIAL in verdicts:
        return PARTIAL, ""
    if any(v is None for v in verdicts):
        return None, "unknown"
    return NOT_SUPPORTED, ""


def parse_verdict(text: str) -> str | None:
    """The verdict of a reply: exactly the schema, ``{"verdict": one of VERDICTS}``; anything else is None."""
    try:
        value = json.loads(text.strip())
    except ValueError:
        return None
    if isinstance(value, dict) and set(value) == {"verdict"} and value["verdict"] in VERDICTS:
        return str(value["verdict"])
    return None


class SupportChecker:
    def __init__(self, provider, *, model: str = MODEL, cache_path: str | Path | None = None, max_output_tokens: int = MAX_OUTPUT_TOKENS, workers: int = 4):
        self.provider, self.model, self.max_output_tokens, self.workers = provider, model, max_output_tokens, max(1, workers)
        self._memory: dict[str, str] = {}
        self._lock = threading.Lock()
        self._db = None
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(cache_path), check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS sv (k TEXT PRIMARY KEY, verdict TEXT NOT NULL)")
        self.stats = {"calls": 0, "cached": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}

    @property
    def identity(self) -> str:
        """Part of a result's cache key: an answer marked by another model or prompt must not be served as this one."""
        return f"support:{self.model}:{prompts.SUPPORT_PROMPT_VERSION}"

    def _key(self, claim: str, quote: str) -> str:
        return hashlib.sha256(json.dumps([self.model, prompts.SUPPORT_PROMPT_VERSION, claim, quote]).encode("utf-8")).hexdigest()

    def _lookup(self, key: str) -> str | None:
        with self._lock:
            if key in self._memory:
                return self._memory[key]
            if self._db is not None:
                row = self._db.execute("SELECT verdict FROM sv WHERE k = ?", (key,)).fetchone()
                if row:
                    self._memory[key] = row[0]
                    return str(row[0])
        return None

    def _store(self, key: str, verdict: str) -> None:
        with self._lock:
            self._memory[key] = verdict
            if self._db is not None:
                self._db.execute("INSERT OR REPLACE INTO sv (k, verdict) VALUES (?, ?)", (key, verdict))
                self._db.commit()

    def _count(self, **deltas: int) -> None:
        with self._lock:
            for name, value in deltas.items():
                self.stats[name] += value

    def _ask(self, claim: str, quote: str) -> tuple[str, dict[str, Any]]:
        from rag_core.gateway import Delta, Final

        text, usage = "", {}
        for item in self.provider.stream(prompts.support_messages(claim, quote), timeout_s=TIMEOUT_S, max_output_tokens=self.max_output_tokens,
                                         temperature=0.0, response_schema=prompts.SUPPORT_SCHEMA):
            if isinstance(item, Delta):
                text += item.text
            elif isinstance(item, Final):
                usage = {"prompt_tokens": item.prompt_tokens or 0, "completion_tokens": item.completion_tokens or 0, "finish_reason": item.finish_reason}
        return text, usage

    def check_quote(self, source: str, claim: str, quote: str) -> QuoteVerdict:
        key = self._key(claim, quote)
        known = self._lookup(key)
        if known is not None:
            self._count(cached=1)
            return QuoteVerdict(source, quote, known, cached=True)
        last_error = ""
        for _ in range(2):  # one retry: an outage is not remembered, so the next call asks again
            try:
                text, usage = self._ask(claim, quote)
            except Exception as exc:  # noqa: BLE001 - a failed call gives "no verdict", never a guess
                last_error = type(exc).__name__
                continue
            self._count(calls=1, prompt_tokens=int(usage.get("prompt_tokens", 0)), completion_tokens=int(usage.get("completion_tokens", 0)))
            verdict = parse_verdict(text) if usage.get("finish_reason") != "length" else None
            if verdict is None:
                self._count(failed=1)
                return QuoteVerdict(source, quote, None, error="invalid_reply", prompt_tokens=int(usage.get("prompt_tokens", 0)),
                                    completion_tokens=int(usage.get("completion_tokens", 0)))
            self._store(key, verdict)
            return QuoteVerdict(source, quote, verdict, prompt_tokens=int(usage.get("prompt_tokens", 0)), completion_tokens=int(usage.get("completion_tokens", 0)))
        self._count(failed=1)
        return QuoteVerdict(source, quote, None, error=last_error)

    def check_claims(self, claims: Sequence[Claim]) -> list[ClaimSupport]:
        """One ``ClaimSupport`` per claim, asking about every verified quote of every claim (in parallel when ``workers`` > 1)."""
        jobs = [(i, cit.source, claim.text, cit.quote) for i, claim in enumerate(claims) for cit in claim.citations if cit.verified and cit.quote.strip()]
        verdicts: list[QuoteVerdict] = []
        if self.workers > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(self.workers) as pool:
                verdicts = list(pool.map(lambda j: self.check_quote(j[1], j[2], j[3]), jobs))
        else:
            verdicts = [self.check_quote(j[1], j[2], j[3]) for j in jobs]
        per_claim: dict[int, list[QuoteVerdict]] = {i: [] for i in range(len(claims))}
        for (i, *_), verdict in zip(jobs, verdicts, strict=True):
            per_claim[i].append(verdict)
        out = []
        for i in range(len(claims)):
            verdict, reason = combine([q.verdict for q in per_claim[i]])
            out.append(ClaimSupport(verdict, per_claim[i], reason))
        return out

    def mark(self, claims: Sequence[Claim]) -> list[ClaimSupport]:
        """Set ``Claim.support`` on each claim (None when unknown) and return the details."""
        results = self.check_claims(claims)
        for claim, res in zip(claims, results, strict=True):
            claim.support = res.verdict
        return results

