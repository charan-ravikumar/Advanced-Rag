"""Adaptive reranking (experiment H1): rerank only an ambiguous fused list, and only within a latency budget.

A gate is ``gate(fused_scores, elapsed_ms) -> bool``; the Retriever asks it just before the rerank stage. Pure: no model, no I/O.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence


def fused_margin(scores: Sequence[float]) -> float | None:
    """(s1 - s2) / s1 of a fused list sorted by score. None when there is nothing to reorder (fewer than two candidates)."""
    if len(scores) < 2 or scores[0] <= 0:
        return None
    return (scores[0] - scores[1]) / scores[0]


class AdaptiveGate:
    """Rerank when the margin is at most ``tau`` AND elapsed time plus the median of the earlier rerank times fits ``budget_ms``.

    ``budget_ms=None`` switches the budget off. ``observe`` records a finished rerank call. A running call is never cancelled.
    """

    def __init__(self, tau: float, budget_ms: float | None = None):
        self.tau = tau
        self.budget_ms = budget_ms
        self._seen: list[float] = []

    def observe(self, rerank_ms: float) -> None:
        self._seen.append(rerank_ms)

    @property
    def expected_rerank_ms(self) -> float:
        return statistics.median(self._seen) if self._seen else 0.0

    def __call__(self, scores: Sequence[float], elapsed_ms: float) -> bool:
        margin = fused_margin(scores)
        if margin is None or margin > self.tau:
            return False
        return self.budget_ms is None or elapsed_ms + self.expected_rerank_ms <= self.budget_ms
