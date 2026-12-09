"""Dev/test split by paper: since 2026-12-09 EVERY paper is dev.

Note (dated 2026-12-09, owner's decision): the development question set now covers all 281 papers of the official Qasper
v0.3 dev file (``scripts/build_golden_v3.py``) and the old 60% "test" slice is folded into dev. That slice (124 of the 200
corpus papers) was spent in the single run recorded in ``eval/test_ledger.jsonl`` (frozen by ``eval/test_freeze.json``);
both files are history and are never edited. The only held-out data is now the OFFICIAL Qasper test set, opened once
through ``eval/heldout.py`` (not part of this module).

``split_of`` therefore returns ``"dev"`` for every paper. The old rule is kept as ``legacy_split_of`` /
``legacy_split_questions`` (a paper was ``dev`` when ``int(sha256(paper_id), 16) % 100 < LEGACY_DEV_PERCENT``), so
``eval/datasets/qasper_dev/split.json`` and the runs made with it can still be reproduced and checked.
"""

from __future__ import annotations

import hashlib

DEV_PERCENT = 100  # every paper is dev (2026-12-09)
LEGACY_DEV_PERCENT = 40  # the rule behind eval/datasets/qasper_dev/split.json (200 papers)


def split_of(paper_id: str) -> str:
    return "dev"


def split_questions(questions: list[dict]) -> dict[str, list[str]]:
    """``{"dev": [ids], "test": []}``, ids sorted (all questions are dev)."""
    return {"dev": sorted(q["id"] for q in questions), "test": []}


def legacy_split_of(paper_id: str) -> str:
    bucket = int(hashlib.sha256(paper_id.encode("utf-8")).hexdigest(), 16) % 100
    return "dev" if bucket < LEGACY_DEV_PERCENT else "test"


def legacy_split_questions(questions: list[dict]) -> dict[str, list[str]]:
    """``{"dev": [ids], "test": [ids]}`` under the OLD 40/60 rule, ids sorted."""
    out: dict[str, list[str]] = {"dev": [], "test": []}
    for q in questions:
        out[legacy_split_of(q["paper_id"])].append(q["id"])
    return {k: sorted(v) for k, v in out.items()}
