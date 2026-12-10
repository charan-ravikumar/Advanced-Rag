"""`scripts/ingest.py` (the Docker `ingest` job) hands the served Qdrant collection to the script that can build it."""

import sys
import types

import pytest

from scripts import ingest


def _fake(monkeypatch, module: str) -> list:
    calls: list = []
    monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(main=lambda argv: calls.append(argv) or 0))
    return calls


@pytest.mark.parametrize("target", ["dev281_arctic_headers", "dev281_arctic_raw", "dev281_minilm_raw"])
def test_a_dev281_collection_is_built_by_build_dev281(monkeypatch, target):
    dev281, qdrant = _fake(monkeypatch, "scripts.build_dev281"), _fake(monkeypatch, "scripts.build_qdrant")
    assert ingest.build_served_collection(target) == 0
    assert dev281 == [["--target", target]] and qdrant == []


def test_any_other_collection_is_rebuilt_from_source_by_build_qdrant(monkeypatch):
    dev281, qdrant = _fake(monkeypatch, "scripts.build_dev281"), _fake(monkeypatch, "scripts.build_qdrant")
    assert ingest.build_served_collection("dev200_minilm") == 0
    assert qdrant == [["--target", "dev200_minilm", "--from-source"]] and dev281 == []


def test_the_served_collection_of_config_yaml_is_one_build_dev281_accepts():
    from config import cfg
    from db import serving
    from scripts.build_dev281 import TARGETS

    target = serving.serving_target(cfg, env={})
    assert target.startswith("dev281_") and target in TARGETS
