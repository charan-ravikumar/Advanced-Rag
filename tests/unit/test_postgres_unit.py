"""db/postgres.py without a server: the local-only guard, filters, query building and configuration. The behaviour against a real
database is tested in tests/integration/test_postgres.py."""

from pathlib import Path

import pytest
import yaml

from config import cfg, load_config
from db.postgres import (
    PgPool,
    PostgresLexicalIndex,
    PostgresStore,
    _doc_filter,
    _identifier,
    check_local_dsn,
    collection_name,
    describe_dsn,
    resolve_dsn,
    tsquery_text,
)
from rag.lexical import escape_query, query_words

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_libpq_environment(monkeypatch):
    for name in ("PGHOST", "PGHOSTADDR", "PGSERVICE", "ADVRAG_PG_DSN"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("dsn", [
    "host=127.0.0.1 port=5433 dbname=advrag user=postgres", "host=localhost dbname=x", "postgresql://postgres@localhost:5433/advrag",
    "postgresql://u:p@[::1]:5432/db", "host=/var/run/postgresql dbname=x", "host=localhost hostaddr=127.0.0.1",
])
def test_a_local_server_is_accepted(dsn):
    assert check_local_dsn(dsn) == dsn


@pytest.mark.parametrize("dsn", [
    "host=db.example.com dbname=x", "postgresql://u:secretpw@10.0.0.5/db", "host=localhost,db.example.com", "dbname=x", "",
    "host=localhost hostaddr=10.1.2.3", "service=prod", "host=localhost.example.com", "host=127.0.0.1.nip.io", "not a dsn =",
])
def test_anything_that_could_leave_the_machine_is_refused_without_echoing_it(dsn):
    with pytest.raises(RuntimeError) as err:
        check_local_dsn(dsn)
    assert "secretpw" not in str(err.value) and "example.com" not in str(err.value)


@pytest.mark.parametrize("name,value", [("PGHOSTADDR", "10.0.0.9"), ("PGSERVICE", "prod")])
def test_the_libpq_environment_cannot_redirect_a_local_dsn(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError):
        check_local_dsn("host=127.0.0.1 dbname=x")


def test_the_pool_refuses_a_remote_server_before_connecting():
    with pytest.raises(RuntimeError, match="this machine"):
        PgPool("host=db.example.com dbname=x")
    with pytest.raises(ValueError):
        PgPool("host=127.0.0.1", size=0)


def test_the_dsn_comes_from_the_argument_then_the_environment_then_the_config(monkeypatch):
    assert resolve_dsn(cfg) == cfg.store.postgres.dsn
    monkeypatch.setenv("ADVRAG_PG_DSN", "host=localhost port=1111")
    assert resolve_dsn(cfg) == "host=localhost port=1111" and resolve_dsn(cfg, "host=::1") == "host=::1"
    monkeypatch.setenv("ADVRAG_PG_DSN", "host=elsewhere.example")
    with pytest.raises(RuntimeError):
        resolve_dsn(cfg)


def test_the_description_never_holds_a_user_or_password():
    assert describe_dsn("postgresql://alice:hunter2@127.0.0.1:5433/advrag") == "127.0.0.1:5433/advrag"


@pytest.mark.parametrize("where,want", [
    (None, None), ({"doc_id": "a"}, ["a"]), ({"doc_id": {"$eq": "a"}}, ["a"]), ({"doc_id": {"$in": ["a", "b"]}}, ["a", "b"]),
    ({"doc_id": {"$in": []}}, []),
])
def test_the_filters_the_callers_use_are_understood(where, want):
    assert _doc_filter(where) == want


@pytest.mark.parametrize("where", [
    {}, {"section": "x"}, {"doc_id": "a", "section": "b"}, {"doc_id": {"$ne": "a"}}, {"doc_id": {"$in": "abc"}}, {"doc_id": 3},
])
def test_an_unknown_filter_raises_instead_of_being_ignored(where):
    with pytest.raises(ValueError):
        _doc_filter(where)


def test_both_lexical_backends_search_the_same_words():
    query = 'What is the "F1" score (BERT-based) of the BERT model? a:b AND * | !'
    words = query_words(query)
    assert words == ["what", "is", "the", "f1", "score", "bert", "based", "of", "model", "a", "b", "and"]
    assert tsquery_text(query) == " | ".join(f"'{w}'" for w in words)
    assert escape_query(query) == " OR ".join(f'"{w}"' for w in words)
    assert tsquery_text("??? -- !!") is None and query_words("x " * 100) == ["x"]


@pytest.mark.parametrize("name", ["Bad", "a-b", "a b", 'a"; drop', "1a", "", "a" * 60])
def test_table_names_are_validated(name):
    with pytest.raises(ValueError):
        _identifier(name)


def test_dimensions_ranking_and_strategy_are_checked_before_any_connection():
    pool = PgPool("host=127.0.0.1 port=1")  # nothing listens there: these must fail before connecting
    with pytest.raises(ValueError, match="2000"):
        PostgresStore(pool, "rag_x", 3072)
    with pytest.raises(ValueError, match="ranking"):
        PostgresLexicalIndex(pool, "rag_x", ranking="tfidf")
    with pytest.raises(ValueError, match="strategy"):
        collection_name(cfg, "nope")
    assert collection_name(cfg, "recursive") == "rag_recursive" and collection_name(cfg, "recursive", "gemini768") == "rag_recursive_gemini768"


def test_the_configuration_matches_chromas_hnsw_defaults_and_is_strict(tmp_path):
    pg = cfg.store.postgres
    assert (pg.hnsw_m, pg.hnsw_ef_construction, pg.hnsw_ef_search) == (16, 100, 100) and pg.lexical_ranking in ("bm25", "tsvector")
    raw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["store"]["postgres"]["hnsw_ef"] = 1
    bad = tmp_path / "config.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="store.postgres"):
        load_config(bad)


def test_the_compose_file_publishes_postgres_on_loopback_only_with_pinned_images():
    compose = yaml.safe_load((ROOT / "compose.postgres.yaml").read_text(encoding="utf-8"))
    for name, service in compose["services"].items():
        assert all(str(p).startswith("127.0.0.1:") for p in service["ports"]), name
        assert "@sha256:" in service["image"], name
    assert [n for n, s in compose["services"].items() if "profiles" not in s] == ["db"]
