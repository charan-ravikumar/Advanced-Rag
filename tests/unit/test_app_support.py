"""Pure and support-level tests of the app: chat helpers, artifacts, bootstrap (with fake factories), threading, and the artifact builder. No browser, no network, no real index."""

import json
import threading
from types import SimpleNamespace

import pytest

import app.bootstrap as bs
from app.artifacts import (
    cross_paper_facts,
    fmt_ms,
    load_artifacts,
    rerank_facts,
    scope_caption,
    structure_problems,
)
from app.guards import AppConfig
from app.ui_chat import (
    Capture,
    MarkerNormaliser,
    answer_markdown,
    classify,
    escape_md,
    normalise_markers,
    style_markers,
    token_stream,
)
from eval import app_results as ar
from rag_core.schemas import AnswerResult, ErrorInfo
from tests.unit.app_fakes import ROOT, real_artifacts
from tests.unit.rag_core_fakes import FakeRetriever

# ---- marker normalisation ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("LDA\u3010S1\u3011.", "LDA[S1]."), ("a\uff3bS2\uff3d b", "a[S2] b"), ("x [ S1 ] y", "x [S1] y"), ("\u3010S1, S2\u3011", "[S1, S2]"), ("\u3010S1 ,S3\u3011", "[S1, S3]"),
    ("[S1][S2]", "[S1][S2]"), ("\u3010S1\u3011\u3010S9\u3011", "[S1][S9]"), ("plain text", "plain text"), ("", ""), (None, ""),
    ("\u3010S\u3011 [s1] [S 1] [S1", "\u3010S\u3011 [s1] [S 1] [S1"),  # malformed forms are left alone
])
def test_normalise_markers(text, expected):
    assert normalise_markers(text) == expected


SAMPLES = ["The answer\u3010S1\u3011 is here [S2, S3] and \uff3bS4\uff3d done.", "a [S1] b [", "[[S1]]", "\u3010S1\u3011\u3010S2\u3011\u3010S3\u3011", "no markers at all", "[S12, S13] x"]


@pytest.mark.parametrize("text", SAMPLES)
def test_the_streaming_normaliser_gives_the_same_text_as_normalising_the_whole_answer_for_every_way_of_splitting_the_stream(text):
    want = normalise_markers(text)
    for i in range(len(text) + 1):
        for j in range(i, len(text) + 1):
            n, out = MarkerNormaliser(), []
            for piece in (text[:i], text[i:j], text[j:]):
                out.append(n.feed(piece))
            out.append(n.flush())
            assert "".join(out) == want, (text, i, j)


def test_the_streaming_normaliser_holds_back_an_unfinished_marker_and_never_holds_ordinary_text_for_long():
    n = MarkerNormaliser()
    assert n.feed("Answer \u3010S") == "Answer " and n.feed("1") == "" and n.feed("\u3011 done") == "[S1] done"
    assert n.feed("see [") == "see " and n.flush() == "["  # an opening bracket that never closes is released at the end
    n = MarkerNormaliser()
    long_tail = "[" + "x" * 40  # not a marker: released once it is longer than any marker can be
    assert n.feed(long_tail) == long_tail


def test_markers_in_the_shown_text_follow_the_parsed_result_valid_bold_invalid_dropped():
    assert style_markers("A [S1] B [S9] C [S1, S9] D [S9, S8]", invalid=["S9"]) == "A **[S1]** B  C **[S1]** D **[S8]**"
    assert style_markers("no markers", ["S1"]) == "no markers"
    result = AnswerResult(answer="Attention\u3010S1\u3011 and cost $5 \u3010S9\u3011.", citations=["S1"], invalid_citations=["S9"])
    assert answer_markdown(result) == "Attention**[S1]** and cost \\$5 ."
    assert escape_md("$x$ and $y$") == "\\$x\\$ and \\$y\\$" and escape_md(None) == ""


def test_a_marker_touching_bold_text_does_not_make_a_run_of_asterisks_that_breaks_the_markdown():
    # found in a real browser: the model wrote "**ROUGE-L**[S1]." and the bolded marker turned it into "****[S1]**." (shown literally)
    shown = style_markers("and **ROUGE-L**[S1]. Also [S2]**next** and _it_[S1]_x_", invalid=[])
    assert "****" not in shown and "__" not in shown
    md = pytest.importorskip("markdown_it").MarkdownIt()
    html = md.render(shown)
    assert "**" not in html and "<strong>ROUGE-L</strong>" in html and "<strong>[S1]</strong>" in html and "<strong>[S2]</strong>" in html


# ---- classification -------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs,expected", [
    (dict(mode="direct"), "direct"), (dict(degraded=True, errors=[ErrorInfo(code="daily_budget_reached", message="m")]), "budget"),
    (dict(degraded=True, errors=[ErrorInfo(code="all_providers_failed", message="m")]), "degraded"), (dict(degraded=True), "degraded"), (dict(partial=True), "partial"),
    (dict(abstained=True), "abstained"), (dict(), "answer"), (dict(cached=True), "answer")])
def test_classify(kwargs, expected):
    assert classify(AnswerResult(**kwargs)) == expected


def test_token_stream_yields_normalised_escaped_text_and_collects_sources_errors_and_the_result():
    result = AnswerResult(answer="x")
    events = [{"type": "sources", "sources": ["s1"]}, {"type": "token", "text": "Costs $5 \u3010S"}, {"type": "token", "text": "1\u3011 total"}, {"type": "error", "error": "e"},
              {"type": "done", "result": result}]
    capture, first = Capture(), []
    text = "".join(token_stream(events, capture, lambda: first.append(1)))
    assert text == "Costs \\$5 [S1] total" and capture.sources == ["s1"] and capture.errors == ["e"] and capture.result is result and first == [1] and capture.got_token
    assert list(token_stream([{"type": "done", "result": result}], Capture())) == []  # an abstention streams nothing


# ---- artifacts --------------------------------------------------------------------------------------------------------------------------

def test_missing_and_broken_artifact_files_are_problems_not_exceptions(tmp_path):
    a = load_artifacts("nope/results.json", "nope/papers.json", tmp_path)
    assert a.results is None and a.papers == [] and len(a.problems) == 2 and "build_app_artifacts" in a.problems[0] and not a.has_results
    (tmp_path / "r.json").write_text("{ not json", encoding="utf-8")
    (tmp_path / "p.json").write_text("[1, 2]", encoding="utf-8")
    b = load_artifacts("r.json", "p.json", tmp_path)
    assert b.results is None and b.papers == [] and any("could not be read" in p for p in b.problems)


def test_a_section_without_a_valid_scope_is_dropped_with_a_problem():
    good = {"scope": {"label": "TEST", "run_folder": "runs/x", "code_fingerprint": "a" * 64}, "arms": []}
    results = {"schema": 1, "retrieval_test": good, "generation": {"arms": [{"mean": 0.5}]}, "retrieval_dev": {"scope": {"label": "WRONG", "run_folder": "r", "code_fingerprint": "f"}},
               "claims_log": [], "chunker_findings": [], "ragas": None}
    problems = structure_problems(results)
    assert len(problems) == 2 and any("'generation'" in p for p in problems) and any("'retrieval_dev'" in p for p in problems)


def test_load_artifacts_drops_unsourced_sections_and_reads_papers_and_examples(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps({"retrieval_test": {"scope": {"label": "TEST", "run_folder": "runs/x", "code_fingerprint": "a" * 64}},
                                                 "generation": {"short_mode": {"AnswerF1": {"mean": 0.9}}}}), encoding="utf-8")
    (tmp_path / "p.json").write_text(json.dumps({"papers": [{"id": "p1", "title": "T1"}], "examples": {"items": [{"question": "q?", "paper_id": "p1"}]},
                                                 "source": {"license": "L"}}), encoding="utf-8")
    a = load_artifacts("r.json", "p.json", tmp_path)
    assert set(a.results) == {"retrieval_test"} and any("generation" in p for p in a.problems)
    assert a.title("p1") == "T1" and a.title("zz") == "zz" and a.examples[0]["question"] == "q?" and a.source == {"license": "L"}


def test_facts_quoted_by_other_tabs_equal_the_artifact_and_carry_their_scope():
    arts = real_artifacts()
    results = arts.results
    test = results["retrieval_test"]
    d, g = (next(a for a in test["arms"] if a["arm"] == n) for n in "DG")
    facts = rerank_facts(results)
    assert facts["scope"]["label"] == "TEST" and facts["rerank_p50_ms"] == g["latency"]["rerank_p50_ms"] and facts["ndcg_with"] == g["metrics"]["nDCG@10"]["mean"]
    assert facts["ndcg_without"] == d["metrics"]["nDCG@10"]["mean"] and facts["ci_excludes_zero"] is True
    cross = cross_paper_facts(results)
    entries = {(e["setting"].split(" ")[0], e["arm"]): e["metrics"] for e in results["setting_comparison"]["entries"]}
    assert cross["scope"]["label"] == "DEV" and cross["corpus_hit5"] == entries[("corpus-wide", "D")]["HitRate@5"]["mean"] and cross["paper_hit5"] == entries[("paper", "D")]["HitRate@5"]["mean"]
    assert cross["corpus_hit5"] < cross["paper_hit5"]
    assert rerank_facts(None) is None and rerank_facts({}) is None and cross_paper_facts(None) is None


def test_formatting_helpers():
    assert fmt_ms(59.7) == "60 ms" and fmt_ms(1242) == "1.2 s" and fmt_ms(999.4) == "999 ms"
    scope = {"label": "TEST", "split": "test", "setting": "S", "n_questions": 292, "n_papers": 124, "run_folder": "runs/e/x", "code_fingerprint": "ab" * 32}
    assert scope_caption(scope) == "TEST · test split · S · 292 questions, 124 papers · run `runs/e/x` · fingerprint `abababababab`"


# ---- environment ----------------------------------------------------------------------------------------------------------------------

def test_copy_secrets_copies_only_the_allowlist_never_overrides_and_returns_names_only():
    env = {"GROQ_API_KEY": "already-set"}
    secrets = {"GROQ_API_KEY": "from-secrets", "LANGFUSE_PUBLIC_KEY": " pk-lf-1 ", "APP_ACCESS_CODE": "code", "SOMETHING_ELSE": "x", "LANGFUSE_SECRET_KEY": "", "LANGFUSE_BASE_URL": 5}
    names = bs.copy_secrets_to_env(secrets, env)
    assert names == ["LANGFUSE_PUBLIC_KEY", "APP_ACCESS_CODE"] and env == {"GROQ_API_KEY": "already-set", "LANGFUSE_PUBLIC_KEY": "pk-lf-1", "APP_ACCESS_CODE": "code"}


def test_copy_secrets_survives_a_missing_secrets_file():
    class NoFile(dict):
        def __contains__(self, key):
            raise FileNotFoundError("no secrets.toml")

    env = {}
    assert bs.copy_secrets_to_env(NoFile(), env) == [] and env == {} and bs.copy_secrets_to_env(None, env) == []


def test_prepare_environment_calls_load_env_once_and_importing_the_module_never_does(monkeypatch):
    calls = []
    monkeypatch.setattr(bs, "load_env", lambda *a, **k: calls.append(1) or [])
    assert calls == []
    bs.prepare_environment()
    assert calls == [1]


def test_make_gate_reads_the_environment_at_call_time_and_uses_the_configured_limits():
    s = AppConfig(access_code_attempts=2, access_code_lockout_seconds=5)
    assert not bs.make_gate(s, {}).required and bs.make_gate(s, {"APP_ACCESS_CODE": "x"}).required and bs.make_gate(s, {"APP_ACCESS_CODE": "x"}).max_attempts == 2


# ---- build_resources with fake factories ---------------------------------------------------------------------------------------------

class FakeLexical:
    def __init__(self, n=8):
        self.n = n

    def count(self):
        return self.n


class FakeQdrant:
    """A served collection: its size, its last verified build and the embedder it records."""

    name = "dev281_arctic_headers"

    def __init__(self, n=8, verified=8, model="snowflake-arctic-embed-l-v2.0@cortex-ai_embed", signature="sig" * 8):
        self.n, self._verified, self._model, self.signature = n, verified, model, signature

    def count(self):
        return self.n

    def verified_chunks(self):
        return self._verified

    def get_embed_model(self):
        return self._model

    def get_signature(self):
        return self.signature


class FakeCortexEmbedder:
    """What ``Factories.make_embedder`` returns in tests: a Cortex-shaped embedder that never leaves the process."""

    name, revision = "snowflake-arctic-embed-l-v2.0", "cortex-ai_embed"

    def encode_query(self, text):
        return [0.0] * 4


class FakeProbe:
    def __init__(self, ok=True, detail="reachable (SELECT 1)"):
        self.ok, self.detail, self.calls = ok, detail, 0

    def check(self):
        self.calls += 1
        return self.ok, self.detail


class FakeExpander:
    identity = "hyde:claude-haiku-5-5:test"

    def __call__(self, question):
        return [("a hypothetical passage", "document")]


def factories(store=None, lexical=8, probe=None, expander=None, **over):
    from rag_core.gateway import LLMGateway
    from tests.unit.rag_core_fakes import ScriptedProvider, ok

    base = dict(open_qdrant=lambda cfg, env: (store or FakeQdrant(), FakeLexical(lexical)), make_embedder=lambda cfg, env: FakeCortexEmbedder(),
                make_retriever=lambda store, embedder, lexical, cfg, executors: FakeRetriever(),
                make_gateway=lambda rag_cfg: LLMGateway([ScriptedProvider("groq", "m", [ok("hi")])]),
                make_query_expander=lambda cfg, env: FakeExpander() if expander is None else expander, make_cortex_probe=lambda env: probe or FakeProbe(),
                fts5_available=lambda: True)
    base.update(over)
    return bs.Factories(**base)


QDRANT_ENV = {"ADVRAG_STORE": "qdrant", "QDRANT_CLUSTER_ENDPOINT": "https://x.cloud.qdrant.io", "QDRANT_API_KEY": "secret-key-value",
              "SNOWFLAKE_ACCOUNT_URL": "u", "SNOWFLAKE_PAT": "t", "LANGFUSE_PUBLIC_KEY": "p", "LANGFUSE_SECRET_KEY": "s"}


def build(tmp_path, *, env=None, fac=None):
    from config import cfg

    return bs.build_resources(cfg, QDRANT_ENV if env is None else env, factories=fac or factories(), root=tmp_path)


def failed(res):
    return [c.name for c in res.selfcheck.failures]


def test_a_healthy_serving_stack_builds_a_ready_service_with_every_check_passing_and_version_info(tmp_path):
    res = build(tmp_path)
    assert res.ready and res.selfcheck.ok and failed(res) == [] and res.service is not None and res.daily.cap == 80 and res.reader is not None
    names = {c.name for c in res.selfcheck.checks}
    assert {"FTS5 (SQLite full-text search)", "Qdrant settings present", "Snowflake Cortex reachable", "Vector store and lexical index open", "Chunk count equals the lexical index",
            "Chunk count equals the verified build", "Collection holds this embedder's vectors", "Embedder warm-up (one dummy query)", "Snowflake credentials present",
            "Langfuse keys present"} <= names
    assert not any("Embedding model in the local cache" in n or "Cloudflare" in n or "reranker" in n.lower() for n in names)  # nothing local is needed or checked
    v = res.version_info
    assert res.index_dir == "qdrant:dev281_arctic_headers" and v["chunk_count"] == 8 and v["index_version"].startswith("8:") and v["manifest"] is None
    assert v["embedder"] == {"name": "snowflake-arctic-embed-l-v2.0", "revision": "cortex-ai_embed", "query_prefix": "query: "}
    assert v["query_transform"] == "hyde:claude-haiku-5-5:test" and "reranker" not in v and v["retrieval"]["top_k"] == 5 and v["retrieval"]["candidate_k"] == 20
    assert v["generator"]["model"] == "claude-sonnet-5-5" and res.warmup_ms is not None and res.llm_key_present and res.langfuse_keys_present and res.tracing_on
    assert res.service.query_expander is not None and not hasattr(res, "reranker_available")
    assert not any("secret-key-value" in c.detail for c in res.selfcheck.checks)
    from config import cfg

    assert res.executors.workers["db"] == cfg.store.qdrant.serving_db_workers
    res.executors.shutdown()


def test_the_served_settings_are_the_frozen_configuration():
    """Served = measured by construction: the collection, top_k, fusion and transform of ``config.yaml`` are those of ``eval/final_freeze.json``."""
    from config import cfg
    from rag_core.config import RagConfig

    frozen = json.loads((ROOT / "eval" / "final_freeze.json").read_text(encoding="utf-8"))["frozen_configuration"]
    arm, served = frozen["arm"], cfg.store.qdrant
    assert served.serving == frozen["collection_of_arm"] == arm["backend"] and getattr(served.collections, served.serving) == "dev281_arctic_headers"
    assert served.serving_transform == arm["transform"] and served.query_prefix == frozen["query_prefix"]
    rag = RagConfig.from_config(cfg)
    assert (rag.retrieval_mode, rag.fusion, rag.rrf_k, rag.vector_weight, rag.lexical_weight, rag.candidate_k) == (
        arm["mode"], arm["fusion"], arm["rrf_k"], arm["vector_weight"], arm["lexical_weight"], frozen["candidate_k"])
    assert rag.top_k == 5  # B1, the generation arm built on R4, sent its top 5 passages to the model (the retrieved top 10 is the retrieval metric's depth)


@pytest.mark.parametrize("env_over,fac,expect", [
    ({"QDRANT_API_KEY": None}, factories(), "Qdrant settings present"),
    ({}, factories(lexical=7), "Chunk count equals the lexical index"),
    ({}, factories(FakeQdrant(verified=9)), "Chunk count equals the verified build"),
    ({}, factories(FakeQdrant(model="other@1")), "Collection holds this embedder's vectors"),
    ({}, factories(open_qdrant=lambda cfg, env: (_ for _ in ()).throw(RuntimeError("no such collection"))), "Vector store and lexical index open"),
    ({}, factories(fts5_available=lambda: False), "FTS5 (SQLite full-text search)"),
    ({}, factories(probe=FakeProbe(False, "not reachable: network")), "Snowflake Cortex reachable"),
    ({"SNOWFLAKE_PAT": None}, factories(), "Snowflake credentials present"),
    ({"ADVRAG_STORE": "chroma"}, factories(), "Store backend"),
    ({"ADVRAG_STORE": "faiss"}, factories(), "Store backend"),
    ({}, factories(make_retriever=lambda s, e, lex, c, x: SimpleNamespace(retrieve=lambda *a, **k: (_ for _ in ()).throw(OSError("cortex down")), embedder=None)),
     "Embedder warm-up (one dummy query)"),
])
def test_every_failed_fatal_check_is_reported_by_name_without_raising_and_without_a_service(tmp_path, env_over, fac, expect):
    env = {k: v for k, v in (QDRANT_ENV | env_over).items() if v is not None}
    res = build(tmp_path, env=env, fac=fac)
    assert not res.ready and expect in failed(res) and res.service is None
    assert all(isinstance(c.detail, str) and c.detail for c in res.selfcheck.checks)


def test_missing_langfuse_keys_are_a_warning_and_values_never_appear_in_any_check(tmp_path):
    secret = "gsk_SUPERSECRETVALUE0123456789"
    healthy = build(tmp_path, env=QDRANT_ENV | {"SNOWFLAKE_ACCOUNT_URL": secret + "u", "SNOWFLAKE_PAT": secret, "LANGFUSE_SECRET_KEY": secret + "x", "LANGFUSE_PUBLIC_KEY": "pk-" + secret})
    assert secret not in json.dumps([c.__dict__ for c in healthy.selfcheck.checks]) and healthy.llm_key_present
    res = build(tmp_path, env={k: v for k, v in QDRANT_ENV.items() if not k.startswith("LANGFUSE")})
    assert res.ready and res.llm_key_present and not res.langfuse_keys_present and {c.name for c in res.selfcheck.warnings} == {"Langfuse keys present"}
    assert res.tracing_on is False


def test_build_resources_never_raises_even_if_the_artifacts_cannot_be_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(bs, "load_artifacts", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    res = build(tmp_path)
    assert res.ready and res.artifacts.problems == ["artifacts could not be loaded (RuntimeError)"]


def test_a_serving_stack_without_a_transform_has_no_expander(tmp_path):
    res = build(tmp_path, fac=factories(make_query_expander=lambda cfg, env: None))
    assert res.ready and res.service.query_expander is None and res.version_info["query_transform"] is None


def test_the_real_embedder_factory_is_arctic_on_cortex_with_the_query_prefix_and_fails_typed_without_credentials():
    from config import cfg
    from rag_core.errors import ProviderError

    e = bs._make_cortex_embedder(cfg, {"SNOWFLAKE_ACCOUNT_URL": "https://acct.snowflakecomputing.com", "SNOWFLAKE_PAT": "token"})
    assert (e.name, e.revision, e.query_prefix, e.dims) == ("snowflake-arctic-embed-l-v2.0", "cortex-ai_embed", "query: ", 1024)
    nokey = bs._make_cortex_embedder(cfg, {})
    with pytest.raises(ProviderError):
        nokey.encode_query("a question")
    assert bs._make_query_expander(cfg, {}).identity.startswith("hyde:claude-haiku-5-5:")
    assert bs._make_query_expander(SimpleNamespace(store=SimpleNamespace(qdrant=SimpleNamespace(serving_transform=""))), {}) is None


def test_the_serving_path_imports_no_local_model_library():
    import subprocess
    import sys

    code = ("import sys, api.main, app.bootstrap, rag.retriever, rag.snowflake_embedder, rag.query_transform, rag_core.service\n"
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'transformers', 'sentence_transformers', 'chromadb', 'onnxruntime'))\n"
            "print(bad)\nsys.exit(1 if bad else 0)")
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr


# ---- threads -------------------------------------------------------------------------------------------------------------------------

def test_the_server_builds_the_retrieval_pools_from_the_config_and_no_lock(tmp_path):
    seen = {}

    def make_retriever(store, embedder, lexical, cfg, executors):
        seen["executors"] = executors
        return FakeRetriever()

    res = build(tmp_path, fac=factories(make_retriever=make_retriever))
    assert res.ready and res.executors is seen["executors"] and type(res.service.retriever) is FakeRetriever  # nothing wraps it
    assert res.executors.workers["embed"] == res.settings.embed_workers
    res.executors.shutdown()



def test_an_fts_index_can_be_used_from_another_thread_only_when_asked_to(tmp_path):
    from rag.lexical import SqliteFtsIndex

    def count_in_thread(index):
        out = []
        t = threading.Thread(target=lambda: out.append(_try(index)))
        t.start()
        t.join()
        return out[0]

    def _try(index):
        try:
            return index.count()
        except Exception as exc:  # noqa: BLE001
            return type(exc).__name__

    assert count_in_thread(SqliteFtsIndex(tmp_path / "a.sqlite3")) == "ProgrammingError"  # the default is unchanged
    assert count_in_thread(SqliteFtsIndex(tmp_path / "b.sqlite3", check_same_thread=False)) == 0


# ---- the artifact builder --------------------------------------------------------------------------------------------------------------

def test_the_committed_artifacts_equal_a_fresh_build_from_the_run_folders():
    results, papers = ar.build(ROOT)
    have = json.loads((ROOT / "app_data" / "results.json").read_text(encoding="utf-8"))
    assert ar.strip_volatile(have) == json.loads(json.dumps(ar.strip_volatile(results), ensure_ascii=False)), "app_data/results.json is stale: run scripts/build_app_artifacts.py"
    assert json.loads((ROOT / "app_data" / "papers.json").read_text(encoding="utf-8")) == json.loads(json.dumps(papers, ensure_ascii=False))


def test_every_section_of_the_built_results_has_an_existing_run_folder_and_a_matching_fingerprint():
    results = json.loads((ROOT / "app_data" / "results.json").read_text(encoding="utf-8"))
    assert ar.validate(results, ROOT) == []
    for key in ("retrieval_test", "retrieval_dev", "setting_comparison", "generation"):
        scope = results[key]["scope"]
        assert scope["label"] in ar.SCOPE_LABELS and (ROOT / scope["run_folder"]).is_dir() and len(scope["code_fingerprint"]) == 64 and scope["n_questions"] > 0
    assert results["retrieval_test"]["scope"]["label"] == "TEST" and results["generation"]["scope"]["label"] == "EXPLORATORY" and results["retrieval_dev"]["scope"]["label"] == "DEV"


def test_the_builder_fails_when_a_section_lacks_a_source_run_folder_a_scope_or_a_fingerprint():
    results = json.loads((ROOT / "app_data" / "results.json").read_text(encoding="utf-8"))
    broken = json.loads(json.dumps(results))
    del broken["retrieval_test"]["scope"]["run_folder"]
    assert any("no existing source run folder" in p for p in ar.validate(broken, ROOT))
    broken = json.loads(json.dumps(results))
    broken["generation"]["scope"]["run_folder"] = "runs/gen/does_not_exist"
    assert any("generation.scope" in p for p in ar.validate(broken, ROOT))
    broken = json.loads(json.dumps(results))
    del broken["retrieval_dev"]["scope"]
    assert any("no scope" in p for p in ar.validate(broken, ROOT))
    broken = json.loads(json.dumps(results))
    broken["retrieval_test"]["scope"]["code_fingerprint"] = "0" * 64
    assert any("does not match" in p for p in ar.validate(broken, ROOT))
    broken = json.loads(json.dumps(results))
    broken["generation"]["scope"]["label"] = "FINAL"
    assert any("label" in p for p in ar.validate(broken, ROOT))
    broken = json.loads(json.dumps(results))
    broken["claims_log"][0]["run_folders"] = []
    assert any("no source run folder" in p for p in ar.validate(broken, ROOT))
    broken = json.loads(json.dumps(results))
    broken["brand_new_section"] = {"x": 1.5}
    assert any("brand_new_section" in p and "no scope" in p for p in ar.validate(broken, ROOT))


def test_the_claims_log_crosscheck_catches_a_test_number_that_differs_from_the_published_one():
    results = json.loads((ROOT / "app_data" / "results.json").read_text(encoding="utf-8"))
    rows = ar.parse_claims_log((ROOT / "docs" / "CLAIMS_LOG.md").read_text(encoding="utf-8"))
    assert ar.crosscheck_claims(results["retrieval_test"], rows) == []
    checked = [r for r in rows if r["metric"].startswith(("TEST frozen configuration D", "TEST arm"))]
    assert len(checked) >= 6  # the log states several of the TEST means, so the check is not vacuous
    tampered = json.loads(json.dumps(results["retrieval_test"]))
    tampered["arms"][1]["metrics"]["nDCG@10"]["mean"] += 0.01
    assert any("D nDCG@10" in p for p in ar.crosscheck_claims(tampered, rows))


def test_the_builder_refuses_a_run_folder_that_was_modified_after_the_run(tmp_path):
    run = tmp_path / "runs" / "eval" / "r1"
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    (run / "SHA256SUMS").write_text(f"{'0' * 64}  config.json\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match SHA256SUMS"):
        ar.load_run(tmp_path, "runs/eval/r1")
    with pytest.raises(SystemExit, match="not found"):
        ar.load_run(tmp_path, "runs/eval/missing")


def test_claims_log_parsing_extracts_metric_value_folders_and_fingerprint():
    text = ("| Metric | Value | Run folder | Code fingerprint | Scope note |\n|---|---|---|---|---|\n"
            f"| **TEST** thing: nDCG@10 | 0.456 | `runs/eval/x` (`runs/analysis/y.txt`) | `{'a' * 64}` | a | b note |\n| not a row |\n")
    (row,) = ar.parse_claims_log(text)
    assert row["metric"] == "TEST thing: nDCG@10" and row["value"] == "0.456" and row["run_folders"] == ["runs/eval/x", "runs/analysis/y.txt"] and row["code_fingerprint"] == "a" * 64
    assert row["scope_note"] == "a|b note"


def test_the_examples_are_public_dev_questions_one_per_paper_chosen_by_a_stated_rule():
    papers = json.loads((ROOT / "app_data" / "papers.json").read_text(encoding="utf-8"))
    ex = papers["examples"]
    assert len(ex["items"]) == ar.EXAMPLES and len({i["paper_id"] for i in ex["items"]}) == ar.EXAMPLES and "sha256" in ex["rule"] and "not representative" in ex["rule"]
    golden = json.loads((ROOT / "eval" / "datasets" / "qasper_dev" / "golden_set_v2.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "eval" / "datasets" / "qasper_dev" / "split.json").read_text(encoding="utf-8"))
    dev_ids = set(split["dev"])
    by_id = {q["id"]: q for q in golden["questions"]}
    for item in ex["items"]:
        assert item["question_id"] in dev_ids and by_id[item["question_id"]]["question"] == item["question"]  # taken from the DEV split, never from the test split
    assert len(papers["papers"]) == 281 and papers["source"]["license"].startswith("Qasper, CC BY")


# ---- the served collection -------------------------------------------------------------------------------------------------------------

def test_the_serving_target_must_be_a_configured_collection_and_any_name_is_allowed():
    from config import cfg
    from db import serving

    assert serving.serving_target(cfg, {}) == "dev281_arctic_headers"
    assert serving.serving_target(cfg, {"ADVRAG_SERVING": "dev281_minilm_raw"}) == "dev281_minilm_raw"  # no suffix rule: the embedder is checked against the collection's record
    with pytest.raises(ValueError, match="collections"):
        serving.serving_target(cfg, {"ADVRAG_SERVING": "nothing"})
    assert not hasattr(serving, "uses_remote_embedder")


def test_the_paper_list_is_the_corpus_of_the_served_collection():
    """The Chat tab's paper list and source-card titles must cover every paper the served Qdrant collection can return."""
    from config import load_config
    from scripts import build_dev281

    served = load_config().store.qdrant.serving
    assert served in build_dev281.TARGETS, f"{served} is not built by scripts/build_dev281.py: point eval/app_results.CORPUS at its corpus"
    assert (ROOT / ar.CORPUS).resolve() == build_dev281.CORPUS.resolve()
    papers = json.loads((ROOT / "app_data" / "papers.json").read_text(encoding="utf-8"))
    corpus = json.loads(build_dev281.CORPUS.read_text(encoding="utf-8"))
    assert {p["id"] for p in papers["papers"]} == set(corpus) and all(p["title"] for p in papers["papers"])
