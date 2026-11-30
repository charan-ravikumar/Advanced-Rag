"""The store copy, the H7 runner and the H7 decision rule, with two local Chroma stores standing in for the two backends."""

import json
from pathlib import Path

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings

from config import cfg
from db.store import build_store
from eval.gold_spans import GoldSpan
from eval.h7_decision import MARGIN, check_runs, choose, decide, passes, report
from eval.run_retrieval_eval import preregistration_info
from eval.run_store_eval import (
    PREREG_FILE,
    PREREG_HASH_FILE,
    STORE_ARMS,
    FixedQueryEmbedder,
    check_same_data,
    h7_arm,
    main,
)
from rag.chunk_adapter import adapt_document, qasper_to_document
from rag.embedders import HashEmbedder
from rag.lexical import SqliteFtsIndex
from rag.store_copy import CopyError, copy_store, store_digest

ROOT = Path(__file__).resolve().parents[2]
EMB = HashEmbedder()
CORPUS = {f"p{i}": {"title": f"T{i}", "abstract": f"Abstract about subject{i} datasets. " * 4,
                    "full_text": [{"section_name": "Methods", "paragraphs": [f"The subject{i} method trains models. " * 6]}]}
          for i in range(4)}


def store_at(path):
    return build_store(cfg, "recursive", client=chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False)))


@pytest.fixture
def source(tmp_path):
    store = store_at(tmp_path / "source")
    for doc_id, paper in CORPUS.items():
        chunks = adapt_document(qasper_to_document(doc_id, paper), doc_id, "recursive", embedder=EMB).chunks
        store.upsert(chunks, EMB.encode([c.text for c in chunks]))
    store.set_signature("sig-1")
    return store


# ---- copy ------------------------------------------------------------------------------------

def test_a_copy_holds_the_same_data_and_a_rerun_writes_nothing(tmp_path, source):
    target, lexical = store_at(tmp_path / "target"), SqliteFtsIndex(tmp_path / "lex.sqlite3")
    first = copy_store(source, target, lexical)
    assert first["vector_rows_written"] == first["chunks"] == source.count() == lexical.count()
    assert store_digest(target) == store_digest(source) == first["digest"] and target.get_signature() == "sig-1"
    second = copy_store(source, target, lexical)
    assert second["vector_rows_written"] == 0 and second["lexical_rows_written"] == 0 and second["digest"] == first["digest"]
    lexical.delete_by_doc("p1")
    third = copy_store(source, target, lexical)
    assert third["vector_rows_written"] == 0 and third["lexical_rows_written"] == third["chunks"]


def test_a_changed_vector_is_noticed_and_repaired(tmp_path, source):
    target, lexical = store_at(tmp_path / "target"), SqliteFtsIndex(tmp_path / "lex.sqlite3")
    copy_store(source, target, lexical)
    chunk = next(target.iter_chunks())
    before = store_digest(target)
    target.upsert([chunk], [np.eye(1, 64, 3, dtype=np.float32)[0]])
    assert store_digest(target) != before
    assert copy_store(source, target, lexical)["vector_rows_written"] and store_digest(target) == before


def test_a_target_with_other_data_is_refused_and_nothing_is_deleted(tmp_path, source):
    target, lexical = store_at(tmp_path / "target"), SqliteFtsIndex(tmp_path / "lex.sqlite3")
    copy_store(source, target, lexical)
    n = source.count()
    source.delete_by_doc("p0")
    with pytest.raises(CopyError, match="does not have"):
        copy_store(source, target, lexical)
    assert target.count() == n
    target.set_signature("other")
    with pytest.raises(CopyError, match="another chunking"):
        copy_store(source, target, lexical)
    with pytest.raises(CopyError, match="empty"):
        copy_store(store_at(tmp_path / "empty"), target, lexical)


# ---- runner ----------------------------------------------------------------------------------

def write_dataset(tmp_path):
    import hashlib

    questions = []
    for i in range(4):
        text = CORPUS[f"p{i}"]["full_text"][0]["paragraphs"][0].strip()
        span = GoldSpan(f"p{i}", "Methods", 1, 0, len(text), 0, "exact").to_dict()
        questions.append({"id": f"q{i}", "paper_id": f"p{i}", "question": f"How is the subject{i} method trained?", "answerable": True,
                          "gold_evidence": [text], "gold_spans": [span]})
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"golden_set_sha256": hashlib.sha256(golden.read_bytes()).hexdigest(),
                                 "dev": ["q0", "q1", "q2"], "test": ["q3"]}), encoding="utf-8")
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps(CORPUS), encoding="utf-8")
    return ["--golden", str(golden), "--split-file", str(split), "--corpus", str(corpus), "--out", str(tmp_path / "runs")]


def builder(tmp_path, source, second=None):
    def build(queries, candidate_k):
        lexicals = []
        stores = {}
        for i, arm in enumerate(STORE_ARMS):
            store = source if arm == "chroma" else (second or source)
            lexical = SqliteFtsIndex(tmp_path / f"{arm}.sqlite3")
            lexical.upsert(store.get_all())
            lexicals.append(lexical)
            stores[arm] = (store, lexical)
        return stores, FixedQueryEmbedder(EMB, queries), {"server": "fake"}

    return build


def test_the_runner_scores_only_dev_questions_for_the_three_arms(tmp_path, source):
    args = write_dataset(tmp_path)
    for mode in ("paper", "corpus"):
        assert main(["--mode", mode, *args], stores_builder=builder(tmp_path, source)) == 0
    runs = sorted((tmp_path / "runs").iterdir())
    assert len(runs) == 2
    configs, rows = {}, {}
    for run in runs:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        lines = [json.loads(line) for line in (run / "per_question.jsonl").read_text(encoding="utf-8").splitlines()]
        assert {r["question_id"] for r in lines} == {"q0", "q1", "q2"} and {r["arm"] for r in lines} == set(STORE_ARMS)
        configs[config["eval_mode"]], rows[config["eval_mode"]] = config, lines
    assert (configs["paper"]["top_k"], configs["paper"]["candidate_k"]) == (10, 20)
    assert (configs["corpus"]["top_k"], configs["corpus"]["candidate_k"]) == (50, 100)
    assert all("Recall@50" in r["metrics"] for r in rows["corpus"])
    assert configs["paper"]["split"] == "dev" and configs["paper"]["preregistration"]["recorded_sha256"]
    check_runs(configs)
    result = decide(rows)  # identical stores: no difference at all, so both arms pass and the plainer one is chosen
    assert result["primary"]["supported"] and result["primary"]["chosen"] == "pg_tsv" and result["sensitivity_agrees"]
    assert "H7 SUPPORTED" in report(result)


def test_the_runner_has_no_way_to_evaluate_the_test_split():
    with pytest.raises(SystemExit):
        main(["--mode", "paper", "--split", "test"])


def test_the_runner_refuses_stores_that_differ(tmp_path, source):
    other = store_at(tmp_path / "other")
    chunks = source.get_all()
    vectors = source.get_vectors([c.chunk_id for c in chunks])
    vectors[chunks[0].chunk_id] = vectors[chunks[0].chunk_id] + 0.5
    other.upsert(chunks, [vectors[c.chunk_id] for c in chunks])
    with pytest.raises(SystemExit, match="same chunks and vectors"):
        main(["--mode", "paper", *write_dataset(tmp_path)], stores_builder=builder(tmp_path, source, other))
    short = SqliteFtsIndex(tmp_path / "short.sqlite3")
    short.upsert(chunks[1:])
    with pytest.raises(SystemExit, match="lexical index"):
        check_same_data({"chroma": (source, short)})


def test_the_runner_refuses_a_changed_pre_registration(tmp_path, source):
    changed = tmp_path / "prereg.md"
    changed.write_text(PREREG_FILE.read_text(encoding="utf-8") + "\nOne more rule.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no longer matches"):
        main(["--mode", "paper", *write_dataset(tmp_path)], stores_builder=builder(tmp_path, source), prereg=changed)


def test_the_recorded_pre_registration_is_intact():
    info = preregistration_info(PREREG_FILE, PREREG_HASH_FILE)
    assert info["recorded_sha256"] == info["sha256_original_text"]


def test_every_arm_uses_arm_ds_retrieval_configuration():
    from eval.run_retrieval_eval import ARMS

    d = ARMS["D"]
    for name in STORE_ARMS:
        a = h7_arm(name)
        assert (a.strategy, a.mode, a.fusion, a.rrf_k, a.vector_weight, a.lexical_weight, a.rerank) == \
            (d.strategy, d.mode, d.fusion, d.rrf_k, d.vector_weight, d.lexical_weight, d.rerank)


def test_each_question_is_embedded_once_for_all_arms():
    calls = []

    class Counting(HashEmbedder):
        def encode_query(self, text):
            calls.append(text)
            return super().encode_query(text)

    fixed = FixedQueryEmbedder(Counting(), ["a", "b", "a"])
    fixed.encode_query("a")
    fixed.encode_query("a")
    assert calls == ["a", "b"] and fixed.digest() == FixedQueryEmbedder(HashEmbedder(), ["b", "a"]).digest()


# ---- decision rule -------------------------------------------------------------------------------

def interval(low, high=1.0):
    return {"ci_low": low, "ci_high": high}


def test_an_arm_passes_only_when_every_lower_bound_is_above_the_margin():
    assert MARGIN == -0.02
    assert passes([interval(-0.0199), interval(0.1)])
    assert not passes([interval(-0.02), interval(0.1)]) and not passes([interval(0.1), interval(-0.5)]) and not passes([])


def test_the_choice_between_passing_arms():
    both = ["pg_bm25", "pg_tsv"]
    assert choose([], []) is None and choose(["pg_bm25"], []) == "pg_bm25" and choose(["pg_tsv"], []) == "pg_tsv"
    assert choose(both, [interval(-0.01, 0.01)] * 2) == "pg_tsv"
    assert choose(both, [interval(0.001, 0.05), interval(-0.01, 0.01)]) == "pg_bm25"
    assert choose(both, [interval(0.001, 0.05), interval(-0.05, -0.001)]) == "pg_tsv"


def rows_for(mode, shift):
    metric = {"paper": "nDCG@10", "corpus": "Recall@50"}[mode]
    secondary = {"paper": ("MRR", "HitRate@5", "EvidenceRecall@10"), "corpus": ("nDCG@10", "DocHit@10")}[mode]
    rng = np.random.default_rng(0)
    base = rng.uniform(0.2, 0.8, 60)
    return [{"arm": arm, "question_id": f"q{i}", "paper_id": f"p{i // 2}",
             "metrics": {metric: base[i] + shift[arm], **{m: 0.5 for m in secondary}}}
            for i in range(60) for arm in ("chroma", "pg_bm25", "pg_tsv")]


def test_the_rule_is_applied_to_both_metrics():
    shift = {"chroma": 0.0, "pg_bm25": 0.0, "pg_tsv": -0.05}
    result = decide({"paper": rows_for("paper", shift), "corpus": rows_for("corpus", shift)})
    assert result["primary"]["arms"]["pg_bm25"]["passes"] and not result["primary"]["arms"]["pg_tsv"]["passes"]
    assert result["primary"]["chosen"] == "pg_bm25"
    mixed = decide({"paper": rows_for("paper", {"chroma": 0, "pg_bm25": 0, "pg_tsv": 0}), "corpus": rows_for("corpus", shift | {"pg_bm25": -0.05})})
    assert not mixed["primary"]["arms"]["pg_bm25"]["passes"] and mixed["primary"]["chosen"] is None and not mixed["primary"]["supported"]
    assert "NOT SUPPORTED" in report(mixed)


def test_runs_that_are_not_a_pair_are_refused():
    good = {m: {"experiment": "H7", "split": "dev", "eval_mode": m, "code_fingerprint": "f", "preregistration": {"sha256_original_text": "p"},
                "stores": {"chroma": {"store_digest": "d"}}, "golden_set": {"sha256": "g"}} for m in ("paper", "corpus")}
    check_runs(good)
    for key, value in (("split", "test"), ("code_fingerprint", "other"), ("stores", {"chroma": {"store_digest": "x"}})):
        bad = json.loads(json.dumps(good))
        bad["corpus"][key] = value
        with pytest.raises(SystemExit):
            check_runs(bad)
