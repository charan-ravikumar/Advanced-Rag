"""eval/run_h11.py and eval/h11_decision.py: saved run files, made-up rows and fakes only. No network, no store, no credential."""

import json

import numpy as np
import pytest

from eval import h11_decision as dec
from eval import run_baseline_eval as base
from eval import run_h11 as h11
from eval.compare import clustered_bootstrap
from eval.disk_cache import DiskCache
from eval.gen_arms import context_hash
from eval.run_retrieval_eval import preregistration_info
from rag_core.config import RagConfig
from rag_core.gateway import LLMGateway
from rag_core.prompt_store import LocalPromptStore
from tests.unit.test_baseline_eval import QUESTIONS, FakeProvider, _paragraph, ref


def test_the_preregistration_matches_its_recorded_hash():
    info = preregistration_info(h11.PREREG_FILE, h11.PREREG_HASH_FILE)
    assert info["recorded_sha256"] == info["sha256_original_text"]
    text = h11.PREREG_FILE.read_text(encoding="utf-8")
    assert "The Sonnet arm already exists" in text and h11.SONNET_RUN.name in text and f"**{dec.MARGIN}**" in text


def test_the_price_file_agrees_with_config_and_prices_the_cheap_model():
    from config import cfg

    prices = h11.load_prices()["prices"]
    served = RagConfig.from_config(cfg).prices
    # the file records the Nov 20 table that H11 ran under; the judge's price changed in the Dec 7 table, so only the two H11 models are compared
    assert all(prices[m] == served[m] for m in (h11.CHEAP, h11.SONNET))
    assert prices[h11.CHEAP]["input"] < prices[h11.SONNET]["input"] and prices[h11.CHEAP]["output"] < prices[h11.SONNET]["output"]


def test_only_dev_questions_are_selected():
    golden = QUESTIONS + [{"id": "t", "paper_id": "p3", "question": "q", "answerable": False, "references": []}]
    split = {"dev": ["a", "u"], "test": ["t"]}
    assert [q["id"] for q in h11.dev_questions(golden, split)] == ["a", "u"]
    assert [q["id"] for q in h11.dev_questions(golden, split, limit=2)] == ["a", "u"]


def test_the_real_dev_set_holds_no_test_question():
    golden = json.loads((base.DATASET_DIR / "golden_set_v2.json").read_text(encoding="utf-8"))["questions"]
    split = json.loads((base.DATASET_DIR / "split.json").read_text(encoding="utf-8"))
    chosen = h11.dev_questions(golden, split)
    assert not {q["id"] for q in chosen} & set(split["test"])
    assert (sum(q["answerable"] for q in chosen), sum(not q["answerable"] for q in chosen)) == (174, 19)


def test_settings_that_differ_from_the_sonnet_run_are_named():
    saved, _, _ = base.load_run(h11.SONNET_RUN)
    from config import cfg
    from rag_core.prompt_store import describe_prompts

    expected = h11.expected_settings(RagConfig.from_config(cfg), describe_prompts(LocalPromptStore()), saved["store"], saved["golden_set_sha256"])
    assert h11.settings_mismatches(expected, saved) == []  # today's code asks what the saved run asked
    assert h11.settings_mismatches(expected | {"generator.temperature": 0.7, "prompts": {}}, saved) == ["generator.temperature", "prompts"]


def test_a_different_context_is_detected():
    hit = base.oracle_context("p1", [ref()], [_paragraph("The colours are red and green.")]).hits
    saved = [{"question_id": "a", "baseline": "B1", "mode": m, "context_hash": context_hash(hit)} for m in ("short", "long")]
    assert h11.context_mismatches(QUESTIONS[:1], {"a": hit}, saved, 5) == []
    assert h11.context_mismatches(QUESTIONS[:1], {"a": []}, saved, 5) == ["a"]
    assert h11.context_mismatches(QUESTIONS, {"a": hit, "u": hit}, saved, 5) == ["u"]


def test_only_b1_is_generated(tmp_path):
    provider = FakeProvider()
    generator = base.Generator(LLMGateway([provider]), RagConfig(), DiskCache(tmp_path / "gen"), LocalPromptStore(), "v1")
    hit = base.oracle_context("p1", [ref()], [_paragraph("The colours are red and green.")]).hits
    session = base.evaluate(QUESTIONS, lambda q: hit, lambda q: [], generator, None, {}, workers=2, log=lambda m: None, baselines=h11.ARMS)
    assert sorted(r["arm"] for r in session["rows"]) == ["B1_long", "B1_long", "B1_short", "B1_short"]
    assert all(r["attempts"] == 1 for r in session["rows"])
    assert sorted(base.summarize(session, h11.ARMS)["cells"]) == ["B1_long", "B1_short"]


def test_the_latency_probe_alternates_which_model_goes_first(tmp_path):
    order = []

    class Recording(FakeProvider):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def stream(self, *a, **kw):
            order.append(self.tag)
            yield from super().stream(*a, **kw)

    generators = {t: base.Generator(LLMGateway([Recording(t)]), RagConfig(), DiskCache(tmp_path / t), LocalPromptStore(), "v1") for t in "SH"}
    hit = base.oracle_context("p1", [ref()], [_paragraph("The colours are red and green.")]).hits
    rows, failures = h11.measure(QUESTIONS, {"a": hit, "u": hit}, generators, 5, {}, log=lambda m: None)
    assert order == ["S", "H", "S", "H", "H", "S", "H", "S"] and not failures
    assert sorted(h11.latency_cells(rows)) == ["H_long", "H_short", "S_long", "S_short"]


def test_the_bootstrap_equals_the_comparison_scripts_bootstrap():
    rng = np.random.default_rng(1)
    diffs, papers = rng.normal(size=40), [f"p{i % 7}" for i in range(40)]
    observed, samples = dec.clustered_difference(np.column_stack([diffs, np.ones(40)]), papers, lambda s: s[:, 0] / s[:, 1])
    ours, theirs = dec.summarize_difference(observed, samples), clustered_bootstrap(diffs, papers)
    assert ours["difference"] == pytest.approx(theirs["mean_diff"])
    assert (ours["ci_low"], ours["ci_high"], ours["p_two_sided"]) == pytest.approx((theirs["ci_low"], theirs["ci_high"], theirs["p_value"]))


def rows(*, f1=0.5, unsupported=1, cost=0.01, latency=1000.0, n=40):
    out = []
    for i in range(n):
        common = {"question_id": f"q{i:02}", "paper_id": f"p{i % 10}", "baseline": "B1", "answerable": i % 4 != 0, "abstained": False,
                  "errors": [], "cost_usd": cost, "attempts": 1, "context_hash": "c", "latency_ms": latency + i}
        short = {"AnswerF1": f1, "JudgeCorrect_all": 1.0} if common["answerable"] else {}
        out.append(common | {"mode": "short", "arm": "B1_short", "metrics": short, "counts": {}})
        out.append(common | {"mode": "long", "arm": "B1_long", "metrics": {}, "counts": {"judged_claims": 20, "supported_claims": 20 - unsupported}})
    return out


def probe(s, h):
    return [r | {"arm": f"{a}_{r['mode']}"} for a, source in (("S", s), ("H", h)) for r in source]


@pytest.mark.parametrize("cheap,serve,failing", [
    ({"cost": 0.001}, True, []),
    ({"cost": 0.001, "f1": 0.45}, False, ["answer_f1"]),  # 5 points lower Answer-F1
    ({"cost": 0.001, "unsupported": 2}, False, ["unsupported_claim_rate"]),  # 5 points more unsupported claims
    ({"cost": 0.02}, False, ["cost_per_verified_correct_usd"]),
    ({"cost": 0.001, "f1": 0.48}, True, []),  # 2 points lower is inside the margin when every question agrees
])
def test_the_decision_rule(cheap, serve, failing):
    sonnet, haiku = rows(), rows(**cheap)
    result = dec.decide(sonnet, [haiku, haiku], probe(sonnet, haiku))
    assert result["serve_cheaper_model"] is serve and result["sensitivity_holm"]["agrees"]
    assert [n for n, d in result["primary"].items() if not d["passes"]] == failing
    assert "DECISION" in dec.report(result)


def test_pooled_rates_costs_and_latency_by_hand():
    sonnet, haiku = rows(), rows(cost=0.001, latency=400.0)
    result = dec.decide(sonnet, [haiku, rows(cost=0.001, unsupported=3)], probe(sonnet, haiku))
    assert result["primary"]["unsupported_claim_rate"]["S"] == pytest.approx(0.05)
    assert result["primary"]["unsupported_claim_rate"]["H"] == pytest.approx(0.10)  # (1 + 3) of 40 claims per question
    assert result["primary"]["cost_per_verified_correct_usd"]["S"] == pytest.approx(40 * 0.01 / 30)
    assert result["secondary"]["latency_p95_ms_short"]["difference"] == pytest.approx(-600.0)
    assert result["secondary"]["json_validity_long"]["difference"] == 0.0


def test_missing_replies_are_refused_unless_counted_as_invalid():
    sonnet = rows(n=4)
    partial = [r for r in rows(n=4) if r["question_id"] != "q01"]
    with pytest.raises(SystemExit, match="rerun"):
        dec.repeat_rows(partial, {"judge_failures": []}, sonnet, False)
    filled = dec.repeat_rows(partial, {"judge_failures": []}, sonnet, True)
    short = next(r for r in filled if r.get("imputed") and r["mode"] == "short")
    assert len(filled) == 8 and short["metrics"] == {"AnswerF1": 0.0, "JudgeCorrect_all": 0.0} and dec.valid_json(short) == 0.0
    with pytest.raises(SystemExit, match="judge"):
        dec.repeat_rows(sonnet, {"judge_failures": [{"arm": "B1_long"}]}, sonnet, True)


def test_repeats_that_share_a_cache_or_hold_test_questions_are_refused():
    sonnet = {"generator": {"model": h11.SONNET}, "complete": True}
    prereg = {"sha256_original_text": "x"}
    one = {k: "same" for k in dec.SAME_IN_BOTH_REPEATS} | {
        "experiment": "H11", "pilot": False, "split": "dev", "generator": {"model": h11.CHEAP}, "cache_tag": "r1", "preregistration": prereg,
        "questions": {"unanswerable_from_old_test_split": 0, "ids": ["a"]}}
    latency = {"experiment": "H11", "complete": True, "models": {"S": h11.SONNET, "H": h11.CHEAP}, "preregistration": prereg}
    dec.check_runs(sonnet, [one, one | {"cache_tag": "r2"}], latency)
    for bad in (one, one | {"cache_tag": "r2", "code_fingerprint": "other"}, one | {"cache_tag": "r2", "pilot": True},
                one | {"cache_tag": "r2", "questions": {"unanswerable_from_old_test_split": 1, "ids": ["a"]}}):
        with pytest.raises(SystemExit):
            dec.check_runs(sonnet, [one, bad], latency)
