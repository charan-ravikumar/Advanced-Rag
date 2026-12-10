"""eval/ppi.py: prediction-powered inference on synthetic data where the true mean is known."""

import random

import pytest

from eval import ppi


def noisy_judge(y, flip, rng):
    return [1.0 - v if rng.random() < flip else v for v in y]


def test_the_judge_mean_is_biased_and_ppi_removes_the_bias_with_a_known_truth():
    rng = random.Random(0)
    truth = [float(rng.random() < 0.6) for _ in range(20_000)]  # true mean about 0.6
    judge = noisy_judge(truth, 0.2, rng)  # a judge that flips 20% of labels: judge mean about 0.6 * 0.8 + 0.4 * 0.2 = 0.56
    idx = rng.sample(range(len(truth)), 600)
    res = ppi.ppi_mean(judge, [truth[i] for i in idx], [judge[i] for i in idx])
    true_mean = sum(truth) / len(truth)
    assert abs(res["judge_mean"] - true_mean) > 0.03  # the raw judged mean is off by about 0.04
    assert abs(res["estimate"] - true_mean) < 0.03 and res["ci_low"] <= true_mean <= res["ci_high"]
    assert res["n_judged"] == 20_000 and res["n_labelled"] == 600


def test_a_perfect_judge_gets_a_zero_rectifier_and_a_perfect_sample_a_tight_interval():
    f = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    res = ppi.ppi_mean(f, f[:4], f[:4])
    assert res["rectifier"] == 0.0 and res["estimate"] == pytest.approx(0.5)


def test_a_constant_judge_error_shifts_the_estimate_by_exactly_that_error():
    f_all = [1.0] * 50 + [0.0] * 50  # judge mean 0.5
    f_lab = [1.0, 0.0, 1.0, 0.0]
    y_lab = [1.0, 1.0, 1.0, 1.0]  # the judge missed 2 of 4 positives: mean error +0.5
    assert ppi.ppi_mean(f_all, y_lab, f_lab)["estimate"] == pytest.approx(1.0)


def test_the_interval_covers_the_truth_in_about_95_percent_of_repeats():
    rng, hits, reps = random.Random(1), 0, 300
    for _ in range(reps):
        truth = [float(rng.random() < 0.5) for _ in range(1500)]
        judge = noisy_judge(truth, 0.25, rng)
        idx = rng.sample(range(1500), 150)
        r = ppi.ppi_mean(judge, [truth[i] for i in idx], [judge[i] for i in idx])
        hits += r["ci_low"] <= sum(truth) / 1500 <= r["ci_high"]
    assert hits / reps >= 0.90


def test_a_stratified_sample_needs_the_stratified_rectifier():
    rng = random.Random(2)
    # 900 items the judge calls correct (really 90% correct), 100 it calls wrong (really 50% correct): true mean 0.86
    truth = [float(rng.random() < 0.9) for _ in range(900)] + [float(rng.random() < 0.5) for _ in range(100)]
    judge = [1.0] * 900 + [0.0] * 100
    true_mean = sum(truth) / 1000
    pos, neg = rng.sample(range(900), 50), rng.sample(range(900, 1000), 50)  # a balanced sample of 50 + 50
    idx = pos + neg
    y, f = [truth[i] for i in idx], [judge[i] for i in idx]
    naive = ppi.ppi_mean(judge, y, f)
    strat = ppi.ppi_mean(judge, y, f, strata_labeled=[int(v) for v in f], strata_sizes={1: 900, 0: 100})
    assert abs(naive["estimate"] - true_mean) > 0.02  # the balanced sample over-weights the judge's rare verdict
    assert abs(strat["estimate"] - true_mean) < 0.05 and strat["ci_low"] <= true_mean <= strat["ci_high"]
    exact = 0.9 * sum(y[:50]) / 50 + 0.1 * sum(y[50:]) / 50
    assert strat["estimate"] == pytest.approx(exact)  # f is constant inside a stratum, so theta is the post-stratified mean


def test_a_stratum_without_labels_is_refused_and_a_thin_one_widens_the_interval():
    with pytest.raises(ValueError, match="without any label"):
        ppi.ppi_mean([1.0, 0.0, 1.0], [1.0], [1.0], strata_labeled=[1], strata_sizes={1: 2, 0: 1})
    thin = ppi.ppi_mean([1.0, 0.0] * 10, [1.0, 0.0, 1.0], [1.0, 0.0, 1.0], strata_labeled=[1, 0, 1], strata_sizes={1: 10, 0: 10})
    assert thin["ci_high"] - thin["ci_low"] > 0.3  # the stratum with one label is given the largest possible variance


def test_inputs_must_line_up():
    with pytest.raises(ValueError):
        ppi.ppi_mean([], [1.0], [1.0])
    with pytest.raises(ValueError):
        ppi.ppi_mean([1.0], [1.0, 0.0], [1.0])


def test_kappa_below_the_floor_is_not_quotable():
    assert ppi.quotable(0.61) and not ppi.quotable(0.59) and not ppi.quotable(None)
    assert ppi.kappa([("a", "a"), ("b", "b"), ("a", "b"), ("a", "a")]) == pytest.approx(0.5)


def test_analyse_flags_a_metric_with_poor_agreement():
    rows = [{"baseline": "B1", "mode": "short", "answerable": True, "question_id": f"q{i}", "question": "?", "short_answer": "a", "arm": "B1_short",
             "judge": {"verdict": "correct" if i % 2 else "incorrect"}} for i in range(40)]
    refs = {f"q{i}": ["r"] for i in range(40)}
    key = {str(i): {"kind": "correctness", "arm": "B1", "question_id": f"q{i}", "judge_label": "correct" if i % 2 else "incorrect"} for i in range(40)}
    agree = {str(i): k["judge_label"] for i, k in key.items()}
    disagree = {i: ("incorrect" if v == "correct" else "correct") for i, v in agree.items()}
    good = ppi.analyse(rows, refs, key, agree, baselines=("B1",))["arms"]["B1"]["correctness"]
    bad = ppi.analyse(rows, refs, key, disagree, baselines=("B1",))["arms"]["B1"]["correctness"]
    assert good["quotable"] and good["estimate"] == pytest.approx(good["judge_mean"])
    assert not bad["quotable"] and bad["estimate"] == pytest.approx(1.0 - bad["judge_mean"])
    assert "NOT QUOTABLE" in ppi.format_report({"arms": {"B1": {"correctness": bad, "support": None}}})
