from __future__ import annotations

import numpy as np

from fus_xsession.eval.metrics import accuracy, bootstrap_ci, mean_angular_error_deg, summarise
from fus_xsession.eval.significance import (
    angular_error_pvalue,
    binomial_envelope,
    binomial_pvalue,
    last_nonsignificant_trial,
    permutation_pvalue,
    trials_to_significance,
)


def test_accuracy_and_angular_error():
    assert accuracy([1, 2, 2, 1], [1, 2, 1, 1]) == 0.75
    assert np.isnan(accuracy([], []))
    assert np.isclose(mean_angular_error_deg([6, 9], [6, 6], 8), 22.5)
    assert np.isclose(mean_angular_error_deg([1, 2], [2, 2], 2), 90.0)


def test_bootstrap_interval_brackets_the_mean_and_is_reproducible():
    values = np.random.default_rng(0).random(200) < 0.7
    lo, hi = bootstrap_ci(values, 1000, seed=1)
    assert lo < values.mean() < hi and 0.05 < hi - lo < 0.2
    assert bootstrap_ci(values, 1000, seed=1) == (lo, hi)
    assert all(np.isnan(v) for v in bootstrap_ci([]))


def test_summarise_reports_both_metrics():
    out = summarise(np.array([1, 2, 1, 1]), np.array([1, 2, 2, 1]), 2, n_boot=100)
    assert out["n_test"] == 4 and out["n_correct"] == 3 and out["accuracy"] == 0.75
    assert out["acc_ci_lo"] <= 0.75 <= out["acc_ci_hi"]
    assert np.isclose(out["mean_ang_err_deg"], 45.0)


def test_binomial_test_is_one_sided_against_chance():
    assert binomial_pvalue(50, 100, 0.5) > 0.4
    assert binomial_pvalue(70, 100, 0.5) < 1e-4
    assert binomial_pvalue(30, 100, 0.5) > 0.99
    assert binomial_pvalue(30, 100, 1 / 8) < 1e-4
    assert np.isnan(binomial_pvalue(0, 0, 0.5))


def test_permutation_and_angular_tests_separate_signal_from_guessing():
    rng = np.random.default_rng(0)
    true = rng.choice([1, 2, 3, 4, 6, 7, 8, 9], 120)
    good = np.where(rng.random(120) < 0.6, true, rng.choice([1, 2, 3, 4, 6, 7, 8, 9], 120))
    guess = rng.choice([1, 2, 3, 4, 6, 7, 8, 9], 120)
    assert permutation_pvalue(good, true, 500) < 0.01
    assert permutation_pvalue(guess, true, 500) > 0.05
    assert angular_error_pvalue(good, true, 8, 500) < 0.01
    assert angular_error_pvalue(guess, true, 8, 500) > 0.05


def test_trials_to_significance():
    ks = [0, 5, 10, 20, 50, 100]
    assert trials_to_significance(ks, [0.5, 0.2, 0.04, 0.01, 0.001, 0.001]) == 10
    assert trials_to_significance(ks, [0.01] * 6) == 0
    # Significant early, then not: only the stable stretch counts.
    assert trials_to_significance(ks, [0.01, 0.3, 0.2, 0.04, 0.01, 0.01]) == 20
    assert trials_to_significance(ks, [0.5] * 6) == float("inf")
    assert trials_to_significance(ks, [0.5, 0.01, 0.01, 0.01, np.nan, np.nan]) == 5


def test_online_envelope_and_last_nonsignificant_trial():
    envelope = binomial_envelope(100, 0.5)
    assert envelope[0] == 1.0 and 0.55 < envelope[-1] < 0.65
    assert np.all(np.diff(envelope[20:]) < 0.05)
    # The published envelope is (95th percentile of guessing + 1) / n, so a perfect run
    # first clears it on trial 8.
    assert last_nonsignificant_trial(np.ones(50), 0.5) == 7
    assert last_nonsignificant_trial(np.tile([1, 0], 50), 0.5) == 100  # never
    assert last_nonsignificant_trial(np.array([]), 0.5) == 0
