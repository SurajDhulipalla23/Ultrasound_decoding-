"""Significance against chance and trials-to-significance.

The original study's tests, confirmed from its published analysis code:
accuracy is tested with a one-sided binomial test against 1 / n_targets, and
mean angular error against a null built from uniformly random directions. A
label-permutation test is kept alongside as a check that makes no assumption
about class balance.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ..data.labels import angular_error, label_values


def binomial_pvalue(n_correct: int, n: int, chance: float) -> float:
    """One-sided: probability of at least `n_correct` hits out of `n` by guessing."""
    if n == 0:
        return float("nan")
    return float(stats.binomtest(int(n_correct), int(n), chance, alternative="greater").pvalue)


def permutation_pvalue(
    pred: np.ndarray, true: np.ndarray, n_perm: int = 2000, seed: int = 0
) -> float:
    """Share of label shuffles whose accuracy reaches the observed accuracy."""
    pred, true = np.asarray(pred), np.asarray(true)
    if len(true) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    observed = np.mean(pred == true)
    null = np.array([np.mean(pred == rng.permutation(true)) for _ in range(n_perm)])
    return float((1 + np.sum(null >= observed)) / (1 + n_perm))


def angular_error_pvalue(
    pred: np.ndarray, true: np.ndarray, n_targets: int, n_rep: int = 2000, seed: int = 0
) -> float:
    """Share of uniformly random decoders with mean angular error at or below the observed one."""
    pred, true = np.asarray(pred), np.asarray(true)
    if len(true) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    observed = angular_error(pred, true, n_targets).mean()
    random_pred = rng.choice(label_values(n_targets), size=(n_rep, len(true)))
    null = angular_error(random_pred, np.broadcast_to(true, random_pred.shape), n_targets)
    return float((1 + np.sum(null.mean(axis=1) <= observed)) / (1 + n_rep))


def trials_to_significance(ks, pvalues, alpha: float = 0.05) -> float:
    """Smallest calibration size from which every larger tested size is significant.

    Returns `inf` when the largest size is not significant. Sizes with a missing
    p-value (not run for that session) are ignored.
    """
    pairs = sorted((k, p) for k, p in zip(ks, pvalues, strict=True) if np.isfinite(p))
    answer = float("inf")
    for k, p in reversed(pairs):
        if p >= alpha:
            break
        answer = float(k)
    return answer


def binomial_envelope(n_trials: int, chance: float, alpha: float = 0.05) -> np.ndarray:
    """Accuracy needed after each trial count to be significant, as plotted in the paper."""
    n = np.arange(1, n_trials + 1)
    return np.minimum((stats.binom.ppf(1 - alpha, n, chance) + 1) / n, 1.0)


def last_nonsignificant_trial(correct: np.ndarray, chance: float, alpha: float = 0.05) -> int:
    """Number of predicted trials after which running accuracy stays above the envelope.

    This is the paper's "trials to significance" for an online session: 0 means
    significant from the first prediction, `len(correct)` means never.
    """
    correct = np.asarray(correct, dtype=float)
    if len(correct) == 0:
        return 0
    running = np.cumsum(correct) / np.arange(1, len(correct) + 1)
    below = np.flatnonzero(running <= binomial_envelope(len(correct), chance, alpha))
    return int(below[-1] + 1) if len(below) else 0
