"""Accuracy, angular error and bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np

from ..data.labels import angular_error


def accuracy(pred: np.ndarray, true: np.ndarray) -> float:
    pred, true = np.asarray(pred), np.asarray(true)
    return float(np.mean(pred == true)) if len(true) else float("nan")


def mean_angular_error_deg(pred: np.ndarray, true: np.ndarray, n_targets: int) -> float:
    if not len(true):
        return float("nan")
    return float(np.degrees(angular_error(pred, true, n_targets).mean()))


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile interval for the mean of per-trial values, resampling trials."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def chance_level(n_targets: int) -> float:
    return 1.0 / n_targets


def summarise(
    pred: np.ndarray, true: np.ndarray, n_targets: int, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Accuracy and mean angular error with 95% intervals over test trials."""
    pred, true = np.asarray(pred), np.asarray(true)
    correct = (pred == true).astype(float)
    err = np.degrees(angular_error(pred, true, n_targets)) if len(true) else np.array([])
    acc_lo, acc_hi = bootstrap_ci(correct, n_boot, seed=seed)
    ang_lo, ang_hi = bootstrap_ci(err, n_boot, seed=seed)
    return {
        "n_test": int(len(true)),
        "n_correct": int(correct.sum()),
        "accuracy": accuracy(pred, true),
        "acc_ci_lo": acc_lo,
        "acc_ci_hi": acc_hi,
        "mean_ang_err_deg": float(err.mean()) if len(err) else float("nan"),
        "ang_ci_lo": ang_lo,
        "ang_ci_hi": ang_hi,
    }
