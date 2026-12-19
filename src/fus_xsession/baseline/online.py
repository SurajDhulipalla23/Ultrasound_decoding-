"""Replay a session the way the closed-loop decoder experienced it.

In the published experiment the decoder predicts each trial from a model trained
on the trials before it, and is retrained after every trial that is added to the
training set. With "pretraining", an aligned earlier session is in the training
set from the first trial. This is what the paper's accuracy and
trials-to-significance numbers measure, so the reproduction table uses it.
"""

from __future__ import annotations

import numpy as np

from ..data.labels import angular_error, label_values
from ..eval.metrics import chance_level
from ..eval.significance import last_nonsignificant_trial
from .pca_lda import DirectionDecoder, isometric_coordinates


def angular_last_nonsignificant(
    pred: np.ndarray, true: np.ndarray, n_targets: int, alpha: float = 0.05, n_rep: int = 1000,
    seed: int = 0,
) -> int:
    """Eight-target version: last trial where running angular error is not below the
    lower `alpha` quantile of random guessing."""
    if len(true) == 0:
        return 0
    rng = np.random.default_rng(seed)
    counts = np.arange(1, len(true) + 1)
    running = np.cumsum(angular_error(pred, true, n_targets)) / counts
    random_pred = rng.choice(label_values(n_targets), size=(n_rep, len(true)))
    null = angular_error(random_pred, np.broadcast_to(true, random_pred.shape), n_targets)
    envelope = np.quantile(np.cumsum(null, axis=1) / counts, alpha, axis=0)
    above = np.flatnonzero(running >= envelope)
    return int(above[-1] + 1) if len(above) else 0


def simulate_online(
    x: np.ndarray,
    y: np.ndarray,
    n_targets: int,
    success: np.ndarray | None = None,
    pre_x: np.ndarray | None = None,
    pre_y: np.ndarray | None = None,
    min_train: int = 30,
    retrain: bool = True,
    add_all_trials: bool = False,
    variance_to_keep: float = 0.95,
    classwise: bool = False,
    alpha: float = 0.05,
) -> dict:
    """Trial-by-trial prediction with incremental retraining.

    A prediction is made once the training set holds more than `min_train` trials.
    After each trial, the trial joins the training set if it was successful (or
    always, with `add_all_trials`). `retrain=False` keeps the first model fixed.
    """
    n = len(y)
    success = np.ones(n, dtype=bool) if success is None else np.asarray(success, dtype=bool)
    have_pre = pre_x is not None and len(pre_x) > 0
    # Same predictions, far fewer numbers per trial: see `isometric_coordinates`.
    stacked = [np.reshape(pre_x, (len(pre_x), -1))] if have_pre else []
    coords = isometric_coordinates(np.concatenate([*stacked, np.reshape(x, (n, -1))]))
    if have_pre:
        pre_x, x = coords[: len(pre_x)], coords[len(pre_x) :]
    else:
        x = coords
    train_x = [pre_x] if have_pre else []
    train_y = [np.asarray(pre_y)] if have_pre else []
    n_train = len(pre_x) if have_pre else 0

    pred = np.zeros(n, dtype=int)  # 0 = no prediction made
    model, stale = None, True
    for t in range(n):
        if n_train > min_train:
            if model is None or (retrain and stale):
                model = DirectionDecoder(n_targets, variance_to_keep, classwise).fit(
                    np.concatenate(train_x), np.concatenate(train_y)
                )
                stale = False
            pred[t] = model.predict(x[t : t + 1])[0]
        if add_all_trials or success[t]:
            train_x.append(x[t : t + 1])
            train_y.append(y[t : t + 1])
            n_train += 1
            stale = True

    made = pred != 0
    correct = (pred[made] == y[made]).astype(float)
    if n_targets == 2:
        last = last_nonsignificant_trial(correct, chance_level(n_targets), alpha)
    else:
        last = angular_last_nonsignificant(pred[made], y[made], n_targets, alpha)
    first = int(np.flatnonzero(made)[0]) if made.any() else n
    return {
        "pred": pred,
        "n_predicted": int(made.sum()),
        "accuracy": float(correct.mean()) if made.any() else float("nan"),
        "mean_ang_err_deg": (float(np.degrees(angular_error(pred[made], y[made], n_targets).mean()))
                             if made.any() else float("nan")),
        # Counted in predicted trials, and in session trials (which include the warm-up).
        "trials_to_significance_predicted": last,
        "trials_to_significance_session": first + last,
        "never_significant": bool(made.any() and last == int(made.sum())),
    }
