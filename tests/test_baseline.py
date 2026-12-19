from __future__ import annotations

import numpy as np
import pytest

from fus_xsession.baseline.online import simulate_online
from fus_xsession.baseline.pca_lda import PCALDA, DirectionDecoder
from fus_xsession.data.labels import label_values, split_grid


def _trials(n, n_targets, rng, signal=1.5, shape=(3, 6, 8)):
    """Noise plus a label-specific pattern: horizontal in one corner, vertical in another."""
    y = rng.choice(label_values(n_targets), size=n)
    x = rng.normal(0, 1, (n, *shape)).astype(np.float32)
    if n_targets == 2:
        x[:, :, :3, :3] += signal * np.where(y == 1, 1, -1)[:, None, None, None]
    else:
        h, v = split_grid(y)
        x[:, :, :3, :3] += signal * (h - 1)[:, None, None, None]
        x[:, :, 3:, 5:] += signal * (v - 1)[:, None, None, None]
    return x, y


@pytest.mark.parametrize("classwise", [False, True])
def test_two_target_decoder_learns_a_separable_problem(classwise):
    rng = np.random.default_rng(0)
    x, y = _trials(160, 2, rng)
    model = DirectionDecoder(2, classwise=classwise).fit(x[:100], y[:100])
    assert np.mean(model.predict(x[100:]) == y[100:]) > 0.9


def test_eight_target_decoder_combines_horizontal_and_vertical():
    rng = np.random.default_rng(1)
    x, y = _trials(400, 8, rng, signal=2.0)
    pred = DirectionDecoder(8).fit(x[:300], y[:300]).predict(x[300:])
    assert set(pred) <= set(range(1, 10))
    assert np.mean(pred == y[300:]) > 0.7  # chance is 12.5%


def test_pca_keeps_the_requested_variance_and_predicts_known_labels():
    rng = np.random.default_rng(2)
    x, y = _trials(60, 2, rng)
    model = PCALDA(variance_to_keep=0.95).fit(x, y)
    assert 1 <= model.basis_.shape[1] < 60
    assert np.allclose(model.basis_.T @ model.basis_, np.eye(model.basis_.shape[1]), atol=1e-6)
    assert model.voxel_weights().shape == (1, x[0].size)
    assert model.predict_proba(x).shape == (60, 2)
    assert set(model.predict(x)) <= {1, 2}


def test_single_class_training_set_predicts_that_class():
    rng = np.random.default_rng(3)
    x, _ = _trials(10, 2, rng)
    pred = DirectionDecoder(2).fit(x[:5], np.full(5, 2)).predict(x[5:])
    assert np.all(pred == 2)


def test_online_replay_never_trains_on_the_trial_it_predicts():
    rng = np.random.default_rng(4)
    x, y = _trials(80, 2, rng)
    out = simulate_online(x, y, 2, min_train=20)
    assert np.all(out["pred"][:21] == 0) and np.all(out["pred"][21:] != 0)
    assert out["n_predicted"] == 59 and out["accuracy"] > 0.85
    assert out["trials_to_significance_session"] >= 21 and not out["never_significant"]
    # Shuffled labels carry no signal: if the current trial leaked into training,
    # accuracy would sit well above chance.
    shuffled = simulate_online(x, rng.permutation(y), 2, min_train=20)
    assert shuffled["accuracy"] < 0.7


def test_online_replay_with_an_earlier_session_predicts_from_the_first_trial():
    rng = np.random.default_rng(5)
    x, y = _trials(60, 2, rng)
    pre_x, pre_y = _trials(60, 2, rng)
    out = simulate_online(x, y, 2, pre_x=pre_x, pre_y=pre_y, min_train=20)
    assert out["n_predicted"] == 60 and out["accuracy"] > 0.85
    assert out["trials_to_significance_session"] < 15
    fixed = simulate_online(x, y, 2, pre_x=pre_x, pre_y=pre_y, min_train=20, retrain=False)
    assert fixed["n_predicted"] == 60


def test_only_successful_trials_join_the_training_set():
    rng = np.random.default_rng(6)
    x, y = _trials(50, 2, rng)
    success = np.zeros(50, dtype=bool)
    success[:10] = True
    out = simulate_online(x, y, 2, success=success, min_train=20)
    assert out["n_predicted"] == 0 and np.isnan(out["accuracy"])


@pytest.mark.parametrize("classwise", [False, True])
def test_isometric_coordinates_leave_predictions_unchanged(classwise):
    from fus_xsession.baseline.pca_lda import isometric_coordinates

    rng = np.random.default_rng(3)
    y = rng.integers(1, 3, 90)
    x = rng.normal(size=(90, 400)) + 0.35 * (y[:, None] == 2) * rng.normal(size=400)
    z = isometric_coordinates(x)
    assert z.shape[1] <= 90 and np.allclose(z @ z.T, x @ x.T)
    full = DirectionDecoder(2, classwise=classwise).fit(x[:60], y[:60])
    small = DirectionDecoder(2, classwise=classwise).fit(z[:60], y[:60])
    assert np.array_equal(full.predict(x[60:]), small.predict(z[60:]))
