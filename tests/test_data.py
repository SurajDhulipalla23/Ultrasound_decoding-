from __future__ import annotations

import h5py
import numpy as np
import pytest

from fus_xsession.data import synthetic
from fus_xsession.data.convert import convert_bmi_session, inspect_mat
from fus_xsession.data.labels import angular_error, join_grid, split_grid
from fus_xsession.data.preprocess import disk_kernel, extract_windows, zscore_over_time
from fus_xsession.data.records import SessionRecord
from fus_xsession.data.store import Session, common_shape, open_session, session_dir
from fus_xsession.data.trials import segment_trials, select_trials


def test_segment_trials_reads_the_state_record():
    #        fix  cue  memory      acquire  hold  reward  iti
    state = [1, 2, 3, 4, 4, 4, 4, 5, 6, 7, 8, 8]
    state += [1, 2, 3, 4, 4, 9, 9]  # aborted during memory
    state += [1, 3, 4, 4, 4, 5, 9]  # left fixation early: target acquire, abort, no prediction
    state += [2, 3, 4, 4, 4, 9, 9]  # memory finished and a prediction was made, then an abort
    labels = [1] * 12 + [2] * 21
    predicted = [np.nan] * len(state)
    predicted[6] = 1.0
    predicted[30] = 1.0
    trials = segment_trials(state, labels, predicted)
    assert [t["anchor"] for t in trials] == [6, 16, 23, 30]
    assert [t["n_memory_frames"] for t in trials] == [4, 2, 3, 3]
    assert [t["success"] for t in trials] == [True, False, False, False]
    assert [t["completed"] for t in trials] == [True, False, False, True]
    assert trials[0]["online_pred"] == 1 and trials[0]["online_frame"] == 6
    assert [t["index"] for t in select_trials(trials, [1, 2], "completed")] == [0, 3]
    assert [t["index"] for t in select_trials(trials, [1, 2], "success")] == [0]


def test_anchor_follows_the_planned_memory_length():
    #        fix cue memory         hold reward iti | fix cue memory (cut short) abort
    state = [2, 3, 4, 4, 4, 4, 4, 6, 7, 8, 8, 2, 3, 4, 4, 5, 9, 9]
    planned = [np.nan] * 2 + [4] * 9 + [np.nan] * 2 + [5] * 5
    predicted = [np.nan] * len(state)
    predicted[5] = 2.0  # the decoder predicts on the fourth memory frame
    trials = segment_trials(state, [2] * len(state), predicted, planned)
    assert trials[0]["memory_end"] == 6 and trials[0]["anchor"] == 5
    assert trials[0]["online_frame"] == trials[0]["anchor"] and trials[0]["completed"]
    # Two memory frames out of a planned five: never completed, whatever follows.
    assert trials[1]["anchor"] == trials[1]["memory_end"] == 14 and not trials[1]["completed"]


def test_matlab_v73_header_is_recognised(tmp_path):
    """MATLAB v7.3 files start with a 512-byte text header, then the HDF5 signature."""
    import h5py

    from fus_xsession.data.convert import is_hdf5

    path = tmp_path / "v73.mat"
    with h5py.File(path, "w", userblock_size=512) as f:
        f["x"] = np.zeros(3)
    with open(path, "r+b") as f:
        f.write(b"MATLAB 7.3 MAT-file".ljust(512, b" "))
    assert is_hdf5(path)
    assert "x" in inspect_mat(path)
    plain = tmp_path / "v5.mat"
    plain.write_bytes(b"MATLAB 5.0 MAT-file".ljust(512, b" "))
    assert not is_hdf5(plain)


def test_grid_labels_round_trip_and_angles():
    labels = np.array([1, 2, 3, 4, 6, 7, 8, 9])
    assert np.array_equal(join_grid(*split_grid(labels)), labels)
    # Right (6) vs left (4) are opposite; right vs up-right (9) are 45 degrees apart.
    assert np.allclose(angular_error([6], [4], 8), np.pi)
    assert np.allclose(angular_error([6], [9], 8), np.pi / 4)
    assert np.allclose(angular_error([5], [9], 8), np.pi)  # "centre" is the worst case
    assert np.allclose(angular_error([1, 2], [1, 1], 2), [0, np.pi])


def test_disk_kernel_matches_matlab_fspecial():
    expected = np.array([[0.025, 0.145, 0.025], [0.145, 0.32, 0.145], [0.025, 0.145, 0.025]])
    assert np.allclose(disk_kernel(1), expected, atol=2e-3)
    assert disk_kernel(2).shape == (5, 5) and np.isclose(disk_kernel(2).sum(), 1)


def test_zscore_handles_constant_voxels():
    rng = np.random.default_rng(0)
    buf = rng.normal(5, 2, (30, 4, 5)).astype(np.float32)
    buf[:, 0, 0] = 3.0
    z = zscore_over_time(buf)
    assert np.all(z[:, 0, 0] == 0)
    assert np.allclose(z[:, 1:].mean(axis=0), 0, atol=1e-5)
    assert np.allclose(z[:, 1:].std(axis=0, ddof=1), 1, atol=1e-4)


def test_extract_windows_uses_only_frames_up_to_the_anchor():
    rng = np.random.default_rng(0)
    dop = rng.random((100, 8, 10)).astype(np.float32)
    a = extract_windows(dop, np.array([70]), n_frames=3, buffer=20, disk_radius=0)
    changed = dop.copy()
    changed[71:] += 100  # the future must not matter
    changed[:50] += 100  # nor anything older than the buffer
    b = extract_windows(changed, np.array([70]), n_frames=3, buffer=20, disk_radius=0)
    assert a.shape == (1, 3, 8, 10) and np.allclose(a, b)
    assert extract_windows(dop, np.array([70]), crop=(4, 6)).shape == (1, 3, 4, 6)
    with pytest.raises(ValueError):
        extract_windows(dop, np.array([1]), n_frames=3)


def test_synthetic_sessions_load(synthetic_data):
    sessions = [open_session(synthetic_data["root"] / "data", r.key)
                for r in synthetic_data["records"]]
    assert len(sessions) == 10 and common_shape(sessions, multiple=8) == (32, 48)
    s = sessions[0]
    x, y = s.windows()
    assert x.shape[1:] == (3, 32, 48) and len(x) == len(y) == len(s.valid_trials())
    assert set(y) == {1, 2} and np.isfinite(x).all()
    assert len(s.valid_trials("success")) <= len(s.valid_trials("completed")) <= len(s.trials)
    earlier, _ = s.windows(frame_shift=-2)
    assert earlier.shape == x.shape and not np.allclose(earlier, x)


def _simulated(seed=0):
    rng = np.random.default_rng(seed)
    anatomy = synthetic.make_anatomy(rng, (16, 24))
    return synthetic.simulate_session(rng, anatomy, synthetic.make_tuning(rng, (16, 24)), 2, 12)


def test_convert_matlab_v5_file(tmp_path):
    sim = _simulated()
    mat = tmp_path / "rt_fUS_data_S3_R1.mat"
    synthetic.write_mat_like(mat, sim, session=3)
    assert "dop" in inspect_mat(mat)
    rec = SessionRecord("bmi2023", 3, 1, "P", "2022-03-16", "cor_9", "saccade", 2, 12)
    row = convert_bmi_session(mat, rec, tmp_path / "out")
    sess = Session(session_dir(tmp_path / "out", rec))
    assert sess.shape == (16, 24) and row["shape"] == [16, 24]
    assert np.allclose(sess.dop, sim["dop"], atol=1e-5)
    assert np.isclose(sess.frame_rate, 2.0)
    assert row["n_memory_periods"] == 12 and row["labels_seen"] == [1, 2]
    assert row["online_minus_anchor_frames"]["median"] == 0


def test_convert_matlab_v73_file(tmp_path):
    """v7.3 files are HDF5 with every array's axes reversed."""
    sim = _simulated(1)
    mat = tmp_path / "rt_fUS_data_S5_R1.mat"
    with h5py.File(mat, "w") as f:
        f["dop"] = np.transpose(sim["dop"], (0, 2, 1)).astype(np.float64)  # (n, x, z)
        f["neurovascular_map"] = sim["vascular_map"].T.astype(np.float64)
        for name, values in sim["frames"].items():
            f[name] = values.reshape(1, -1)
    rec = SessionRecord("bmi2023", 5, 1, "P", "2022-03-23", "cor_9", "saccade", 2, 12)
    convert_bmi_session(mat, rec, tmp_path / "out")
    sess = Session(session_dir(tmp_path / "out", rec))
    assert sess.shape == (16, 24)
    assert np.allclose(sess.dop, sim["dop"], atol=1e-5)
    assert np.allclose(sess.vascular_map, sim["vascular_map"], atol=1e-5)
    assert len(sess.trials) == 12
