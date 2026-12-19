"""Small synthetic sessions with the same structure as the real recordings.

Used by the tests, CI and `make smoke`. Each animal has its own vessel image and
its own direction-tuned regions; each session views them through a random shift
and rotation, which is the problem the project is about. Nothing here is meant to
be realistic beyond that: results on synthetic data say the code runs, not that
the method works.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import scipy.io
from scipy import ndimage, stats

from .labels import label_values, split_grid
from .records import SessionRecord
from .store import write_session
from .transforms import warp_np
from .trials import segment_trials

FRAME_RATE = 2.0


def make_anatomy(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """A positive image with vessel-like bright streaks on a smooth background."""
    z, x = shape
    img = ndimage.gaussian_filter(rng.random(shape), 4)
    img = (img - img.min()) / (np.ptp(img) + 1e-8) * 0.3
    for _ in range(10):
        p0 = rng.random(2) * [z, x]
        angle = rng.uniform(0, np.pi)
        t = np.linspace(-max(shape), max(shape), 4 * max(shape))
        rows = np.round(p0[0] + t * np.sin(angle)).astype(int)
        cols = np.round(p0[1] + t * np.cos(angle)).astype(int)
        ok = (rows >= 0) & (rows < z) & (cols >= 0) & (cols < x)
        streak = np.zeros(shape)
        streak[rows[ok], cols[ok]] = 1
        img += ndimage.gaussian_filter(streak, rng.uniform(0.7, 1.5)) * rng.uniform(2, 6)
    return (0.5 + img).astype(np.float32)


def _blob(shape: tuple[int, int], centre: tuple[float, float], sigma: float) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return np.exp(-((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) / (2 * sigma**2))


def make_tuning(rng: np.random.Generator, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Four regions: active for leftward, rightward, downward and upward plans."""
    z, x = shape
    sigma = min(shape) / 10
    centres = rng.uniform([0.3 * z, 0.2 * x], [0.7 * z, 0.8 * x], size=(4, 2))
    return {name: _blob(shape, c, sigma) for name, c in zip("LRDU", centres, strict=True)}


def _label_pattern(label: int, n_targets: int, tuning: dict[str, np.ndarray]) -> np.ndarray:
    if n_targets == 2:
        return tuning["R"] if label == 1 else tuning["L"]
    h, v = split_grid(np.array([label]))
    out = np.zeros_like(tuning["L"])
    out += tuning["L"] * (h[0] == 0) + tuning["R"] * (h[0] == 2)
    out += tuning["D"] * (v[0] == 0) + tuning["U"] * (v[0] == 2)
    return out


def simulate_session(
    rng: np.random.Generator,
    anatomy: np.ndarray,
    tuning: dict[str, np.ndarray],
    n_targets: int,
    n_trials: int = 60,
    params=(0.0, 0.0, 0.0),
    signal: float = 0.25,
    noise: float = 0.08,
    abort_rate: float = 0.1,
) -> dict:
    """Simulate one session. Returns frames `(n, Z, X)` and the per-frame task record."""
    labels_pool = label_values(n_targets)
    states, labels, predicted, drive_label, planned = [], [], [], [], []

    def add(state: int, n: int, label: float, driven: bool, n_planned: float = np.nan) -> None:
        states.extend([state] * n)
        labels.extend([label] * n)
        predicted.extend([np.nan] * n)
        drive_label.extend([label if driven else np.nan] * n)
        planned.extend([n_planned] * n)

    add(9, 64, np.nan, False)  # lead-in so the first trials have a full buffer
    for trial in range(n_trials):
        label = float(labels_pool[trial % len(labels_pool)] if trial < len(labels_pool)
                      else rng.choice(labels_pool))
        add(1, 1, label, False)
        add(2, 2, label, False)
        add(3, 1, label, True)
        n_memory = int(rng.integers(8, 13))  # planned length, as in the real `memory_length`
        if rng.random() < abort_rate:
            add(4, int(rng.integers(2, 5)), label, True, n_memory)
            add(9, 6, np.nan, False, n_memory)
            continue
        add(4, n_memory, label, True, n_memory)
        if trial >= 10:  # the closed-loop decoder starts predicting after a warm-up
            predicted[-1] = label if rng.random() < 0.75 else float(rng.choice(labels_pool))
        if rng.random() < 0.5:  # the memory state often outlasts the planned length by a frame
            add(4, 1, label, True, n_memory)
        add(5, 1, label, True)
        add(6, 1, label, True)
        add(7, 1, label, False)
        add(8, int(rng.integers(6, 11)), np.nan, False)

    n = len(states)
    hrf = stats.gamma.pdf(np.arange(0, 12, 1 / FRAME_RATE), a=4, scale=0.6)
    hrf /= hrf.sum()

    anatomy_s = warp_np(anatomy, params)
    drive_label = np.array(drive_label)
    modulation = np.zeros((n, *anatomy.shape), dtype=np.float32)
    for label in labels_pool:
        active = np.convolve((drive_label == label).astype(float), hrf)[:n]
        pattern = warp_np(_label_pattern(int(label), n_targets, tuning), params)
        modulation += active[:, None, None].astype(np.float32) * pattern[None]

    drift = ndimage.gaussian_filter1d(rng.normal(0, 0.05, n), 40).astype(np.float32)
    speckle = ndimage.gaussian_filter(
        rng.normal(0, 1, (n, *anatomy.shape)).astype(np.float32), (0, 1, 1)
    )
    speckle /= speckle.std()
    dop = anatomy_s[None] * (1 + signal * modulation + drift[:, None, None] + noise * speckle)
    dop = np.clip(dop, 0, None).astype(np.float32)

    stamps = 36000.0 + np.arange(n) / FRAME_RATE
    frames = {
        "state_num": np.array(states, dtype=float),
        "actual_labels": np.array(labels, dtype=float),
        "predicted_labels": np.array(predicted, dtype=float),
        "timestamps": stamps,
        "memory_length": np.array(planned, dtype=float),
        "frame_num": np.arange(1, n + 1, dtype=float),
    }
    return {"dop": dop, "frames": frames, "vascular_map": dop.mean(axis=0)}


def make_dataset(
    root: str | Path,
    shape: tuple[int, int] = (32, 48),
    sessions_per_group: int = 5,
    n_trials: int = 60,
    groups: tuple[tuple[str, str, int, str], ...] = (
        ("L", "saccade", 2, "cor_9"),
        ("P", "saccade", 2, "cor_9"),
    ),
    max_shift_px: float = 3.0,
    max_rot_deg: float = 3.0,
    signal: float = 0.25,
    seed: int = 0,
) -> list[SessionRecord]:
    """Write a synthetic dataset in the common format and return its session records."""
    rng = np.random.default_rng(seed)
    monkeys = sorted({g[0] for g in groups})
    world = {m: (make_anatomy(rng, shape), make_tuning(rng, shape)) for m in monkeys}

    records, session_id, day = [], 0, date(2022, 3, 1)
    for monkey, task, n_targets, slot in groups:
        anatomy, tuning = world[monkey]
        first = session_id + 1
        for i in range(sessions_per_group):
            session_id += 1
            day += timedelta(days=1)
            params = (0.0, 0.0, 0.0) if i == 0 else (
                rng.uniform(-max_shift_px, max_shift_px),
                rng.uniform(-max_shift_px, max_shift_px),
                np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg)),
            )
            sim = simulate_session(rng, anatomy, tuning, n_targets, n_trials, params, signal)
            trials = segment_trials(
                sim["frames"]["state_num"], sim["frames"]["actual_labels"],
                sim["frames"]["predicted_labels"],
            )
            record = SessionRecord(
                dataset="synthetic", session=session_id, run=1, monkey=monkey,
                date=day.isoformat(), slot=slot, task=task, n_targets=n_targets,
                n_trials=len(trials),
                # Like the real record: later sessions reuse the group's first session.
                pretraining_session=None if i == 0 else f"S{first}R1",
            )
            write_session(
                root, record, sim["dop"], sim["vascular_map"], sim["frames"], trials, FRAME_RATE,
                {"true_params": [float(p) for p in params], "synthetic": True},
            )
            records.append(record)
    return records


def write_project_record(records: list[SessionRecord], path: str | Path) -> None:
    """Write session records in the layout of the Caltech `project_record.json`."""
    rows = [
        {
            "Session": r.session, "Run": r.run,
            "Date": date.fromisoformat(r.date).strftime("%d-%b-%Y"), "Monkey": r.monkey,
            "Slot": r.slot, "Task": r.task, "nTrials": r.n_trials, "nTargets": r.n_targets,
            "pretraining_sessionrun": r.pretraining_session or "N/A",
        }
        for r in records
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)


def write_mat_like(path: str | Path, sim: dict, session: int = 1, run: int = 1) -> None:
    """Save a simulated session with the variable names and axis order of the 2023 release."""
    frames = sim["frames"]
    scipy.io.savemat(
        str(path),
        {
            "dop": np.transpose(sim["dop"], (1, 2, 0)).astype(np.float64),
            "neurovascular_map": sim["vascular_map"].astype(np.float64),
            **{k: v.reshape(-1, 1) for k, v in frames.items()},
            "session": float(session),
            "run": float(run),
        },
    )
