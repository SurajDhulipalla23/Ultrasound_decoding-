"""The common on-disk format every dataset is converted to.

    <processed>/<dataset>/S<session>R<run>/
        dop.npy            (n_frames, Z, X) float32 power Doppler, memory-mapped on read
        vascular_map.npy   (Z, X) float32 anatomy image for the session
        frames.npz         per-frame task record (state, labels, timestamps, ...)
        trials.json        one entry per memory period, see `trials.segment_trials`
        meta.json          session record, image shape, frame rate, conversion notes
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from .labels import label_values
from .preprocess import extract_windows
from .records import SessionRecord
from .trials import select_trials


def session_dir(root: str | Path, record: SessionRecord) -> Path:
    return Path(root) / record.dataset / f"S{record.session}R{record.run}"


def write_session(
    root: str | Path,
    record: SessionRecord,
    dop: np.ndarray | None,
    vascular_map: np.ndarray,
    frames: dict[str, np.ndarray],
    trials: list[dict],
    frame_rate: float,
    notes: dict | None = None,
) -> Path:
    """Write one session. Pass `dop=None` when `dop.npy` was already streamed to disk."""
    out = session_dir(root, record)
    out.mkdir(parents=True, exist_ok=True)
    if dop is not None:
        np.save(out / "dop.npy", np.asarray(dop, dtype=np.float32))
    shape = np.load(out / "dop.npy", mmap_mode="r").shape
    np.save(out / "vascular_map.npy", np.asarray(vascular_map, dtype=np.float32))
    np.savez(out / "frames.npz", **{k: np.asarray(v) for k, v in frames.items()})
    with open(out / "trials.json", "w") as f:
        json.dump(trials, f)
    meta = {
        "record": record.to_dict(),
        "n_frames": int(shape[0]),
        "shape": [int(shape[1]), int(shape[2])],
        "frame_rate": float(frame_rate),
        "n_memory_periods": len(trials),
        "n_completed": int(sum(t["completed"] for t in trials)),
        "n_success": int(sum(t["success"] for t in trials)),
        "notes": notes or {},
    }
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return out


class Session:
    """Read access to one converted session."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path / "meta.json") as f:
            self.meta = json.load(f)
        self.record = SessionRecord.from_dict(self.meta["record"])
        with open(self.path / "trials.json") as f:
            self.trials: list[dict] = json.load(f)

    @property
    def key(self) -> str:
        return self.record.key

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.meta["shape"])

    @property
    def frame_rate(self) -> float:
        return self.meta["frame_rate"]

    @cached_property
    def dop(self) -> np.ndarray:
        return np.load(self.path / "dop.npy", mmap_mode="r")

    @cached_property
    def vascular_map(self) -> np.ndarray:
        return np.load(self.path / "vascular_map.npy")

    @cached_property
    def frames(self) -> dict[str, np.ndarray]:
        with np.load(self.path / "frames.npz") as data:
            return {k: data[k] for k in data.files}

    def valid_trials(self, trial_filter: str = "completed", n_frames: int = 3) -> list[dict]:
        if self.record.n_targets not in (2, 8):
            return []
        return select_trials(
            self.trials, label_values(self.record.n_targets), trial_filter, n_frames
        )

    def windows(
        self,
        n_frames: int = 3,
        buffer: int = 60,
        zscore: bool = True,
        disk_radius: float = 2,
        trial_filter: str = "completed",
        params=None,
        crop: tuple[int, int] | None = None,
        frame_shift: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decoder inputs and raw labels for every usable trial, in order.

        `frame_shift` moves the end of the window relative to the last memory frame
        (negative is earlier); it is used by the decoding-onset analysis.
        """
        trials = self.valid_trials(trial_filter, n_frames)
        anchors = np.array([t["anchor"] + frame_shift for t in trials], dtype=int)
        anchors = np.clip(anchors, n_frames - 1, self.meta["n_frames"] - 1)
        x = extract_windows(self.dop, anchors, n_frames, buffer, zscore, disk_radius, params, crop)
        y = np.array([t["label"] for t in trials], dtype=int)
        return x, y


def open_session(root: str | Path, key: str) -> Session:
    dataset, name = key.split("/")
    return Session(Path(root) / dataset / name)


def available_sessions(root: str | Path, dataset: str) -> list[Session]:
    base = Path(root) / dataset
    if not base.exists():
        return []
    sessions = [Session(p.parent) for p in sorted(base.glob("S*R*/meta.json"))]
    return sorted(sessions, key=lambda s: s.record.sort_key)


def common_shape(sessions: list[Session], multiple: int = 1) -> tuple[int, int]:
    """Largest top-left crop present in every session, rounded down to `multiple`."""
    z = min(s.shape[0] for s in sessions)
    x = min(s.shape[1] for s in sessions)
    return (z // multiple * multiple, x // multiple * multiple)
