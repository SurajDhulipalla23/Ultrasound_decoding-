"""Convert the Caltech MATLAB files to the common format in `store`.

Variable names and sizes follow `DescriptionOfFiles.pdf` in the 2023 release:
`dop` is `z x x x n` power Doppler; `state_num`, `actual_labels`,
`predicted_labels`, `timestamps`, `memory_length` and `frame_num` have one entry
per frame; `neurovascular_map` is the session anatomy image.

MATLAB saves files over 2 GB as v7.3 (HDF5) and smaller ones in the older binary
format, so both readers are needed. Neither path has been run against the real
files yet: run `scripts/convert_mat.py --inspect <file>` on the first download
and compare with the report this module writes.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import scipy.io

from .records import SessionRecord
from .store import session_dir, write_session
from .trials import segment_trials

FRAME_VARS = (
    "state_num", "actual_labels", "predicted_labels", "timestamps", "memory_length", "frame_num"
)


def is_hdf5(path: str | Path) -> bool:
    with open(path, "rb") as f:
        return f.read(8) == b"\x89HDF\r\n\x1a\n"


def inspect_mat(path: str | Path) -> dict[str, str]:
    """Variable names with shape and type, without loading the image data."""
    if is_hdf5(path):
        out = {}
        with h5py.File(path, "r") as f:
            for name, item in f.items():
                if name.startswith("#"):
                    continue
                if isinstance(item, h5py.Dataset):
                    out[name] = f"dataset shape={item.shape} dtype={item.dtype} (axes reversed)"
                else:
                    out[name] = f"struct fields={sorted(item.keys())}"
        return out
    return {name: f"shape={shape} class={cls}" for name, shape, cls in scipy.io.whosmat(str(path))}


def _frame_vector(value: np.ndarray) -> np.ndarray:
    """Per-frame variable as float64 `(n,)`. If there are extra columns, keep the first."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 2 and min(arr.shape) > 1:
        arr = arr[:, 0] if arr.shape[0] > arr.shape[1] else arr[0]
    return arr.ravel()


def _stream_dop_hdf5(dataset: h5py.Dataset, out_path: Path, chunk: int = 256) -> tuple[int, ...]:
    """HDF5 stores MATLAB's `(z, x, n)` as `(n, x, z)`; write `(n, z, x)` float32 in chunks."""
    n, x, z = dataset.shape
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, z, x))
    for start in range(0, n, chunk):
        block = dataset[start : start + chunk]
        out[start : start + chunk] = np.transpose(block, (0, 2, 1)).astype(np.float32)
    out.flush()
    return (n, z, x)


def convert_bmi_session(mat_path: str | Path, record: SessionRecord, out_root: str | Path) -> dict:
    """Convert one `rt_fUS_data_S<n>_R<r>.mat` file. Returns a row for the conversion report."""
    mat_path = Path(mat_path)
    out_dir = session_dir(out_root, record)
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_hdf5(mat_path):
        fmt = "v7.3"
        with h5py.File(mat_path, "r") as f:
            _stream_dop_hdf5(f["dop"], out_dir / "dop.npy")
            vascular = np.asarray(f["neurovascular_map"]).T
            frames = {v: _frame_vector(np.asarray(f[v]).T) for v in FRAME_VARS if v in f}
        dop = None
    else:
        fmt = "v5-v7"
        wanted = ["dop", "neurovascular_map", *FRAME_VARS]
        data = scipy.io.loadmat(str(mat_path), variable_names=wanted)
        dop = np.transpose(data["dop"], (2, 0, 1)).astype(np.float32)
        vascular = np.asarray(data["neurovascular_map"])
        frames = {v: _frame_vector(data[v]) for v in FRAME_VARS if v in data}

    missing = [v for v in ("state_num", "actual_labels") if v not in frames]
    if missing:
        raise KeyError(f"{mat_path.name}: missing variables {missing}")

    trials = segment_trials(
        frames["state_num"], frames["actual_labels"], frames.get("predicted_labels")
    )
    stamps = frames.get("timestamps")
    frame_rate = float(1.0 / np.median(np.diff(stamps))) if stamps is not None else 2.0

    # How far the closed-loop prediction frame sits from our anchor frame. A tight
    # spread around zero says the frame-based trial segmentation agrees with the rig.
    offsets = [t["online_frame"] - t["anchor"] for t in trials if t["online_frame"] is not None]
    notes = {
        "source_file": mat_path.name,
        "mat_format": fmt,
        "online_minus_anchor_frames": {
            "n": len(offsets),
            "median": float(np.median(offsets)) if offsets else None,
            "min": int(min(offsets)) if offsets else None,
            "max": int(max(offsets)) if offsets else None,
        },
    }
    write_session(out_root, record, dop, vascular, frames, trials, frame_rate, notes)

    with open(out_dir / "meta.json") as f:
        meta = json.load(f)
    return {
        "key": record.key,
        "monkey": record.monkey,
        "group": record.group,
        "shape": meta["shape"],
        "n_frames": meta["n_frames"],
        "frame_rate": round(frame_rate, 3),
        "n_trials_record": record.n_trials,
        "n_memory_periods": meta["n_memory_periods"],
        "n_completed": meta["n_completed"],
        "n_success": meta["n_success"],
        "labels_seen": sorted({t["label"] for t in trials if t["label"] is not None}),
        **notes,
    }


def convert_continuous(
    mat_path: str | Path, record: SessionRecord, out_root: str | Path, dop_var: str | None = None
) -> dict:
    """Convert a file that only needs to supply unlabelled frames (2025 release).

    The variable layout of that release has not been checked. This picks the
    largest 3-D numeric variable as the image stack unless `dop_var` names one, and
    writes no trials. Inspect a file first and confirm the choice.
    """
    mat_path = Path(mat_path)
    out_dir = session_dir(out_root, record)
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_hdf5(mat_path):
        with h5py.File(mat_path, "r") as f:
            if dop_var is None:
                stacks = {
                    k: v for k, v in f.items() if isinstance(v, h5py.Dataset) and v.ndim == 3
                }
                if not stacks:
                    raise KeyError(f"{mat_path.name}: no 3-D variable found")
                dop_var = max(stacks, key=lambda k: stacks[k].size)
            shape = _stream_dop_hdf5(f[dop_var], out_dir / "dop.npy")
        dop = None
    else:
        if dop_var is None:
            stacks = [(n, s) for n, s, _ in scipy.io.whosmat(str(mat_path)) if len(s) == 3]
            if not stacks:
                raise KeyError(f"{mat_path.name}: no 3-D variable found")
            dop_var = max(stacks, key=lambda item: int(np.prod(item[1])))[0]
        dop = np.transpose(scipy.io.loadmat(str(mat_path), variable_names=[dop_var])[dop_var],
                           (2, 0, 1)).astype(np.float32)
        shape = dop.shape
    stack = dop if dop is not None else np.load(out_dir / "dop.npy", mmap_mode="r")
    step = max(1, shape[0] // 500)
    vascular = np.asarray(stack[::step], dtype=np.float32).mean(axis=0)
    notes = {"source_file": mat_path.name, "dop_variable": dop_var, "trials": "not converted"}
    write_session(out_root, record, dop, vascular, {}, [], 2.0, notes)
    return {"key": record.key, "monkey": record.monkey, "shape": list(shape[1:]),
            "n_frames": int(shape[0]), **notes}
