"""Seeding, device choice and run logging (seed, config and git commit for every run)."""

from __future__ import annotations

import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import config_hash

REPO_ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # the linear baseline does not need torch
        pass


def pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def git_commit() -> str:
    """Current commit hash, with `+dirty` when code, configs or splits have uncommitted changes.

    `results/` is left out of the check: its files are outputs, and a run that
    rewrites them would otherwise mark the next run dirty.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", ".", ":(exclude)results"],
            cwd=REPO_ROOT, capture_output=True, text=True,
        ).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def start_run(cfg: dict, kind: str, seed: int, extra: dict | None = None) -> Path:
    """Create `runs/<kind>/<name>/` and write `run.json` with seed, config and commit."""
    run_dir = Path(cfg["paths"]["runs"]) / kind / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "kind": kind,
        "name": cfg["name"],
        "seed": seed,
        "git_commit": git_commit(),
        "config_hash": config_hash(cfg),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": cfg,
    }
    record.update(extra or {})
    with open(run_dir / f"run_seed{seed}.json", "w") as f:
        json.dump(record, f, indent=2, default=str)
    return run_dir
