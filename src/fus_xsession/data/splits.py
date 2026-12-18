"""Session-level and trial-level splits.

Session level: which sessions are for training, for choosing settings
(validation) and for the single final test (held-out).

Trial level: inside a validation or held-out session, the first trials form the
calibration pool and every later trial is a test trial. The two never overlap.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .records import SessionRecord

ROLES = ("train", "val", "heldout")


def split_sessions(
    records: list[SessionRecord],
    policy: str = "by_group",
    n_heldout: int | None = None,
    n_val: int | None = None,
    min_train: int = 2,
) -> dict:
    """Assign every session a role, latest sessions held out.

    `by_monkey` is the split as first written in the spec: per animal, the last 3
    sessions by date are held out and the 2 before them are validation.

    `by_group` applies the same idea inside each group of combinable sessions
    (same animal, task, number of targets and imaging plane), so every held-out
    session has earlier sessions of its own kind to learn from. Groups are small,
    so the default is 2 held-out and 1 validation, shrinking the held-out count
    when fewer than `min_train` training sessions would remain.
    """
    if policy == "by_monkey":
        n_heldout = 3 if n_heldout is None else n_heldout
        n_val = 2 if n_val is None else n_val
        unit = lambda r: r.monkey  # noqa: E731
    elif policy == "by_group":
        n_heldout = 2 if n_heldout is None else n_heldout
        n_val = 1 if n_val is None else n_val
        unit = lambda r: r.group  # noqa: E731
    else:
        raise ValueError(f"unknown split policy {policy!r}")

    buckets: dict[str, list[SessionRecord]] = defaultdict(list)
    for rec in records:
        buckets[unit(rec)].append(rec)

    roles: dict[str, str] = {}
    units: dict[str, dict[str, list[str]]] = {}
    for name, recs in sorted(buckets.items()):
        recs = sorted(recs, key=lambda r: r.sort_key)
        n = len(recs)
        if policy == "by_group":
            held = max(1, min(n_heldout, n - n_val - min_train))
        else:
            held = n_heldout
        if n < held + n_val + 1:
            raise ValueError(f"{name}: {n} sessions cannot give {held} held-out and {n_val} val")
        cut_val, cut_held = n - held - n_val, n - held
        parts = {"train": recs[:cut_val], "val": recs[cut_val:cut_held], "heldout": recs[cut_held:]}
        units[name] = {role: [r.key for r in rs] for role, rs in parts.items()}
        for role, rs in parts.items():
            for r in rs:
                roles[r.key] = role

    return {
        "policy": policy,
        "n_heldout": n_heldout,
        "n_val": n_val,
        "min_train": min_train,
        "units": units,
        "sessions": {
            r.key: {**r.to_dict(), "group": r.group, "role": roles[r.key]}
            for r in sorted(records, key=lambda r: r.sort_key)
        },
    }


def save_manifest(manifest: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def load_manifest(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def manifest_records(manifest: dict, role: str | None = None) -> list[SessionRecord]:
    fields = SessionRecord.__dataclass_fields__
    out = []
    for entry in manifest["sessions"].values():
        if role is None or entry["role"] == role:
            out.append(SessionRecord(**{k: v for k, v in entry.items() if k in fields}))
    return sorted(out, key=lambda r: r.sort_key)


def role_of(manifest: dict, key: str) -> str:
    return manifest["sessions"][key]["role"]


def source_sessions(
    manifest: dict,
    target: SessionRecord,
    match: tuple[str, ...] = ("monkey", "task", "n_targets", "slot"),
    roles: tuple[str, ...] = ("train",),
    other_monkey: bool = False,
) -> list[SessionRecord]:
    """Earlier-phase sessions a decoder for `target` may learn from.

    With `other_monkey`, sources come from the other animal only and `monkey` and
    `slot` are dropped from the match (planes are not comparable across animals).
    """
    if other_monkey:
        match = tuple(m for m in match if m not in ("monkey", "slot"))
    out = []
    for rec in manifest_records(manifest):
        if rec.key == target.key or role_of(manifest, rec.key) not in roles:
            continue
        if other_monkey == (rec.monkey == target.monkey):
            continue
        if all(getattr(rec, m) == getattr(target, m) for m in match):
            out.append(rec)
    return out


def calibration_test_split(
    n_trials: int, pool_size: int = 100, min_test: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """First trials are the calibration pool, the rest are test trials.

    The pool shrinks when a session is too short to leave `min_test` test trials,
    so the test set is the same for every calibration size within a session.
    """
    pool = max(0, min(pool_size, n_trials - min_test))
    return np.arange(pool), np.arange(pool, n_trials)


def calibration_subset(pool: np.ndarray, k: int) -> np.ndarray | None:
    """The first `k` pool trials, or None when the pool is smaller than `k`."""
    return None if k > len(pool) else pool[:k]


def overlapping_sessions(
    extra: list[SessionRecord],
    manifest: dict,
    protected_roles: tuple[str, ...] = ("val", "heldout"),
) -> set[str]:
    """Keys in `extra` recorded on the same animal and day as a protected session.

    The 2025 release re-publishes several of the 2023 recordings under new session
    numbers. Pretraining on those would leak validation and held-out data.
    """
    protected = {
        (e["monkey"], e["date"])
        for e in manifest["sessions"].values()
        if e["role"] in protected_roles
    }
    return {r.key for r in extra if (r.monkey, r.date) in protected}
