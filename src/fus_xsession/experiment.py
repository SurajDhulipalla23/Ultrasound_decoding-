"""What pretraining and evaluation share: config, split manifest, sessions on disk."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from .data.records import SessionRecord
from .data.splits import load_manifest, manifest_records
from .data.store import Session, common_shape, open_session, session_dir
from .utils import pick_device


class Context:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = Path(cfg["paths"]["processed"])
        self.manifest = load_manifest(cfg["paths"]["manifest"])
        self.device = pick_device(cfg.get("device", "auto"))
        self._sessions: dict[str, Session] = {}

    def records(self, role: str | None = None) -> list[SessionRecord]:
        return manifest_records(self.manifest, role)

    def session(self, key: str) -> Session:
        if key not in self._sessions:
            self._sessions[key] = open_session(self.root, key)
        return self._sessions[key]

    @cached_property
    def crop(self) -> tuple[int, int]:
        """One image size for the whole experiment: the largest crop every session has,
        rounded down to a multiple of the patch size."""
        missing = [r.key for r in self.records() if not session_dir(self.root, r).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} sessions in the manifest are not converted yet "
                f"(first: {missing[0]}). Run `make data` first."
            )
        return common_shape([self.session(r.key) for r in self.records()],
                            multiple=self.cfg["model"]["patch"])

    @property
    def window_kwargs(self) -> dict:
        d = self.cfg["data"]
        return {
            "n_frames": d["n_frames"], "buffer": d["buffer"], "zscore": d["zscore"],
            "disk_radius": d["disk_radius"], "trial_filter": d["trial_filter"],
        }
