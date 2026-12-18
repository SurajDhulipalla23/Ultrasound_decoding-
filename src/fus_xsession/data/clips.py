"""Unlabelled clips for self-supervised pretraining.

The probe records continuously, so there are far more frames than labelled
trials. A clip is a few consecutive frames, normalised exactly like decoder
inputs (rolling z-score against the preceding buffer) so that what the encoder
learns transfers to decoding.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import extract_windows, normalise_map
from .store import Session


class ClipDataset(Dataset):
    """Random clips from a list of sessions.

    Each item is `(clip, vascular_map, session_index)`. `data_fraction` keeps only
    the first part of every session, for the data-amount ablation.
    """

    def __init__(
        self,
        sessions: list[Session],
        clip_len: int = 3,
        buffer: int = 60,
        disk_radius: float = 2,
        crop: tuple[int, int] | None = None,
        data_fraction: float = 1.0,
        samples_per_epoch: int = 4096,
    ):
        if not sessions:
            raise ValueError("no sessions to sample clips from")
        self.sessions = sessions
        self.clip_len, self.buffer = clip_len, buffer
        self.disk_radius, self.crop = disk_radius, crop
        self.samples_per_epoch = samples_per_epoch
        # Anchors need a few frames of history; a short buffer early in a session is fine.
        first = max(clip_len, 10)
        self.ranges = []
        for s in sessions:
            last = int(first + (s.meta["n_frames"] - first) * data_fraction)
            self.ranges.append((first, max(first + 1, last)))
        weights = np.array([hi - lo for lo, hi in self.ranges], dtype=float)
        self.session_probs = weights / weights.sum()
        self.maps = [
            torch.from_numpy(normalise_map(s.vascular_map[: crop[0], : crop[1]] if crop
                                           else s.vascular_map))
            for s in sessions
        ]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int):
        # Draw from torch's generator so DataLoader workers and seeds behave as usual.
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
        si = int(rng.choice(len(self.sessions), p=self.session_probs))
        lo, hi = self.ranges[si]
        anchor = int(rng.integers(lo, hi))
        clip = extract_windows(
            self.sessions[si].dop, np.array([anchor]), self.clip_len, self.buffer, True,
            self.disk_radius, None, self.crop,
        )[0]
        return torch.from_numpy(clip), self.maps[si], si
