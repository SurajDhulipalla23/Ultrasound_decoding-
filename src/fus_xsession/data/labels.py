"""Target labels.

Two-target sessions use labels 1 and 2 (directions 0 and pi). Eight-target sessions
use positions 1..9 on a 3x3 grid, read left to right and bottom to top, with the
centre (5) unused. As in the original study, eight-direction decoding predicts the
horizontal and the vertical component separately and combines them; a combined
prediction of "centre" counts as the worst possible angular error.
"""

from __future__ import annotations

import numpy as np

CENTRE = 5
# Direction of each grid position, indexed by label - 1.
_GRID_ANGLES = np.array(
    [5 * np.pi / 4, 3 * np.pi / 2, 7 * np.pi / 4, np.pi, np.nan, 0.0, 3 * np.pi / 4, np.pi / 2,
     np.pi / 4]
)
_TWO_ANGLES = np.array([0.0, np.pi])


def split_grid(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid label (1..9) -> horizontal and vertical component, each in {0, 1, 2}."""
    labels = np.asarray(labels).astype(int)
    return (labels - 1) % 3, (labels - 1) // 3


def join_grid(horz: np.ndarray, vert: np.ndarray) -> np.ndarray:
    return np.asarray(horz).astype(int) + 3 * np.asarray(vert).astype(int) + 1


def label_values(n_targets: int) -> np.ndarray:
    if n_targets == 2:
        return np.array([1, 2])
    if n_targets == 8:
        return np.array([1, 2, 3, 4, 6, 7, 8, 9])
    raise ValueError(f"unsupported number of targets: {n_targets}")


def angles(labels: np.ndarray, n_targets: int) -> np.ndarray:
    labels = np.asarray(labels).astype(int)
    table = _TWO_ANGLES if n_targets == 2 else _GRID_ANGLES
    return table[labels - 1]


def angular_error(pred: np.ndarray, true: np.ndarray, n_targets: int) -> np.ndarray:
    """Absolute angle in radians between predicted and true direction, per trial."""
    pred = np.asarray(pred).astype(int)
    diff = angles(pred, n_targets) - angles(true, n_targets)
    err = np.abs(np.arctan2(np.sin(diff), np.cos(diff)))
    if n_targets == 8:
        err = np.where(pred == CENTRE, np.pi, err)
    return err
