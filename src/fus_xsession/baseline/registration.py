"""Rigid registration of one session's vascular image onto a reference.

The published study aligned sessions with an interactive tool: a person nudged
the old image until it matched the new one. Those transforms are not part of the
data release (its `aligned doppler data` folder is empty), so the hand-aligned
baseline is reproduced here in one of two ways:

- `classical`: an automatic intensity-based search for the shift and rotation
  that maximise image correlation. This is the stand-in used by default.
- `manual`: transforms read from a JSON file, for anyone who repeats the manual
  alignment and wants to plug the result in.

Every method goes through `checked`, which scores the alignment and falls back to
no transform when it does not improve the match. That score is also how sessions
imaged in a different slice get flagged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import optimize

from ..data.preprocess import normalise_map
from ..data.transforms import IDENTITY, warp_np


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Normalised cross-correlation of two images, optionally inside a mask."""
    if mask is not None:
        a, b = a[mask], b[mask]
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def _score(moving: np.ndarray, fixed: np.ndarray, params) -> float:
    """Correlation after warping, measured where the warped image has data."""
    warped = warp_np(moving, params)
    valid = warp_np(np.ones_like(moving), params) > 0.99
    if valid.mean() < 0.5:
        return -1.0
    return ncc(warped, fixed, valid)


def _best_shift(moving: np.ndarray, fixed: np.ndarray, max_shift: int) -> tuple[int, int]:
    """Integer translation with the highest circular cross-correlation."""
    f = np.fft.rfft2(fixed - fixed.mean())
    m = np.fft.rfft2(moving - moving.mean())
    corr = np.fft.irfft2(f * np.conj(m), s=fixed.shape)
    z, x = fixed.shape
    dy = np.fft.fftfreq(z, 1 / z).astype(int)
    dx = np.fft.fftfreq(x, 1 / x).astype(int)
    allowed = (np.abs(dy)[:, None] <= max_shift) & (np.abs(dx)[None, :] <= max_shift)
    iy, ix = np.unravel_index(np.argmax(np.where(allowed, corr, -np.inf)), corr.shape)
    return int(dx[ix]), int(dy[iy])


def register_classical(
    moving: np.ndarray,
    fixed: np.ndarray,
    max_shift_px: float = 15,
    max_rot_deg: float = 10,
    rot_step_deg: float = 1.0,
) -> np.ndarray:
    """Shift and rotation that best map `moving` onto `fixed`, as `(tx, ty, theta)`.

    Coarse search over rotation with an FFT translation estimate at each angle,
    then a local refinement of all three parameters.
    """
    moving, fixed = normalise_map(moving), normalise_map(fixed)
    best, best_score = np.array(IDENTITY), _score(moving, fixed, IDENTITY)
    for deg in np.arange(-max_rot_deg, max_rot_deg + 1e-9, rot_step_deg):
        theta = np.deg2rad(deg)
        rotated = warp_np(moving, (0.0, 0.0, theta))
        tx, ty = _best_shift(rotated, fixed, int(max_shift_px))
        candidate = np.array([tx, ty, theta], dtype=float)
        score = _score(moving, fixed, candidate)
        if score > best_score:
            best, best_score = candidate, score

    scale = np.array([1.0, 1.0, np.deg2rad(1.0)])  # make one optimiser step similar in each axis
    bound = np.array([max_shift_px, max_shift_px, np.deg2rad(max_rot_deg)]) / scale
    result = optimize.minimize(
        lambda p: -_score(moving, fixed, p * scale),
        best / scale,
        method="Powell",
        bounds=list(zip(-bound, bound, strict=True)),
        options={"xtol": 1e-2, "ftol": 1e-5, "maxiter": 200},
    )
    refined = result.x * scale
    return refined if -result.fun >= best_score else best


def checked(moving: np.ndarray, fixed: np.ndarray, params) -> dict:
    """Score a proposed alignment and reject it if it does not improve the match."""
    m, f = normalise_map(moving), normalise_map(fixed)
    before, after = _score(m, f, IDENTITY), _score(m, f, params)
    accepted = bool(after >= before)
    return {
        "params": [float(p) for p in (params if accepted else IDENTITY)],
        "proposed": [float(p) for p in params],
        "ncc_before": before,
        "ncc_after": after if accepted else before,
        "accepted": accepted,
    }


def load_manual_transforms(path: str | Path) -> dict[str, list[float]]:
    """Read `{session key: [tx, ty, theta]}` produced by a manual alignment."""
    with open(path) as f:
        return {k: [float(v) for v in vals] for k, vals in json.load(f).items()}
