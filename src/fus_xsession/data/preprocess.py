"""Turn raw power-Doppler frames into decoder inputs.

Follows the published pipeline: take the frames up to and including an anchor
frame, z-score every voxel over a rolling buffer of the preceding frames, smooth
each frame with a small disk filter, and keep the last few frames.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .transforms import warp_np


def disk_kernel(radius: float, oversample: int = 9) -> np.ndarray:
    """Normalised pillbox with soft edges (area-weighted, like MATLAB's `fspecial('disk')`)."""
    half = int(np.ceil(radius))
    size = 2 * half + 1
    fine = (np.arange(size * oversample) + 0.5) / oversample - size / 2
    yy, xx = np.meshgrid(fine, fine, indexing="ij")
    inside = (xx**2 + yy**2) <= radius**2
    kernel = inside.reshape(size, oversample, size, oversample).mean(axis=(1, 3))
    return (kernel / kernel.sum()).astype(np.float32)


def zscore_over_time(buffer: np.ndarray) -> np.ndarray:
    """Z-score each voxel across the first axis. Constant voxels become zero."""
    mean = buffer.mean(axis=0, keepdims=True)
    std = buffer.std(axis=0, ddof=1, keepdims=True) if buffer.shape[0] > 1 else 0 * mean
    out = buffer - mean
    np.divide(out, std, out=out, where=std > 1e-12)
    out[:, (std <= 1e-12)[0]] = 0.0
    return out


def crop_to(frames: np.ndarray, shape: tuple[int, int] | None) -> np.ndarray:
    """Keep the top-left `shape` of the last two axes, as the published code does."""
    if shape is None:
        return frames
    return frames[..., : shape[0], : shape[1]]


def extract_windows(
    dop: np.ndarray,
    anchors: np.ndarray,
    n_frames: int = 3,
    buffer: int = 60,
    zscore: bool = True,
    disk_radius: float = 2,
    params=None,
    crop: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decoder inputs for a list of anchor frames.

    Returns `(len(anchors), n_frames, Z, X)` float32. `params` is an optional rigid
    transform applied to the raw frames before normalisation, which is where the
    published pipeline applies its alignment.
    """
    kernel = disk_kernel(disk_radius) if disk_radius else None
    out = []
    for anchor in np.asarray(anchors, dtype=int):
        start = max(0, anchor - buffer)
        if anchor - start + 1 < n_frames:
            raise ValueError(f"anchor {anchor} has fewer than {n_frames} frames before it")
        window = np.asarray(crop_to(dop[start : anchor + 1], crop), dtype=np.float32)
        if params is not None:
            window = warp_np(window, params)
        if zscore:
            window = zscore_over_time(window)
        window = window[-n_frames:]
        if kernel is not None:
            window = ndimage.correlate(window, kernel[None], mode="constant")
        out.append(window)
    if not out:
        z, x = crop_to(dop[:1], crop).shape[-2:]
        return np.zeros((0, n_frames, z, x), dtype=np.float32)
    return np.stack(out).astype(np.float32)


def normalise_map(image: np.ndarray) -> np.ndarray:
    """Compress and z-score a vascular image so alignment is not driven by a few bright vessels."""
    img = np.sqrt(np.clip(np.asarray(image, dtype=np.float32), 0, None))
    lo, hi = np.percentile(img, [1, 99])
    img = np.clip(img, lo, hi)
    return ((img - img.mean()) / (img.std() + 1e-8)).astype(np.float32)
