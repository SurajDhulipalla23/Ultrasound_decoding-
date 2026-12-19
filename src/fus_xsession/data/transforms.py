"""In-plane rigid transforms, shared by every alignment method.

A transform is `(tx, ty, theta)`: rotate the image by `theta` radians about its
centre, then translate by `(tx, ty)` pixels (x is width, y is depth). A point `q`
of the input lands at `R(theta)(q - c) + c + t` in the output.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IDENTITY = (0.0, 0.0, 0.0)


def _affine_theta(params: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Sampling matrices for `affine_grid` (output coords -> input coords, normalised)."""
    tx, ty, th = params[..., 0], params[..., 1], params[..., 2]
    cos, sin = torch.cos(th), torch.sin(th)
    row_x = torch.stack(
        [cos, sin * height / width, -(2.0 / width) * (cos * tx + sin * ty)], dim=-1
    )
    row_y = torch.stack(
        [-sin * width / height, cos, -(2.0 / height) * (-sin * tx + cos * ty)], dim=-1
    )
    return torch.stack([row_x, row_y], dim=-2)


def warp(images: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """Apply one transform per batch item to `(B, C, H, W)` images. Outside is zero."""
    if params.dim() == 1:
        params = params.expand(images.shape[0], 3)
    theta = _affine_theta(params.to(images.dtype), images.shape[-2], images.shape[-1])
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def warp_np(images: np.ndarray, params) -> np.ndarray:
    """Apply a single transform to an `(..., H, W)` numpy array."""
    params = np.asarray(params, dtype=np.float32)
    if not np.any(params):
        return np.asarray(images, dtype=np.float32)
    arr = torch.from_numpy(np.array(images, dtype=np.float32))
    flat = arr.reshape(1, -1, *arr.shape[-2:])
    out = warp(flat, torch.from_numpy(params))
    return out.reshape(arr.shape).numpy()


def invert(params: torch.Tensor) -> torch.Tensor:
    tx, ty, th = params[..., 0], params[..., 1], params[..., 2]
    cos, sin = torch.cos(-th), torch.sin(-th)
    return torch.stack([-(cos * tx - sin * ty), -(sin * tx + cos * ty), -th], dim=-1)


def compose(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """The single transform equal to applying `first`, then `second`."""
    tx, ty, th1 = first[..., 0], first[..., 1], first[..., 2]
    cos, sin = torch.cos(second[..., 2]), torch.sin(second[..., 2])
    return torch.stack(
        [cos * tx - sin * ty + second[..., 0], sin * tx + cos * ty + second[..., 1],
         th1 + second[..., 2]],
        dim=-1,
    )


def random_params(
    n: int, max_shift_px: float, max_rot_deg: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Uniform random shifts and rotations, imitating day-to-day probe placement."""
    u = torch.rand(n, 3, generator=generator) * 2 - 1
    # float32 on purpose: a NumPy scalar here makes the tensor float64, which Apple's
    # GPU backend cannot hold.
    scale = torch.tensor([max_shift_px, max_shift_px, float(np.deg2rad(max_rot_deg))],
                         dtype=torch.float32)
    return u * scale
