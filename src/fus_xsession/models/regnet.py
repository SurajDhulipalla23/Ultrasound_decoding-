"""Learned registration: a small network that predicts shift and rotation.

Given a session's vascular image and a reference image, the network outputs the
rigid transform that maps the first onto the second. It is trained without any
human labels, on images that were shifted and rotated by a known random amount.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..data.transforms import compose, warp


def ncc_loss(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """1 - correlation per batch item, over pixels where `valid` is true. Inputs `(B, Z, X)`."""
    w = valid.float()
    n = w.sum(dim=(1, 2)).clamp(min=1)
    a = (a - (a * w).sum(dim=(1, 2), keepdim=True) / n[:, None, None]) * w
    b = (b - (b * w).sum(dim=(1, 2), keepdim=True) / n[:, None, None]) * w
    denom = torch.sqrt((a**2).sum(dim=(1, 2)) * (b**2).sum(dim=(1, 2))).clamp(min=1e-8)
    return 1 - (a * b).sum(dim=(1, 2)) / denom


class RegNet(nn.Module):
    def __init__(self, max_shift_px: float = 15, max_rot_deg: float = 10, width: int = 32):
        super().__init__()
        self.config = {"max_shift_px": max_shift_px, "max_rot_deg": max_rot_deg, "width": width}
        chans = [2, width, width * 2, width * 4, width * 4]
        layers = []
        for i in range(4):
            layers += [
                nn.Conv2d(chans[i], chans[i + 1], 5 if i == 0 else 3, stride=2,
                          padding=2 if i == 0 else 1),
                nn.GroupNorm(8, chans[i + 1]),
                nn.GELU(),
            ]
        self.features = nn.Sequential(*layers)
        # A coarse grid, not a global average: rotation shows up as displacement that
        # differs across the image, so the head needs to know where each feature is.
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Sequential(nn.Linear(chans[-1] * 16, 128), nn.GELU(), nn.Linear(128, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer(
            "scale", torch.tensor([max_shift_px, max_shift_px, float(np.deg2rad(max_rot_deg))],
                                  dtype=torch.float32),
            persistent=False,
        )

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        """`(B, Z, X)` image pairs -> `(B, 3)` transforms taking `moving` onto `fixed`."""
        feats = self.features(torch.stack([moving, fixed], dim=1))
        return torch.tanh(self.head(self.pool(feats).flatten(1))) * self.scale

    @torch.no_grad()
    def register(self, moving: torch.Tensor, fixed: torch.Tensor, n_iter: int = 3) -> torch.Tensor:
        """Apply the network a few times, each pass correcting what the last one left."""
        params = torch.zeros(moving.shape[0], 3, device=moving.device)
        for _ in range(n_iter):
            current = warp(moving[:, None], params)[:, 0]
            params = compose(params, self(current, fixed))
        return params


def save_regnet(net: RegNet, path, extra: dict | None = None) -> None:
    torch.save({"config": net.config, "state": net.state_dict(), "extra": extra or {}}, path)


def load_regnet(path, device: str = "cpu") -> RegNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    net = RegNet(**ckpt["config"])
    net.load_state_dict(ckpt["state"])
    return net.to(device).eval()
