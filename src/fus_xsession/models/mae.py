"""A small masked autoencoder over short fUS clips.

Every frame is cut into patches. The encoder sees a random subset of the patches
from a clip and the decoder fills in the rest. After pretraining, only the
encoder is kept: it turns a clip into a sequence of tokens for the classifier.

With `session_token=True` the encoder also receives the session's vascular image
as extra, never-masked tokens, so it can work out where the probe sat that day.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def sincos_2d(dim: int, grid: tuple[int, int]) -> torch.Tensor:
    """Fixed 2-D sine-cosine position embedding, `(grid_z * grid_x, dim)`."""
    if dim % 4:
        raise ValueError("embedding dim must be divisible by 4")
    freqs = 1.0 / (10000 ** (np.arange(dim // 4) / (dim // 4)))
    zz, xx = np.meshgrid(np.arange(grid[0]), np.arange(grid[1]), indexing="ij")
    parts = []
    for coord in (zz.ravel(), xx.ravel()):
        angle = coord[:, None] * freqs[None]
        parts += [np.sin(angle), np.cos(angle)]
    return torch.from_numpy(np.concatenate(parts, axis=1)).float()


class PatchEmbed(nn.Module):
    def __init__(self, patch: int, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # (B, Z, X) -> (B, N, dim)
        return self.proj(images[:, None]).flatten(2).transpose(1, 2)


def _transformer(dim: int, depth: int, heads: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        dim, heads, dim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class Encoder(nn.Module):
    """Clip `(B, T, Z, X)` -> tokens `(B, T * N, dim)`. T may vary up to `max_frames`."""

    def __init__(
        self,
        img_size: tuple[int, int],
        patch: int = 8,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        max_frames: int = 8,
        session_token: bool = False,
    ):
        super().__init__()
        if img_size[0] % patch or img_size[1] % patch:
            raise ValueError(f"image size {img_size} is not a multiple of patch size {patch}")
        self.config = {
            "img_size": list(img_size), "patch": patch, "dim": dim, "depth": depth,
            "heads": heads, "max_frames": max_frames, "session_token": session_token,
        }
        self.img_size, self.patch, self.dim = tuple(img_size), patch, dim
        self.grid = (img_size[0] // patch, img_size[1] // patch)
        self.n_patches = self.grid[0] * self.grid[1]
        self.max_frames = max_frames
        self.session_token = session_token

        self.embed = PatchEmbed(patch, dim)
        self.register_buffer("pos", sincos_2d(dim, self.grid), persistent=False)
        # Index 0 is the most recent frame, so clips of different length line up at their end.
        self.time = nn.Parameter(torch.zeros(max_frames, dim))
        nn.init.trunc_normal_(self.time, std=0.02)
        if session_token:
            self.map_embed = PatchEmbed(patch, dim)
            self.map_type = nn.Parameter(torch.zeros(dim))
            nn.init.trunc_normal_(self.map_type, std=0.02)
        self.blocks = _transformer(dim, depth, heads)
        self.norm = nn.LayerNorm(dim)

    def embed_clip(self, clip: torch.Tensor) -> torch.Tensor:
        b, t = clip.shape[:2]
        if t > self.max_frames:
            raise ValueError(f"clip has {t} frames, encoder supports {self.max_frames}")
        tokens = self.embed(clip.reshape(b * t, *clip.shape[2:])).reshape(b, t, -1, self.dim)
        age = torch.arange(t - 1, -1, -1, device=clip.device)
        tokens = tokens + self.pos[None, None] + self.time[age][None, :, None]
        return tokens.reshape(b, t * self.n_patches, self.dim)

    def forward(
        self, clip: torch.Tensor, vmap: torch.Tensor | None = None, keep: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns clip tokens and, with session tokens on, the encoded map tokens."""
        tokens = self.embed_clip(clip)
        if keep is not None:
            tokens = torch.gather(tokens, 1, keep[..., None].expand(-1, -1, self.dim))
        n_clip = tokens.shape[1]
        if self.session_token:
            if vmap is None:
                raise ValueError("this encoder needs the session vascular image")
            ctx = self.map_embed(vmap) + self.pos[None] + self.map_type
            tokens = torch.cat([tokens, ctx], dim=1)
        out = self.norm(self.blocks(tokens))
        return out[:, :n_clip], (out[:, n_clip:] if self.session_token else None)


class MAE(nn.Module):
    def __init__(self, encoder: Encoder, dec_dim: int = 64, dec_depth: int = 2, dec_heads: int = 4):
        super().__init__()
        self.encoder = encoder
        self.to_dec = nn.Linear(encoder.dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(dec_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.register_buffer("dec_pos", sincos_2d(dec_dim, encoder.grid), persistent=False)
        self.dec_time = nn.Parameter(torch.zeros(encoder.max_frames, dec_dim))
        nn.init.trunc_normal_(self.dec_time, std=0.02)
        self.dec_blocks = _transformer(dec_dim, dec_depth, dec_heads)
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.head = nn.Linear(dec_dim, encoder.patch**2)

    def patchify(self, clip: torch.Tensor) -> torch.Tensor:
        """`(B, T, Z, X)` -> `(B, T * N, patch * patch)` in the encoder's token order."""
        b, t, z, x = clip.shape
        p = self.encoder.patch
        patches = clip.reshape(b, t, z // p, p, x // p, p).permute(0, 1, 2, 4, 3, 5)
        return patches.reshape(b, t * (z // p) * (x // p), p * p)

    def unpatchify(self, patches: torch.Tensor, n_frames: int) -> torch.Tensor:
        b = patches.shape[0]
        p, (gz, gx) = self.encoder.patch, self.encoder.grid
        clip = patches.reshape(b, n_frames, gz, gx, p, p).permute(0, 1, 2, 4, 3, 5)
        return clip.reshape(b, n_frames, gz * p, gx * p)

    def forward(
        self, clip: torch.Tensor, vmap: torch.Tensor | None = None, mask_ratio: float = 0.75
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the loss on hidden patches, the reconstruction and the mask (1 = hidden)."""
        b, t = clip.shape[:2]
        n_tokens = t * self.encoder.n_patches
        n_keep = max(1, int(round(n_tokens * (1 - mask_ratio))))
        order = torch.rand(b, n_tokens, device=clip.device).argsort(dim=1)
        restore = order.argsort(dim=1)

        encoded, ctx = self.encoder(clip, vmap, keep=order[:, :n_keep])
        dec = self.to_dec(encoded)
        dec = torch.cat([dec, self.mask_token.expand(b, n_tokens - n_keep, -1)], dim=1)
        dec = torch.gather(dec, 1, restore[..., None].expand(-1, -1, dec.shape[-1]))
        age = torch.arange(t - 1, -1, -1, device=clip.device)
        dec = dec + (self.dec_pos[None] + self.dec_time[age][:, None]).reshape(1, n_tokens, -1)
        if ctx is not None:
            dec = torch.cat([dec, self.to_dec(ctx)], dim=1)
        pred = self.head(self.dec_norm(self.dec_blocks(dec))[:, :n_tokens])

        mask = torch.ones(b, n_tokens, device=clip.device)
        mask[:, :n_keep] = 0
        mask = torch.gather(mask, 1, restore)
        per_patch = ((pred - self.patchify(clip)) ** 2).mean(dim=-1)
        loss = (per_patch * mask).sum() / mask.sum().clamp(min=1)
        return loss, pred, mask


def save_encoder(encoder: Encoder, path, extra: dict | None = None) -> None:
    torch.save(
        {"config": encoder.config, "state": encoder.state_dict(), "extra": extra or {}}, path
    )


def load_encoder(path, device: str = "cpu") -> tuple[Encoder, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = dict(ckpt["config"])
    encoder = Encoder(tuple(cfg.pop("img_size")), **cfg)
    encoder.load_state_dict(ckpt["state"])
    return encoder.to(device), ckpt.get("extra", {})
