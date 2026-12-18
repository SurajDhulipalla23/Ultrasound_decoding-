"""Small classifiers that read encoder tokens and predict the intended direction."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class AttnPool(nn.Module):
    """One learned query attends over the tokens; a linear layer classifies the result.

    Unlike mean pooling this can weight some image regions over others, which
    matters because direction is encoded in where the signal is.
    """

    def __init__(self, dim: int, n_out: int, heads: int = 4):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, n_out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.attn(self.query.expand(len(tokens), -1, -1), tokens, tokens)
        return self.fc(self.norm(pooled[:, 0]))


class MeanPool(nn.Module):
    def __init__(self, dim: int, n_out: int):
        super().__init__()
        self.fc = nn.Linear(dim, n_out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.fc(tokens.mean(dim=1))


class DirectionHead(nn.Module):
    """Works on raw target labels.

    Two targets: one 2-way output. Eight targets: a 3-way horizontal and a 3-way
    vertical output, combined into a grid position as in the original study.
    """

    def __init__(self, dim: int, n_targets: int, kind: str = "attn"):
        super().__init__()
        if n_targets not in (2, 8):
            raise ValueError(f"unsupported number of targets: {n_targets}")
        self.n_targets = n_targets
        sizes = [2] if n_targets == 2 else [3, 3]
        make = (lambda n: AttnPool(dim, n)) if kind == "attn" else (lambda n: MeanPool(dim, n))
        self.outputs = nn.ModuleList([make(n) for n in sizes])

    def forward(self, tokens: torch.Tensor) -> list[torch.Tensor]:
        return [out(tokens) for out in self.outputs]

    def targets(self, labels: torch.Tensor) -> list[torch.Tensor]:
        labels = labels.long()
        if self.n_targets == 2:
            return [labels - 1]
        return [(labels - 1) % 3, torch.div(labels - 1, 3, rounding_mode="floor")]

    def loss(self, tokens: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = self(tokens)
        return sum(
            F.cross_entropy(lg, tg) for lg, tg in zip(logits, self.targets(labels), strict=True)
        )

    @torch.no_grad()
    def predict(self, tokens: torch.Tensor) -> torch.Tensor:
        picks = [lg.argmax(dim=1) for lg in self(tokens)]
        if self.n_targets == 2:
            return picks[0] + 1
        return picks[0] + 3 * picks[1] + 1
