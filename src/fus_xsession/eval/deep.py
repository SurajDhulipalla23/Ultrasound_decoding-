"""Training and calibrating the classifier on top of a frozen encoder."""

from __future__ import annotations

import copy

import numpy as np
import torch

from ..data.transforms import random_params, warp
from ..models.classifier import DirectionHead
from ..models.mae import Encoder


@torch.no_grad()
def encode(
    encoder: Encoder, x: np.ndarray, vmap: np.ndarray | None, device: str, batch: int = 64
) -> torch.Tensor:
    """Run trials `(n, T, Z, X)` through the frozen encoder. Tokens are kept on the CPU."""
    encoder.eval()
    out = []
    map_t = None if vmap is None else torch.from_numpy(vmap).to(device)
    for start in range(0, len(x), batch):
        clip = torch.from_numpy(x[start : start + batch]).to(device)
        maps = None if map_t is None else map_t.expand(len(clip), -1, -1)
        out.append(encoder(clip, maps)[0].cpu())
    if not out:
        n_tokens = x.shape[1] * encoder.n_patches
        return torch.zeros(0, n_tokens, encoder.dim)
    return torch.cat(out)


def _batches(n: int, size: int, generator: torch.Generator):
    order = torch.randperm(n, generator=generator)
    for start in range(0, n, size):
        yield order[start : start + size]


def train_head(
    tokens: torch.Tensor, labels: np.ndarray, n_targets: int, hc: dict, seed: int, device: str
) -> DirectionHead:
    """Fit a fresh classifier on tokens from earlier sessions."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    head = DirectionHead(tokens.shape[-1], n_targets, hc["kind"]).to(device)
    if len(tokens) == 0:
        return head.eval()
    opt = torch.optim.AdamW(head.parameters(), lr=hc["lr"], weight_decay=hc["weight_decay"])
    y = torch.from_numpy(np.asarray(labels))
    head.train()
    for _ in range(hc["epochs"]):
        for idx in _batches(len(tokens), hc["batch_size"], gen):
            loss = head.loss(tokens[idx].to(device), y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head.eval()


def calibrate_head(
    head: DirectionHead,
    src_tokens: torch.Tensor,
    src_labels: np.ndarray,
    cal_tokens: torch.Tensor,
    cal_labels: np.ndarray,
    hc: dict,
    seed: int,
    device: str,
) -> DirectionHead:
    """Tune a copy of the classifier on a new session's calibration trials.

    Old trials are replayed alongside the new ones, mirroring how the published
    decoder adds new trials to an aligned earlier session. With no calibration
    trials the classifier is returned unchanged (zero-shot).
    """
    if len(cal_tokens) == 0:
        return head
    gen = torch.Generator().manual_seed(seed)
    tuned = copy.deepcopy(head).to(device).train()
    opt = torch.optim.AdamW(tuned.parameters(), lr=hc["calib_lr"],
                            weight_decay=hc["weight_decay"])
    cal_x = cal_tokens.to(device)
    cal_y = torch.from_numpy(np.asarray(cal_labels)).to(device)
    src_y = torch.from_numpy(np.asarray(src_labels))
    for _ in range(hc["calib_steps"]):
        loss = hc["calib_weight"] * tuned.loss(cal_x, cal_y)
        if len(src_tokens):
            idx = torch.randint(0, len(src_tokens), (hc["batch_size"],), generator=gen)
            loss = loss + tuned.loss(src_tokens[idx].to(device), src_y[idx].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return tuned.eval()


@torch.no_grad()
def predict(head: DirectionHead, tokens: torch.Tensor, device: str, batch: int = 256) -> np.ndarray:
    head.eval()
    out = [head.predict(tokens[i : i + batch].to(device)).cpu()
           for i in range(0, len(tokens), batch)]
    return torch.cat(out).numpy() if out else np.zeros(0, dtype=int)


def train_supervised_encoder(
    x: np.ndarray, labels: np.ndarray, n_targets: int, cfg: dict, seed: int, device: str
) -> Encoder:
    """The "no pretraining" comparison: the same encoder, trained on labelled trials only."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    mc, sc, pc = cfg["model"], cfg["supervised"], cfg["pretrain"]
    encoder = Encoder(x.shape[-2:], mc["patch"], mc["dim"], mc["depth"], mc["heads"],
                      mc["max_frames"], session_token=False).to(device)
    head = DirectionHead(mc["dim"], n_targets, cfg["head"]["kind"]).to(device)
    opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=sc["lr"],
                            weight_decay=sc["weight_decay"])
    xs, ys = torch.from_numpy(x), torch.from_numpy(np.asarray(labels))
    encoder.train()
    head.train()
    for _ in range(sc["epochs"]):
        for idx in _batches(len(xs), sc["batch_size"], gen):
            clip = xs[idx].to(device)
            if pc["augment"]:
                params = random_params(len(clip), pc["aug_shift_px"], pc["aug_rot_deg"], gen)
                clip = warp(clip, params.to(device))
            loss = head.loss(encoder(clip)[0], ys[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return encoder.eval()
