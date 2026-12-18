"""Where is the model looking?

    python -m fus_xsession.analysis.attribution --config configs/baseline.yaml \
        --session bmi2023/S3R1 [--encoder runs/pretrain/pretrain/encoder.pt]

Writes a map of the pixels that most affect the prediction, laid over the
session's anatomy image. The 2023 study found dorsal LIP and area 7a most
informative in its example session; agreement supports the model.

The maps are derived from the imaging data, so they are saved under `runs/` and
are not committed (two of the three datasets are non-commercial).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ..baseline.pca_lda import PCALDA
from ..config import load_config
from ..data.labels import split_grid
from ..data.splits import role_of
from ..eval import deep
from ..eval.guard import require_frozen
from ..experiment import Context
from ..models.classifier import DirectionHead
from ..models.mae import Encoder, load_encoder
from ..utils import seed_everything, start_run


def linear_maps(x: np.ndarray, y: np.ndarray, variance_to_keep: float = 0.95) -> dict:
    """Two maps from a PCA + LDA fit, each `(Z, X)`.

    `weights` is the decoder's own weighting of each pixel. `pattern` is the
    covariance between each pixel and the decoder's output, which is the map to
    read anatomically: weights can be large on pixels that only cancel noise.
    """
    model = PCALDA(variance_to_keep).fit(x, y)
    flat = x.reshape(len(x), -1).astype(np.float64)
    w = model.voxel_weights()  # (n_directions, d)
    centred = flat - flat.mean(axis=0)
    scores = centred @ w.T
    pattern = (centred.T @ (scores - scores.mean(axis=0))) / (len(x) - 1)
    shape = x.shape[1:]

    def to_map(v: np.ndarray) -> np.ndarray:
        return np.abs(v.reshape(-1, *shape)).mean(axis=(0, 1))

    return {"weights": to_map(w), "pattern": to_map(pattern.T)}


def saliency_map(
    encoder: Encoder, head: DirectionHead, x: np.ndarray, y: np.ndarray,
    vmap: np.ndarray | None, device: str, batch: int = 32,
) -> np.ndarray:
    """Gradient x input for the deep decoder, averaged over trials and frames."""
    encoder.eval()
    head.eval()
    total = torch.zeros(x.shape[-2:])
    map_t = None if vmap is None else torch.from_numpy(vmap).to(device)
    for start in range(0, len(x), batch):
        clip = torch.from_numpy(x[start : start + batch]).to(device).requires_grad_(True)
        labels = torch.from_numpy(y[start : start + batch]).to(device)
        maps = None if map_t is None else map_t.expand(len(clip), -1, -1)
        logits = head(encoder(clip, maps)[0])
        picked = sum(lg.gather(1, tg[:, None]).sum()
                     for lg, tg in zip(logits, head.targets(labels), strict=True))
        (grad,) = torch.autograd.grad(picked, clip)
        total += (grad * clip).abs().sum(dim=(0, 1)).detach().cpu()
    return (total / (len(x) * x.shape[1])).numpy()


def save_overlay(anatomy: np.ndarray, maps: dict[str, np.ndarray], path: Path, title: str) -> None:
    """Each map in a single-hue ramp over the grey anatomy image, strongest pixels only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#338ced", "#0e3d7e"])
    fig, axes = plt.subplots(1, len(maps), figsize=(4.2 * len(maps), 4.6), squeeze=False)
    for ax, (name, attr) in zip(axes[0], maps.items(), strict=True):
        ax.imshow(np.sqrt(np.clip(anatomy, 0, None)), cmap="gray")
        cut = np.quantile(attr, 0.9)
        shown = np.ma.masked_less(attr, cut)
        im = ax.imshow(shown, cmap=ramp, alpha=0.85, vmin=cut, vmax=attr.max())
        ax.set_title(name, fontsize=10, color="#191919", loc="left")
        ax.set_xlabel("width (pixels)", color="#666666", fontsize=9)
        ax.set_ylabel("depth (pixels)", color="#666666", fontsize=9)
        ax.tick_params(colors="#666666", labelsize=8)
        bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("attribution (top 10% of pixels)", color="#666666", fontsize=8)
        bar.ax.tick_params(colors="#666666", labelsize=7)
    fig.suptitle(title, fontsize=11, color="#191919", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--session", required=True, help="session key, e.g. bmi2023/S3R1")
    parser.add_argument("--encoder", help="also compute the deep decoder's saliency map")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    ctx = Context(cfg)
    if role_of(ctx.manifest, args.session) == "heldout":
        require_frozen(cfg, f"attribution on held-out session {args.session}")
    run_dir = start_run(cfg, "attribution", cfg["seed"], {"session": args.session})

    sess = ctx.session(args.session)
    x, y = sess.windows(**ctx.window_kwargs, crop=ctx.crop)
    targets = [("direction", y)] if sess.record.n_targets == 2 else list(
        zip(("horizontal", "vertical"), split_grid(y), strict=True))
    maps = {}
    for name, labels in targets:
        for kind, attr in linear_maps(x, labels, cfg["baseline"]["variance_to_keep"]).items():
            maps[f"linear {kind}, {name}"] = attr
    if args.encoder:
        encoder, _ = load_encoder(args.encoder, ctx.device)
        tokens = deep.encode(encoder, x, None, ctx.device)
        head = deep.train_head(tokens, y, sess.record.n_targets, cfg["head"], cfg["seed"],
                               ctx.device)
        maps["deep saliency"] = saliency_map(encoder, head, x, y, None, ctx.device)

    stem = args.session.replace("/", "_")
    np.savez(run_dir / f"{stem}.npz", **{k.replace(" ", "_").replace(",", ""): v
                                         for k, v in maps.items()})
    anatomy = sess.vascular_map[: ctx.crop[0], : ctx.crop[1]]
    save_overlay(anatomy, maps, run_dir / f"{stem}.png", f"Attribution, {args.session}")
    print(f"wrote {run_dir / f'{stem}.png'}")


if __name__ == "__main__":
    main()
