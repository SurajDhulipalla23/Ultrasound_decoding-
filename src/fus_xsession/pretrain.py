"""Self-supervised training on unlabelled images. Two commands:

    python -m fus_xsession.pretrain mae    --config configs/pretrain.yaml
    python -m fus_xsession.pretrain regnet --config configs/regnet.yaml

Both read frames from training sessions only. Validation and held-out sessions
are never opened here.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import load_config
from .data.clips import ClipDataset
from .data.preprocess import normalise_map
from .data.splits import overlapping_sessions
from .data.store import Session, available_sessions
from .data.transforms import invert, random_params, warp
from .experiment import Context
from .models.mae import MAE, Encoder, save_encoder
from .models.regnet import RegNet, ncc_loss, save_regnet
from .utils import seed_everything, start_run


def training_sessions(ctx: Context) -> list[Session]:
    """Training-role sessions of the configured animals, plus any extra unlabelled datasets."""
    cfg = ctx.cfg["pretrain"]
    sessions = [ctx.session(r.key) for r in ctx.records("train") if r.monkey in cfg["monkeys"]]
    for dataset in cfg.get("extra_datasets") or []:
        extra = [s for s in available_sessions(ctx.root, dataset)
                 if s.record.monkey in cfg["monkeys"]]
        leaked = overlapping_sessions([s.record for s in extra], ctx.manifest)
        too_small = {s.key for s in extra
                     if s.shape[0] < ctx.crop[0] or s.shape[1] < ctx.crop[1]}
        kept = [s for s in extra if s.key not in leaked | too_small]
        print(f"{dataset}: using {len(kept)} sessions, dropped {len(leaked)} that share a day "
              f"with a validation or held-out session and {len(too_small - leaked)} too small")
        sessions += kept
    if not sessions:
        raise ValueError("no training sessions found for pretraining")
    return sessions


def _lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def _save_reconstructions(mae: MAE, clip, vmap, mask_ratio: float, path) -> None:
    """Input, what the encoder saw, and the filled-in result, for a visual check."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mae.eval()
    with torch.no_grad():
        _, pred, mask = mae(clip, vmap, mask_ratio)
    t = clip.shape[1]
    target = mae.patchify(clip)
    seen = mae.unpatchify(target * (1 - mask[..., None]), t)
    filled = mae.unpatchify(target * (1 - mask[..., None]) + pred * mask[..., None], t)
    rows = min(4, len(clip))
    fig, axes = plt.subplots(rows, 3, figsize=(9, 2.6 * rows), squeeze=False)
    for i in range(rows):
        panels = (clip[i, -1], seen[i, -1], filled[i, -1])
        for ax, img, title in zip(axes[i], panels, ("input", "visible patches", "reconstruction"),
                                  strict=True):
            ax.imshow(img.cpu().numpy(), cmap="gray", vmin=-2.5, vmax=2.5)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    mae.train()


def train_mae(cfg: dict) -> dict:
    seed = cfg["seed"]
    seed_everything(seed)
    ctx = Context(cfg)
    pc, mc = cfg["pretrain"], cfg["model"]
    sessions = training_sessions(ctx)
    run_dir = start_run(cfg, "pretrain", seed, {"sessions": [s.key for s in sessions]})

    dataset = ClipDataset(
        sessions, clip_len=max(pc["clip_lens"]), buffer=cfg["data"]["buffer"],
        disk_radius=cfg["data"]["disk_radius"], crop=ctx.crop,
        data_fraction=pc["data_fraction"], samples_per_epoch=pc["steps"] * pc["batch_size"],
    )
    loader = DataLoader(dataset, batch_size=pc["batch_size"], num_workers=pc["num_workers"],
                        drop_last=True)
    encoder = Encoder(ctx.crop, mc["patch"], mc["dim"], mc["depth"], mc["heads"],
                      mc["max_frames"], mc["session_token"])
    mae = MAE(encoder, mc["dec_dim"], mc["dec_depth"]).to(ctx.device)
    opt = torch.optim.AdamW(mae.parameters(), lr=pc["lr"], weight_decay=pc["weight_decay"])
    rng = np.random.default_rng(seed)

    history, clip, vmap = [], None, None
    for step, (clip, vmap, _) in enumerate(loader):
        clip, vmap = clip.to(ctx.device), vmap.to(ctx.device)
        clip = clip[:, -int(rng.choice(pc["clip_lens"])):]
        if pc["augment"]:
            # The same shift and rotation for a clip and its session image, as if the
            # probe had landed somewhere else that day.
            params = random_params(len(clip), pc["aug_shift_px"], pc["aug_rot_deg"]).to(ctx.device)
            clip = warp(clip, params)
            vmap = warp(vmap[:, None], params)[:, 0]
        for group in opt.param_groups:
            group["lr"] = _lr_at(step, pc["lr"], pc["warmup_steps"], pc["steps"])
        loss, _, _ = mae(clip, vmap if mc["session_token"] else None, pc["mask_ratio"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % pc["log_every"] == 0 or step == pc["steps"] - 1:
            history.append({"step": step, "loss": loss.item()})
            print(f"mae step {step:6d}  loss {loss.item():.4f}")

    extra = {"crop": list(ctx.crop), "steps": pc["steps"], "sessions": [s.key for s in sessions],
             "final_loss": history[-1]["loss"]}
    save_encoder(mae.encoder, run_dir / "encoder.pt", extra)
    with open(run_dir / "loss.json", "w") as f:
        json.dump(history, f)
    _save_reconstructions(mae, clip, vmap if mc["session_token"] else None, pc["mask_ratio"],
                          run_dir / "reconstructions.png")
    print(f"saved {run_dir / 'encoder.pt'}")
    return {"run_dir": str(run_dir), "history": history}


def _image_bank(sessions: list[Session], crop, per_session: int, rng) -> list[torch.Tensor]:
    """Per session: its vascular image plus a few short time-averages, all normalised."""
    bank = []
    for s in sessions:
        images = [s.vascular_map[: crop[0], : crop[1]]]
        n = s.meta["n_frames"]
        for _ in range(per_session):
            start = int(rng.integers(0, max(1, n - 100)))
            images.append(np.asarray(s.dop[start : start + 100, : crop[0], : crop[1]]).mean(axis=0))
        bank.append(torch.from_numpy(np.stack([normalise_map(i) for i in images])))
    return bank


def train_regnet(cfg: dict) -> dict:
    seed = cfg["seed"]
    seed_everything(seed)
    ctx = Context(cfg)
    rc, reg = cfg["regnet"], cfg["registration"]
    sessions = [ctx.session(r.key) for r in ctx.records("train")]
    run_dir = start_run(cfg, "regnet", seed, {"sessions": [s.key for s in sessions]})
    rng = np.random.default_rng(seed)
    bank = _image_bank(sessions, ctx.crop, rc["images_per_session"], rng)

    net = RegNet(reg["max_shift_px"], reg["max_rot_deg"], rc["width"]).to(ctx.device)
    opt = torch.optim.AdamW(net.parameters(), lr=rc["lr"], weight_decay=1e-4)
    ones = torch.ones(rc["batch_size"], 1, *ctx.crop, device=ctx.device)

    def batch(n: int):
        fixed, moving = [], []
        for _ in range(n):
            images = bank[int(rng.integers(len(bank)))]
            a, b = rng.integers(len(images), size=2)
            fixed.append(images[a])
            moving.append(images[b])
        fixed, moving = torch.stack(fixed).to(ctx.device), torch.stack(moving).to(ctx.device)
        # Mix large and small misalignments so later refinement passes are trained too.
        size = torch.from_numpy(rng.choice([1.0, 0.3, 0.1], size=(n, 1))).float()
        true = (random_params(n, reg["max_shift_px"], reg["max_rot_deg"]) * size).to(ctx.device)
        moved = warp(moving[:, None], true)[:, 0]
        gain = 1 + 0.2 * torch.randn(n, 1, 1, device=ctx.device)
        moved = moved * gain + 0.1 * torch.randn_like(moved)
        return fixed, moved, true

    history = []
    for step in range(rc["steps"]):
        fixed, moved, true = batch(rc["batch_size"])
        pred = net(moved, fixed)
        param_loss = F.smooth_l1_loss(pred / net.scale, invert(true) / net.scale)
        aligned = warp(moved[:, None], pred)[:, 0]
        valid = warp(warp(ones, true), pred)[:, 0] > 0.99
        image_loss = ncc_loss(aligned, fixed, valid).mean()
        loss = param_loss + rc["image_loss_weight"] * image_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == rc["steps"] - 1:
            history.append({"step": step, "loss": loss.item(), "param": param_loss.item(),
                            "image": image_loss.item()})
            print(f"regnet step {step:6d}  loss {loss.item():.4f}")

    # How well does it undo known transforms on the training images?
    net.eval()
    fixed, moved, true = batch(256)
    with torch.no_grad():
        err = net.register(moved, fixed, reg["n_iter"]) - invert(true)
    report = {
        "shift_err_px_mean": float(err[:, :2].abs().mean()),
        "rot_err_deg_mean": float(np.rad2deg(err[:, 2].abs().mean().item())),
    }
    save_regnet(net, run_dir / "regnet.pt", {"crop": list(ctx.crop), **report})
    with open(run_dir / "regnet_metrics.json", "w") as f:
        json.dump({"history": history, **report}, f)
    print(f"saved {run_dir / 'regnet.pt'}  {report}")
    return {"run_dir": str(run_dir), **report}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["mae", "regnet"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", help="run name; defaults to the config file name")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.name:
        cfg["name"] = args.name
    (train_mae if args.what == "mae" else train_regnet)(cfg)


if __name__ == "__main__":
    main()
