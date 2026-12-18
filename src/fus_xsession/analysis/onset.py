"""How early can direction be read?

    python -m fus_xsession.analysis.onset --config configs/baseline.yaml

The linear decoder is run with its input window ending at each image around the
memory period, cross-validated within a session, and accuracy is written against
time. Blood flow lags neural activity by a second or more and the published
system added about 800 ms of processing, so the curve shows the practical speed
limit, not when the brain first knows.

Only the linear decoder is covered so far; the deep decoder would need tokens
recomputed per time point.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ..baseline.pca_lda import DirectionDecoder
from ..config import load_config
from ..data.preprocess import extract_windows
from ..data.splits import role_of
from ..data.store import Session
from ..eval.guard import require_frozen
from ..eval.metrics import chance_level, summarise
from ..eval.significance import binomial_pvalue
from ..experiment import Context
from ..utils import seed_everything, start_run


def cross_validated_predictions(
    x: np.ndarray, y: np.ndarray, n_targets: int, n_folds: int = 5, seed: int = 0, **decoder_kwargs
) -> np.ndarray:
    pred = np.zeros_like(y)
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for train, test in folds.split(x, y):
        pred[test] = DirectionDecoder(n_targets, **decoder_kwargs).fit(x[train], y[train]).predict(
            x[test])
    return pred


def timecourse(
    sess: Session,
    window_kwargs: dict,
    crop: tuple[int, int],
    offsets: list[int],
    align: str = "memory_start",
    n_folds: int = 5,
    seed: int = 0,
    **decoder_kwargs,
) -> pd.DataFrame:
    """Accuracy with the input window ending `offset` frames after the alignment event.

    `memory_start` keeps, at each offset, only trials still in their memory period,
    so nothing after the go signal leaks in. `movement` counts back from the last
    memory frame.
    """
    kw = dict(window_kwargs)
    trials = sess.valid_trials(kw.pop("trial_filter"), kw["n_frames"])
    y = np.array([t["label"] for t in trials], dtype=int)
    start = np.array([t["memory_start"] for t in trials])
    end = np.array([t["anchor"] for t in trials])
    n_targets = sess.record.n_targets

    rows = []
    for offset in offsets:
        anchors = (start if align == "memory_start" else end) + offset
        keep = (anchors >= kw["n_frames"] - 1) & (anchors < sess.meta["n_frames"])
        if align == "memory_start":
            keep &= anchors <= end
        labels, counts = np.unique(y[keep], return_counts=True)
        if len(labels) < 2 or counts.min() < n_folds:
            continue
        x = extract_windows(sess.dop, anchors[keep], crop=crop, **kw)
        pred = cross_validated_predictions(x, y[keep], n_targets, n_folds, seed, **decoder_kwargs)
        stats = summarise(pred, y[keep], n_targets, seed=seed)
        rows.append({
            "session": sess.key, "monkey": sess.record.monkey, "group": sess.record.group,
            "n_targets": n_targets, "align": align, "offset_frames": offset,
            "time_s": offset / sess.frame_rate, **stats,
            "p_binomial": binomial_pvalue(stats["n_correct"], stats["n_test"],
                                          chance_level(n_targets)),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--align", default="memory_start", choices=["memory_start", "movement"])
    parser.add_argument("--offsets", type=int, nargs=2, default=[-4, 12], metavar=("FIRST", "LAST"))
    parser.add_argument("--include-heldout", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    if args.include_heldout:
        require_frozen(cfg, "decoding-onset analysis on held-out sessions")
    start_run(cfg, "onset", cfg["seed"])
    ctx = Context(cfg)
    allowed = ("train", "val", "heldout") if args.include_heldout else ("train", "val")
    bc = cfg["baseline"]

    parts = []
    for rec in ctx.records():
        role = role_of(ctx.manifest, rec.key)
        if role not in allowed or rec.n_targets not in (2, 8):
            continue
        part = timecourse(ctx.session(rec.key), ctx.window_kwargs, ctx.crop,
                          list(range(args.offsets[0], args.offsets[1] + 1)), args.align,
                          seed=cfg["seed"], variance_to_keep=bc["variance_to_keep"],
                          classwise=bc["classwise"])
        parts.append(part.assign(role=role, dataset=cfg["data"]["dataset"]))
        print(f"{rec.key}: {len(part)} time points")
    out = Path(cfg["paths"]["results"])
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(out / "onset.csv", index=False)
    print(f"wrote {out / 'onset.csv'}")


if __name__ == "__main__":
    main()
