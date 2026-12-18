"""Step 1: reproduce the published decoder and write the reproduction table.

    python -m fus_xsession.baseline.reproduce --config configs/baseline.yaml

Each session is replayed online twice: from scratch, and reusing the earlier
session the published study reused for it (the `pretraining_sessionrun` column of
the project record), aligned to the new session.

By default only training and validation sessions are replayed. `--include-heldout`
adds the rest and is refused until PREREGISTRATION.md is frozen, so the full
table is completed in the final-test week.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import config_hash, load_config
from ..data.splits import role_of
from ..eval.guard import require_frozen
from ..experiment import Context
from ..utils import git_commit, seed_everything, start_run
from .online import simulate_online
from .registration import checked, register_classical

# Two-direction eye movements, from the 2023 paper as quoted in SPEC.md. Check these
# against the paper's text and figures before relying on the comparison.
PUBLISHED = pd.DataFrame(
    [
        {"monkey": "P", "mode": "scratch", "accuracy": 0.754, "trials_to_significance": 40},
        {"monkey": "P", "mode": "reuse", "accuracy": 0.802, "trials_to_significance": 9},
        {"monkey": "L", "mode": "scratch", "accuracy": 0.623, "trials_to_significance": 103},
        {"monkey": "L", "mode": "reuse", "accuracy": 0.668, "trials_to_significance": 71},
    ]
)


def run(cfg: dict, include_heldout: bool = False) -> pd.DataFrame:
    ctx = Context(cfg)
    bc, rc = cfg["baseline"], cfg["registration"]
    if include_heldout:
        require_frozen(cfg, "baseline reproduction on held-out sessions")
    allowed = ("train", "val", "heldout") if include_heldout else ("train", "val")
    by_name = {f"S{r.session}R{r.run}": r for r in ctx.records()}
    kwargs = {"min_train": bc["min_train"], "add_all_trials": bc["add_all_trials"],
              "variance_to_keep": bc["variance_to_keep"], "classwise": bc["classwise"],
              "alpha": cfg["eval"]["alpha"]}
    meta = {"dataset": cfg["data"]["dataset"], "git_commit": git_commit(),
            "config_hash": config_hash(cfg)}

    rows = []
    for rec in ctx.records():
        role = role_of(ctx.manifest, rec.key)
        if role not in allowed or rec.n_targets not in (2, 8):
            continue
        sess = ctx.session(rec.key)
        x, y = sess.windows(**ctx.window_kwargs, crop=ctx.crop)
        trials = sess.valid_trials(cfg["data"]["trial_filter"], cfg["data"]["n_frames"])
        success = np.array([t["success"] for t in trials], dtype=bool)
        base = {**meta, "session": rec.key, "monkey": rec.monkey, "group": rec.group,
                "role": role, "n_targets": rec.n_targets, "n_trials": len(y)}

        out = simulate_online(x, y, rec.n_targets, success, **kwargs)
        rows.append({**base, "mode": "scratch", **{k: v for k, v in out.items() if k != "pred"}})

        old = by_name.get(rec.pretraining_session or "")
        if old is None or role_of(ctx.manifest, old.key) not in allowed:
            continue
        old_sess = ctx.session(old.key)
        z, xw = ctx.crop
        moving, fixed = old_sess.vascular_map[:z, :xw], sess.vascular_map[:z, :xw]
        # The paper aligns the old session to the new one by hand. Those transforms are
        # not in the release, so the automatic classical search stands in for them.
        proposed = register_classical(moving, fixed, rc["max_shift_px"], rc["max_rot_deg"])
        reg = checked(moving, fixed, proposed)
        pre_x, pre_y = old_sess.windows(**ctx.window_kwargs, crop=ctx.crop,
                                        params=reg["params"] if any(reg["params"]) else None)
        out = simulate_online(x, y, rec.n_targets, success, pre_x, pre_y, **kwargs)
        rows.append({**base, "mode": "reuse", "reused_session": old.key,
                     "reg_ncc_before": reg["ncc_before"], "reg_ncc_after": reg["ncc_after"],
                     **{k: v for k, v in out.items() if k != "pred"}})
    return pd.DataFrame(rows)


def reproduction_table(results: pd.DataFrame) -> pd.DataFrame:
    """Paper numbers next to this repository's, for two-target saccade sessions."""
    two = results[results["group"].str.contains("-saccade-2-")]
    ours = (two.groupby(["monkey", "mode"])
            .agg(accuracy_ours=("accuracy", "mean"),
                 trials_to_significance_ours=("trials_to_significance_session", "mean"),
                 n_sessions=("session", "nunique"))
            .reset_index())
    table = PUBLISHED.rename(columns={"accuracy": "accuracy_paper",
                                      "trials_to_significance": "trials_to_significance_paper"})
    table = table.merge(ours, on=["monkey", "mode"], how="left")
    table["accuracy_diff_points"] = 100 * (table["accuracy_ours"] - table["accuracy_paper"])
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--include-heldout", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    start_run(cfg, "baseline", cfg["seed"], {"include_heldout": args.include_heldout})

    results = run(cfg, args.include_heldout)
    out = Path(cfg["paths"]["results"])
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "reproduction_sessions.csv", index=False)
    cols = ["session", "role", "mode", "n_predicted", "accuracy", "trials_to_significance_session"]
    print(results[cols].round(3).to_string(index=False))
    if cfg["data"]["dataset"] == "bmi2023":  # the paper comparison means nothing elsewhere
        table = reproduction_table(results)
        table.to_csv(out / "reproduction_table.csv", index=False)
        print(f"\n{table.round(3).to_string(index=False)}\n")
        print(f"wrote {out / 'reproduction_table.csv'}")
    print(f"wrote {out / 'reproduction_sessions.csv'}")

if __name__ == "__main__":
    main()
