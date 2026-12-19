"""Step 1: reproduce the published decoder and write the reproduction table.

    python -m fus_xsession.baseline.reproduce --config configs/baseline.yaml

Each session gets up to four rows:

- `recorded`: the predictions the authors' closed-loop decoder made on the day,
  read from the file. Nothing of ours is fitted, so this checks trial extraction
  and the significance rule against the paper.
- `as_run`: our decoder replayed under the conditions of the day: the same
  earlier session if one was reused, only rewarded trials added to the training
  set, first prediction on the trial where the logged ones start. Its
  `agreement_with_recorded` is the share of trials where it and the closed-loop
  decoder chose the same direction. This is the like-for-like check of the
  decoder itself.
- `scratch`: our decoder replayed with no earlier data, under the settings of
  the authors' simulation script (every completed trial joins the training set).
- `reuse`: the same, starting from the earlier session the published study
  reused (the `pretraining_sessionrun` column of the project record), aligned
  to the new session.

The paper's "from scratch" numbers average closed-loop sessions run without
pretraining and post hoc replays of the others; its "pretrained" numbers are
closed-loop sessions only. "Trials to significance" in the paper counts predicted
trials, so the warm-up trials of a from-scratch session are not included.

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
from ..data.labels import angular_error
from ..data.splits import role_of
from ..eval.guard import require_frozen
from ..eval.metrics import chance_level
from ..eval.significance import last_nonsignificant_trial
from ..experiment import Context
from ..utils import git_commit, seed_everything, start_run
from .online import angular_last_nonsignificant, simulate_online
from .registration import checked, register_classical

# Two-direction eye movements, Results section of Griggs, Norman et al. 2024
# (Nat. Neurosci. 27, 196-207), read from the open-access text (PMC10774125).
# Values are mean across sessions; `n_sessions` is the paper's session count.
PUBLISHED = pd.DataFrame(
    [
        {"monkey": "P", "mode": "scratch", "accuracy": 0.7543, "trials_to_significance": 40.2,
         "n_sessions_paper": 5},
        {"monkey": "P", "mode": "reuse", "accuracy": 0.8021, "trials_to_significance": 9.0,
         "n_sessions_paper": 3},
        {"monkey": "L", "mode": "scratch", "accuracy": 0.6230, "trials_to_significance": 103.4,
         "n_sessions_paper": 5},
        {"monkey": "L", "mode": "reuse", "accuracy": 0.6678, "trials_to_significance": 71.0,
         "n_sessions_paper": 4},
    ]
)


def recorded_performance(frames: dict, n_targets: int, alpha: float = 0.05) -> dict:
    """Score the closed-loop predictions stored in a session file.

    Follows the authors' analysis script: every frame that carries a prediction
    is one trial, whatever the animal did afterwards.
    """
    pred_all = np.nan_to_num(np.asarray(frames["predicted_labels"], dtype=float))
    made = np.flatnonzero(pred_all != 0)
    pred = pred_all[made].astype(int)
    true = np.nan_to_num(np.asarray(frames["actual_labels"], dtype=float))[made].astype(int)
    if len(made) == 0:
        return {"n_predicted": 0}
    correct = (pred == true).astype(float)
    if n_targets == 2:
        last = last_nonsignificant_trial(correct, chance_level(n_targets), alpha)
        err = np.where(correct == 1, 0.0, 180.0)
    else:
        last = angular_last_nonsignificant(pred, true, n_targets, alpha)
        err = np.degrees(angular_error(pred, true, n_targets))
    return {
        "n_predicted": int(len(made)),
        "accuracy": float(correct.mean()),
        "mean_ang_err_deg": float(err.mean()),
        "trials_to_significance_predicted": int(last),
        "never_significant": bool(last == len(made)),
    }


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

        base["pretrained_on_the_day"] = rec.pretraining_session is not None
        recorded = recorded_performance(sess.frames, rec.n_targets, cfg["eval"]["alpha"])
        if recorded["n_predicted"]:
            rows.append({**base, "mode": "recorded", **recorded})

        old = by_name.get(rec.pretraining_session or "")
        if old is not None and role_of(ctx.manifest, old.key) not in allowed:
            old = None
        pre_x, pre_y, reuse_info = None, None, {}
        if old is not None:
            old_sess = ctx.session(old.key)
            z, xw = ctx.crop
            moving, fixed = old_sess.vascular_map[:z, :xw], sess.vascular_map[:z, :xw]
            # The paper registers the old session's vessel image to the new one
            # automatically (intensity-based, rigid) and corrects by hand when that
            # fails. The corrections are not in the release; this is the automatic part.
            proposed = register_classical(moving, fixed, rc["max_shift_px"], rc["max_rot_deg"])
            reg = checked(moving, fixed, proposed)
            pre_x, pre_y = old_sess.windows(
                **ctx.window_kwargs, crop=ctx.crop,
                params=reg["params"] if any(reg["params"]) else None)
            reuse_info = {"reused_session": old.key, "reg_ncc_before": reg["ncc_before"],
                          "reg_ncc_after": reg["ncc_after"]}

        logged = np.array([t["online_pred"] or 0 for t in trials], dtype=int)
        if logged.any() and (old is not None or rec.pretraining_session is None):
            first = int(np.flatnonzero(logged)[0])
            as_run = simulate_online(
                x, y, rec.n_targets, success, pre_x, pre_y,
                min_train=0 if old is not None else max(int(success[:first].sum()) - 1, 1),
                add_all_trials=False, retrain=rec.retraining,
                variance_to_keep=bc["variance_to_keep"], classwise=bc["classwise"],
                alpha=cfg["eval"]["alpha"])
            both = (as_run["pred"] != 0) & (logged != 0)
            rows.append({
                **base, **reuse_info, "mode": "as_run",
                **{k: v for k, v in as_run.items() if k != "pred"},
                "n_shared": int(both.sum()),
                "agreement_with_recorded": float((as_run["pred"][both] == logged[both]).mean()),
                "accuracy_shared": float((as_run["pred"][both] == y[both]).mean()),
                "accuracy_recorded_shared": float((logged[both] == y[both]).mean()),
            })

        out = simulate_online(x, y, rec.n_targets, success, **kwargs)
        rows.append({**base, "mode": "scratch", **{k: v for k, v in out.items() if k != "pred"}})
        if old is not None:
            out = simulate_online(x, y, rec.n_targets, success, pre_x, pre_y, **kwargs)
            rows.append({**base, **reuse_info, "mode": "reuse",
                         **{k: v for k, v in out.items() if k != "pred"}})
    return pd.DataFrame(rows)


def agreement_table(results: pd.DataFrame) -> pd.DataFrame:
    """Per session: our decoder under the day's conditions next to the logged predictions."""
    rows = results[results["mode"] == "as_run"]
    cols = ["session", "role", "group", "n_shared", "agreement_with_recorded",
            "accuracy_shared", "accuracy_recorded_shared"]
    table = rows[cols].copy()
    table["accuracy_diff_points"] = 100 * (
        table["accuracy_shared"] - table["accuracy_recorded_shared"])
    return table


def reproduction_table(results: pd.DataFrame) -> pd.DataFrame:
    """Paper numbers next to this repository's, for two-target saccade sessions.

    `ours` is our decoder replayed offline. `recorded` is the authors' closed-loop
    output for the sessions that match the paper's row: sessions run with
    pretraining for "reuse", sessions run without it for "scratch". Both cover
    only the sessions the run was allowed to open, so `n_sessions_*` can be
    smaller than the paper's count.
    """
    two = results[results["group"].str.contains("-saccade-2-")]

    def summarise(frame: pd.DataFrame, suffix: str) -> pd.DataFrame:
        return (frame.groupby(["monkey", "mode"])
                .agg(**{f"accuracy_{suffix}": ("accuracy", "mean"),
                        f"trials_to_significance_{suffix}":
                            ("trials_to_significance_predicted", "mean"),
                        f"n_sessions_{suffix}": ("session", "nunique")})
                .reset_index())

    ours = summarise(two[two["mode"].isin(["scratch", "reuse"])], "ours")
    rec = two[two["mode"] == "recorded"].copy()
    rec["mode"] = np.where(rec["pretrained_on_the_day"], "reuse", "scratch")
    recorded = summarise(rec, "recorded")

    table = PUBLISHED.rename(columns={"accuracy": "accuracy_paper",
                                      "trials_to_significance": "trials_to_significance_paper"})
    table = table.merge(ours, on=["monkey", "mode"], how="left")
    table = table.merge(recorded, on=["monkey", "mode"], how="left")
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
    cols = ["session", "role", "mode", "n_predicted", "accuracy",
            "trials_to_significance_predicted"]
    print(results[cols].round(3).to_string(index=False))
    agreement = agreement_table(results)
    agreement.to_csv(out / "reproduction_agreement.csv", index=False)
    print(f"\n{agreement.round(3).to_string(index=False)}\n")
    if cfg["data"]["dataset"] == "bmi2023":  # the paper comparison means nothing elsewhere
        table = reproduction_table(results)
        table.to_csv(out / "reproduction_table.csv", index=False)
        print(f"\n{table.round(3).to_string(index=False)}\n")
        print(f"wrote {out / 'reproduction_table.csv'}")
    print(f"wrote {out / 'reproduction_sessions.csv'}")

if __name__ == "__main__":
    main()
