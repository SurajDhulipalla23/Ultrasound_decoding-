"""End-to-end checks on synthetic sessions: every stage runs and respects the splits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from fus_xsession import figures, pretrain
from fus_xsession.analysis import onset
from fus_xsession.baseline import reproduce
from fus_xsession.config import load_config
from fus_xsession.data.splits import load_manifest
from fus_xsession.eval import guard
from fus_xsession.eval.runner import CONDITIONS, Runner, save
from fus_xsession.experiment import Context

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def trained(cfg):
    """Tiny registration network and encoders, with the config pointing at them."""
    cfg["name"] = "t"
    cfg["eval"]["regnet"] = pretrain.train_regnet(cfg)["run_dir"] + "/regnet.pt"
    encoders = {}
    for key, name, token, monkeys in [("pretrained", "enc", False, ["L", "P"]),
                                      ("pretrained_token", "tok", True, ["L", "P"]),
                                      ("source_L", "encL", False, ["L"]),
                                      ("source_P", "encP", False, ["P"])]:
        cfg["name"], cfg["model"]["session_token"] = name, token
        cfg["pretrain"]["monkeys"] = monkeys
        encoders[key] = pretrain.train_mae(cfg)["run_dir"] + "/encoder.pt"
    cfg["name"], cfg["model"]["session_token"] = "t", False
    cfg["pretrain"]["monkeys"] = ["L", "P"]
    cfg["eval"]["encoders"] = encoders
    return cfg


def test_configs_load_and_inherit_defaults():
    for path in sorted((REPO / "configs").glob("*.yaml")):
        cfg = load_config(path)
        assert cfg["name"] == path.stem and cfg["calibration"]["ks"][0] == 0
    assert load_config(REPO / "configs" / "pretrain_token.yaml")["model"]["session_token"]
    over = load_config(REPO / "configs" / "eval.yaml", ["data.n_frames=5", "eval.seeds=[7]"])
    assert over["data"]["n_frames"] == 5 and over["eval"]["seeds"] == [7]


def test_pretraining_reads_training_sessions_only(cfg):
    ctx = Context(cfg)
    manifest = load_manifest(cfg["paths"]["manifest"])
    used = {s.key for s in pretrain.training_sessions(ctx)}
    assert used and all(manifest["sessions"][k]["role"] == "train" for k in used)
    cfg["pretrain"]["monkeys"] = ["L"]
    assert all(s.record.monkey == "L" for s in pretrain.training_sessions(Context(cfg)))


def test_runs_log_seed_config_and_commit(trained):
    run_file = Path(trained["paths"]["runs"]) / "pretrain" / "enc" / "run_seed0.json"
    record = json.loads(run_file.read_text())
    assert record["seed"] == 0 and "git_commit" in record and "pretrain" in record["config"]
    assert all(k.startswith("synthetic/") for k in record["sessions"])
    assert (run_file.parent / "reconstructions.png").exists()


def test_every_condition_runs_on_validation_sessions(trained):
    runner = Runner(trained, "val")
    for name, cond in CONDITIONS.items():
        results, tts, trials = runner.run(name)
        assert not results.empty, name
        assert set(results["monkey"]) == {"L", "P"}
        assert set(results["session"]) - {"pooled"} == {"synthetic/S3R1", "synthetic/S8R1"}
        expected_ks = {0, 5, 10} if cond["reuse"] else {5, 10}
        assert set(results["k"]) == expected_ks, name
        assert results["accuracy"].between(0, 1).all()
        assert (results["acc_ci_lo"] <= results["accuracy"]).all()
        # Test trials come after the calibration pool, for every k.
        assert trials.groupby("session")["trial"].min().min() >= 10
        assert len(tts) == results.groupby(["monkey", "session", "seed"]).ngroups
        save(results, tts, trials, trained, "val", name)
    cross = pd.read_csv(Path(trained["paths"]["results"]) / "calibration_val_cross_animal.csv")
    assert (cross["n_source_sessions"].dropna() > 0).all()

    paths = figures.make_all(trained["paths"]["results"])
    names = {p.name for p in paths}
    assert {"headline_monkeyL.png", "headline_monkeyP.png", "conditions_monkeyL.png",
            "summary.md"} <= names


def test_alignment_matters_for_the_linear_decoder(cfg):
    """With clear synthetic signal, reusing an unaligned session should not beat an aligned one."""
    runner = Runner(cfg, "val")
    unaligned = runner.run("reuse_linear_unaligned")[0]
    aligned = runner.run("reuse_linear_classical")[0]

    def zero_shot(df):
        return df[(df["session"] != "pooled") & (df["k"] == 0)]

    assert zero_shot(aligned)["reg_ncc_after"].mean() > zero_shot(unaligned)["reg_ncc_after"].mean()
    assert zero_shot(aligned)["accuracy"].mean() >= zero_shot(unaligned)["accuracy"].mean() - 0.05
    assert zero_shot(aligned)["accuracy"].mean() > 0.6


def test_reproduction_replays_scratch_and_reuse(cfg):
    results = reproduce.run(cfg)
    assert set(results["role"]) == {"train", "val"}
    assert set(results["mode"]) == {"recorded", "as_run", "scratch", "reuse"}
    agreement = reproduce.agreement_table(results)
    assert agreement["agreement_with_recorded"].between(0, 1).all() and len(agreement) > 0
    reuse = results[results["mode"] == "reuse"]
    assert (reuse["n_predicted"] == reuse["n_trials"]).all()  # predicts from the first trial
    # The synthetic closed-loop decoder is right well above chance by construction.
    recorded = results[results["mode"] == "recorded"]
    assert (recorded["accuracy"] > 0.5).all() and (recorded["accuracy"] < 1).any()
    table = reproduce.reproduction_table(results)
    assert len(table) == 4 and table["accuracy_ours"].notna().all()
    assert table["accuracy_recorded"].notna().any()


def test_onset_curve_rises_after_the_memory_period_starts(cfg):
    ctx = Context(cfg)
    df = onset.timecourse(ctx.session("synthetic/S1R1"), ctx.window_kwargs, ctx.crop,
                          offsets=[-2, 8])
    assert list(df["offset_frames"]) == [-2, 8]
    assert df["accuracy"].iloc[1] > df["accuracy"].iloc[0] + 0.15


def test_heldout_sessions_are_locked_until_the_preregistration_is_frozen(cfg, tmp_path):
    draft, frozen = tmp_path / "draft.md", tmp_path / "frozen.md"
    draft.write_text("# Preregistration\n\nStatus: DRAFT\n")
    frozen.write_text("# Preregistration\n\nStatus: FROZEN\n")
    assert guard.prereg_status(draft) == "DRAFT" and guard.prereg_status(frozen) == "FROZEN"
    assert guard.prereg_status(tmp_path / "missing.md") == "MISSING"

    cfg["data"]["dataset"] = "bmi2023"
    with pytest.raises(guard.HeldOutLocked):
        guard.require_frozen(cfg, "test", draft)
    guard.require_frozen(cfg, "test", frozen)
    assert "test" in (Path(cfg["paths"]["results"]) / "heldout_access.log").read_text()
    cfg["data"]["dataset"] = "synthetic"
    guard.require_frozen(cfg, "test", draft)  # synthetic data is exempt


def test_the_repository_preregistration_is_not_frozen_by_accident():
    assert guard.prereg_status() in {"DRAFT", "FROZEN"}
    real = load_config(REPO / "configs" / "eval.yaml")
    if guard.prereg_status() == "DRAFT":
        with pytest.raises(guard.HeldOutLocked):
            Runner(real, "heldout")
