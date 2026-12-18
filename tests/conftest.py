from __future__ import annotations

from pathlib import Path

import pytest

from fus_xsession.config import load_config
from fus_xsession.data import synthetic
from fus_xsession.data.splits import save_manifest, split_sessions

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    """Ten small synthetic sessions (two animals) and their split manifest."""
    root = tmp_path_factory.mktemp("synthetic")
    records = synthetic.make_dataset(root / "data", n_trials=50, seed=1)
    manifest_path = root / "splits.json"
    save_manifest(split_sessions(records, "by_group"), manifest_path)
    return {"root": root, "records": records, "manifest": manifest_path}


@pytest.fixture()
def cfg(synthetic_data, tmp_path):
    """The smoke config, pointed at the synthetic fixture and shrunk further."""
    cfg = load_config(REPO / "configs" / "smoke.yaml")
    cfg["paths"] = {
        "raw": str(tmp_path / "raw"),
        "processed": str(synthetic_data["root"] / "data"),
        "manifest": str(synthetic_data["manifest"]),
        "runs": str(tmp_path / "runs"),
        "results": str(tmp_path / "results"),
    }
    cfg["pretrain"].update(steps=4, batch_size=4, warmup_steps=1, log_every=2)
    cfg["regnet"].update(steps=4, batch_size=4)
    cfg["head"].update(epochs=2, calib_steps=2)
    cfg["supervised"].update(epochs=1)
    cfg["eval"].update(seeds=[0], n_boot=50, n_perm=50)
    cfg["calibration"].update(ks=[0, 5, 10], pool_size=10, min_test=10)
    return cfg
