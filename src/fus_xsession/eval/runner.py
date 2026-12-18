"""Calibration sweeps: every condition, on validation or held-out sessions.

For each target session the first trials form the calibration pool and the rest
are test trials. A condition is scored on the same test trials for every
calibration size k.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..baseline.pca_lda import DirectionDecoder
from ..baseline.registration import checked, load_manual_transforms, register_classical
from ..config import config_hash
from ..data.preprocess import normalise_map
from ..data.records import SessionRecord
from ..data.splits import calibration_subset, calibration_test_split, source_sessions
from ..data.store import Session
from ..data.transforms import IDENTITY
from ..experiment import Context
from ..models.mae import load_encoder
from ..models.regnet import load_regnet
from ..utils import git_commit, seed_everything
from . import deep
from .guard import require_frozen
from .metrics import chance_level, summarise
from .significance import (
    angular_error_pvalue,
    binomial_pvalue,
    permutation_pvalue,
    trials_to_significance,
)

# The comparison table from the spec, plus one control (reuse with no alignment at all).
CONDITIONS: dict[str, dict] = {
    "scratch_linear": {
        "label": "From scratch (published)", "model": "linear", "reuse": False,
        "registration": "none",
    },
    "reuse_linear_unaligned": {
        "label": "Reuse, no alignment (control)", "model": "linear", "reuse": True,
        "registration": "none",
    },
    "reuse_linear_classical": {
        "label": "Hand-aligned reuse (published)", "model": "linear", "reuse": True,
        "registration": "classical",
    },
    "reuse_linear_learned": {
        "label": "Auto-aligned linear", "model": "linear", "reuse": True,
        "registration": "learned",
    },
    "deep_supervised": {
        "label": "Deep, no pretraining", "model": "deep", "reuse": True,
        "registration": "learned", "encoder": "supervised",
    },
    "deep_pretrained": {
        "label": "Deep, pretrained", "model": "deep", "reuse": True,
        "registration": "learned", "encoder": "pretrained",
    },
    "deep_pretrained_token": {
        "label": "Deep, pretrained, session token", "model": "deep", "reuse": True,
        "registration": "token", "encoder": "pretrained_token",
    },
    "cross_animal": {
        "label": "Cross-animal", "model": "deep", "reuse": True,
        "registration": "learned", "encoder": "source", "other_monkey": True,
    },
}


class _LinearDecoder:
    def __init__(self, n_targets: int, bc: dict, sources: list):
        self.n_targets, self.bc = n_targets, bc
        self.xs = [x for x, _, _ in sources]
        self.ys = [y for _, y, _ in sources]

    def featurise(self, x: np.ndarray, sess: Session):
        return x

    def calibrate_predict(self, xc, yc, xt, seed: int) -> np.ndarray:
        x = np.concatenate([*self.xs, xc])
        y = np.concatenate([*self.ys, yc])
        model = DirectionDecoder(self.n_targets, self.bc["variance_to_keep"], self.bc["classwise"])
        return model.fit(x, y).predict(xt)


class _DeepDecoder:
    def __init__(self, encoder, use_map: bool, n_targets: int, cfg: dict, sources: list,
                 crop, seed: int, device: str):
        self.encoder, self.use_map, self.crop = encoder, use_map, crop
        self.hc, self.device = cfg["head"], device
        tokens = [self.featurise(x, sess) for x, _, sess in sources]
        self.src_tokens = torch.cat(tokens) if tokens else torch.zeros(0, 1, encoder.dim)
        self.src_y = np.concatenate([y for _, y, _ in sources]) if sources else np.zeros(0, int)
        self.head = deep.train_head(self.src_tokens, self.src_y, n_targets, self.hc, seed, device)

    def featurise(self, x: np.ndarray, sess: Session) -> torch.Tensor:
        vmap = None
        if self.use_map:
            vmap = normalise_map(sess.vascular_map[: self.crop[0], : self.crop[1]])
        return deep.encode(self.encoder, x, vmap, self.device)

    def calibrate_predict(self, tc, yc, tt, seed: int) -> np.ndarray:
        head = deep.calibrate_head(self.head, self.src_tokens, self.src_y, tc, yc, self.hc, seed,
                                   self.device)
        return deep.predict(head, tt, self.device)


class Runner:
    def __init__(self, cfg: dict, split: str, variant: str = "", encoder_path: str | None = None):
        if split not in ("val", "heldout"):
            raise ValueError("split must be 'val' or 'heldout'")
        if split == "heldout":
            require_frozen(cfg, "evaluation on held-out sessions")
        self.cfg, self.split, self.variant = cfg, split, variant
        self.encoder_path = encoder_path
        self.ctx = Context(cfg)
        self._reg: dict = {}
        self._sets: dict = {}
        self._models: dict = {}
        self._decoders: dict = {}
        self._manual: dict | None = None

    # -- alignment ---------------------------------------------------------------------

    def reference(self, rec: SessionRecord, monkey: str) -> Session:
        """The image everything is aligned to: the animal's earliest training session,
        from the same imaging plane when there is one."""
        train = [r for r in self.ctx.records("train") if r.monkey == monkey]
        same_plane = [r for r in train if r.slot == rec.slot] if monkey == rec.monkey else []
        if not train:
            raise ValueError(f"no training session for monkey {monkey}")
        return self.ctx.session((same_plane or train)[0].key)

    def register(self, method: str, sess: Session, ref: Session) -> dict:
        key = (method, sess.key, ref.key)
        if key in self._reg:
            return self._reg[key]
        z, x = self.ctx.crop
        moving, fixed = sess.vascular_map[:z, :x], ref.vascular_map[:z, :x]
        rc = self.cfg["registration"]
        source = method
        if sess.key == ref.key or method in ("none", "token"):
            params = IDENTITY
        elif method == "classical":
            if self._manual is None:
                self._manual = (load_manual_transforms(rc["manual_file"])
                                if rc.get("manual_file") else {})
            if sess.key in self._manual:
                params, source = self._manual[sess.key], "manual"
            else:
                params = register_classical(moving, fixed, rc["max_shift_px"], rc["max_rot_deg"])
        elif method == "learned":
            net = self._load("regnet", self.cfg["eval"]["regnet"])
            pair = [torch.from_numpy(normalise_map(i))[None].to(self.ctx.device)
                    for i in (moving, fixed)]
            params = net.register(*pair, n_iter=rc["n_iter"])[0].cpu().numpy()
        else:
            raise ValueError(f"unknown registration method {method!r}")
        info = {**checked(moving, fixed, params), "method": source, "reference": ref.key}
        self._reg[key] = info
        return info

    def trialset(self, sess: Session, method: str, ref: Session):
        """Aligned decoder inputs, labels and the session, cached per alignment."""
        key = (method, sess.key, ref.key)
        if key not in self._sets:
            params = self.register(method, sess, ref)["params"]
            x, y = sess.windows(**self.ctx.window_kwargs, params=params if any(params) else None,
                                crop=self.ctx.crop)
            self._sets[key] = (x, y, sess)
        return self._sets[key]

    # -- models ------------------------------------------------------------------------

    def _load(self, kind: str, path: str):
        if (kind, path) not in self._models:
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"{kind} checkpoint {path} not found; run pretraining first")
            if kind == "regnet":
                model = load_regnet(path, self.ctx.device)
            else:
                model, _ = load_encoder(path, self.ctx.device)
                if model.img_size != tuple(self.ctx.crop):
                    raise ValueError(f"encoder {path} was trained at {model.img_size}, "
                                     f"this experiment uses {self.ctx.crop}")
                model.eval()
            self._models[(kind, path)] = model
        return self._models[(kind, path)]

    def _decoder(self, name: str, cond: dict, rec: SessionRecord, sources: list, ref: Session,
                 seed: int):
        key = (name, tuple(s.key for _, _, s in sources), ref.key, seed)
        if cond["model"] == "linear":
            return _LinearDecoder(rec.n_targets, self.cfg["baseline"], sources)
        if key in self._decoders:
            return self._decoders[key]
        if cond["encoder"] == "supervised":
            if not sources:
                raise ValueError("the supervised encoder needs source sessions")
            encoder = deep.train_supervised_encoder(
                np.concatenate([x for x, _, _ in sources]),
                np.concatenate([y for _, y, _ in sources]),
                rec.n_targets, self.cfg, seed, self.ctx.device,
            )
        else:
            which = cond["encoder"]
            if which == "source":
                which = f"source_{sources[0][2].record.monkey}"
            path = self.encoder_path or self.cfg["eval"]["encoders"][which]
            encoder = self._load("encoder", path)
        decoder = _DeepDecoder(encoder, cond["registration"] == "token", rec.n_targets, self.cfg,
                               sources, self.ctx.crop, seed, self.ctx.device)
        self._decoders = {key: decoder}  # keep only the latest; token caches are large
        return decoder

    # -- the sweep ---------------------------------------------------------------------

    def run(self, name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Returns per-k metric rows, trials-to-significance rows and per-trial predictions."""
        cond = CONDITIONS[name]
        cfg, ev, cal_cfg = self.cfg, self.cfg["eval"], self.cfg["calibration"]
        other = cond.get("other_monkey", False)
        # "Train on every session from one monkey" applies to the final test only; while
        # choosing settings, the other animal's later sessions stay untouched too.
        roles = ("train", "val", "heldout") if other and self.split == "heldout" else ("train",)
        meta = {"dataset": cfg["data"]["dataset"], "split": self.split, "condition": name,
                "label": cond["label"], "variant": self.variant, "git_commit": git_commit(),
                "config_hash": config_hash(cfg)}
        seeds = ev["seeds"] if cond["model"] == "deep" else ev["seeds"][:1]

        rows, trial_rows = [], []
        pooled: dict = defaultdict(list)
        for rec in self.ctx.records(self.split):
            if rec.n_targets not in (2, 8):
                continue
            sess = self.ctx.session(rec.key)
            sources = []
            if cond["reuse"]:
                sources = source_sessions(self.ctx.manifest, rec,
                                          tuple(cfg["split"]["source_match"]), roles, other)
                if not sources:
                    print(f"{name}: {rec.key} has no source sessions, skipped")
                    continue
            ref = self.reference(rec, sources[0].monkey if other else rec.monkey)
            xt, yt, _ = self.trialset(sess, cond["registration"], ref)
            pool, test = calibration_test_split(len(yt), cal_cfg["pool_size"], cal_cfg["min_test"])
            if len(test) == 0:
                print(f"{name}: {rec.key} has too few trials, skipped")
                continue
            src_sets = [self.trialset(self.ctx.session(s.key), cond["registration"], ref)
                        for s in sources]
            reg = self.register(cond["registration"], sess, ref)
            info = {**meta, "monkey": rec.monkey, "group": rec.group, "session": rec.key,
                    "n_targets": rec.n_targets, "n_source_sessions": len(sources),
                    "n_source_trials": int(sum(len(y) for _, y, _ in src_sets)),
                    "reg_method": reg["method"], "reg_ncc_before": reg["ncc_before"],
                    "reg_ncc_after": reg["ncc_after"], "reg_accepted": reg["accepted"]}

            for seed in seeds:
                seed_everything(seed)
                decoder = self._decoder(name, cond, rec, src_sets, ref, seed)
                feats = decoder.featurise(xt, sess)
                for k in cal_cfg["ks"]:
                    cal = calibration_subset(pool, k)
                    if cal is None or (k == 0 and not cond["reuse"]):
                        continue
                    pred = decoder.calibrate_predict(feats[cal], yt[cal], feats[test], seed)
                    true = yt[test]
                    rows.append({**info, "seed": seed, "k": k,
                                 **self._score(pred, true, rec.n_targets, seed)})
                    pooled[(rec.monkey, rec.group, rec.n_targets, seed, k)].append((pred, true))
                    trial_rows += [
                        {**meta, "session": rec.key, "seed": seed, "k": k, "trial": int(t),
                         "true": int(a), "pred": int(p)}
                        for t, a, p in zip(test, true, pred, strict=True)
                    ]

        for (monkey, group, n_targets, seed, k), parts in pooled.items():
            pred = np.concatenate([p for p, _ in parts])
            true = np.concatenate([t for _, t in parts])
            rows.append({**meta, "monkey": monkey, "group": group, "session": "pooled",
                         "n_targets": n_targets, "seed": seed, "k": k,
                         **self._score(pred, true, n_targets, seed)})
        self._sets.clear()
        self._decoders.clear()

        results = pd.DataFrame(rows)
        tts_rows = []
        if len(results):
            keys = ["monkey", "group", "session", "seed"]
            for values, part in results.groupby(keys):
                tts_rows.append({**meta, **dict(zip(keys, values, strict=True)),
                                 "trials_to_significance": trials_to_significance(
                                     part["k"], part["p_primary"], ev["alpha"]),
                                 "zero_shot_accuracy": part.loc[part["k"] == 0, "accuracy"].mean()})
        return results, pd.DataFrame(tts_rows), pd.DataFrame(trial_rows)

    def _score(self, pred: np.ndarray, true: np.ndarray, n_targets: int, seed: int) -> dict:
        ev = self.cfg["eval"]
        out = summarise(pred, true, n_targets, ev["n_boot"], seed)
        out["p_binomial"] = binomial_pvalue(out["n_correct"], out["n_test"],
                                            chance_level(n_targets))
        out["p_perm"] = permutation_pvalue(pred, true, ev["n_perm"], seed)
        out["p_ang"] = (angular_error_pvalue(pred, true, n_targets, ev["n_perm"], seed)
                        if n_targets == 8 else float("nan"))
        # The original study's test for each task: binomial for two targets, angular
        # error against random directions for eight.
        out["p_primary"] = out["p_binomial"] if n_targets == 2 else out["p_ang"]
        return out


def save(results: pd.DataFrame, tts: pd.DataFrame, trials: pd.DataFrame, cfg: dict, split: str,
         name: str, variant: str = "") -> Path:
    """Metrics go to `results/` (committed); per-trial predictions stay under `runs/`."""
    stem = f"{split}_{name}" + (f"_{variant}" if variant else "")
    results_dir = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / f"calibration_{stem}.csv", index=False)
    tts.to_csv(results_dir / f"tts_{stem}.csv", index=False)
    trial_dir = Path(cfg["paths"]["runs"]) / "eval" / cfg["name"]
    trial_dir.mkdir(parents=True, exist_ok=True)
    trials.to_csv(trial_dir / f"trials_{stem}.csv", index=False)
    return results_dir / f"calibration_{stem}.csv"
