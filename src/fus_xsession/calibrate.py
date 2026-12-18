"""Run the calibration sweep for one condition, or for all of them.

    python -m fus_xsession.calibrate --config configs/eval.yaml --condition all --split val
    python -m fus_xsession.calibrate --config configs/eval.yaml --condition deep_pretrained \
        --split val --variant noaug --encoder runs/pretrain/pretrain_noaug/encoder.pt

`--split heldout` is refused until PREREGISTRATION.md is frozen.
"""

from __future__ import annotations

import argparse

from .config import load_config
from .eval.runner import CONDITIONS, Runner, save
from .utils import seed_everything, start_run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--condition", required=True, choices=[*CONDITIONS, "all"])
    parser.add_argument("--split", default="val", choices=["val", "heldout"])
    parser.add_argument("--variant", default="", help="tag for ablations, added to file names")
    parser.add_argument("--encoder", help="encoder checkpoint to use instead of the configured one")
    parser.add_argument("--name", help="run name; defaults to the config file name")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if args.name:
        cfg["name"] = args.name
    seed_everything(cfg["seed"])
    names = list(CONDITIONS) if args.condition == "all" else [args.condition]
    start_run(cfg, "eval", cfg["seed"], {"split": args.split, "conditions": names,
                                         "variant": args.variant})
    runner = Runner(cfg, args.split, args.variant, args.encoder)
    for name in names:
        results, tts, trials = runner.run(name)
        if results.empty:
            print(f"{name}: nothing to evaluate")
            continue
        path = save(results, tts, trials, cfg, args.split, name, args.variant)
        pooled = results[results["session"] == "pooled"]
        summary = pooled.groupby(["monkey", "group", "k"])["accuracy"].mean().unstack("k")
        print(f"\n{name} ({args.split}) -> {path}\n{summary.round(3).to_string()}\n")


if __name__ == "__main__":
    main()
