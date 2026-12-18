"""Write a small synthetic dataset and its split manifest, for tests and `make smoke`."""

from __future__ import annotations

import argparse
from pathlib import Path

from fus_xsession.data import synthetic
from fus_xsession.data.splits import save_manifest, split_sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/smoke/data")
    parser.add_argument("--manifest", default="runs/smoke/splits.json")
    parser.add_argument("--sessions-per-group", type=int, default=5)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    records = synthetic.make_dataset(args.out, sessions_per_group=args.sessions_per_group,
                                     n_trials=args.trials, seed=args.seed)
    synthetic.write_project_record(records, Path(args.out) / "synthetic" / "project_record.json")
    save_manifest(split_sessions(records, "by_group"), args.manifest)
    print(f"wrote {len(records)} synthetic sessions to {args.out} and {args.manifest}")


if __name__ == "__main__":
    main()
