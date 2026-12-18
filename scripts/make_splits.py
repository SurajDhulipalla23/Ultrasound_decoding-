"""Write the session split manifests from a project record.

    python scripts/make_splits.py --record "data/raw/bmi2023/fUS BMI Data/project_record.json"

Two manifests are written. `by_group` holds out the latest sessions inside each
group of combinable sessions (same animal, task, targets, imaging plane).
`by_monkey` is the split as first written in the spec: the last 3 sessions per
animal, whatever their task. See PREREGISTRATION.md for why both exist.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fus_xsession.data.records import load_project_record
from fus_xsession.data.splits import overlapping_sessions, save_manifest, split_sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--record", required=True, help="project_record.json of the 2023 release")
    parser.add_argument("--lip-record", help="ProjectRecord_paper.json of the 2025 release")
    parser.add_argument("--out", default="splits")
    args = parser.parse_args()

    records = load_project_record(args.record, "bmi2023")
    lip = load_project_record(args.lip_record, "lip2025") if args.lip_record else []
    for policy in ("by_group", "by_monkey"):
        manifest = split_sessions(records, policy)
        if lip:
            # Recorded for the reader; pretraining recomputes this from the manifest it uses.
            manifest["lip2025_excluded_from_pretraining"] = sorted(
                overlapping_sessions(lip, manifest))
        path = Path(args.out) / f"bmi2023_{policy}.json"
        save_manifest(manifest, path)
        print(f"\n{path}")
        for unit, parts in manifest["units"].items():
            short = {role: [k.split("/")[1] for k in keys] for role, keys in parts.items()}
            print(f"  {unit:22s} train {short['train']}  val {short['val']}  "
                  f"held-out {short['heldout']}")
        if lip:
            print(f"  2025 sessions excluded from pretraining: "
                  f"{len(manifest['lip2025_excluded_from_pretraining'])}")


if __name__ == "__main__":
    main()
