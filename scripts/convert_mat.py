"""Convert downloaded MATLAB files to the common array format.

    python scripts/convert_mat.py --inspect path/to/rt_fUS_data_S3_R1.mat
    python scripts/convert_mat.py --dataset bmi2023
    python scripts/convert_mat.py --dataset lip2025      # unlabelled frames only

Writes `<out>/<dataset>/conversion_report.json`, which records image size, frame
rate and trial counts per session next to the counts in the project record, and
for the 2023 release a table of the same numbers in `results/session_summary.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from fus_xsession.data.convert import convert_bmi_session, convert_continuous, inspect_mat
from fus_xsession.data.records import load_project_record
from fus_xsession.data.store import session_dir

LAYOUT = {
    "bmi2023": {"record": "project_record.json", "pattern": "rt_fUS_data_S{s}_R{r}.mat"},
    "lip2025": {"record": "ProjectRecord_paper.json",
                "pattern": "dopplerContinuous_S{s}_R{r}+normcorre.mat"},
}


def find_one(root: Path, name: str) -> Path | None:
    hits = sorted(root.rglob(name))
    return hits[0] if hits else None


def write_summary(report: dict, path: Path) -> None:
    """Counts only, no image data: safe to commit."""
    rows = []
    for key, v in report.items():
        online = v["online_minus_anchor_frames"]
        rows.append({
            "session": key, "monkey": v["monkey"], "group": v["group"],
            "image_z": v["shape"][0], "image_x": v["shape"][1], "n_frames": v["n_frames"],
            "frame_rate_hz": v["frame_rate"], "n_trials_record": v["n_trials_record"],
            "n_memory_periods": v["n_memory_periods"], "n_completed": v["n_completed"],
            "n_rewarded": v["n_success"], "n_online_predictions": online["n"],
            "online_minus_anchor_min": online["min"], "online_minus_anchor_max": online["max"],
        })
    rows.sort(key=lambda r: int(r["session"].split("/S")[1].split("R")[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"summary: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inspect", metavar="FILE", help="print a file's variables and exit")
    parser.add_argument("--dataset", choices=list(LAYOUT))
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--sessions", nargs="*", help="only these, e.g. S3R1 S4R1")
    parser.add_argument("--dop-var", help="lip2025: name of the image-stack variable")
    parser.add_argument("--force", action="store_true", help="reconvert sessions already done")
    parser.add_argument("--summary", default="results/session_summary.csv")
    args = parser.parse_args()

    if args.inspect:
        for name, desc in inspect_mat(args.inspect).items():
            print(f"{name:22s} {desc}")
        return
    if not args.dataset:
        parser.error("give --dataset or --inspect")

    raw = Path(args.raw) / args.dataset
    layout = LAYOUT[args.dataset]
    record_path = find_one(raw, layout["record"])
    if record_path is None:
        parser.error(f"{layout['record']} not found under {raw}; run download_data.py first")
    records = load_project_record(record_path, args.dataset)
    if args.sessions:
        records = [r for r in records if f"S{r.session}R{r.run}" in args.sessions]

    report_path = Path(args.out) / args.dataset / "conversion_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for rec in records:
        if (session_dir(args.out, rec) / "meta.json").exists() and not args.force:
            print(f"{rec.key}: already converted")
            continue
        mat = find_one(raw, layout["pattern"].format(s=rec.session, r=rec.run))
        if mat is None:
            print(f"{rec.key}: file not found, skipped")
            continue
        if args.dataset == "bmi2023":
            row = convert_bmi_session(mat, rec, args.out)
            print(f"{rec.key}: {row['n_frames']} frames {row['shape']}, "
                  f"{row['n_completed']} completed trials (record says {row['n_trials_record']})")
        else:
            row = convert_continuous(mat, rec, args.out, args.dop_var)
            print(f"{rec.key}: {row['n_frames']} frames {row['shape']} "
                  f"from `{row['dop_variable']}`")
        report[rec.key] = row
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
    print(f"report: {report_path}")
    if args.dataset == "bmi2023" and report:
        write_summary(report, Path(args.summary))


if __name__ == "__main__":
    main()
