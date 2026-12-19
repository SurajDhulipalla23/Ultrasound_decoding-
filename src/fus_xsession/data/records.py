"""Session metadata, read from the project record that ships with each Caltech release."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class SessionRecord:
    dataset: str  # "bmi2023", "lip2025" or "synthetic"
    session: int
    run: int
    monkey: str
    date: str  # ISO yyyy-mm-dd
    slot: str  # imaging plane, e.g. "cor_9"
    task: str  # "saccade" or "reach"
    n_targets: int
    n_trials: int
    pretraining_session: str | None = None  # session the published study reused, e.g. "S2R1"
    retraining: bool = True  # False: the closed-loop decoder was not updated during the session
    project: str | None = None  # lip2025 only: "8-DIR" or "RT BMI"

    @property
    def key(self) -> str:
        return f"{self.dataset}/S{self.session}R{self.run}"

    @property
    def group(self) -> str:
        """Sessions the published code treats as combinable: same animal, task, targets, plane."""
        return f"{self.monkey}-{self.task}-{self.n_targets}-{self.slot}"

    @property
    def sort_key(self) -> tuple[str, int, int]:
        return (self.date, self.session, self.run)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> SessionRecord:
        return cls(**d)


def _iso_date(text: str) -> str:
    for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date {text!r}")


def load_project_record(path: str | Path, dataset: str) -> list[SessionRecord]:
    """Parse `project_record.json` (2023) or `ProjectRecord_paper.json` (2025)."""
    with open(path) as f:
        rows = json.load(f)
    records = []
    for row in rows:
        pre = row.get("pretraining_sessionrun")
        records.append(
            SessionRecord(
                dataset=dataset,
                session=int(row["Session"]),
                run=int(row["Run"]),
                monkey=str(row["Monkey"]),
                date=_iso_date(row["Date"]),
                slot=str(row["Slot"]),
                task=str(row["Task"]),
                n_targets=int(row["nTargets"]),
                n_trials=int(row["nTrials"]),
                pretraining_session=None if pre in (None, "N/A") else str(pre),
                retraining=bool(row.get("retraining", 1)),
                project=row.get("Project"),
            )
        )
    return sorted(records, key=lambda r: r.sort_key)
