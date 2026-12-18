"""Held-out sessions stay locked until the preregistration is frozen.

`PREREGISTRATION.md` carries a line `Status: DRAFT` or `Status: FROZEN`. Any
command that would read a held-out session checks it first and logs the access.
Synthetic data is exempt.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from ..utils import REPO_ROOT, git_commit

PREREG = REPO_ROOT / "PREREGISTRATION.md"


class HeldOutLocked(RuntimeError):
    pass


def prereg_status(path: Path = PREREG) -> str:
    if not path.exists():
        return "MISSING"
    match = re.search(r"^Status:\s*\**\s*(\w+)", path.read_text(), flags=re.MULTILINE)
    return match.group(1).upper() if match else "MISSING"


def require_frozen(cfg: dict, what: str, path: Path = PREREG) -> None:
    """Raise unless held-out data may be used; record the access when it may."""
    if cfg["data"]["dataset"] == "synthetic":
        return
    status = prereg_status(path)
    if status != "FROZEN":
        raise HeldOutLocked(
            f"{what} needs held-out sessions, but PREREGISTRATION.md is {status}. "
            "Settle the open decisions, set `Status: FROZEN`, commit, then rerun."
        )
    log = Path(cfg["paths"]["results"]) / "heldout_access.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{git_commit()}\t{what}\t"
                f"{' '.join(sys.argv)}\n")
