"""Find trials in the per-frame task record.

The 2023 release stores, for every Doppler frame, the task state, the true target
and the prediction the closed-loop decoder made. State codes, from the published
analysis code: 1 fixation acquire, 2 fixation hold, 3 cue, 4 memory, 5 target
acquire, 6 target hold, 7 reward, 8 inter-trial after success, 9 inter-trial
after abort.
"""

from __future__ import annotations

import numpy as np

MEMORY, TARGET_ACQUIRE, TARGET_HOLD, REWARD, SUCCESS_ITI, ABORT_ITI = 4, 5, 6, 7, 8, 9


def segment_trials(
    state_num: np.ndarray, actual_labels: np.ndarray, predicted_labels: np.ndarray | None = None
) -> list[dict]:
    """One entry per memory period.

    `anchor` is the last memory frame: the decoder input ends there, matching the
    study's "last frames before the movement". A trial is `completed` when the
    memory period ran to its end, i.e. the animal went on to the movement phase or
    the closed-loop decoder issued a prediction. Trials aborted during memory are
    kept in the list but marked not completed.
    """
    state = np.nan_to_num(np.asarray(state_num, dtype=float).ravel(), nan=0).astype(int)
    labels = np.asarray(actual_labels, dtype=float).ravel()
    predicted = None if predicted_labels is None else np.asarray(predicted_labels, float).ravel()

    edges = np.diff(np.concatenate([[0], (state == MEMORY).astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1

    trials = []
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        stop = int(starts[i + 1]) if i + 1 < len(starts) else len(state)
        after = state[end + 1 : stop]
        next_state = int(after[0]) if len(after) else 0

        online_pred, online_frame = None, None
        if predicted is not None:
            seg = predicted[start:stop]
            hits = np.flatnonzero(np.isfinite(seg) & (seg != 0))
            if len(hits):
                online_frame = int(start + hits[0])
                online_pred = int(seg[hits[0]])

        label = labels[end]
        trials.append(
            {
                "index": i,
                "memory_start": int(start),
                "anchor": int(end),
                "n_memory_frames": int(end - start + 1),
                "label": int(label) if np.isfinite(label) and label > 0 else None,
                "success": bool(np.any(after == SUCCESS_ITI)),
                "completed": bool(
                    np.any(after == SUCCESS_ITI)
                    or next_state in (TARGET_ACQUIRE, TARGET_HOLD, REWARD)
                    or online_pred is not None
                ),
                "online_pred": online_pred,
                "online_frame": online_frame,
            }
        )
    return trials


def select_trials(
    trials: list[dict], valid_labels, trial_filter: str = "completed", n_frames: int = 3
) -> list[dict]:
    """Trials usable for decoding, in chronological order."""
    valid = set(int(v) for v in valid_labels)
    out = []
    for t in trials:
        if t["label"] not in valid or t["anchor"] < n_frames - 1:
            continue
        if trial_filter == "completed" and not t["completed"]:
            continue
        if trial_filter == "success" and not t["success"]:
            continue
        if trial_filter not in ("completed", "success", "all"):
            raise ValueError(f"unknown trial filter {trial_filter!r}")
        out.append(t)
    return out
