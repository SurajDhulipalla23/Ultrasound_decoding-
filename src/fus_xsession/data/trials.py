"""Find trials in the per-frame task record.

The 2023 release stores, for every Doppler frame, the task state, the true target
and the prediction the closed-loop decoder made. State codes, from the published
analysis code: 1 fixation acquire, 2 fixation hold, 3 cue, 4 memory, 5 target
acquire, 6 target hold, 7 reward, 8 inter-trial after success, 9 inter-trial
after abort.
"""

from __future__ import annotations

import numpy as np

MEMORY, TARGET_HOLD, REWARD, SUCCESS_ITI = 4, 6, 7, 8


def segment_trials(
    state_num: np.ndarray,
    actual_labels: np.ndarray,
    predicted_labels: np.ndarray | None = None,
    memory_length: np.ndarray | None = None,
) -> list[dict]:
    """One entry per memory period.

    `anchor` is the frame the decoder input ends on. Where the closed-loop decoder
    logged a prediction inside the memory period, that frame is the anchor, so our
    input is the one the published decoder saw. Otherwise the anchor is
    `memory_start + memory_length - 1`, the frame on which the published decoder
    predicts; in most released sessions the memory state runs one frame past it.
    Without either, the anchor is the last memory frame.

    A trial is `completed` when the memory period ran to its planned length and
    either the closed-loop decoder issued a prediction or the animal went on to
    hold the target. A memory period followed by target acquire and then an
    abort, with no prediction, is not completed: in the real recordings that
    pattern is the animal leaving fixation early. Trials that are not completed
    stay in the list.
    """
    state = np.nan_to_num(np.asarray(state_num, dtype=float).ravel(), nan=0).astype(int)
    labels = np.asarray(actual_labels, dtype=float).ravel()
    predicted = None if predicted_labels is None else np.asarray(predicted_labels, float).ravel()
    planned = None if memory_length is None else np.asarray(memory_length, float).ravel()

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

        n_memory = int(end - start + 1)
        n_planned = None
        if planned is not None and np.isfinite(planned[end]) and planned[end] >= 1:
            n_planned = int(planned[end])
        cut_short = n_planned is not None and n_planned > n_memory
        anchor = int(end) if n_planned is None or cut_short else int(start + n_planned - 1)
        if online_frame is not None and start <= online_frame <= end:
            anchor = online_frame
        label = labels[end]
        trials.append(
            {
                "index": i,
                "memory_start": int(start),
                "memory_end": int(end),
                "anchor": anchor,
                "n_memory_frames": n_memory,
                "n_planned_frames": n_planned,
                "label": int(label) if np.isfinite(label) and label > 0 else None,
                "success": bool(np.any(after == SUCCESS_ITI)),
                "next_state": next_state,
                # A memory period already running at the first frame has no baseline
                # before it, so it never counts.
                "completed": bool(
                    start > 0
                    and not cut_short
                    and (
                        online_pred is not None
                        or np.any(np.isin(after, (TARGET_HOLD, REWARD, SUCCESS_ITI)))
                    )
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
