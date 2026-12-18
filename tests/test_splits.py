from __future__ import annotations

import numpy as np
import pytest

from fus_xsession.data.records import SessionRecord, load_project_record
from fus_xsession.data.splits import (
    calibration_subset,
    calibration_test_split,
    load_manifest,
    manifest_records,
    overlapping_sessions,
    source_sessions,
    split_sessions,
)
from fus_xsession.data.synthetic import write_project_record


def _rec(session, monkey, day, task="saccade", n_targets=2, slot="cor_9", dataset="bmi2023"):
    return SessionRecord(dataset, session, 1, monkey, f"2022-03-{day:02d}", slot, task, n_targets,
                         200)


def _records():
    recs = [_rec(i, "P", i) for i in range(1, 6)]                      # 5 two-target saccade
    recs += [_rec(i, "P", i, n_targets=8) for i in range(6, 10)]       # 4 eight-target
    recs += [_rec(i, "P", i, task="reach") for i in range(10, 14)]     # 4 reach
    recs += [_rec(i, "L", i) for i in range(14, 19)]
    recs += [_rec(i, "L", i, n_targets=8, slot="cor_11") for i in range(19, 25)]
    return recs


def test_by_monkey_is_the_literal_spec_split():
    m = split_sessions(_records(), "by_monkey")
    for monkey in "LP":
        parts = m["units"][monkey]
        assert len(parts["heldout"]) == 3 and len(parts["val"]) == 2
        dates = lambda keys: [m["sessions"][k]["date"] for k in keys]  # noqa: E731
        assert max(dates(parts["train"])) < min(dates(parts["val"]))
        assert max(dates(parts["val"])) < min(dates(parts["heldout"]))


def test_by_group_keeps_training_sessions_in_every_group():
    m = split_sessions(_records(), "by_group")
    assert len(m["units"]) == 5
    for parts in m["units"].values():
        assert len(parts["train"]) >= 2 and len(parts["val"]) == 1 and len(parts["heldout"]) >= 1
        dates = lambda keys: [m["sessions"][k]["date"] for k in keys]  # noqa: E731
        assert max(dates(parts["train"])) < min(dates(parts["val"])) < min(dates(parts["heldout"]))
    # A five-session group gives 2 / 1 / 2, a four-session group 2 / 1 / 1.
    assert [len(v) for v in m["units"]["P-saccade-2-cor_9"].values()] == [2, 1, 2]
    assert [len(v) for v in m["units"]["P-reach-2-cor_9"].values()] == [2, 1, 1]


def test_every_session_has_exactly_one_role():
    recs = _records()
    for policy in ("by_group", "by_monkey"):
        m = split_sessions(recs, policy)
        listed = [k for parts in m["units"].values() for keys in parts.values() for k in keys]
        assert sorted(listed) == sorted(r.key for r in recs)
        assert len(set(listed)) == len(listed)


def test_too_few_sessions_is_an_error():
    with pytest.raises(ValueError):
        split_sessions([_rec(1, "P", 1), _rec(2, "P", 2)], "by_monkey")


@pytest.mark.parametrize("n_trials", [0, 15, 25, 60, 120, 126, 428])
def test_calibration_and_test_trials_never_overlap(n_trials):
    pool, test = calibration_test_split(n_trials, pool_size=100, min_test=20)
    assert set(pool).isdisjoint(test)
    assert len(pool) + len(test) == n_trials
    if len(pool) and len(test):
        assert pool.max() < test.min()  # calibration always comes first in time
    for k in (0, 5, 10, 20, 50, 100):
        subset = calibration_subset(pool, k)
        if subset is not None:
            assert len(subset) == k and set(subset).isdisjoint(test)
    if n_trials >= 20:
        assert len(test) >= 20


def test_test_set_is_the_same_for_every_k():
    pool, test = calibration_test_split(150)
    assert np.array_equal(test, np.arange(100, 150))
    assert calibration_subset(pool, 101) is None


def test_sources_are_earlier_sessions_of_the_same_kind():
    m = split_sessions(_records(), "by_group")
    target = manifest_records(m, "heldout")[0]
    sources = source_sessions(m, target)
    assert sources and all(s.group == target.group for s in sources)
    assert all(m["sessions"][s.key]["role"] == "train" for s in sources)
    assert all(s.date < target.date for s in sources)


def test_cross_animal_sources_come_from_the_other_monkey_only():
    m = split_sessions(_records(), "by_group")
    target = next(r for r in manifest_records(m, "val") if r.group == "P-saccade-2-cor_9")
    sources = source_sessions(m, target, other_monkey=True)
    assert sources and all(s.monkey == "L" and s.n_targets == 2 for s in sources)


def test_2025_sessions_sharing_a_day_with_protected_sessions_are_excluded():
    m = split_sessions(_records(), "by_group")
    held = manifest_records(m, "heldout")[0]
    train = manifest_records(m, "train")[0]
    extra = [
        SessionRecord("lip2025", 900, 1, held.monkey, held.date, "cor_9", "saccade", 8, 300),
        SessionRecord("lip2025", 901, 1, train.monkey, train.date, "cor_9", "saccade", 8, 300),
        SessionRecord("lip2025", 902, 1, "L", "2020-01-01", "cor_9", "saccade", 8, 300),
    ]
    assert overlapping_sessions(extra, m) == {"lip2025/S900R1"}


def test_project_record_round_trip(tmp_path):
    recs = _records()
    write_project_record(recs, tmp_path / "project_record.json")
    loaded = load_project_record(tmp_path / "project_record.json", "bmi2023")
    assert [r.key for r in loaded] == [r.key for r in sorted(recs, key=lambda r: r.sort_key)]
    assert loaded[0].date == "2022-03-01" and loaded[0].pretraining_session is None


def test_committed_manifests_match_the_published_session_counts():
    from pathlib import Path

    splits = Path(__file__).resolve().parents[1] / "splits"
    for name in ("bmi2023_by_group.json", "bmi2023_by_monkey.json"):
        m = load_manifest(splits / name)
        monkeys = [e["monkey"] for e in m["sessions"].values()]
        assert monkeys.count("L") == 11 and monkeys.count("P") == 13
