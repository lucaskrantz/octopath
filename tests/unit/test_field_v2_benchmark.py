"""Protect the field-v2 freeze rules: disjointness, prior-cohort exclusion and box interpolation."""

from importlib import import_module
from pathlib import Path

import pytest

PACK = Path(__file__).resolve().parents[2] / "tools/annotate/field-v2"


@pytest.fixture
def freezer(monkeypatch):
    monkeypatch.syspath_prepend(str(PACK))
    return import_module("install")


def read_json(module, name):
    import json

    return json.loads((PACK / name).read_text())


def test_a_group_from_a_training_arm_is_rejected(freezer):
    with pytest.raises(ValueError, match="prior export"):
        freezer.prior_export_check(["commons-caribbean-dwarf-octopus-260622"], [])


def test_the_frozen_test_groups_appear_in_no_training_or_selection_export(freezer):
    plan = read_json(freezer, "plan.json")
    benchmark = read_json(freezer, "verification/benchmark.json")
    subjects = sorted(
        {clip["source_asset"] for clip in plan["clips"] if clip["split"] == "test"}
        | {entry["recording_group_id"] for entry in benchmark["clips"] if entry["split"] == "test"}
        | {entry["source_sha256"] for entry in benchmark["clips"] if entry["split"] == "test"}
    )
    record = freezer.prior_export_check(subjects, [])
    assert record["no_training_or_selection_membership"] is True
    assert record["scanned"] >= 10


def test_field_v1_overlap_is_refused(freezer):
    benchmark = read_json(freezer, "verification/benchmark.json")
    groups = {entry["recording_group_id"] for entry in benchmark["clips"]}
    with pytest.raises(ValueError, match="shares footage"):
        freezer.disjoint_from_field_v1(benchmark, groups, set(), set())


def test_the_frozen_split_keeps_an_unspent_reserved_rule(freezer):
    benchmark = read_json(freezer, "verification/benchmark.json")
    rule = benchmark["reserved_split_rule"]
    assert rule["split"] == "test"
    assert rule["spent"] is False
    assert "exactly once" in rule["spend_rule"]
    modes = benchmark["partitions"]["test"]["camera_modes"]
    assert modes.get("static", 0) >= 1


def test_boxes_interpolate_between_keyframes(freezer):
    keys = [[10, 0, 0, 10, 10], [12, 20, 0, 30, 10]]
    indices = [row[0] for row in keys]
    assert freezer.box_at(keys, indices, 10) == [0, 0, 10, 10]
    assert freezer.box_at(keys, indices, 11) == [10, 0, 20, 10]
    assert freezer.box_at(keys, indices, 12) == [20, 0, 30, 10]


def test_plan_ranges_are_ordered_and_split_groups_are_distinct(freezer):
    plan = read_json(freezer, "plan.json")
    benchmark = read_json(freezer, "verification/benchmark.json")
    for clip in plan["clips"]:
        ranges = clip["source_ranges"]
        assert all(first <= last for first, last in ranges)
        assert all(later[0] > earlier[1] for earlier, later in zip(ranges, ranges[1:]))
    by_split = {}
    for entry in benchmark["clips"]:
        by_split.setdefault(entry["split"], set()).add(entry["recording_group_id"])
    assert not by_split["val"] & by_split["test"]
    assert not by_split["test"] & set(benchmark["train_partition"]["recording_groups"])


def test_every_review_covers_its_whole_excerpt(freezer):
    plan = read_json(freezer, "plan.json")
    for clip in plan["clips"]:
        review = read_json(freezer, f"reviews/{clip['id']}.json")
        scope = {index for first, last in clip["source_ranges"] for index in range(first, last + 1)}
        covered = {
            index
            for track in review["tracks"]
            for segment in track["segments"]
            for index in range(segment[0][0], segment[-1][0] + 1)
        }
        assert (
            covered
            | freezer.frame_set(review["negative"])
            | freezer.frame_set(review["presence_uncertain"])
            == scope
        )
