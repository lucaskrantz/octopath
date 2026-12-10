"""Protect the re-derived operating points and the precision-matched selection rule."""

from importlib import import_module
from pathlib import Path

import pytest

from octopus.types import Detection


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/annotate/field-v1")
    )
    return import_module("compare_matched_precision")


def detection(index, confidence, box):
    return Detection(detection_id=index, confidence=confidence, bbox_xyxy=box)


def synthetic(study):
    """Three development rows: a large box, a small box in a camouflaged frame, and a negative."""
    rows = [
        {
            "asset_id": "field-v1-clip",
            "frame_index": 0,
            "image_area": 100_000,
            "camouflage": False,
            "boxes": [(0.0, 0.0, 500.0, 500.0)],
        },
        {
            "asset_id": "field-v1-clip",
            "frame_index": 1,
            "image_area": 100_000,
            "camouflage": True,
            "boxes": [(0.0, 0.0, 10.0, 10.0), (600.0, 600.0, 900.0, 900.0)],
        },
        {
            "asset_id": "field-v1-clip",
            "frame_index": 2,
            "image_area": 100_000,
            "camouflage": False,
            "boxes": [],
        },
    ]
    predictions = [
        [
            detection(0, 0.90, (0.0, 0.0, 500.0, 500.0)),
            detection(1, 0.40, (0.0, 900.0, 40.0, 940.0)),
        ],
        [
            detection(0, 0.80, (0.0, 0.0, 10.0, 10.0)),
            detection(1, 0.30, (600.0, 600.0, 900.0, 900.0)),
            detection(2, 0.05, (0.0, 900.0, 40.0, 940.0)),
        ],
        [detection(0, 0.20, (0.0, 0.0, 40.0, 40.0))],
    ]
    return rows, predictions


def test_operating_points_match_the_scorer(study):
    rows, predictions = synthetic(study)
    scorer = import_module("compare_detectors")
    ordered = study.ordered_detections(rows, predictions)

    for confidence in study.FIXED_CONFIDENCES:
        stored = next(
            point
            for point in scorer.quality(rows, predictions)["operating_points_iou50"]
            if point["confidence"] == confidence
        )
        point = study.operating_point(rows, ordered, confidence)

        assert {field: point[field] for field in study.POINT_FIELDS} == {
            field: stored[field] for field in study.POINT_FIELDS
        }


def test_ordered_detections_keeps_the_scorers_per_frame_cap(study):
    rows = [{"asset_id": "field-v1-clip", "frame_index": 0, "image_area": 100_000, "boxes": []}]
    crowded = [detection(index, index / 1000, (0.0, 0.0, 10.0, 10.0)) for index in range(120)]
    ordered = study.ordered_detections(rows, [crowded])

    assert len(ordered) == 100
    assert [item.confidence for _, item in ordered] == [
        index / 1000 for index in range(119, 19, -1)
    ]


def point(study, confidence, precision, recall):
    record = dict.fromkeys(study.POINT_FIELDS, 0)
    return record | {"confidence": confidence, "precision": precision, "recall": recall}


def test_select_takes_the_lowest_threshold_at_the_highest_qualifying_recall(study):
    grid = [
        point(study, 0.10, 0.40, 0.70),
        point(study, 0.20, 0.93, 0.50),
        point(study, 0.30, 0.95, 0.50),
        point(study, 0.40, None, 0.0),
    ]

    chosen = study.select(grid, 0.93)

    assert chosen["matched"]["confidence"] == 0.20
    assert chosen["matched"]["unmatched_ceiling"] is False
    assert chosen["closest"]["confidence"] == 0.20


def test_select_falls_back_to_the_precision_ceiling_and_names_the_closest_point(study):
    grid = [
        point(study, 0.10, 0.55, 0.80),
        point(study, 0.50, 0.88, 0.50),
        point(study, 0.60, 0.90, 0.40),
    ]

    chosen = study.select(grid, 0.97)

    assert chosen["matched"]["confidence"] == 0.60
    assert chosen["matched"]["unmatched_ceiling"] is True
    assert chosen["closest"]["confidence"] == 0.60
