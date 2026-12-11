"""Protect the frozen recipe and the pre-registered camera policy behind the final-test report."""

from importlib import import_module
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools/annotate/field-v1"


@pytest.fixture
def gates(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    return import_module("final_test_gates")


def test_the_reserved_split_is_scored_once_under_the_frozen_recipe(gates):
    assert gates.EPOCHS == 30
    assert gates.MINIBATCHES == 9
    assert gates.EPOCHS * gates.MINIBATCHES == gates.UPDATES == 270
    assert gates.TRAIN_IMAGES == 37
    assert gates.BATCH == 4
    assert gates.PROCESS_SEED == 42
    assert gates.WEIGHTS == "last"
    assert gates.FIT_NAME == "video-only-final"


def test_the_instrument_constants_are_the_published_development_values(gates):
    published = gates.read_json(gates.T021_REPORT)["instrument_check"]["control_at_final_epoch"]

    assert gates.INSTRUMENT == {
        "ap50": published["ap50"],
        "ap50_95": published["ap50_95"],
        "precision_at_0_50": published["precision@0.50"],
        "recall_at_0_50": published["recall@0.50"],
        "true_positives_at_0_50": published["true_positives@0.50"],
        "reference_boxes": published["reference_boxes"],
    }


def test_the_camera_policy_was_fixed_before_any_test_score(gates):
    policy = gates.read_json(gates.POLICY)

    assert policy["rule"] == gates.CAMERA_POLICY == "auto"
    assert policy["fixed_before_test_scoring"] is True
    assert set(policy["applies_to"]) == {
        "field-v1-bait-camera",
        "field-v1-brooding-aggregation",
    }
    assert not any("score" in reason for reason in policy["informed_by"])


def test_ambiguous_only_detections_are_ignored(gates):
    detections = [
        gates.Detection(detection_id=0, confidence=0.9, bbox_xyxy=(0.0, 0.0, 10.0, 10.0)),
        gates.Detection(detection_id=1, confidence=0.8, bbox_xyxy=(100.0, 100.0, 110.0, 110.0)),
        gates.Detection(detection_id=2, confidence=0.7, bbox_xyxy=(50.0, 50.0, 60.0, 60.0)),
    ]

    kept, dropped = gates.drop_ambiguous_matches(
        detections,
        accepted=[(0.0, 0.0, 10.0, 10.0)],
        ignored=[(100.0, 100.0, 110.0, 110.0)],
    )

    assert [detection.detection_id for detection in kept] == [0, 2]
    assert dropped == 1
    # A detection that also matches a reviewed box is still scored.
    kept, dropped = gates.drop_ambiguous_matches(
        detections,
        accepted=[(98.0, 98.0, 112.0, 112.0)],
        ignored=[(100.0, 100.0, 110.0, 110.0)],
    )
    assert 1 in [detection.detection_id for detection in kept]
    assert dropped == 0


def test_targets_score_a_met_and_a_missed_target_without_rounding(gates):
    detection = {"quality": {"ap50": 0.80}}
    tracking = {"all_clips": {"metrics": {"idf1": 0.75}}}

    result = gates.targets(detection, tracking)

    assert result["map50"]["target"] == 0.75
    assert result["map50"]["met"] is True
    assert result["map50"]["margin"] == pytest.approx(0.05)
    assert result["map50"]["shortfall"] == 0.0
    assert result["idf1"]["target"] == 0.80
    assert result["idf1"]["met"] is False
    assert result["idf1"]["margin"] == pytest.approx(-0.05)
    assert result["idf1"]["shortfall"] == pytest.approx(0.05)
