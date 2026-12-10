"""Protect the schedule and scoring helpers behind the checkpoint-selection report."""

from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/annotate/field-v1")
    )
    return import_module("ablate_checkpoint_selection")


def test_every_fit_carries_the_declared_optimizer_update_budget(study):
    for name, spec in study.FITS.items():
        assert spec["minibatches"] * spec["epochs"] == spec["updates"], name
    matched = {
        name for name, spec in study.FITS.items() if spec["role"] != "equal-schedule-supplement"
    }
    assert {study.FITS[name]["updates"] for name in matched} == {study.MATCHED_UPDATES}
    assert {
        study.FITS[name]["updates"]
        for name, spec in study.FITS.items()
        if spec["role"] == "equal-schedule-supplement"
    } == {study.EQUAL_UPDATES}
    # The control and the matched supplements score the end of the same 270-update budget.
    assert (
        study.FITS[study.CONTROL_FIT]["epochs"] * study.FITS[study.CONTROL_FIT]["minibatches"]
        == 270
    )


def test_the_two_rules_score_different_checkpoints(study):
    assert study.TRACKER_WEIGHTS[study.PRIMARY_RULE] == "last"
    assert study.TRACKER_WEIGHTS[study.PUBLISHED_RULE] == "best"
    assert "last" in study.SELECTION_RULES[study.PRIMARY_RULE]
    assert "development" in study.SELECTION_RULES[study.PUBLISHED_RULE]


def test_distance_is_the_gap_to_the_control_and_undefined_without_one(study):
    assert study.distance(110, 101) == 9
    assert study.distance(110, 115) == 5
    assert study.distance(0.5, 0.5) == 0
    assert study.distance(None, 0.9) is None
    assert study.distance(0.9, None) is None


def test_scalars_flatten_each_operating_point_onto_its_threshold(study):
    points = [
        {"confidence": confidence, "precision": 0.5, "recall": 0.25, "true_positives": 1}
        for confidence in study.CONFIDENCE_LEVELS
    ]
    quality = {
        "ap50": 0.7,
        "ap50_95": 0.5,
        "reviewed_frames": 252,
        "negative_frames": 44,
        "reference_boxes": 208,
        "reference_small_boxes": 3,
        "reference_camouflage_boxes": 22,
        "operating_points_iou50": [
            {**point, **{field: 0 for field in study.OPERATING_POINT_FIELDS}} for point in points
        ],
    }

    row = study.scalars(quality)

    assert row["ap50"] == 0.7
    assert row["true_positives@0.50"] == 0
    assert row["recall@0.10"] == 0
    with pytest.raises(ValueError):
        study.scalars({**quality, "operating_points_iou50": points[:1]})


def test_tracking_flattens_totals_and_keeps_the_camera_audit(study):
    clip = {
        "audited_camera_mode": "stabilized",
        "metrics": {"false_positives": 0, "misses": 11},
        "forecast_history": {
            "reference_instances": 128,
            "matched_instances": 117,
            "matched_history_ready": 66,
        },
        "forecast_suppression_counts": {"insufficient_history": 50},
        "mantle_motion": [{"condition": "body_locomotion_swim_exit", "available": False}],
    }
    entry = {
        "arm": "video-plus-hard-clips-matched-15",
        "weights": "last",
        "checkpoint_sha256": "a" * 64,
        "clips": {"reef-exit": clip},
        "all_clips": {
            "metrics": {
                "matched_instances": 117,
                "ground_truth_instances": 208,
                "false_positives": 0,
                "misses": 91,
            },
            "forecast_history": {"matched_history_ready": 66},
            "forecast_suppression_counts": {"insufficient_history": 50},
        },
    }

    record = study.tracking(entry)

    assert record["all_clips"]["matched_forecast_ready_histories"] == 66
    assert record["per_clip"]["reef-exit"]["matched_instances"] == 117
    assert record["per_clip"]["reef-exit"]["ground_truth_instances"] == 128
    assert record["per_clip"]["reef-exit"]["mantle_motion"] == [
        {"condition": "body_locomotion_swim_exit", "available": False}
    ]


def test_tracking_delta_reports_the_shortfall_against_the_control(study):
    control = {
        "all_clips": {
            "matched_instances": 128,
            "ground_truth_instances": 208,
            "matched_forecast_ready_histories": 71,
        },
        "per_clip": {
            "reef-exit": {
                "matched_instances": 122,
                "ground_truth_instances": 128,
                "matched_forecast_ready_histories": 71,
            }
        },
    }
    treatment = {
        "all_clips": {
            "matched_instances": 117,
            "ground_truth_instances": 208,
            "matched_forecast_ready_histories": 66,
        },
        "per_clip": {
            "reef-exit": {
                "matched_instances": 117,
                "ground_truth_instances": 128,
                "matched_forecast_ready_histories": 66,
            }
        },
    }

    delta = study.tracking_delta(control, treatment)

    assert delta["all_clips"] == {
        "matched_instances": -11,
        "matched_forecast_ready_histories": -5,
        "ground_truth_instances": 0,
    }
    assert delta["per_clip"]["reef-exit"]["matched_forecast_ready_histories"] == -5
