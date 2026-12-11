"""Protect the freeze, count and adjudication helpers behind the presence-uncertain set."""

import json
from importlib import import_module
from pathlib import Path

import pytest

from octopus.config import PipelineConfig


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/annotate/field-v1")
    )
    return import_module("presence_uncertain")


def interval(**overrides):
    row = {
        "interval_id": "example",
        "asset_id": "example-clip",
        "source": "corpus",
        "clip": None,
        "recording_group_id": "example-group",
        "source_id": "example-source",
        "media_sha256": "a" * 64,
        "width": 64,
        "height": 36,
        "source_frames": [10, 12],
        "excerpt_frames": [10, 12],
        "frame_count": 3,
        "first_timestamp_s": 0.4,
        "last_timestamp_s": 0.48,
        "frame_hashes": ["b" * 64, "c" * 64, "d" * 64],
        "presence": "presence-uncertain",
        "presence_reason": "the reviewers abstained",
        "notes": "",
    }
    return {**row, **overrides}


def frame(index, tracks, detections=()):
    return {
        "frame_index": index,
        "timestamp_s": round(0.04 * index, 6),
        "camera_status": "static",
        "camera_reason": None,
        "detections": [
            {"confidence": confidence, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]}
            for confidence in detections
        ],
        "tracks": tracks,
    }


def track(track_id, status, observed, forecast_status, reasons, box=(0.0, 0.0, 10.0, 10.0)):
    return {
        "track_id": track_id,
        "status": status,
        "observed": observed,
        "bbox_xyxy": list(box),
        "forecast_status": forecast_status,
        "forecast_reasons": list(reasons),
        "forecast_available": forecast_status == "available",
    }


def test_set_fingerprint_covers_the_frame_identity_and_not_the_prose(study):
    frozen = interval()
    assert study.set_fingerprint([frozen]) == study.set_fingerprint(
        [{**frozen, "notes": "reworded", "presence_reason": "reworded"}]
    )
    changed = interval(frame_hashes=["b" * 64, "c" * 64, "e" * 64])
    assert study.set_fingerprint([frozen]) != study.set_fingerprint([changed])
    assert study.set_fingerprint([frozen]) != study.set_fingerprint(
        [interval(source_frames=[10, 13], frame_count=4)]
    )


def test_strip_path_dependent_keeps_the_weight_identity(study):
    record = {
        "detector": {"checkpoint_file_sha256": "one", "weights_sha256": {"model": "two"}},
        "nested": [{"checkpoint_file_sha256": "three", "interval_id": "example"}],
    }
    assert study.strip_path_dependent(record) == {
        "detector": {"weights_sha256": {"model": "two"}},
        "nested": [{"interval_id": "example"}],
    }


def test_contiguous_groups_frames_into_runs(study):
    assert study.contiguous([3, 4, 5, 9, 11, 12]) == [[3, 5], [9, 9], [11, 12]]
    assert study.contiguous([]) == []


def test_camera_policy_takes_the_audited_mode_and_refuses_a_silent_default(
    study, monkeypatch, tmp_path
):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"clips": {"observatory-kelp": {"audited_camera_mode": "static"}}}))
    monkeypatch.setattr(study, "AUDIT", audit)
    assert study.camera_policy("observatory-kelp", PipelineConfig()) == (
        "static",
        "audited per-clip policy (T-013)",
    )
    assert study.camera_policy(None, PipelineConfig())[0] == "auto"
    with pytest.raises(ValueError, match="auto camera mode"):
        study.camera_policy(None, PipelineConfig.model_validate({"camera": {"mode": "static"}}))


def test_interval_counts_reports_gates_instances_and_suppression_reasons(study):
    clip = {
        "clip": "example-clip",
        "camera_mode": "static",
        "frames": [
            frame(9, [track(1, "confirmed", True, "available", [])], detections=(0.9,)),
            frame(10, [track(1, "confirmed", True, "lost", ["lost"])], detections=(0.2,)),
            frame(
                11,
                [track(2, "tentative", True, "unconfirmed", ["unconfirmed"])],
                detections=(0.55,),
            ),
            frame(12, [track(1, "lost", False, "lost", ["lost", "camera_unreliable"])]),
        ],
    }
    counts = study.interval_counts(interval(), clip, PipelineConfig())
    assert counts["frames"] == 3
    assert counts["detections"]["above_high_gate"] == 1
    assert counts["detections"]["between_gates"] == 1
    assert counts["detections"]["total"] == 2
    assert counts["detections"]["max_confidence"] == 0.55
    assert counts["tracks"]["confirmed_ids"] == [1]
    assert counts["tracks"]["confirmed_instance_frames"] == 1
    assert counts["tracks"]["max_simultaneous_confirmed"] == 1
    # The pre-interval identity is not counted as spawned, the one that starts inside is.
    assert counts["tracks"]["ids_spawned_inside_interval"] == [2]
    assert counts["forecast"]["track_records"] == 3
    assert counts["forecast"]["forecasts_available"] == 0
    assert counts["forecast"]["forecast_reasons_counts"] == {
        "lost": 2,
        "unconfirmed": 1,
        "camera_unreliable": 1,
    }
    assert counts["clip_context"]["confirmed_frame_ranges"] == [[9, 10]]


def test_interval_counts_refuses_a_clip_that_does_not_cover_the_interval(study):
    clip = {"clip": "example-clip", "camera_mode": "static", "frames": [frame(9, [])]}
    with pytest.raises(ValueError, match="every interval frame"):
        study.interval_counts(interval(), clip, PipelineConfig())


def test_adjudicate_refuses_a_measured_instance_without_a_box_review(study, monkeypatch, tmp_path):
    review = tmp_path / "instances.json"
    review.write_text(json.dumps({"reviewer": "test", "method": "test", "instances": []}))
    monkeypatch.setattr(study, "INSTANCE_REVIEW", review)
    measurement = {
        "intervals": {
            "example": {
                "interval_id": "example",
                "tracks": {
                    "instances": [
                        {
                            "track_id": 1,
                            "best_box": [0.0, 0.0, 10.0, 10.0],
                            "best_frame": 10,
                            "best_confidence": 0.6,
                            "confirmed_frames": 1,
                            "observed_frames": 1,
                        }
                    ]
                },
            }
        }
    }
    with pytest.raises(ValueError, match="no box review"):
        study.adjudicate(measurement)


def test_adjudicate_counts_false_instances_and_rejects_a_stale_review(study, monkeypatch, tmp_path):
    def review_file(rows):
        review = tmp_path / "instances.json"
        review.write_text(json.dumps({"reviewer": "test", "method": "test", "instances": rows}))
        monkeypatch.setattr(study, "INSTANCE_REVIEW", review)

    def counts(box):
        return {
            "intervals": {
                "example": {
                    "interval_id": "example",
                    "tracks": {
                        "instances": [
                            {
                                "track_id": 1,
                                "best_box": box,
                                "best_frame": 10,
                                "best_confidence": 0.6,
                                "confirmed_frames": 0,
                                "observed_frames": 1,
                            }
                        ]
                    },
                }
            }
        }

    row = {
        "interval_id": "example",
        "track_id": 1,
        "best_frame": 10,
        "best_box": [0.0, 0.0, 10.0, 10.0],
        "crop_sha256": "f" * 64,
        "verdict": "no_tissue",
        "note": "substrate only",
    }
    review_file([row])
    adjudicated = study.adjudicate(counts([0.0, 0.0, 10.0, 10.0]))["intervals"]["example"]
    assert adjudicated["false_instances"] == 1
    assert adjudicated["instance_counts"] == {
        "no_tissue": 1,
        "unresolved": 0,
        "tissue_identifiable": 0,
    }

    review_file([{**row, "best_box": [1.0, 0.0, 10.0, 10.0]}])
    with pytest.raises(ValueError, match="stale"):
        study.adjudicate(counts([0.0, 0.0, 10.0, 10.0]))


def test_adjudicate_accepts_a_prediction_only_instance_without_a_crop(study, monkeypatch, tmp_path):
    review = tmp_path / "instances.json"
    review.write_text(
        json.dumps(
            {
                "reviewer": "test",
                "method": "test",
                "instances": [
                    {
                        "interval_id": "example",
                        "track_id": 2,
                        "best_frame": None,
                        "best_box": None,
                        "crop_sha256": None,
                        "verdict": "unresolved",
                        "note": "prediction only",
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(study, "INSTANCE_REVIEW", review)
    measurement = {
        "intervals": {
            "example": {
                "interval_id": "example",
                "tracks": {
                    "instances": [
                        {
                            "track_id": 2,
                            "best_box": None,
                            "best_frame": None,
                            "best_confidence": None,
                            "confirmed_frames": 0,
                            "observed_frames": 0,
                            "spawned_inside_interval": False,
                        }
                    ]
                },
            }
        }
    }
    adjudicated = study.adjudicate(measurement)["intervals"]["example"]
    assert adjudicated["instance_counts"]["unresolved"] == 1
    assert adjudicated["false_instances"] == 0


def test_verdict_states_the_facts_it_counted(study):
    def counts(**overrides):
        row = {
            "detections": {"above_high_gate": 413, "between_gates": 2, "max_confidence": 0.6},
            "tracks": {
                "max_simultaneous_confirmed": 1,
                "confirmed_instance_frames": 0,
                "confirmed_at_first_frame": 0,
                "confirmed_at_last_frame": 0,
                "ids_spawned_inside_interval": [],
                "instances": [],
            },
            "forecast": {"forecasts_available": 0, "forecast_reasons_counts": {"lost": 3}},
            "false_instances": 0,
            "instance_counts": {"unresolved": 0},
        }
        row.update(overrides)
        return row

    quiet = counts(detections={"above_high_gate": 0, "between_gates": 0, "max_confidence": None})
    result = study.verdict(
        {
            "quiet": quiet,
            "duplicated": counts(
                tracks={
                    **quiet["tracks"],
                    "max_simultaneous_confirmed": 2,
                    "ids_spawned_inside_interval": [3, 4],
                    "instances": [
                        {
                            "track_id": 3,
                            "spawned_inside_interval": True,
                            "verdict": "no_tissue",
                        },
                        {
                            "track_id": 4,
                            "spawned_inside_interval": True,
                            "verdict": "unresolved",
                        },
                    ],
                }
            ),
        }
    )
    assert result["statements"] == {
        "claims_two_simultaneous_instances": True,
        "detector_fires_where_no_reference_exists": True,
        "forecast_gate_suppresses_every_track": True,
    }
    assert result["intervals_firing_above_high_gate"] == ["duplicated"]
    assert result["intervals_claiming_two_simultaneous_instances"] == ["duplicated"]
    assert result["ids_spawned_inside_intervals"]["quiet"] == []
    assert result["rows"][1]["spawned_ids_adjudicated_false"] == [3]
