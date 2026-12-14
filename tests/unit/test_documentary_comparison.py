"""Check the T-044 sampling and scoring rules without loading detector weights."""

import json
from importlib import import_module
from pathlib import Path

import pytest

PACK = Path(__file__).resolve().parents[2] / "tools/annotate/video-v1"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(PACK))
    return import_module("report")


def samples():
    rows = json.loads((PACK / "review.json").read_text())["judgments"]
    return [
        dict(
            row, image=f"{row['source_id']}-s{row['scene_index']:03d}-{row['sample_index']:02d}.jpg"
        )
        for row in rows
    ]


def test_sampling_is_content_blind_and_covers_each_scene(study):
    rows = samples()
    selected = study.select(rows)
    assert len(set(selected)) == len(selected) == 83
    assert len({name.rsplit("-", 1)[0] for name in selected}) == 24
    assert len({name.rsplit("-", 2)[0] for name in selected}) == 4
    assert study.select([dict(row, boxes_xyxy=[]) for row in reversed(rows)]) == selected


def test_scoring_rejects_reserved_observations_and_best_checkpoint(study, tmp_path):
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"fixture")
    observations = tmp_path / "observations.json"
    observations.write_text('{"development": [{}]}')
    scores = {
        "split": "val",
        "weights": "last",
        "checkpoint_sha256": study.checksum(checkpoint),
        "observations_sha256": study.checksum(observations),
        "coverage": {"decoded_frames": {"development": 1}},
        "per_clip": {"development": {}},
    }
    study.validate_scores(scores, {"development"}, checkpoint, observations)
    with pytest.raises(ValueError, match="wrong score inputs"):
        study.validate_scores(
            dict(scores, weights="best"), {"development"}, checkpoint, observations
        )
    observations.write_text('{"development": [{}], "reserved": [{}]}')
    scores["observations_sha256"] = study.checksum(observations)
    with pytest.raises(ValueError, match="unexpected scoring assets"):
        study.validate_scores(scores, {"development"}, checkpoint, observations)


def test_published_comparison_matches_registration_and_ledger(study):
    result = study.read_json(study.VERIFY / "report.json")
    ledger = result["ledger"]
    assert ledger["plan_sha256"] == study.checksum(study.VERIFY / "plan.md")
    assert ledger["audit_sha256"] == study.checksum(study.VERIFY / "duplicate-audit.json")
    assert ledger["selected"] == study.select(samples())
    assert ledger["gate"]["passed"]
    control, treatment = result["control"], result["treatment"]
    assert control["weights_sha256"] == ledger["gate"]["final_weights_sha256"]
    assert control["reviewed_rows_fingerprint"] == treatment["reviewed_rows_fingerprint"]
    assert control["coverage"] == treatment["coverage"]
    split = study.read_json(study.rf.FIELD_V1_SPLIT)["assets"]
    development = {k for k, v in split.items() if v[1] == "val"}
    assert {name.rsplit("-", 1)[0] for name in ledger["validation"]} == development
    assert {name.rsplit("-", 1)[0] for name in ledger["train"]} == {
        k for k, v in split.items() if v[1] == "train"
    }
    for arm in (control, treatment):
        assert arm["train_images"] // 4 * arm["epochs"] == arm["optimizer_updates"] == 270
        assert set(arm["per_clip"]) == set(arm["coverage"]["decoded_frames"]) == development
        for index, point in enumerate(arm["quality"]["operating_points_iou50"]):
            assert point["confidence"] == (0.30, 0.50, 0.10)[index]
            for metric in (
                "true_positives",
                "false_positives",
                "false_positives_on_negative_frames",
            ):
                assert point[metric] == sum(
                    clip["operating_points_iou50"][index][metric]
                    for clip in arm["per_clip"].values()
                )
    assert result["ap50_change"] == treatment["quality"]["ap50"] - control["quality"]["ap50"]
