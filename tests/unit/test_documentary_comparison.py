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
