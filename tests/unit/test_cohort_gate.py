"""Protect the one-shot field-v2 comparison without opening any media."""

import sys
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/annotate/field-v2")
    )
    return import_module("measure_cohort")


@pytest.mark.parametrize("command", [["score", "--split", "test"], ["replay"]])
@pytest.mark.parametrize("arm", ["video-only", "video-plus-cohort"])
def test_failed_control_blocks_both_arms(study, monkeypatch, tmp_path, command, arm):
    def reject(*args):
        raise ValueError("control failed")

    monkeypatch.setattr(study, "require_matched_fits", reject)
    monkeypatch.setattr(study, "frozen_field_v2", lambda _: pytest.fail("opened field-v2"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure_cohort",
            "--output",
            str(tmp_path),
            "--field-v1",
            "v1",
            "--field-v2",
            "v2",
            "--cohort",
            "cohort",
            *command,
            "--fit",
            arm,
        ],
    )
    with pytest.raises(ValueError, match="control failed"):
        study.main()


def test_control_requires_published_counts_and_metrics(study, monkeypatch, tmp_path):
    reference = study.read_json(study.T021_REPORT)
    name = "video-only-matched-30"
    scores = reference["development"][name]["final-epoch"]
    scores["reviewed_rows_fingerprint"] = reference["reviewed_video_rows_fingerprint"]
    fit = reference["fits"][name]
    monkeypatch.setattr(study, "training_fingerprint", lambda _: fit["training_fingerprint"])
    assert study.instrument_check(scores, fit, tmp_path)["identical_matched_counts"]
    point = next(p for p in scores["quality"]["operating_points_iou50"] if p["confidence"] == 0.5)
    point["true_positives"] = 119
    with pytest.raises(ValueError, match="did not reproduce"):
        study.instrument_check(scores, fit, tmp_path)
    point["true_positives"] = 110
    scores["quality"]["ap50"] = 0.7186
    with pytest.raises(ValueError, match="did not reproduce"):
        study.instrument_check(scores, fit, tmp_path)
