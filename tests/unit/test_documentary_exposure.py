"""Protect the T-045 diagnostic and its separation from the matched-budget result."""

from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/annotate/video-v1")
    )
    return import_module("exposure_report")


def test_gaps_preserve_signed_over_recovery(study):
    assert study.gaps(0.75, 0.5, 0.8) == pytest.approx(
        {"original_loss_pp": 25, "recovered_pp": 30, "remaining_loss_pp": -5}
    )


def test_reject_reserved_asset_in_scoring_or_training(study):
    original = study.read_json(study.VERIFY / "report.json")
    ledger = original["ledger"]
    assets = set(original["control"]["per_clip"])
    assert len(study.isolation(ledger, assets)["excluded_test_groups"]) == 5
    with pytest.raises(ValueError, match="split"):
        study.isolation(ledger, assets | {"field-v1-bait-camera"})
    ledger["train"].append("field-v1-bait-camera-00000000")
    with pytest.raises(ValueError, match="split"):
        study.isolation(ledger, assets)


def test_published_comparison(study):
    original = study.read_json(study.VERIFY / "report.json")
    result = study.read_json(study.VERIFY / "exposure.json")
    assert result["original_report_sha256"] == study.checksum(study.VERIFY / "report.json")
    assert result["plan_sha256"] == study.checksum(study.VERIFY / "exposure-plan.md")
    for key in ("train_digest", "val_digest"):
        assert result[key] == original["ledger"][key]
    arms = result["arms"]
    for name, old in (("control", "control"), ("supplement_9", "treatment")):
        prior = original[old]
        assert arms[name]["pooled"] == study.operating(prior["quality"])
        assert arms[name]["checkpoint_sha256"] == prior["checkpoint_sha256"]
        assert arms[name]["per_clip"] == {
            k: study.operating(q) for k, q in prior["per_clip"].items()
        }
    for name, budget in (("control", 270), ("supplement_9", 270), ("supplement_30", 900)):
        arm = arms[name]
        assert arm["optimizer_updates"] == budget == arm["epochs"] * (arm["train_images"] // 4)
        assert arm["reviewed_rows_fingerprint"] == original["control"]["reviewed_rows_fingerprint"]
        assert arm["coverage"] == original["control"]["coverage"]
        assert set(arm["per_clip"]) == set(original["control"]["per_clip"])
        for key in ("matches", "boxes", "empty_false_positives"):
            assert sum(v[key] for v in arm["per_clip"].values()) == arm["pooled"][key]
    for metric in ("ap50", "recall"):
        assert result["pooled_changes"][metric] == study.gaps(
            *(arms[k]["pooled"][metric] for k in ("control", "supplement_9", "supplement_30"))
        )
