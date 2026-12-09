"""Dataset and evaluation contracts with synthetic media."""

import cv2
import numpy as np
import pytest
import yaml

from octopus.datasets.acquire import acquire
from octopus.datasets.convert import import_labels
from octopus.datasets.manifest import Annotation, Labels, load_manifest, save_rows
from octopus.datasets.split import prepare
from octopus.datasets.validate import require_ready, validate
from octopus.evaluation.detection import detection_metrics
from octopus.evaluation.tracking import MOTSequence, mot_metrics
from octopus.io import checksum, dataset_path, read_json, write_json
from octopus.types import Detection
from octopus.video.decode import Decoder


def test_local_source_prepare_and_duplicates(tmp_path):
    root, incoming = tmp_path / "data", tmp_path / "incoming"
    incoming.mkdir()
    entries = []
    for i in range(3):
        path = tmp_path / f"source-{i}.png"
        assert cv2.imwrite(
            str(path), np.random.default_rng(i).integers(0, 256, (40, 60, 3), dtype=np.uint8)
        )
        entries.append(
            {
                "asset_id": f"test-{i}",
                "recording_group_id": f"test-group-{i}",
                "reference": path.name,
                "media_type": "image",
            }
        )
        labels = Labels(
            asset_id=f"test-{i}",
            reviewed_by="synthetic test",
            exhaustive=True,
            reviewed_ranges=[(0, 0)],
            annotations=[
                Annotation(frame_index=0, timestamp_s=0, track_id=0, bbox_xyxy=(2, 4, 30, 35))
            ],
        )
        write_json(incoming / f"test-{i}.json", labels.model_dump(mode="json"))
    config = tmp_path / "sources.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "sources": [
                    {
                        "source_id": "test",
                        "reference": "synthetic fixtures",
                        "creator": "test",
                        "version": "test-1",
                        "license": "synthetic test fixture",
                        "attribution": "generated",
                        "permitted_uses": ["training", "evaluation"],
                        "access": "local",
                        "status": "verified",
                        "notes": "temporary",
                        "assets": entries,
                    }
                ],
            }
        )
    )
    report = acquire(config, root)
    assert len(report["review_queue"]) == 3
    assert import_labels(incoming, root) == 3
    assert not validate(root)["errors"]
    frozen = prepare(root, 42, 1)
    assert require_ready(root, ("train", "val", "test"))
    assert prepare(root, 42, 1) == frozen
    with pytest.raises(ValueError, match="frozen"):
        prepare(root, 42, 2)
    manifest = read_json(root / "manifests" / "prepared.json")
    prepared = dataset_path(root, manifest["path"])
    assert len(list(prepared.glob("labels/*/*.txt"))) == 3
    _, assets = load_manifest(root)
    assert assets[0].sha256 == checksum(dataset_path(root, assets[0].relative_path))
    assets[1].recording_group_id = assets[0].recording_group_id
    save_rows(root, "media", assets)
    assert any("crosses splits" in error for error in validate(root, True)["errors"])
    assert "frozen split" in " ".join(validate(root, True)["errors"])
    with pytest.raises(ValueError, match="inside dataset"):
        dataset_path(root, "../../other")


def test_cvat_pts_and_review(tmp_path, synthetic_video):
    from octopus.datasets.acquire import media_info
    from octopus.datasets.convert import import_cvat
    from octopus.datasets.manifest import Asset

    asset = Asset(
        asset_id="synthetic",
        source_id="test",
        recording_group_id="test",
        video_id="test",
        relative_path=synthetic_video.name,
        sha256=checksum(synthetic_video),
        size_bytes=synthetic_video.stat().st_size,
        media_type="video",
        license_status="verified",
        **media_info(synthetic_video, "video"),
    )
    cvat = tmp_path / "synthetic.xml"
    cvat.write_text(
        "<annotations><track id='0' label='Octopus'>"
        "<box frame='2' xtl='2' ytl='5' xbr='20' ybr='30' occluded='1'/>"
        "<box frame='3' outside='1'/>"
        "</track></annotations>"
    )
    write_json(
        cvat.with_suffix(".review.json"),
        {"reviewed_by": "test", "exhaustive": True, "reviewed_ranges": [[0, 3]]},
    )
    labels = import_cvat(cvat, tmp_path, asset)
    assert len(labels.annotations) == 1
    assert labels.annotations[0].timestamp_s == list(Decoder(synthetic_video))[2].timestamp
    assert labels.annotations[0].occluded


def test_acquire_fills_unknown_camera_mode_on_existing_video(tmp_path, synthetic_video):
    root = tmp_path / "data"
    config = tmp_path / "sources.yaml"
    entry = {
        "asset_id": "video",
        "recording_group_id": "group",
        "reference": synthetic_video.name,
        "media_type": "video",
    }
    spec = {
        "schema_version": 1,
        "sources": [
            {
                "source_id": "test",
                "reference": "synthetic fixtures",
                "creator": "test",
                "version": "test-1",
                "license": "synthetic test fixture",
                "attribution": "generated",
                "permitted_uses": ["training"],
                "access": "local",
                "status": "verified",
                "notes": "temporary",
                "assets": [entry],
            },
        ],
    }
    config.write_text(yaml.safe_dump(spec))
    assert acquire(config, root)["acquired"] == ["video"]
    before = load_manifest(root)[1][0].model_dump()
    assert before["camera_mode"] == "unknown"
    synthetic_video.unlink()

    entry["camera_mode"] = "static"
    config.write_text(yaml.safe_dump(spec))
    assert acquire(config, root)["acquired"] == []
    after = {**before, "camera_mode": "static"}
    assert load_manifest(root)[1][0].model_dump() == after

    entry["camera_mode"] = "moving"
    config.write_text(yaml.safe_dump(spec))
    assert acquire(config, root)["acquired"] == []
    assert load_manifest(root)[1][0].model_dump() == after


def test_detection_and_mot_metrics():
    pytest.importorskip("trackeval")
    box = (0.0, 0.0, 20.0, 20.0)
    other = (30.0, 0.0, 50.0, 20.0)
    predictions = [
        [Detection(detection_id=0, confidence=0.9, bbox_xyxy=box)],
        [Detection(detection_id=0, confidence=0.7, bbox_xyxy=other)],
    ]
    scores = detection_metrics([{"boxes": [box]}, {"boxes": []}], predictions)
    assert scores["map50"] == 1
    assert scores["precision"] == 0.5
    sequence = MOTSequence()
    assert sequence.add(0, 0, {0: box}, {1: box}, []) == {0: 1}
    sequence.add(1, 0.2, {0: box}, {1: box, 2: other}, [other])
    metrics = mot_metrics({"test": sequence})
    assert metrics["idf1"] == 1
    assert metrics["hota"] == 1

    sequence.add(2, 0.4, {0: box}, {3: box}, [])
    switched = mot_metrics({"test": sequence})
    assert switched["deta"] == 1
    assert 0 < switched["assa"] < switched["deta"]


def test_cli_missing_input(tmp_path):
    import subprocess
    import sys

    from octopus.cli import main

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            main.__module__,
            "process",
            "--input",
            "missing.mp4",
            "--output",
            str(tmp_path),
            "--detector",
            "missing.pt",
            "--forecast-model",
            "stationary",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "input video missing" in result.stderr
