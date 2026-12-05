"""One real backend training epoch on synthetic data to exercise the adapter contract."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from octopus.config import DetectorConfig
from octopus.datasets.acquire import acquire
from octopus.datasets.convert import import_labels
from octopus.datasets.manifest import Annotation, Labels
from octopus.datasets.split import prepare
from octopus.detection.train import train_detector
from octopus.detection.yolo import YoloDetector
from octopus.io import write_json


@pytest.mark.training
def test_detector_train_checkpoint_and_inference(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("libreyolo")
    torch.set_num_threads(2)
    incoming = tmp_path / "labels"
    incoming.mkdir()
    entries = []
    for i in range(12):
        asset_id = f"synthetic-{i}"
        image = np.random.default_rng(i).integers(0, 100, (128, 160, 3), dtype=np.uint8)
        x = 20 + i
        cv2.rectangle(image, (x, 30), (x + 40, 70), (0, 20, 200), -1)
        path = tmp_path / f"{asset_id}.png"
        assert cv2.imwrite(str(path), image)
        entries.append(
            {
                "asset_id": asset_id,
                "recording_group_id": f"group-{i // 4}",
                "reference": path.name,
                "media_type": "image",
            }
        )
        labels = Labels(
            asset_id=asset_id,
            reviewed_by="synthetic test",
            exhaustive=True,
            reviewed_ranges=[(0, 0)],
            annotations=[
                Annotation(frame_index=0, timestamp_s=0, track_id=0, bbox_xyxy=(x, 30, x + 40, 70)),
            ],
        )
        write_json(incoming / f"{asset_id}.json", labels.model_dump(mode="json"))
    config = tmp_path / "sources.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "sources": [
                    {
                        "source_id": "synthetic",
                        "reference": "synthetic test only",
                        "creator": "test fixture",
                        "version": "1",
                        "license": "synthetic test only",
                        "attribution": "test fixture",
                        "permitted_uses": ["training", "evaluation"],
                        "access": "local",
                        "status": "verified",
                        "notes": "synthetic geometry",
                        "assets": entries,
                    }
                ],
            }
        )
    )
    root = tmp_path / "dataset"
    acquire(config, root)
    import_labels(incoming, root)
    prepare(root, 42, 1)
    detector_config = DetectorConfig.model_validate(
        {
            "pretrained": False,
            "input_size": 128,
            "batch_size": 2,
            "device": "cpu",
            "max_epochs": 1,
            "patience": 1,
        }
    )
    output = tmp_path / "detector"
    report = train_detector(root, output, detector_config, None)
    assert report["status"] == "finished"
    model = YoloDetector(output / "best.pt", detector_config)
    assert all(d.class_name == "octopus" for d in model.detect_image(image))
    assert (output / "last.pt").is_file()


@pytest.mark.real
def test_opt_in_licensed_video_and_detector(tmp_path):
    source = os.environ.get("OCTOPUS_REAL_VIDEO")
    checkpoint = os.environ.get("OCTOPUS_REAL_CHECKPOINT")
    if not source or not checkpoint:
        pytest.skip("set OCTOPUS_REAL_VIDEO and OCTOPUS_REAL_CHECKPOINT for the licensed real test")
    from octopus.config import PipelineConfig
    from octopus.forecasting.baselines import Baseline
    from octopus.io import read_json
    from octopus.pipeline import Pipeline, process_video

    config = PipelineConfig.model_validate({"detector": {"device": "cpu"}})
    detector = YoloDetector(Path(checkpoint), config.detector)
    model = Baseline("constant_velocity", config.forecast)
    pipeline = Pipeline(config, detector, model)
    run = process_video(
        Path(source), tmp_path / "outputs", pipeline, {"device": detector.device}, True
    )
    summary = read_json(run / "summary.json")
    assert summary["frames_processed"] > 0
    assert summary["rendered_video"]["frames"] == summary["frames_processed"]
