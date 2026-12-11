"""Detector-family and input-size resolution for checkpoints whose record may disagree."""

import warnings
from pathlib import Path

import pytest

from octopus.config import DetectorConfig
from octopus.detection.family import CheckpointRecord, build_detector, checkpoint_record


class FakeDetector:
    """Stand-in that records the constructor call instead of loading libreyolo."""

    loaded: list[tuple[Path, DetectorConfig]] = []
    checkpoint_input_size: int | None = None

    def __init__(self, path: Path, config: DetectorConfig):
        self.path = path
        self.config = config
        FakeDetector.loaded.append((path, config))

    def detect(self, frame):
        return []


class OtherFakeDetector(FakeDetector):
    pass


def test_resolved_family_selects_the_detector(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"stub")
    monkeypatch.setattr("octopus.detection.family.RFDETRDetector", FakeDetector)
    monkeypatch.setattr("octopus.detection.family.YoloDetector", OtherFakeDetector)
    trained = {"family": "rfdetr"}
    monkeypatch.setattr(
        "octopus.detection.family.checkpoint_record",
        lambda path: CheckpointRecord(trained["family"], None),
    )

    rfdetr = build_detector(checkpoint, DetectorConfig(model="rfdetr-nano"))

    assert isinstance(rfdetr, FakeDetector)
    assert not isinstance(rfdetr, OtherFakeDetector)
    assert rfdetr.path == checkpoint.resolve()
    assert rfdetr.config.model == "rfdetr-nano"

    trained["family"] = "yolox"
    yolox = build_detector(checkpoint, DetectorConfig(model="yolox-nano"))

    assert isinstance(yolox, OtherFakeDetector)


def test_mismatched_family_names_the_change(tmp_path, monkeypatch):
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"stub")
    monkeypatch.setattr("octopus.detection.family.RFDETRDetector", FakeDetector)
    monkeypatch.setattr("octopus.detection.family.YoloDetector", OtherFakeDetector)
    monkeypatch.setattr(
        "octopus.detection.family.checkpoint_record",
        lambda path: CheckpointRecord("rfdetr", 384),
    )
    FakeDetector.loaded.clear()
    OtherFakeDetector.loaded.clear()

    with pytest.raises(ValueError) as error:
        build_detector(checkpoint, DetectorConfig(model="yolox-nano"))

    message = str(error.value)
    assert "model_family='rfdetr'" in message
    assert "detector.model is 'yolox-nano'" in message
    assert "detector.model to 'rfdetr-nano'" in message
    assert "--detector-model rfdetr-nano" in message
    assert not FakeDetector.loaded and not OtherFakeDetector.loaded


def test_loader_family_error_becomes_the_actionable_message(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"stub")

    def rejected(path: Path, config: DetectorConfig):
        raise RuntimeError(
            "Checkpoint was trained with model_family='rfdetr' but is being loaded into 'yolox'."
        )

    monkeypatch.setattr("octopus.detection.family.YoloDetector", rejected)
    monkeypatch.setattr(
        "octopus.detection.family.checkpoint_record", lambda path: CheckpointRecord(None, None)
    )

    with pytest.raises(ValueError) as error:
        build_detector(checkpoint, DetectorConfig(model="yolox-nano"))

    message = str(error.value)
    assert "model_family='rfdetr'" in message
    assert "detector.model is 'yolox-nano'" in message
    assert "--detector-model rfdetr-nano" in message


def test_checkpoint_record_reads_libreyolo_training_metadata(tmp_path):
    torch = pytest.importorskip("torch")
    trained = tmp_path / "trained.pt"
    torch.save({"model_family": "rfdetr", "nc": 1, "names": {0: "octopus"}, "imgsz": 384}, trained)
    assert checkpoint_record(trained) == CheckpointRecord("rfdetr", 384)

    upstream = tmp_path / "upstream.pth"
    torch.save({"model": {}, "optimizer": {}}, upstream)
    assert checkpoint_record(upstream) == CheckpointRecord(None, None)


def test_checkpoint_record_reads_upstream_rfdetr_args(tmp_path):
    torch = pytest.importorskip("torch")
    upstream = tmp_path / "rf-detr-nano.pth"
    torch.save({"model": {}, "args": {"resolution": 384}}, upstream)
    assert checkpoint_record(upstream) == CheckpointRecord(None, 384)


def test_family_defaults_resolve_the_published_input_size():
    assert DetectorConfig().input_size == 416
    assert DetectorConfig(model="yolox-nano").input_size == 416
    assert DetectorConfig(model="rfdetr-nano").input_size == 384
    assert DetectorConfig(model="rfdetr-nano", input_size=416).input_size == 416


def test_build_detector_records_the_checkpoint_input_size(tmp_path, monkeypatch):
    checkpoint = tmp_path / "match.pt"
    checkpoint.write_bytes(b"stub")
    monkeypatch.setattr("octopus.detection.family.RFDETRDetector", FakeDetector)
    monkeypatch.setattr(
        "octopus.detection.family.checkpoint_record",
        lambda path: CheckpointRecord("rfdetr", 384),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detector = build_detector(checkpoint, DetectorConfig(model="rfdetr-nano"))

    assert detector.checkpoint_input_size == 384
    assert detector.config.input_size == 384


def test_build_detector_reports_a_configured_input_size_that_disagrees(tmp_path, monkeypatch):
    checkpoint = tmp_path / "mismatch.pt"
    checkpoint.write_bytes(b"stub")
    monkeypatch.setattr("octopus.detection.family.RFDETRDetector", FakeDetector)
    monkeypatch.setattr(
        "octopus.detection.family.checkpoint_record",
        lambda path: CheckpointRecord("rfdetr", 384),
    )

    with pytest.warns(UserWarning, match="records 384-pixel training inputs"):
        detector = build_detector(checkpoint, DetectorConfig(model="rfdetr-nano", input_size=416))

    assert detector.checkpoint_input_size == 384
    assert detector.config.input_size == 416


def test_cli_metadata_records_the_resolved_detector_input_size(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from octopus.cli import parser, runtime

    config = tmp_path / "pipeline.yaml"
    config.write_text("detector:\n  model: rfdetr-nano\n")
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_text("stub")
    loaded = SimpleNamespace(device="cpu", checkpoint_sha256="digest", checkpoint_input_size=384)
    monkeypatch.setattr("octopus.cli.build_detector", lambda path, cfg: loaded)
    monkeypatch.setattr(
        "octopus.cli.Baseline", lambda model, forecast: SimpleNamespace(model_id=model)
    )
    args = parser().parse_args(
        [
            "process",
            "--input",
            str(tmp_path / "clip.ogv"),
            "--output",
            str(tmp_path / "out"),
            "--detector",
            str(checkpoint),
            "--forecast-model",
            "stationary",
            "--config",
            str(config),
        ]
    )

    _, metadata = runtime(args)

    assert metadata["detector"]["input_size"] == 384
    assert metadata["detector"]["checkpoint_input_size"] == 384
    assert metadata["detector"]["checkpoint_sha256"] == "digest"


def test_field_v1_report_evidence_uses_the_resolved_rfdetr_input_size():
    import json

    evidence = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "tools/annotate/field-v1/verification/real-inference-demo.json"
        ).read_text()
    )

    assert evidence["fit"]["detector"] == "rf-detr-nano"
    assert evidence["fit"]["input_size"] == DetectorConfig(model="rfdetr-nano").input_size
