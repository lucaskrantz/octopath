"""Detector-family resolution for checkpoints whose model_family is not the configured kind."""

from pathlib import Path

import pytest

from octopus.config import DetectorConfig
from octopus.detection.family import build_detector, checkpoint_family


class FakeDetector:
    """Stand-in that records the constructor call instead of loading libreyolo."""

    loaded: list[tuple[Path, DetectorConfig]] = []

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
        "octopus.detection.family.checkpoint_family", lambda path: trained["family"]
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
    monkeypatch.setattr("octopus.detection.family.checkpoint_family", lambda path: "rfdetr")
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
    monkeypatch.setattr("octopus.detection.family.checkpoint_family", lambda path: None)

    with pytest.raises(ValueError) as error:
        build_detector(checkpoint, DetectorConfig(model="yolox-nano"))

    message = str(error.value)
    assert "model_family='rfdetr'" in message
    assert "detector.model is 'yolox-nano'" in message
    assert "--detector-model rfdetr-nano" in message


def test_checkpoint_family_reads_libreyolo_training_metadata(tmp_path):
    torch = pytest.importorskip("torch")
    trained = tmp_path / "trained.pt"
    torch.save({"model_family": "rfdetr", "nc": 1, "names": {0: "octopus"}}, trained)
    assert checkpoint_family(trained) == "rfdetr"

    upstream = tmp_path / "upstream.pth"
    torch.save({"model": {}, "optimizer": {}}, upstream)
    assert checkpoint_family(upstream) is None
