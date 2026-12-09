from collections import deque
from fractions import Fraction

import numpy as np
import pytest

from octopus.config import CameraConfig, ForecastConfig, PipelineConfig
from octopus.datasets import trajectories
from octopus.datasets.manifest import Annotation, Asset, Labels
from octopus.forecasting.baselines import Baseline, features
from octopus.forecasting.calibration import calibration_steps, load_calibration, load_selection
from octopus.forecasting.train import contract
from octopus.io import fingerprint, write_json
from octopus.tracking.history import Observation, sample
from octopus.types import Detection, Forecast, ForecastStep, Uncertainty, VideoFrame


def test_calibration_exact_selection_and_contract(tmp_path):
    config = PipelineConfig()
    selection = {
        "schema_version": 1,
        "model": "stationary",
        "detector_sha256": "test",
        "forecast_contract": contract(config),
        "camera": config.camera.model_dump(),
        "tracker": config.tracker.model_dump(),
        "detector_settings": {},
    }
    write_json(tmp_path / "selection.json", selection)
    model, _, loaded = load_selection(tmp_path, config, "test")
    assert model.model_id == "stationary"
    calibration = {
        "schema_version": 1,
        "selection_fingerprint": fingerprint(loaded),
        "radii_normalized": [None] * 10,
    }
    write_json(tmp_path / "calibration.json", calibration)
    assert load_calibration(tmp_path, loaded, config) == calibration
    with pytest.raises(ValueError, match="incompatible"):
        load_calibration(tmp_path, loaded | {"model": "kalman"}, config)
    with pytest.raises(ValueError, match="detector"):
        load_selection(tmp_path, config, "other")
    write_json(
        tmp_path / "selection.json", selection | {"model": "gru", "checkpoint": "missing.pt"}
    )
    with pytest.raises(FileNotFoundError, match="GRU"):
        load_selection(tmp_path, config, "test")
    with pytest.raises(ValueError, match="uncalibrated"):
        Forecast(
            model_id="stationary",
            origin_timestamp_s=4.0,
            reference_id="test",
            sample_rate_hz=5,
            horizon_s=0.2,
            uncertainty=Uncertainty(status="unavailable"),
            steps=[
                ForecastStep(
                    dt_s=0.2,
                    target_timestamp_s=4.2,
                    reference_xy=(0, 0),
                    projected_image_xy=None,
                    uncertainty_radius_reference_px=4,
                )
            ],
        )


def test_gru_round_trip_and_masked_loss(tmp_path):
    torch = pytest.importorskip("torch")
    from octopus.forecasting.gru import GRU, Learned, architecture, masked_loss

    cfg = ForecastConfig()
    points = deque(Observation(i / 5, (i, i * 2), (10, 10)) for i in range(11))
    history = sample(points, 2, cfg)
    model = GRU(cfg)
    prior = Baseline("constant_velocity", cfg).predict(history, 100)
    output = model(
        torch.tensor(features(history, 100)[None]), torch.tensor(prior[None], dtype=torch.float32)
    )
    assert output.shape == (1, 10, 2)
    mask = torch.tensor([[True] * 9 + [False]])
    target = output.detach().clone()
    target[0, -1] = torch.nan
    assert masked_loss(output, target, mask).item() == 0
    checkpoint = tmp_path / "gru.pt"
    torch.save({"architecture": architecture(cfg), "state_dict": model.state_dict()}, checkpoint)
    result = Learned(checkpoint, cfg, "cpu").predict(history, 100)
    np.testing.assert_allclose(result, output.detach().numpy()[0])


def test_paired_histories_are_causal_and_rewarm_after_a_detection_gap(monkeypatch, tmp_path):
    asset = Asset(
        asset_id="field-clip",
        source_id="source",
        recording_group_id="recording",
        relative_path="clip.mp4",
        sha256="0" * 64,
        size_bytes=1,
        media_type="video",
        width=160,
        height=96,
        annotation_status="reviewed",
        license_status="verified",
    )
    image = np.zeros((96, 160, 3), dtype=np.uint8)
    frames = [VideoFrame(i, i, Fraction(1, 5), None, image) for i in range(45)]
    labels = Labels(
        asset_id=asset.asset_id,
        reviewed_ranges=[(0, 44)],
        annotations=[
            Annotation(
                frame_index=f.index,
                timestamp_s=f.timestamp,
                track_id=1,
                bbox_xyxy=(12 + f.index, 16, 42 + f.index, 36),
            )
            for f in frames
        ],
    )

    class Detector:
        def detect(self, frame):
            i = frame.index
            if i in {24, 25}:
                return []
            return [Detection(detection_id=0, confidence=0.9, bbox_xyxy=(15 + i, 16, 45 + i, 36))]

    cfg = PipelineConfig(camera=CameraConfig(mode="static"))
    monkeypatch.setattr(trajectories, "read_labels", lambda *_: labels)
    monkeypatch.setattr(trajectories, "Decoder", lambda _: iter(frames[:13]))
    _, prefix, _ = trajectories.collect_pair(tmp_path, asset, cfg, Detector())

    monkeypatch.setattr(trajectories, "Decoder", lambda _: iter(frames))
    oracle, deployed, requests = trajectories.collect_pair(tmp_path, asset, cfg, Detector())
    assert len(prefix.windows) == 1
    before = prefix.windows[0]
    after = deployed.windows[0]
    reviewed = next(row for row in oracle.windows if row.sample_id == after.sample_id)
    assert before.sample_id == after.sample_id == reviewed.sample_id
    assert before.history.observations == after.history.observations
    assert after.history.observations[-1].timestamp == after.origin_timestamp == 2.4
    assert not before.mask.any()
    assert after.mask.all()
    np.testing.assert_array_equal(after.mask, reviewed.mask)
    np.testing.assert_allclose(
        after.target + after.history.positions[-1] / after.diagonal,
        reviewed.target + reviewed.history.positions[-1] / reviewed.diagonal,
    )
    status = {origin.frame_index: origin.deployed_status for origin in requests}
    assert status[24] == status[25] == "missing_detection"
    assert status[26] == "identity_warmup"
    assert status[36] == "available"


def test_calibration_keeps_radii_null_with_repeated_samples_from_one_group():
    from types import SimpleNamespace

    config = ForecastConfig()
    rows = [SimpleNamespace(group="one_recording")] * 40
    radii, steps = calibration_steps(rows, np.zeros((len(rows), config.future_steps)), config)
    assert radii == [None] * config.future_steps
    assert all(step["sample_count"] == 40 and step["independent_groups"] == 1 for step in steps)
    assert all(step["sample_shortfall"] == 0 and step["group_shortfall"] == 4 for step in steps)
