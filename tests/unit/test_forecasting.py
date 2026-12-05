from collections import deque

import numpy as np
import pytest

from octopus.config import ForecastConfig, PipelineConfig
from octopus.forecasting.baselines import Baseline, features
from octopus.forecasting.calibration import load_calibration, load_selection
from octopus.forecasting.train import contract
from octopus.io import fingerprint, write_json
from octopus.tracking.history import Observation, sample
from octopus.types import Forecast, ForecastStep, Uncertainty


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
