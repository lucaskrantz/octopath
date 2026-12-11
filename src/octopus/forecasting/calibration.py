from pathlib import Path

import numpy as np

from octopus.config import ForecastConfig, PipelineConfig
from octopus.datasets.manifest import load_manifest
from octopus.datasets.trajectories import Window, collect
from octopus.datasets.validate import require_ready
from octopus.detection.family import build_detector
from octopus.detection.yolo import resolve_device
from octopus.evaluation.forecasting import errors
from octopus.forecasting.baselines import Baseline
from octopus.forecasting.interface import Forecaster
from octopus.forecasting.train import BASELINES, check_detector_data, contract
from octopus.io import checksum, dataset_path, fingerprint, provenance, read_json, write_json


def load_selection(
    directory: Path, config: PipelineConfig, detector_sha: str
) -> tuple[Forecaster, PipelineConfig, dict]:
    manifest = read_json(directory / "selection.json")
    if manifest.get("schema_version") != 1 or manifest.get("detector_sha256") != detector_sha:
        raise ValueError("forecaster selection schema or detector checkpoint hash is incompatible")
    if config.tracker.model_dump(exclude={"backend"}) != {
        k: v for k, v in manifest["tracker"].items() if k != "backend"
    }:
        raise ValueError("pipeline tracker settings differ from selected configuration")
    for key, value in manifest["detector_settings"].items():
        if getattr(config.detector, key) != value:
            raise ValueError(f"pipeline detector {key} differs from selected configuration")
    requested = contract(config)
    trained = manifest["forecast_contract"]
    for field in requested.keys() - {"velocity_window_s"}:
        if requested[field] != trained[field]:
            raise ValueError(f"forecast setting {field} differs from selected configuration")
    config = PipelineConfig.model_validate(
        {
            **config.model_dump(mode="json"),
            "tracker": manifest["tracker"],
            "forecast": {**config.forecast.model_dump(), **trained},
        }
    )
    model = manifest["model"]
    if model in BASELINES:
        return Baseline(model, config.forecast), config, manifest
    if model != "gru" or not manifest["checkpoint"]:
        raise ValueError("selection does not identify a supported forecast estimator")
    path = dataset_path(directory, manifest["checkpoint"])
    if not path.is_file():
        raise FileNotFoundError(f"selected GRU checkpoint missing: {path}")
    if checksum(path) != manifest["checkpoint_sha256"]:
        raise ValueError("selected GRU checkpoint checksum mismatch")
    from octopus.forecasting.gru import Learned

    return Learned(path, config.forecast, resolve_device(config.forecast.device)), config, manifest


def load_calibration(path: Path, selection: dict, config: PipelineConfig) -> dict:
    if path.is_dir():
        path = path / "calibration.json"
    result = read_json(path)
    config_matches = config.camera.model_dump(mode="json") == selection["camera"]
    if (
        result.get("schema_version") != 1
        or result["selection_fingerprint"] != fingerprint(selection)
        or not config_matches
        or len(result["radii_normalized"]) != config.forecast.future_steps
    ):
        raise ValueError(
            "calibration is incompatible with model selection, camera policy or forecast grid"
        )
    if any(
        radius is not None and (not np.isfinite(radius) or radius < 0)
        for radius in result["radii_normalized"]
    ):
        raise ValueError("calibration has invalid radii")
    return result


def calibrate(
    root: Path, checkpoint: Path, directory: Path, output: Path, config: PipelineConfig
) -> dict:
    data_hash = require_ready(root, ("train", "val", "test"))
    check_detector_data(checkpoint, data_hash)
    model, config, manifest = load_selection(directory, config, checksum(checkpoint))
    if (
        manifest["data_fingerprint"] != data_hash
        or config.camera.model_dump(mode="json") != manifest["camera"]
    ):
        raise ValueError("calibration needs the selected data fingerprint and camera policy")
    _, assets = load_manifest(root)
    calibration_groups = set(manifest["calibration_groups"])
    if calibration_groups & set(manifest["selection_groups"]):
        raise ValueError("calibration and model-selection groups overlap")
    reserved = [
        a for a in assets if a.split == "val" and a.recording_group_id in calibration_groups
    ]
    detector = build_detector(checkpoint, config.detector)
    cohort = collect(root, reserved, config, detector)
    cfg = config.forecast
    radii, steps = calibration_steps(cohort.windows, errors(model, cohort.windows, cfg), cfg)
    selection_fingerprint = fingerprint(manifest)
    payload = {
        "schema_version": 1,
        "selection_fingerprint": selection_fingerprint,
        "data_fingerprint": data_hash,
        "status": "available" if any(r is not None for r in radii) else "unavailable",
        "nominal_coverage": cfg.nominal_coverage,
        "method": "empirical marginal radial error quantile",
        "reason": None
        if any(r is not None for r in radii)
        else "insufficient independent calibration groups or targets",
        "radii_normalized": radii,
        "horizons": steps,
        "calibration_id": "cal-"
        + fingerprint([selection_fingerprint, cfg.nominal_coverage, radii, steps])[:16],
        **provenance(),
    }
    write_json(output / "calibration.json", payload)
    return payload


def calibration_steps(
    rows: list[Window], residuals: np.ndarray, cfg: ForecastConfig
) -> tuple[list[float | None], list[dict]]:
    radii, steps = [], []
    for i in range(cfg.future_steps):
        valid = np.isfinite(residuals[:, i])
        grouped = {row.group for row, keep in zip(rows, valid, strict=True) if keep}
        n = int(valid.sum())
        r = None
        if n >= cfg.minimum_calibration_samples and len(grouped) >= cfg.minimum_calibration_groups:
            radius = np.quantile(residuals[valid, i], cfg.nominal_coverage, method="higher")
            r = float(radius)
        radii.append(r)
        steps.append(
            {
                "dt_s": (i + 1) / cfg.sample_rate_hz,
                "sample_count": n,
                "independent_groups": len(grouped),
                "groups_with_residuals": sorted(grouped),
                "sample_shortfall": max(0, cfg.minimum_calibration_samples - n),
                "group_shortfall": max(0, cfg.minimum_calibration_groups - len(grouped)),
                "validation_coverage": float((residuals[valid, i] <= r).mean())
                if r is not None
                else None,
            }
        )
    return radii, steps
