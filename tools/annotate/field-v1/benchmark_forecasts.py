"""Fit and benchmark causal two-second forecasts on the frozen field-v1 recordings."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from compare_detectors import (
    CPU_THREADS,
    REVIEW,
    RF_INPUT_SIZE,
    RFDETRDetector,
    frozen_field,
)

from octopus.config import ForecastConfig, PipelineConfig, load_config
from octopus.datasets.manifest import Asset, load_manifest
from octopus.datasets.trajectories import ForecastOrigin, Window, collect, collect_pair
from octopus.datasets.validate import split_snapshot
from octopus.detection.interface import Detector
from octopus.detection.yolo import YoloDetector
from octopus.evaluation.forecasting import errors, mean
from octopus.forecasting.baselines import Baseline
from octopus.forecasting.calibration import calibration_steps
from octopus.forecasting.gru import Learned
from octopus.forecasting.interface import Forecaster
from octopus.forecasting.train import (
    BASELINES,
    fit_gru,
    partition_validation,
    select_forecast_model,
)
from octopus.io import checksum, dataset_path, provenance, read_json, write_json

ROOT = REVIEW.parents[2]


@dataclass
class Clip:
    asset: Asset
    oracle: list[Window]
    deployed: list[Window]
    origins: list[ForecastOrigin]


def groups(assets: list[Asset]) -> list[str]:
    return sorted({asset.recording_group_id for asset in assets})


def validate_partitions(partitions: dict[str, list[Asset]]) -> dict[str, list[str]]:
    split = {name: groups(assets) for name, assets in partitions.items()}
    for (a, left), (b, right) in combinations(split.items(), 2):
        if set(left) & set(right):
            raise ValueError(f"{a} and {b} recording groups overlap")
    return split


def verify_media(root: Path, asset: Asset) -> None:
    if checksum(dataset_path(root, asset.relative_path)) != asset.sha256:
        raise ValueError(f"media checksum mismatch for {asset.asset_id}")


def replay(
    root: Path, assets: list[Asset], config: PipelineConfig, modes: dict, detector: Detector
) -> list[Clip]:
    clips = []
    for asset in assets:
        verify_media(root, asset)
        cv2.setRNGSeed(config.forecast.seed)
        camera = config.camera.model_copy(update={"mode": modes[asset.asset_id]})
        oracle, deployed, origins = collect_pair(
            root, asset, config.model_copy(update={"camera": camera}), detector
        )
        clips.append(Clip(asset, oracle.windows, deployed.windows, origins))
    return clips


def windows(clips: list[Clip], history: str, paired: bool = False) -> list[Window]:
    if history == "deployed":
        return [row for clip in clips for row in clip.deployed]
    if not paired:
        return [row for clip in clips for row in clip.oracle]
    lookup = {row.sample_id: row for clip in clips for row in clip.oracle}
    result = []
    for row in windows(clips, "deployed"):
        counterpart = lookup[row.sample_id]
        if (
            not np.array_equal(row.mask, counterpart.mask)
            or row.moving != counterpart.moving
            or not np.allclose(
                row.target[row.mask] + row.history.positions[-1] / row.diagonal,
                counterpart.target[row.mask]
                + counterpart.history.positions[-1] / counterpart.diagonal,
                rtol=0,
                atol=1e-10,
            )
        ):
            raise ValueError(f"unmatched targets for {row.sample_id}")
        result.append(counterpart)
    return result


def availability(clips: list[Clip], config: ForecastConfig) -> dict:
    entries = [origin for clip in clips for origin in clip.origins]
    oracle = sum(origin.oracle_status == "available" for origin in entries)
    deployed = sum(origin.deployed_status == "available" for origin in entries)
    return {
        "requested": len(entries),
        "oracle_ready": oracle,
        "deployed_ready": deployed,
        "deployed_fraction_of_requested": deployed / len(entries) if entries else None,
        "deployed_fraction_of_oracle_ready": deployed / oracle if oracle else None,
        "deployed_unavailability": dict(
            Counter(o.deployed_status for o in entries if o.deployed_status != "available")
        ),
        "camera_unreliable_reasons": dict(
            Counter(
                o.camera_reason or "unspecified"
                for o in entries
                if o.oracle_status == "camera_unreliable"
            )
        ),
        "oracle_ready_without_targets": sum(
            o.oracle_status == "available" and not o.targets for o in entries
        ),
        "deployed_ready_without_targets": sum(
            o.deployed_status == "available" and not o.targets for o in entries
        ),
        "by_horizon": {
            f"{step / config.sample_rate_hz:g}": {
                "oracle_targets": sum(step in o.targets for o in entries),
                "deployed_targets": sum(
                    step in o.targets and o.deployed_status == "available" for o in entries
                ),
            }
            for step in range(1, config.future_steps + 1)
        },
    }


def scores(
    rows: list[Window],
    residuals: np.ndarray,
    config: ForecastConfig,
    expected_groups: list[str],
    radii: list[float | None] | None = None,
) -> dict:
    diagonal = np.array([row.diagonal for row in rows])[:, None]
    pixels = residuals * diagonal

    def summary(indices: np.ndarray, step: int = config.future_steps - 1) -> dict:
        normalized_ade = residuals[indices, : step + 1]
        pixel_ade = pixels[indices, : step + 1]
        normalized_fde = residuals[indices, step]
        pixel_fde = pixels[indices, step]
        return {
            "ready_origins": int(indices.sum()),
            "scored_origins": int(np.isfinite(normalized_ade).any(axis=1).sum()),
            "target_pairs": int(np.isfinite(normalized_ade).sum()),
            "final_targets": int(np.isfinite(normalized_fde).sum()),
            "ade_normalized": mean(normalized_ade.ravel()),
            "ade_pixels": mean(pixel_ade.ravel()),
            "fde_normalized": mean(normalized_fde),
            "fde_pixels": mean(pixel_fde),
        }

    all_rows = np.ones(len(rows), dtype=bool)
    report = {
        "all": summary(all_rows),
        "stationary": summary(np.array([r.moving is False for r in rows], dtype=bool)),
        "moving": summary(np.array([r.moving is True for r in rows], dtype=bool)),
        "unknown_motion": summary(np.array([r.moving is None for r in rows], dtype=bool)),
        "by_group": {
            group: summary(np.array([r.group == group for r in rows], dtype=bool))
            for group in expected_groups
        },
    }
    if radii is not None:
        report["by_horizon"] = {}
        for step, radius in enumerate(radii):
            finite = np.isfinite(residuals[:, step])
            report["by_horizon"][f"{(step + 1) / config.sample_rate_hz:g}"] = {
                **summary(all_rows, step),
                "radius_normalized": radius,
                "mean_radius_px": mean(diagonal[finite, 0] * radius)
                if radius is not None
                else None,
                "empirical_marginal_coverage": mean(residuals[finite, step] <= radius)
                if radius is not None
                else None,
            }
    return report


def compare(
    models: dict[str, Forecaster],
    clips: list[Clip],
    cfg: ForecastConfig,
    radii: list[float | None] | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    expected = groups([clip.asset for clip in clips])
    deployed, paired_oracle = windows(clips, "deployed"), windows(clips, "oracle", paired=True)
    full_oracle = windows(clips, "oracle")
    deployed_errors = {name: errors(model, deployed, cfg) for name, model in models.items()}
    results = {}
    oracle_radii = [None] * cfg.future_steps if radii is not None else None
    for name, model in models.items():
        runtime = scores(deployed, deployed_errors[name], cfg, expected, radii)
        oracle = scores(
            paired_oracle,
            errors(model, paired_oracle, cfg),
            cfg,
            expected,
            oracle_radii,
        )
        diagnostic = scores(
            full_oracle, errors(model, full_oracle, cfg), cfg, expected, oracle_radii
        )
        deltas = {}
        for metric in ("ade_normalized", "ade_pixels", "fde_normalized", "fde_pixels"):
            a, b = runtime["all"][metric], oracle["all"][metric]
            deltas[metric] = a - b if a is not None and b is not None else None
        results[name] = {
            "deployed": runtime,
            "paired_oracle": oracle,
            "deployed_minus_paired_oracle": deltas,
            "all_oracle": diagnostic,
        }
    return results, deployed_errors


def run(root: Path, pilot_path: Path, rf_path: Path, output: Path) -> dict:
    torch.set_num_threads(CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    benchmark, prepared = frozen_field(root)
    frozen = read_json(REVIEW / "verification/split.json")
    _, assets = load_manifest(root)
    if split_snapshot(assets) != frozen["assets"] or any(
        asset.media_type != "video" or asset.annotation_status != "reviewed" for asset in assets
    ):
        raise ValueError("expected the frozen, reviewed field-v1 assets")
    audited = read_json(REVIEW / "verification/tracking-audit.json")
    detector_comparison = read_json(REVIEW / "verification/detector-comparison.json")
    rf_selection = detector_comparison["selected_for_reserved_evaluation"]
    if rf_selection["run"] != "rf-detr-field":
        raise ValueError("expected T-012 to select the RF-DETR Nano checkpoint")
    checkpoint_hashes = {"pilot": checksum(pilot_path), "rf_detr": checksum(rf_path)}
    if (
        checkpoint_hashes["pilot"] != audited["detector_checkpoint_sha256"]
        or checkpoint_hashes["rf_detr"]
        != detector_comparison["runs"][rf_selection["run"]]["training"]["best_checkpoint_sha256"]
    ):
        raise ValueError("expected the exact T-008 and T-012 checkpoints recorded in the audits")

    pipeline_cfg = ROOT / "configs/pipeline.yaml"
    forecast_cfg = ROOT / "configs/forecast.yaml"
    forecast = load_config(ForecastConfig, forecast_cfg)
    config = load_config(
        PipelineConfig,
        pipeline_cfg,
        {"forecast": forecast.model_dump(), "detector": {"device": "cpu"}},
    )
    if (
        config.tracker.backend != "bytetrack"
        or config.tracker.high_confidence != rf_selection["high_confidence"]
    ):
        raise ValueError("expected the audited ByteTrack backend and RF-DETR operating point")
    roles = {
        "train": [a for a in assets if a.split == "train"],
        "test": [a for a in assets if a.split == "test"],
    }
    dev = [a for a in assets if a.split == "val"]
    roles["selection"], roles["calibration"] = partition_validation(dev, forecast.seed)
    group_roles = validate_partitions(roles)

    entries = {item["asset_id"]: item for item in benchmark["clips"]}
    modes = {}
    for asset in assets:
        if asset.split == "train":
            # The frozen Furvus training asset has documented camera movement.
            modes[asset.asset_id] = "stabilized"
            continue
        entry = entries[asset.asset_id]
        if asset.camera_mode != entry["camera_mode"]:
            raise ValueError(f"camera metadata differs from field-v1 for {asset.asset_id}")
        if asset.split == "val":
            mode = audited["clips"][entry["id"]]["audited_camera_mode"]
        else:
            mode = "static" if entry["camera_mode"] == "static" else "stabilized"
        modes[asset.asset_id] = mode

    rf = RFDETRDetector(rf_path, config.detector.confidence)
    selection = replay(root, roles["selection"], config, modes, rf)
    selection_oracle = windows(selection, "oracle")
    selection_runtime = windows(selection, "deployed")
    window_ade = {
        width: mean(
            errors(
                Baseline(
                    "constant_velocity", forecast.model_copy(update={"velocity_window_s": width})
                ),
                selection_runtime,
                forecast,
            ).ravel()
        )
        for width in sorted({0.4, forecast.velocity_window_s, 1.2})
    }
    valid_choices = [(ade, width) for width, ade in window_ade.items() if ade is not None]
    if not valid_choices:
        raise ValueError("no scored deployment origins for selecting a velocity window")
    _, chosen_cv = min(valid_choices)
    forecast = forecast.model_copy(update={"velocity_window_s": chosen_cv})
    config = config.model_copy(update={"forecast": forecast})

    train_windows = []
    train_counts = Counter()
    for asset in roles["train"]:
        verify_media(root, asset)
        cv2.setRNGSeed(forecast.seed)
        camera = config.camera.model_copy(update={"mode": modes[asset.asset_id]})
        train = collect(root, [asset], config.model_copy(update={"camera": camera}))
        train_windows.extend(train.windows)
        train_counts.update(train.origins)
    output.mkdir(parents=True, exist_ok=True)
    path = fit_gru(train_windows, selection_oracle, output, config, prepared.name, False)
    models: dict[str, Forecaster] = {name: Baseline(name, forecast) for name in BASELINES}
    models["gru"] = Learned(path, forecast, "cpu")
    scores_dev, residuals = compare(models, selection, forecast)
    decision = select_forecast_model(selection_runtime, residuals, forecast)
    name = decision["model"]
    write_json(output / "selection.json", {**decision, "groups": group_roles["selection"]})

    calibration = replay(root, roles["calibration"], config, modes, rf)
    cal_rows = windows(calibration, "deployed")
    radii, steps = calibration_steps(cal_rows, errors(models[name], cal_rows, forecast), forecast)
    cal = {
        "status": "available" if any(radius is not None for radius in radii) else "unavailable",
        "nominal_marginal_coverage": forecast.nominal_coverage,
        "minimum_independent_groups": forecast.minimum_calibration_groups,
        "minimum_samples_per_horizon": forecast.minimum_calibration_samples,
        "shared_upstream_detector_selection_groups": group_roles["calibration"],
        "group_pool_shortfall": max(
            0, forecast.minimum_calibration_groups - len(group_roles["calibration"])
        ),
        "horizons": [
            {**step, "radius_normalized": radius} for step, radius in zip(steps, radii, strict=True)
        ],
    }
    write_json(output / "calibration.json", cal)

    test = replay(root, roles["test"], config, modes, rf)
    scores_test, _ = compare({name: models[name]}, test, forecast, radii)
    pilot = replay(root, dev, config, modes, YoloDetector(pilot_path, config.detector))
    stages = {
        "selection": selection,
        "calibration": calibration,
        "test": test,
        "pilot_development": pilot,
    }
    requested = {
        stage: {c.asset.asset_id: [asdict(origin) for origin in c.origins] for c in clips}
        for stage, clips in stages.items()
    }
    write_json(output / "requested-origins.json", requested)
    epochs = read_json(output / "epochs.json")
    report = {
        "schema_version": 1,
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": frozen["fingerprint"],
        "prepared_fingerprint": prepared.name,
        "checkpoints": {**checkpoint_hashes, "gru": checksum(path)},
        "configuration_files_sha256": {p.name: checksum(p) for p in (pipeline_cfg, forecast_cfg)},
        "resolved_configuration": config.model_dump(mode="json"),
        "rf_detr_inference": {
            "input_size": RF_INPUT_SIZE,
            "score_floor": config.detector.confidence,
            "transformers": version("transformers"),
        },
        "cpu_threads": CPU_THREADS,
        "opencv_threads": 1,
        "camera_modes": modes,
        "recording_groups": group_roles,
        "detector_checkpoint_selection_groups": groups(dev),
        "requested_origins_sha256": checksum(output / "requested-origins.json"),
        "causal_histories_checked": sum(
            (origin["latest_oracle_observation_s"] is not None)
            + (origin["latest_deployed_observation_s"] is not None)
            for clips in requested.values()
            for origins in clips.values()
            for origin in origins
        ),
        "training": {
            **dict(train_counts),
            "scored_origins": sum(bool(row.mask.any()) for row in train_windows),
            "checkpoint_validation_scored_origins": sum(
                bool(row.mask.any()) for row in selection_oracle
            ),
            "epochs": len(epochs),
            "best_epoch": min(epochs, key=lambda row: row["val_loss"]),
        },
        "availability": {
            stage: {
                **availability(clips, forecast),
                "by_group": {
                    c.asset.recording_group_id: availability([c], forecast) for c in clips
                },
            }
            for stage, clips in stages.items()
        },
        "selection": {
            **decision,
            "constant_velocity_window_ade_normalized": window_ade,
            "scores": scores_dev,
        },
        "calibration": cal,
        "test": scores_test[name],
        "dependency_versions": provenance()["dependencies"],
    }
    write_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pilot-checkpoint", type=Path, required=True)
    parser.add_argument("--rf-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.pilot_checkpoint, args.rf_checkpoint, args.output)
    print(args.output / "report.json")


if __name__ == "__main__":
    main()
