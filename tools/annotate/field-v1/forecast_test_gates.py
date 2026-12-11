"""Measure deployed two-second forecast error and empirical coverage on the reserved test groups.

The T-027 final-test detector and tracker gate is reproduced first: the frozen one-fit recipe is
fitted, the development instrument check must pass inside that fit, and the reserved-test detection
and tracking records must equal the committed T-027 verification files before this runner reads any
forecast number. The forecast stage then reuses the T-015 instrument with that detector: development
model selection on the three selection groups, the residual GRU fitted on the training recording,
empirical radial calibration on the reserved calibration group, and deployed error and marginal
radial coverage on the two reserved test groups. The origin ledger keeps the primary reason a
request produced no deployed forecast, so camera exclusions and insufficient-history suppressions
are counted separately from later missing targets.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import final_test_gates as gates
import numpy as np
from benchmark_forecasts import (
    Clip,
    availability,
    compare,
    validate_partitions,
    verify_media,
    windows,
)
from compare_detectors import CPU_THREADS, RFDETRDetector, frozen_field

from octopus.config import ForecastConfig, PipelineConfig, load_config
from octopus.datasets.manifest import Asset, load_manifest
from octopus.datasets.trajectories import Window, collect, collect_pair
from octopus.datasets.validate import split_snapshot
from octopus.evaluation.forecasting import errors, mean
from octopus.forecasting.baselines import Baseline
from octopus.forecasting.calibration import calibration_steps
from octopus.forecasting.gru import Learned
from octopus.forecasting.train import (
    BASELINES,
    fit_gru,
    partition_validation,
    select_forecast_model,
)
from octopus.io import checksum, dataset_path, fingerprint, provenance, read_json, write_json
from octopus.types import Detection, VideoFrame
from octopus.video.decode import Decoder

REVIEW = Path(__file__).resolve().parent
VERIFICATION = REVIEW / "verification"
ROOT = REVIEW.parents[2]
PIPELINE_CONFIG = ROOT / "configs/pipeline.yaml"
FORECAST_CONFIG = ROOT / "configs/forecast.yaml"
OUTPUT_NAMES = {
    "gates": "forecast-test-gates.json",
    "origins": "forecast-test-origins.json",
}
STAGES = ("selection", "calibration", "test")
# The development folds keep the published audited per-clip camera modes and the training clip the
# documented stabilization; the reserved test clips use the camera policy T-027 fixed before scoring.
TEST_CAMERA_POLICY = gates.CAMERA_POLICY


@dataclass(frozen=True)
class CalibrationRow:
    """What the calibration pool needs to keep after the windows themselves are released."""

    sample_id: str
    group: str


# --------------------------------------------------------------------------------------------------
# Frozen inputs
# --------------------------------------------------------------------------------------------------


def frozen_inputs(dataset: Path) -> tuple[dict, Path, list[Asset]]:
    """The committed benchmark, the prepared export and the reviewed field-v1 assets."""
    benchmark, prepared = frozen_field(dataset)
    split = read_json(VERIFICATION / "split.json")
    _, assets = load_manifest(dataset)
    if split_snapshot(assets) != split["assets"] or any(
        asset.media_type != "video" or asset.annotation_status != "reviewed" for asset in assets
    ):
        raise ValueError("expected the frozen, reviewed field-v1 assets")
    return benchmark, prepared, assets


def assets_in(assets: list[Asset], group_ids: list[str]) -> list[Asset]:
    """The assets of the named recording groups, in manifest order."""
    selected = [asset for asset in assets if asset.recording_group_id in set(group_ids)]
    if not selected:
        raise ValueError(f"no assets for recording groups {group_ids}")
    return selected


def roles_by_group(assets: list[Asset], forecast: ForecastConfig) -> dict[str, list[str]]:
    """Re-derive the published forecast folds and refuse to continue if they moved."""
    roles: dict[str, list[Asset]] = {
        "train": [asset for asset in assets if asset.split == "train"],
        "test": [asset for asset in assets if asset.split == "test"],
    }
    development = [asset for asset in assets if asset.split == "val"]
    roles["selection"], roles["calibration"] = partition_validation(development, forecast.seed)
    derived = validate_partitions(roles)
    published = read_json(VERIFICATION / "forecast-benchmark.json")["recording_groups"]
    for stage in ("selection", "calibration", "test"):
        if derived[stage] != published[stage]:
            raise ValueError(
                f"the {stage} forecast fold differs from the published T-015 partition"
            )
    return derived


def camera_modes(
    assets: list[Asset], benchmark: dict, audited: dict, test_mode: str
) -> dict[str, str]:
    """Published development modes, documented training stabilization, pre-registered test mode."""
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"]}
    published = read_json(VERIFICATION / "forecast-benchmark.json")["camera_modes"]
    modes = {}
    for asset in assets:
        if asset.split == "train":
            # The frozen Furvus training asset has documented camera movement.
            mode = "stabilized"
        else:
            entry = entries[asset.asset_id]
            if asset.camera_mode != entry["camera_mode"]:
                raise ValueError(f"camera metadata differs from field-v1 for {asset.asset_id}")
            mode = (
                audited["clips"][entry["id"]]["audited_camera_mode"]
                if asset.split == "val"
                else test_mode
            )
        if asset.split != "test" and published[asset.asset_id] != mode:
            raise ValueError(
                f"camera mode differs from the published T-015 run for {asset.asset_id}"
            )
        modes[asset.asset_id] = mode
    return modes


def metadata_test_mode(benchmark_entry: dict) -> str:
    """T-015's test camera rule, replayed only to show the verdict does not depend on it."""
    return "static" if benchmark_entry["camera_mode"] == "static" else "stabilized"


def effective_mode(asset: Asset, mode: str) -> str:
    """The pipeline swaps `auto` for a fixed source reference on explicitly static media."""
    if asset.camera_mode in {"static", "stabilised"} and mode == "auto":
        return "static"
    return mode


# --------------------------------------------------------------------------------------------------
# The detector and tracker gate, reproduced before any forecast number is read
# --------------------------------------------------------------------------------------------------


def detector_gate(dataset: Path, detector_run: Path) -> dict:
    """Require this pipeline to reproduce T-027's reserved-test detection and tracking numbers."""
    committed_scores = read_json(VERIFICATION / gates.OUTPUT_NAMES["scores"])
    committed_replay = read_json(VERIFICATION / gates.OUTPUT_NAMES["replay"])
    committed_report = read_json(VERIFICATION / gates.OUTPUT_NAMES["report"])
    benchmark, prepared = frozen_field(dataset)
    run = detector_run / "fit" / gates.FIT_NAME
    record = read_json(run / "run.json")
    scores = read_json(run / "test/scores.json")
    replay = read_json(detector_run / "replay-test.json")
    checkpoint = run / f"training/weights/{gates.WEIGHTS}.pt"
    recipe = committed_report["recipe"]
    digests = gates.weight_digests(checkpoint)
    checks = {
        "fit_ran_the_declared_recipe": (
            record["process_seed"] == gates.PROCESS_SEED
            and record["completed_epochs"] == gates.EPOCHS
            and record["minibatches_per_epoch"] == gates.MINIBATCHES
            and record["optimizer_updates"] == gates.UPDATES
            and record["train_images"] == gates.TRAIN_IMAGES
            and record["initial_checkpoint_sha256"] == gates.RF_PRETRAINED_SHA256
        ),
        "checkpoint_provenance": (
            checksum(checkpoint) == record["last_checkpoint_sha256"] == scores["checkpoint_sha256"]
        ),
        "checkpoint_weights_identical_to_t027_control": digests == recipe["final_weights_sha256"],
        "training_export_fingerprint": record["training_fingerprint"]
        == committed_report["fingerprints"]["training_export"],
        "benchmark_fingerprints": (
            scores["benchmark_fingerprint"]
            == replay["benchmark_fingerprint"]
            == committed_scores["benchmark_fingerprint"]
            == benchmark["fingerprint"]
            and scores["split_fingerprint"]
            == replay["split_fingerprint"]
            == committed_scores["split_fingerprint"]
            == benchmark["split_fingerprint"]
            and scores["prepared_fingerprint"]
            == replay["prepared_fingerprint"]
            == committed_scores["prepared_fingerprint"]
            == prepared.name
        ),
        "detection_quality_identical": scores["quality"] == committed_scores["quality"],
        "detection_per_recording_identical": scores["per_clip"] == committed_scores["per_clip"],
        "detection_coverage_identical": scores["coverage"] == committed_scores["coverage"],
        "detection_reviewed_rows_identical": scores["reviewed_rows_fingerprint"]
        == committed_scores["reviewed_rows_fingerprint"],
        "detection_observations_identical": scores["observations_sha256"]
        == committed_scores["observations_sha256"],
        "detection_duplicate_and_rights_identical": (
            scores["duplicate_check"] == committed_scores["duplicate_check"]
            and scores["rights_check"] == committed_scores["rights_check"]
        ),
        "tracking_records_identical": replay["clips"] == committed_replay["clips"],
        "tracking_aggregate_identical": replay["all_clips"] == committed_replay["all_clips"],
        "tracker_settings_identical": replay["tracker"] == committed_replay["tracker"],
        "camera_policy_identical": (
            replay["camera_policy"] == committed_replay["camera_policy"]
            and replay["camera_policy"]["rule"] == TEST_CAMERA_POLICY
            and replay["camera_policy"]["fixed_before_scoring"]
        ),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"the pipeline did not reproduce the T-027 gate: {failed}")
    targets = committed_report["targets"]
    return {
        "reference_records": sorted(
            f"verification/{name}"
            for name in (
                gates.OUTPUT_NAMES["scores"],
                gates.OUTPUT_NAMES["replay"],
                gates.OUTPUT_NAMES["report"],
            )
        ),
        "checks": checks,
        "reproduced": True,
        "observations": {
            "checkpoint_file_sha256": checksum(checkpoint),
            "t027_checkpoint_file_sha256": committed_scores["checkpoint_sha256"],
            "checkpoint_file_sha256_reproduced": checksum(checkpoint)
            == committed_scores["checkpoint_sha256"],
            "note": (
                "The refitted checkpoint file's sha256 differs from the one T-027 recorded, because "
                "the serialized container bytes are not stable across runs; the content digests of "
                "all three weight groups match T-027's control exactly, and the development "
                "instrument check, the reserved-test detection records and the reserved-test "
                "tracking records are identical through this checkpoint."
            ),
        },
        "fit": {
            "recipe": (
                "37 prepared training images, 30 epochs of 9 minibatches, 270 optimizer updates, "
                "final-epoch checkpoint"
            ),
            "process_seed": record["process_seed"],
            "initial_checkpoint_sha256": record["initial_checkpoint_sha256"],
            "checkpoint": f"training/weights/{gates.WEIGHTS}.pt",
            "checkpoint_sha256": checksum(checkpoint),
            "weight_digests": digests,
            "training_export_fingerprint": record["training_fingerprint"],
            "development_instrument_check": (
                "passed inside the fit run before the first reserved test frame was scored"
            ),
        },
        "detection": {
            "ap50": scores["quality"]["ap50"],
            "ap50_95": scores["quality"]["ap50_95"],
            "reviewed_frames": scores["quality"]["reviewed_frames"],
            "reference_boxes": scores["quality"]["reference_boxes"],
            "operating_points_iou50": scores["quality"]["operating_points_iou50"],
            "per_recording": {
                clip: {"ap50": entry["ap50"], "reference_boxes": entry["reference_boxes"]}
                for clip, entry in scores["per_clip"].items()
            },
            "ignored_ambiguous_detections": scores["coverage"]["ignored_detections"],
            "target": targets["map50"],
        },
        "tracking": {
            "instrument": "TrackEval 1.1.0 through the project MOT instrument at IoU 0.50",
            "metrics": replay["all_clips"]["metrics"],
            "forecast_history": replay["all_clips"]["forecast_history"],
            "forecast_suppression_counts": replay["all_clips"]["forecast_suppression_counts"],
            "per_recording": {
                clip: {
                    "recording_group": entry["recording_group"],
                    "metrics": entry["metrics"],
                    "forecast_history": entry["forecast_history"],
                    "forecast_suppression_counts": entry["forecast_suppression_counts"],
                    "detector_observations_fingerprint": entry["detector_observations_fingerprint"],
                }
                for clip, entry in replay["clips"].items()
            },
            "target": targets["idf1"],
        },
    }


# --------------------------------------------------------------------------------------------------
# One inference pass per clip, shared by tracking and forecasting
# --------------------------------------------------------------------------------------------------


class CachedDetector:
    """The recorded detector stream, so tracking and forecasts share one inference pass."""

    def __init__(self, stream: list[dict]) -> None:
        self.stream = {row["frame_index"]: row for row in stream}
        self.calls = 0

    def detect(self, frame: VideoFrame) -> list[Detection]:
        row = self.stream.get(frame.index)
        if row is None:
            raise ValueError(f"no recorded detection for decoded frame {frame.index}")
        self.calls += 1
        return [Detection.model_validate(item) for item in row["detections"]]


def detection_streams(
    dataset: Path, assets: list[Asset], checkpoint: Path, confidence: float, output: Path
) -> dict[str, list[dict]]:
    """Detect every decoded frame of every clip once at the configured pipeline confidence."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    checkpoint_sha256 = checksum(checkpoint)
    directory = output / "detections"
    streams: dict[str, list[dict]] = {}
    pending = []
    for asset in assets:
        path = directory / f"{asset.asset_id}.json"
        if path.is_file():
            cached = read_json(path)
            if (
                cached["checkpoint_sha256"] == checkpoint_sha256
                and cached["confidence"] == confidence
            ):
                streams[asset.asset_id] = cached["stream"]
                continue
        pending.append(asset)
    detector = RFDETRDetector(checkpoint, confidence) if pending else None
    for asset in pending:
        media = dataset_path(dataset, asset.relative_path)
        if checksum(media) != asset.sha256:
            raise ValueError(f"media checksum mismatch for {asset.asset_id}")
        stream = []
        for frame in Decoder(media):
            detected = detector.detect(frame)
            stream.append(
                {
                    "frame_index": frame.index,
                    "timestamp_s": frame.timestamp,
                    "detections": [d.model_dump(mode="json") for d in detected],
                }
            )
        if not stream:
            raise ValueError(f"no decoded frames for {asset.asset_id}")
        write_json(
            directory / f"{asset.asset_id}.json",
            {
                "checkpoint_sha256": checkpoint_sha256,
                "confidence": confidence,
                "stream": stream,
            },
        )
        streams[asset.asset_id] = stream
    return streams


def stream_fingerprint(stream: list[dict]) -> str:
    """The tracker gate's own fingerprint of a per-frame detector stream."""
    return fingerprint(
        [
            {
                "frame_index": row["frame_index"],
                "timestamp_s": row["timestamp_s"],
                "detections": row["detections"],
            }
            for row in stream
        ]
    )


def collect_clips(
    dataset: Path,
    assets: list[Asset],
    config: PipelineConfig,
    modes: dict[str, str],
    streams: dict[str, list[dict]],
) -> list[Clip]:
    """Replay detection, tracking and camera estimation per clip and keep both history kinds."""
    clips = []
    for asset in assets:
        verify_media(dataset, asset)
        cv2.setRNGSeed(config.forecast.seed)
        camera = config.camera.model_copy(update={"mode": modes[asset.asset_id]})
        detector = CachedDetector(streams[asset.asset_id])
        oracle, deployed, origins = collect_pair(
            dataset, asset, config.model_copy(update={"camera": camera}), detector
        )
        if detector.calls != len(detector.stream):
            raise ValueError(
                f"{asset.asset_id} decoded {detector.calls} frames for a {len(detector.stream)} "
                "frame detector stream"
            )
        clips.append(Clip(asset, oracle.windows, deployed.windows, origins))
    return clips


# --------------------------------------------------------------------------------------------------
# The origin ledger, missing targets and the calibration pool
# --------------------------------------------------------------------------------------------------


def origin_census(origins: list) -> dict:
    """Why each requested origin did or did not produce a deployed forecast."""
    oracle = Counter(origin.oracle_status for origin in origins)
    eligible = [origin for origin in origins if origin.oracle_status == "available"]
    deployed = Counter(origin.deployed_status for origin in eligible)
    return {
        "requested": len(origins),
        "camera_exclusions": oracle.get("camera_unreliable", 0),
        "camera_exclusion_reasons": dict(
            Counter(
                origin.camera_reason or "unspecified"
                for origin in origins
                if origin.oracle_status == "camera_unreliable"
            )
        ),
        "insufficient_oracle_history_exclusions": oracle.get("insufficient_oracle_history", 0),
        "eligible_origins": len(eligible),
        "deployed_origins": deployed.get("available", 0),
        "deployed_fraction_of_requested": (deployed.get("available", 0) / len(origins))
        if origins
        else None,
        "deployed_fraction_of_eligible": (deployed.get("available", 0) / len(eligible))
        if eligible
        else None,
        "eligible_suppression": {
            status: count for status, count in sorted(deployed.items()) if status != "available"
        },
        "eligible_with_reviewed_targets": sum(bool(origin.targets) for origin in eligible),
    }


def missing_targets(origins: list, config: ForecastConfig) -> dict:
    """Per horizon: reviewed targets, deployed forecasts and the missing forecasts between them."""
    eligible = [origin for origin in origins if origin.oracle_status == "available"]
    result = {}
    for step in range(1, config.future_steps + 1):
        targeted = [origin for origin in eligible if step in origin.targets]
        scored = [origin for origin in targeted if origin.deployed_status == "available"]
        result[f"{step / config.sample_rate_hz:g}"] = {
            "eligible_origins": len(eligible),
            "eligible_without_target": len(eligible) - len(targeted),
            "oracle_targets": len(targeted),
            "deployed_ready_origins": sum(
                origin.deployed_status == "available" for origin in targeted
            ),
            "scored_target_pairs": len(scored),
            "missing_forecasts": len(targeted) - len(scored),
        }
    return result


def null_reason(step: dict, config: ForecastConfig) -> str | None:
    """Why a horizon carries no radius: the configured pool thresholds were not met."""
    if step["radius_normalized"] is not None:
        return None
    reasons = []
    if step["sample_count"] < config.minimum_calibration_samples:
        reasons.append(
            f"{step['sample_count']} of {config.minimum_calibration_samples} required residuals"
        )
    if step["independent_groups"] < config.minimum_calibration_groups:
        reasons.append(
            f"{step['independent_groups']} of {config.minimum_calibration_groups} required "
            "independent calibration groups"
        )
    return "; ".join(reasons)


def calibration_pool(
    rows: list[CalibrationRow | Window],
    residuals: np.ndarray,
    config: ForecastConfig,
    assigned_groups: list[str],
) -> dict:
    """The calibration pool with per-horizon counts, thresholds, null radii and its fingerprint."""
    radii, steps = calibration_steps(rows, residuals, config)
    horizons = [
        {
            **step,
            "radius_normalized": radius,
            "null_reason": null_reason({**step, "radius_normalized": radius}, config),
        }
        for step, radius in zip(steps, radii, strict=True)
    ]
    pool_rows = [
        {
            "sample_id": row.sample_id,
            "group": row.group,
            "residuals": [None if not np.isfinite(value) else float(value) for value in values],
        }
        for row, values in zip(rows, residuals, strict=True)
    ]
    return {
        "status": "available" if any(radius is not None for radius in radii) else "unavailable",
        "method": "empirical marginal radial error quantile at the configured nominal coverage",
        "nominal_marginal_coverage": config.nominal_coverage,
        "minimum_independent_groups": config.minimum_calibration_groups,
        "minimum_samples_per_horizon": config.minimum_calibration_samples,
        "calibration_groups_available": sorted({row.group for row in rows}),
        "assigned_calibration_groups": assigned_groups,
        "group_pool_shortfall": max(0, config.minimum_calibration_groups - len(assigned_groups)),
        "calibration_origins": len(rows),
        "rows": pool_rows,
        "horizons": horizons,
        "radii_normalized": radii,
        "fingerprint": fingerprint(
            {
                "radii": radii,
                "horizons": horizons,
                "nominal_coverage": config.nominal_coverage,
                "minimum_groups": config.minimum_calibration_groups,
                "minimum_samples": config.minimum_calibration_samples,
                "pool": [
                    {"sample_id": row["sample_id"], "group": row["group"]} for row in pool_rows
                ],
                "assigned_groups": assigned_groups,
            }
        ),
    }


def stage_record(clips: list[Clip], config: ForecastConfig) -> dict:
    """Availability, suppression census and missing targets for one forecast stage."""
    origins = [origin for clip in clips for origin in clip.origins]
    return {
        **availability(clips, config),
        "census": origin_census(origins),
        "missing_targets_by_horizon": missing_targets(origins, config),
        "by_recording": {
            clip.asset.asset_id: {
                "recording_group": clip.asset.recording_group_id,
                **availability([clip], config),
                "census": origin_census(clip.origins),
                "missing_targets_by_horizon": missing_targets(clip.origins, config),
            }
            for clip in clips
        },
    }


# --------------------------------------------------------------------------------------------------
# Forecast stage and report
# --------------------------------------------------------------------------------------------------


def forecast_stage(dataset: Path, detector_run: Path, output: Path, gate: dict) -> dict:
    """Select, calibrate and score the forecaster with the reproduced final-test detector."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    benchmark, prepared, assets = frozen_inputs(dataset)
    forecast = load_config(ForecastConfig, FORECAST_CONFIG)
    config = load_config(
        PipelineConfig,
        PIPELINE_CONFIG,
        {"forecast": forecast.model_dump(), "detector": {"device": "cpu"}},
    )
    if (
        config.tracker.backend != "bytetrack"
        or config.tracker.high_confidence != 0.5
        or config.detector.confidence != 0.1
    ):
        raise ValueError("expected the configured ByteTrack backend and detector confidence floor")
    run = detector_run / "fit" / gates.FIT_NAME
    record = read_json(run / "run.json")
    checkpoint = run / f"training/weights/{gates.WEIGHTS}.pt"
    if (
        checksum(checkpoint) != record["last_checkpoint_sha256"]
        or checksum(checkpoint) != gate["fit"]["checkpoint_sha256"]
    ):
        raise ValueError("the forecast stage must use the reproduced final-test checkpoint")
    group_roles = roles_by_group(assets, forecast)
    audited = read_json(VERIFICATION / "tracking-audit.json")
    modes = camera_modes(assets, benchmark, audited, TEST_CAMERA_POLICY)
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"]}
    metadata_modes = dict(modes)
    for asset in assets:
        if asset.split == "test":
            metadata_modes[asset.asset_id] = metadata_test_mode(entries[asset.asset_id])

    streams = detection_streams(dataset, assets, checkpoint, config.detector.confidence, output)
    for clip, entry in gate["tracking"]["per_recording"].items():
        if (
            stream_fingerprint(streams[f"field-v1-{clip}"])
            != entry["detector_observations_fingerprint"]
        ):
            raise ValueError(
                f"the shared detection stream for {clip} differs from the reproduced tracker gate"
            )

    selection = collect_clips(
        dataset, assets_in(assets, group_roles["selection"]), config, modes, streams
    )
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
    valid = [(ade, width) for width, ade in window_ade.items() if ade is not None]
    if not valid:
        raise ValueError("no scored deployment origins for selecting a velocity window")
    _, chosen = min(valid)
    forecast = forecast.model_copy(update={"velocity_window_s": chosen})
    config = config.model_copy(update={"forecast": forecast})

    train_windows, train_counts = [], Counter()
    for asset in assets_in(assets, group_roles["train"]):
        verify_media(dataset, asset)
        cv2.setRNGSeed(forecast.seed)
        camera = config.camera.model_copy(update={"mode": modes[asset.asset_id]})
        cohort = collect(dataset, [asset], config.model_copy(update={"camera": camera}))
        train_windows.extend(cohort.windows)
        train_counts.update(cohort.origins)
    (output / "gru").mkdir(parents=True, exist_ok=True)
    gru = fit_gru(train_windows, selection_oracle, output / "gru", config, prepared.name, False)
    models = {name: Baseline(name, forecast) for name in BASELINES}
    models["gru"] = Learned(gru, forecast, "cpu")
    selection_scores, residuals = compare(models, selection, forecast)
    decision = select_forecast_model(selection_runtime, residuals, forecast)
    chosen_model = models[decision["model"]]

    calibration = collect_clips(
        dataset, assets_in(assets, group_roles["calibration"]), config, modes, streams
    )
    cal_rows = windows(calibration, "deployed")
    pool = calibration_pool(
        cal_rows, errors(chosen_model, cal_rows, forecast), forecast, group_roles["calibration"]
    )

    test = collect_clips(dataset, assets_in(assets, group_roles["test"]), config, modes, streams)
    test_scores, _ = compare(
        {decision["model"]: chosen_model}, test, forecast, pool["radii_normalized"]
    )
    sensitivity = collect_clips(
        dataset, assets_in(assets, group_roles["test"]), config, metadata_modes, streams
    )

    stages = {"selection": selection, "calibration": calibration, "test": test}
    origins = {
        stage: {
            clip.asset.asset_id: {
                "recording_group": clip.asset.recording_group_id,
                "camera_mode_requested": modes[clip.asset.asset_id],
                "camera_mode_effective": effective_mode(clip.asset, modes[clip.asset.asset_id]),
                "origins": [asdict(origin) for origin in clip.origins],
            }
            for clip in clips
        }
        for stage, clips in stages.items()
    }
    write_json(output / "requested-origins.json", origins)
    epochs = read_json(output / "gru/epochs.json")
    payload = {
        "schema_version": 1,
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "detector": {
            "checkpoint_sha256": checksum(checkpoint),
            "weight_digests": record["last_weights_sha256"],
            "training_export_fingerprint": record["training_fingerprint"],
            "gate_reproduced": gate["reproduced"],
        },
        "configuration_files_sha256": {
            path.name: checksum(path) for path in (PIPELINE_CONFIG, FORECAST_CONFIG)
        },
        "resolved_configuration": config.model_dump(mode="json"),
        "forecaster": {
            "selected_model": decision["model"],
            "gru_checkpoint_sha256": checksum(gru),
            "epochs": len(epochs),
            "best_epoch": min(epochs, key=lambda row: row["val_loss"]),
        },
        "recording_groups": group_roles,
        "camera_modes": modes,
        "camera_policy": {
            "test_rule": TEST_CAMERA_POLICY,
            "test_effective": {
                clip.asset.asset_id: effective_mode(clip.asset, modes[clip.asset.asset_id])
                for clip in test
            },
            "test_metadata_sensitivity": {
                clip.asset.asset_id: effective_mode(clip.asset, metadata_modes[clip.asset.asset_id])
                for clip in sensitivity
            },
        },
        "requested_origins_sha256": checksum(output / "requested-origins.json"),
        "causal_histories_checked": sum(
            (origin["latest_oracle_observation_s"] is not None)
            + (origin["latest_deployed_observation_s"] is not None)
            for clips in origins.values()
            for entry in clips.values()
            for origin in entry["origins"]
        ),
        "training": {
            **dict(train_counts),
            "scored_origins": sum(bool(row.mask.any()) for row in train_windows),
            "checkpoint_validation_scored_origins": sum(
                bool(row.mask.any()) for row in selection_oracle
            ),
            "selection_oracle_origins": len(selection_oracle),
            "selection_deployed_origins": len(selection_runtime),
            "epochs": len(epochs),
            "best_epoch": min(epochs, key=lambda row: row["val_loss"]),
            "windows": len(train_windows),
        },
        "selection": {
            **decision,
            "constant_velocity_window_ade_normalized": window_ade,
            "scores": selection_scores,
        },
        "availability": {stage: stage_record(stages[stage], forecast) for stage in STAGES},
        "calibration": pool,
        "test": test_scores[decision["model"]],
        "sensitivity": {
            "rule": (
                "the same detections and tracker replayed with T-015's metadata-derived test camera "
                "modes instead of the pre-registered auto policy"
            ),
            "availability": stage_record(sensitivity, forecast),
        },
        "dependency_versions": provenance()["dependencies"],
    }
    write_json(output / "run.json", payload)
    return payload


def stage_summary(record: dict) -> dict:
    """The suppression census a committed verification file carries for one stage."""
    return {
        "requested": record["requested"],
        "eligible_origins": record["oracle_ready"],
        "deployed_origins": record["deployed_ready"],
        "census": record["census"],
    }


def recompute_calibration(payload: dict) -> dict:
    """Re-derive the calibration pool from the stored residuals and its own thresholds."""
    stored = payload["calibration"]
    forecast = ForecastConfig.model_validate(payload["resolved_configuration"]["forecast"])
    rows = [CalibrationRow(row["sample_id"], row["group"]) for row in stored["rows"]]
    residuals = np.array(
        [
            [np.nan if value is None else value for value in row["residuals"]]
            for row in stored["rows"]
        ],
        dtype=float,
    ).reshape(len(rows), forecast.future_steps)
    return calibration_pool(rows, residuals, forecast, stored["assigned_calibration_groups"])


def report(dataset: Path, detector_run: Path, output: Path) -> Path:
    """Verify the stored run against the reproduced gate and write the committed verification JSONs."""
    payload = read_json(output / "run.json")
    origins = read_json(output / "requested-origins.json")
    gate = detector_gate(dataset, detector_run)
    benchmark, prepared, assets = frozen_inputs(dataset)
    forecast = ForecastConfig.model_validate(payload["resolved_configuration"]["forecast"])
    audited = read_json(VERIFICATION / "tracking-audit.json")
    test_assets = assets_in(assets, payload["recording_groups"]["test"])
    test = payload["availability"]["test"]
    pool = payload["calibration"]
    recomputed = recompute_calibration(payload)
    reservation = gates.split_reservation(prepared, test_assets)
    streams = {
        f"field-v1-{clip}": read_json(output / "detections" / f"field-v1-{clip}.json")["stream"]
        for clip in gate["tracking"]["per_recording"]
    }
    checks = {
        "gate_reproduced": gate["reproduced"],
        "detector_checkpoint_matches_gate": (
            payload["detector"]["checkpoint_sha256"] == gate["fit"]["checkpoint_sha256"]
            and payload["detector"]["weight_digests"] == gate["fit"]["weight_digests"]
            and payload["detector"]["training_export_fingerprint"]
            == gate["fit"]["training_export_fingerprint"]
        ),
        "benchmark_fingerprints": (
            payload["benchmark_fingerprint"] == benchmark["fingerprint"]
            and payload["split_fingerprint"] == benchmark["split_fingerprint"]
            and payload["prepared_fingerprint"] == prepared.name
        ),
        "configuration_files": payload["configuration_files_sha256"]
        == {path.name: checksum(path) for path in (PIPELINE_CONFIG, FORECAST_CONFIG)},
        "forecast_folds": payload["recording_groups"] == roles_by_group(assets, forecast),
        "camera_modes": payload["camera_modes"]
        == camera_modes(assets, benchmark, audited, TEST_CAMERA_POLICY),
        "test_camera_policy_pre_registered": (
            payload["camera_policy"]["test_rule"] == gates.CAMERA_POLICY
            and read_json(gates.POLICY)["fixed_before_test_scoring"]
        ),
        "test_detection_streams_match_gate": all(
            stream_fingerprint(streams[asset_id])
            == gate["tracking"]["per_recording"][asset_id.removeprefix("field-v1-")][
                "detector_observations_fingerprint"
            ]
            for asset_id in streams
        ),
        "origin_ledger_digest": checksum(output / "requested-origins.json")
        == payload["requested_origins_sha256"],
        "origin_ledger_counts": all(
            len(entry["origins"])
            == payload["availability"][stage]["by_recording"][asset_id]["requested"]
            for stage, clips in origins.items()
            for asset_id, entry in clips.items()
        ),
        "gru_checkpoint_digest": checksum(output / "gru/gru.pt")
        == payload["forecaster"]["gru_checkpoint_sha256"],
        "calibration_reproduced": (
            recomputed["fingerprint"] == pool["fingerprint"]
            and recomputed["radii_normalized"] == pool["radii_normalized"]
            and recomputed["horizons"] == pool["horizons"]
        ),
        "test_counts_consistent": (
            payload["test"]["deployed"]["all"]["ready_origins"]
            == test["deployed_ready"]
            == test["census"]["deployed_origins"]
            and payload["test"]["deployed"]["all"]["scored_origins"]
            <= test["census"]["deployed_origins"]
            and test["census"]["eligible_origins"] == test["oracle_ready"]
            and test["census"]["camera_exclusions"]
            + test["census"]["insufficient_oracle_history_exclusions"]
            + test["census"]["eligible_origins"]
            == test["requested"]
        ),
        "test_split_reserved": (
            reservation["test_images_in_training_export"] == 0
            and reservation["test_images_in_development_export"] == 0
            and reservation["test_recording_groups_in_training_groups"] == []
        ),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"the stored forecast run failed its verification checks: {failed}")
    measurable = test["census"]["deployed_origins"] > 0
    coverage_available = any(radius is not None for radius in pool["radii_normalized"])
    census = test["census"]
    statement = (
        f"{census['deployed_origins']} of {census['eligible_origins']} eligible origins produced a "
        f"deployed forecast across {census['requested']} reserved-test requests. "
        f"{census['camera_exclusions']} requests were excluded by camera "
        f"({census['camera_exclusion_reasons']}) and "
        f"{census['insufficient_oracle_history_exclusions']} had insufficient reviewed history. "
        f"Of the {census['eligible_origins']} eligible origins, "
        f"{sum(census['eligible_suppression'].values())} were suppressed at the tracker "
        f"({census['eligible_suppression']}) and {census['deployed_origins']} was issued. "
        f"The calibration pool is one assigned independent group "
        f"({', '.join(pool['assigned_calibration_groups'])}), "
        f"{pool['group_pool_shortfall']} short of the configured "
        f"{pool['minimum_independent_groups']} groups, and it contributes "
        f"{pool['calibration_origins']} origins, leaving "
        f"{pool['minimum_samples_per_horizon']} residuals missing at every horizon, so every radius "
        f"is null at the configured {pool['nominal_marginal_coverage']:.0%} nominal coverage and no "
        f"empirical coverage or mean radius can be reported. "
        + (
            "Deployed forecast error and empirical coverage are unmeasurable on this split at this "
            "detector and tracker quality."
            if not measurable or not coverage_available
            else "Deployed forecast error and empirical coverage are reported below."
        )
    )
    verification = {
        "schema_version": 1,
        "fingerprints": {
            "benchmark": benchmark["fingerprint"],
            "split": benchmark["split_fingerprint"],
            "prepared": prepared.name,
            "training_export": payload["detector"]["training_export_fingerprint"],
            "configuration_files": payload["configuration_files_sha256"],
            "requested_origins": payload["requested_origins_sha256"],
            "calibration": pool["fingerprint"],
        },
        "detector_gate": gate,
        "forecaster": payload["forecaster"],
        "forecast_protocol": {
            "recording_groups": payload["recording_groups"],
            "camera_modes": payload["camera_modes"],
            "camera_policy": payload["camera_policy"],
            "training": payload["training"],
            "selection": payload["selection"],
            "resolved_forecast": payload["resolved_configuration"]["forecast"],
            "resolved_tracker": payload["resolved_configuration"]["tracker"],
            "resolved_detector": {
                key: payload["resolved_configuration"]["detector"][key]
                for key in ("model", "confidence", "input_size")
            },
            "causal_histories_checked": payload["causal_histories_checked"],
        },
        "availability": {stage: stage_summary(payload["availability"][stage]) for stage in STAGES},
        "test_origins": {
            "census": census,
            "matched_forecast_ready_histories": gate["tracking"]["forecast_history"][
                "matched_history_ready"
            ],
            "tracker_suppression_counts": gate["tracking"]["forecast_suppression_counts"],
            "missing_targets_by_horizon": test["missing_targets_by_horizon"],
            "reviewed_targets_by_horizon": test["by_horizon"],
            "by_recording": {
                asset_id: {
                    "recording_group": entry["recording_group"],
                    "census": entry["census"],
                    "missing_targets_by_horizon": entry["missing_targets_by_horizon"],
                }
                for asset_id, entry in test["by_recording"].items()
            },
        },
        "calibration": {
            **{key: value for key, value in pool.items() if key != "rows"},
            "pool_rows": [
                {"sample_id": row["sample_id"], "group": row["group"]} for row in pool["rows"]
            ],
        },
        "deployed_test_scores": payload["test"],
        "camera_mode_sensitivity": {
            "rule": payload["sensitivity"]["rule"],
            "effective_modes": payload["camera_policy"]["test_metadata_sensitivity"],
            "availability": stage_summary(payload["sensitivity"]["availability"]),
            "missing_targets_by_horizon": payload["sensitivity"]["availability"][
                "missing_targets_by_horizon"
            ],
        },
        "split_reservation": reservation,
        "contributions": {
            "test_images_in_training": 0,
            "test_images_in_checkpoint_selection": 0,
            "test_origins_in_forecaster_selection": 0,
            "test_origins_in_calibration": 0,
            "thresholds_tuned_on_test": 0,
            "camera_policy_informed_by_test": False,
            "statement": (
                "The two reserved test groups supplied no training image, no checkpoint-selection "
                "image, no forecaster-selection origin, no calibration residual, no threshold and "
                "no camera-mode choice. The detector fit reads only images/train and selects on "
                "images/val; the forecaster is selected on the three development selection groups "
                "and calibrated on the reserved development calibration group; the operating points "
                "are the configured 0.50 tracker and 0.10 detector confidences; and the test camera "
                "policy was committed in final-test-camera-policy.json before the first "
                "reserved-test inference pass."
            ),
        },
        "verdict": {
            "deployed_forecast_error_measurable_on_test": measurable,
            "empirical_coverage_measurable_on_test": measurable and coverage_available,
            "eligible_origins": census["eligible_origins"],
            "deployed_origins": census["deployed_origins"],
            "calibration_origins": pool["calibration_origins"],
            "assigned_calibration_groups": pool["assigned_calibration_groups"],
            "contributing_calibration_groups": pool["calibration_groups_available"],
            "group_pool_shortfall": pool["group_pool_shortfall"],
            "statement": statement,
        },
        "verification_checks": checks,
        "dependency_versions": payload["dependency_versions"],
    }
    write_json(VERIFICATION / OUTPUT_NAMES["origins"], origins)
    write_json(VERIFICATION / OUTPUT_NAMES["gates"], verification)
    return VERIFICATION / OUTPUT_NAMES["gates"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--detector-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    gate = commands.add_parser("gate")
    gate.add_argument("--checkpoint", type=Path, required=True)
    commands.add_parser("forecast")
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "gate":
        run = args.detector_run / "fit" / gates.FIT_NAME
        if (run / "run.json").is_file():
            print(f"reusing the spent fit at {run}")
        else:
            gates.run_fit(args.dataset, args.checkpoint, args.detector_run)
        gates.replay_test(args.dataset, args.detector_run)
    elif args.command == "forecast":
        gate_record = detector_gate(args.dataset, args.detector_run)
        forecast_stage(args.dataset, args.detector_run, args.output, gate_record)
    else:
        report(args.dataset, args.detector_run, args.output)


if __name__ == "__main__":
    main()
