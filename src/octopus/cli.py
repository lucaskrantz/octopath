from __future__ import annotations

import argparse
import json
import socket
import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path

import yaml
from av.error import FFmpegError

from octopus.annotation.extract import extract_one
from octopus.annotation.review import preview
from octopus.annotation.worker import annotate, reconcile
from octopus.config import DetectorConfig, ForecastConfig, PipelineConfig, RenderConfig, load_config
from octopus.datasets.acquire import acquire
from octopus.datasets.convert import import_labels
from octopus.datasets.harvest_export import export
from octopus.datasets.split import prepare
from octopus.datasets.validate import validate
from octopus.detection.family import MODEL_FAMILIES, build_detector
from octopus.detection.train import train_detector
from octopus.discovery import review_one
from octopus.doctor import doctor
from octopus.evaluation.benchmark import benchmark
from octopus.evaluation.run import evaluate
from octopus.forecasting.baselines import Baseline
from octopus.forecasting.calibration import calibrate, load_calibration, load_selection
from octopus.forecasting.train import BASELINES, train_forecaster
from octopus.harvest import HarvestQueue
from octopus.io import checksum
from octopus.pipeline import Pipeline, process_video
from octopus.sampling import recheck, run_segment
from octopus.visualization.renderer import render_file

DEVICES = ("auto", "cpu", "cuda", "mps")
CAMERAS = ("auto", "static", "stabilized")


def _runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input", type=Path, required=True, help="Local video with presentation timestamps"
    )
    parser.add_argument("--output", type=Path, required=True, help="Root for versioned output runs")
    parser.add_argument("--config", type=Path, help="Pipeline YAML configuration")
    parser.add_argument(
        "--detector",
        type=Path,
        required=True,
        help="Trained Octopath checkpoint; its model_family must match --detector-model",
    )
    parser.add_argument(
        "--detector-model",
        choices=tuple(MODEL_FAMILIES),
        help="Detector family the checkpoint was trained with",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--forecaster", type=Path, help="Directory with the validated model selection"
    )
    group.add_argument(
        "--forecast-model", choices=BASELINES, help="Explicit baseline without a checkpoint"
    )
    parser.add_argument(
        "--baseline-fallback",
        choices=BASELINES,
        help="Use this baseline if selected model files are missing",
    )
    parser.add_argument(
        "--calibration", type=Path, help="Applicable validation calibration artifact"
    )
    parser.add_argument("--device", choices=DEVICES, help="Override the detector device")
    parser.add_argument(
        "--camera-mode", choices=CAMERAS, help="Use static only when the camera is fixed"
    )
    parser.add_argument(
        "--predict-horizon", type=float, help="Horizon in seconds on the configured forecast grid"
    )
    parser.add_argument("--render-preset", choices=("compact", "diagnostic"))
    parser.add_argument(
        "--preserve-audio",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include source audio when permitted",
    )


def _paths(parser: argparse.ArgumentParser, *keys: str) -> None:
    for key in keys:
        parser.add_argument(f"--{key}", type=Path, required=True)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="octopus", description="Causal octopus video analysis")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Probe environment, devices and H.264 playback")
    harvest = commands.add_parser("harvest", help="Register footage and inspect the worker queue")
    operations = harvest.add_subparsers(dest="operation", required=True)
    ingest = operations.add_parser("ingest", help="Register a local video and queue segmentation")
    _paths(ingest, "source")
    ingest.add_argument("--url", help="Original source URL for provenance")
    status = operations.add_parser("status", help="Show registered sources, jobs and evidence")
    segment = operations.add_parser("segment", help="Process one queued video or recheck interval")
    segment.add_argument("--owner", default=socket.gethostname())
    dense = operations.add_parser("recheck", help="Queue a 5 Hz recheck in source-relative seconds")
    dense.add_argument("--source", required=True, help="Registered source SHA-256")
    dense.add_argument("--start", required=True, type=float)
    dense.add_argument("--end", required=True, type=float)
    discover = operations.add_parser("discover", help="Review one sheet with a visual reviewer")
    discover.add_argument(
        "--owner", required=True, help="Reviewer identity for the evidence ledger"
    )
    discover.add_argument(
        "--job", help="Claim only this queued discovery job, for example a dense recheck"
    )
    discover.add_argument(
        "--reviewer",
        nargs=argparse.REMAINDER,
        help="Local reviewer command and arguments, last. Otherwise read a JSON response from stdin.",
    )
    extract = operations.add_parser("extract", help="Extract one discovery interval")
    extract.add_argument("--stage", choices=("candidate", "native_review"), required=True)
    extract.add_argument("--domain", required=True)
    extract.add_argument("--overlay", type=int, nargs=4, action="append", default=[])
    extract.add_argument("--owner", default=socket.gethostname())
    annotate_cmd = operations.add_parser("annotate", help="Deliver one blind review")
    annotate_cmd.add_argument("--slot", choices=("a", "b"), required=True)
    annotate_cmd.add_argument("--owner", required=True)
    delivery = annotate_cmd.add_mutually_exclusive_group(required=True)
    delivery.add_argument("--response", type=Path)
    delivery.add_argument("--reviewer", nargs=argparse.REMAINDER)
    resolve = operations.add_parser("reconcile", help="Compare reviews and write agreed drafts")
    resolve.add_argument("--output", type=Path, required=True)
    for action in (extract, annotate_cmd, resolve):
        action.add_argument("--job", required=True)
    _paths(
        operations.add_parser("export", help="Verify and export inspected harvest windows"),
        "plan",
        "output",
    )
    render = operations.add_parser("preview", help="Render draft boxes on a native keyframe")
    _paths(render, "packet", "response", "output")
    render.add_argument("--crop", type=int, nargs=4)
    for action in (ingest, status, segment, dense, discover, extract, annotate_cmd, resolve):
        action.add_argument("--db", type=Path, default=Path("artifacts/harvest.sqlite3"))
    data = commands.add_parser("data", help="Acquire, annotate, validate and prepare datasets")
    data_commands = data.add_subparsers(dest="operation", required=True)
    _paths(
        data_commands.add_parser("acquire", help="Acquire assets from verified sources"),
        "sources",
        "output",
    )
    _paths(
        data_commands.add_parser("import", help="Import CVAT for video XML or canonical JSON"),
        "input",
        "dataset",
    )
    validation = data_commands.add_parser(
        "validate", help="Check provenance, labels and split integrity"
    )
    _paths(validation, "dataset")
    split = validation.add_mutually_exclusive_group()
    split.add_argument(
        "--require-splits", action="store_true", help="Require a complete frozen split"
    )
    split.add_argument(
        "--pre-split", action="store_true", help="Validate an import without a frozen split"
    )
    preparation = data_commands.add_parser(
        "prepare", help="Freeze group splits and export the dataset"
    )
    _paths(preparation, "dataset")
    preparation.add_argument("--seed", type=int, default=42)
    preparation.add_argument(
        "--sample-rate", type=float, default=1.5, help="Detection frames per second"
    )
    train = commands.add_parser("train", help="Fit detector and forecaster models")
    trainers = train.add_subparsers(dest="operation", required=True)
    for name in ("detector", "forecaster"):
        sub = trainers.add_parser(name, help=f"Train and validate the {name}")
        _paths(sub, "dataset", "output")
        sub.add_argument("--config", type=Path)
        sub.add_argument("--device", choices=DEVICES)
        sub.add_argument(
            "--resume",
            action="store_true",
            help="Continue the deterministic experiment from its last checkpoint",
        )
        if name == "detector":
            sub.add_argument(
                "--checkpoint", type=Path, help="Verified pretrained checkpoint override"
            )
        else:
            _paths(sub, "detector")
            sub.add_argument(
                "--pipeline-config",
                type=Path,
                help="Camera, detector and tracker settings used for deployment validation",
            )
    calibration = commands.add_parser(
        "calibrate", help="Calibrate radial errors on independent validation groups"
    )
    _paths(calibration, "dataset", "detector", "forecaster", "output")
    calibration.add_argument("--config", type=Path, help="Forecast YAML")
    calibration.add_argument("--pipeline-config", type=Path)
    evaluation = commands.add_parser(
        "evaluate", help="Measure the frozen detection, tracking and forecast targets"
    )
    _paths(evaluation, "dataset", "detector", "forecaster", "output")
    evaluation.add_argument("--split", choices=("val", "test"), default="test")
    evaluation.add_argument("--config", type=Path, help="Pipeline YAML")
    evaluation.add_argument("--calibration", type=Path)
    process = commands.add_parser("process", help="Produce track and forecast records for a video")
    _runtime_args(process)
    process.add_argument("--visualize", action="store_true", help="Encode an annotated MP4")
    bench = commands.add_parser("benchmark", help="Measure throughput with and without encoding")
    _runtime_args(bench)
    bench.add_argument("--warmup-frames", type=int, default=10)
    render = commands.add_parser("render", help="Replay saved frame records without ML models")
    _paths(render, "input", "records", "metadata", "output")
    render.add_argument(
        "--config", type=Path, help="Render YAML to override recorded render settings"
    )
    return root


def runtime(args: argparse.Namespace) -> tuple:
    overrides = {}
    if args.device:
        overrides["detector"] = {"device": args.device}
    if args.detector_model:
        overrides["detector"] = {**overrides.get("detector", {}), "model": args.detector_model}
    if args.camera_mode:
        overrides["camera"] = {"mode": args.camera_mode}
    render = {
        key: value
        for key, value in (("preset", args.render_preset), ("audio", args.preserve_audio))
        if value is not None
    }
    if render:
        overrides["render"] = render
    config = load_config(PipelineConfig, args.config, overrides)
    if args.predict_horizon is not None:
        config.forecast.horizon_steps(args.predict_horizon)
    detector = build_detector(args.detector, config.detector)
    fallback = None
    if args.forecast_model:
        if args.baseline_fallback or args.calibration:
            raise ValueError(
                "explicit baselines do not use model-selection fallback or calibration"
            )
        model, manifest = Baseline(args.forecast_model, config.forecast), {}
    else:
        try:
            model, config, manifest = load_selection(
                args.forecaster, config, detector.checkpoint_sha256
            )
        except FileNotFoundError:
            if not args.baseline_fallback or args.calibration:
                raise
            model, manifest = Baseline(args.baseline_fallback, config.forecast), {}
            fallback = "selected forecast model files missing"
    artifact = load_calibration(args.calibration, manifest, config) if args.calibration else None
    meta = {
        "device": detector.device,
        "detector": {
            "name": config.detector.model,
            "version": version("libreyolo"),
            "checkpoint_sha256": detector.checkpoint_sha256,
            "input_size": config.detector.input_size,
            "checkpoint_input_size": detector.checkpoint_input_size,
        },
        "tracker": {
            "backend": config.tracker.backend,
            "version": "octopath-" + version("octopath"),
            "global_motion_compensation": config.tracker.backend == "botsort",
        },
        "forecast": {
            "name": model.model_id,
            "checkpoint_sha256": manifest.get("checkpoint_sha256"),
            "selection_id": manifest.get("selection_id"),
            "fallback_reason": fallback,
        },
        "calibration_sha256": checksum(
            args.calibration / "calibration.json" if args.calibration.is_dir() else args.calibration
        )
        if artifact
        else None,
        "data_fingerprint": manifest.get("data_fingerprint"),
    }
    return lambda: Pipeline(config, detector, model, args.predict_horizon, artifact), meta


def dispatch(args: argparse.Namespace) -> tuple[dict, int]:
    if args.command == "doctor":
        report = doctor()
        return report, 0 if report["h264_render_verified"] else 1
    if args.command == "harvest":
        if args.operation == "export":
            return export(args.plan, args.output), 0
        if args.operation == "preview":
            preview(args.packet, args.response.read_text(), args.output, args.crop)
            return {"output": str(args.output)}, 0
        queue = HarvestQueue(args.db)
        if args.operation == "extract":
            return extract_one(
                queue, args.owner, args.stage, args.domain, args.overlay, args.job
            ), 0
        if args.operation == "annotate":
            return annotate(queue, args.slot, args.owner, args.job, args.response, args.reviewer), 0
        if args.operation == "reconcile":
            return reconcile(queue, args.job, args.output), 0
        if args.operation == "ingest":
            return queue.ingest(args.source, args.url), 0
        if args.operation == "discover":
            return review_one(queue, args.owner, args.reviewer, job_id=args.job), 0
        if args.operation == "segment":
            return run_segment(queue, args.owner), 0
        if args.operation == "recheck":
            return {"job": recheck(queue, args.source, args.start, args.end)}, 0
        return queue.status(), 0
    if args.command == "data":
        if args.operation == "acquire":
            return acquire(args.sources, args.output), 0
        if args.operation == "import":
            return {"imported": import_labels(args.input, args.dataset)}, 0
        if args.operation == "prepare":
            if args.seed < 0:
                raise ValueError("split seed must be non-negative")
            return prepare(args.dataset, args.seed, args.sample_rate), 0
        required = args.require_splits or (
            not args.pre_split and (args.dataset / "manifests" / "split.json").exists()
        )
        report = validate(args.dataset, required)
        return report, int(bool(report["errors"]))
    if args.command == "train" and args.operation == "detector":
        config = load_config(
            DetectorConfig, args.config, {"device": args.device} if args.device else None
        )
        return train_detector(args.dataset, args.output, config, args.checkpoint, args.resume), 0
    if args.command in {"train", "calibrate"}:
        config = load_config(PipelineConfig, args.pipeline_config)
        overrides = {"device": args.device} if args.command == "train" and args.device else None
        if args.config is not None or overrides:
            forecast = (
                load_config(ForecastConfig, args.config, overrides)
                if args.config
                else (
                    ForecastConfig.model_validate(
                        {**config.forecast.model_dump(), **(overrides or {})}
                    )
                )
            )
            config = config.model_copy(update={"forecast": forecast})
        if args.command == "calibrate":
            return calibrate(args.dataset, args.detector, args.forecaster, args.output, config), 0
        return train_forecaster(args.dataset, args.detector, args.output, config, args.resume), 0
    if args.command == "evaluate":
        return evaluate(
            args.dataset,
            args.split,
            args.detector,
            args.forecaster,
            args.calibration,
            args.output,
            load_config(PipelineConfig, args.config),
        ), 0
    if args.command == "render":
        config = load_config(RenderConfig, args.config) if args.config else None
        return render_file(args.input, args.records, args.metadata, args.output, config), 0
    if not args.input.is_file():
        raise FileNotFoundError(f"input video missing: {args.input}")
    if args.command == "benchmark" and args.warmup_frames < 0:
        raise ValueError("warm-up frame count must be nonnegative")
    factory, metadata = runtime(args)
    if args.command == "benchmark":
        return benchmark(args.input, args.output, factory, metadata, args.warmup_frames), 0
    run = process_video(args.input, args.output, factory(), metadata, args.visualize)
    return {"run": str(run)}, 0


def main() -> int:
    args = parser().parse_args()
    try:
        result, status = dispatch(args)
        print(json.dumps(result, indent=2, allow_nan=False, default=str))
        return status
    except KeyboardInterrupt:
        print("octopus: interrupted", file=sys.stderr)
        return 130
    except (
        OSError,
        sqlite3.Error,
        ValueError,
        RuntimeError,
        ImportError,
        KeyError,
        TypeError,
        FFmpegError,
        yaml.YAMLError,
    ) as error:
        print(f"octopus: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
