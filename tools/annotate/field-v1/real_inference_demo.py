"""T-029: run the shipped pipeline end to end on one licensed real clip.

`octopus process` builds `octopus.detection.yolo.YoloDetector`, which loads YOLOX-Nano weights
only, so the field-v1 detector this project measures cannot go through the CLI entry point. This
runner assembles the same pieces the CLI assembles — `PipelineConfig`, the shipped `Pipeline`, a
documented explicit `Baseline`, and the shipped `octopus.pipeline.process_video` writer — and
injects the field-v1 `RFDETRDetector` adapter that every field report scores with. The fit is the
frozen video-only recipe, refitted through the T-024 runner so the instrument check is the same
code that reproduced AP50 71.08%.

    uv run --no-sync python tools/annotate/field-v1/real_inference_demo.py fit \
      --dataset /abs/field-v1 --checkpoint /abs/rf-detr-nano.pth --output artifacts/demo
    uv run --no-sync python tools/annotate/field-v1/real_inference_demo.py run \
      --dataset /abs/field-v1 --fit artifacts/demo --clip /abs/clip.ogv \
      --output artifacts/demo/outputs
    uv run --no-sync python tools/annotate/field-v1/real_inference_demo.py verify \
      --run-dir artifacts/demo/outputs/run-... --clip /abs/clip.ogv \
      --presence tools/annotate/evidence/real-inference-demo-presence.json \
      --output tools/annotate/field-v1/verification/real-inference-demo.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
from importlib.metadata import version
from pathlib import Path

import av
import yaml
from compare_detectors import RF_INPUT_SIZE, RF_PRETRAINED_SHA256, RFDETRDetector
from presence_uncertain import fit as fit_video_only
from presence_uncertain import instrument_check

from octopus.config import PipelineConfig, load_config
from octopus.forecasting.baselines import Baseline
from octopus.io import checksum, fingerprint, read_json, write_json
from octopus.pipeline import Pipeline, process_video
from octopus.video.camera import Camera
from octopus.video.encode import ffprobe

REVIEW = Path(__file__).resolve().parent
PROJECT = REVIEW.parents[2]
SOURCES = PROJECT / "configs/sources.yaml"
SPLIT = REVIEW / "verification/split.json"
BENCHMARK = REVIEW / "verification/benchmark.json"
FORECAST_MODEL = "constant_velocity"
TORCH_THREADS = 4
DISPLAY_CONFIDENCE = 0.50
# Shared inputs live outside the worktree: the corpus in the main checkout, which the ticket CLI
# names by appending "-ticket-worktrees" to the repository directory, and the installed benchmark
# beside it. The committed record replaces these roots with placeholders.
CORPUS = Path(
    os.environ.get(
        "OCTOPATH_DATA",
        PROJECT.parent.parent / PROJECT.parent.name.replace("-ticket-worktrees", "") / "data",
    )
)
SHARED_ARTIFACTS = Path(
    os.environ.get("OCTOPATH_ARTIFACTS", PROJECT.parent.parent / "octopath-artifacts")
)
PATH_REWRITES = (
    (str(SHARED_ARTIFACTS), "$OCTOPATH_ARTIFACTS"),
    (str(CORPUS), "$OCTOPATH_CORPUS"),
    (str(PROJECT), "$OCTOPATH_WORKTREE"),
)
PRESENCE_RULE = (
    "every 50th decoded frame from index 0 (26 frames of 1278), judged by one reviewing agent "
    "on the source frames before any detection record was read"
)


def clip_provenance(clip: Path) -> dict:
    """Match the input bytes to the licensed source manifest entry that authorises the demo."""
    digest = checksum(clip)
    for source in yaml.safe_load(SOURCES.read_text())["sources"]:
        for asset in source.get("assets") or []:
            if asset.get("sha256") != digest:
                continue
            return {
                "asset_id": asset["asset_id"],
                "source_id": source["source_id"],
                "recording_group_id": asset["recording_group_id"],
                "media_type": asset["media_type"],
                "camera_mode": asset.get("camera_mode"),
                "size_bytes": asset["size_bytes"],
                "sha256": digest,
                "license": source["license"],
                "per_clip_license_and_credit": per_clip_credit(source, asset["asset_id"]),
                "version": source["version"],
                "permitted_uses": list(source["permitted_uses"]),
                "source_reference": source["reference"],
                "attribution": source["attribution"],
                "source_status": source["status"],
                "input_path": str(clip.resolve()),
            }
    raise ValueError(f"{clip} is not an acquired asset in {SOURCES.relative_to(PROJECT)}")


def per_clip_credit(source: dict, asset_id: str) -> str | None:
    """The single-clip licence and credit a mixed-licence source records in its notes."""
    for segment in (source.get("notes") or "").removeprefix("Per-clip credit: ").split("; "):
        if segment.startswith(f"{asset_id} = "):
            return segment.removeprefix(f"{asset_id} = ").strip()
    return None


def split_check(provenance: dict) -> dict:
    """Prove the demo clip is outside every field-v1 partition, including the reserved test split."""
    split = read_json(SPLIT)["assets"]
    benchmark = read_json(BENCHMARK)
    roles: dict[str, list[str]] = {}
    hashes: dict[str, list[str]] = {}
    for asset_id, (group_id, role, media_sha) in split.items():
        roles.setdefault(role, []).append(group_id)
        hashes.setdefault(role, []).append(media_sha)
    group = provenance["recording_group_id"]
    return {
        "field_v1_split_fingerprint": read_json(SPLIT)["fingerprint"],
        "field_v1_benchmark_fingerprint": benchmark["fingerprint"],
        "reserved_test_groups": sorted(set(roles["test"])),
        "development_groups": sorted(set(roles["val"])),
        "training_groups": sorted(set(roles["train"])),
        "demo_recording_group": group,
        "group_in_any_field_v1_partition": any(group in set(groups) for groups in roles.values()),
        "group_in_reserved_test_split": group in set(roles["test"]),
        "media_sha256_in_any_field_v1_partition": any(
            provenance["sha256"] in set(items) for items in hashes.values()
        ),
        "field_v1_frames_used": 0,
    }


def demo_metadata(config: PipelineConfig, checkpoint: Path, forecaster: Baseline) -> dict:
    """The `run.json` metadata `octopus process` records for the same configuration."""
    return {
        "device": "cpu",
        "detector": {
            "name": "rf-detr-nano",
            "version": version("libreyolo"),
            "checkpoint_sha256": checksum(checkpoint),
            "input_size": RF_INPUT_SIZE,
            "adapter": "tools/annotate/field-v1/compare_detectors.py:RFDETRDetector",
        },
        "tracker": {
            "backend": config.tracker.backend,
            "version": "octopath-" + version("octopath"),
            "global_motion_compensation": config.tracker.backend == "botsort",
        },
        "forecast": {
            "name": forecaster.model_id,
            "checkpoint_sha256": None,
            "selection_id": None,
            "fallback_reason": None,
        },
        "calibration_sha256": None,
        "data_fingerprint": None,
        "torch_threads": TORCH_THREADS,
        "note": ("explicit documented baseline; no forecaster or calibration artifacts are used"),
    }


def command_fit(dataset: Path, checkpoint: Path, output: Path) -> dict:
    """Refit the frozen video-only recipe and score the instrument check."""
    run = output / "fit-video-only"
    fit_video_only(dataset, checkpoint, output)
    record = instrument_check(run)
    write_json(output / "instrument.json", record)
    print(json.dumps(record["observed"], indent=2))
    return record


def command_run(dataset: Path, fit: Path, clip: Path, config_path: Path, output: Path) -> Path:
    """Process one real clip through the shipped pipeline and write its four artifacts."""
    import torch

    provenance = clip_provenance(clip)
    check = split_check(provenance)
    if check["group_in_any_field_v1_partition"] or check["media_sha256_in_any_field_v1_partition"]:
        raise ValueError("the demo clip belongs to a field-v1 partition; choose another clip")
    torch.set_num_threads(TORCH_THREADS)
    config = load_config(PipelineConfig, config_path)
    checkpoint = fit / "fit-video-only/training/weights/last.pt"
    detector = RFDETRDetector(checkpoint, config.detector.confidence)
    forecaster = Baseline(FORECAST_MODEL, config.forecast)
    pipeline = Pipeline(config, detector, forecaster, camera=Camera(config.camera))
    metadata = demo_metadata(config, checkpoint, forecaster)
    run = process_video(clip, output.resolve(), pipeline, metadata, True)
    write_json(
        run.parent / "machine-load.json",
        {
            "note": "sampled in the same process immediately after the encode finished",
            "load_average_1m_5m_15m": [round(value, 2) for value in os.getloadavg()],
            "cpu_count": os.cpu_count(),
            "torch_threads": TORCH_THREADS,
        },
    )
    print(json.dumps({"run": str(run), "clip": provenance["asset_id"]}, indent=2))
    return run


def throughput(summary: dict, frames: int, load: dict | None) -> dict:
    """Per-stage cost and the latency distribution the run measured."""
    return {
        "frames_processed": summary["frames_processed"],
        "elapsed_s": round(summary["elapsed_s"], 3),
        "effective_fps": round(summary["effective_fps"], 3),
        "post_warmup_fps": round(summary["post_warmup_fps"], 3)
        if summary["post_warmup_fps"]
        else None,
        "per_frame_ms": {
            stage: round(milliseconds / frames, 3)
            for stage, milliseconds in {
                name: value * 1000 for name, value in summary["timings_s"].items()
            }.items()
        },
        "latency_ms": {key: round(value, 3) for key, value in summary["latency_ms"].items()},
        "peak_process_memory_bytes": summary["peak_process_memory_bytes"],
        "warmup_frames": summary["warmup_frames"],
        "machine": load,
    }


def detection_stats(records: list[dict], floor: float) -> dict:
    """What the detector actually emitted, at its floor and at the display threshold."""
    confidences = [d["confidence"] for r in records for d in r["detections"]]
    per_frame = [max((d["confidence"] for d in r["detections"]), default=0.0) for r in records]
    tracks = {t["track_id"] for r in records for t in r["tracks"]}
    observed_tracks = {t["track_id"] for r in records for t in r["tracks"] if t["observed"]}
    return {
        "frames": len(records),
        "detection_confidence_floor": floor,
        "detections": len(confidences),
        "frames_with_detection_at_floor": sum(1 for value in per_frame if value > 0),
        "frames_with_detection_at_display_threshold": sum(
            1 for value in per_frame if value >= DISPLAY_CONFIDENCE
        ),
        "detections_per_frame": round(len(confidences) / len(records), 4),
        "max_confidence": round(max(confidences), 4) if confidences else None,
        "mean_confidence": round(statistics.fmean(confidences), 4) if confidences else None,
        "median_confidence": round(statistics.median(confidences), 4) if confidences else None,
        "tracks": len(tracks),
        "observed_track_ids": len(observed_tracks),
        "frame_max_confidence_p50": round(statistics.median(per_frame), 4),
    }


def portable(value: object) -> object:
    """Replace host-specific roots in every recorded string."""
    if isinstance(value, str):
        for root, replacement in PATH_REWRITES:
            value = value.replace(root, replacement)
        return value
    if isinstance(value, list):
        return [portable(item) for item in value]
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    return value


def stream_properties(path: Path) -> dict:
    probed = ffprobe(path)
    stream = probed["streams"][0]
    container = probed["format"]
    return {
        "codec_name": stream["codec_name"],
        "codec_long_name": stream.get("codec_long_name"),
        "profile": stream.get("profile"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": stream["width"],
        "height": stream["height"],
        "r_frame_rate": stream.get("r_frame_rate"),
        "avg_frame_rate": stream.get("avg_frame_rate"),
        "time_base": stream.get("time_base"),
        "nb_read_frames": stream.get("nb_read_frames"),
        "nb_frames": stream.get("nb_frames"),
        "codec_type": stream["codec_type"],
        "stream_duration_s": float(stream["duration"]) if stream.get("duration") else None,
        "container_duration_s": float(container["duration"]) if container.get("duration") else None,
        "container_format_name": container.get("format_name"),
        "bit_rate": stream.get("bit_rate"),
    }


def pts_replay(path: Path, records: list[dict]) -> dict:
    """Replay the encoded presentation timestamps from `frames.jsonl` and compare them."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        base = float(stream.time_base)
        observed = [float(frame.pts * base) for frame in container.decode(stream)]
        container_duration = container.duration / 1_000_000 if container.duration else None
    stamps = [float(record["timestamp_s"]) for record in records]
    origin = stamps[0]
    expected = [stamp - origin for stamp in stamps]
    if len(observed) != len(expected):
        raise ValueError(f"encoded {len(observed)} frames for {len(expected)} jsonl records")
    deltas = [abs(seen - wanted) for seen, wanted in zip(observed, expected, strict=True)]
    last_gap = stamps[-1] - stamps[-2]
    return {
        "frames_in_mp4": len(observed),
        "frames_in_jsonl": len(expected),
        "source_origin_s": round(origin, 6),
        "first_expected_s": round(expected[0], 6),
        "last_expected_s": round(expected[-1], 6),
        "first_observed_s": round(observed[0], 6),
        "last_observed_s": round(observed[-1], 6),
        "max_abs_deviation_s": round(max(deltas), 6),
        "expected_duration_including_last_gap_s": round(expected[-1] + last_gap, 6),
        "container_duration_s": round(container_duration, 6) if container_duration else None,
        "identical_within_1ms": all(delta < 1e-3 for delta in deltas),
        "non_monotonic_pairs": sum(
            1 for a, b in zip(observed, observed[1:], strict=False) if b <= a
        ),
    }


def cli_check(log: Path | None) -> dict | None:
    """What `octopus process` reported when given the same checkpoint."""
    if log is None:
        return None
    lines = [
        line.strip()
        for line in log.read_text().splitlines()
        if line.strip() and not line.startswith("objc[")
    ]
    return {
        "log": str(log),
        "sha256": checksum(log),
        "lines": lines,
        "succeeded": any(line.startswith("{") for line in lines),
    }


def replay_record(demo_mp4: Path, replay: Path | None, records: list[dict]) -> dict | None:
    """`octopus render` re-encodes the saved records without any model and must land on the
    same presentation timestamps as the pipeline's own encode."""
    if replay is None:
        return None
    replayed = pts_replay(replay, records)
    with av.open(str(demo_mp4)) as demo, av.open(str(replay)) as again:
        first = demo.streams.video[0]
        second = again.streams.video[0]
        demo_stamps = [float(frame.pts * float(first.time_base)) for frame in demo.decode(first)]
        replay_stamps = [
            float(frame.pts * float(second.time_base)) for frame in again.decode(second)
        ]
    return {
        "path": str(replay),
        "sha256": checksum(replay),
        "bytes": replay.stat().st_size,
        "ffprobe": stream_properties(replay),
        "pts_replay": replayed,
        "same_timestamps_as_demo_encode": all(
            abs(a - b) < 1e-3 for a, b in zip(demo_stamps, replay_stamps, strict=True)
        )
        and len(demo_stamps) == len(replay_stamps),
    }


def presence_miss_rate(records: list[dict], presence: dict) -> dict:
    """Frame-level detection coverage on frames a reviewer judged to hold a visible octopus."""
    by_index = {record["frame_index"]: record for record in records}
    visible = []
    for judgement in presence["frames"]:
        record = by_index[judgement["frame_index"]]
        best = max((d["confidence"] for d in record["detections"]), default=0.0)
        visible.append(
            {
                "frame_index": judgement["frame_index"],
                "timestamp_s": judgement["timestamp_s"],
                "octopus_visible": judgement["octopus_visible"],
                "max_detection_confidence": round(best, 4),
                "detected_at_display_threshold": best >= DISPLAY_CONFIDENCE,
                "detected_at_floor": best > 0,
            }
        )
    positive = [row for row in visible if row["octopus_visible"]]
    return {
        "sampled_frames": len(visible),
        "sampled_frames_with_visible_octopus": len(positive),
        "detected_at_display_threshold": sum(
            1 for row in positive if row["detected_at_display_threshold"]
        ),
        "detected_at_floor": sum(1 for row in positive if row["detected_at_floor"]),
        "miss_rate_at_display_threshold": round(
            1 - sum(1 for row in positive if row["detected_at_display_threshold"]) / len(positive),
            4,
        )
        if positive
        else None,
        "miss_rate_at_floor": round(
            1 - sum(1 for row in positive if row["detected_at_floor"]) / len(positive), 4
        )
        if positive
        else None,
        "reviewer": presence["reviewer"],
        "sampling_rule": presence["sampling_rule"],
        "frames": visible,
    }


def command_verify(
    run_dir: Path,
    clip: Path,
    presence_path: Path,
    replay: Path | None,
    cli_log: Path | None,
    output: Path,
) -> dict:
    run = read_json(run_dir / "run.json")
    summary = read_json(run_dir / "summary.json")
    records = [
        json.loads(line) for line in (run_dir / "frames.jsonl").read_text().splitlines() if line
    ]
    provenance = clip_provenance(clip)
    artifacts = {
        name: {"sha256": digest, "bytes": (run_dir / name).stat().st_size}
        for name, digest in run["output_sha256"].items()
        if (run_dir / name).is_file()
    }
    instrument = read_json(run_dir.parent.parent / "instrument.json")
    record = {
        "schema_version": 1,
        "ticket": "T-029",
        "clip": provenance,
        "split_check": split_check(provenance),
        "config": {
            "path": "configs/pipeline.yaml",
            "sha256": checksum(PROJECT / "configs/pipeline.yaml"),
            "resolved": run["configuration"],
            "forecast_model": FORECAST_MODEL,
            "forecast_model_why": (
                "documented explicit baseline; it led the field development comparison, needs no "
                "forecaster or calibration artifact, and keeps this demo a detector-and-pipeline "
                "measurement rather than a forecast measurement"
            ),
            "torch_threads": TORCH_THREADS,
        },
        "fit": {
            "checkpoint_sha256": run["detector"]["checkpoint_sha256"],
            "input_size": run["detector"]["input_size"],
            "detector": run["detector"]["name"],
            "libreyolo_version": run["detector"]["version"],
            "adapter": run["detector"]["adapter"],
            "instrument_check": instrument,
        },
        "run": {
            "run_id": run["run_id"],
            "video_id": run["video_id"],
            "identity_fingerprint": fingerprint(run["configuration"]),
            "input_sha256": run["input_sha256"],
            "camera_mode": run["camera_mode"],
            "position_reference": run["position_reference"],
            "decoder": run["decoder"],
            "hardware": run["hardware"],
            "provenance": {key: run[key] for key in ("source_commit", "command", "start_time")},
            "dependencies": run["dependencies"],
            "artifact_names": run["outputs"],
        },
        "summary": summary,
        "throughput": throughput(
            summary,
            len(records),
            read_json(run_dir / "machine-load.json")
            if (run_dir / "machine-load.json").is_file()
            else None,
        ),
        "artifacts": artifacts,
        "ffprobe": stream_properties(run_dir / "annotated.mp4"),
        "pts_replay": pts_replay(run_dir / "annotated.mp4", records),
        "independent_replay": replay_record(run_dir / "annotated.mp4", replay, records),
        "cli_path_check": cli_check(cli_log),
        "detections": detection_stats(records, run["configuration"]["detector"]["confidence"]),
        "presence_review": presence_miss_rate(records, read_json(presence_path)),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "cpu_count": os.cpu_count(),
            "torch_threads": TORCH_THREADS,
            "device": "cpu",
        },
        "reproduce": [
            "UV_PROJECT_ENVIRONMENT=$PWD/artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation",
            "uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'",
            "artifacts/rfdetr-env/bin/python tools/annotate/field-v1/real_inference_demo.py fit "
            f"--dataset {SHARED_ARTIFACTS / 'field-v1'} "
            f"--checkpoint {SHARED_ARTIFACTS / 'pretrained/rf-detr-nano.pth'} "
            "--output artifacts/real-inference-demo",
            "artifacts/rfdetr-env/bin/python tools/annotate/field-v1/real_inference_demo.py run "
            f"--dataset {SHARED_ARTIFACTS / 'field-v1'} "
            f"--fit artifacts/real-inference-demo --clip {clip.resolve()} "
            "--config configs/pipeline.yaml --output artifacts/real-inference-demo/outputs",
            "artifacts/rfdetr-env/bin/octopus render "
            f"--input {clip.resolve()} --records {run_dir / 'frames.jsonl'} "
            f"--metadata {run_dir / 'run.json'} --output {run_dir / 'rerendered.mp4'}",
            "artifacts/rfdetr-env/bin/python tools/annotate/field-v1/real_inference_demo.py verify "
            f"--run-dir {run_dir} --clip {clip.resolve()} --presence {presence_path} "
            f"--replay {run_dir / 'rerendered.mp4'} --cli-log {cli_log} "
            "--output tools/annotate/field-v1/verification/real-inference-demo.json",
        ],
    }
    record = portable(record)
    write_json(output, record)
    print(
        json.dumps(
            {
                "artifacts": {name: item["sha256"] for name, item in artifacts.items()},
                "pts_identical_within_1ms": record["pts_replay"]["identical_within_1ms"],
                "max_abs_deviation_s": record["pts_replay"]["max_abs_deviation_s"],
                "detections": {
                    key: record["detections"][key]
                    for key in (
                        "frames",
                        "detections",
                        "frames_with_detection_at_display_threshold",
                        "max_confidence",
                    )
                },
                "miss_rate_at_display_threshold": record["presence_review"][
                    "miss_rate_at_display_threshold"
                ],
            },
            indent=2,
        )
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Refit the frozen video-only recipe")
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--checkpoint", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="Process one licensed clip end to end")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--fit", type=Path, required=True)
    run.add_argument("--clip", type=Path, required=True)
    run.add_argument("--config", type=Path, default=PROJECT / "configs/pipeline.yaml")
    run.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="Record the artifacts, FFprobe and PTS replay")
    verify.add_argument("--run-dir", type=Path, required=True)
    verify.add_argument("--clip", type=Path, required=True)
    verify.add_argument("--presence", type=Path, required=True)
    verify.add_argument("--replay", type=Path, help="MP4 written by `octopus render`")
    verify.add_argument("--cli-log", type=Path, help="captured output of `octopus process`")
    verify.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        if checksum(args.checkpoint) != RF_PRETRAINED_SHA256:
            raise ValueError("expected the publisher's verified RF-DETR Nano checkpoint")
        command_fit(args.dataset, args.checkpoint, args.output)
    elif args.command == "run":
        command_run(args.dataset, args.fit, args.clip, args.config, args.output)
    else:
        command_verify(
            args.run_dir, args.clip, args.presence, args.replay, args.cli_log, args.output
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
