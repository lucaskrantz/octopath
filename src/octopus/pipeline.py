from __future__ import annotations

import math
import platform
import resource
import sys
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from octopus.config import PipelineConfig
from octopus.detection.interface import Detector
from octopus.forecasting.interface import Forecaster
from octopus.io import atomic_text, checksum, fingerprint, provenance, write_json
from octopus.tracking.association import AssociationTracker
from octopus.tracking.history import Observation, prune, sample
from octopus.tracking.interface import Tracker
from octopus.types import (
    Box,
    CameraState,
    Forecast,
    ForecastStatus,
    ForecastStep,
    FrameRecord,
    Image,
    TrackRecord,
    Uncertainty,
    VideoFrame,
    center,
    transform,
)
from octopus.video.camera import Camera
from octopus.video.decode import Decoder
from octopus.video.encode import Encoder, copy_audio
from octopus.visualization.renderer import Renderer


class CameraEstimator(Protocol):
    step: np.ndarray

    def update(self, frame: VideoFrame, foreground: list[Box]) -> CameraState: ...


class FrameSource(Protocol):
    def metadata(self) -> dict: ...
    def __iter__(self) -> Iterator[VideoFrame]: ...


class Overlay(Protocol):
    def overlay(self, image: Image, record: FrameRecord) -> Image: ...


class Pipeline:
    def __init__(
        self,
        config: PipelineConfig,
        detector: Detector,
        forecaster: Forecaster | None,
        horizon: float | None = None,
        calibration: dict | None = None,
        tracker: Tracker | None = None,
        camera: CameraEstimator | None = None,
    ):
        self.config = config
        self.detector = detector
        self.forecaster = forecaster
        self.tracker = tracker or AssociationTracker(config.tracker)
        self.camera = camera or Camera(config.camera)
        self.steps = config.forecast.horizon_steps(
            horizon if horizon is not None else config.forecast.prediction_seconds
        )
        self.calibration = calibration
        self.histories: dict[int, deque[Observation]] = defaultdict(deque)
        self.reference_id: str | None = None
        self.stats: dict[str, float] = defaultdict(float)

    def update(self, frame: VideoFrame, video_id: str) -> FrameRecord:
        height, width = frame.image.shape[:2]
        timestamp = frame.timestamp
        started = time.perf_counter()
        detections = self.detector.detect(frame)
        self.stats["detector"] += time.perf_counter() - started
        stage = time.perf_counter()
        camera = self.camera.update(frame, [d.bbox_xyxy for d in detections])
        self.stats["camera"] += time.perf_counter() - stage
        stage = time.perf_counter()
        if self.reference_id is None or camera.reason == "scene_reset":
            self.tracker.reset()
        if self.reference_id != camera.reference_id:
            self.histories.clear()
            self.reference_id = camera.reference_id
        motion = self.camera.step if camera.image_to_reference is not None else None
        tracks = self.tracker.update(detections, timestamp, frame.image, motion)
        self.stats["tracker"] += time.perf_counter() - stage
        stage = time.perf_counter()
        cfg = self.config.forecast
        active_ids = {t.track_id for t in tracks}
        self.histories = defaultdict(
            deque, {k: v for k, v in self.histories.items() if k in active_ids}
        )
        matrix = camera.image_to_reference
        inverse = np.linalg.inv(matrix) if matrix is not None else None
        diagonal = math.hypot(width, height)
        result = []
        for track in tracks:
            history = self.histories[track.track_id]
            detection = track.detection
            measured = detection is not None
            box = track.box
            image_xy = center(box)
            reference_xy = transform(image_xy, matrix) if matrix is not None else None
            gap = timestamp - history[-1].timestamp if history else 0
            stale = measured and gap > cfg.max_observation_gap_seconds + 1e-8
            if matrix is None or stale:
                history.clear()
            if measured and reference_xy is not None and matrix is not None:
                a = transform((box[0], box[1]), matrix)
                b = transform((box[2], box[1]), matrix)
                c = transform((box[0], box[3]), matrix)
                history.append(
                    Observation(timestamp, reference_xy, (math.dist(a, b), math.dist(a, c)))
                )
            prune(history, timestamp, cfg)
            confirmed = track.observations >= self.config.tracker.minimum_confirmed_observations
            status = "confirmed" if confirmed else "tentative"
            past = sample(history, timestamp, cfg)
            reasons: list[ForecastStatus] = []
            if not measured:
                reasons.append("lost")
            if matrix is None:
                reasons.append("camera_unreliable")
            if not confirmed or track.observations < cfg.minimum_confirmed_observations:
                reasons.append("unconfirmed")
            if stale:
                reasons.append("stale_observation")
            if past is None:
                reasons.append("insufficient_history")
            if self.forecaster is None:
                reasons.append("model_unavailable")
            forecast = None
            if (
                not reasons
                and self.forecaster is not None
                and past is not None
                and inverse is not None
            ):
                displacement = np.asarray(self.forecaster.predict(past, diagonal))
                if (
                    displacement.shape != (cfg.future_steps, 2)
                    or not np.isfinite(displacement).all()
                ):
                    reasons.append("invalid_input")
                else:
                    forecast = self._forecast(
                        timestamp,
                        camera.reference_id,
                        past.positions[-1],
                        displacement,
                        diagonal,
                        inverse,
                        self.forecaster.model_id,
                    )
            result.append(
                TrackRecord(
                    track_id=track.track_id,
                    status=status if measured else "lost",
                    observed=measured,
                    matched_detection_id=detection.detection_id if detection is not None else None,
                    bbox_xyxy=box,
                    position_xy=image_xy,
                    reference_position_xy=reference_xy,
                    last_observed_timestamp_s=track.last_seen,
                    age_s=timestamp - track.start,
                    missing_duration_s=timestamp - track.last_seen,
                    forecast_status=reasons[0] if reasons else "available",
                    forecast=forecast,
                    forecast_reasons=list(reasons),
                )
            )
        self.stats["forecaster"] += time.perf_counter() - stage
        return FrameRecord(
            video_id=video_id,
            frame_index=frame.index,
            timestamp_s=timestamp,
            image_width=width,
            image_height=height,
            camera=camera,
            detections=detections,
            tracks=result,
            inference_ms=(time.perf_counter() - started) * 1000,
        )

    def _forecast(
        self,
        timestamp: float,
        reference_id: str,
        origin: np.ndarray,
        displacement: np.ndarray,
        diagonal: float,
        inverse: np.ndarray,
        model_id: str,
    ) -> Forecast:
        cfg = self.config.forecast
        calibration = self.calibration or {}
        radii = calibration.get("radii_normalized", [])
        calibrated = bool(radii and any(r is not None for r in radii[: self.steps]))
        uncertainty = (
            Uncertainty(
                status="available",
                method="empirical_radial_validation_quantile",
                nominal_coverage=calibration["nominal_coverage"],
                validation_calibration_id=calibration["calibration_id"],
            )
            if calibrated
            else Uncertainty(
                status="unavailable", reason=calibration.get("reason", "no applicable calibration")
            )
        )
        steps = []
        for i in range(self.steps):
            dt = (i + 1) / cfg.sample_rate_hz
            point = cast(tuple[float, float], tuple((origin + displacement[i] * diagonal).tolist()))
            radius = radii[i] if i < len(radii) else None
            steps.append(
                ForecastStep(
                    dt_s=dt,
                    target_timestamp_s=timestamp + dt,
                    reference_xy=point,
                    projected_image_xy=transform(point, inverse),
                    uncertainty_radius_reference_px=radius * diagonal
                    if radius is not None
                    else None,
                )
            )
        return Forecast(
            model_id=model_id,
            origin_timestamp_s=timestamp,
            reference_id=reference_id,
            sample_rate_hz=cfg.sample_rate_hz,
            horizon_s=self.steps / cfg.sample_rate_hz,
            steps=steps,
            uncertainty=uncertainty,
        )


TRAJECTORY_SCHEMA = pa.schema(
    [
        ("schema_version", pa.int16()),
        ("video_id", pa.string()),
        ("frame_index", pa.int64()),
        ("timestamp_s", pa.float64()),
        ("track_id", pa.int64()),
        ("status", pa.string()),
        ("observed", pa.bool_()),
        ("reference_id", pa.string()),
        ("position_reference", pa.string()),
        ("camera_status", pa.string()),
        ("position_xy", pa.list_(pa.float64())),
        ("reference_position_xy", pa.list_(pa.float64())),
        ("forecast_status", pa.string()),
    ]
)


def process_video(
    source: Path,
    root: Path,
    pipeline: Pipeline,
    metadata: dict,
    visualize: bool,
    *,
    decoder_factory: Callable[[Path], FrameSource] = Decoder,
    renderer_factory: Callable[..., Overlay] = Renderer,
    warmup_frames: int = 0,
) -> Path:
    source = source.resolve(strict=True)
    cfg = pipeline.config
    source_sha = checksum(source)
    identity = {
        **metadata,
        "input_sha256": source_sha,
        "configuration": cfg.model_dump(mode="json"),
        "visualize": visualize,
        "horizon_steps": pipeline.steps,
    }
    run_id = "run-" + fingerprint(identity)[:16]
    base = root / run_id
    counter = 1
    while True:
        work = base if counter == 1 else root / f"{run_id}-{counter:02}"
        try:
            work.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            counter += 1
    video_id = "video-" + source_sha[:16]
    files = ["frames.jsonl", "trajectories.parquet", "summary.json", "resolved-config.yaml"]
    if visualize:
        files.append("annotated.mp4")
    run = {
        **identity,
        **provenance(),
        "schema_version": 1,
        "run_id": work.name,
        "video_id": video_id,
        "input_path": str(source),
        "camera_mode": cfg.camera.mode,
        "position_reference": "bbox_center",
        "start_time": datetime.now(UTC).isoformat(),
        "hardware": platform.platform(),
        "status": "running",
        "outputs": files,
    }
    write_json(work / "run.json", run)
    started = time.perf_counter()
    timing: dict[str, float] = defaultdict(float)
    frames = decoded = forecasts = track_frames = 0
    tracks: set[int] = set()
    suppression: Counter = Counter()
    camera_statuses: Counter = Counter()
    latencies = []
    benchmark_started = started
    rows = []
    try:
        decoder = decoder_factory(source)
        video = decoder.metadata()
        run["decoder"] = video
        run["image_width"], run["image_height"] = video["width"], video["height"]
        write_json(work / "run.json", run)
        atomic_text(work / "resolved-config.yaml", yaml.safe_dump(identity["configuration"]))
        renderer = renderer_factory(cfg.render) if visualize else None
        staged_video = work / "annotated.mp4.partial"
        origin = 0.0
        with ExitStack() as stack:
            writer = stack.enter_context(
                pq.ParquetWriter(work / "trajectories.parquet.partial", TRAJECTORY_SCHEMA)
            )
            stream = stack.enter_context((work / "frames.jsonl.partial").open("w"))
            encoder = (
                stack.enter_context(Encoder(staged_video, video["nominal_fps"]))
                if visualize
                else None
            )
            before_decode = time.perf_counter()
            for frame in decoder:
                timing["decode"] += time.perf_counter() - before_decode
                decoded += 1
                if frame.index == 0:
                    origin = frame.timestamp
                if frame.index == warmup_frames:
                    benchmark_started = before_decode
                record = pipeline.update(frame, video_id)
                camera_statuses[record.camera.status] += 1
                stream.write(record.model_dump_json() + "\n")
                for track in record.tracks:
                    tracks.add(track.track_id)
                    track_frames += 1
                    if track.forecast is None:
                        suppression[track.forecast_status] += 1
                    else:
                        forecasts += 1
                    rows.append(
                        {
                            "schema_version": 1,
                            "video_id": video_id,
                            "frame_index": frame.index,
                            "timestamp_s": frame.timestamp,
                            "reference_id": record.camera.reference_id,
                            "camera_status": record.camera.status,
                            **track.model_dump(
                                include={
                                    "track_id",
                                    "status",
                                    "observed",
                                    "position_reference",
                                    "position_xy",
                                    "reference_position_xy",
                                    "forecast_status",
                                }
                            ),
                        }
                    )
                if len(rows) >= 4096:
                    writer.write_table(pa.Table.from_pylist(rows, schema=TRAJECTORY_SCHEMA))
                    rows.clear()
                if renderer is not None and encoder is not None:
                    stage = time.perf_counter()
                    encoder.push(frame, renderer.overlay(frame.image, record))
                    timing["renderer"] += time.perf_counter() - stage
                frames += 1
                if frame.index >= warmup_frames:
                    latencies.append(time.perf_counter() - before_decode)
                before_decode = time.perf_counter()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=TRAJECTORY_SCHEMA))
            if not frames:
                raise ValueError("no video frames processed")
        benchmark_elapsed = time.perf_counter() - benchmark_started
        rendered = None
        if encoder is not None:
            rendered = encoder.validate()
            if cfg.render.audio and video["has_audio"]:
                remuxed = work / "audio.mp4.partial"
                copy_audio(source, staged_video, remuxed, origin)
                encoder.path = remuxed
                encoder.validate()
                staged_video.unlink()
                remuxed.rename(staged_video)
        elapsed = time.perf_counter() - started
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        summary = {
            "schema_version": 1,
            "status": "finished",
            "frames_decoded": decoded,
            "frames_processed": frames,
            "elapsed_s": elapsed,
            "effective_fps": frames / elapsed,
            "timings_s": {"renderer": 0.0, **timing, **pipeline.stats},
            "peak_process_memory_bytes": peak,
            "track_count": len(tracks),
            "track_frame_count": track_frames,
            "forecast_availability_rate": forecasts / track_frames if track_frames else None,
            "forecast_suppression_counts": dict(suppression),
            "camera_status_counts": dict(camera_statuses),
            "warnings": ["camera reference unreliable in some frames"]
            if camera_statuses["unreliable"]
            else [],
            "rendered_video": rendered,
            "warmup_frames": min(warmup_frames, frames),
            "post_warmup_fps": len(latencies) / benchmark_elapsed if latencies else None,
            "latency_ms": {
                f"p{q}": float(np.percentile(latencies, q) * 1000) for q in (50, 90, 95, 99)
            }
            if latencies
            else {},
        }
        for output in (
            "trajectories.parquet",
            "frames.jsonl",
            *(["annotated.mp4"] if visualize else []),
        ):
            (work / f"{output}.partial").rename(work / output)
        write_json(work / "summary.json", summary)
        run["output_sha256"] = {name: checksum(work / name) for name in files}
        run["status"] = "finished"
        write_json(work / "run.json", run)
    except BaseException as error:
        run["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        run["error"] = str(error) or type(error).__name__
        write_json(
            work / "summary.json",
            {
                "schema_version": 1,
                "status": run["status"],
                "frames_decoded": decoded,
                "frames_processed": frames,
                "error": run["error"],
            },
        )
        write_json(work / "run.json", run)
        raise
    return work
