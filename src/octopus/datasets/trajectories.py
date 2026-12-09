import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from octopus.config import PipelineConfig
from octopus.datasets.manifest import Annotation, Asset, read_labels, reviewed
from octopus.detection.interface import Detector
from octopus.evaluation.tracking import MOTSequence
from octopus.io import dataset_path
from octopus.pipeline import Pipeline
from octopus.tracking.history import History, Observation, prune, sample
from octopus.types import CameraState, FrameRecord, center, iou, transform
from octopus.video.camera import Camera
from octopus.video.decode import Decoder


@dataclass(frozen=True)
class Window:
    sample_id: str
    video_id: str
    group: str
    source: str
    gt_id: int
    origin_timestamp: float
    history: History
    target: np.ndarray
    mask: np.ndarray
    diagonal: float
    moving: bool | None


@dataclass
class Cohort:
    windows: list[Window]
    origins: Counter
    mot: dict[str, MOTSequence]


@dataclass(frozen=True)
class ForecastOrigin:
    sample_id: str
    frame_index: int
    ground_truth_id: int
    timestamp_s: float
    reference_id: str
    camera_reason: str | None
    oracle_status: str
    deployed_status: str
    matched_track_id: int | None
    association_started_s: float | None
    targets: tuple[int, ...]
    latest_oracle_observation_s: float | None
    latest_deployed_observation_s: float | None


@dataclass(frozen=True)
class _Candidate:
    key: tuple[str, int, int]
    frame: int
    stamp: float
    camera_reason: str | None
    oracle: History | None
    deployed: History | None
    oracle_status: str
    deployed_status: str
    track_id: int | None
    association_started_s: float | None


def collect_pair(
    root: Path, asset: Asset, config: PipelineConfig, detector: Detector
) -> tuple[Cohort, Cohort, list[ForecastOrigin]]:
    """Compare histories and targets in the same causal, detector-masked camera reference."""
    oracle, deployed, requests = Cohort([], Counter(), {}), Cohort([], Counter(), {}), []
    _collect_one(root, asset, config, detector, deployed, oracle, requests)
    return oracle, deployed, requests


def targets(
    points: list[Observation],
    stamps: np.ndarray,
    now: float,
    grid: np.ndarray,
    origin: np.ndarray,
    diagonal: float,
    max_gap: float,
) -> tuple[np.ndarray, np.ndarray]:
    result = np.zeros((len(grid), 2), dtype=np.float32)
    mask = np.zeros(len(grid), dtype=bool)
    if not len(stamps):
        return result, mask
    position = np.array([point.position for point in points])
    right = np.searchsorted(stamps, grid - 1e-8)
    for i, index in enumerate(right):
        if index >= len(stamps):
            continue
        if abs(stamps[index] - grid[i]) <= 1e-7:
            point = position[index]
        elif (
            index > 0
            and stamps[index - 1] + 1e-8 >= now
            and stamps[index] - stamps[index - 1] <= max_gap
        ):
            alpha = (grid[i] - stamps[index - 1]) / (stamps[index] - stamps[index - 1])
            point = position[index - 1] * (1 - alpha) + position[index] * alpha
        else:
            continue
        observed_between = stamps[(stamps >= now - 1e-8) & (stamps <= stamps[index])]
        if (
            not len(observed_between)
            or observed_between[0] - now > max_gap
            or (np.diff(observed_between) > max_gap + 1e-8).any()
        ):
            continue
        result[i] = (point - origin) / diagonal
        mask[i] = True
    return result, mask


def annotation_point(annotation: Annotation, camera: CameraState) -> Observation:
    matrix = camera.image_to_reference
    if matrix is None:
        raise ValueError("missing camera transform for annotation")
    x1, y1, x2, y2 = annotation.bbox_xyxy
    corner = transform((x1, y1), matrix)
    width = math.dist(corner, transform((x2, y1), matrix))
    height = math.dist(corner, transform((x1, y2), matrix))
    return Observation(
        annotation.timestamp_s, transform(center(annotation.bbox_xyxy), matrix), (width, height)
    )


def collect(
    root: Path, assets: list[Asset], config: PipelineConfig, detector: Detector | None = None
) -> Cohort:
    cohort = Cohort([], Counter(), {})
    for asset in assets:
        if asset.media_type != "video" or asset.annotation_status != "reviewed":
            continue
        _collect_one(root, asset, config, detector, cohort)
    return cohort


def _missing_match(record: FrameRecord, label: Annotation, low_confidence: float) -> str:
    if not any(
        d.confidence >= low_confidence and iou(d.bbox_xyxy, label.bbox_xyxy) >= 0.5
        for d in record.detections
    ):
        return "missing_detection"
    return "no_confirmed_match"


def _collect_one(
    root: Path,
    asset: Asset,
    config: PipelineConfig,
    detector: Detector | None,
    cohort: Cohort,
    oracle_companion: Cohort | None = None,
    requests: list[ForecastOrigin] | None = None,
) -> None:
    labels = read_labels(root, asset)
    annotations: dict[int, list[Annotation]] = defaultdict(list)
    for label in labels.annotations:
        annotations[label.frame_index].append(label)
    cfg = config.forecast
    # Explicit, reviewed static/stabilised media use a fixed source reference.
    if asset.camera_mode in {"static", "stabilised"} and config.camera.mode == "auto":
        config = config.model_copy(
            update={"camera": config.camera.model_copy(update={"mode": "static"})}
        )
    pipeline = Pipeline(config, detector, None) if detector is not None else None
    camera = Camera(config.camera)
    mot = MOTSequence()
    if pipeline is not None:
        cohort.mot[asset.asset_id] = mot
    diagonal = math.hypot(asset.width, asset.height)
    canonical: dict[tuple[str, int, int], list[Observation]] = defaultdict(list)
    oracle: dict[tuple[str, int, int], deque[Observation]] = defaultdict(deque)
    associations: dict[int, tuple[int, float, float]] = {}
    segments: Counter = Counter()
    candidates: list[_Candidate] = []
    next_origin: dict[int, float] = {}
    previous_reference = None
    step_offsets = np.arange(1, cfg.future_steps + 1) / cfg.sample_rate_hz
    video_id = asset.video_id or asset.asset_id
    for frame in Decoder(dataset_path(root, asset.relative_path)):
        stamp = frame.timestamp
        frame_annotations = annotations[frame.index]
        record = pipeline.update(frame, video_id) if pipeline is not None else None
        state = (
            record.camera
            if record is not None
            else camera.update(frame, [a.bbox_xyxy for a in frame_annotations])
        )
        reliable = state.image_to_reference is not None
        if previous_reference != state.reference_id or not reliable:
            associations.clear()
            oracle.clear()
            previous_reference = state.reference_id
        if not reviewed(labels, frame.index) or not reliable:
            for gt_id in segments:
                segments[gt_id] += 1
        if not reviewed(labels, frame.index):
            mot.discontinuity()
            oracle.clear()
            associations.clear()
            continue
        accepted = {a.track_id: a for a in frame_annotations if not a.identity_ambiguous}
        matches, tracks = {}, {}
        if record is not None:
            tracks = {
                t.track_id: t for t in record.tracks if t.observed and t.status == "confirmed"
            }
            matches = mot.add(
                frame.index,
                stamp,
                {key: a.bbox_xyxy for key, a in accepted.items()},
                {key: t.bbox_xyxy for key, t in tracks.items()},
                [a.bbox_xyxy for a in frame_annotations if a.identity_ambiguous],
            )
            matched_identities = {track_id: gt_id for gt_id, track_id in matches.items()}
            for gt_id, (track_id, _, _) in list(associations.items()):
                if matched_identities.get(track_id, gt_id) != gt_id:
                    del associations[gt_id]
            for gt_id, track_id in matches.items():
                previous, start, last_seen = associations.get(gt_id, (track_id, stamp, stamp))
                if (
                    previous != track_id
                    or stamp - last_seen > cfg.max_observation_gap_seconds + 1e-8
                ):
                    start = stamp
                if reliable:
                    associations[gt_id] = track_id, start, stamp
        for label in frame_annotations:
            gt_id = label.track_id
            segments.setdefault(gt_id, 0)
            if label.identity_ambiguous:
                segments[gt_id] += 1
                associations.pop(gt_id, None)
                continue
            key = state.reference_id, gt_id, segments[gt_id]
            requested = stamp >= next_origin.get(gt_id, -math.inf) - 1e-8
            past = None
            oracle_status = "camera_unreliable"
            if reliable:
                point = annotation_point(label, state)
                canonical[key].append(point)
                history_points = oracle[key]
                history_points.append(point)
                prune(history_points, stamp, cfg)
                if requested:
                    past = sample(history_points, stamp, cfg)
                    if len(history_points) < cfg.minimum_confirmed_observations:
                        past = None
                oracle_status = "available" if past is not None else "insufficient_oracle_history"
            if not requested:
                continue
            next_origin[gt_id] = stamp + 1 / cfg.sample_rate_hz
            track_id = matches.get(gt_id)
            association = associations.get(gt_id) if track_id is not None else None
            association_start = association[1] if association is not None else None
            runtime = None
            deployed_status = oracle_status
            if record is not None and pipeline is not None and past is not None:
                if track_id is None:
                    deployed_status = _missing_match(record, label, config.tracker.low_confidence)
                elif (
                    association_start is None
                    or stamp - association_start < cfg.observation_seconds - 1e-8
                ):
                    deployed_status = "identity_warmup"
                else:
                    reasons = set(tracks[track_id].forecast_reasons) - {"model_unavailable"}
                    if not reasons:
                        runtime = sample(pipeline.histories[track_id], stamp, cfg)
                    deployed_status = (
                        "available" if runtime is not None else tracks[track_id].forecast_status
                    )
                    if deployed_status == "model_unavailable":
                        deployed_status = "insufficient_deployed_history"
            candidates.append(
                _Candidate(
                    key,
                    frame.index,
                    stamp,
                    state.reason,
                    past,
                    runtime,
                    oracle_status,
                    deployed_status,
                    track_id,
                    association_start,
                )
            )
    stamp_index = {
        key: np.array([p.timestamp for p in points]) for key, points in canonical.items()
    }
    for candidate in candidates:
        key, stamp = candidate.key, candidate.stamp
        sample_id = f"{asset.asset_id}:{key[0]}:{key[1]}:{candidate.frame}"
        target_steps: tuple[int, ...] = ()
        if candidate.oracle is not None:
            origin = candidate.oracle.positions[-1]
            actual_target, mask = targets(
                canonical[key],
                stamp_index[key],
                stamp,
                stamp + step_offsets,
                origin,
                diagonal,
                cfg.max_target_gap_s,
            )
            target_steps = tuple(i for i, valid in enumerate(mask, 1) if valid)
            moving = (
                bool(np.linalg.norm(actual_target[-1]) >= cfg.moving_threshold_diagonal)
                if mask[-1]
                else None
            )
            for destination, past in (
                (cohort, candidate.deployed if pipeline is not None else candidate.oracle),
                (oracle_companion, candidate.oracle),
            ):
                if destination is None or past is None:
                    continue
                displacement = actual_target + (origin - past.positions[-1]) / diagonal
                displacement[~mask] = 0
                destination.windows.append(
                    Window(
                        sample_id,
                        video_id,
                        asset.recording_group_id,
                        asset.source_id,
                        key[1],
                        stamp,
                        past,
                        displacement,
                        mask,
                        diagonal,
                        moving,
                    )
                )
        _count_origin(
            cohort,
            candidate.oracle_status,
            candidate.deployed_status if pipeline is not None else candidate.oracle_status,
            target_steps,
            cfg.future_steps,
        )
        if oracle_companion is not None:
            _count_origin(
                oracle_companion,
                candidate.oracle_status,
                candidate.oracle_status,
                target_steps,
                cfg.future_steps,
            )
        if requests is not None:
            for history in (candidate.oracle, candidate.deployed):
                if history is not None and (
                    (history.timestamps > stamp + 1e-8).any()
                    or any(p.timestamp > stamp + 1e-8 for p in history.observations)
                ):
                    raise ValueError(f"noncausal history at {sample_id}")
            requests.append(
                ForecastOrigin(
                    sample_id,
                    candidate.frame,
                    key[1],
                    stamp,
                    key[0],
                    candidate.camera_reason,
                    candidate.oracle_status,
                    candidate.deployed_status,
                    candidate.track_id,
                    candidate.association_started_s,
                    target_steps,
                    candidate.oracle.observations[-1].timestamp
                    if candidate.oracle is not None
                    else None,
                    candidate.deployed.observations[-1].timestamp
                    if candidate.deployed is not None
                    else None,
                )
            )


def _count_origin(
    cohort: Cohort, oracle_status: str, forecast_status: str, steps: tuple[int, ...], count: int
) -> None:
    if oracle_status != "available":
        cohort.origins[oracle_status] += 1
        return
    cohort.origins["eligible"] += 1
    if forecast_status in {"missing_detection", "no_confirmed_match"}:
        cohort.origins["unmatched_deployed_origin"] += 1
    elif forecast_status == "identity_warmup":
        cohort.origins[forecast_status] += 1
    elif forecast_status != "available":
        cohort.origins["insufficient_deployed_history"] += 1
    for i in range(1, count + 1):
        cohort.origins[f"target_{i}"] += int(i in steps)
    if not steps:
        cohort.origins["no_future_target"] += 1
