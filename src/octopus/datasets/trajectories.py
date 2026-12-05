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
from octopus.types import CameraState, center, transform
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


def _collect_one(
    root: Path, asset: Asset, config: PipelineConfig, detector: Detector | None, cohort: Cohort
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
    last_association: dict[int, int] = {}
    association_start: dict[int, float] = {}
    segments: Counter = Counter()
    candidates = []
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
        if previous_reference != state.reference_id:
            last_association.clear()
            association_start.clear()
            oracle.clear()
            previous_reference = state.reference_id
        if not reviewed(labels, frame.index):
            mot.discontinuity()
            for gt_id in list(segments):
                segments[gt_id] += 1
            oracle.clear()
            last_association.clear()
            continue
        reliable = state.image_to_reference is not None
        if not reliable:
            for gt_id in list(segments):
                segments[gt_id] += 1
            oracle.clear()
        accepted = {a.track_id: a for a in frame_annotations if not a.identity_ambiguous}
        if record is not None:
            matches = mot.add(
                frame.index,
                stamp,
                {key: a.bbox_xyxy for key, a in accepted.items()},
                {
                    t.track_id: t.bbox_xyxy
                    for t in record.tracks
                    if t.observed and t.status == "confirmed"
                },
                [a.bbox_xyxy for a in frame_annotations if a.identity_ambiguous],
            )
            for gt_id, track_id in matches.items():
                if last_association.get(gt_id) != track_id:
                    association_start[gt_id] = stamp
                last_association[gt_id] = track_id
        else:
            matches = {}
        for label in frame_annotations:
            gt_id = label.track_id
            if gt_id not in segments:
                segments[gt_id] = 0
            if label.identity_ambiguous:
                segments[gt_id] += 1
                continue
            if not reliable:
                if stamp >= next_origin.get(gt_id, -math.inf) - 1e-8:
                    cohort.origins["camera_unreliable"] += 1
                    next_origin[gt_id] = stamp + 1 / cfg.sample_rate_hz
                continue
            key = state.reference_id, gt_id, segments[gt_id]
            point = annotation_point(label, state)
            canonical[key].append(point)
            history_points = oracle[key]
            history_points.append(point)
            prune(history_points, stamp, cfg)
            if stamp < next_origin.get(gt_id, -math.inf) - 1e-8:
                continue
            next_origin[gt_id] = stamp + 1 / cfg.sample_rate_hz
            past = sample(history_points, stamp, cfg)
            if past is None or len(history_points) < cfg.minimum_confirmed_observations:
                cohort.origins["insufficient_oracle_history"] += 1
                continue
            cohort.origins["eligible"] += 1
            if pipeline is not None:
                track_id = matches.get(gt_id)
                if track_id is None:
                    cohort.origins["unmatched_deployed_origin"] += 1
                    past = None
                elif stamp - association_start[gt_id] < cfg.observation_seconds - 1e-8:
                    cohort.origins["identity_warmup"] += 1
                    past = None
                else:
                    past = sample(pipeline.histories[track_id], stamp, cfg)
                    if past is None:
                        cohort.origins["insufficient_deployed_history"] += 1
            candidates.append((key, stamp, past, point.position, frame.index))
    stamp_index = {
        key: np.array([p.timestamp for p in points]) for key, points in canonical.items()
    }
    for key, stamp, past, actual_origin, frame_index in candidates:
        grid = stamp + step_offsets
        actual_target, mask = targets(
            canonical[key],
            stamp_index[key],
            stamp,
            grid,
            np.array(actual_origin),
            diagonal,
            cfg.max_target_gap_s,
        )
        for i, valid in enumerate(mask, 1):
            cohort.origins[f"target_{i}"] += int(valid)
        if not mask.any():
            cohort.origins["no_future_target"] += 1
        if past is None:
            continue
        moving = (
            bool(np.linalg.norm(actual_target[-1]) >= cfg.moving_threshold_diagonal)
            if mask[-1]
            else None
        )
        displacement = actual_target + (np.array(actual_origin) - past.positions[-1]) / diagonal
        displacement[~mask] = 0
        cohort.windows.append(
            Window(
                f"{asset.asset_id}:{key[0]}:{key[1]}:{frame_index}",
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
