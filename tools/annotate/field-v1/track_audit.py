"""Audit field-v1 development tracking with a shared detector stream."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from statistics import median
from typing import get_args

import numpy as np

from octopus.config import CameraMode, PipelineConfig, load_config
from octopus.datasets.manifest import Asset, load_manifest, read_labels, reviewed
from octopus.datasets.split import prepared_path
from octopus.detection.interface import Detector
from octopus.detection.yolo import YoloDetector
from octopus.evaluation.detection import detection_metrics
from octopus.evaluation.tracking import MOTSequence, mot_metrics
from octopus.forecasting.baselines import Baseline
from octopus.io import checksum, dataset_path, fingerprint, provenance, read_json, write_json
from octopus.pipeline import Pipeline
from octopus.types import (
    Box,
    CameraState,
    Detection,
    FrameRecord,
    Point,
    VideoFrame,
    center,
    transform,
)
from octopus.video.camera import Camera
from octopus.video.decode import Decoder

REVIEW = Path(__file__).resolve().parent
MODES = get_args(CameraMode)
BACKENDS = ("bytetrack", "botsort")
POLICIES = (*MODES, "manifest_auto", "audited")
AUDIT_MASK_MARGIN_PX = 24


@dataclass
class SharedDetections:
    detections: list[Detection] = field(default_factory=list)

    def detect(self, frame: VideoFrame) -> list[Detection]:
        return self.detections


class SharedCamera:
    def __init__(self, camera: Camera):
        self.camera = camera
        self.state: CameraState | None = None
        self.step = self.camera.step

    def advance(self, frame: VideoFrame, foreground: list[Box]) -> CameraState:
        self.state = self.camera.update(frame, foreground)
        self.step = self.camera.step
        return self.state

    def update(self, frame: VideoFrame, foreground: list[Box]) -> CameraState:
        if self.state is None:
            raise RuntimeError("advance the shared camera before replay")
        return self.state


class TrackingScore:
    def __init__(self) -> None:
        self.mot = MOTSequence()
        self.matches: dict[int, dict[int, int]] = {}
        self.forecast_counts: Counter = Counter()

    def add(self, record: FrameRecord, truth: dict[int, Box], ignored: list[Box]) -> None:
        tracks = {t.track_id: t for t in record.tracks}
        matched = self.mot.add(
            record.frame_index,
            record.timestamp_s,
            truth,
            {i: t.bbox_xyxy for i, t in tracks.items() if t.observed and t.status == "confirmed"},
            ignored,
        )
        self.matches[record.frame_index] = matched
        # A stationary baseline exercises the real observation/history gate.
        self.forecast_counts["reference_instances"] += len(truth)
        self.forecast_counts["matched_instances"] += len(matched)
        self.forecast_counts["matched_history_ready"] += sum(
            tracks[i].forecast is not None for i in matched.values()
        )
        self.forecast_counts["reviewed_track_records"] += len(tracks)
        self.forecast_counts["history_ready_track_records"] += sum(
            t.forecast is not None for t in tracks.values()
        )

    def recovery(self, event: dict) -> dict:
        gt = event["track_id"]
        before = self._event_matches(gt, event["before_frames"])
        after = self._event_matches(gt, event["after_frames"])
        return {
            **event,
            "last_match_before": before[-1] if before else None,
            "first_match_after": after[0] if after else None,
            "same_id_recovered": before[-1][1] == after[0][1] if before and after else None,
        }

    def _event_matches(self, gt: int, bounds: list[int]) -> list[tuple[int, int]]:
        begin, end = bounds
        return [
            (i, self.matches[i][gt]) for i in range(begin, end + 1) if gt in self.matches.get(i, {})
        ]


def summarize_camera(states: list[CameraState]) -> dict:
    unreliable_ranges = []
    for unreliable, group in groupby(
        enumerate(states), key=lambda row: row[1].status == "unreliable"
    ):
        frames = [index for index, _ in group]
        if unreliable:
            unreliable_ranges.append([frames[0], frames[-1]])
    return {
        "state_counts": dict(Counter(state.status for state in states)),
        "reference_changes": sum(
            a.reference_id != b.reference_id for a, b in zip(states, states[1:])
        ),
        "unreliable_reasons": dict(
            Counter(state.reason for state in states if state.status == "unreliable")
        ),
        "unreliable_frame_ranges": unreliable_ranges,
    }


def audit_masks(landmarks: dict) -> list[Box]:
    masks = []
    for trajectory in landmarks.values():
        x, y = zip(*trajectory.values(), strict=True)
        margin = AUDIT_MASK_MARGIN_PX
        masks.append((min(x) - margin, min(y) - margin, max(x) + margin, max(y) + margin))
    return masks


def audit_residuals(states: list[CameraState], landmarks: dict, diagonal: float) -> dict:
    distances = []
    image_distances = []
    visible = 0
    for trajectory in landmarks.values():
        origins: dict[str, tuple[Point, Point]] = {}
        for index, xy in sorted(trajectory.items(), key=lambda item: int(item[0])):
            state = states[int(index)]
            if state.image_to_reference is None:
                continue
            visible += 1
            image_point = tuple(xy)
            point = transform(image_point, state.image_to_reference)
            if state.reference_id in origins:
                origin, image_origin = origins[state.reference_id]
                distances.append(math.dist(point, origin))
                image_distances.append(math.dist(image_point, image_origin))
            else:
                origins[state.reference_id] = point, image_point
    return {
        "landmarks": len(landmarks),
        "marked_observations": sum(map(len, landmarks.values())),
        "observations_with_reference": visible,
        "residuals": len(distances),
        "median_px": median(distances) if distances else None,
        "p95_px": float(np.percentile(distances, 95)) if distances else None,
        "p95_image_px_on_same_pairs": float(np.percentile(image_distances, 95))
        if image_distances
        else None,
        "p95_fraction_of_diagonal": float(np.percentile(distances, 95) / diagonal)
        if distances
        else None,
    }


def mantle_motion(
    measurement: dict, states: list[CameraState], truth: dict[int, dict[int, Box]]
) -> dict:
    """Mantle-relative displacement over one audited interval.

    A successful measurement keeps its recorded shape. A mark whose audited camera mode lost its
    reference at that frame is recorded as unavailable instead of raised: the displacement is
    then unmeasurable, and which checkpoint leaves too few background features to keep the
    reference is itself worth recording.
    """
    mantle = []
    box_centers = []
    reference_ids = set()
    for index, xy in sorted(measurement["points"].items(), key=lambda item: int(item[0])):
        i = int(index)
        state = states[i]
        if state.image_to_reference is None:
            return {
                **measurement,
                "available": False,
                "unavailable_mark": i,
                "unavailable_reason": state.reason,
            }
        reference_ids.add(state.reference_id)
        mantle.append(np.array(transform(tuple(xy), state.image_to_reference)))
        box_centers.append(
            np.array(transform(center(truth[i][measurement["track_id"]]), state.image_to_reference))
        )
    if len(reference_ids) != 1:
        raise ValueError("mantle interval crosses a reference change")
    mantle_delta = np.array(mantle) - mantle[0]
    box_delta = np.array(box_centers) - box_centers[0]
    return {
        **measurement,
        "mantle_end_displacement_px": float(np.linalg.norm(mantle_delta[-1])),
        "box_end_displacement_px": float(np.linalg.norm(box_delta[-1])),
        "mantle_peak_displacement_px": float(np.linalg.norm(mantle_delta, axis=1).max()),
        "box_peak_displacement_px": float(np.linalg.norm(box_delta, axis=1).max()),
        "peak_box_mantle_disagreement_px": float(
            np.linalg.norm(box_delta - mantle_delta, axis=1).max()
        ),
    }


def score_clip(
    dataset: Path,
    asset: Asset,
    config: PipelineConfig,
    detector: Detector,
    evidence: dict,
    scores_type: type[TrackingScore] = TrackingScore,
) -> tuple[dict, dict[str, TrackingScore], list[dict]]:
    clip = asset.asset_id.removeprefix("field-v1-")
    labels = read_labels(dataset, asset)
    annotations: dict[int, list] = {}
    for label in labels.annotations:
        annotations.setdefault(label.frame_index, []).append(label)

    camera_configs = {mode: config.camera.model_copy(update={"mode": mode}) for mode in MODES}
    cameras = {mode: SharedCamera(Camera(settings)) for mode, settings in camera_configs.items()}
    audits = {mode: Camera(settings) for mode, settings in camera_configs.items()}
    states: dict[str, list[CameraState]] = {mode: [] for mode in MODES}
    audit_states: dict[str, list[CameraState]] = {mode: [] for mode in MODES}
    shared = SharedDetections()
    pipes = {
        (mode, backend): Pipeline(
            config.model_copy(
                update={
                    "tracker": config.tracker.model_copy(update={"backend": backend}),
                    "camera": camera_configs[mode],
                }
            ),
            shared,
            Baseline("stationary", config.forecast),
            camera=camera,
        )
        for mode, camera in cameras.items()
        for backend in BACKENDS
    }
    scores = {key: scores_type() for key in pipes}
    landmarks = evidence["landmarks"].get(clip, {})
    masks = audit_masks(landmarks)
    truths: dict[int, dict[int, Box]] = {}
    detections = []
    detection_rows = []
    detection_predictions = []
    media = dataset_path(dataset, asset.relative_path)
    if checksum(media) != asset.sha256:
        raise ValueError(f"unverified field excerpt {asset.asset_id}")
    for frame in Decoder(media):
        shared.detections = detector.detect(frame)
        detections.append(
            {
                "frame_index": frame.index,
                "timestamp_s": frame.timestamp,
                "detections": [d.model_dump(mode="json") for d in shared.detections],
            }
        )
        foreground = [d.bbox_xyxy for d in shared.detections]
        for mode, camera in cameras.items():
            states[mode].append(camera.advance(frame, foreground))
            audit_states[mode].append(audits[mode].update(frame, foreground + masks))
        accepted = {
            a.track_id: a.bbox_xyxy
            for a in annotations.get(frame.index, [])
            if not a.identity_ambiguous
        }
        ignored = [a.bbox_xyxy for a in annotations.get(frame.index, []) if a.identity_ambiguous]
        if reviewed(labels, frame.index):
            truths[frame.index] = accepted
            # The four development sequences have no identity-ambiguous boxes.
            # An ambiguous frame would need ignore-aware detector scoring.
            if not ignored:
                detection_rows.append({"boxes": list(accepted.values())})
                detection_predictions.append(shared.detections)
        for key, pipe in pipes.items():
            record = pipe.update(frame, clip)
            if frame.index in truths:
                scores[key].add(record, accepted, ignored)
            else:
                scores[key].mot.discontinuity()

    diagonal = math.hypot(asset.width, asset.height)
    raw_scores = detection_metrics(
        detection_rows, detection_predictions, config.tracker.high_confidence
    )
    mode_for_forecasts = evidence["selected_camera_modes"][clip]
    return (
        {
            "recording_group": asset.recording_group_id,
            "recorded_camera_mode": asset.camera_mode,
            "audited_camera_mode": mode_for_forecasts,
            "decoded_frames": len(detections),
            "reviewed_frames": len(truths),
            "detector_observations_fingerprint": fingerprint(detections),
            "raw_detector_at_tracker_high_confidence": {
                key: raw_scores[key]
                for key in (
                    "true_positives",
                    "false_positives",
                    "false_negatives",
                    "recall",
                    "precision",
                )
            },
            "camera": {
                mode: {
                    **summarize_camera(states[mode]),
                    "held_out_landmark_audit": {
                        **summarize_camera(audit_states[mode]),
                        **audit_residuals(audit_states[mode], landmarks, diagonal),
                    },
                }
                for mode in MODES
            },
            "mantle_motion": [
                mantle_motion(item, audit_states[mode_for_forecasts], truths)
                for item in evidence["mantle_intervals"]
                if item["clip"] == clip
            ],
            "tracking": {
                mode: {
                    backend: {
                        "metrics": mot_metrics({clip: scores[mode, backend].mot}),
                        "forecast_history": dict(scores[mode, backend].forecast_counts),
                    }
                    for backend in BACKENDS
                }
                for mode in MODES
            },
        },
        scores,
        detections,
    )


def policy_mode(policy: str, clip: dict) -> str:
    if policy == "audited":
        return clip["audited_camera_mode"]
    if policy != "manifest_auto":
        return policy
    if clip["recorded_camera_mode"] in {"static", "stabilised"}:
        return "static"
    return "auto"


def aggregate(policy: str, backend: str, clips: dict, scores: dict, events: list[dict]) -> dict:
    selected = {
        clip: scores[clip][policy_mode(policy, info), backend] for clip, info in clips.items()
    }
    total: Counter = Counter()
    for score in selected.values():
        total.update(score.forecast_counts)
    return {
        "metrics": mot_metrics({clip: score.mot for clip, score in selected.items()}),
        "forecast_history": dict(total),
        "recovery": [selected[event["clip"]].recovery(event) for event in events],
    }


def run(dataset: Path, checkpoint: Path, config: PipelineConfig, output: Path) -> dict:
    frozen = read_json(REVIEW / "verification/benchmark.json")
    if read_json(dataset / "manifests/benchmark.json") != frozen:
        raise ValueError("expected the frozen field-v1 benchmark")
    split = read_json(dataset / "manifests/split.json")
    if split != read_json(REVIEW / "verification/split.json"):
        raise ValueError("expected the frozen field-v1 split")
    if prepared_path(dataset).name != frozen["prepared_fingerprint"]:
        raise ValueError("expected the frozen field-v1 labels and prepared export")
    evidence_path = REVIEW / "tracking-audit-points.json"
    evidence = read_json(evidence_path)
    _, assets = load_manifest(dataset)
    development = [asset for asset in assets if asset.split == "val"]
    actual = {asset.asset_id: asset.sha256 for asset in development}
    expected = {key: sha for key, (_, role, sha) in split["assets"].items() if role == "val"}
    if actual != expected:
        raise ValueError("development media manifest differs from the frozen split")

    detector = YoloDetector(checkpoint, config.detector)
    clips, scores, observations = {}, {}, {}
    for asset in development:
        clip = asset.asset_id.removeprefix("field-v1-")
        clips[clip], scores[clip], observations[clip] = score_clip(
            dataset, asset, config, detector, evidence
        )
    write_json(output / "detector-observations.json", observations)
    report = {
        "schema_version": 1,
        "benchmark_fingerprint": frozen["fingerprint"],
        "split_fingerprint": split["fingerprint"],
        "detector_checkpoint_sha256": detector.checkpoint_sha256,
        "detector_observations_sha256": checksum(output / "detector-observations.json"),
        "audit_points_sha256": checksum(evidence_path),
        "dependency_versions": provenance()["dependencies"],
        "configuration": config.model_dump(mode="json"),
        "clips": clips,
        "policies": {
            policy: {
                backend: aggregate(policy, backend, clips, scores, evidence["occlusion_events"])
                for backend in BACKENDS
            }
            for policy in POLICIES
        },
    }
    write_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.checkpoint, load_config(PipelineConfig, args.config), args.output)
    print(args.output / "report.json")


if __name__ == "__main__":
    main()
