"""Compare the two hard-clip arms under one precision, across the T-019 process seeds.

T-019 scored each fit at confidence 0.50 and 0.10, two different operating points. This
runner re-scores the six T-019 checkpoints, checks each one against the committed report,
and re-expresses both arms on a dense confidence grid so a threshold can be selected to
hold development precision equal. ByteTrack replay at the selected thresholds reports the
matched forecast-ready histories.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import cv2
from ablate_hard_clips import ARMS, DETECTOR_KIND, MATCHED_ARMS, inventory
from ablate_seed_variance import STUDY_SEEDS, torch_load, weights_digest
from compare_detectors import (
    CPU_THREADS,
    SMALL_MAX_AREA_FRACTION,
    RFDETRDetector,
    frozen_field,
    quality,
    score,
)
from track_audit import TrackingScore, score_clip

from octopus.config import PipelineConfig, load_config
from octopus.datasets.manifest import Annotation, load_manifest, read_labels, reviewed
from octopus.evaluation.detection import detection_metrics, evaluate_visible
from octopus.io import checksum, dataset_path, read_json, write_json
from octopus.types import Detection, area

REVIEW = Path(__file__).resolve().parent
SEED_VARIANCE_REPORT = REVIEW / "verification/hard-clips-seed-variance-report.json"
REPORT = REVIEW / "verification/hard-clips-matched-precision-report.json"
CURVES = REVIEW / "verification/hard-clips-matched-precision-curves.json"
CONTROL, SUPPLEMENT = ARMS
# The grid starts at the scorer's confidence floor, so every point is measured, not assumed.
CONFIDENCE_GRID = tuple(round(0.01 * step, 2) for step in range(1, 101))
FIXED_CONFIDENCES = (0.50, 0.10)
IOU = 0.50
INTERPOLATION_POINTS = 101
POINT_FIELDS = (
    "confidence",
    "precision",
    "recall",
    "true_positives",
    "false_positives",
    "false_negatives",
    "negative_frames_with_false_positives",
    "false_positives_on_negative_frames",
    "matched_small_boxes",
    "matched_camouflage_boxes",
)
# The rule the study applies to both arms, stated once so the report can quote it verbatim.
SELECTION_RULE = (
    "development precision at least the control's confidence-0.50 development precision, "
    "then the highest recall on the 0.01-step confidence grid, ties broken toward the lower "
    "threshold"
)
ALTERNATIVE_RULE = "development precision closest to the control's confidence-0.50 precision"


def arm_paths(output: Path, seed: int, arm: str) -> tuple[Path, Path]:
    run = output / f"seed-{seed}" / arm
    return run, run / "development"


def source_weights(source: Path, seed: int, arm: str) -> Path:
    return source / f"seed-{seed}" / arm / "training/weights/best.pt"


def rescore(
    dataset: Path, source: Path, output: Path, arm: str, seed: int, checkpoint: Path
) -> None:
    """Re-score one T-019 checkpoint exactly as T-019 scored it."""
    if arm not in MATCHED_ARMS or seed not in STUDY_SEEDS:
        raise ValueError("the study covers both matched arms under the three T-019 seeds")
    if checkpoint.resolve() != source_weights(source, seed, arm).resolve():
        raise ValueError("rescoring must use the arm's own selected T-019 checkpoint")
    run, development = arm_paths(output, seed, arm)
    if development.exists():
        raise FileExistsError(f"{arm} at seed {seed} is already rescored")
    _, prepared = frozen_field(dataset)
    cohort = read_json(source / "cohort.json")
    exported = prepared if arm == CONTROL else source / "supplemented"
    if inventory(exported, "train") != cohort["training_arms"][arm]:
        raise ValueError(f"the {arm} training export differs from the audited T-019 cohort")
    score(dataset, DETECTOR_KIND, checkpoint, development)
    scores = read_json(development / "scores.json")
    write_json(
        run / "rescore.json",
        {
            "schema_version": 1,
            "arm": arm,
            "process_seed": seed,
            "source_checkpoint": str(checkpoint.resolve()),
            "source_checkpoint_sha256": checksum(checkpoint),
            "source_selected_weights_sha256": weights_digest(torch_load(checkpoint)["model"]),
            "confidence_floor": scores["inference"]["confidence_floor"],
            "development_rows": scores["quality"]["reviewed_frames"],
            "development_negatives": scores["quality"]["negative_frames"],
        },
    )


def ordered_detections(rows: list[dict], predictions: list[list[Detection]]):
    """Score-ranked detections with the scorer's per-frame cap, exactly as `quality` builds them."""
    return sorted(
        (
            (index, detection)
            for index, items in enumerate(predictions)
            for detection in sorted(items, key=lambda item: -item.confidence)[:100]
        ),
        key=lambda item: -item[1].confidence,
    )


def strata(rows: list[dict]) -> tuple[set[tuple[int, int]], set[tuple[int, int]], int]:
    """Small and camouflaged reference boxes, plus the reference count, as `quality` counts them."""
    small = {
        (index, position)
        for index, row in enumerate(rows)
        for position, box in enumerate(row["boxes"])
        if area(box) / row["image_area"] <= SMALL_MAX_AREA_FRACTION
    }
    camouflage = {
        (index, position)
        for index, row in enumerate(rows)
        if row["camouflage"]
        for position in range(len(row["boxes"]))
    }
    return small, camouflage, sum(len(row["boxes"]) for row in rows)


def operating_point(rows: list[dict], ordered, confidence: float) -> dict:
    """The operating point at one confidence, with `quality`'s field set at IoU 0.50."""
    small, camouflage, positives = strata(rows)
    matched = evaluate_visible(rows, ordered, confidence, IOU)
    visible = [index for index, detection in ordered if detection.confidence >= confidence]
    on_negatives = [index for index in visible if not rows[index]["boxes"]]
    true_positives = len(matched)
    return {
        "confidence": confidence,
        "precision": true_positives / len(visible) if visible else None,
        "recall": true_positives / positives if positives else None,
        "true_positives": true_positives,
        "false_positives": len(visible) - true_positives,
        "false_negatives": positives - true_positives,
        "negative_frames_with_false_positives": len(set(on_negatives)),
        "false_positives_on_negative_frames": len(on_negatives),
        "matched_small_boxes": len(small & matched),
        "matched_camouflage_boxes": len(camouflage & matched),
        "visible_detections": len(visible),
    }


def segment(
    rows: list[dict], predictions: list[list[Detection]], clip: str
) -> tuple[list[dict], list[list[Detection]]]:
    """Restrict rows and predictions to one development clip, keeping their relative order."""
    selected = [
        (row, items)
        for row, items in zip(rows, predictions, strict=True)
        if row["asset_id"] == clip
    ]
    return [row for row, _ in selected], [items for _, items in selected]


def development_rows(dataset: Path, observations: dict) -> list[dict]:
    """Rebuild the reviewed rows behind one observation file without re-running the detector."""
    benchmark, _ = frozen_field(dataset)
    _, assets = load_manifest(dataset)
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"] if entry["split"] == "val"}
    rows = []
    for asset in (item for item in assets if item.split == "val"):
        entry = entries[asset.asset_id]
        labels = read_labels(dataset, asset)
        annotations: dict[int, list[Annotation]] = defaultdict(list)
        for annotation in labels.annotations:
            annotations[annotation.frame_index].append(annotation)
        camouflaged = read_json(REVIEW / "reviews" / (entry["id"] + ".json"))["challenges"].get(
            "camouflage", []
        )
        if checksum(dataset_path(dataset, asset.relative_path)) != entry["media_sha256"]:
            raise ValueError(f"unverified development footage for {asset.asset_id}")
        for record in observations[asset.asset_id]:
            frame_index = record["frame_index"]
            if not reviewed(labels, frame_index):
                raise ValueError("an observation falls outside the reviewed frame ranges")
            truth = annotations[frame_index]
            if any(annotation.identity_ambiguous for annotation in truth):
                raise ValueError("comparison expects unambiguous development detections")
            source_index = frame_index + entry["source_frames"][0]
            rows.append(
                {
                    "asset_id": asset.asset_id,
                    "frame_index": frame_index,
                    "image_area": asset.width * asset.height,
                    "camouflage": any(first <= source_index <= last for first, last in camouflaged),
                    "boxes": [annotation.bbox_xyxy for annotation in truth],
                }
            )
    return rows


def reconstructed(
    dataset: Path, seed: int, arm: str, output: Path
) -> tuple[list[dict], list[list[Detection]], dict]:
    """Rows, detections and stored scores for one fit, checked against its own rescored metrics."""
    _, development = arm_paths(output, seed, arm)
    observations = read_json(development / "observations.json")
    scores = read_json(development / "scores.json")
    rows = development_rows(dataset, observations)
    predictions = [
        [Detection(**item) for item in record["detections"]]
        for asset in observations.values()
        for record in asset
    ]
    benchmark = read_json(REVIEW / "verification/benchmark.json")
    counts = benchmark["partitions"]["val"]["counts"]
    if (
        len(rows) != counts["positive_frames"] + counts["negative_frames"]
        or sum(not row["boxes"] for row in rows) != counts["negative_frames"]
        or len(predictions) != len(rows)
    ):
        raise ValueError(f"{arm} at seed {seed} does not cover the frozen development rows")
    if quality(rows, predictions) != scores["quality"]:
        raise ValueError(f"{arm} at seed {seed} does not rebuild its own development scores")
    return rows, predictions, scores


def curve(rows: list[dict], predictions: list[list[Detection]]) -> dict:
    """101-point interpolated precision-recall curve, the interpolation the reported AP uses."""
    metrics = detection_metrics(rows, predictions)
    precision = metrics["precision_recall_curve"]["precision"]
    recall = metrics["precision_recall_curve"]["recall"]
    levels = [step / (INTERPOLATION_POINTS - 1) for step in range(INTERPOLATION_POINTS)]
    return {
        "recall_levels": levels,
        "interpolated_precision": [
            max((p for p, r in zip(precision, recall, strict=True) if r >= level), default=0.0)
            for level in levels
        ],
        "ap50": metrics["map50"],
        "ap50_95": metrics["map50_95"],
        "detections_above_confidence_floor": len(precision),
    }


def identity(output: Path, seed: int, arm: str, committed: dict, scores: dict) -> dict:
    """Show the rescored fit is the committed fit at weight, checkpoint and observation level."""
    run, _ = arm_paths(output, seed, arm)
    rescore_row = read_json(run / "rescore.json")
    return {
        "source_selected_weights_sha256": rescore_row["source_selected_weights_sha256"],
        "committed_selected_weights_sha256": committed["distinct_fits_per_seed"][arm][
            "best_weights_sha256"
        ][str(seed)],
        "weights_match": rescore_row["source_selected_weights_sha256"]
        == committed["distinct_fits_per_seed"][arm]["best_weights_sha256"][str(seed)],
        "checkpoint_sha256": scores["checkpoint_sha256"],
        "committed_checkpoint_sha256": committed["training"][str(seed)][arm][
            "best_checkpoint_sha256"
        ],
        "checkpoint_file_sha256_matches": scores["checkpoint_sha256"]
        == committed["training"][str(seed)][arm]["best_checkpoint_sha256"],
        "observations_sha256": scores["observations_sha256"],
        "committed_observations_sha256": committed["development"][str(seed)][arm][
            "observations_sha256"
        ],
        "development_checkpoint_epoch": committed["training"][str(seed)][arm]["best_epoch"],
        "schedule_epochs": committed["resolved_backend"][str(seed)]["arms"][arm]["epochs"],
        "optimizer_updates": committed["training"][str(seed)][arm]["optimizer_updates"],
        "rescored_validation_matches_committed": (
            scores["quality"] == committed["development"][str(seed)][arm]["quality"]
            and scores["per_clip"] == committed["development"][str(seed)][arm]["per_clip"]
        ),
    }


def select(grid: list[dict], reference: float) -> dict:
    """Pick the precision-matched point by the study's rule, and the closest-precision one."""
    qualifying = [
        point
        for point in grid
        if point["precision"] is not None and point["precision"] >= reference
    ]
    unmatched = not qualifying
    if unmatched:
        matched = max(grid, key=lambda point: (point["precision"] or -1.0, point["confidence"]))
    else:
        best = max(point["recall"] for point in qualifying)
        matched = next(point for point in qualifying if point["recall"] == best)
    closest = min(
        (point for point in grid if point["precision"] is not None),
        key=lambda point: (abs(point["precision"] - reference), point["confidence"]),
    )
    return {
        "matched": {key: matched[key] for key in POINT_FIELDS} | {"unmatched_ceiling": unmatched},
        "closest": {key: closest[key] for key in POINT_FIELDS},
    }


def grid_report(dataset: Path, source: Path, output: Path) -> dict:
    """Dense thresholds for every fit, with the arm-level selections per seed."""
    committed = read_json(SEED_VARIANCE_REPORT)
    analysis = {
        "schema_version": 1,
        "seeds": {},
        "selection_rule": SELECTION_RULE,
        "alternative_rule": ALTERNATIVE_RULE,
        "grid": list(CONFIDENCE_GRID),
    }
    for seed in STUDY_SEEDS:
        analysis["seeds"][str(seed)] = {}
        for arm in MATCHED_ARMS:
            rows, predictions, scores = reconstructed(dataset, seed, arm, output)
            ordered = ordered_detections(rows, predictions)
            grid = [operating_point(rows, ordered, confidence) for confidence in CONFIDENCE_GRID]
            fixed = {}
            for confidence in FIXED_CONFIDENCES:
                point = next(item for item in grid if item["confidence"] == confidence)
                stored = next(
                    item
                    for item in committed["development"][str(seed)][arm]["quality"][
                        "operating_points_iou50"
                    ]
                    if item["confidence"] == confidence
                )
                for field in POINT_FIELDS:
                    if stored[field] != point[field]:
                        raise ValueError(
                            f"{arm} at seed {seed} misses the committed {field} at {confidence}"
                        )
                fixed[f"{confidence:.2f}"] = {key: point[key] for key in POINT_FIELDS}
            analysis["seeds"][str(seed)][arm] = {
                "identity": identity(output, seed, arm, committed, scores),
                "fixed_operating_points": fixed,
                "grid": grid,
                "curve": curve(rows, predictions),
            }
        reference = committed["development"][str(seed)][CONTROL]["quality"][
            "operating_points_iou50"
        ][0]["precision"]
        analysis["seeds"][str(seed)]["reference_precision"] = {
            "value": reference,
            "source": f"{CONTROL} development precision at confidence 0.50, seed {seed}",
        }
        for arm in MATCHED_ARMS:
            analysis["seeds"][str(seed)][arm]["selected"] = select(
                analysis["seeds"][str(seed)][arm]["grid"], reference
            )
    write_json(output / "analysis.json", analysis)
    return analysis


def replay_stream(dataset: Path, checkpoint: Path, confidence: float) -> tuple[dict, dict]:
    """Replay ByteTrack over the development split with one detection confidence floor.

    `octopus.pipeline.Pipeline` never reads `config.detector.confidence`: the detector object
    owns the floor, so the audited tracker, forecast and camera settings stay byte-identical
    and the selected threshold is the only knob this replay moves.
    """
    import torch

    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    _, assets = load_manifest(dataset)
    development = [asset for asset in assets if asset.split == "val"]
    evidence = read_json(REVIEW / "tracking-audit-points.json")
    # `score_clip` also reports mantle motion from those marks, and that audit requires a
    # reliable camera reference on every marked frame. A raised detector floor withdraws the
    # reference on a few marked frames, so the mantle report is dropped here; nothing else in
    # `score_clip` reads it, and the T-017 replay audit on this harness reproduces the
    # committed matched-instance and forecast-history counts exactly.
    evidence = {**evidence, "mantle_intervals": []}
    audited = read_json(REVIEW / "verification/tracking-audit.json")
    config = load_config(
        PipelineConfig, Path("configs/pipeline.yaml"), {"detector": {"device": "cpu"}}
    )
    if config.tracker.backend != "bytetrack":
        raise ValueError("expected the audited ByteTrack backend")
    detector = RFDETRDetector(checkpoint, confidence)

    class ForecastReplay(TrackingScore):
        def __init__(self) -> None:
            super().__init__()
            self.suppression: Counter = Counter()

        def add(self, record, truth, ignored) -> None:
            super().add(record, truth, ignored)
            self.suppression.update(
                track.forecast_status for track in record.tracks if track.forecast is None
            )

    clips, counters = {}, {}
    for asset in development:
        clip = asset.asset_id.removeprefix("field-v1-")
        summary, scores, _ = score_clip(
            dataset, asset, config, detector, evidence, scores_type=ForecastReplay
        )
        mode = audited["clips"][clip]["audited_camera_mode"]
        entry = summary["tracking"][mode]["bytetrack"]
        clips[clip] = {
            "audited_camera_mode": mode,
            "metrics": entry["metrics"],
            "forecast_history": entry["forecast_history"],
            "forecast_suppression_counts": dict(scores[mode, "bytetrack"].suppression),
            "detector_observations_fingerprint": summary["detector_observations_fingerprint"],
        }
        counters[clip] = scores[mode, "bytetrack"]
    total, suppression = Counter(), Counter()
    for score_row in counters.values():
        total.update(score_row.forecast_counts)
        suppression.update(score_row.suppression)
    record = {
        "schema_version": 1,
        "confidence_floor": confidence,
        "checkpoint_sha256": checksum(checkpoint),
        "camera_policy": {clip: audited["clips"][clip]["audited_camera_mode"] for clip in clips},
        "tracker": config.tracker.model_dump(mode="json"),
        "mantle_motion_reported": False,
        "mantle_motion_exclusion": (
            "the mantle audit needs a reliable camera reference on every marked frame and a "
            "raised detection floor withdraws it; the record carries tracking and forecast "
            "counts only"
        ),
        "pipeline_config_detector_confidence": config.detector.confidence,
        "pipeline_config_detector_confidence_is_unused_by_the_pipeline": True,
        "clips": clips,
        "all_clips": {
            "metrics": mot(clips),
            "forecast_history": dict(total),
            "forecast_suppression_counts": dict(suppression),
        },
    }
    return record, counters


def replay(
    dataset: Path,
    source: Path,
    output: Path,
    arm: str,
    seed: int,
    confidence: float,
    label: str = "",
) -> dict:
    """Replay ByteTrack at one confidence floor and store it beside the rescored fit."""
    run, _ = arm_paths(output, seed, arm)
    checkpoint = source_weights(source, seed, arm)
    record, _ = replay_stream(dataset, checkpoint, confidence)
    name = f"replay-{label}.json" if label else "replay.json"
    write_json(run / name, {"arm": arm, "process_seed": seed, **record})
    return record


def replay_audit(
    dataset: Path, output: Path, checkpoint: Path, arm: str, confidence: float, reference: Path
) -> dict:
    """Reproduce one committed T-017 ByteTrack replay to certify the replay harness."""
    record, _ = replay_stream(dataset, checkpoint, confidence)
    expected = read_json(reference)
    observed, committed = record["all_clips"], expected["all_clips"]
    fields = ("matched_instances", "matched_history_ready", "reference_instances")
    reproduced = {
        field: (committed["forecast_history"][field], observed["forecast_history"][field])
        for field in fields
    }
    same = all(left == right for left, right in reproduced.values()) and (
        observed["metrics"]["matched_instances"] == committed["metrics"]["matched_instances"]
    )
    audit = {
        "schema_version": 1,
        "claim": (
            "the replay harness reproduces the committed T-017 ByteTrack replay for the same "
            "checkpoint and confidence floor, so its forecast-history counts are the audited ones"
        ),
        "arm": arm,
        "confidence_floor": confidence,
        "checkpoint_sha256": checksum(checkpoint),
        "reference": str(reference),
        "reference_checkpoint_sha256": expected["checkpoint_sha256"],
        "matched_history_ready_committed_and_replayed": reproduced["matched_history_ready"],
        "matched_instances_committed_and_replayed": reproduced["matched_instances"],
        "reference_instances_committed_and_replayed": reproduced["reference_instances"],
        "pooled_clear_matched_instances_committed_and_replayed": (
            committed["metrics"]["matched_instances"],
            observed["metrics"]["matched_instances"],
        ),
        "reproduced": same,
    }
    if not same:
        raise ValueError("the replay harness does not reproduce the committed T-017 replay")
    write_json(output / "replay-audit.json", audit)
    return audit


def mot(clips: dict) -> dict:
    """Pool the per-clip CLEAR counts the way the T-017 replay pools them."""
    totals: Counter = Counter()
    for entry in clips.values():
        for key, value in entry["metrics"].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] += value
    ground_truth = totals.get("ground_truth_instances", 0)
    matched = ground_truth - totals.get("misses", 0)
    return {
        **dict(totals),
        "matched_instances": matched,
        "instance_recall": matched / ground_truth if ground_truth else None,
    }


def verdict(record: dict) -> dict:
    """State whether the supplement's shortfall survives precision matching in every seed."""
    seeds = record["seeds"]
    matched, fixed = {}, {}
    for seed in record["study_seeds"]:
        entry = seeds[str(seed)]
        control, supplement = entry["arms"][CONTROL], entry["arms"][SUPPLEMENT]
        matched[str(seed)] = {
            "reference_precision": entry["reference_precision"],
            "control_threshold": control["selected_threshold"],
            "control_precision": control["precision"],
            "control_recall": control["recall"],
            "supplement_threshold": supplement["selected_threshold"],
            "supplement_precision": supplement["precision"],
            "supplement_recall": supplement["recall"],
            "recall_gap": supplement["recall"] - control["recall"],
            "matched_instances_at_selected_threshold": entry["matched_instances"],
            "matched_history_ready_at_selected_threshold": {
                arm: entry["arms"][arm]["tracking_replay"]["all_clips"]["forecast_history"][
                    "matched_history_ready"
                ]
                for arm in MATCHED_ARMS
            },
            "matched_history_ready_gap_at_selected_threshold": entry["matched_history_ready_delta"],
            "matched_history_ready_at_fixed_0_10": entry["matched_history_ready_at_fixed_0_10"],
            "matched_instances_at_fixed_0_10": entry["matched_instances_at_fixed_0_10"],
        }
        for confidence in FIXED_CONFIDENCES:
            key = f"{confidence:.2f}"
            fixed.setdefault(key, {})[str(seed)] = {
                arm: {
                    field: entry["arms"][arm]["fixed_operating_points"][key][field]
                    for field in ("precision", "recall", "true_positives", "false_positives")
                }
                for arm in MATCHED_ARMS
            }
    return {
        "rule": SELECTION_RULE,
        "recall_shortfall_survives_precision_matching": all(
            row["supplement_recall"] < row["control_recall"] for row in matched.values()
        ),
        "matched_forecast_history_shortfall_survives": all(
            row["matched_history_ready_gap_at_selected_threshold"] < 0 for row in matched.values()
        ),
        "matched_points": matched,
        "fixed_threshold_points": fixed,
    }


def report(dataset: Path, source: Path, output: Path) -> dict:
    """Assemble the audited verification record from the grid analysis and the replays."""
    benchmark, prepared = frozen_field(dataset)
    analysis = read_json(output / "analysis.json")
    if analysis["grid"] != list(CONFIDENCE_GRID) or sorted(analysis["seeds"]) != sorted(
        str(seed) for seed in STUDY_SEEDS
    ):
        raise ValueError("the grid analysis does not cover the study's seeds and thresholds")

    seeds = {}
    for seed in STUDY_SEEDS:
        entry = {"arms": {}}
        for arm in MATCHED_ARMS:
            fit = analysis["seeds"][str(seed)][arm]
            check = fit["identity"]
            if (
                not check["weights_match"]
                or not check["checkpoint_file_sha256_matches"]
                or check["observations_sha256"] != check["committed_observations_sha256"]
                or not check["rescored_validation_matches_committed"]
            ):
                raise ValueError(f"{arm} at seed {seed} is not the committed fit")
            selected = fit["selected"]["matched"]
            replay_record = read_json(arm_paths(output, seed, arm)[0] / "replay.json")
            if replay_record["confidence_floor"] != selected["confidence"]:
                raise ValueError(f"{arm} at seed {seed} replayed at the wrong confidence")
            rows, predictions, _ = reconstructed(dataset, seed, arm, output)
            per_clip = {}
            for clip in sorted({row["asset_id"] for row in rows}):
                clip_rows, clip_predictions = segment(rows, predictions, clip)
                clip_ordered = ordered_detections(clip_rows, clip_predictions)
                per_clip[clip.removeprefix("field-v1-")] = {
                    confidence: operating_point(clip_rows, clip_ordered, confidence)
                    for confidence in (selected["confidence"], *FIXED_CONFIDENCES)
                }
            entry["arms"][arm] = {
                "identity": check,
                "selected_threshold": selected["confidence"],
                "precision": selected["precision"],
                "recall": selected["recall"],
                "true_positives": selected["true_positives"],
                "false_positives": selected["false_positives"],
                "selected": selected,
                "selected_by_closest_precision_rule": fit["selected"]["closest"],
                "fixed_operating_points": fit["fixed_operating_points"],
                "per_clip_at_selected_threshold": {
                    clip: points[selected["confidence"]] for clip, points in per_clip.items()
                },
                "per_clip_at_fixed_thresholds": {
                    clip: {
                        f"{confidence:.2f}": points[confidence] for confidence in FIXED_CONFIDENCES
                    }
                    for clip, points in per_clip.items()
                },
                "visible_detections_at_0.50": next(
                    point["visible_detections"]
                    for point in fit["grid"]
                    if point["confidence"] == 0.50
                ),
                "visible_detections_at_selected_threshold": next(
                    point["visible_detections"]
                    for point in fit["grid"]
                    if point["confidence"] == selected["confidence"]
                ),
                "tracking_replay": replay_record,
                "tracking_replay_at_fixed_0_10": read_json(
                    arm_paths(output, seed, arm)[0] / "replay-fixed-0.10.json"
                ),
            }
        entry["reference_precision"] = analysis["seeds"][str(seed)]["reference_precision"]["value"]
        for field in (
            "selected_threshold",
            "precision",
            "recall",
            "true_positives",
            "false_positives",
        ):
            entry[f"delta_{field}"] = (
                entry["arms"][SUPPLEMENT][field] - entry["arms"][CONTROL][field]
            )
        entry["per_clip_recall_delta"] = {
            clip: (
                entry["arms"][SUPPLEMENT]["per_clip_at_selected_threshold"][clip]["recall"]
                - entry["arms"][CONTROL]["per_clip_at_selected_threshold"][clip]["recall"]
            )
            for clip in entry["arms"][CONTROL]["per_clip_at_selected_threshold"]
        }
        entry["matched_history_ready_delta"] = (
            entry["arms"][SUPPLEMENT]["tracking_replay"]["all_clips"]["forecast_history"][
                "matched_history_ready"
            ]
            - entry["arms"][CONTROL]["tracking_replay"]["all_clips"]["forecast_history"][
                "matched_history_ready"
            ]
        )
        entry["matched_history_ready_at_fixed_0_10"] = {
            arm: entry["arms"][arm]["tracking_replay_at_fixed_0_10"]["all_clips"][
                "forecast_history"
            ]["matched_history_ready"]
            for arm in MATCHED_ARMS
        }
        entry["matched_instances_at_fixed_0_10"] = {
            arm: entry["arms"][arm]["tracking_replay_at_fixed_0_10"]["all_clips"][
                "forecast_history"
            ]["matched_instances"]
            for arm in MATCHED_ARMS
        }
        entry["matched_instances"] = {
            arm: entry["arms"][arm]["tracking_replay"]["all_clips"]["forecast_history"][
                "matched_instances"
            ]
            for arm in MATCHED_ARMS
        }
        seeds[str(seed)] = entry

    spread = {}
    for arm in MATCHED_ARMS:
        series = {
            field: [seeds[str(seed)]["arms"][arm][field] for seed in STUDY_SEEDS]
            for field in (
                "selected_threshold",
                "precision",
                "recall",
                "true_positives",
                "false_positives",
            )
        }
        series["matched_history_ready"] = [
            seeds[str(seed)]["arms"][arm]["tracking_replay"]["all_clips"]["forecast_history"][
                "matched_history_ready"
            ]
            for seed in STUDY_SEEDS
        ]
        spread[arm] = {
            field: {
                "values": values,
                "minimum": min(values),
                "median": median(values),
                "maximum": max(values),
                "range": max(values) - min(values),
            }
            for field, values in series.items()
        }

    harness = read_json(output / "replay-audit.json")
    if not harness["reproduced"]:
        raise ValueError("the replay harness does not reproduce the committed T-017 replay")

    split = read_json(REVIEW / "verification/split.json")["assets"]
    record = {
        "schema_version": 1,
        "field_benchmark_fingerprint": benchmark["fingerprint"],
        "field_split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "seed_variance_report": str(SEED_VARIANCE_REPORT.relative_to(REVIEW.parents[2])),
        "cohort_sha256": checksum(source / "cohort.json"),
        "study_seeds": list(STUDY_SEEDS),
        "selection_rule": SELECTION_RULE,
        "alternative_selection_rule": ALTERNATIVE_RULE,
        "confidence_grid": list(CONFIDENCE_GRID),
        "reference_precision_definition": (
            "the control arm's committed development precision at confidence 0.50, re-derived "
            "on this grid for each seed; both arms are then matched to it independently"
        ),
        "seeds": seeds,
        "spread": spread,
        "replay_harness_audit": harness,
        "curves": str(CURVES.relative_to(REVIEW.parents[2])),
        "notes": {
            "confidence_floor": (
                "every grid point sits above the scorer's 0.01 confidence floor, so no point is "
                "truncated by the stored detections, and the 0.50 and 0.10 points reproduce the "
                "committed T-019 operating points field by field"
            ),
            "replay_confidence": (
                "each ByteTrack replay sets the detector confidence floor to that fit's selected "
                "threshold and leaves the audited tracker, forecast and camera settings unchanged"
            ),
            "selection_split": (
                "both selection rules read only the development rows; score() reads the "
                "benchmark's val assets, and no reserved test asset is scored or replayed"
            ),
        },
        "split_reservation": {
            "operating_point_rows_split": "field-v1 development assets only",
            "development_assets": sorted(
                asset for asset, (_, part, _) in split.items() if part == "val"
            ),
            "reserved_test_assets": sorted(
                asset for asset, (_, part, _) in split.items() if part == "test"
            ),
            "test_assets_scored": 0,
            "test_assets_in_tracking_replay": 0,
        },
        "dependency_versions": read_json(
            arm_paths(output, STUDY_SEEDS[0], CONTROL)[1] / "scores.json"
        )["benchmark"]["dependency_versions"],
    }
    record["verdict"] = verdict(record)
    curves = {
        "schema_version": 1,
        "field_benchmark_fingerprint": benchmark["fingerprint"],
        "confidence_grid": list(CONFIDENCE_GRID),
        "study_seeds": list(STUDY_SEEDS),
        "fits": {
            str(seed): {arm: analysis["seeds"][str(seed)][arm] for arm in MATCHED_ARMS}
            for seed in STUDY_SEEDS
        },
        "reference_precision": {
            str(seed): analysis["seeds"][str(seed)]["reference_precision"] for seed in STUDY_SEEDS
        },
    }
    write_json(CURVES, curves)
    write_json(REPORT, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("rescore")
    run.add_argument("--arm", choices=MATCHED_ARMS, required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    commands.add_parser("grid")
    replay_cmd = commands.add_parser("replay")
    replay_cmd.add_argument("--arm", choices=MATCHED_ARMS, required=True)
    replay_cmd.add_argument("--seed", type=int, required=True)
    replay_cmd.add_argument("--confidence", type=float, required=True)
    replay_cmd.add_argument("--label", default="", help="suffix for a reference replay")
    audit_cmd = commands.add_parser("replay-audit")
    audit_cmd.add_argument("--checkpoint", type=Path, required=True)
    audit_cmd.add_argument("--arm", choices=MATCHED_ARMS, required=True)
    audit_cmd.add_argument("--confidence", type=float, required=True)
    audit_cmd.add_argument("--reference", type=Path, required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "rescore":
        rescore(args.dataset, args.source, args.output, args.arm, args.seed, args.checkpoint)
        print(arm_paths(args.output, args.seed, args.arm)[1] / "scores.json")
    elif args.command == "grid":
        grid_report(args.dataset, args.source, args.output)
        print(args.output / "analysis.json")
    elif args.command == "replay":
        record = replay(
            args.dataset,
            args.source,
            args.output,
            args.arm,
            args.seed,
            args.confidence,
            args.label,
        )
        print(arm_paths(args.output, args.seed, args.arm)[0] / "replay.json")
        print(record["all_clips"]["forecast_history"])
    elif args.command == "replay-audit":
        audit = replay_audit(
            args.dataset,
            args.output,
            args.checkpoint,
            args.arm,
            args.confidence,
            args.reference,
        )
        print(args.output / "replay-audit.json")
        print(audit["matched_history_ready_committed_and_replayed"])
    else:
        report(args.dataset, args.source, args.output)
        print(REPORT)


if __name__ == "__main__":
    main()
