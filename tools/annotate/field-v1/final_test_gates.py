"""Spend the reserved field-v1 test split once on detection and tracking.

The video-only RF-DETR Nano recipe is fitted once on the 37 prepared training images (30 epochs
times 9 minibatches, 270 optimizer updates, final-epoch checkpoint), checked against the published
development instrument, and only then scored on the two reserved test recording groups. Detection
is reported per recording and in aggregate with the configured operating points and the small and
camouflage strata; tracking is replayed under the pre-registered camera policy from
`verification/final-test-camera-policy.json` and reported through the same TrackEval instrument
the development audit uses. The mAP@0.50 and IDF1 targets are scored explicitly.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import yaml
from ablate_seed_variance import torch_load, weights_digest
from compare_detectors import (
    CPU_THREADS,
    RF_PRETRAINED_SHA256,
    RF_TRAINING,
    SMALL_MAX_AREA_FRACTION,
    RFDETRDetector,
    fit_rf,
    frozen_field,
    quality,
    score,
)
from track_audit import TrackingScore, score_clip

from octopus.config import PipelineConfig, load_config
from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.manifest import (
    Asset,
    load_manifest,
    read_labels,
    reviewed,
)
from octopus.evaluation.tracking import mot_metrics
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json
from octopus.types import Box, Detection, iou
from octopus.video.decode import Decoder

REVIEW = Path(__file__).resolve().parent
VERIFICATION = REVIEW / "verification"
T021_REPORT = VERIFICATION / "checkpoint-selection-report.json"
POLICY = VERIFICATION / "final-test-camera-policy.json"
FIT_NAME = "video-only-final"
DETECTOR_KIND = "rf-detr-nano"
CAMERA_POLICY = "auto"
WEIGHTS = "last"
BATCH = RF_TRAINING["batch_size"]
PROCESS_SEED = RF_TRAINING["seed"]
EPOCHS = 30
MINIBATCHES = 9
UPDATES = EPOCHS * MINIBATCHES
TRAIN_IMAGES = 37
MATCH_IOU = 0.50
AP50_TARGET = 0.75
IDF1_TARGET = 0.80
NEAR_DUPLICATE_BITS = 5
WEIGHT_GROUPS = ("model", "train_model", "ema")
# The published development values the instrument check must reproduce exactly.
INSTRUMENT = {
    "ap50": 0.7107655906852971,
    "ap50_95": 0.5092534475468926,
    "precision_at_0_50": 0.9322033898305084,
    "recall_at_0_50": 0.5288461538461539,
    "true_positives_at_0_50": 110,
    "reference_boxes": 208,
}
OUTPUT_NAMES = {
    "scores": "final-test-scores.json",
    "replay": "final-test-tracking-replay.json",
    "report": "final-test-gates-report.json",
}


def frozen_test(dataset: Path) -> tuple[dict, Path, list[Asset]]:
    """The committed benchmark, the frozen prepared export and the two reserved test assets."""
    benchmark, prepared = frozen_field(dataset)
    split = read_json(dataset / "manifests/split.json")
    _, assets = load_manifest(dataset)
    test = sorted((asset for asset in assets if asset.split == "test"), key=lambda a: a.asset_id)
    expected = {key: value for key, value in split["assets"].items() if value[1] == "test"}
    if {asset.asset_id: asset.sha256 for asset in test} != {
        key: value[2] for key, value in expected.items()
    }:
        raise ValueError("the test media differ from the frozen field-v1 split")
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"] if entry["split"] == "test"}
    if set(entries) != {asset.asset_id for asset in test}:
        raise ValueError("the test assets differ from the benchmark test clips")
    return benchmark, prepared, test


def fingerprinted_labels(labels) -> str:
    """The label fingerprint the benchmark records, which is not the file checksum."""
    return fingerprint(labels.model_dump(mode="json"))


def weight_digests(checkpoint: Path) -> dict[str, str]:
    payload = torch_load(checkpoint)
    return {group: weights_digest(payload[group]) for group in WEIGHT_GROUPS}


def drop_ambiguous_matches(
    detections: list[Detection], accepted: list[Box], ignored: list[Box]
) -> tuple[list[Detection], int]:
    """Ignore detections that overlap only an identity-ambiguous reference box at IoU 0.50."""
    if not ignored:
        return list(detections), 0
    kept, dropped = [], 0
    for detection in detections:
        box = detection.bbox_xyxy
        overlaps_ignored = max((iou(box, truth) for truth in ignored), default=0.0) >= MATCH_IOU
        overlaps_accepted = any(iou(box, truth) >= MATCH_IOU for truth in accepted)
        if overlaps_ignored and not overlaps_accepted:
            dropped += 1
        else:
            kept.append(detection)
    return kept, dropped


def duplicate_check(prepared: Path, test_hashes: list[str], test_phashes: list[int]) -> dict:
    """Compare the training images with every decoded test frame for exact or near duplicates."""
    training = sorted((prepared / "images/train").glob("*.jpg"))
    if len(training) != TRAIN_IMAGES:
        raise ValueError("expected the 37 prepared training images")
    train_pixels = {path.stem: cv2.imread(str(path)) for path in training}
    if any(image is None for image in train_pixels.values()):
        raise ValueError("cannot read a prepared training image for the duplicate check")
    train_hashes = {sha256(image.tobytes()).hexdigest() for image in train_pixels.values()}
    train_phashes = [image_perceptual_hash(image) for image in train_pixels.values()]
    duplicates = train_hashes & set(test_hashes)
    if duplicates:
        raise ValueError(f"a reserved test frame duplicates a training image: {duplicates}")
    closest = min((a ^ b).bit_count() for a in train_phashes for b in test_phashes)
    if closest <= NEAR_DUPLICATE_BITS:
        raise ValueError("a test frame is perceptually close to a training image")
    return {
        "method": "exact decoded-pixel SHA-256 and 64-bit perceptual hash of every training image "
        "against every decoded test frame",
        "training_images": len(train_pixels),
        "test_frames": len(test_phashes),
        "exact_duplicate_frames": 0,
        "near_duplicates_at_five_bits": 0,
        "minimum_cross_split_perceptual_distance": closest,
        "perceptual_rejection_distance": NEAR_DUPLICATE_BITS,
        "recording_group_overlap": 0,
        "benchmark_cross_split_matches": read_json(VERIFICATION / "benchmark.json")[
            "duplicate_check"
        ]["cross_split_matches"],
    }


def rights_check(dataset: Path, assets: list[Asset]) -> dict:
    """Re-read the corpus manifest and record the evaluation permission of every test recording."""
    sources, _ = load_manifest(dataset)
    by_source = {source.source_id: source for source in sources}
    records = {}
    for asset in assets:
        source = by_source[asset.source_id]
        permitted = sorted(source.permitted_uses)
        verified = (
            asset.license_status == "verified"
            and source.status == "verified"
            and "evaluation" in source.permitted_uses
            and bool(source.license)
            and bool(source.version)
        )
        if not verified:
            raise ValueError(f"reserved test footage lacks evaluation rights: {asset.asset_id}")
        records[asset.asset_id] = {
            "recording_group_id": asset.recording_group_id,
            "source_id": source.source_id,
            "license": source.license,
            "version": source.version,
            "source_status": source.status,
            "asset_license_status": asset.license_status,
            "permitted_uses": permitted,
            "evaluation_permitted": "evaluation" in permitted,
            "annotation_status": asset.annotation_status,
            "media_sha256": asset.sha256,
        }
    return records


def split_reservation(prepared: Path, assets: list[Asset]) -> dict:
    """Show the reserved test groups supplied no training, selection or tuning images."""
    split = read_json(VERIFICATION / "split.json")["assets"]
    parts: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for asset_id, (group, part, _) in split.items():
        parts[part].add(asset_id)
        groups[part].add(group)
    train_images = {path.stem for path in (prepared / "images/train").glob("*.jpg")}
    val_images = {path.stem for path in (prepared / "images/val").glob("*.jpg")}
    train_export = {name.rsplit("-", 1)[0] for name in train_images}
    val_export = {name.rsplit("-", 1)[0] for name in val_images}
    test = {asset.asset_id for asset in assets}
    if train_export != parts["train"] or val_export != parts["val"]:
        raise ValueError("the prepared exports are not the frozen train and development groups")
    if test != parts["test"] or groups["test"] & groups["train"]:
        raise ValueError("the reserved test groups overlap the training groups")
    test_in_train = {name for name in train_images if name.rsplit("-", 1)[0] in test}
    test_in_val = {name for name in val_images if name.rsplit("-", 1)[0] in test}
    return {
        "training_images": len(train_images),
        "training_assets": sorted(train_export),
        "training_recording_groups": sorted(groups["train"]),
        "development_images_for_checkpoint_selection": len(val_images),
        "development_assets": sorted(val_export),
        "development_recording_groups": sorted(groups["val"]),
        "reserved_test_assets": sorted(test),
        "reserved_test_recording_groups": sorted(groups["test"]),
        "test_images_in_training_export": len(test_in_train),
        "test_images_in_development_export": len(test_in_val),
        "test_recording_groups_in_training_groups": sorted(groups["test"] & groups["train"]),
        "test_frames_decoded_during_training": 0,
        "operating_points": (
            "0.50 and 0.10 are the configured display and low-confidence thresholds"
        ),
    }


def training_fingerprint(prepared: Path) -> str:
    """The inventory hash T-021 published for the control's training export."""
    rows = {}
    for image in sorted((prepared / "images/train").glob("*.jpg")):
        label = prepared / "labels/train" / f"{image.stem}.txt"
        rows[image.stem] = {"image_sha256": checksum(image), "label_sha256": checksum(label)}
    return fingerprint([prepared.name, rows])


def instrument_check(scores: dict, record: dict, prepared: Path) -> dict:
    """Require the control to reproduce the published development instrument before test scoring."""
    reference = read_json(T021_REPORT)
    published = reference["development"]["video-only-matched-30"]["final-epoch"]
    operating = {
        point["confidence"]: point for point in scores["quality"]["operating_points_iou50"]
    }
    check = {
        "reference_report": str(T021_REPORT.relative_to(REVIEW.parents[2])),
        "reference_fit": "video-only-matched-30",
        "reference_rule": "final-epoch",
        "same_quality": scores["quality"] == published["quality"],
        "same_per_clip": scores["per_clip"] == published["per_clip"],
        "same_observations": scores["observations_sha256"] == published["observations_sha256"],
        "same_reviewed_rows": scores["reviewed_rows_fingerprint"]
        == reference["reviewed_video_rows_fingerprint"],
        "same_weights": record["last_weights_sha256"]
        == reference["fits"]["video-only-matched-30"]["last_weights_sha256"],
        "same_training_fingerprint": training_fingerprint(prepared)
        == reference["fits"]["video-only-matched-30"]["training_fingerprint"],
        "ap50": scores["quality"]["ap50"],
        "ap50_95": scores["quality"]["ap50_95"],
        "precision_at_0_50": operating[0.50]["precision"],
        "recall_at_0_50": operating[0.50]["recall"],
        "true_positives_at_0_50": operating[0.50]["true_positives"],
        "reference_boxes": scores["quality"]["reference_boxes"],
    }
    observed = {
        "ap50": check["ap50"],
        "ap50_95": check["ap50_95"],
        "precision_at_0_50": check["precision_at_0_50"],
        "recall_at_0_50": check["recall_at_0_50"],
        "true_positives_at_0_50": check["true_positives_at_0_50"],
        "reference_boxes": check["reference_boxes"],
    }
    flags = {
        key: check[key]
        for key in (
            "same_quality",
            "same_per_clip",
            "same_observations",
            "same_reviewed_rows",
            "same_weights",
            "same_training_fingerprint",
        )
    }
    if observed != INSTRUMENT or not all(flags.values()):
        raise ValueError(f"the control did not reproduce the development instrument: {check}")
    return check


def score_test(dataset: Path, checkpoint: Path, output: Path) -> dict:
    """Score the detector on the reviewed frames of both reserved test recording groups."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    benchmark, prepared, assets = frozen_test(dataset)
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"] if entry["split"] == "test"}
    detector = RFDETRDetector(checkpoint)
    rows, predictions, observations = [], [], {}
    ignored_detections: Counter = Counter()
    decoded: Counter = Counter()
    test_hashes: list[str] = []
    test_phashes: list[int] = []
    for asset in assets:
        entry = entries[asset.asset_id]
        labels = read_labels(dataset, asset)
        if fingerprinted_labels(labels) != entry["labels_sha256"]:
            raise ValueError(f"reviewed labels changed for {asset.asset_id}")
        annotations: dict[int, list] = {}
        for annotation in labels.annotations:
            annotations.setdefault(annotation.frame_index, []).append(annotation)
        camouflaged = read_json(REVIEW / "reviews" / f"{entry['id']}.json")["challenges"].get(
            "camouflage", []
        )
        media = dataset_path(dataset, asset.relative_path)
        if checksum(media) != entry["media_sha256"]:
            raise ValueError(f"unverified reserved footage for {asset.asset_id}")
        stream = observations.setdefault(asset.asset_id, [])
        for frame in Decoder(media):
            detected = detector.detect(frame)
            decoded[asset.asset_id] += 1
            test_hashes.append(sha256(frame.image.tobytes()).hexdigest())
            test_phashes.append(image_perceptual_hash(frame.image))
            source_index = frame.index + entry["source_frames"][0]
            stream.append(
                {
                    "frame_index": frame.index,
                    "timestamp_s": frame.timestamp,
                    "detections": [d.model_dump(mode="json") for d in detected],
                }
            )
            if not reviewed(labels, frame.index):
                continue
            truth = annotations.get(frame.index, [])
            accepted = [a.bbox_xyxy for a in truth if not a.identity_ambiguous]
            ignored = [a.bbox_xyxy for a in truth if a.identity_ambiguous]
            kept, dropped = drop_ambiguous_matches(detected, accepted, ignored)
            ignored_detections[asset.asset_id] += dropped
            rows.append(
                {
                    "asset_id": asset.asset_id,
                    "frame_index": frame.index,
                    "image_area": asset.width * asset.height,
                    "camouflage": any(first <= source_index <= last for first, last in camouflaged),
                    "reference_boxes": len(accepted),
                    "ignored_boxes": len(ignored),
                    "boxes": accepted,
                }
            )
            predictions.append(kept)
    counts = benchmark["partitions"]["test"]["counts"]
    reviewed_frames = counts["positive_frames"] + counts["negative_frames"]
    if (
        dict(decoded)
        != {asset_id: entry["counts"]["frames"] for asset_id, entry in entries.items()}
        or len(rows) != reviewed_frames
        or set(observations) != set(entries)
    ):
        raise ValueError("reserved-test coverage differs from the frozen benchmark")
    result = quality(rows, predictions)
    per_clip = {
        asset.asset_id: quality(
            [row for row in rows if row["asset_id"] == asset.asset_id],
            [
                items
                for row, items in zip(rows, predictions, strict=True)
                if row["asset_id"] == asset.asset_id
            ],
        )
        for asset in assets
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "observations.json", observations)
    scores = {
        "schema_version": 1,
        "model": DETECTOR_KIND,
        "weights": WEIGHTS,
        "checkpoint_sha256": checksum(checkpoint),
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "reviewed_rows_fingerprint": fingerprint(rows),
        "observations_sha256": checksum(output / "observations.json"),
        "small_max_area_fraction": SMALL_MAX_AREA_FRACTION,
        "ignore_rule": (
            "A detection whose best IoU with a reference box is below 0.50 and whose best IoU with "
            "an identity-ambiguous reference box is at least 0.50 is ignored: it counts as neither a "
            "match nor a false positive, mirroring the tracking instrument's ambiguous-ground-truth "
            "rule in docs/evaluation.md."
        ),
        "coverage": {
            "decoded_frames": dict(decoded),
            "reviewed_frames": len(rows),
            "reviewed_frames_with_ambiguous_boxes": sum(row["ignored_boxes"] > 0 for row in rows),
            "reference_boxes": result["reference_boxes"],
            "ignored_ambiguous_boxes": sum(row["ignored_boxes"] for row in rows),
            "ignored_detections": dict(ignored_detections),
            "explicit_negative_frames": result["negative_frames"],
        },
        "duplicate_check": duplicate_check(prepared, test_hashes, test_phashes),
        "rights_check": rights_check(dataset, assets),
        "quality": result,
        "per_clip": per_clip,
    }
    write_json(output / "scores.json", scores)
    return scores


class ForecastReplay(TrackingScore):
    """TrackEval score that also counts why a track has no forecast history."""

    def __init__(self) -> None:
        super().__init__()
        self.suppression: Counter = Counter()

    def add(self, record, truth, ignored) -> None:
        super().add(record, truth, ignored)
        self.suppression.update(
            track.forecast_status for track in record.tracks if track.forecast is None
        )


def replay_test(dataset: Path, output: Path) -> dict:
    """Replay ByteTrack on both reserved test clips under the pre-registered camera policy."""
    benchmark, prepared, assets = frozen_test(dataset)
    run = output / "fit" / FIT_NAME
    record = read_json(run / "run.json")
    checkpoint = run / f"training/weights/{WEIGHTS}.pt"
    if checksum(checkpoint) != record["last_checkpoint_sha256"]:
        raise ValueError("the replay checkpoint changed after fitting")
    config = load_config(
        PipelineConfig, Path("configs/pipeline.yaml"), {"detector": {"device": "cpu"}}
    )
    if config.tracker.backend != "bytetrack":
        raise ValueError("expected the audited ByteTrack backend")
    detector = RFDETRDetector(checkpoint, config.detector.confidence)
    evidence = read_json(REVIEW / "tracking-audit-points.json")
    evidence = {
        **evidence,
        "selected_camera_modes": {
            **evidence["selected_camera_modes"],
            **{asset.asset_id.removeprefix("field-v1-"): CAMERA_POLICY for asset in assets},
        },
    }
    clips, sequences = {}, {}
    history: Counter = Counter()
    suppression: Counter = Counter()
    for asset in assets:
        clip = asset.asset_id.removeprefix("field-v1-")
        summary, scores, _ = score_clip(
            dataset, asset, config, detector, evidence, scores_type=ForecastReplay
        )
        entry = summary["tracking"][CAMERA_POLICY]["bytetrack"]
        replay_score = scores[CAMERA_POLICY, "bytetrack"]
        clips[clip] = {
            "asset_id": asset.asset_id,
            "recording_group": asset.recording_group_id,
            "decoded_frames": summary["decoded_frames"],
            "reviewed_frames": summary["reviewed_frames"],
            "camera_policy": CAMERA_POLICY,
            "camera_state_counts": summary["camera"][CAMERA_POLICY]["state_counts"],
            "camera_reference_changes": summary["camera"][CAMERA_POLICY]["reference_changes"],
            "detector_observations_fingerprint": summary["detector_observations_fingerprint"],
            "metrics": entry["metrics"],
            "forecast_history": entry["forecast_history"],
            "forecast_suppression_counts": dict(replay_score.suppression),
        }
        sequences[clip] = replay_score.mot
        history.update(entry["forecast_history"])
        suppression.update(replay_score.suppression)
    replay = {
        "schema_version": 1,
        "weights": WEIGHTS,
        "checkpoint_sha256": checksum(checkpoint),
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "camera_policy": {
            "rule": CAMERA_POLICY,
            "policy_sha256": checksum(POLICY),
            "fixed_before_scoring": read_json(POLICY)["fixed_before_test_scoring"],
        },
        "tracker": config.tracker.model_dump(mode="json"),
        "clips": clips,
        "all_clips": {
            "metrics": mot_metrics(sequences),
            "forecast_history": dict(history),
            "forecast_suppression_counts": dict(suppression),
        },
    }
    write_json(output / "replay-test.json", replay)
    return replay


def ignore_sensitivity(dataset: Path, output: Path, test: dict) -> dict:
    """Score the same detections with the ambiguous-only ones counted as false positives."""
    benchmark, _, assets = frozen_test(dataset)
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"] if entry["split"] == "test"}
    observations = read_json(output / "fit" / FIT_NAME / "test/observations.json")
    rows, predictions = [], []
    for asset in assets:
        entry = entries[asset.asset_id]
        labels = read_labels(dataset, asset)
        annotations: dict[int, list] = {}
        for annotation in labels.annotations:
            annotations.setdefault(annotation.frame_index, []).append(annotation)
        camouflaged = read_json(REVIEW / "reviews" / f"{entry['id']}.json")["challenges"].get(
            "camouflage", []
        )
        stream = {row["frame_index"]: row["detections"] for row in observations[asset.asset_id]}
        for frame_index, detections in sorted(stream.items()):
            if not reviewed(labels, frame_index):
                continue
            truth = annotations.get(frame_index, [])
            source_index = frame_index + entry["source_frames"][0]
            rows.append(
                {
                    "asset_id": asset.asset_id,
                    "frame_index": frame_index,
                    "image_area": asset.width * asset.height,
                    "camouflage": any(first <= source_index <= last for first, last in camouflaged),
                    "reference_boxes": sum(not a.identity_ambiguous for a in truth),
                    "ignored_boxes": sum(a.identity_ambiguous for a in truth),
                    "boxes": [a.bbox_xyxy for a in truth if not a.identity_ambiguous],
                }
            )
            predictions.append([Detection.model_validate(detection) for detection in detections])
    if fingerprint(rows) != test["reviewed_rows_fingerprint"]:
        raise ValueError("the rebuilt test rows differ from the scored rows")
    result = quality(rows, predictions)
    operating = {point["confidence"]: point for point in result["operating_points_iou50"]}
    return {
        "rule": "ambiguous-only detections counted as false positives instead of ignored",
        "recounted_detections": sum(
            test["coverage"]["ignored_detections"].get(asset.asset_id, 0) for asset in assets
        ),
        "ap50": result["ap50"],
        "precision_at_0_50": operating[0.50]["precision"],
        "recall_at_0_50": operating[0.50]["recall"],
        "true_positives_at_0_50": operating[0.50]["true_positives"],
        "false_positives_at_0_50": operating[0.50]["false_positives"],
        "per_recording": {
            asset.asset_id.removeprefix("field-v1-"): {
                "ap50": scores["ap50"],
                "operating_points_iou50": scores["operating_points_iou50"],
            }
            for asset, scores in (
                (
                    asset,
                    quality(
                        [row for row in rows if row["asset_id"] == asset.asset_id],
                        [
                            items
                            for row, items in zip(rows, predictions, strict=True)
                            if row["asset_id"] == asset.asset_id
                        ],
                    ),
                )
                for asset in assets
            )
        },
    }


def run_fit(dataset: Path, checkpoint: Path, output: Path) -> None:
    """Fit the frozen recipe once, pass the instrument check, then spend the test split."""
    benchmark, prepared, _ = frozen_test(dataset)
    run = output / "fit" / FIT_NAME
    if run.exists():
        raise FileExistsError(f"{FIT_NAME} is already fitted at {run}")
    if checksum(checkpoint) != RF_PRETRAINED_SHA256:
        raise ValueError("expected the publisher's verified RF-DETR Nano checkpoint")
    train_images = len(list((prepared / "images/train").glob("*.jpg")))
    if train_images != TRAIN_IMAGES:
        raise ValueError("the prepared training export changed")
    result = fit_rf(prepared, checkpoint, run, epochs=EPOCHS, batch=BATCH)
    resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
    minibatches = train_images // resolved["batch"]
    updates = minibatches * result["completed_epochs"]
    if (
        result["process_seed"] != PROCESS_SEED
        or result["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
        or result["completed_epochs"] != EPOCHS
        or resolved["epochs"] != EPOCHS
        or resolved["patience"] != EPOCHS
        or minibatches != MINIBATCHES
        or updates != UPDATES
    ):
        raise ValueError("the fit did not run the declared recipe")
    selected, final = run / "training/weights/best.pt", run / "training/weights/last.pt"
    selected_digests, final_digests = weight_digests(selected), weight_digests(final)
    record = {
        **result,
        "fit": FIT_NAME,
        "arm": "video-only",
        "epochs": EPOCHS,
        "batch": resolved["batch"],
        "train_images": train_images,
        "minibatches_per_epoch": minibatches,
        "optimizer_updates": updates,
        "final_epoch": result["completed_epochs"],
        "updates_at_selected_checkpoint": result["best_epoch"] * minibatches,
        "best_weights_sha256": selected_digests,
        "last_weights_sha256": final_digests,
        "selected_and_final_weights_identical": selected_digests == final_digests,
        "resolved_training": {k: v for k, v in resolved.items() if k not in {"data", "project"}},
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "training_fingerprint": training_fingerprint(prepared),
    }
    write_json(run / "run.json", record)
    score(dataset, DETECTOR_KIND, final, run / "development-final")
    if selected_digests != final_digests:
        score(dataset, DETECTOR_KIND, selected, run / "development-selected")
    development = read_json(run / "development-final/scores.json")
    instrument_check(development, record, prepared)
    score_test(dataset, final, run / "test")
    print(run / "run.json")


def targets(detection: dict, tracking: dict) -> dict:
    """Score the roadmap targets explicitly, including the signed margin."""

    def score(target: float, measured: float) -> dict:
        return {
            "target": target,
            "measured": measured,
            "met": measured >= target,
            "margin": measured - target,
            "shortfall": max(0.0, target - measured),
        }

    return {
        "map50": {**score(AP50_TARGET, detection["quality"]["ap50"]), "metric": "AP50"},
        "idf1": {**score(IDF1_TARGET, tracking["all_clips"]["metrics"]["idf1"]), "metric": "IDF1"},
    }


def report(dataset: Path, output: Path) -> None:
    """Verify the run and write the committed verification JSONs."""
    benchmark, prepared, assets = frozen_test(dataset)
    run = output / "fit" / FIT_NAME
    record = read_json(run / "run.json")
    resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
    development = read_json(run / "development-final/scores.json")
    test = read_json(run / "test/scores.json")
    replay = read_json(output / "replay-test.json")
    policy = read_json(POLICY)
    expected_checkpoint = checksum(run / f"training/weights/{WEIGHTS}.pt")
    if (
        record["fit"] != FIT_NAME
        or record["process_seed"] != PROCESS_SEED
        or record["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
        or record["completed_epochs"] != EPOCHS
        or record["epochs"] != EPOCHS
        or record["minibatches_per_epoch"] != MINIBATCHES
        or record["optimizer_updates"] != UPDATES
        or resolved["epochs"] != EPOCHS
        or resolved["patience"] != EPOCHS
        or resolved["seed"] != PROCESS_SEED
        or record["last_checkpoint_sha256"] != expected_checkpoint
        or record["benchmark_fingerprint"] != benchmark["fingerprint"]
        or record["split_fingerprint"] != benchmark["split_fingerprint"]
        or record["prepared_fingerprint"] != prepared.name
    ):
        raise ValueError("the fit did not run and save the declared recipe")
    for scores in (test, replay):
        if (
            scores["checkpoint_sha256"] != expected_checkpoint
            or scores["benchmark_fingerprint"] != benchmark["fingerprint"]
            or scores["split_fingerprint"] != benchmark["split_fingerprint"]
            or scores["prepared_fingerprint"] != prepared.name
        ):
            raise ValueError("a reserved-test result has stale provenance")
    if (
        policy["rule"] != CAMERA_POLICY
        or not policy["fixed_before_test_scoring"]
        or replay["camera_policy"]["rule"] != CAMERA_POLICY
        or replay["camera_policy"]["policy_sha256"] != checksum(POLICY)
        or any(clip["camera_policy"] != CAMERA_POLICY for clip in replay["clips"].values())
    ):
        raise ValueError("the replay did not use the pre-registered camera policy")
    if (
        test["coverage"]["reviewed_frames"]
        != benchmark["partitions"]["test"]["counts"]["positive_frames"]
    ):
        raise ValueError("the test scores do not cover every reviewed test frame")
    instrument = instrument_check(development, record, prepared)
    test_scalars = {
        clip: {
            "ap50": scores["ap50"],
            "ap50_95": scores["ap50_95"],
            "operating_points_iou50": scores["operating_points_iou50"],
            "reviewed_frames": scores["reviewed_frames"],
            "negative_frames": scores["negative_frames"],
            "reference_boxes": scores["reference_boxes"],
            "reference_small_boxes": scores["reference_small_boxes"],
            "reference_camouflage_boxes": scores["reference_camouflage_boxes"],
        }
        for clip, scores in (
            (clip.removeprefix("field-v1-"), scores) for clip, scores in test["per_clip"].items()
        )
    }
    verification = {
        "schema_version": 1,
        "recipe": {
            "model": "RF-DETR Nano (COCO initializer)",
            "initial_checkpoint_sha256": RF_PRETRAINED_SHA256,
            "input_size": RF_TRAINING["imgsz"],
            "encoder": "DINOv2 frozen (freeze=backbone.encoder)",
            "optimizer": "AdamW",
            "learning_rate": RF_TRAINING["lr"],
            "batch_size": BATCH,
            "process_seed": PROCESS_SEED,
            "epochs": EPOCHS,
            "train_images": record["train_images"],
            "minibatches_per_epoch": MINIBATCHES,
            "optimizer_updates": UPDATES,
            "checkpoint": f"training/weights/{WEIGHTS}.pt",
            "selection_rule": "final-epoch (T-021): score the checkpoint at the end of the budget",
            "best_epoch": record["best_epoch"],
            "selected_and_final_weights_identical": record["selected_and_final_weights_identical"],
            "final_checkpoint_sha256": expected_checkpoint,
            "final_weights_sha256": record["last_weights_sha256"],
            "resolved_training": record["resolved_training"],
            "elapsed_seconds": record["elapsed_seconds"],
        },
        "fingerprints": {
            "benchmark": benchmark["fingerprint"],
            "split": benchmark["split_fingerprint"],
            "prepared": prepared.name,
            "training_export": record["training_fingerprint"],
            "reviewed_development_rows": development["reviewed_rows_fingerprint"],
            "reviewed_test_rows": test["reviewed_rows_fingerprint"],
            "test_observations_sha256": test["observations_sha256"],
        },
        "instrument_check": instrument,
        "camera_policy": {
            "rule": policy["rule"],
            "policy_sha256": checksum(POLICY),
            "fixed_before_test_scoring": policy["fixed_before_test_scoring"],
            "informed_by": policy["informed_by"],
            "not_informed_by": policy["not_informed_by"],
            "clips": {
                clip: {
                    "recording_group": entry["recording_group"],
                    "camera_state_counts": entry["camera_state_counts"],
                    "camera_reference_changes": entry["camera_reference_changes"],
                }
                for clip, entry in replay["clips"].items()
            },
        },
        "detection": {
            "operating_points": [0.50, 0.10],
            "ignore_rule": test["ignore_rule"],
            "coverage": test["coverage"],
            "aggregate": {
                "ap50": test["quality"]["ap50"],
                "ap50_95": test["quality"]["ap50_95"],
                "operating_points_iou50": test["quality"]["operating_points_iou50"],
                "reviewed_frames": test["quality"]["reviewed_frames"],
                "negative_frames": test["quality"]["negative_frames"],
                "reference_boxes": test["quality"]["reference_boxes"],
                "reference_small_boxes": test["quality"]["reference_small_boxes"],
                "reference_camouflage_boxes": test["quality"]["reference_camouflage_boxes"],
            },
            "per_recording": test_scalars,
            "ignore_sensitivity": ignore_sensitivity(dataset, output, test),
            "duplicate_check": test["duplicate_check"],
            "rights_check": test["rights_check"],
        },
        "tracking": {
            "instrument": (
                "TrackEval 1.1.0 through octopus.evaluation.tracking.mot_metrics: HOTA, DetA and "
                "AssA averaged over the IoU grid, IDF1/MOTA/ID-switch/FRAG at IoU 0.50, only "
                "confirmed observed tracks, ambiguous-only predictions ignored"
            ),
            "tracker": replay["tracker"],
            "per_recording": {
                clip: {
                    "recording_group": entry["recording_group"],
                    "reviewed_frames": entry["reviewed_frames"],
                    "metrics": entry["metrics"],
                    "matched_instances": entry["forecast_history"]["matched_instances"],
                    "matched_forecast_ready_histories": entry["forecast_history"][
                        "matched_history_ready"
                    ],
                    "forecast_history": entry["forecast_history"],
                    "forecast_suppression_counts": entry["forecast_suppression_counts"],
                }
                for clip, entry in replay["clips"].items()
            },
            "aggregate": {
                "metrics": replay["all_clips"]["metrics"],
                "matched_instances": replay["all_clips"]["forecast_history"]["matched_instances"],
                "matched_forecast_ready_histories": replay["all_clips"]["forecast_history"][
                    "matched_history_ready"
                ],
                "forecast_history": replay["all_clips"]["forecast_history"],
                "forecast_suppression_counts": replay["all_clips"]["forecast_suppression_counts"],
            },
        },
        "targets": targets(test, replay),
        "split_reservation": {
            **split_reservation(prepared, assets),
            "training_fingerprint": training_fingerprint(prepared),
        },
        "contributions": {
            "test_images_in_training": 0,
            "test_images_in_checkpoint_selection": 0,
            "thresholds_tuned_on_test": 0,
            "camera_policy_informed_by_test": False,
            "statement": (
                "The two reserved test groups supplied no training image, no checkpoint-selection "
                "image, no threshold and no camera-mode choice. The fit reads only "
                "images/train; checkpoint selection reads only images/val; the operating points are "
                "the configured 0.50 and 0.10; and the camera policy was committed before the "
                "first reserved-test inference pass."
            ),
        },
    }
    write_json(VERIFICATION / OUTPUT_NAMES["scores"], test)
    write_json(VERIFICATION / OUTPUT_NAMES["replay"], replay)
    write_json(VERIFICATION / OUTPUT_NAMES["report"], verification)
    print(VERIFICATION / OUTPUT_NAMES["report"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--checkpoint", type=Path, required=True)
    commands.add_parser("score")
    commands.add_parser("replay")
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "run":
        run_fit(args.dataset, args.checkpoint, args.output)
    elif args.command == "score":
        run = args.output / "fit" / FIT_NAME
        score_test(args.dataset, run / f"training/weights/{WEIGHTS}.pt", run / "test")
    elif args.command == "replay":
        print(replay_test(args.dataset, args.output))
    else:
        report(args.dataset, args.output)


if __name__ == "__main__":
    main()
