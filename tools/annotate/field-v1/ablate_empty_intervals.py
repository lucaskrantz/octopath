"""Measure whether reviewed empty-interval negatives control field-v1 false positives."""

import argparse
import shutil
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import yaml
from compare_detectors import (
    CONFIDENCE_LEVELS,
    REVIEW,
    RF_INPUT_SIZE,
    RF_TRAINING,
    SCORE_FLOOR,
    RFDETRDetector,
    fit_rf,
    frozen_field,
    score,
    train_rf,
)

from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.manifest import load_manifest
from octopus.datasets.validate import split_snapshot
from octopus.io import atomic_text, checksum, dataset_path, fingerprint, read_json, write_json
from octopus.types import VideoFrame
from octopus.video.decode import Decoder

EMPTY_INTERVALS = REVIEW.parent / "evidence/empty-intervals-report.json"
ARMS = ("video-only", "video-plus-empty-frames")
SUPPLEMENT = ARMS[1]
SPLITS = ("train", "val", "test")
PROJECTION_SPLITS = ("train", "val")
NEAR_DUPLICATE_BITS = 5
MATCHED_UPDATES = 270
ARM_EPOCHS = {"video-only": 30, SUPPLEMENT: 15}
REVIEW_PER_SPAN = 24
TRAIN_PER_SPAN = 19
TRAINED_NEGATIVES = 2 * TRAIN_PER_SPAN
DETECTOR_KIND = "rf-detr-nano"


def inventory(root: Path, split: str) -> dict[str, dict[str, str]]:
    image_paths = list((root / "images" / split).iterdir())
    label_paths = list((root / "labels" / split).iterdir())
    images = {path.stem: path for path in image_paths if path.is_file() and path.suffix == ".jpg"}
    labels = {path.stem: path for path in label_paths if path.is_file() and path.suffix == ".txt"}
    if (
        not images
        or set(images) != set(labels)
        or len(images) != len(image_paths)
        or len(labels) != len(label_paths)
    ):
        raise ValueError(f"{split} must have matched image and label exports")
    return {
        name: {"image_sha256": checksum(images[name]), "label_sha256": checksum(labels[name])}
        for name in sorted(images)
    }


def span_index(first: int, last: int, position: int, count: int, offset: float = 0.0) -> int:
    """Evenly spaced sample of one span: round(first + (i+offset)*(last-first)/count)."""
    return round(first + (position + offset) * (last - first) / count)


def review_evidence(corpus: Path) -> dict:
    """Validate the review record and return negatives, training selection and held-out frames."""
    evidence = read_json(EMPTY_INTERVALS)
    split = read_json(REVIEW / "verification/split.json")
    reserved = {group for group, name, _ in split["assets"].values() if name != "train"}
    control_groups = {group for group, name, _ in split["assets"].values() if name == "train"}
    sources, assets = load_manifest(corpus)
    by_id = {asset.asset_id: asset for asset in assets}
    by_source = {source.source_id: source for source in sources}
    spans = {span["asset_id"]: span for span in evidence["spans"]}
    harvested = {row["asset_id"] for row in evidence["judgments"] if row["admitted"]} | {
        row["asset_id"] for row in evidence["heldout"]
    }
    if len(spans) != 2 or set(spans) != harvested:
        raise ValueError("the review record must supply two harvest spans")
    for span in spans.values():
        if span["reviewed_frames"] != REVIEW_PER_SPAN or span["heldout_frames"] != REVIEW_PER_SPAN:
            raise ValueError(f"{span['asset_id']} does not carry the reviewed sample size")
        if span["recording_group_id"] in reserved or span["recording_group_id"] in control_groups:
            raise ValueError(f"{span['asset_id']} overlaps a field-v1 group")
    admitted, per_span = [], {}
    for judgment in evidence["judgments"]:
        if not judgment["admitted"]:
            continue
        asset_id = judgment["asset_id"]
        asset = by_id[asset_id]
        source = by_source[asset.source_id]
        span = spans[asset_id]
        if (
            judgment["outcome"] != "empty"
            or judgment["boxes_xyxy"]
            or asset.media_type != "video"
            or asset.split is not None
            or asset.license_status != "verified"
            or source.status != "verified"
            or "training" not in source.permitted_uses
            or not source.license
            or not source.version
            or judgment["recording_group_id"] != asset.recording_group_id
            or judgment["recording_group_id"] in reserved
            or (judgment["width"], judgment["height"]) != (asset.width, asset.height)
            or not (span["first_frame"] <= judgment["source_frame"] <= span["last_frame"])
        ):
            raise ValueError(f"unverified negative or clip provenance for {asset_id}")
        admitted.append({**judgment, "asset": asset, "span": span})
        per_span.setdefault(asset_id, []).append(judgment["source_frame"])
    if len(admitted) != evidence["metrics"]["admitted_negative_frames"]:
        raise ValueError("admitted negative count differs from the frozen review")
    training = []
    for asset_id, indices in sorted(per_span.items()):
        indices = sorted(indices)
        span = spans[asset_id]
        if indices != [
            span_index(span["first_frame"], span["last_frame"], i, REVIEW_PER_SPAN)
            for i in range(REVIEW_PER_SPAN)
        ]:
            raise ValueError(f"{asset_id} reviewed frames differ from the sampling rule")
        chosen = [
            round(i * (REVIEW_PER_SPAN - 1) / (TRAIN_PER_SPAN - 1)) for i in range(TRAIN_PER_SPAN)
        ]
        if len(set(chosen)) != TRAIN_PER_SPAN:
            raise ValueError("training selection repeats a reviewed frame")
        selected = {indices[i] for i in chosen}
        training.extend(
            row
            for row in admitted
            if row["source_frame"] in selected and row["asset_id"] == asset_id
        )
    if len(training) != TRAINED_NEGATIVES:
        raise ValueError("expected the frozen 38 training negatives")
    heldout, seen = [], set()
    for row in evidence["heldout"]:
        asset_id = row["asset_id"]
        asset = by_id[asset_id]
        span = spans[asset_id]
        if (
            asset.media_type != "video"
            or asset.split is not None
            or asset.recording_group_id != row["recording_group_id"]
        ):
            raise ValueError(f"unverified held-out provenance for {asset_id}")
        if (row["width"], row["height"]) != (asset.width, asset.height):
            raise ValueError(f"held-out frame geometry differs for {asset_id}")
        if not (span["first_frame"] <= row["source_frame"] <= span["last_frame"]):
            raise ValueError("held-out frame outside the reviewed span")
        if (asset_id, row["source_frame"]) in seen:
            raise ValueError("duplicate held-out frame")
        seen.add((asset_id, row["source_frame"]))
        heldout.append({**row, "asset": asset})
    expected = {
        (asset_id, span_index(span["first_frame"], span["last_frame"], i, REVIEW_PER_SPAN, 0.5))
        for asset_id, span in spans.items()
        for i in range(REVIEW_PER_SPAN)
    }
    if seen != expected:
        raise ValueError("held-out frames differ from the frozen sampling rule")
    if seen & {(row["asset_id"], row["source_frame"]) for row in admitted}:
        raise ValueError("held-out frames must be disjoint from every reviewed negative")
    if len(heldout) != evidence["metrics"]["heldout_empty_frames"]:
        raise ValueError("held-out frame count differs from the frozen review")
    return {
        "evidence": evidence,
        "admitted": admitted,
        "training": training,
        "heldout": heldout,
        "spans": spans,
        "reserved": sorted(reserved),
        "control_groups": sorted(control_groups),
    }


def decode_frames(path: Path, wanted: set[int]) -> list[tuple[int, object]]:
    decoded = []
    for index, frame in enumerate(Decoder(path)):
        if index in wanted:
            decoded.append((index, frame.image))
        if index > max(wanted):
            break
    if len(decoded) != len(wanted):
        raise ValueError(f"missing sampled frames in {path.name}")
    return decoded


def verified_rows(corpus: Path, frames: list[dict]) -> list[dict]:
    rows = []
    for frame in frames:
        path = dataset_path(corpus, frame["asset"].relative_path)
        pixels = dict(decode_frames(path, {frame["source_frame"]}))[frame["source_frame"]]
        if sha256(pixels.tobytes()).hexdigest() != frame["sha256"]:
            raise ValueError(
                f"reviewed frame differs from the frozen source for {frame['asset_id']}"
            )
        rows.append({**frame, "pixels": pixels})
    return rows


def duplicate_check(dataset: Path, frames: list[dict], frozen_split: dict) -> dict:
    _, videos = load_manifest(dataset)
    if split_snapshot(videos) != frozen_split or any(
        video.media_type != "video" for video in videos
    ):
        raise ValueError("video membership differs from the frozen field-v1 split")
    groups = {row["asset"].recording_group_id for row in frames}
    media_hashes = {row["asset"].sha256 for row in frames}
    decoded_hashes = {row["sha256"] for row in frames}
    perceptual = {(row["asset_id"], row["source_frame"]): int(row["phash"], 16) for row in frames}
    closest, closest_within = 64, 64
    for (name, value), (other, candidate) in combinations(perceptual.items(), 2):
        distance = (candidate ^ value).bit_count()
        if name[0] == other[0]:
            # Consecutive frames of one near-static shot show the same empty patch.
            closest_within = min(closest_within, distance)
            continue
        closest = min(closest, distance)
        if distance <= NEAR_DUPLICATE_BITS:
            raise ValueError(f"perceptually similar empty frames {name} and {other}")
    strides = {}
    for asset_id in sorted({name[0] for name in perceptual}):
        indices = sorted(name[1] for name in perceptual if name[0] == asset_id)
        strides[asset_id] = min((b - a for a, b in zip(indices, indices[1:])), default=None)
    frame_counts = Counter()
    for video in videos:
        path = dataset_path(dataset, video.relative_path)
        if (
            video.recording_group_id in groups
            or video.sha256 in media_hashes
            or checksum(path) != video.sha256
        ):
            raise ValueError(f"video overlaps the empty frames or changed: {video.asset_id}")
        for frame in Decoder(path):
            if sha256(frame.image.tobytes()).hexdigest() in decoded_hashes:
                raise ValueError(f"an empty frame duplicates a frame of {video.asset_id}")
            phash = image_perceptual_hash(frame.image)
            distance = min((value ^ phash).bit_count() for value in perceptual.values())
            closest = min(closest, distance)
            if distance <= NEAR_DUPLICATE_BITS:
                raise ValueError(f"perceptual overlap in {video.asset_id} at frame {frame.index}")
            frame_counts[video.split] += 1
    return {
        "video_frames_checked": dict(frame_counts),
        "including_video_test_integrity_only": True,
        "minimum_cross_clip_perceptual_distance": closest,
        "minimum_within_clip_perceptual_distance": closest_within,
        "minimum_frame_stride_within_clip": strides,
        "perceptual_rejection_distance": NEAR_DUPLICATE_BITS,
        "recording_group_overlaps": 0,
        "exact_duplicates": 0,
        "near_duplicates_at_threshold": 0,
    }


def export_supplement(
    prepared: Path, target: Path, frames: list[dict], original: dict, rows: list[dict]
) -> dict[str, dict[str, str]]:
    for split in PROJECTION_SPLITS:
        for kind in ("images", "labels"):
            shutil.copytree(prepared / kind / split, target / kind / split)
    for row in rows:
        name = f"{row['asset_id']}-{row['source_frame']:08d}"
        target_image = target / "images/train" / f"{name}.jpg"
        target_label = target / "labels/train" / f"{name}.txt"
        if target_image.exists() or not cv2.imwrite(str(target_image), row["pixels"]):
            raise ValueError(f"cannot export reviewed empty frame {name}")
        # An empty label file is the standard YOLO encoding for a background image; the pinned
        # single-process RF-DETR loader parses it into a zero-row target.
        atomic_text(target_label, "")
    augmented = inventory(target, "train")
    added = set(augmented) - set(original["train"])
    if (
        len(augmented) != len(original["train"]) + len(frames)
        or any(augmented.get(name) != item for name, item in original["train"].items())
        or inventory(target, "val") != original["val"]
        or len(added) != len(frames)
    ):
        raise ValueError("supplement changed video training or development exports")
    for name in added:
        if (target / "labels/train" / f"{name}.txt").read_text() != "":
            raise ValueError(f"empty frame {name} was exported with a non-empty label")
    return augmented


def prepare(dataset: Path, corpus: Path, output: Path) -> dict:
    benchmark, prepared = frozen_field(dataset)
    frozen = read_json(REVIEW / "verification/split.json")
    evidence = review_evidence(corpus)
    rows = verified_rows(corpus, evidence["training"])
    frames = [{**row, "phash": f"{image_perceptual_hash(row['pixels']):016x}"} for row in rows]
    heldout = verified_rows(corpus, evidence["heldout"])
    duplicates = duplicate_check(dataset, frames, frozen["assets"])
    original = {split: inventory(prepared, split) for split in SPLITS}
    if {split: len(items) for split, items in original.items()} != {
        "train": 37,
        "val": 23,
        "test": 10,
    }:
        raise ValueError("expected the T-012 field-v1 export membership")

    output.mkdir(parents=True, exist_ok=True)
    target = output / "supplemented"
    if target.exists():
        raise FileExistsError(f"prepared training images already exist at {target}")
    with TemporaryDirectory(dir=output, prefix=".supplemented-") as staged:
        augmented = export_supplement(prepared, Path(staged), frames, original, rows)
        Path(staged).rename(target)
    epochs = {arm: ARM_EPOCHS[arm] for arm in ARMS}
    minibatches = {
        "video-only": len(original["train"]) // RF_TRAINING["batch_size"],
        SUPPLEMENT: len(augmented) // RF_TRAINING["batch_size"],
    }
    if any(minibatches[arm] * epochs[arm] != MATCHED_UPDATES for arm in ARMS):
        raise ValueError("arms do not share the matched optimizer-update budget")
    frame_keys = (
        "asset_id",
        "recording_group_id",
        "source_frame",
        "timestamp_s",
        "sha256",
        "phash",
        "width",
        "height",
        "note",
    )
    span_keys = (
        "asset_id",
        "recording_group_id",
        "first_frame",
        "last_frame",
        "first_timestamp_s",
        "last_timestamp_s",
        "width",
        "height",
        "sampling_rule",
    )
    manifest = {
        "schema_version": 1,
        "version": "field-v1-t020-empty-intervals-v1",
        "corpus_root": str(corpus.resolve()),
        "field_benchmark_fingerprint": benchmark["fingerprint"],
        "field_split_fingerprint": frozen["fingerprint"],
        "field_prepared_fingerprint": prepared.name,
        "video_assets": frozen["assets"],
        "video_exports": original,
        "training_arms": {"video-only": original["train"], SUPPLEMENT: augmented},
        "training_fingerprints": {
            "video-only": fingerprint([prepared.name, original["train"]]),
            SUPPLEMENT: fingerprint([prepared.name, augmented]),
        },
        "review_evidence_sha256": checksum(EMPTY_INTERVALS),
        "reviewed_sample_metrics": evidence["evidence"]["metrics"],
        "reserved_field_groups": evidence["reserved"],
        "control_field_groups": evidence["control_groups"],
        "selection_rule": (
            "Admit the review's 48 explicit negative frames and train on 38 of them, 19 per "
            "reviewed span, the largest count that keeps 270 matched optimizer updates against "
            "the 37-frame video-only arm (37 + 38 = 75 images, 18 minibatches per epoch, 15 "
            "epochs)."
        ),
        "epochs": epochs,
        "minibatches_per_epoch": minibatches,
        "matched_optimizer_updates": MATCHED_UPDATES,
        "empty_spans": [
            {key: span[key] for key in span_keys} for span in evidence["spans"].values()
        ],
        "empty_frames": [{key: row[key] for key in frame_keys} for row in frames],
        "heldout_frames": [
            {
                **{key: row[key] for key in frame_keys if key != "phash"},
                "media_path": str(dataset_path(corpus, row["asset"].relative_path)),
            }
            for row in heldout
        ],
        "duplicate_check": duplicates,
    }
    write_json(output / "cohort.json", manifest)
    return manifest


def measure_empty_frames(output: Path, run: Path, arm: str) -> dict:
    import torch

    torch.set_num_threads(4)
    cohort = read_json(output / "cohort.json")
    checkpoint = run / "training/weights/best.pt"
    selection = read_json(run / "selection.json")
    if checksum(checkpoint) != selection["best_checkpoint_sha256"]:
        raise ValueError(f"{arm} measurement does not use the selected checkpoint")
    detector = RFDETRDetector(checkpoint, SCORE_FLOOR)
    decoded: dict[str, dict[int, object]] = {}
    for row in cohort["heldout_frames"]:
        media = row["media_path"]
        if media not in decoded:
            wanted = {
                frame["source_frame"]
                for frame in cohort["heldout_frames"]
                if frame["media_path"] == media
            }
            decoded[media] = dict(decode_frames(Path(media), wanted))
    records = []
    for row in cohort["heldout_frames"]:
        pixels = decoded[row["media_path"]][row["source_frame"]]
        if sha256(pixels.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"held-out frame changed before measurement: {row['source_frame']}")
        detections = detector.detect(VideoFrame(0, 0, Fraction(1), None, pixels))
        records.append(
            {
                "asset_id": row["asset_id"],
                "recording_group_id": row["recording_group_id"],
                "source_frame": row["source_frame"],
                "timestamp_s": row["timestamp_s"],
                "sha256": row["sha256"],
                "detections": [
                    {"confidence": d.confidence, "bbox_xyxy": list(d.bbox_xyxy)} for d in detections
                ],
            }
        )
    by_span: dict[str, dict] = {}
    for record in records:
        span = by_span.setdefault(record["asset_id"], {})
        for confidence in CONFIDENCE_LEVELS:
            key = f"{confidence:.2f}"
            counts = span.setdefault(
                key, {"frames": 0, "frames_with_false_positives": 0, "false_positives": 0}
            )
            hits = [d for d in record["detections"] if d["confidence"] >= confidence]
            counts["frames"] += 1
            counts["frames_with_false_positives"] += bool(hits)
            counts["false_positives"] += len(hits)
    totals = {}
    for confidence in CONFIDENCE_LEVELS:
        visible = [
            d for record in records for d in record["detections"] if d["confidence"] >= confidence
        ]
        frames_with = sum(
            1
            for record in records
            if any(d["confidence"] >= confidence for d in record["detections"])
        )
        totals[f"{confidence:.2f}"] = {
            "frames": len(records),
            "frames_with_false_positives": frames_with,
            "false_positives": len(visible),
            "false_positives_per_frame": len(visible) / len(records),
        }
    report = {
        "schema_version": 1,
        "arm": arm,
        "checkpoint_sha256": checksum(checkpoint),
        "cohort_sha256": checksum(output / "cohort.json"),
        "confidence_floor": SCORE_FLOOR,
        "input_size": RF_INPUT_SIZE,
        "frames": records,
        "by_span": by_span,
        "totals": totals,
    }
    write_json(run / "empty-frames.json", report)
    return report


def run_arm(dataset: Path, checkpoint: Path, output: Path, arm: str) -> None:
    run = output / arm
    benchmark, prepared = frozen_field(dataset)
    manifest = read_json(output / "cohort.json")
    target = prepared if arm == "video-only" else output / "supplemented"
    if (
        manifest["field_benchmark_fingerprint"] != benchmark["fingerprint"]
        or prepared.name != manifest["field_prepared_fingerprint"]
        or inventory(target, "train") != manifest["training_arms"][arm]
        or inventory(target, "val") != manifest["video_exports"]["val"]
    ):
        raise ValueError(f"{arm} training or development export differs from the audited cohort")
    epochs = ARM_EPOCHS[arm]
    if manifest["epochs"][arm] != epochs:
        raise ValueError(f"{arm} epoch budget differs from the matched-update design")
    training = {"epochs": epochs, "batch": RF_TRAINING["batch_size"]}
    if arm == "video-only":
        train_rf(dataset, checkpoint, run, **training)
    else:
        if (target / "images/test").exists() or (target / "labels/test").exists():
            raise ValueError("the supplemental projection must contain only train and val")
        result = fit_rf(target, checkpoint, run, **training)
        write_json(
            run / "selection.json",
            {
                **result,
                "benchmark_fingerprint": benchmark["fingerprint"],
                "split_fingerprint": benchmark["split_fingerprint"],
                "prepared_fingerprint": prepared.name,
                "training_fingerprint": manifest["training_fingerprints"][arm],
                "cohort_sha256": checksum(output / "cohort.json"),
            },
        )
    score(dataset, DETECTOR_KIND, run / "training/weights/best.pt", run / "development")
    measure_empty_frames(output, run, arm)


def score_delta(control: dict, supplemented: dict) -> dict:
    def diff(left: dict, right: dict, keys: tuple[str, ...]) -> dict:
        return {
            k: right[k] - left[k] if right[k] is not None and left[k] is not None else None
            for k in keys
        }

    fields = (
        "precision",
        "recall",
        "true_positives",
        "false_positives",
        "false_negatives",
        "negative_frames_with_false_positives",
        "false_positives_on_negative_frames",
        "matched_small_boxes",
        "matched_camouflage_boxes",
        "small_box_recall",
        "camouflage_recall",
    )
    matched = []
    for left, right in zip(
        control["operating_points_iou50"], supplemented["operating_points_iou50"], strict=True
    ):
        if left["confidence"] != right["confidence"]:
            raise ValueError("confidence thresholds differ between the two detector runs")
        matched.append({"confidence": left["confidence"], **diff(left, right, fields)})
    return {**diff(control, supplemented, ("ap50", "ap50_95")), "operating_points_iou50": matched}


def empty_frame_delta(control: dict, treatment: dict) -> dict:
    delta = {}
    for confidence in control["totals"]:
        left, right = control["totals"][confidence], treatment["totals"][confidence]
        delta[confidence] = {
            "false_positives": right["false_positives"] - left["false_positives"],
            "frames_with_false_positives": right["frames_with_false_positives"]
            - left["frames_with_false_positives"],
            "false_positives_per_frame": right["false_positives_per_frame"]
            - left["false_positives_per_frame"],
        }
    return delta


def report(dataset: Path, output: Path) -> None:
    benchmark, prepared = frozen_field(dataset)
    cohort = read_json(output / "cohort.json")
    cohort_hash = checksum(output / "cohort.json")
    if {split: inventory(prepared, split) for split in SPLITS} != cohort["video_exports"]:
        raise ValueError("a frozen video export changed")
    supplemented = output / "supplemented"
    if (
        inventory(supplemented, "train") != cohort["training_arms"][SUPPLEMENT]
        or inventory(supplemented, "val") != cohort["video_exports"]["val"]
    ):
        raise ValueError("supplemented export changed after training")
    scores, training, trainer_configs, empties = {}, {}, {}, {}
    for arm in ARMS:
        run = output / arm
        scores[arm] = read_json(run / "development/scores.json")
        selection = read_json(run / "selection.json")
        actual_checkpoint = checksum(run / "training/weights/best.pt")
        resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
        trainer_configs[arm] = {k: v for k, v in resolved.items() if k not in {"data", "project"}}
        train_images = len(cohort["training_arms"][arm])
        if (
            actual_checkpoint != selection["best_checkpoint_sha256"]
            or actual_checkpoint != scores[arm]["checkpoint_sha256"]
            or checksum(run / "development/observations.json") != scores[arm]["observations_sha256"]
            or selection["process_seed"] != RF_TRAINING["seed"]
            or selection["benchmark_fingerprint"] != benchmark["fingerprint"]
            or selection["prepared_fingerprint"] != prepared.name
        ):
            raise ValueError(f"incomplete training or provenance for {arm}")
        training[arm] = {
            **selection,
            "training_fingerprint": cohort["training_fingerprints"][arm],
            "train_images": train_images,
            "development_images_for_checkpoint_selection": len(cohort["video_exports"]["val"]),
            # The pinned single-process RF-DETR loader drops the incomplete batch.
            "minibatches_per_epoch": train_images // resolved["batch"],
            "optimizer_updates": (train_images // resolved["batch"])
            * selection["completed_epochs"],
        }
        if training[arm]["optimizer_updates"] != cohort["matched_optimizer_updates"]:
            raise ValueError(f"{arm} did not spend the matched optimizer-update budget")
        empties[arm] = read_json(run / "empty-frames.json")
        if (
            empties[arm]["checkpoint_sha256"] != actual_checkpoint
            or empties[arm]["cohort_sha256"] != cohort_hash
        ):
            raise ValueError(f"empty-frame measurement for {arm} has stale provenance")
    control, treatment = (scores[arm] for arm in ARMS)
    differing = {
        key: (trainer_configs[ARMS[0]][key], trainer_configs[ARMS[1]][key])
        for key in trainer_configs[ARMS[0]]
        if trainer_configs[ARMS[0]][key] != trainer_configs[ARMS[1]][key]
    }
    if set(differing) != {"epochs", "patience"}:
        raise ValueError(f"resolved RF-DETR training options differ unexpectedly: {differing}")
    for key in (
        "model",
        "benchmark_fingerprint",
        "split_fingerprint",
        "prepared_fingerprint",
        "reviewed_rows_fingerprint",
        "inference",
        "small_max_area_fraction",
    ):
        if control[key] != treatment[key]:
            raise ValueError(f"detector scores disagree on {key}")
    hard_clips = read_json(REVIEW / "verification/hard-clips-ablation-report.json")
    t017 = hard_clips["training"]["video-only"]
    t017_scores = hard_clips["development"]["video-only"]
    # T-017 recorded its own control checkpoint sha next to T-014's without asserting equality:
    # torch serialisation of identical weights is not byte stable across runs. The instrument
    # check therefore pins the observations, scores, selected epoch and COCO metrics.
    instrument = {
        "t017_control_checkpoint_sha256": t017["best_checkpoint_sha256"],
        "control_checkpoint_sha256": training["video-only"]["best_checkpoint_sha256"],
        "same_checkpoint_bytes": training["video-only"]["best_checkpoint_sha256"]
        == t017["best_checkpoint_sha256"],
        "same_reviewed_rows": control["reviewed_rows_fingerprint"]
        == hard_clips["reviewed_video_rows_fingerprint"],
        "same_observations": scores["video-only"]["observations_sha256"]
        == t017_scores["observations_sha256"],
        "same_quality": control["quality"] == t017_scores["quality"],
        "same_per_clip": scores["video-only"]["per_clip"] == t017_scores["per_clip"],
        "same_best_epoch": training["video-only"]["best_epoch"] == t017["best_epoch"],
        "same_best_coco_ap50": training["video-only"]["best_coco_ap50"] == t017["best_coco_ap50"],
        "same_best_coco_ap50_95": training["video-only"]["best_coco_ap50_95"]
        == t017["best_coco_ap50_95"],
        "elapsed_seconds_ratio": training["video-only"]["elapsed_seconds"]
        / t017["elapsed_seconds"],
        "quality_delta": score_delta(t017_scores["quality"], control["quality"]),
    }
    if not all(
        instrument[key]
        for key in (
            "same_reviewed_rows",
            "same_observations",
            "same_quality",
            "same_per_clip",
            "same_best_epoch",
            "same_best_coco_ap50",
            "same_best_coco_ap50_95",
        )
    ):
        raise ValueError("the control arm did not reproduce the T-017 video-only scores")
    negative_frames = control["quality"]["negative_frames"]
    write_json(
        output / "report.json",
        {
            "schema_version": 1,
            "field_benchmark_fingerprint": benchmark["fingerprint"],
            "field_split_fingerprint": benchmark["split_fingerprint"],
            "reviewed_video_rows_fingerprint": control["reviewed_rows_fingerprint"],
            "review_evidence_sha256": cohort["review_evidence_sha256"],
            "cohort_sha256": cohort_hash,
            "empty_span_count": len(cohort["empty_spans"]),
            "empty_spans": cohort["empty_spans"],
            "empty_frame_count": len(cohort["empty_frames"]),
            "empty_frame_source_counts": dict(
                Counter(row["recording_group_id"] for row in cohort["empty_frames"])
            ),
            "heldout_frame_count": len(cohort["heldout_frames"]),
            "heldout_source_counts": dict(
                Counter(row["recording_group_id"] for row in cohort["heldout_frames"])
            ),
            "reserved_field_groups": cohort["reserved_field_groups"],
            "control_field_groups": cohort["control_field_groups"],
            "video_test_assets": sorted(
                asset
                for asset in cohort["video_assets"]
                if cohort["video_assets"][asset][1] == "test"
            ),
            "training": training,
            "resolved_backend": trainer_configs[ARMS[0]],
            "resolved_backend_differences": differing,
            "matched_optimizer_updates": cohort["matched_optimizer_updates"],
            "inference": control["inference"],
            "dependency_versions": control["benchmark"]["dependency_versions"],
            "development": {
                arm: {
                    key: scores[arm][key] for key in ("quality", "per_clip", "observations_sha256")
                }
                for arm in ARMS
            },
            "development_negative_frames": negative_frames,
            "false_positives_per_development_negative_frame": {
                arm: {
                    f"{point['confidence']:.2f}": point["false_positives_on_negative_frames"]
                    / negative_frames
                    for point in scores[arm]["quality"]["operating_points_iou50"]
                }
                for arm in ARMS
            },
            "delta_with_empty_frames": score_delta(control["quality"], treatment["quality"]),
            "per_clip_delta_with_empty_frames": {
                name: score_delta(control["per_clip"][name], treatment["per_clip"][name])
                for name in control["per_clip"]
            },
            "heldout_empty_frames": {
                arm: {
                    "totals": empties[arm]["totals"],
                    "by_span": empties[arm]["by_span"],
                    "frames": len(empties[arm]["frames"]),
                }
                for arm in ARMS
            },
            "heldout_delta_with_empty_frames": empty_frame_delta(
                empties["video-only"], empties[SUPPLEMENT]
            ),
            "instrument_check": instrument,
            "duplicate_check": cohort["duplicate_check"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--corpus", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    measure = commands.add_parser("measure")
    measure.add_argument("--arm", choices=ARMS, required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        prepare(args.dataset, args.corpus, args.output)
        print(args.output / "cohort.json")
    elif args.command == "run":
        run_arm(args.dataset, args.checkpoint, args.output, args.arm)
    elif args.command == "measure":
        measure_empty_frames(args.output, args.output / args.arm, args.arm)
        print(args.output / args.arm / "empty-frames.json")
    else:
        report(args.dataset, args.output)
        print(args.output / "report.json")


if __name__ == "__main__":
    main()
