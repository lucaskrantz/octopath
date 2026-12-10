"""Repeat the hard-clip ablation with the broadcast overlay painted out of every frame."""

import argparse
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import cv2
import yaml
from ablate_hard_clips import (
    ARMS,
    MATCHED_ARMS,
    MATCHED_UPDATES,
    PROJECTION_SPLITS,
    SPLITS,
    admitted_frames,
    decode_frames,
    duplicate_check,
    inventory,
    replay,
    run_arm,
    score_delta,
)
from compare_detectors import REVIEW, RF_TRAINING, frozen_field

from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.convert import yolo_label
from octopus.datasets.manifest import load_manifest
from octopus.io import atomic_text, checksum, dataset_path, fingerprint, read_json, write_json

OVERLAY_REVIEW = REVIEW.parent / "evidence/hard-clips-overlay-report.json"
T017_COHORT = REVIEW / "verification/hard-clips-ablation-cohort.json"
T017_REPORT = REVIEW / "verification/hard-clips-ablation-report.json"
VERSION = "field-v1-t018-hard-clip-overlays-v1"
EXPECTED_REVIEWED = 38
EXPECTED_FRAMES = 37
EXPECTED_VIDEO_EXPORTS = {"train": 37, "val": 23, "test": 10}
DETECTOR_KIND = "rf-detr-nano"


def donor_rect(rect: list[int], fill_from: str) -> list[int]:
    """The equal-sized band beyond a rectangle's fill edge, mirrored into it."""
    x1, y1, x2, y2 = rect
    height = y2 - y1
    if fill_from == "below":
        return [x1, y2, x2, y2 + height]
    if fill_from == "above":
        return [x1, y1 - height, x2, y1]
    raise ValueError(f"unknown fill direction {fill_from}")


def intersection(left: list[int], right: list[int]) -> list[int] | None:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    return None if x1 >= x2 or y1 >= y2 else [x1, y1, x2, y2]


def paint(image, overlays: list[dict]) -> None:
    """Mirror the band beyond each rectangle into it, logo first then captions downward."""
    for overlay in overlays:
        rect, source = overlay["rect_xyxy"], donor_rect(overlay["rect_xyxy"], overlay["fill_from"])
        if not (
            0 <= rect[0] < rect[2] <= image.shape[1] and 0 <= rect[1] < rect[3] <= image.shape[0]
        ):
            raise ValueError(f"overlay rectangle outside the frame: {overlay['name']} {rect}")
        if not (
            0 <= source[0] < source[2] <= image.shape[1]
            and 0 <= source[1] < source[3] <= image.shape[0]
        ):
            raise ValueError(f"fill band outside the frame: {overlay['name']} {source}")
        image[rect[1] : rect[3], rect[0] : rect[2]] = image[
            source[1] : source[3], source[0] : source[2]
        ][::-1]


def check_overlays(entry: dict) -> None:
    """Reject a frame whose paint would touch a label or copy a later rectangle."""
    boxes = entry["boxes_xyxy"]
    overlays = entry["overlays"]
    for position, overlay in enumerate(overlays):
        source = donor_rect(overlay["rect_xyxy"], overlay["fill_from"])
        for box in boxes:
            if intersection(box, overlay["rect_xyxy"]):
                raise ValueError(
                    f"overlay {overlay['name']} covers a labelled box of {entry['asset_id']}"
                )
            if intersection(box, source):
                raise ValueError(
                    f"fill band for {overlay['name']} reads a labelled box of {entry['asset_id']}"
                )
        for later in overlays[position + 1 :]:
            if intersection(later["rect_xyxy"], source):
                raise ValueError(
                    f"fill band for {overlay['name']} reads the later overlay {later['name']}"
                )


def overlay_rule() -> dict:
    rule = read_json(OVERLAY_REVIEW)
    recorded = {(row["asset_id"], row["source_frame"]): row for row in rule["frames"]}
    excluded = {(row["asset_id"], row["source_frame"]): row for row in rule["excluded_frames"]}
    if set(recorded) & set(excluded):
        raise ValueError("a frame is both masked and excluded")
    if len(recorded) != EXPECTED_FRAMES or len(recorded) + len(excluded) != EXPECTED_REVIEWED:
        raise ValueError("overlay review does not describe the 38-frame review cohort")
    for entry in rule["frames"]:
        check_overlays(entry)
    counters = rule["metrics"]
    if (
        counters["masked_frames"] != len(recorded)
        or counters["excluded_frames"] != len(excluded)
        or counters["boxes_moved"] != 0
        or counters["boxes_intersecting_painted_rectangles"] != 0
    ):
        raise ValueError("overlay review metrics disagree with its own frames")
    return rule


def masked_frames(corpus: Path, rule: dict) -> list[dict]:
    """Decode every admitted frame, verify it, paint its overlays and re-verify the result."""
    recorded = {(row["asset_id"], row["source_frame"]): row for row in rule["frames"]}
    excluded = {(row["asset_id"], row["source_frame"]): row for row in rule["excluded_frames"]}
    sources, _ = load_manifest(corpus)
    by_source = {item.source_id: item for item in sources}
    reviewed = [
        {**row, "source": by_source[row["asset"].source_id]} for row in admitted_frames(corpus)
    ]
    if len(reviewed) != EXPECTED_REVIEWED:
        raise ValueError("expected the review's 38 admitted hard-clip frames")
    if {(row["asset_id"], row["source_frame"]) for row in reviewed} != set(recorded) | set(
        excluded
    ):
        raise ValueError("the overlay rule does not cover the review's admitted frames")
    frames = []
    for row in reviewed:
        key = (row["asset_id"], row["source_frame"])
        if key in excluded:
            if row["boxes_xyxy"] != excluded[key]["boxes_xyxy"]:
                raise ValueError(f"excluded frame changed its box: {key}")
            continue
        entry = recorded[key]
        if entry["boxes_xyxy"] != row["boxes_xyxy"]:
            raise ValueError(f"overlay review moved a box: {key}")
        path = dataset_path(corpus, row["asset"].relative_path)
        pixels = dict(decode_frames(path, {row["source_frame"]}))[row["source_frame"]].copy()
        if sha256(pixels.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"reviewed frame differs from the frozen source for {key}")
        paint(pixels, entry["overlays"])
        masked = sha256(pixels.tobytes()).hexdigest()
        if masked != entry["masked_sha256"]:
            raise ValueError(f"painted frame differs from the recorded overlay rule for {key}")
        frames.append(
            {
                **row,
                "sha256": masked,
                "source_sha256": row["sha256"],
                "phash": f"{image_perceptual_hash(pixels):016x}",
                "overlays": entry["overlays"],
            }
        )
    if len(frames) != EXPECTED_FRAMES:
        raise ValueError("expected the 37 overlay-free hard-clip frames")
    return frames


def rights_check(frames: list[dict]) -> dict:
    """Record the provenance the review's admission rule already enforces."""
    groups = sorted({row["asset"].recording_group_id for row in frames})
    return {
        "recording_groups": groups,
        "frames": len(frames),
        "training_permitted_frames": sum(
            "training" in row["source"].permitted_uses for row in frames
        ),
        "license_verified_frames": sum(
            row["asset"].license_status == "verified" and row["source"].status == "verified"
            for row in frames
        ),
        "frames_in_field_v1_split": sum(row["asset"].split is not None for row in frames),
    }


def export_supplement(
    prepared: Path, target: Path, frames: list[dict], original: dict, corpus: Path
) -> dict[str, dict[str, str]]:
    for split in PROJECTION_SPLITS:
        for kind in ("images", "labels"):
            shutil.copytree(prepared / kind / split, target / kind / split)
    for row in frames:
        name = f"{row['asset_id']}-{row['source_frame']:08d}"
        path = dataset_path(corpus, row["asset"].relative_path)
        pixels = dict(decode_frames(path, {row["source_frame"]}))[row["source_frame"]].copy()
        if sha256(pixels.tobytes()).hexdigest() != row["source_sha256"]:
            raise ValueError(f"reviewed frame changed before export: {name}")
        paint(pixels, row["overlays"])
        if sha256(pixels.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"painted frame is not reproducible at export: {name}")
        target_image = target / "images/train" / f"{name}.jpg"
        target_label = target / "labels/train" / f"{name}.txt"
        if target_image.exists() or not cv2.imwrite(str(target_image), pixels):
            raise ValueError(f"cannot export overlay-free frame {name}")
        atomic_text(
            target_label,
            "".join(
                yolo_label(tuple(box), row["width"], row["height"]) + "\n"
                for box in row["boxes_xyxy"]
            ),
        )
    augmented = inventory(target, "train")
    if (
        len(augmented) != len(original["train"]) + len(frames)
        or any(augmented.get(name) != item for name, item in original["train"].items())
        or inventory(target, "val") != original["val"]
        or (target / "images/test").exists()
        or (target / "labels/test").exists()
    ):
        raise ValueError("the supplement changed video training, development or test exports")
    return augmented


def prepare(dataset: Path, corpus: Path, output: Path) -> dict:
    benchmark, prepared = frozen_field(dataset)
    frozen = read_json(REVIEW / "verification/split.json")
    rule = overlay_rule()
    frames = masked_frames(corpus, rule)
    duplicates = duplicate_check(dataset, frames, frozen["assets"])
    original = {split: inventory(prepared, split) for split in SPLITS}
    if {split: len(items) for split, items in original.items()} != EXPECTED_VIDEO_EXPORTS:
        raise ValueError("expected the T-012 field-v1 export membership")
    _, split_assets = load_manifest(dataset)
    groups = {row["asset"].recording_group_id for row in frames}
    if any(
        asset.split is not None and asset.recording_group_id in groups for asset in split_assets
    ):
        raise ValueError("a hard-clip recording group belongs to the field-v1 split")
    output.mkdir(parents=True, exist_ok=True)
    target = output / "supplemented"
    if target.exists():
        raise FileExistsError(f"prepared training images already exist at {target}")
    with TemporaryDirectory(dir=output, prefix=".supplemented-") as staged:
        augmented = export_supplement(prepared, Path(staged), frames, original, corpus)
        Path(staged).rename(target)
    epochs = {"video-only": 30, "video-plus-hard-clips": 15}
    minibatches = {
        "video-only": len(original["train"]) // RF_TRAINING["batch_size"],
        "video-plus-hard-clips": len(augmented) // RF_TRAINING["batch_size"],
    }
    if any(minibatches[arm] * epochs[arm] != MATCHED_UPDATES for arm in ARMS):
        raise ValueError("arms do not share the matched optimizer-update budget")
    areas = [
        sum((box[2] - box[0]) * (box[3] - box[1]) for box in row["boxes_xyxy"])
        / (row["width"] * row["height"])
        for row in frames
    ]
    masked_area = [
        sum(
            (overlay["rect_xyxy"][2] - overlay["rect_xyxy"][0])
            * (overlay["rect_xyxy"][3] - overlay["rect_xyxy"][1])
            for overlay in row["overlays"]
        )
        / (row["width"] * row["height"])
        for row in frames
    ]
    manifest = {
        "schema_version": 1,
        "version": VERSION,
        "field_benchmark_fingerprint": benchmark["fingerprint"],
        "field_split_fingerprint": frozen["fingerprint"],
        "field_prepared_fingerprint": prepared.name,
        "video_assets": frozen["assets"],
        "video_exports": original,
        "training_arms": {"video-only": original["train"], "video-plus-hard-clips": augmented},
        "training_fingerprints": {
            "video-only": fingerprint([prepared.name, original["train"]]),
            "video-plus-hard-clips": fingerprint([prepared.name, augmented]),
        },
        "review_evidence_sha256": checksum(OVERLAY_REVIEW),
        "reviewed_sample_metrics": rule["metrics"],
        "selection_rule": (
            "Repeat the T-017 admitted frames with the broadcast logo and caption rectangles "
            "painted out. 37 of the 38 reviewed frames are usable: the one Flapjack frame whose "
            "URL caption is drawn across its own label box is excluded rather than repaired, and "
            "the remaining 37 still fill the matched 270 optimizer updates against the 37-frame "
            "video-only arm (74 prepared images, 18 minibatches per epoch, 15 epochs)."
        ),
        "mask_rule": {
            "version": VERSION,
            "rule": rule["method"]["rule"],
            "clip_rules": rule["clip_rules"],
            "masked_frames": len(frames),
            "excluded_frames": rule["excluded_frames"],
            "masked_area_fraction": {
                "min": min(masked_area),
                "median": median(masked_area),
                "max": max(masked_area),
            },
        },
        "rights_check": rights_check(frames),
        "epochs": epochs,
        "minibatches_per_epoch": minibatches,
        "matched_optimizer_updates": MATCHED_UPDATES,
        "hard_clip_box_area_fraction": {
            "min": min(areas),
            "median": median(areas),
            "max": max(areas),
            "below_small_threshold": sum(value <= 0.01 for value in areas),
        },
        "hard_clip_frames": [
            {
                key: value
                for key, value in row.items()
                if key
                in {
                    "asset_id",
                    "recording_group_id",
                    "source_frame",
                    "timestamp_s",
                    "source_sha256",
                    "sha256",
                    "phash",
                    "width",
                    "height",
                    "boxes_xyxy",
                    "overlays",
                    "note",
                }
            }
            for row in frames
        ],
        "duplicate_check": duplicates,
    }
    write_json(output / "cohort.json", manifest)
    return manifest


def report(dataset: Path, output: Path) -> None:
    import torch

    benchmark, prepared = frozen_field(dataset)
    cohort = read_json(output / "cohort.json")
    cohort_hash = checksum(output / "cohort.json")
    if cohort["version"] != VERSION or cohort["review_evidence_sha256"] != checksum(OVERLAY_REVIEW):
        raise ValueError("the cohort was built from a different overlay review")
    if {split: inventory(prepared, split) for split in SPLITS} != cohort["video_exports"]:
        raise ValueError("a frozen video export changed")
    supplemented = output / "supplemented"
    if (
        inventory(supplemented, "train") != cohort["training_arms"]["video-plus-hard-clips"]
        or inventory(supplemented, "val") != cohort["video_exports"]["val"]
    ):
        raise ValueError("supplemented export changed after training")
    scores, training, trainer_configs = {}, {}, {}
    for arm in MATCHED_ARMS:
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
    control, treatment = (scores[arm] for arm in MATCHED_ARMS)
    differing = {
        key: (trainer_configs[ARMS[0]][key], trainer_configs[ARMS[1]][key])
        for key in trainer_configs[ARMS[0]]
        if trainer_configs[ARMS[0]][key] != trainer_configs[ARMS[1]][key]
    }
    if set(differing) != {"epochs", "patience"}:
        raise ValueError(f"resolved RF-DETR training options differ unexpectedly: {differing}")
    if training[ARMS[1]]["cohort_sha256"] != cohort_hash:
        raise ValueError("hard-clip cohort changed after training")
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
    replays = {}
    for arm in MATCHED_ARMS:
        path = output / f"replay-{arm}.json"
        if not path.is_file():
            raise ValueError(f"missing ByteTrack replay for {arm}")
        entry = read_json(path)
        if entry["checkpoint_sha256"] != training[arm]["best_checkpoint_sha256"]:
            raise ValueError(f"replay for {arm} used a different checkpoint")
        replays[arm] = entry
    t017 = read_json(T017_REPORT)
    t017_cohort = read_json(T017_COHORT)
    validator_keys = ("completed_epochs", "best_epoch", "best_coco_ap50", "best_coco_ap50_95")
    control_validator = {key: training[ARMS[0]][key] for key in validator_keys}
    t017_control_validator = {key: t017["training"][ARMS[0]][key] for key in validator_keys}
    if not (
        control_validator == t017_control_validator
        and control["quality"] == t017["development"][ARMS[0]]["quality"]
        and control["per_clip"] == t017["development"][ARMS[0]]["per_clip"]
    ):
        raise ValueError("the control arm no longer reproduces the T-017 video-only run")
    ema_updates = torch.load(
        output / ARMS[0] / "training/weights/best.pt", map_location="cpu", weights_only=False
    )["ema_updates"]
    if ema_updates != cohort["matched_optimizer_updates"]:
        raise ValueError("the saved control checkpoint did not spend the matched update budget")
    write_json(
        output / "report.json",
        {
            "schema_version": 1,
            "field_benchmark_fingerprint": benchmark["fingerprint"],
            "field_split_fingerprint": benchmark["split_fingerprint"],
            "reviewed_video_rows_fingerprint": control["reviewed_rows_fingerprint"],
            "cohort_sha256": cohort_hash,
            "hard_clip_frame_count": len(cohort["hard_clip_frames"]),
            "hard_clip_source_counts": dict(
                Counter(row["recording_group_id"] for row in cohort["hard_clip_frames"])
            ),
            "hard_clip_box_area_fraction": cohort["hard_clip_box_area_fraction"],
            "overlay_rule": {
                **cohort["mask_rule"],
                "review_evidence_sha256": checksum(OVERLAY_REVIEW),
                "t017_review_evidence_sha256": t017_cohort["review_evidence_sha256"],
                "t017_hard_clip_frame_count": t017["hard_clip_frame_count"],
            },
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
                for arm in MATCHED_ARMS
            },
            "delta_with_hard_clips": score_delta(control["quality"], treatment["quality"]),
            "per_clip_delta_with_hard_clips": {
                name: score_delta(control["per_clip"][name], treatment["per_clip"][name])
                for name in control["per_clip"]
            },
            "tracking_replay": {
                arm: {
                    "camera_policy": replays[arm]["camera_policy"],
                    "clips": replays[arm]["clips"],
                    "all_clips": replays[arm]["all_clips"],
                }
                for arm in MATCHED_ARMS
            },
            "video_only_vs_t017": {
                "same_validator_metrics": control_validator == t017_control_validator,
                "same_quality": control["quality"] == t017["development"][ARMS[0]]["quality"],
                "same_per_clip": control["per_clip"] == t017["development"][ARMS[0]]["per_clip"],
                "same_training_fingerprint": cohort["training_fingerprints"][ARMS[0]]
                == t017_cohort["training_fingerprints"][ARMS[0]],
                "same_reviewed_rows": control["reviewed_rows_fingerprint"]
                == t017["reviewed_video_rows_fingerprint"],
                "t017_checkpoint_file_sha256": t017["training"][ARMS[0]]["best_checkpoint_sha256"],
                "t018_checkpoint_file_sha256": training[ARMS[0]]["best_checkpoint_sha256"],
                "checkpoint_file_identical": training[ARMS[0]]["best_checkpoint_sha256"]
                == t017["training"][ARMS[0]]["best_checkpoint_sha256"],
                "checkpoint_updates_recorded_in_payload": ema_updates,
                "checkpoint_hash_note": (
                    "The saved payload embeds the run's absolute dataset.yaml and project paths, "
                    "so its file SHA-256 changes with the output directory even when the weights "
                    "are identical. Identical validator metrics, dense development scores and "
                    "per-clip scores reproduce the T-017 control from the weights."
                ),
            },
            "treatment_vs_t017": {
                "t017_frame_count": t017["hard_clip_frame_count"],
                "t018_frame_count": len(cohort["hard_clip_frames"]),
                "t017_delta_with_hard_clips": t017["delta_with_hard_clips"],
                "t018_delta_with_hard_clips": score_delta(control["quality"], treatment["quality"]),
                "t017_tracking_all_clips": t017["tracking_replay"][ARMS[1]]["all_clips"],
                "t018_tracking_all_clips": replays[ARMS[1]]["all_clips"],
            },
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
    replay_cmd = commands.add_parser("replay")
    replay_cmd.add_argument("--arm", choices=ARMS, required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        prepare(args.dataset, args.corpus, args.output)
        print(args.output / "cohort.json")
    elif args.command == "run":
        run_arm(args.dataset, args.checkpoint, args.output, args.arm)
    elif args.command == "replay":
        replay(args.dataset, args.output, args.arm)
        print(args.output / f"replay-{args.arm}.json")
    else:
        report(args.dataset, args.output)
        print(args.output / "report.json")


if __name__ == "__main__":
    main()
