"""Measure the effect of T-007's reviewed underwater stills on field-v1 video detection."""

import argparse
import shutil
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import cv2
import yaml
from compare_detectors import REVIEW, RF_TRAINING, fit_rf, frozen_field, score, train_rf

from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.convert import yolo_label
from octopus.datasets.manifest import load_manifest
from octopus.datasets.validate import split_snapshot
from octopus.io import atomic_text, checksum, dataset_path, fingerprint, read_json, write_json
from octopus.video.decode import Decoder

REVIEWED_STILLS = REVIEW.parent / "evidence/inat-stills-report.json"
ARMS = ("video-only", "video-plus-stills")
SPLITS = ("train", "val", "test")
NEAR_DUPLICATE_BITS = 5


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


def admitted_stills(corpus: Path) -> list[tuple[Path, dict]]:
    sources, assets = load_manifest(corpus)
    by_id = {asset.asset_id: asset for asset in assets}
    by_source = {item.source_id: item for item in sources}
    credits = {
        row["asset_id"]: row
        for row in read_json(corpus / "manifests/attribution.json")["attribution"]
    }
    review = read_json(REVIEWED_STILLS)
    accepted = []
    for judgment in review["judgments"]:
        if not judgment["training_candidate"]:
            continue
        name = judgment["asset_id"]
        asset = by_id[name]
        source = by_source[asset.source_id]
        registration = next((record for record in source.assets if record.asset_id == name), None)
        credit = credits[name]
        if (
            not asset.source_id.startswith("inat-octopoda-")
            or asset.media_type != "image"
            or asset.video_id is not None
            or asset.split not in {None, "train"}
            or asset.license_status != "verified"
            or source.status != "verified"
            or "training" not in source.permitted_uses
            or not source.license
            or not source.version
            or not credit["photographer"]
            or credit["source_id"] != source.source_id
            or credit["license"] != source.license
        ):
            raise ValueError(f"unverified training permission or still provenance for {name}")
        path = dataset_path(corpus, asset.relative_path)
        if (
            registration is None
            or path.stat().st_size != asset.size_bytes
            or {judgment["sha256"], asset.sha256, registration.sha256} != {checksum(path)}
            or registration.media_type != "image"
            or registration.size_bytes != asset.size_bytes
            or judgment["recording_group_id"] != asset.recording_group_id
            or registration.recording_group_id != asset.recording_group_id
            or (asset.width, asset.height) != (judgment["width"], judgment["height"])
            or judgment["outcome"] != "boxed"
            or not judgment["boxes_xyxy"]
        ):
            raise ValueError(
                f"still differs from the frozen source registration or review for {name}"
            )
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (asset.height, asset.width):
            raise ValueError(f"reviewed dimensions disagree with the decoded still for {name}")
        digest = sha256(image.tobytes()).hexdigest()
        phash = f"{image_perceptual_hash(image):016x}"
        if phash != asset.perceptual_hash:
            raise ValueError(f"manifest perceptual hash differs from decoded still for {name}")
        accepted.append(
            (
                path,
                {
                    **credit,
                    "split": "train",
                    "source_version": source.version,
                    "permitted_uses": source.permitted_uses,
                    "recording_group_id": asset.recording_group_id,
                    "media_sha256": asset.sha256,
                    "decoded_sha256": digest,
                    "perceptual_hash": phash,
                    "width": asset.width,
                    "height": asset.height,
                    "boxes_xyxy": judgment["boxes_xyxy"],
                },
            )
        )
    if len(accepted) != review["metrics"]["training_candidates"]:
        raise ValueError("still count differs from the frozen review")
    for key in ("asset_id", "recording_group_id", "media_sha256", "decoded_sha256"):
        if len({row[key] for _, row in accepted}) != len(accepted):
            raise ValueError(f"duplicate still {key}")
    return accepted


def duplicate_check(dataset: Path, stills: list[dict], frozen_split: dict) -> dict:
    _, videos = load_manifest(dataset)
    if split_snapshot(videos) != frozen_split or any(
        video.media_type != "video" for video in videos
    ):
        raise ValueError("video membership differs from the frozen field-v1 split")
    still_groups = {row["recording_group_id"] for row in stills}
    still_hashes = {row["media_sha256"] for row in stills}
    decoded_hashes = {row["decoded_sha256"] for row in stills}
    perceptual = {row["asset_id"]: int(row["perceptual_hash"], 16) for row in stills}
    closest = 64
    for (name, value), (other, candidate) in combinations(perceptual.items(), 2):
        if (candidate ^ value).bit_count() <= NEAR_DUPLICATE_BITS:
            raise ValueError(f"perceptually similar training stills {name} and {other}")
    frame_counts = Counter()
    for video in videos:
        path = dataset_path(dataset, video.relative_path)
        if (
            video.recording_group_id in still_groups
            or video.sha256 in still_hashes
            or checksum(path) != video.sha256
        ):
            raise ValueError(f"video overlaps stills or changed since freezing: {video.asset_id}")
        for frame in Decoder(path):
            if sha256(frame.image.tobytes()).hexdigest() in decoded_hashes:
                raise ValueError(f"still duplicates a frame of {video.asset_id}")
            phash = image_perceptual_hash(frame.image)
            distance = min((value ^ phash).bit_count() for value in perceptual.values())
            closest = min(closest, distance)
            if distance <= NEAR_DUPLICATE_BITS:
                raise ValueError(f"perceptual overlap in {video.asset_id} at frame {frame.index}")
            frame_counts[video.split] += 1
    return {
        "video_frames_checked": dict(frame_counts),
        "including_video_test_integrity_only": True,
        "minimum_still_video_perceptual_distance": closest,
        "perceptual_rejection_distance": NEAR_DUPLICATE_BITS,
        "recording_group_overlaps": 0,
        "exact_duplicates": 0,
        "near_duplicates_at_threshold": 0,
    }


def export_supplement(
    prepared: Path, target: Path, stills: list[tuple[Path, dict]], original: dict
) -> dict[str, dict[str, str]]:
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            shutil.copytree(prepared / kind / split, target / kind / split)
    for path, row in stills:
        name = f"{row['asset_id']}-00000000"
        image = cv2.imread(str(path))
        target_image = target / "images/train" / f"{name}.jpg"
        target_label = target / "labels/train" / f"{name}.txt"
        if image is None or sha256(image.tobytes()).hexdigest() != row["decoded_sha256"]:
            raise ValueError(f"reviewed still changed before export: {name}")
        if target_image.exists() or not cv2.imwrite(str(target_image), image):
            raise ValueError(f"cannot export reviewed still {name}")
        atomic_text(
            target_label,
            "".join(
                yolo_label(tuple(box), row["width"], row["height"]) + "\n"
                for box in row["boxes_xyxy"]
            ),
        )

    augmented = inventory(target, "train")
    if (
        len(augmented) != len(original["train"]) + len(stills)
        or any(augmented.get(name) != item for name, item in original["train"].items())
        or inventory(target, "val") != original["val"]
    ):
        raise ValueError("supplement changed video training or development exports")
    return augmented


def prepare(dataset: Path, corpus: Path, output: Path) -> dict:
    benchmark, prepared = frozen_field(dataset)
    frozen = read_json(REVIEW / "verification/split.json")
    stills = admitted_stills(corpus)
    duplicates = duplicate_check(dataset, [row for _, row in stills], frozen["assets"])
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
        augmented = export_supplement(prepared, Path(staged), stills, original)
        Path(staged).rename(target)
    manifest = {
        "schema_version": 1,
        "version": "field-v1-t014-stills-v1",
        "field_benchmark_fingerprint": benchmark["fingerprint"],
        "field_split_fingerprint": frozen["fingerprint"],
        "field_prepared_fingerprint": prepared.name,
        "video_assets": frozen["assets"],
        "video_exports": original,
        "training_arms": {"video-only": original["train"], "video-plus-stills": augmented},
        "training_fingerprints": {
            "video-only": fingerprint([prepared.name, original["train"]]),
            "video-plus-stills": fingerprint([prepared.name, augmented]),
        },
        "selection_rule": "Use every T-007 underwater boxed candidate with verified training permission. No expansion.",
        "review_evidence_sha256": checksum(REVIEWED_STILLS),
        "reviewed_sample_metrics": read_json(REVIEWED_STILLS)["metrics"],
        "stills": [row for _, row in stills],
        "duplicate_check": duplicates,
    }
    write_json(output / "cohort.json", manifest)
    return manifest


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
    if arm == "video-only":
        train_rf(dataset, checkpoint, run)
    else:
        if (target / "images/test").exists() or (target / "labels/test").exists():
            raise ValueError("the supplemental projection must contain only train and val")
        result = fit_rf(target, checkpoint, run)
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
    score(dataset, "rf-detr-nano", run / "training/weights/best.pt", run / "development")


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


def t012_scores() -> dict:
    return read_json(REVIEW / "verification/detector-comparison.json")["runs"]["rf-detr-field"][
        "dense_development"
    ]


def replay_reference(dataset: Path, checkpoint: Path, output: Path) -> None:
    if checksum(checkpoint) != t012_scores()["checkpoint_sha256"]:
        raise ValueError("expected the archived T-012 RF-DETR Nano checkpoint")
    score(dataset, "rf-detr-nano", checkpoint, output / "t012-reference")


def report(dataset: Path, output: Path) -> None:
    benchmark, prepared = frozen_field(dataset)
    cohort = read_json(output / "cohort.json")
    cohort_hash = checksum(output / "cohort.json")
    if {split: inventory(prepared, split) for split in SPLITS} != cohort["video_exports"]:
        raise ValueError("a frozen video export changed")
    supplemented = output / "supplemented"
    if (
        inventory(supplemented, "train") != cohort["training_arms"]["video-plus-stills"]
        or inventory(supplemented, "val") != cohort["video_exports"]["val"]
    ):
        raise ValueError("supplemented export changed after training")
    scores, training, trainer_configs = {}, {}, {}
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
            or selection["requested_training"] != RF_TRAINING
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
        }
    if trainer_configs[ARMS[0]] != trainer_configs[ARMS[1]]:
        raise ValueError("resolved RF-DETR training options differ between arms")
    if training[ARMS[1]]["cohort_sha256"] != cohort_hash:
        raise ValueError("stills cohort changed after training")
    control, treatment = (scores[arm] for arm in ARMS)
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
    historical = t012_scores()
    reference_replay_path = output / "t012-reference/scores.json"
    reference_replay = read_json(reference_replay_path) if reference_replay_path.is_file() else None
    if reference_replay is not None and any(
        reference_replay[key] != historical[key]
        for key in (
            "checkpoint_sha256",
            "reviewed_rows_fingerprint",
            "quality",
            "per_clip",
            "observations_sha256",
        )
    ):
        raise ValueError("the archived T-012 checkpoint did not reproduce its recorded scores")
    area_fractions = [
        (x2 - x1) * (y2 - y1) / (row["width"] * row["height"])
        for row in cohort["stills"]
        for x1, y1, x2, y2 in row["boxes_xyxy"]
    ]
    write_json(
        output / "report.json",
        {
            "schema_version": 1,
            "field_benchmark_fingerprint": benchmark["fingerprint"],
            "field_split_fingerprint": benchmark["split_fingerprint"],
            "reviewed_video_rows_fingerprint": control["reviewed_rows_fingerprint"],
            "cohort_sha256": cohort_hash,
            "still_count": len(cohort["stills"]),
            "added_box_count": len(area_fractions),
            "still_box_area_fraction": {
                "minimum": min(area_fractions),
                "median": median(area_fractions),
                "maximum": max(area_fractions),
            },
            "still_licenses": dict(Counter(row["license"] for row in cohort["stills"])),
            "training": training,
            "resolved_backend": trainer_configs[ARMS[0]],
            "inference": control["inference"],
            "dependency_versions": control["benchmark"]["dependency_versions"],
            "development": {
                arm: {
                    key: scores[arm][key] for key in ("quality", "per_clip", "observations_sha256")
                }
                for arm in ARMS
            },
            "delta_with_stills": score_delta(control["quality"], treatment["quality"]),
            "per_clip_delta_with_stills": {
                name: score_delta(control["per_clip"][name], treatment["per_clip"][name])
                for name in control["per_clip"]
            },
            "video_only_vs_t012": {
                "historical_checkpoint_sha256": historical["checkpoint_sha256"],
                "archived_checkpoint_scores_reproduced": reference_replay is not None,
                "same_reviewed_rows": control["reviewed_rows_fingerprint"]
                == historical["reviewed_rows_fingerprint"],
                "same_quality": control["quality"] == historical["quality"],
                "quality_delta": score_delta(historical["quality"], control["quality"]),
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
    reference = commands.add_parser("replay-reference")
    reference.add_argument("--checkpoint", type=Path, required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        prepare(args.dataset, args.corpus, args.output)
        print(args.output / "cohort.json")
    elif args.command == "run":
        run_arm(args.dataset, args.checkpoint, args.output, args.arm)
    elif args.command == "replay-reference":
        replay_reference(args.dataset, args.checkpoint, args.output)
    else:
        report(args.dataset, args.output)
        print(args.output / "report.json")


if __name__ == "__main__":
    main()
