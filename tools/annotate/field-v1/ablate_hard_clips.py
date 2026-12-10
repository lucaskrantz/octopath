"""Measure whether reviewed hard clips improve field-v1 video detection and tracking."""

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

from octopus.config import PipelineConfig, load_config
from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.convert import yolo_label
from octopus.datasets.manifest import load_manifest
from octopus.datasets.split import prepared_path
from octopus.datasets.validate import split_snapshot
from octopus.io import atomic_text, checksum, dataset_path, fingerprint, read_json, write_json
from octopus.video.decode import Decoder

HARD_CLIPS = REVIEW.parent / "evidence/hard-clips-report.json"
ARMS = ("video-only", "video-plus-hard-clips")
SECONDARY_ARM = "video-plus-hard-clips-equal-epochs"
SPLITS = ("train", "val", "test")
PROJECTION_SPLITS = ("train", "val")
NEAR_DUPLICATE_BITS = 5
MATCHED_UPDATES = 270
ARM_EPOCHS = {"video-only": 30, "video-plus-hard-clips": 15, SECONDARY_ARM: 30}
MATCHED_ARMS = ("video-only", "video-plus-hard-clips")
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


def admitted_frames(corpus: Path) -> list[dict]:
    sources, assets = load_manifest(corpus)
    by_id = {asset.asset_id: asset for asset in assets}
    by_source = {item.source_id: item for item in sources}
    review = read_json(HARD_CLIPS)
    accepted, seen = [], []
    for judgment in review["judgments"]:
        if not judgment["admitted"]:
            continue
        asset_id = judgment["asset_id"]
        if judgment["outcome"] != "boxed" or not judgment["boxes_xyxy"]:
            raise ValueError(f"admitted frame without boxes for {asset_id}")
        asset = by_id[asset_id]
        source = by_source[asset.source_id]
        if (
            asset.media_type != "video"
            or asset.split is not None
            or asset.license_status != "verified"
            or source.status != "verified"
            or "training" not in source.permitted_uses
            or not source.license
            or not source.version
            or judgment["recording_group_id"] != asset.recording_group_id
            or (judgment["width"], judgment["height"]) != (asset.width, asset.height)
        ):
            raise ValueError(f"unverified training permission or clip provenance for {asset_id}")
        accepted.append({**judgment, "asset": asset})
        seen.append((asset_id, judgment["source_frame"]))
    if len(accepted) != review["metrics"]["admitted_frames"]:
        raise ValueError("admitted frame count differs from the frozen review")
    if len(set(seen)) != len(seen):
        raise ValueError("duplicate sampled frame in the review")
    return accepted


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
            # Consecutive frames of one continuous clip show the same animal.
            closest_within = min(closest_within, distance)
            continue
        closest = min(closest, distance)
        if distance <= NEAR_DUPLICATE_BITS:
            raise ValueError(f"perceptually similar training frames {name} and {other}")
    strides = {}
    for asset_id in sorted({name[0] for name in perceptual}):
        indices = sorted(name[1] for name in perceptual if name[0] == asset_id)
        strides[asset_id] = min(
            (b - a for a, b in zip(indices, indices[1:])), default=None
        )
    frame_counts = Counter()
    for video in videos:
        path = dataset_path(dataset, video.relative_path)
        if (
            video.recording_group_id in groups
            or video.sha256 in media_hashes
            or checksum(path) != video.sha256
        ):
            raise ValueError(f"video overlaps the hard clips or changed: {video.asset_id}")
        for frame in Decoder(path):
            if sha256(frame.image.tobytes()).hexdigest() in decoded_hashes:
                raise ValueError(f"a hard-clip frame duplicates a frame of {video.asset_id}")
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
    prepared: Path, target: Path, frames: list[dict], original: dict, corpus: Path
) -> dict[str, dict[str, str]]:
    for split in PROJECTION_SPLITS:
        for kind in ("images", "labels"):
            shutil.copytree(prepared / kind / split, target / kind / split)
    for row in frames:
        name = f"{row['asset_id']}-{row['source_frame']:08d}"
        path = dataset_path(corpus, row["asset"].relative_path)
        pixels = dict(decode_frames(path, {row["source_frame"]}))[row["source_frame"]]
        target_image = target / "images/train" / f"{name}.jpg"
        target_label = target / "labels/train" / f"{name}.txt"
        if sha256(pixels.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"reviewed frame changed before export: {name}")
        if target_image.exists() or not cv2.imwrite(str(target_image), pixels):
            raise ValueError(f"cannot export reviewed frame {name}")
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
    ):
        raise ValueError("supplement changed video training or development exports")
    return augmented


def prepare(dataset: Path, corpus: Path, output: Path) -> dict:
    benchmark, prepared = frozen_field(dataset)
    frozen = read_json(REVIEW / "verification/split.json")
    frames = []
    for row in admitted_frames(corpus):
        path = dataset_path(corpus, row["asset"].relative_path)
        pixels = dict(decode_frames(path, {row["source_frame"]}))[row["source_frame"]]
        if sha256(pixels.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"reviewed frame differs from the frozen source for {row['asset_id']}")
        for x1, y1, x2, y2 in row["boxes_xyxy"]:
            if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                raise ValueError(f"box outside the frame for {row['asset_id']}")
        frames.append({**row, "phash": f"{image_perceptual_hash(pixels):016x}"})
    duplicates = duplicate_check(dataset, frames, frozen["assets"])
    if len(frames) != 38:
        raise ValueError("expected the 38 admitted hard-clip frames")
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
        augmented = export_supplement(prepared, Path(staged), frames, original, corpus)
        Path(staged).rename(target)
    epochs = {arm: ARM_EPOCHS[arm] for arm in ARMS}
    minibatches = {
        "video-only": len(original["train"]) // RF_TRAINING["batch_size"],
        "video-plus-hard-clips": len(augmented) // RF_TRAINING["batch_size"],
    }
    if any(minibatches[arm] * epochs[arm] != MATCHED_UPDATES for arm in ARMS):
        raise ValueError("arms do not share the matched optimizer-update budget")
    manifest = {
        "schema_version": 1,
        "version": "field-v1-t017-hard-clips-v1",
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
        "review_evidence_sha256": checksum(HARD_CLIPS),
        "reviewed_sample_metrics": read_json(HARD_CLIPS)["metrics"],
        "selection_rule": (
            "Admit the review's admitted frames: 38 reviewed hard-clip frames from three "
            "training-permitted recording groups, the largest count that keeps 270 matched "
            "optimizer updates against the 37-frame video-only arm."
        ),
        "epochs": epochs,
        "minibatches_per_epoch": minibatches,
        "matched_optimizer_updates": MATCHED_UPDATES,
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
                    "sha256",
                    "phash",
                    "width",
                    "height",
                    "boxes_xyxy",
                    "note",
                }
            }
            for row in frames
        ],
        "duplicate_check": duplicates,
    }
    write_json(output / "cohort.json", manifest)
    return manifest


def run_arm(dataset: Path, checkpoint: Path, output: Path, arm: str) -> None:
    run = output / arm
    benchmark, prepared = frozen_field(dataset)
    manifest = read_json(output / "cohort.json")
    target = prepared if arm == "video-only" else output / "supplemented"
    supplement = "video-plus-hard-clips"
    training_arm = arm if arm in MATCHED_ARMS else supplement
    if (
        manifest["field_benchmark_fingerprint"] != benchmark["fingerprint"]
        or prepared.name != manifest["field_prepared_fingerprint"]
        or inventory(target, "train") != manifest["training_arms"][training_arm]
        or inventory(target, "val") != manifest["video_exports"]["val"]
    ):
        raise ValueError(f"{arm} training or development export differs from the audited cohort")
    epochs = ARM_EPOCHS[arm]
    if arm in MATCHED_ARMS and manifest["epochs"][arm] != epochs:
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
                "training_fingerprint": manifest["training_fingerprints"][training_arm],
                "cohort_sha256": checksum(output / "cohort.json"),
            },
        )
    score(dataset, DETECTOR_KIND, run / "training/weights/best.pt", run / "development")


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


def replay(dataset: Path, output: Path, arm: str, weights: str = "best") -> dict:
    """Replay ByteTrack with the audited per-clip camera policy over the development split."""
    from track_audit import TrackingScore, score_clip

    from compare_detectors import RFDETRDetector

    resolved = yaml.safe_load((output / arm / "training/train_config.yaml").read_text())
    checkpoint = output / arm / f"training/weights/{weights}.pt"

    class ForecastReplay(TrackingScore):
        def __init__(self) -> None:
            super().__init__()
            self.suppression: Counter = Counter()

        def add(self, record, truth, ignored) -> None:
            super().add(record, truth, ignored)
            self.suppression.update(
                track.forecast_status for track in record.tracks if track.forecast is None
            )

    _, assets = load_manifest(dataset)
    development = [asset for asset in assets if asset.split == "val"]
    evidence = read_json(REVIEW / "tracking-audit-points.json")
    audited = read_json(REVIEW / "verification/tracking-audit.json")
    config = load_config(
        PipelineConfig,
        Path("configs/pipeline.yaml"),
        {"detector": {"device": "cpu"}},
    )
    if config.tracker.backend != "bytetrack":
        raise ValueError("expected the audited ByteTrack backend")
    detector = RFDETRDetector(checkpoint, config.detector.confidence)
    clips, counters = {}, {}
    for asset in development:
        clip = asset.asset_id.removeprefix("field-v1-")
        summary, scores, _ = score_clip(
            dataset, asset, config, detector, evidence, scores_type=ForecastReplay
        )
        mode = audited["clips"][clip]["audited_camera_mode"]
        entry = summary["tracking"][mode]["bytetrack"]
        replay_score = scores[mode, "bytetrack"]
        clips[clip] = {
            "audited_camera_mode": mode,
            "metrics": entry["metrics"],
            "forecast_history": entry["forecast_history"],
            "forecast_suppression_counts": dict(replay_score.suppression),
            "detector_observations_fingerprint": summary["detector_observations_fingerprint"],
            "mantle_motion": summary["mantle_motion"],
        }
        counters[clip] = replay_score
    total: Counter = Counter()
    suppression: Counter = Counter()
    for score in counters.values():
        total.update(score.forecast_counts)
        suppression.update(score.suppression)
    report = {
        "schema_version": 1,
        "arm": arm,
        "weights": weights,
        "checkpoint_sha256": checksum(checkpoint),
        "resolved_training_epochs": resolved.get("epochs"),
        "camera_policy": {
            clip: audited["clips"][clip]["audited_camera_mode"] for clip in clips
        },
        "tracker": config.tracker.model_dump(mode="json"),
        "camera_modes_source": checksum(REVIEW / "verification/tracking-audit.json"),
        "clips": clips,
        "all_clips": {
            "metrics": _mot(clips),
            "forecast_history": dict(total),
            "forecast_suppression_counts": dict(suppression),
        },
    }
    suffix = "" if weights == "best" else f"-{weights}"
    write_json(output / f"replay-{arm}{suffix}.json", report)
    return report


def _mot(clips: dict) -> dict:
    totals: Counter = Counter()
    for entry in clips.values():
        for key, value in entry["metrics"].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] += value
    ground_truth = totals.get("ground_truth_instances", 0)
    misses = totals.get("misses", 0)
    matched = ground_truth - misses
    return {
        "reviewed_frames": totals.get("reviewed_frames"),
        "ground_truth_instances": ground_truth,
        "matched_instances": matched,
        "false_positives": totals.get("false_positives"),
        "misses": misses,
        "identity_switches": totals.get("identity_switches"),
        "fragmentations": totals.get("fragmentations"),
        "instance_recall": matched / ground_truth if ground_truth else None,
    }


def report(dataset: Path, output: Path) -> None:
    benchmark, prepared = frozen_field(dataset)
    cohort = read_json(output / "cohort.json")
    cohort_hash = checksum(output / "cohort.json")
    if {split: inventory(prepared, split) for split in SPLITS} != cohort["video_exports"]:
        raise ValueError("a frozen video export changed")
    supplemented = output / "supplemented"
    if (
        inventory(supplemented, "train") != cohort["training_arms"]["video-plus-hard-clips"]
        or inventory(supplemented, "val") != cohort["video_exports"]["val"]
    ):
        raise ValueError("supplemented export changed after training")
    scores, training, trainer_configs = {}, {}, {}
    trained_arms = list(MATCHED_ARMS)
    if (output / SECONDARY_ARM / "development/scores.json").is_file():
        trained_arms.append(SECONDARY_ARM)
    for arm in trained_arms:
        run = output / arm
        scores[arm] = read_json(run / "development/scores.json")
        selection = read_json(run / "selection.json")
        actual_checkpoint = checksum(run / "training/weights/best.pt")
        resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
        trainer_configs[arm] = {k: v for k, v in resolved.items() if k not in {"data", "project"}}
        train_images = len(
            cohort["training_arms"]["video-plus-hard-clips" if arm == SECONDARY_ARM else arm]
        )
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
            "training_fingerprint": cohort["training_fingerprints"][
                "video-plus-hard-clips" if arm == SECONDARY_ARM else arm
            ],
            "train_images": train_images,
            "development_images_for_checkpoint_selection": len(cohort["video_exports"]["val"]),
            # The pinned single-process RF-DETR loader drops the incomplete batch.
            "minibatches_per_epoch": train_images // resolved["batch"],
            "optimizer_updates": (train_images // resolved["batch"]) * selection["completed_epochs"],
        }
        if (
            arm in MATCHED_ARMS
            and training[arm]["optimizer_updates"] != cohort["matched_optimizer_updates"]
        ):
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
    for arm in trained_arms:
        path = output / f"replay-{arm}.json"
        if path.is_file():
            entry = read_json(path)
            if entry["checkpoint_sha256"] != training[arm]["best_checkpoint_sha256"]:
                raise ValueError(f"replay for {arm} used a different checkpoint")
            replays[arm] = entry
    stills = read_json(REVIEW / "verification/stills-ablation-report.json")
    area_fractions = [
        (row["boxes_xyxy"][0][2] - row["boxes_xyxy"][0][0]) * (row["boxes_xyxy"][0][3] - row["boxes_xyxy"][0][1])
        / (row["width"] * row["height"])
        for row in cohort["hard_clip_frames"]
    ]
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
            "hard_clip_box_area_fraction": {
                "minimum": min(area_fractions),
                "median": median(area_fractions),
                "maximum": max(area_fractions),
                "below_small_threshold": sum(
                    fraction <= control["small_max_area_fraction"] for fraction in area_fractions
                ),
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
                for arm in trained_arms
            },
            "delta_with_hard_clips": score_delta(control["quality"], treatment["quality"]),
            "per_clip_delta_with_hard_clips": {
                name: score_delta(control["per_clip"][name], treatment["per_clip"][name])
                for name in control["per_clip"]
            },
            "secondary_equal_epoch_check": (
                {
                    "arm": SECONDARY_ARM,
                    "label": (
                        "Not a matched-update comparison: the supplemented arm ran the control's "
                        "30-epoch schedule, so it spends 540 optimizer updates against 270."
                    ),
                    "training": training[SECONDARY_ARM],
                    "delta_with_hard_clips": score_delta(
                        control["quality"], scores[SECONDARY_ARM]["quality"]
                    )
                    if SECONDARY_ARM in scores
                    else None,
                }
                if SECONDARY_ARM in scores
                else None
            ),
            "video_only_vs_t014": {
                "t014_control_checkpoint_sha256": stills["training"]["video-only"][
                    "best_checkpoint_sha256"
                ],
                "same_reviewed_rows": control["reviewed_rows_fingerprint"]
                == stills["reviewed_video_rows_fingerprint"],
                "same_quality": control["quality"] == stills["development"]["video-only"]["quality"],
                "quality_delta": score_delta(
                    stills["development"]["video-only"]["quality"], control["quality"]
                ),
            },
            "tracking_replay": {
                arm: {
                    "camera_policy": replays[arm]["camera_policy"],
                    "clips": replays[arm]["clips"],
                    "all_clips": replays[arm]["all_clips"],
                }
                for arm in replays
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
    run.add_argument("--arm", choices=(*ARMS, SECONDARY_ARM), required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    replay_cmd = commands.add_parser("replay")
    replay_cmd.add_argument("--arm", choices=(*ARMS, SECONDARY_ARM), required=True)
    replay_cmd.add_argument("--weights", choices=("best", "last"), default="best")
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        prepare(args.dataset, args.corpus, args.output)
        print(args.output / "cohort.json")
    elif args.command == "run":
        run_arm(args.dataset, args.checkpoint, args.output, args.arm)
    elif args.command == "replay":
        replay(args.dataset, args.output, args.arm, args.weights)
        suffix = "" if args.weights == "best" else f"-{args.weights}"
        print(args.output / f"replay-{args.arm}{suffix}.json")
    else:
        report(args.dataset, args.output)
        print(args.output / "report.json")


if __name__ == "__main__":
    main()
