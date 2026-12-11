"""Measure whether reviewed deployment-like field frames give the frozen recipe static-view coverage.

The cohort is the reviewed 23-frame training set and 9-frame held-out set in
``evidence/static-coverage-report.json``. A control arm fits the frozen field-v1 training export
unchanged; the supplemented arm fits the same export plus the reviewed frames. Both arms spend
exactly 270 optimizer updates and are scored at the checkpoint saved at the end of the arm's last
scheduled epoch (T-021's final-epoch rule). ``heldout`` scores the reserved recording group with the
unchanged development instrument, and ``report`` re-verifies the cohort, the schedules, the
checkpoint provenance, the shared 270-update budget and the reserved group before writing.
"""

import argparse
import shutil
from fractions import Fraction
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import cv2
import yaml
from ablate_hard_clips import decode_frames, duplicate_check, inventory, score_delta
from compare_detectors import (
    CPU_THREADS,
    RF_INPUT_SIZE,
    RF_TRAINING,
    RFDETRDetector,
    fit_rf,
    frozen_field,
    quality,
    score,
    train_rf,
)

from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.convert import yolo_label
from octopus.datasets.manifest import load_manifest
from octopus.io import atomic_text, checksum, dataset_path, fingerprint, read_json, write_json
from octopus.types import VideoFrame

REVIEW = Path(__file__).resolve().parent
EVIDENCE = REVIEW.parent / "evidence/static-coverage-report.json"
VERSION = "field-v1-t033-static-coverage-v1"
ARMS = ("video-only", "video-plus-static-coverage")
SPLITS = ("train", "val", "test")
PROJECTION_SPLITS = ("train", "val")
MATCHED_UPDATES = 270
CONTROL_EPOCHS = 30
EXPECTED_VIDEO_EXPORTS = {"train": 37, "val": 23, "test": 10}
EXPECTED_TRAINING_FRAMES = 23
EXPECTED_HELDOUT_FRAMES = 9


def review() -> dict:
    """Read the visual-review evidence and check it describes the cohort this study trains on."""
    evidence = read_json(EVIDENCE)
    training = evidence["training_frames"]
    heldout = evidence["heldout_frames"]
    if len(training) != EXPECTED_TRAINING_FRAMES:
        raise ValueError("the review does not describe 23 admitted training frames")
    if len(heldout) != EXPECTED_HELDOUT_FRAMES:
        raise ValueError("the review does not describe 9 held-out frames")
    if len({(row["asset_id"], row["source_frame"]) for row in training}) != len(training):
        raise ValueError("duplicate sampled training frame in the review")
    if len({(row["asset_id"], row["source_frame"]) for row in heldout}) != len(heldout):
        raise ValueError("duplicate held-out frame in the review")
    training_groups = {row["recording_group_id"] for row in evidence["clips"] if "training" in row["role"]}
    heldout_groups = {row["recording_group_id"] for row in evidence["clips"] if row["role"] == "held out"}
    if training_groups & heldout_groups:
        raise ValueError("a recording group is both trained on and held out")
    return evidence


def overlays(evidence: dict) -> dict[str, list[list[int]]]:
    return {
        clip["asset_id"]: [rect["rect_xyxy"] for rect in clip["overlays"]]
        for clip in evidence["clips"]
    }


def intersect(left: list[int], right: list[int]) -> bool:
    return max(left[0], right[0]) < min(left[2], right[2]) and max(left[1], right[1]) < min(
        left[3], right[3]
    )


def reviewed_frames(corpus: Path, rows: list[dict], evidence: dict) -> list[dict]:
    """Decode each reviewed frame, hash it and refuse any frame whose box meets an overlay."""
    sources, assets = load_manifest(corpus)
    by_id = {asset.asset_id: asset for asset in assets}
    by_source = {item.source_id: item for item in sources}
    rules = overlays(evidence)
    frames = []
    for row in rows:
        asset = by_id[row["asset_id"]]
        source = by_source[asset.source_id]
        if (
            asset.media_type != "video"
            or asset.split is not None
            or asset.license_status != "verified"
            or source.status != "verified"
            or "training" not in source.permitted_uses
            or not source.license
            or not source.version
        ):
            raise ValueError(f"unverified training permission or provenance for {row['asset_id']}")
        path = dataset_path(corpus, asset.relative_path)
        pixels = dict(decode_frames(path, {row["source_frame"]}))[row["source_frame"]]
        height, width = pixels.shape[:2]
        if (width, height) != (asset.width, asset.height):
            raise ValueError(f"decoded size differs from the manifest for {row['asset_id']}")
        for box in row["boxes_xyxy"]:
            if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                raise ValueError(f"box outside the frame for {row['asset_id']}")
            for rect in rules[row["asset_id"]]:
                if intersect(box, rect):
                    raise ValueError(
                        f"box meets the recorded overlay for {row['asset_id']} frame "
                        f"{row['source_frame']}"
                    )
        frames.append(
            {
                **row,
                "recording_group_id": asset.recording_group_id,
                "width": width,
                "height": height,
                "sha256": sha256(pixels.tobytes()).hexdigest(),
                "phash": f"{image_perceptual_hash(pixels):016x}",
                "asset": asset,
            }
        )
    return frames


def rights_check(frames: list[dict]) -> dict:
    """Record the provenance the admission rule already enforces for every reviewed frame."""
    return {
        "recording_groups": sorted({row["recording_group_id"] for row in frames}),
        "frames": len(frames),
        "license_verified_frames": sum(row["asset"].license_status == "verified" for row in frames),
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
        pixels = dict(decode_frames(path, {row["source_frame"]}))[row["source_frame"]]
        if sha256(pixels.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"reviewed frame changed before export: {name}")
        target_image = target / "images/train" / f"{name}.jpg"
        target_label = target / "labels/train" / f"{name}.txt"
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
        or (target / "images/test").exists()
        or (target / "labels/test").exists()
    ):
        raise ValueError("the cohort changed video training, development or test exports")
    return augmented


def prepare(dataset: Path, corpus: Path, output: Path) -> dict:
    benchmark, prepared = frozen_field(dataset)
    frozen = read_json(REVIEW / "verification/split.json")
    evidence = review()
    training = reviewed_frames(corpus, evidence["training_frames"], evidence)
    heldout = reviewed_frames(corpus, evidence["heldout_frames"], evidence)
    field_groups = {row[0] for row in frozen["assets"].values()}
    for row in training + heldout:
        if row["recording_group_id"] in field_groups:
            raise ValueError(f"reviewed frame belongs to a field-v1 recording group: {row['asset_id']}")
    if {row["recording_group_id"] for row in training} & {
        row["recording_group_id"] for row in heldout
    }:
        raise ValueError("the held-out recording group is in the training cohort")
    duplicates = duplicate_check(dataset, training, frozen["assets"])
    original = {split: inventory(prepared, split) for split in SPLITS}
    if {split: len(items) for split, items in original.items()} != EXPECTED_VIDEO_EXPORTS:
        raise ValueError("expected the T-012 field-v1 export membership")
    train_images = len(original["train"]) + len(training)
    minibatches = train_images // RF_TRAINING["batch_size"]
    epochs = MATCHED_UPDATES // minibatches
    if minibatches * epochs != MATCHED_UPDATES:
        raise ValueError(f"{train_images} images do not divide into the matched update budget")
    if len(original["train"]) // RF_TRAINING["batch_size"] * CONTROL_EPOCHS != MATCHED_UPDATES:
        raise ValueError("the control arm no longer spends the matched update budget")
    output.mkdir(parents=True, exist_ok=True)
    target = output / "supplemented"
    if target.exists():
        raise FileExistsError(f"prepared training images already exist at {target}")
    with TemporaryDirectory(dir=output, prefix=".supplemented-") as staged:
        augmented = export_supplement(prepared, Path(staged), training, original, corpus)
        Path(staged).rename(target)
    areas = [
        sum((b[2] - b[0]) * (b[3] - b[1]) for b in row["boxes_xyxy"]) / (row["width"] * row["height"])
        for row in training
    ]
    heldout_areas = [
        sum((b[2] - b[0]) * (b[3] - b[1]) for b in row["boxes_xyxy"]) / (row["width"] * row["height"])
        for row in heldout
    ]
    manifest = {
        "schema_version": 1,
        "version": VERSION,
        "field_benchmark_fingerprint": benchmark["fingerprint"],
        "field_split_fingerprint": frozen["fingerprint"],
        "field_prepared_fingerprint": prepared.name,
        "video_exports": original,
        "training_arms": {ARMS[0]: original["train"], ARMS[1]: augmented},
        "training_fingerprints": {
            ARMS[0]: fingerprint([prepared.name, original["train"]]),
            ARMS[1]: fingerprint([prepared.name, augmented]),
        },
        "review_evidence_sha256": checksum(EVIDENCE),
        "reviewed_sample_metrics": evidence["metrics"],
        "selection_rule": (
            "Fit the frozen video-only export with and without 23 reviewed field frames from two "
            "NOAA ROV recording groups that hold a fixed seabed view disjoint from every field-v1 "
            "group. The control runs 30 epochs of 9 minibatches (37 // 4) and the supplemented arm "
            "runs 18 epochs of 15 minibatches (60 // 4), so both spend 270 optimizer updates."
        ),
        "epochs": {ARMS[0]: CONTROL_EPOCHS, ARMS[1]: epochs},
        "minibatches_per_epoch": {
            ARMS[0]: len(original["train"]) // RF_TRAINING["batch_size"],
            ARMS[1]: minibatches,
        },
        "matched_optimizer_updates": MATCHED_UPDATES,
        "training_images": {ARMS[0]: len(original["train"]), ARMS[1]: train_images},
        "training_box_area_fraction": {
            "min": min(areas),
            "median": median(areas),
            "max": max(areas),
            "at_or_below_small_threshold": sum(value <= 0.01 for value in areas),
        },
        "heldout_box_area_fraction": {
            "min": min(heldout_areas),
            "median": median(heldout_areas),
            "max": max(heldout_areas),
            "at_or_below_small_threshold": sum(value <= 0.01 for value in heldout_areas),
        },
        "rights_check": rights_check(training + heldout),
        "heldout_rights_check": rights_check(heldout),
        "group_isolation": {
            "field_v1_groups": sorted(field_groups),
            "training_groups": sorted({row["recording_group_id"] for row in training}),
            "heldout_groups": sorted({row["recording_group_id"] for row in heldout}),
            "overlap_with_field_v1": 0,
        },
        "overlay_audit": {
            "clip_overlays": {clip["asset_id"]: clip["overlays"] for clip in evidence["clips"]},
            "boxes_meeting_an_overlay": 0,
            "painted_frames": 0,
            "note": (
                "No reviewed frame is painted. Every box was kept clear of the recorded overlay "
                "rectangles instead, which this build re-checks frame by frame, so the training "
                "cohort carries the publisher watermark outside its labels."
            ),
        },
        "training_frames": [
            {
                key: value
                for key, value in row.items()
                if key
                in {
                    "asset_id",
                    "recording_group_id",
                    "source_frame",
                    "sha256",
                    "phash",
                    "width",
                    "height",
                    "boxes_xyxy",
                }
            }
            for row in training
        ],
        "heldout_frames": [
            {
                key: value
                for key, value in row.items()
                if key
                in {
                    "asset_id",
                    "recording_group_id",
                    "source_frame",
                    "sha256",
                    "phash",
                    "width",
                    "height",
                    "boxes_xyxy",
                }
            }
            for row in heldout
        ],
        "duplicate_check": duplicates,
    }
    write_json(output / "cohort.json", manifest)
    return manifest


def fit(dataset: Path, checkpoint: Path, output: Path, arm: str, seed: int) -> None:
    """Fit one arm at its own schedule and score the development split with the frozen instrument."""
    benchmark, prepared = frozen_field(dataset)
    manifest = read_json(output / "cohort.json")
    target = prepared if arm == ARMS[0] else output / "supplemented"
    if (
        manifest["field_benchmark_fingerprint"] != benchmark["fingerprint"]
        or prepared.name != manifest["field_prepared_fingerprint"]
        or inventory(target, "train") != manifest["training_arms"][arm]
        or inventory(target, "val") != manifest["video_exports"]["val"]
    ):
        raise ValueError(f"{arm} training or development export differs from the audited cohort")
    run = output / f"{arm}-seed-{seed}"
    epochs = manifest["epochs"][arm]
    training = {"epochs": epochs, "batch": RF_TRAINING["batch_size"], "seed": seed}
    if arm == ARMS[0]:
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
    score(dataset, "rf-detr-nano", run / "training/weights/last.pt", run / "development")


def heldout(
    dataset: Path, corpus: Path, output: Path, cohort: dict, arm: str, seed: int
) -> dict:
    """Score the reserved recording group with the development instrument, at the final epoch."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    frozen_field(dataset)
    _, assets = load_manifest(corpus)
    by_id = {asset.asset_id: asset for asset in assets}
    run = output / f"{arm}-seed-{seed}"
    checkpoint = run / "training/weights/last.pt"
    detector = RFDETRDetector(checkpoint)
    rows, predictions = [], []
    clips = sorted({row["asset_id"] for row in cohort["heldout_frames"]})
    corpus_frames = cohort["heldout_frames"]
    for asset_id in clips:
        frames = [row for row in corpus_frames if row["asset_id"] == asset_id]
        width, height = frames[0]["width"], frames[0]["height"]
        media = dataset_path(corpus, by_id[asset_id].relative_path)
        wanted = {row["source_frame"] for row in frames}
        decoded = dict(decode_frames(media, wanted))
        for index in sorted(wanted):
            image = decoded[index]
            if sha256(image.tobytes()).hexdigest() != next(
                row["sha256"] for row in frames if row["source_frame"] == index
            ):
                raise ValueError(f"held-out frame changed since the cohort build: {asset_id} {index}")
            detected = detector.detect(
                VideoFrame(index=index, image=image, pts=index, time_base=Fraction(1, 30), duration=None)
            )
            boxed = [row["boxes_xyxy"] for row in frames if row["source_frame"] == index][0]
            rows.append(
                {
                    "asset_id": asset_id,
                    "frame_index": index,
                    "image_area": width * height,
                    "camouflage": False,
                    "boxes": boxed,
                }
            )
            predictions.append(detected)
    result = quality(rows, predictions)
    write_json(
        output / f"heldout-{arm}-seed-{seed}.json",
        {
            "schema_version": 1,
            "arm": arm,
            "seed": seed,
            "recording_groups": sorted({row["recording_group_id"] for row in corpus_frames}),
            "checkpoint_sha256": checksum(checkpoint),
            "reviewed_rows_fingerprint": fingerprint(rows),
            "input_size": RF_INPUT_SIZE,
            "confidence_floor": 0.01,
            "quality": result,
        },
    )
    return result


def report(dataset: Path, output: Path, seeds: list[int]) -> None:
    benchmark, prepared = frozen_field(dataset)
    cohort = read_json(output / "cohort.json")
    cohort_hash = checksum(output / "cohort.json")
    if cohort["version"] != VERSION or cohort["review_evidence_sha256"] != checksum(EVIDENCE):
        raise ValueError("the cohort was built from a different review")
    if {split: inventory(prepared, split) for split in SPLITS} != cohort["video_exports"]:
        raise ValueError("a frozen video export changed")
    if (
        inventory(output / "supplemented", "train") != cohort["training_arms"][ARMS[1]]
        or inventory(output / "supplemented", "val") != cohort["video_exports"]["val"]
    ):
        raise ValueError("the supplemented export changed after training")
    scores, training, configs, heldout_scores = {}, {}, {}, {}
    for seed in seeds:
        for arm in ARMS:
            run = output / f"{arm}-seed-{seed}"
            scores[arm, seed] = read_json(run / "development/scores.json")
            selection = read_json(run / "selection.json")
            resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
            configs[arm, seed] = {k: v for k, v in resolved.items() if k not in {"data", "project"}}
            last = checksum(run / "training/weights/last.pt")
            if selection["last_checkpoint_sha256"] != last:
                raise ValueError(f"{arm} seed {seed} final checkpoint changed after training")
            if (
                selection["process_seed"] != seed
                or selection["benchmark_fingerprint"] != benchmark["fingerprint"]
                or selection["prepared_fingerprint"] != prepared.name
            ):
                raise ValueError(f"incomplete provenance for {arm} seed {seed}")
            train_images = cohort["training_images"][arm]
            training[arm, seed] = {
                "requested_epochs": selection["requested_training"]["epochs"],
                "completed_epochs": selection["completed_epochs"],
                "selected_epoch": selection["best_epoch"],
                "selected_coco_ap50": selection["best_coco_ap50"],
                "selected_coco_ap50_95": selection["best_coco_ap50_95"],
                "last_checkpoint_sha256": last,
                "train_images": train_images,
                "minibatches_per_epoch": train_images // resolved["batch"],
                "optimizer_updates": (train_images // resolved["batch"])
                * selection["completed_epochs"],
                "elapsed_seconds": round(selection["elapsed_seconds"], 1),
            }
            if training[arm, seed]["optimizer_updates"] != MATCHED_UPDATES:
                raise ValueError(f"{arm} seed {seed} did not spend the matched update budget")
            heldout_scores[arm, seed] = read_json(output / f"heldout-{arm}-seed-{seed}.json")[
                "quality"
            ]
            if heldout_scores[arm, seed]["reference_boxes"] != EXPECTED_HELDOUT_FRAMES:
                raise ValueError("the held-out score did not read the nine reviewed frames")
    for seed in seeds:
        differing = {
            key: (configs[ARMS[0], seed][key], configs[ARMS[1], seed][key])
            for key in configs[ARMS[0], seed]
            if configs[ARMS[0], seed][key] != configs[ARMS[1], seed][key]
        }
        if set(differing) != {"epochs", "patience"}:
            raise ValueError(f"resolved RF-DETR options differ unexpectedly at seed {seed}: {differing}")
        for key in (
            "model",
            "benchmark_fingerprint",
            "split_fingerprint",
            "prepared_fingerprint",
            "reviewed_rows_fingerprint",
            "inference",
            "small_max_area_fraction",
        ):
            if scores[ARMS[0], seed][key] != scores[ARMS[1], seed][key]:
                raise ValueError(f"detector runs disagree on {key} at seed {seed}")
    write_json(
        output / "report.json",
        {
            "schema_version": 1,
            "field_benchmark_fingerprint": benchmark["fingerprint"],
            "field_split_fingerprint": benchmark["split_fingerprint"],
            "reviewed_video_rows_fingerprint": scores[ARMS[0], seeds[0]]["reviewed_rows_fingerprint"],
            "cohort_sha256": cohort_hash,
            "review_evidence_sha256": checksum(EVIDENCE),
            "seeds": seeds,
            "cohort": {
                "training_frames": len(cohort["training_frames"]),
                "training_groups": cohort["group_isolation"]["training_groups"],
                "heldout_frames": len(cohort["heldout_frames"]),
                "heldout_groups": cohort["group_isolation"]["heldout_groups"],
                "training_box_area_fraction": cohort["training_box_area_fraction"],
                "heldout_box_area_fraction": cohort["heldout_box_area_fraction"],
                "group_isolation": cohort["group_isolation"],
                "overlay_audit": cohort["overlay_audit"],
                "rights_check": cohort["rights_check"],
                "duplicate_check": cohort["duplicate_check"],
            },
            "training": {f"{arm}-seed-{seed}": row for (arm, seed), row in training.items()},
            "inference": scores[ARMS[0], seeds[0]]["inference"],
            "development": {
                f"{arm}-seed-{seed}": {
                    key: scores[arm, seed][key] for key in ("quality", "per_clip", "observations_sha256")
                }
                for arm in ARMS
                for seed in seeds
            },
            "heldout": {
                f"{arm}-seed-{seed}": {
                    "recording_groups": read_json(output / f"heldout-{arm}-seed-{seed}.json")[
                        "recording_groups"
                    ],
                    "quality": heldout_scores[arm, seed],
                }
                for arm in ARMS
                for seed in seeds
            },
            "development_delta": {
                f"seed-{seed}": score_delta(
                    scores[ARMS[0], seed]["quality"], scores[ARMS[1], seed]["quality"]
                )
                for seed in seeds
            },
            "heldout_delta": {
                f"seed-{seed}": score_delta(heldout_scores[ARMS[0], seed], heldout_scores[ARMS[1], seed])
                for seed in seeds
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
    run = commands.add_parser("fit")
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    held = commands.add_parser("heldout")
    held.add_argument("--arm", choices=ARMS, required=True)
    held.add_argument("--seed", type=int, required=True)
    held.add_argument("--corpus", type=Path, required=True)
    rep = commands.add_parser("report")
    rep.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        prepare(args.dataset, args.corpus, args.output)
        print(args.output / "cohort.json")
    elif args.command == "fit":
        fit(args.dataset, args.checkpoint, args.output, args.arm, args.seed)
    elif args.command == "heldout":
        review()
        cohort = read_json(args.output / "cohort.json")
        result = heldout(args.dataset, args.corpus, args.output, cohort, args.arm, args.seed)
        print(f"{args.arm} seed {args.seed} AP50 {result['ap50']:.4f}")
    else:
        report(args.dataset, args.output, sorted(args.seeds))
        print(args.output / "report.json")


if __name__ == "__main__":
    main()
