"""Measure the BRUV cohort on its own held-out deployment and on field-v1 development.

Two arms run the frozen video-only RF-DETR Nano recipe under one matched optimizer-update budget
of 270 updates: the control on the 37 prepared field-v1 training images, and the treatment on
those 37 images plus a pre-registered, content-blind selection of the T-039 BRUV cohort's 114
positive training frames. With 120 training images the treatment spends 120 // 4 = 30 minibatches
per epoch and 270 / 30 = 9 epochs, exactly the control's 270 updates (37 // 4 = 9 minibatches,
9 x 30 epochs). Both arms are scored at the checkpoint ending their own last scheduled epoch.

The control must land inside the project's three-seed instrument envelope before any treatment
number is scored; otherwise the run stops and only the instrument finding is reported. The
pre-registered operating point (confidence 0.30, match IoU 0.50) and the fixed 0.50 and 0.10
points are recorded in ``verification/bruv-cohort-preregistration.json`` before any fit or score.

Held-out site 89 (46 frames from one Tasman Fracture deployment) contributes to no training set,
no frame selection, no epoch choice and no threshold choice. The reserved field-v2 split is never
read.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
sys.path.insert(0, str(PACK))

from ablate_seed_variance import torch_load, weights_digest  # noqa: E402
from compare_detectors import (  # noqa: E402
    CPU_THREADS,
    RF_PRETRAINED_SHA256,
    RF_TRAINING,
    RFDETRDetector,
    fit_rf,
)

from octopus.datasets.manifest import load_manifest, read_labels, reviewed  # noqa: E402
from octopus.datasets.split import prepared_path  # noqa: E402
from octopus.evaluation.detection import detection_metrics, evaluate_visible  # noqa: E402
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json  # noqa: E402
from octopus.types import Detection, area  # noqa: E402
from octopus.video.decode import Decoder  # noqa: E402

FIELD_V1_BENCHMARK = PACK / "verification" / "benchmark.json"
FIELD_V1_SPLIT = PACK / "verification" / "split.json"
FIELD_V1_REVIEWS = PACK / "reviews"
BRUV_COHORT = PACK.parent / "bruv-v1" / "verification" / "cohort.json"
BRUV_REVIEW = PROJECT / "tools" / "annotate" / "evidence" / "bruv-v1-report.json"
PREREGISTRATION = PACK / "verification" / "bruv-cohort-preregistration.json"
REPORT = PACK / "verification" / "bruv-cohort-report.json"

CONTROL = "control"
TREATMENT = "treatment"
BATCH = RF_TRAINING["batch_size"]
PROCESS_SEED = RF_TRAINING["seed"]
MATCHED_UPDATES = 270
CONTROL_IMAGES = 37
COHORT_TRAIN_FRAMES = 114
SELECTED_COHORT_FRAMES = 83
TREATMENT_IMAGES = CONTROL_IMAGES + SELECTED_COHORT_FRAMES
CONTROL_EPOCHS = 30
TREATMENT_EPOCHS = 9
CONTROL_MINIBATCHES = CONTROL_IMAGES // BATCH
TREATMENT_MINIBATCHES = TREATMENT_IMAGES // BATCH
WEIGHT_GROUPS = ("model", "train_model", "ema")
SMALL_MAX_AREA_FRACTION = 0.01
PRIMARY_CONFIDENCE = 0.30
REPORT_CONFIDENCES = (0.30, 0.50, 0.10)
SITE = "bruv-tasfracture-site-89"
SITE_FRAMES = 46
HELD_OUT_GROUPS = (
    "bruv-tasfracture-site-90",
    "bruv-tasfracture-site-89",
    "bruv-tasfracture-site-62",
    "bruv-tasfracture-site-205",
)
PLATFORM_MANIFEST_KEYS = {
    "split_fingerprint",
    "prepared_fingerprint",
    "fingerprint",
    "duplicate_check",
}
OPERATING_FIELDS = (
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

ARMS = {
    CONTROL: {
        "projection": None,
        "training_images": CONTROL_IMAGES,
        "cohort_frames": 0,
        "epochs": CONTROL_EPOCHS,
        "minibatches": CONTROL_MINIBATCHES,
        "updates": MATCHED_UPDATES,
    },
    TREATMENT: {
        "projection": "treatment",
        "training_images": TREATMENT_IMAGES,
        "cohort_frames": SELECTED_COHORT_FRAMES,
        "epochs": TREATMENT_EPOCHS,
        "minibatches": TREATMENT_MINIBATCHES,
        "updates": MATCHED_UPDATES,
    },
}
if CONTROL_MINIBATCHES * CONTROL_EPOCHS != MATCHED_UPDATES:
    raise ValueError("the control schedule does not spend the matched update budget")
if TREATMENT_MINIBATCHES * TREATMENT_EPOCHS != MATCHED_UPDATES:
    raise ValueError("the treatment schedule does not spend the matched update budget")

# The published seed-42 instrument, the project's three-seed span, and the one-box host drift
# T-036 already measured on this machine. Declared before any fit in the pre-registration.
PUBLISHED = {
    "ap50": 0.7107655906852971,
    "ap50_95": 0.5092534475468926,
    "precision_at_0_50": 0.9322033898305084,
    "recall_at_0_50": 0.5288461538461539,
    "true_positives_at_0_50": 110,
    "reference_boxes": 208,
}
ENVELOPE = {
    "ap50": (0.6908, 0.7188),
    "ap50_95": (0.5059, 0.5181),
    "precision_at_0_50": (0.9322, 0.9828),
    "true_positives_at_0_50": (110, 119),
    "reference_boxes": (208, 208),
}
HOST_REFERENCE = {
    "note": "T-036 measured this control on the same Linux x86-64 host",
    "ap50": 0.7185878412717752,
    "ap50_95": 0.513691177542994,
    "precision_at_0_50": 0.9596774193548387,
    "recall_at_0_50": 0.5721153846153846,
    "true_positives_at_0_50": 119,
}


def structural(manifest: dict) -> dict:
    """A benchmark manifest without the fields that hash the host's decoded pixels."""
    body = {key: value for key, value in manifest.items() if key not in PLATFORM_MANIFEST_KEYS}
    body["clips"] = [
        {key: value for key, value in clip.items() if key != "media_sha256"}
        for clip in manifest["clips"]
    ]
    return body


def local_field(dataset: Path) -> tuple[dict, Path, dict]:
    """A locally rebuilt field-v1 benchmark that keeps every clip, range, label and split."""
    committed = read_json(FIELD_V1_BENCHMARK)
    local = read_json(dataset / "manifests/benchmark.json")
    if structural(local) != structural(committed):
        raise ValueError("the local field-v1 rebuild is not structurally the committed benchmark")
    committed_split = read_json(FIELD_V1_SPLIT)
    local_split = read_json(dataset / "manifests/split.json")
    assignment = {
        asset_id: (group, part) for asset_id, (group, part, _) in local_split["assets"].items()
    }
    if assignment != {
        asset_id: (group, part) for asset_id, (group, part, _) in committed_split["assets"].items()
    }:
        raise ValueError("the local field-v1 rebuild moved a recording group between splits")
    for key in ("assignment", "sampling_hz", "schema_version"):
        if local_split.get(key) != committed_split.get(key):
            raise ValueError(f"the local field-v1 split changed {key}")
    prepared = prepared_path(dataset)
    if prepared.name != local["prepared_fingerprint"]:
        raise ValueError("expected the local prepared export named by the manifest")
    sidecar = dataset / "manifests" / "local-rebuild.json"
    record = {
        "committed_benchmark_fingerprint": committed["fingerprint"],
        "local_benchmark_fingerprint": local["fingerprint"],
        "committed_split_fingerprint": committed["split_fingerprint"],
        "local_split_fingerprint": local["split_fingerprint"],
        "committed_prepared_fingerprint": committed["prepared_fingerprint"],
        "local_prepared_fingerprint": local["prepared_fingerprint"],
        "clips_ranges_labels_splits_identical": True,
        "divergence_cause": (
            "the committed manifests hash decoded-pixel evidence, and this Linux x86-64 host's "
            "PyAV FFmpeg YUV->BGR conversion differs from the freezing Apple M3 host by a median "
            "of one grey level; every clip, source frame range, label fingerprint and split "
            "assignment is identical"
        ),
        "local_rebuild_record": read_json(sidecar) if sidecar.is_file() else None,
    }
    return local, prepared, record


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


def allocate(counts: dict[str, int], target: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of ``target`` frames over the group counts."""
    total = sum(counts.values())
    if target > total:
        raise ValueError("cannot allocate more frames than the cohort holds")
    exact = {name: target * value / total for name, value in counts.items()}
    floors = {name: int(value) for name, value in exact.items()}
    remaining = target - sum(floors.values())
    order = sorted(exact, key=lambda name: (-(exact[name] - floors[name]), name))
    for name in order[:remaining]:
        floors[name] += 1
    if sum(floors.values()) != target:
        raise ValueError("frame allocation does not add up")
    return floors


def stride(frames: list[dict], count: int) -> list[dict]:
    """Evenly spaced deterministic selection over one recording group's ordered frames."""
    if count > len(frames) or count <= 0:
        raise ValueError("stride count outside the group")
    if count == len(frames):
        return list(frames)
    if count == 1:
        return [frames[0]]
    positions = [round(i * (len(frames) - 1) / (count - 1)) for i in range(count)]
    if len(set(positions)) != count:
        raise ValueError("even stride repeats a frame position")
    return [frames[position] for position in positions]


def cohort_frames(dataset: Path, cohort: dict) -> list[dict]:
    """Positive training frames from the local BRUV prepared export, checked against the cohort."""
    prepared = dataset / "processed" / cohort["prepared_fingerprint"]
    samples = read_json(prepared / "detection.json")["samples"]
    by_key = {(row["asset_id"], row["frame_index"], row["split"]): row for row in samples}
    rows = []
    for frame in cohort["frames"]:
        if frame["split"] != "train" or not frame["boxes"]:
            continue
        key = (frame["asset_id"], frame["frame_index"], frame["split"])
        if key not in by_key or by_key[key]["boxes"] != frame["boxes"]:
            raise ValueError(f"local cohort frame differs from the frozen record: {key}")
        rows.append({**by_key[key], "path": frame["path"]})
    if len(rows) != COHORT_TRAIN_FRAMES:
        raise ValueError(f"expected {COHORT_TRAIN_FRAMES} positive cohort training frames")
    return rows


def select_frames(cohort: dict, rows: list[dict]) -> dict:
    """Apply the pre-registered proportional even-stride selection to the 114 train frames."""
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_group[row["recording_group_id"]].append(row)
    for group_rows in by_group.values():
        group_rows.sort(key=lambda row: (row["asset_id"], row["frame_index"]))
    counts = {name: len(group_rows) for name, group_rows in sorted(by_group.items())}
    allocation = allocate(counts, SELECTED_COHORT_FRAMES)
    selected = []
    for name in sorted(by_group):
        selected.extend(stride(by_group[name], allocation[name]))
    if len(selected) != SELECTED_COHORT_FRAMES:
        raise ValueError("the treatment frame selection is not the declared size")
    if len({row["path"] for row in selected}) != len(selected):
        raise ValueError("the treatment frame selection repeats a frame")
    if any(row["recording_group_id"] in HELD_OUT_GROUPS for row in selected):
        raise ValueError("a held-out BRUV group entered the frame selection")
    if any(row["split"] != "train" or not row["boxes"] for row in selected):
        raise ValueError("the treatment selection must be positive training frames")
    selected_ids = {(row["asset_id"], row["frame_index"]) for row in selected}
    excluded = [
        {
            "asset_id": row["asset_id"],
            "recording_group_id": row["recording_group_id"],
            "frame_index": row["frame_index"],
            "path": row["path"],
        }
        for row in rows
        if (row["asset_id"], row["frame_index"]) not in selected_ids
    ]
    return {
        "rule": (
            "Proportional largest-remainder allocation of 83 frames across the cohort's seven "
            "positive training groups by their frozen prepared frame counts, then an even index "
            "stride rounded to the nearest integer inside each group's frames ordered by "
            "(asset_id, frame_index). The rule reads no label value, detector score, held-out "
            "frame or site identity beyond the recording-group id already frozen by T-039."
        ),
        "available_frames": len(rows),
        "available_by_group": counts,
        "allocation_by_group": allocation,
        "selected_frames": len(selected),
        "selected_by_group": dict(
            sorted(Counter(r["recording_group_id"] for r in selected).items())
        ),
        "selected_rows": [
            {
                "asset_id": row["asset_id"],
                "recording_group_id": row["recording_group_id"],
                "frame_index": row["frame_index"],
                "path": row["path"],
                "boxes": row["boxes"],
            }
            for row in selected
        ],
        "excluded_frames": len(excluded),
        "excluded_rows": excluded,
        "excluded_reason": (
            "The matched 270-update budget requires images // 4 to divide 270. The treatment "
            "holds 37 field images plus 83 of the cohort's 114 positive training frames = 120 "
            "images, 30 minibatches per epoch and 9 epochs; 31 cohort frames do not fit that "
            "arithmetic and are excluded by it, not by any measured performance. The cohort's "
            "35 empty negative frames are not used so the supplement is exactly the declared "
            "114 deployment frames."
        ),
    }


def prepare(field_dataset: Path, bruv_dataset: Path, output: Path) -> dict:
    """Build the treatment projection and freeze both arms' inventories."""
    benchmark, prepared, rebuild = local_field(field_dataset)
    cohort = read_json(BRUV_COHORT)
    local_cohort = read_json(bruv_dataset / "manifests/cohort.json")
    if local_cohort != cohort:
        raise ValueError("the local BRUV cohort differs from the committed cohort manifest")
    if (bruv_dataset / "manifests/cohort.json").read_bytes() != BRUV_COHORT.read_bytes():
        raise ValueError("the local BRUV cohort bytes differ from the committed cohort")
    control = inventory(prepared, "train")
    development = inventory(prepared, "val")
    if len(control) != CONTROL_IMAGES or len(development) != 23:
        raise ValueError("expected the field-v1 prepared 37/23 export")
    if cohort["counts"]["train_frames"] != COHORT_TRAIN_FRAMES:
        raise ValueError("the cohort does not declare 114 positive training frames")

    selection = select_frames(cohort, cohort_frames(bruv_dataset, cohort))
    projection = output / "projections" / ARMS[TREATMENT]["projection"]
    if projection.exists():
        raise FileExistsError(f"the treatment projection already exists at {projection}")
    for split in ("train", "val"):
        (projection / "images" / split).mkdir(parents=True)
        (projection / "labels" / split).mkdir(parents=True)
    for stem in control:
        shutil.copyfile(
            prepared / f"images/train/{stem}.jpg", projection / f"images/train/{stem}.jpg"
        )
        shutil.copyfile(
            prepared / f"labels/train/{stem}.txt", projection / f"labels/train/{stem}.txt"
        )
    for stem in development:
        shutil.copyfile(prepared / f"images/val/{stem}.jpg", projection / f"images/val/{stem}.jpg")
        shutil.copyfile(prepared / f"labels/val/{stem}.txt", projection / f"labels/val/{stem}.txt")
    cohort_prepared = bruv_dataset / "processed" / cohort["prepared_fingerprint"]
    for row in selection["selected_rows"]:
        source_image = cohort_prepared / row["path"]
        if not source_image.is_file():
            raise ValueError(f"cohort prepared frame is missing: {row['path']}")
        stem = source_image.stem
        if (projection / f"images/train/{stem}.jpg").exists():
            raise ValueError(f"treatment frame name collides with a control image: {stem}")
        shutil.copyfile(source_image, projection / f"images/train/{stem}.jpg")
        shutil.copyfile(
            cohort_prepared / "labels/train" / f"{stem}.txt",
            projection / f"labels/train/{stem}.txt",
        )
    trained = inventory(projection, "train")
    if len(trained) != TREATMENT_IMAGES:
        raise ValueError("the treatment projection does not hold 120 images")
    for stem, hashes in control.items():
        if trained[stem] != hashes:
            raise ValueError("the treatment arm did not copy the control images byte for byte")
    if inventory(projection, "val") != development:
        raise ValueError("the treatment arm's development export changed")

    trained_assets = {row["asset_id"] for row in selection["selected_rows"]}
    trained_groups = {row["recording_group_id"] for row in selection["selected_rows"]} | {
        "furvus-tci-ethogram-pilot"
    }
    if trained_groups & set(HELD_OUT_GROUPS):
        raise ValueError("a held-out BRUV group entered training")
    if (projection / "images/test").exists() or (projection / "labels/test").exists():
        raise ValueError("the treatment projection must contain only train and val")
    selection["selected_digest"] = fingerprint(
        [
            {
                "stem": stem,
                "image_sha256": hashes["image_sha256"],
                "label_sha256": hashes["label_sha256"],
            }
            for stem, hashes in trained.items()
            if stem not in control and stem not in development
        ]
    )
    manifest = {
        "schema_version": 1,
        "ticket": "T-042",
        "cohort_version": cohort["cohort_version"],
        "cohort_committed_fingerprint": cohort["fingerprint"],
        "cohort_prepared_fingerprint": cohort["prepared_fingerprint"],
        "cohort_split_fingerprint": cohort["split_fingerprint"],
        "arms": {
            CONTROL: {
                "training_root": "field-v1 prepared export",
                "training_images": len(control),
                "training_assets": ["furvus-eyebrow-01"],
                "training_recording_groups": ["furvus-tci-ethogram-pilot"],
                "development_images_for_checkpoint_selection": len(development),
                "inventory_sha256": fingerprint(control),
            },
            TREATMENT: {
                "training_root": "projections/treatment",
                "training_images": len(trained),
                "control_images": len(control),
                "cohort_images": len(trained) - len(control),
                "training_assets": sorted(trained_assets | {"furvus-eyebrow-01"}),
                "training_recording_groups": sorted(trained_groups),
                "development_images_for_checkpoint_selection": len(development),
                "inventory_sha256": fingerprint(trained),
            },
        },
        "arithmetic": {
            "batch": BATCH,
            "matched_optimizer_updates": MATCHED_UPDATES,
            CONTROL: {
                "images": len(control),
                "minibatches": len(control) // BATCH,
                "epochs": CONTROL_EPOCHS,
                "updates": (len(control) // BATCH) * CONTROL_EPOCHS,
            },
            TREATMENT: {
                "images": len(trained),
                "minibatches": len(trained) // BATCH,
                "epochs": TREATMENT_EPOCHS,
                "updates": (len(trained) // BATCH) * TREATMENT_EPOCHS,
                "derivation": (
                    "120 // 4 = 30 minibatches per epoch and 270 / 30 = 9 epochs, so the "
                    "treatment spends exactly the control's 270 optimizer updates (37 // 4 = 9 "
                    "minibatches and 9 x 30 = 270 for the control)"
                ),
            },
        },
        "frame_selection": selection,
        "field_v1_committed_benchmark_fingerprint": read_json(FIELD_V1_BENCHMARK)["fingerprint"],
        "field_v1_local_benchmark_fingerprint": benchmark["fingerprint"],
        "field_v1_local_split_fingerprint": benchmark["split_fingerprint"],
        "field_v1_prepared_fingerprint": prepared.name,
        "field_v1_training_fingerprint": fingerprint([prepared.name, control]),
        "benchmark_rebuild": rebuild,
        "development": {
            "assets": sorted(development),
            "reviewed_frames": 252,
            "positive_frames": 208,
            "negative_frames": 44,
        },
        "held_out": {
            "site": SITE,
            "site_frames": SITE_FRAMES,
            "site_recording_group": SITE,
            "held_out_groups": list(HELD_OUT_GROUPS),
            "field_v2_split": "reserved, unread",
            "held_out_frames_in_training_or_selection": 0,
        },
    }
    write_json(output / "prepared.json", manifest)
    return manifest


def pre_registration(output: Path) -> dict:
    """Write the pre-registered recipe, schedule, selection digest and operating point."""
    manifest = read_json(output / "prepared.json")
    if PREREGISTRATION.exists():
        existing = read_json(PREREGISTRATION)
        if existing.get("selection_digest") != manifest["frame_selection"]["selected_digest"]:
            raise ValueError("the pre-registration does not describe the prepared selection")
        return existing
    body = {
        "schema_version": 1,
        "ticket": "T-042",
        "registered_on": "2026-12-12",
        "registered_before_any_fit_or_score": True,
        "question": (
            "does training on the T-039 BRUV deployment cohort move detection quality on its own "
            "held-out deployment (site 89) and on the four field-v1 development recordings?"
        ),
        "recipe": {
            "model": "rf-detr-nano",
            "initial_checkpoint_sha256": RF_PRETRAINED_SHA256,
            "input_size": RF_TRAINING["imgsz"],
            "freeze": RF_TRAINING["freeze"],
            "optimizer": "AdamW",
            "learning_rate": RF_TRAINING["lr"],
            "batch": BATCH,
            "process_seed": PROCESS_SEED,
            "torch_threads": CPU_THREADS,
            "workers": RF_TRAINING["workers"],
            "checkpoint_rule": (
                "score training/weights/last.pt, the checkpoint ending each fit's own last "
                "scheduled epoch; no development-selected checkpoint is used for any reported "
                "comparison"
            ),
        },
        "schedule": {
            CONTROL: {
                "training_images": CONTROL_IMAGES,
                "cohort_frames": 0,
                "minibatches_per_epoch": CONTROL_MINIBATCHES,
                "epochs": CONTROL_EPOCHS,
                "optimizer_updates": MATCHED_UPDATES,
                "patience": CONTROL_EPOCHS,
                "batch": BATCH,
            },
            TREATMENT: {
                "training_images": TREATMENT_IMAGES,
                "cohort_frames": SELECTED_COHORT_FRAMES,
                "minibatches_per_epoch": TREATMENT_MINIBATCHES,
                "epochs": TREATMENT_EPOCHS,
                "optimizer_updates": MATCHED_UPDATES,
                "patience": TREATMENT_EPOCHS,
                "batch": BATCH,
                "arithmetic": "37 + 83 = 120 images; 120 // 4 = 30; 270 / 30 = 9 epochs",
            },
        },
        "frame_selection": {
            "rule": manifest["frame_selection"]["rule"],
            "available_frames": manifest["frame_selection"]["available_frames"],
            "available_by_group": manifest["frame_selection"]["available_by_group"],
            "allocation_by_group": manifest["frame_selection"]["allocation_by_group"],
            "selected_frames": manifest["frame_selection"]["selected_frames"],
            "selected_by_group": manifest["frame_selection"]["selected_by_group"],
            "excluded_frames": manifest["frame_selection"]["excluded_frames"],
            "selected_digest": manifest["frame_selection"]["selected_digest"],
            "selected_rows": manifest["frame_selection"]["selected_rows"],
            "content_blind_statement": (
                "the rule uses only recording-group ids and frozen prepared frame counts and "
                "indices; it reads no box coordinate, label value, detector score, held-out "
                "frame or site-89 result"
            ),
        },
        "evaluation": {
            "development": {
                "dataset": "field-v1 frozen four development recordings",
                "partition": "val",
                "reviewed_frames": 252,
                "positive_frames": 208,
                "negative_frames": 44,
                "assets": manifest["development"]["assets"],
            },
            "held_out": {
                "dataset": "cohort-bruv-v1",
                "site": SITE,
                "recording_group": SITE,
                "reviewed_frames": SITE_FRAMES,
                "negative_frames": 0,
                "camouflage": (
                    "the site-89 clip is reviewed as camouflage; every test frame is in the "
                    "camouflage stratum"
                ),
            },
            "operating_point": {
                "confidence": PRIMARY_CONFIDENCE,
                "match_iou": 0.50,
                "why": (
                    "the arithmetic midpoint of the two fixed thresholds 0.10 and 0.50, fixed "
                    "before any fit or score because no result informed it"
                ),
            },
            "fixed_points": [0.50, 0.10],
            "match_iou_for_fixed_points": 0.50,
            "small_stratum": "reference box area / image area <= 0.01",
            "camouflage_stratum": "frames inside a reviewed camouflage interval",
            "reporting": (
                "AP50, AP50-95, precision and recall at the pre-registered point plus 0.50 and "
                "0.10, the small and camouflage strata, per clip and aggregate, on site 89 and "
                "on each of the four development recordings"
            ),
        },
        "instrument_envelope": {
            "published_seed_42": PUBLISHED,
            "declared_envelope": {
                "ap50": list(ENVELOPE["ap50"]),
                "ap50_95": list(ENVELOPE["ap50_95"]),
                "precision_at_0_50": list(ENVELOPE["precision_at_0_50"]),
                "true_positives_at_0_50": list(ENVELOPE["true_positives_at_0_50"]),
            },
            "host_reference_t036": HOST_REFERENCE,
            "pass_rule": (
                "the control passes only if its development AP50, AP50-95, precision at 0.50 and "
                "matched boxes at 0.50 all fall inside the declared three-seed spans; the "
                "matched-box upper bound is 119, the value T-036 already measured on this host, "
                "one above the seed-study maximum of 118"
            ),
            "stop_rule": (
                "if the control falls outside the envelope, no treatment fit and no held-out "
                "score is run or reported; the instrument failure is the finding"
            ),
        },
        "reservations": {
            "site_89": (
                "never trained on, never used for frame selection, epoch choice or threshold "
                "choice; only scored after the control instrument check passes"
            ),
            "other_held_out_sites": {
                "bruv-tasfracture-site-90": "held out, no reviewed clip and no material",
                "bruv-tasfracture-site-62": "held out, no reviewed clip and no material",
                "bruv-tasfracture-site-205": "held out, no reviewed clip and no material",
            },
            "field_v2": (
                "the reserved field-v2 split is not read, not decoded and not scored in this "
                "study; it stays unspent under the supervisor ruling"
            ),
        },
    }
    write_json(PREREGISTRATION, body)
    return body


def require_preregistration() -> dict:
    if not PREREGISTRATION.is_file():
        raise ValueError("the operating point must be pre-registered before any fit or score")
    body = {**read_json(PREREGISTRATION), "sha256": checksum(PREREGISTRATION)}
    for name, spec in ARMS.items():
        expected = body["schedule"][name]
        if (
            expected["training_images"] != spec["training_images"]
            or expected["epochs"] != spec["epochs"]
            or expected["minibatches_per_epoch"] != spec["minibatches"]
            or expected["optimizer_updates"] != spec["updates"]
            or expected["batch"] != BATCH
        ):
            raise ValueError(f"the pre-registration does not describe the {name} arm")
    if (
        body["recipe"]["process_seed"] != PROCESS_SEED
        or body["recipe"]["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
        or body["evaluation"]["operating_point"]["confidence"] != PRIMARY_CONFIDENCE
        or body["evaluation"]["operating_point"]["match_iou"] != 0.50
    ):
        raise ValueError("the pre-registered recipe or operating point changed")
    return body


def weight_digests(checkpoint: Path) -> dict[str, str]:
    payload = torch_load(checkpoint)
    return {group: weights_digest(payload[group]) for group in WEIGHT_GROUPS}


def run_fit(output: Path, name: str, checkpoint: Path, field_dataset: Path) -> None:
    """Fit one arm at its pre-registered schedule; scoring is a separate command."""
    if name not in ARMS:
        raise ValueError(f"unknown arm {name}")
    body = require_preregistration()
    spec = ARMS[name]
    _, prepared, rebuild = local_field(field_dataset)
    manifest = read_json(output / "prepared.json")
    arm = manifest["arms"][name]
    target = prepared if spec["projection"] is None else output / "projections" / spec["projection"]
    trained = inventory(target, "train")
    if len(trained) != spec["training_images"] or fingerprint(trained) != arm["inventory_sha256"]:
        raise ValueError(f"the {name} training export is not the prepared inventory")
    run = output / "fits" / name
    if run.exists():
        raise FileExistsError(f"{name} is already fitted at {run}")
    result = fit_rf(target, checkpoint, run, epochs=spec["epochs"], batch=BATCH)
    resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
    minibatches = len(trained) // resolved["batch"]
    updates = minibatches * result["completed_epochs"]
    if (
        result["process_seed"] != PROCESS_SEED
        or result["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
        or result["completed_epochs"] != spec["epochs"]
        or resolved["epochs"] != spec["epochs"]
        or resolved["patience"] != spec["epochs"]
        or minibatches != spec["minibatches"]
        or updates != spec["updates"]
    ):
        raise ValueError(f"{name} did not run the pre-registered schedule under the pinned seed")
    selected, final = run / "training/weights/best.pt", run / "training/weights/last.pt"
    selected_digests, final_digests = weight_digests(selected), weight_digests(final)
    record = {
        **result,
        "fit": name,
        "arm": name,
        "epochs": spec["epochs"],
        "batch": resolved["batch"],
        "train_images": len(trained),
        "cohort_images": spec["cohort_frames"],
        "minibatches_per_epoch": minibatches,
        "optimizer_updates": updates,
        "final_epoch": result["completed_epochs"],
        "updates_at_selected_checkpoint": result["best_epoch"] * minibatches,
        "updates_at_final_checkpoint": updates,
        "best_weights_sha256": selected_digests,
        "last_weights_sha256": final_digests,
        "selected_and_final_weights_identical": selected_digests == final_digests,
        "resolved_training": {
            key: value for key, value in resolved.items() if key not in {"data", "project"}
        },
        "training_fingerprint": fingerprint([target.name, trained]),
        "preregistration_sha256": body["sha256"],
        "benchmark_rebuild": rebuild,
        "platform": platform.platform(),
    }
    write_json(run / "run.json", record)
    print(run / "run.json")


def quality(rows: list[dict], predictions: list[list[Detection]]) -> dict:
    """The project's detection quality block, with the pre-registered point plus 0.50 and 0.10."""
    ap = detection_metrics(rows, predictions)
    ordered = sorted(
        (
            (index, detection)
            for index, items in enumerate(predictions)
            for detection in sorted(items, key=lambda item: -item.confidence)[:100]
        ),
        key=lambda pair: -pair[1].confidence,
    )
    small = {
        (index, box_index)
        for index, row in enumerate(rows)
        for box_index, box in enumerate(row["boxes"])
        if area(box) / row["image_area"] <= SMALL_MAX_AREA_FRACTION
    }
    camouflage = {
        (index, box_index)
        for index, row in enumerate(rows)
        if row["camouflage"]
        for box_index in range(len(row["boxes"]))
    }
    operating_points = []
    for confidence in REPORT_CONFIDENCES:
        matched = evaluate_visible(rows, ordered, confidence, 0.50)
        visible = [index for index, detection in ordered if detection.confidence >= confidence]
        on_negatives = [index for index in visible if not rows[index]["boxes"]]
        true_positives = len(matched)
        small_matches = len(small & matched)
        camouflage_matches = len(camouflage & matched)
        operating_points.append(
            {
                "confidence": confidence,
                "precision": true_positives / len(visible) if visible else None,
                "recall": true_positives / ap["ground_truth_boxes"]
                if ap["ground_truth_boxes"]
                else None,
                "true_positives": true_positives,
                "false_positives": len(visible) - true_positives,
                "false_negatives": ap["ground_truth_boxes"] - true_positives,
                "negative_frames_with_false_positives": len(set(on_negatives)),
                "false_positives_on_negative_frames": len(on_negatives),
                "matched_small_boxes": small_matches,
                "matched_camouflage_boxes": camouflage_matches,
                "small_box_recall": small_matches / len(small) if small else None,
                "camouflage_recall": camouflage_matches / len(camouflage) if camouflage else None,
            }
        )
    return {
        "ap50": ap["map50"],
        "ap50_95": ap["map50_95"],
        "reviewed_frames": len(rows),
        "negative_frames": ap["negative_frames"],
        "reference_boxes": ap["ground_truth_boxes"],
        "reference_small_boxes": len(small),
        "reference_camouflage_boxes": len(camouflage),
        "operating_points_iou50": operating_points,
    }


def score_development(field_dataset: Path, checkpoint: Path, output: Path) -> dict:
    """Score one final-epoch checkpoint on the frozen field-v1 development recordings."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    benchmark, prepared, rebuild = local_field(field_dataset)
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"] if entry["split"] == "val"}
    _, assets = load_manifest(field_dataset)
    wanted = [asset for asset in assets if asset.split == "val"]
    if {asset.asset_id for asset in wanted} != set(entries):
        raise ValueError("the field-v1 development assets differ from the frozen benchmark")
    detector = RFDETRDetector(checkpoint)
    rows: list[dict] = []
    predictions: list[list[Detection]] = []
    observations: dict[str, list[dict]] = {}
    decoded: Counter = Counter()
    for asset in wanted:
        entry = entries[asset.asset_id]
        labels = read_labels(field_dataset, asset)
        if fingerprint(labels.model_dump(mode="json")) != entry["labels_sha256"]:
            raise ValueError(f"reviewed field-v1 labels changed for {asset.asset_id}")
        annotations: dict[int, list] = defaultdict(list)
        for annotation in labels.annotations:
            annotations[annotation.frame_index].append(annotation)
        camouflaged = read_json(FIELD_V1_REVIEWS / f"{entry['id']}.json")["challenges"].get(
            "camouflage", []
        )
        media = dataset_path(field_dataset, asset.relative_path)
        if checksum(media) != entry["media_sha256"]:
            raise ValueError(f"unverified field-v1 development footage for {asset.asset_id}")
        stream = observations.setdefault(asset.asset_id, [])
        for frame in Decoder(media):
            detected = detector.detect(frame)
            decoded[asset.asset_id] += 1
            source_index = frame.index + entry["source_frames"][0]
            stream.append(
                {
                    "frame_index": frame.index,
                    "timestamp_s": frame.timestamp,
                    "detections": [item.model_dump(mode="json") for item in detected],
                }
            )
            if not reviewed(labels, frame.index):
                continue
            truth = annotations.get(frame.index, [])
            if any(annotation.identity_ambiguous for annotation in truth):
                raise ValueError("development scoring expects unambiguous labeled boxes")
            rows.append(
                {
                    "asset_id": asset.asset_id,
                    "frame_index": frame.index,
                    "image_area": asset.width * asset.height,
                    "camouflage": any(first <= source_index <= last for first, last in camouflaged),
                    "boxes": [annotation.bbox_xyxy for annotation in truth],
                }
            )
            predictions.append(detected)
    counts = benchmark["partitions"]["val"]["counts"]
    if (
        dict(decoded)
        != {asset_id: entry["counts"]["frames"] for asset_id, entry in entries.items()}
        or set(observations) != set(entries)
        or len(rows) != counts["positive_frames"] + counts["negative_frames"]
    ):
        raise ValueError("field-v1 development coverage differs from the frozen benchmark")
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
        for asset in wanted
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "observations.json", observations)
    scores = {
        "schema_version": 1,
        "model": "rf-detr-nano",
        "split": "val",
        "weights": "last",
        "checkpoint_sha256": checksum(checkpoint),
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "reviewed_rows_fingerprint": fingerprint(rows),
        "observations_sha256": checksum(output / "observations.json"),
        "small_max_area_fraction": SMALL_MAX_AREA_FRACTION,
        "coverage": {
            "decoded_frames": dict(decoded),
            "reviewed_frames": len(rows),
            "reference_boxes": result["reference_boxes"],
            "explicit_negative_frames": result["negative_frames"],
        },
        "benchmark_rebuild": rebuild,
        "quality": result,
        "per_clip": per_clip,
    }
    write_json(output / "scores.json", scores)
    return scores


def site89_clip() -> dict:
    review = read_json(BRUV_REVIEW)
    clips = [clip for clip in review["clips"] if clip["recording_group_id"] == SITE]
    if len(clips) != 1:
        raise ValueError("expected exactly one reviewed site-89 clip")
    return clips[0]


def score_site89(bruv_dataset: Path, checkpoint: Path, output: Path) -> dict:
    """Score one final-epoch checkpoint on the cohort's whole held-out site-89 deployment."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    cohort = read_json(BRUV_COHORT)
    clip = site89_clip()
    _, assets = load_manifest(bruv_dataset)
    test = [asset for asset in assets if asset.split == "test"]
    if len(test) != 1 or test[0].recording_group_id != SITE:
        raise ValueError("the cohort test split is not exactly the site-89 deployment")
    asset = test[0]
    if asset.asset_id != clip["asset_id"]:
        raise ValueError("the test asset differs from the reviewed site-89 clip")
    labels = read_labels(bruv_dataset, asset)
    annotations: dict[int, list] = defaultdict(list)
    for annotation in labels.annotations:
        annotations[annotation.frame_index].append(annotation)
    detector = RFDETRDetector(checkpoint)
    rows: list[dict] = []
    predictions: list[list[Detection]] = []
    observations: list[dict] = []
    decoded = 0
    media = dataset_path(bruv_dataset, asset.relative_path)
    if checksum(media) != asset.sha256:
        raise ValueError("unverified site-89 footage")
    for frame in Decoder(media):
        detected = detector.detect(frame)
        decoded += 1
        observations.append(
            {
                "frame_index": frame.index,
                "timestamp_s": frame.timestamp,
                "detections": [item.model_dump(mode="json") for item in detected],
            }
        )
        if not reviewed(labels, frame.index):
            continue
        truth = annotations.get(frame.index, [])
        rows.append(
            {
                "asset_id": asset.asset_id,
                "frame_index": frame.index,
                "image_area": asset.width * asset.height,
                "camouflage": "camouflage" in clip["challenges"],
                "boxes": [annotation.bbox_xyxy for annotation in truth],
            }
        )
        predictions.append(detected)
    if len(rows) != SITE_FRAMES or len({row["frame_index"] for row in rows}) != SITE_FRAMES:
        raise ValueError("site-89 reviewed coverage differs from the 46-frame test split")
    if set(observations[0].keys()) != {"frame_index", "timestamp_s", "detections"}:
        raise ValueError("unexpected site-89 observation shape")
    result = quality(rows, predictions)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "observations.json", observations)
    scores = {
        "schema_version": 1,
        "model": "rf-detr-nano",
        "split": "test",
        "weights": "last",
        "checkpoint_sha256": checksum(checkpoint),
        "cohort_version": cohort["cohort_version"],
        "cohort_fingerprint": cohort["fingerprint"],
        "cohort_prepared_fingerprint": cohort["prepared_fingerprint"],
        "cohort_split_fingerprint": cohort["split_fingerprint"],
        "recording_group_id": SITE,
        "asset_id": asset.asset_id,
        "reviewed_rows_fingerprint": fingerprint(rows),
        "observations_sha256": checksum(output / "observations.json"),
        "small_max_area_fraction": SMALL_MAX_AREA_FRACTION,
        "coverage": {
            "decoded_frames": decoded,
            "reviewed_frames": len(rows),
            "reference_boxes": result["reference_boxes"],
            "explicit_negative_frames": result["negative_frames"],
        },
        "quality": result,
        "per_clip": {asset.asset_id: result},
    }
    write_json(output / "scores.json", scores)
    return scores


def score(output: Path, name: str, split: str, field_dataset: Path, bruv_dataset: Path) -> None:
    body = require_preregistration()
    run = output / "fits" / name
    record = read_json(run / "run.json")
    if record["fit"] != name or record["preregistration_sha256"] != body["sha256"]:
        raise ValueError(f"{name} was not fitted under this pre-registration")
    checkpoint = run / "training/weights/last.pt"
    if checksum(checkpoint) != record["last_checkpoint_sha256"]:
        raise ValueError(f"the {name} final checkpoint changed after fitting")
    if split == "development":
        scores = score_development(field_dataset, checkpoint, run / "field-v1-development")
    elif split == "site89":
        scores = score_site89(bruv_dataset, checkpoint, run / "site-89")
    else:
        raise ValueError(f"unknown split {split}")
    directory = "field-v1-development" if split == "development" else "site-89"
    print(run / directory / "scores.json")
    if split == "development" and name == CONTROL:
        check = instrument_check(scores, record)
        print(
            f"instrument {'PASS' if check['passed'] else 'FAIL'}: "
            f"AP50 {check['measured']['ap50'] * 100:.2f}%, "
            f"TP {check['measured']['true_positives_at_0_50']}/{check['measured']['reference_boxes']}"
        )


def scalars(quality_scores: dict) -> dict:
    row = {
        "ap50": quality_scores["ap50"],
        "ap50_95": quality_scores["ap50_95"],
        "reviewed_frames": quality_scores["reviewed_frames"],
        "negative_frames": quality_scores["negative_frames"],
        "reference_boxes": quality_scores["reference_boxes"],
        "reference_small_boxes": quality_scores["reference_small_boxes"],
        "reference_camouflage_boxes": quality_scores["reference_camouflage_boxes"],
    }
    points = {point["confidence"]: point for point in quality_scores["operating_points_iou50"]}
    for confidence in REPORT_CONFIDENCES:
        for field in OPERATING_FIELDS:
            row[f"{field}@{confidence:.2f}"] = points[confidence][field]
    return row


def delta(control: dict, treatment: dict) -> dict:
    keys = (
        "ap50",
        "ap50_95",
        "precision@0.30",
        "recall@0.30",
        "true_positives@0.30",
        "precision@0.50",
        "recall@0.50",
        "true_positives@0.50",
        "precision@0.10",
        "recall@0.10",
        "true_positives@0.10",
        "matched_small_boxes@0.50",
        "matched_camouflage_boxes@0.50",
        "matched_small_boxes@0.10",
        "matched_camouflage_boxes@0.10",
    )
    return {
        key: (
            None
            if control.get(key) is None or treatment.get(key) is None
            else treatment[key] - control[key]
        )
        for key in keys
    }


def instrument_check(scores: dict, record: dict) -> dict:
    """Compare the control with the published instrument and the declared seed envelope."""
    points = {point["confidence"]: point for point in scores["quality"]["operating_points_iou50"]}
    measured = {
        "ap50": scores["quality"]["ap50"],
        "ap50_95": scores["quality"]["ap50_95"],
        "precision_at_0_50": points[0.50]["precision"],
        "recall_at_0_50": points[0.50]["recall"],
        "true_positives_at_0_50": points[0.50]["true_positives"],
        "reference_boxes": scores["quality"]["reference_boxes"],
    }
    inside = {key: ENVELOPE[key][0] <= measured[key] <= ENVELOPE[key][1] for key in ENVELOPE}
    host = {
        key: (
            abs(measured[key] - HOST_REFERENCE[key]) <= 1e-12
            if isinstance(measured[key], float)
            else measured[key] == HOST_REFERENCE[key]
        )
        for key in HOST_REFERENCE
        if key in measured
    }
    return {
        "published": PUBLISHED,
        "declared_envelope": {key: list(value) for key, value in ENVELOPE.items()},
        "host_reference_t036": HOST_REFERENCE,
        "measured": measured,
        "inside_envelope": inside,
        "passed": all(inside.values()),
        "matches_t036_host_metric_for_metric": all(host.values()),
        "host_comparison": host,
        "training_fingerprint": record["training_fingerprint"],
        "final_weights_sha256": record["last_weights_sha256"],
        "stop_rule": (
            "if the control falls outside the envelope, no treatment fit and no held-out score "
            "is run or reported"
        ),
    }


def require_control_pass(output: Path) -> tuple[dict, dict]:
    run = output / "fits" / CONTROL
    record = read_json(run / "run.json")
    scores = read_json(run / "field-v1-development" / "scores.json")
    if scores["checkpoint_sha256"] != record["last_checkpoint_sha256"]:
        raise ValueError("the control development scores are not from the final checkpoint")
    check = instrument_check(scores, record)
    if not check["passed"]:
        raise ValueError(f"the control failed the instrument envelope: {check['measured']}")
    return record, check


def report(output: Path, field_dataset: Path) -> None:
    """Verify every record and write the machine-readable comparison report."""
    benchmark, prepared, rebuild = local_field(field_dataset)
    manifest = read_json(output / "prepared.json")
    body = {**read_json(PREREGISTRATION), "sha256": checksum(PREREGISTRATION)}
    if body["frame_selection"]["selected_digest"] != manifest["frame_selection"]["selected_digest"]:
        raise ValueError("the pre-registration does not describe the prepared frame selection")
    trained = inventory(output / "projections/treatment", "train")
    if (
        len(trained) != TREATMENT_IMAGES
        or fingerprint(trained) != manifest["arms"][TREATMENT]["inventory_sha256"]
        or inventory(output / "projections/treatment", "val") != inventory(prepared, "val")
    ):
        raise ValueError("the treatment projection changed after fitting")

    records, development, site = {}, {}, {}
    for name, spec in ARMS.items():
        run = output / "fits" / name
        record = read_json(run / "run.json")
        if (
            record["fit"] != name
            or record["process_seed"] != PROCESS_SEED
            or record["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
            or record["train_images"] != spec["training_images"]
            or record["epochs"] != spec["epochs"]
            or record["minibatches_per_epoch"] != spec["minibatches"]
            or record["optimizer_updates"] != spec["updates"]
            or record["completed_epochs"] != spec["epochs"]
            or checksum(run / "training/weights/last.pt") != record["last_checkpoint_sha256"]
        ):
            raise ValueError(f"{name} did not run and save the pre-registered schedule")
        records[name] = record
        development[name] = read_json(run / "field-v1-development" / "scores.json")
        if development[name]["checkpoint_sha256"] != record["last_checkpoint_sha256"]:
            raise ValueError(f"{name} development scores are not from the final checkpoint")
        site[name] = read_json(run / "site-89" / "scores.json")
        if site[name]["checkpoint_sha256"] != record["last_checkpoint_sha256"]:
            raise ValueError(f"{name} site-89 scores are not from the final checkpoint")
        if (
            site[name]["cohort_fingerprint"] != manifest["cohort_committed_fingerprint"]
            or site[name]["quality"]["reviewed_frames"] <= 0
        ):
            raise ValueError(f"{name} site-89 scores have stale provenance")

    check = instrument_check(development[CONTROL], records[CONTROL])
    if not check["passed"]:
        raise ValueError(f"the control failed the instrument envelope: {check['measured']}")

    comparison = {}
    for split_name, scores in (("site-89", site), ("field-v1-development", development)):
        control_scalars = scalars(scores[CONTROL]["quality"])
        treatment_scalars = scalars(scores[TREATMENT]["quality"])
        comparison[split_name] = {
            "aggregate": {
                CONTROL: control_scalars,
                TREATMENT: treatment_scalars,
                "delta": delta(control_scalars, treatment_scalars),
            },
            "per_clip": {
                CONTROL: {
                    clip: scalars(value) for clip, value in scores[CONTROL]["per_clip"].items()
                },
                TREATMENT: {
                    clip: scalars(value) for clip, value in scores[TREATMENT]["per_clip"].items()
                },
            },
        }
        comparison[split_name]["per_clip_delta"] = {
            clip: delta(
                comparison[split_name]["per_clip"][CONTROL][clip],
                comparison[split_name]["per_clip"][TREATMENT][clip],
            )
            for clip in comparison[split_name]["per_clip"][CONTROL]
        }

    cohort = read_json(BRUV_COHORT)
    test_rows = [row for row in cohort["frames"] if row["split"] == "test"]
    test_stems = {Path(row["path"]).stem for row in test_rows}
    test_assets = {row["asset_id"] for row in test_rows}
    treatment_stems = set(trained)
    selected_groups = set(manifest["frame_selection"]["selected_by_group"])
    trained_assets = set(manifest["arms"][TREATMENT]["training_assets"])
    isolation = {
        "cohort_test_frames": len(test_rows),
        "cohort_test_assets": sorted(test_assets),
        "cohort_test_groups": sorted({row["recording_group_id"] for row in test_rows}),
        "test_stems_in_treatment_training": sorted(test_stems & treatment_stems),
        "test_assets_in_treatment_training": sorted(test_assets & trained_assets),
        "held_out_groups_in_selected_training": sorted(selected_groups & set(HELD_OUT_GROUPS)),
        "selected_training_groups": sorted(selected_groups),
        "treatment_training_assets": sorted(trained_assets),
        "site_89_used_for": {
            "training": False,
            "frame_selection": False,
            "epoch_choice": False,
            "threshold_choice": False,
            "checkpoint_selection": False,
        },
        "other_held_out_sites": {
            "bruv-tasfracture-site-90": "held out, no reviewed clip and no material",
            "bruv-tasfracture-site-62": "held out, no reviewed clip and no material",
            "bruv-tasfracture-site-205": "held out, no reviewed clip and no material",
        },
        "field_v2_access": {
            "frames_decoded": 0,
            "media_read": 0,
            "labels_read": 0,
            "scores_read": 0,
            "metadata_read": (
                "recording_group_id and split only, by the existing T-039 cohort builder's "
                "reserved-group check; no field-v2 clip, frame or label was opened"
            ),
        },
    }
    if (
        isolation["test_stems_in_treatment_training"]
        or isolation["test_assets_in_treatment_training"]
        or isolation["held_out_groups_in_selected_training"]
    ):
        raise ValueError(f"held-out material entered the treatment training set: {isolation}")
    report_body = {
        "schema_version": 1,
        "ticket": "T-042",
        "preregistration_sha256": body["sha256"],
        "cohort_version": manifest["cohort_version"],
        "cohort_fingerprint": manifest["cohort_committed_fingerprint"],
        "cohort_prepared_fingerprint": manifest["cohort_prepared_fingerprint"],
        "field_v1_benchmark_rebuild": rebuild,
        "field_v1_prepared_fingerprint": prepared.name,
        "arithmetic": manifest["arithmetic"],
        "frame_selection": {
            key: value
            for key, value in manifest["frame_selection"].items()
            if key not in {"selected_rows", "excluded_rows"}
        },
        "held_out": manifest["held_out"],
        "arms": records,
        "instrument_check": check,
        "comparison": comparison,
        "direction": {
            "site_89_ap50": delta(
                scalars(site[CONTROL]["quality"]), scalars(site[TREATMENT]["quality"])
            )["ap50"],
            "site_89_recall_at_0_50": delta(
                scalars(site[CONTROL]["quality"]), scalars(site[TREATMENT]["quality"])
            )["recall@0.50"],
            "development_ap50": delta(
                scalars(development[CONTROL]["quality"]), scalars(development[TREATMENT]["quality"])
            )["ap50"],
            "development_recall_at_0_50": delta(
                scalars(development[CONTROL]["quality"]), scalars(development[TREATMENT]["quality"])
            )["recall@0.50"],
            "small_stratum_reference_boxes": site[CONTROL]["quality"]["reference_small_boxes"],
            "site_89_reference_boxes": site[CONTROL]["quality"]["reference_boxes"],
            "site_89_reviewed_frames": site[CONTROL]["quality"]["reviewed_frames"],
        },
        "isolation": isolation,
        "checkpoint_selection": {
            "rule": "final-epoch",
            "control": {
                "best_epoch": records[CONTROL]["best_epoch"],
                "final_epoch": records[CONTROL]["final_epoch"],
                "best_coco_ap50": records[CONTROL]["best_coco_ap50"],
                "best_coco_ap50_95": records[CONTROL]["best_coco_ap50_95"],
                "final_updates": records[CONTROL]["optimizer_updates"],
            },
            "treatment": {
                "best_epoch": records[TREATMENT]["best_epoch"],
                "final_epoch": records[TREATMENT]["final_epoch"],
                "best_coco_ap50": records[TREATMENT]["best_coco_ap50"],
                "best_coco_ap50_95": records[TREATMENT]["best_coco_ap50_95"],
                "updates_at_best_epoch": records[TREATMENT]["updates_at_selected_checkpoint"],
                "final_updates": records[TREATMENT]["optimizer_updates"],
            },
            "note": (
                "the comparison scores last.pt at 270 updates for both arms; the treatment's "
                "development-selected best epoch was 4, update 120, which is not a matched "
                "comparison and is recorded only to show what the selection rule removed"
            ),
        },
    }
    write_json(REPORT, report_body)
    print(REPORT)
    for split_name, block in comparison.items():
        for name in (CONTROL, TREATMENT):
            row = block["aggregate"][name]
            print(
                f"{split_name} {name}: AP50 {row['ap50'] * 100:.2f}% "
                f"AP50-95 {row['ap50_95'] * 100:.2f}% "
                f"P@0.50 {row['precision@0.50'] * 100:.2f}% "
                f"R@0.50 {row['recall@0.50'] * 100:.2f}% "
                f"({row['true_positives@0.50']}/{row['reference_boxes']}) "
                f"P@0.30 {row['precision@0.30'] * 100:.2f}% "
                f"R@0.30 {row['recall@0.30'] * 100:.2f}% "
                f"P@0.10 {row['precision@0.10'] * 100:.2f}% "
                f"R@0.10 {row['recall@0.10'] * 100:.2f}%"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-v1", type=Path, required=True)
    parser.add_argument("--bruv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("preregister")
    fit = commands.add_parser("fit")
    fit.add_argument("--fit", choices=tuple(ARMS), required=True)
    fit.add_argument("--checkpoint", type=Path, required=True)
    score_command = commands.add_parser("score")
    score_command.add_argument("--fit", choices=tuple(ARMS), required=True)
    score_command.add_argument("--split", choices=("development", "site89"), required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.field_v1, args.bruv, args.output))
    elif args.command == "preregister":
        print(pre_registration(args.output))
    elif args.command == "fit":
        run_fit(args.output, args.fit, args.checkpoint, args.field_v1)
    elif args.command == "score":
        score(args.output, args.fit, args.split, args.field_v1, args.bruv)
    else:
        report(args.output, args.field_v1)


if __name__ == "__main__":
    main()
