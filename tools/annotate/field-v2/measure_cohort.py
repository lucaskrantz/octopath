"""Measure whether the T-035 training cohort lifts the reserved field-v2 test gates.

Two arms run the frozen video-only RF-DETR Nano recipe under one matched optimizer-update budget
of 270 updates, and each arm is scored at the checkpoint saved at the end of its own schedule
(the T-021 final-epoch rule). The control arm trains on the field-v1 prepared export unchanged:
37 images, 30 epochs of 9 minibatches. The treatment arm trains on the T-035 cohort's admitted
video frames plus the control's 37 images, chosen so that ``images // 4`` divides 270 exactly:
179 cohort frames + 37 control images = 216 images, 54 minibatches per epoch, 5 epochs, 270
updates. The 179 frames come from a pre-registered, test-blind selection rule (proportional
allocation per admitted recording group with an even stride inside each group), stated in
``verification/cohort-arm-preregistration.json`` and committed before any field-v2 frame is
scored.

The control must reproduce the published field-v1 development instrument (AP50 71.08%, AP50-95
50.93%, precision 93.22%, recall 110/208 at confidence 0.50) before the reserved field-v2 split is
read. The operating point is pre-registered too, and the scoring commands refuse to run without
it. field-v2 carries zero explicit negatives, so no empty-frame false-positive rate is reported on
it, and its single ``static`` group is a wholly occluded and truncated macro track whose per-clip
AP is a fixed-camera presence read, not static-camera evidence (T-038's caveat).
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import cv2
import yaml

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
FIELD_V1 = PACK.parent / "field-v1"
sys.path.insert(0, str(FIELD_V1))

from ablate_seed_variance import torch_load, weights_digest  # noqa: E402
from compare_detectors import (  # noqa: E402
    CONFIDENCE_LEVELS,
    CPU_THREADS,
    RF_PRETRAINED_SHA256,
    RF_TRAINING,
    SMALL_MAX_AREA_FRACTION,
    RFDETRDetector,
    fit_rf,
    quality,
)
from track_audit import score_clip  # noqa: E402

from octopus.config import PipelineConfig, load_config  # noqa: E402
from octopus.datasets.acquire import image_perceptual_hash  # noqa: E402
from octopus.datasets.manifest import Asset, load_manifest, read_labels, reviewed  # noqa: E402
from octopus.datasets.split import prepared_path  # noqa: E402
from octopus.evaluation.tracking import mot_metrics  # noqa: E402
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json  # noqa: E402
from octopus.types import Detection  # noqa: E402
from octopus.video.decode import Decoder  # noqa: E402

T021_REPORT = FIELD_V1 / "verification/checkpoint-selection-report.json"
V1_SPLIT = FIELD_V1 / "verification/split.json"
TRACKING_EVIDENCE = FIELD_V1 / "tracking-audit-points.json"
COHORT_MANIFEST = PACK.parent / "cohort-training-v1" / "verification" / "cohort.json"
V2_BENCHMARK = PACK / "verification/benchmark.json"
V2_SPLIT = PACK / "verification" / "split.json"
PREREGISTRATION = PACK / "verification" / "cohort-arm-preregistration.json"
REPORT = PACK / "verification" / "cohort-arm-report.json"

CONTROL = "video-only"
TREATMENT = "video-plus-cohort"
BATCH = RF_TRAINING["batch_size"]
PROCESS_SEED = RF_TRAINING["seed"]
MATCHED_UPDATES = 270
CONTROL_IMAGES = 37
TREATMENT_IMAGES = 216
TREATMENT_COHORT_FRAMES = 179
CAMERA_POLICY = "auto"
TRACKER = "bytetrack"
WEIGHT_GROUPS = ("model", "train_model", "ema")
PRIMARY_CONFIDENCE = 0.50
REPORT_CONFIDENCES = CONFIDENCE_LEVELS
MATCH_IOU = 0.50
NEAR_DUPLICATE_BITS = 5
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

# The published video-only development instrument the control must reproduce before the reserved
# split is read. Values are the ones T-027 and T-021 published.
INSTRUMENT = {
    "ap50": 0.7107655906852971,
    "ap50_95": 0.5092534475468926,
    "precision_at_0_50": 0.9322033898305084,
    "recall_at_0_50": 0.5288461538461539,
    "true_positives_at_0_50": 110,
    "reference_boxes": 208,
}
INSTRUMENT_DISPLAY = {
    "ap50": "71.08",
    "ap50_95": "50.93",
    "precision_at_0_50": "93.22",
    "recall_at_0_50": "52.88",
}

ARMS = {
    CONTROL: {
        "projection": None,
        "training_images": CONTROL_IMAGES,
        "epochs": 30,
        "minibatches": 9,
        "updates": 270,
    },
    TREATMENT: {
        "projection": "treatment",
        "training_images": TREATMENT_IMAGES,
        "epochs": 5,
        "minibatches": 54,
        "updates": 270,
    },
}


PLATFORM_MANIFEST_KEYS = {
    "split_fingerprint",
    "prepared_fingerprint",
    "fingerprint",
    "duplicate_check",
}


def structural(manifest: dict) -> dict:
    """A benchmark manifest without the fields that hash the host's decoded pixels."""
    body = {key: value for key, value in manifest.items() if key not in PLATFORM_MANIFEST_KEYS}
    body["clips"] = [
        {key: value for key, value in clip.items() if key != "media_sha256"}
        for clip in manifest["clips"]
    ]
    return body


def local_benchmark(
    dataset: Path, committed_path: Path, split_path: Path
) -> tuple[dict, Path, dict]:
    """A rebuilt benchmark that keeps every clip, range, label and split but local pixel hashes.

    The committed manifests hash losslessly re-encoded decoded pixels, which differ between the
    host that froze them (Apple M3) and this Linux x86-64 host by about one grey level, so the
    media and prepared fingerprints cannot match. Everything a measurement depends on is required
    to match: the clip list, source frame ranges, label fingerprints, split assignments, camera
    modes, counts, partitions, forecast configuration and review hashes.
    """
    committed = read_json(committed_path)
    local = read_json(dataset / "manifests/benchmark.json")
    if structural(local) != structural(committed):
        raise ValueError(f"the local rebuild is not structurally {committed_path.name}")
    committed_split = read_json(split_path)
    local_split = read_json(dataset / "manifests/split.json")
    assignment = {
        asset_id: (group, part)
        for asset_id, (group, part, _) in local_split["assets"].items()
    }
    if assignment != {
        asset_id: (group, part)
        for asset_id, (group, part, _) in committed_split["assets"].items()
    }:
        raise ValueError("the local rebuild moved a recording group between splits")
    for key in ("assignment", "sampling_hz", "schema_version"):
        if local_split.get(key) != committed_split.get(key):
            raise ValueError(f"the local rebuild changed the split's {key}")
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
        "committed_duplicate_check": committed.get("duplicate_check"),
        "local_duplicate_check": local.get("duplicate_check"),
        "clips_ranges_labels_splits_identical": True,
        "divergent_fields": sorted(
            key
            for key, left, right in (
                ("split_fingerprint", committed["split_fingerprint"], local["split_fingerprint"]),
                (
                    "prepared_fingerprint",
                    committed["prepared_fingerprint"],
                    local["prepared_fingerprint"],
                ),
                ("benchmark_fingerprint", committed["fingerprint"], local["fingerprint"]),
            )
            if left != right
        ),
        "divergence_cause": (
            "the committed manifests hash decoded-pixel evidence: review-pack frame hashes, "
            "lossless FFV1 excerpt media hashes and their derived split/prepared/benchmark "
            "fingerprints. This host's PyAV FFmpeg YUV->BGR conversion differs from the freezing "
            "host's by a median of one grey level, so those pixel hashes differ while every clip, "
            "source frame range, label fingerprint, split assignment and count is identical."
        ),
        "local_rebuild_record": read_json(sidecar) if sidecar.is_file() else None,
    }
    return local, prepared, record


def frozen_field_v1(dataset: Path) -> tuple[dict, Path, dict]:
    return local_benchmark(dataset, FIELD_V1 / "verification/benchmark.json", V1_SPLIT)


def frozen_field_v2(dataset: Path) -> tuple[dict, Path, dict]:
    return local_benchmark(dataset, V2_BENCHMARK, V2_SPLIT)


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


def training_fingerprint(root: Path) -> str:
    """The inventory hash T-021 published for the control's training export."""
    return fingerprint([root.name, inventory(root, "train")])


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
    return [frames[position] for position in positions]


def select_frames(cohort: dict, benchmark_v2: dict) -> dict:
    """Pick the treatment arm's cohort frames by the pre-registered rule.

    The rule never reads field-v2: it depends only on the T-035 cohort manifest, the arithmetic
    of the matched update budget and the recording-group proportions. The overlap check records
    which field-v2 groups the cohort already covers, because T-035 landed before field-v2 and
    trained on one of its development groups.
    """
    video_assets = {
        asset
        for group in cohort["groups"]
        if "video" in group["media_types"]
        for asset in group["assets"]
    }
    frames_by_group: dict[str, list[dict]] = defaultdict(list)
    for row in cohort["frames"]:
        if row["asset_id"] in video_assets:
            frames_by_group[row["recording_group_id"]].append(row)
    for rows in frames_by_group.values():
        rows.sort(key=lambda row: (row["asset_id"], row["frame_index"]))
    counts = {name: len(rows) for name, rows in sorted(frames_by_group.items())}
    if sum(counts.values()) != cohort["counts"]["admitted_video_frames"]:
        raise ValueError("cohort video frames do not match the frozen count")
    allocation = allocate(counts, TREATMENT_COHORT_FRAMES)
    selected = []
    for name in sorted(frames_by_group):
        selected.extend(stride(frames_by_group[name], allocation[name]))
    if len(selected) != TREATMENT_COHORT_FRAMES or len({row["path"] for row in selected}) != len(
        selected
    ):
        raise ValueError("the treatment frame selection is not a unique 179-frame set")

    reserved = {
        entry["recording_group_id"]: entry["split"] for entry in benchmark_v2["clips"]
    }
    selected_paths = {row["path"] for row in selected}
    selected_by_group = Counter(row["recording_group_id"] for row in selected)
    per_asset = Counter(row["asset_id"] for row in selected)
    return {
        "rule": (
            "Proportional largest-remainder allocation of 179 frames across the cohort's five "
            "admitted video recording groups by their frozen prepared frame counts, then an even "
            "index stride rounded to the nearest integer inside each group's frames ordered by "
            "(asset_id, frame_index). No field-v2 frame, score or metadata informed the rule."
        ),
        "available_video_frames": sum(counts.values()),
        "available_by_group": counts,
        "allocation_by_group": allocation,
        "selected_frames": len(selected),
        "selected_by_group": dict(sorted(selected_by_group.items())),
        "selected_by_asset": dict(sorted(per_asset.items())),
        "excluded_video_frames": sum(counts.values()) - len(selected),
        "excluded_reason": (
            "The matched 270-update budget requires images // 4 to divide 270; the largest count "
            "at most the cohort's 213 video frames plus the control's 37 is 216 images "
            "(54 minibatches x 5 epochs). 34 admitted video frames and all 17 still observations "
            "do not fit that arithmetic and are excluded by it, not by any measured performance."
        ),
        "still_observations_available": cohort["counts"]["admitted_still_observations"],
        "still_observations_used": 0,
        "selected_rows": [
            {
                "asset_id": row["asset_id"],
                "recording_group_id": row["recording_group_id"],
                "frame_index": row["frame_index"],
                "path": row["path"],
            }
            for row in selected
        ],
        "cohort_groups_reserved_in_field_v2": {
            name: reserved[name] for name in sorted(selected_by_group) if name in reserved
        },
        "cohort_frames_in_field_v2_development": sum(
            selected_by_group[name] for name, split in reserved.items() if split == "val"
        ),
        "excluded_rows": [
            {
                "asset_id": row["asset_id"],
                "recording_group_id": row["recording_group_id"],
                "frame_index": row["frame_index"],
                "path": row["path"],
            }
            for rows in frames_by_group.values()
            for row in rows
            if row["path"] not in selected_paths
        ],
    }


def prepare(output: Path, v1_dataset: Path, v2_dataset: Path, cohort_dataset: Path) -> dict:
    """Build the treatment projection and freeze both arm inventories."""
    v1_benchmark, prepared, v1_rebuild = frozen_field_v1(v1_dataset)
    v2_benchmark, v2_prepared, v2_rebuild = frozen_field_v2(v2_dataset)
    cohort = read_json(COHORT_MANIFEST)
    local_cohort = read_json(cohort_dataset / "manifests/cohort.json")
    for key in (
        "cohort_version",
        "sampling_hz",
        "counts",
        "groups",
        "frames",
        "camera_modes",
        "group_accounting",
        "reserved_groups",
        "box_provenance",
        "overlay_handling",
        "reviewer",
        "reviewed_on",
        "review_record_sha256",
    ):
        if local_cohort.get(key) != cohort.get(key):
            raise ValueError(f"the rebuilt cohort differs from the frozen cohort at {key}")
    cohort_sidecar = cohort_dataset / "manifests" / "local-rebuild.json"
    if prepared.name != v1_benchmark["prepared_fingerprint"]:
        raise ValueError("expected the frozen field-v1 prepared export")
    control = inventory(prepared, "train")
    development = inventory(prepared, "val")
    if len(control) != CONTROL_IMAGES or len(development) != 23:
        raise ValueError("expected the field-v1 prepared 37/23 export")

    selection = select_frames(cohort, v2_benchmark)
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
    cohort_prepared = cohort_dataset / "processed" / local_cohort["prepared_fingerprint"]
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
        raise ValueError("the treatment projection does not hold 216 images")
    for stem, hashes in control.items():
        if trained[stem] != hashes:
            raise ValueError("the treatment arm did not copy the control images byte for byte")
    if inventory(projection, "val") != development:
        raise ValueError("the treatment arm's development export changed")

    selected_assets = {row["asset_id"] for row in selection["selected_rows"]}
    test_assets = {entry["asset_id"] for entry in v2_benchmark["clips"] if entry["split"] == "test"}
    test_groups = {
        entry["recording_group_id"]
        for entry in v2_benchmark["clips"]
        if entry["split"] == "test"
    }
    trained_assets = selected_assets | {"furvus-eyebrow-01"}
    trained_groups = {row["recording_group_id"] for row in selection["selected_rows"]} | {
        "furvus-tci-ethogram-pilot"
    }
    if trained_assets & test_assets or trained_groups & test_groups:
        raise ValueError("a reserved field-v2 test group entered the treatment training set")

    manifest = {
        "schema_version": 1,
        "ticket": "T-036",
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
                "training_assets": sorted(trained_assets),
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
                "epochs": ARMS[CONTROL]["epochs"],
                "updates": (len(control) // BATCH) * ARMS[CONTROL]["epochs"],
            },
            TREATMENT: {
                "images": len(trained),
                "minibatches": len(trained) // BATCH,
                "epochs": ARMS[TREATMENT]["epochs"],
                "updates": (len(trained) // BATCH) * ARMS[TREATMENT]["epochs"],
                "derivation": (
                    "216 // 4 = 54 minibatches per epoch and 270 / 54 = 5 epochs, so the "
                    "treatment arm spends exactly the control's 270 optimizer updates; the "
                    "largest image count at most 213 cohort video frames + 37 control images that "
                    "satisfies images // 4 | 270 is 216 (219 would also give 54 minibatches but "
                    "spend three images per epoch that the loader drops)"
                ),
            },
        },
        "frame_selection": selection,
        "field_v1_prepared_fingerprint": prepared.name,
        "field_v1_training_fingerprint": training_fingerprint(prepared),
        "field_v2_prepared_fingerprint": v2_prepared.name,
        "field_v2_benchmark_fingerprint": v2_benchmark["fingerprint"],
        "field_v2_split_fingerprint": v2_benchmark["split_fingerprint"],
        "field_v1_benchmark_fingerprint": v1_benchmark["fingerprint"],
        "benchmark_rebuilds": {"field_v1": v1_rebuild, "field_v2": v2_rebuild},
        "cohort_rebuild": {
            "committed_fingerprint": cohort["fingerprint"],
            "local_fingerprint": local_cohort["fingerprint"],
            "local_prepared_fingerprint": local_cohort["prepared_fingerprint"],
            "committed_prepared_fingerprint": cohort["prepared_fingerprint"],
            "frames_counts_groups_identical": True,
            "local_rebuild_record": read_json(cohort_sidecar)
            if cohort_sidecar.is_file()
            else None,
        },
    }
    write_json(output / "prepared.json", manifest)
    return manifest


def preregistration(name: str) -> dict:
    """Load the pre-registration and require it to describe this arm exactly."""
    if not PREREGISTRATION.is_file():
        raise ValueError("the operating point must be pre-registered before any run")
    body = {**read_json(PREREGISTRATION), "sha256": checksum(PREREGISTRATION)}
    expected = body["schedule"][name]
    spec = ARMS[name]
    if (
        expected["epochs"] != spec["epochs"]
        or expected["minibatches_per_epoch"] != spec["minibatches"]
        or expected["training_images"] != spec["training_images"]
        or expected["optimizer_updates"] != spec["updates"]
        or expected["batch"] != BATCH
        or body["recipe"]["process_seed"] != PROCESS_SEED
        or body["recipe"]["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
        or body["operating_point"]["confidence"] != PRIMARY_CONFIDENCE
        or body["operating_point"]["match_iou"] != MATCH_IOU
        or body["tracking"]["camera_policy"] != CAMERA_POLICY
    ):
        raise ValueError(f"the pre-registered recipe does not match the {name} arm")
    return body


def weight_digests(checkpoint: Path) -> dict[str, str]:
    payload = torch_load(checkpoint)
    return {group: weights_digest(payload[group]) for group in WEIGHT_GROUPS}


def run_fit(output: Path, name: str, checkpoint: Path, v1_dataset: Path) -> None:
    """Fit one arm at its pre-registered schedule and score the field-v1 development split."""
    if name not in ARMS:
        raise ValueError(f"unknown arm {name}")
    body = preregistration(name)
    spec = ARMS[name]
    v1_benchmark, prepared, v1_rebuild = frozen_field_v1(v1_dataset)
    manifest = read_json(output / "prepared.json")
    arm = manifest["arms"][name]
    if spec["minibatches"] * spec["epochs"] != MATCHED_UPDATES:
        raise ValueError(f"{name} does not carry the matched optimizer-update budget")
    target = (
        prepared if spec["projection"] is None else output / "projections" / spec["projection"]
    )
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
        "benchmark_fingerprint": v1_benchmark["fingerprint"],
        "split_fingerprint": v1_benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "training_fingerprint": training_fingerprint(target),
        "preregistration_sha256": body["sha256"],
        "benchmark_rebuild": v1_rebuild,
    }
    score_split(
        v1_dataset,
        v1_benchmark,
        prepared,
        FIELD_V1 / "reviews",
        final,
        run / "field-v1-development",
        "val",
    )
    development = read_json(run / "field-v1-development/scores.json")
    if name == CONTROL:
        record["instrument_check"] = instrument_check(development, record, prepared)
    write_json(run / "run.json", record)
    print(run / "run.json")


def instrument_check(scores: dict, fit_record: dict, prepared: Path) -> dict:
    """Require the control to reproduce the published field-v1 development instrument."""
    published = read_json(T021_REPORT)["development"]["video-only-matched-30"]["final-epoch"]
    operating = {
        point["confidence"]: point for point in scores["quality"]["operating_points_iou50"]
    }
    measured = {
        "ap50": scores["quality"]["ap50"],
        "ap50_95": scores["quality"]["ap50_95"],
        "precision_at_0_50": operating[0.50]["precision"],
        "recall_at_0_50": operating[0.50]["recall"],
        "true_positives_at_0_50": operating[0.50]["true_positives"],
        "reference_boxes": scores["quality"]["reference_boxes"],
    }
    display = {
        "ap50": f"{measured['ap50'] * 100:.2f}",
        "ap50_95": f"{measured['ap50_95'] * 100:.2f}",
        "precision_at_0_50": f"{measured['precision_at_0_50'] * 100:.2f}",
        "recall_at_0_50": f"{measured['recall_at_0_50'] * 100:.2f}",
    }
    check = {
        "reference_report": str(T021_REPORT.relative_to(PROJECT)),
        "reference_fit": "video-only-matched-30",
        "reference_rule": "final-epoch",
        "published": INSTRUMENT,
        "published_display": INSTRUMENT_DISPLAY,
        "measured": measured,
        "measured_display": display,
        "reproduced_at_published_precision": {
            key: display[key] == INSTRUMENT_DISPLAY[key] for key in INSTRUMENT_DISPLAY
        },
        "identical_matched_counts": (
            measured["true_positives_at_0_50"] == INSTRUMENT["true_positives_at_0_50"]
            and measured["reference_boxes"] == INSTRUMENT["reference_boxes"]
        ),
        "same_quality_as_t021": scores["quality"] == published["quality"],
        "same_per_clip_as_t021": scores["per_clip"] == published["per_clip"],
        "same_observations_as_t021": scores["observations_sha256"]
        == published["observations_sha256"],
        "same_reviewed_rows_as_t021": scores["reviewed_rows_fingerprint"]
        == read_json(T021_REPORT)["reviewed_video_rows_fingerprint"],
        "same_weights_as_t021": fit_record["last_weights_sha256"]
        == read_json(T021_REPORT)["fits"]["video-only-matched-30"]["last_weights_sha256"],
        "same_training_fingerprint_as_t021": fit_record["training_fingerprint"]
        == read_json(T021_REPORT)["fits"]["video-only-matched-30"]["training_fingerprint"],
        "training_fingerprint": training_fingerprint(prepared),
        "pass_rule": (
            "the published matched counts must be identical (110/208) and AP50, AP50-95, "
            "precision and recall must reproduce the published values at their published "
            "precision (71.08%, 50.93%, 93.22%, 52.88%)"
        ),
        "cross_platform_note": (
            "the published control was fitted on an Apple M3; this run is on Linux x86-64, so "
            "exact weight-digest equality is recorded rather than required and the pass rule is "
            "stated at the published metric precision"
        ),
    }
    if not (
        check["identical_matched_counts"]
        and all(check["reproduced_at_published_precision"].values())
    ):
        raise ValueError(f"the control did not reproduce the published instrument: {check}")
    return check


def final_checkpoint(output: Path, name: str) -> tuple[Path, dict]:
    run = output / "fits" / name
    record = read_json(run / "run.json")
    checkpoint = run / "training/weights/last.pt"
    if checksum(checkpoint) != record["last_checkpoint_sha256"]:
        raise ValueError(f"the {name} checkpoint changed after fitting")
    return checkpoint, record


def score_split(
    dataset: Path,
    benchmark: dict,
    prepared: Path,
    reviews: Path,
    checkpoint: Path,
    output: Path,
    split: str,
) -> dict:
    """Score one final-epoch checkpoint on a frozen benchmark partition's reviewed frames."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"] if entry["split"] == split}
    _, assets = load_manifest(dataset)
    wanted = [asset for asset in assets if asset.split == split]
    if {asset.asset_id for asset in wanted} != set(entries):
        raise ValueError(f"the {split} assets differ from the frozen field-v2 benchmark")
    detector = RFDETRDetector(checkpoint)
    rows: list[dict] = []
    predictions: list[list[Detection]] = []
    observations: dict[str, list[dict]] = {}
    decoded: Counter = Counter()
    for asset in wanted:
        entry = entries[asset.asset_id]
        labels = read_labels(dataset, asset)
        if fingerprint(labels.model_dump(mode="json")) != entry["labels_sha256"]:
            raise ValueError(f"reviewed labels changed for {asset.asset_id}")
        annotations: dict[int, list] = {}
        for annotation in labels.annotations:
            annotations.setdefault(annotation.frame_index, []).append(annotation)
        camouflaged = read_json(reviews / f"{entry['id']}.json")["challenges"].get(
            "camouflage", []
        )
        media = dataset_path(dataset, asset.relative_path)
        if checksum(media) != entry["media_sha256"]:
            raise ValueError(f"unverified field-v2 footage for {asset.asset_id}")
        stream = observations.setdefault(asset.asset_id, [])
        for frame in Decoder(media):
            detected = detector.detect(frame)
            decoded[asset.asset_id] += 1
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
            if any(annotation.identity_ambiguous for annotation in truth):
                raise ValueError("field-v2 reviewed frames carry no identity-ambiguous boxes")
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
    counts = benchmark["partitions"][split]["counts"]
    if (
        dict(decoded) != {asset_id: entry["counts"]["frames"] for asset_id, entry in entries.items()}
        or set(observations) != set(entries)
        or len(rows) != counts["positive_frames"] + counts["negative_frames"]
    ):
        raise ValueError(f"field-v2 {split} coverage differs from the frozen benchmark")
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
        "split": split,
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
        "quality": result,
        "per_clip": per_clip,
    }
    write_json(output / "scores.json", scores)
    return scores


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


def detection_delta(control: dict, treatment: dict) -> dict:
    keys = (
        "ap50",
        "ap50_95",
        "precision@0.50",
        "recall@0.50",
        "true_positives@0.50",
        "matched_small_boxes@0.50",
        "matched_camouflage_boxes@0.50",
        "precision@0.10",
        "recall@0.10",
        "true_positives@0.10",
        "matched_small_boxes@0.10",
        "matched_camouflage_boxes@0.10",
    )
    return {
        key: (
            None
            if control[key] is None or treatment[key] is None
            else treatment[key] - control[key]
        )
        for key in keys
    }


def replay_test(
    dataset: Path, checkpoint: Path, output: Path, benchmark: dict, prepared: Path
) -> dict:
    """Replay ByteTrack on a reserved partition under the pre-registered camera rule."""
    config = load_config(
        PipelineConfig, Path("configs/pipeline.yaml"), {"detector": {"device": "cpu"}}
    )
    if config.tracker.backend != TRACKER:
        raise ValueError("expected the audited ByteTrack backend")
    detector = RFDETRDetector(checkpoint, config.detector.confidence)
    evidence = read_json(TRACKING_EVIDENCE)
    _, assets = load_manifest(dataset)
    test = [asset for asset in assets if asset.split == "test"]
    evidence = {
        **evidence,
        "selected_camera_modes": {
            **evidence["selected_camera_modes"],
            **{asset.asset_id: CAMERA_POLICY for asset in test},
        },
    }
    clips, sequences = {}, {}
    for asset in test:
        summary, scores, _ = score_clip(dataset, asset, config, detector, evidence)
        entry = summary["tracking"][CAMERA_POLICY][TRACKER]
        clips[asset.asset_id] = {
            "recording_group": asset.recording_group_id,
            "recorded_camera_mode": asset.camera_mode,
            "decoded_frames": summary["decoded_frames"],
            "reviewed_frames": summary["reviewed_frames"],
            "camera_policy": CAMERA_POLICY,
            "camera_state_counts": summary["camera"][CAMERA_POLICY]["state_counts"],
            "camera_reference_changes": summary["camera"][CAMERA_POLICY]["reference_changes"],
            "detector_observations_fingerprint": summary["detector_observations_fingerprint"],
            "metrics": entry["metrics"],
            "matched_instances": entry["forecast_history"]["matched_instances"],
            "reference_instances": entry["forecast_history"]["reference_instances"],
            "matched_forecast_ready_histories": entry["forecast_history"]["matched_history_ready"],
        }
        sequences[asset.asset_id] = scores[(CAMERA_POLICY, TRACKER)].mot
    replay = {
        "schema_version": 1,
        "weights": "last",
        "checkpoint_sha256": checksum(checkpoint),
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "camera_policy": CAMERA_POLICY,
        "tracker": config.tracker.model_dump(mode="json"),
        "clips": clips,
        "all_clips": {
            "metrics": mot_metrics(sequences),
            "matched_instances": sum(c["matched_instances"] for c in clips.values()),
            "reference_instances": sum(c["reference_instances"] for c in clips.values()),
            "matched_forecast_ready_histories": sum(
                c["matched_forecast_ready_histories"] for c in clips.values()
            ),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "replay.json", replay)
    return replay


def duplicate_check(training_root: Path, test_hashes: list[str], test_phashes: list[int]) -> dict:
    images = sorted((training_root / "images/train").glob("*.jpg"))
    pixels = [cv2.imread(str(path)) for path in images]
    if any(image is None for image in pixels):
        raise ValueError("cannot read a training image for the duplicate check")
    train_hashes = {sha256(image.tobytes()).hexdigest() for image in pixels}
    train_phashes = [image_perceptual_hash(image) for image in pixels]
    if train_hashes & set(test_hashes):
        raise ValueError("a reserved field-v2 test frame duplicates a training image")
    closest = min((a ^ b).bit_count() for a in train_phashes for b in test_phashes)
    if closest <= NEAR_DUPLICATE_BITS:
        raise ValueError("a test frame is perceptually close to a training image")
    return {
        "training_images": len(images),
        "test_frames": len(test_phashes),
        "exact_duplicate_frames": 0,
        "near_duplicates_at_five_bits": 0,
        "minimum_cross_split_perceptual_distance": closest,
        "perceptual_rejection_distance": NEAR_DUPLICATE_BITS,
        "method": (
            "exact decoded-pixel SHA-256 and 64-bit perceptual hash of every training image "
            "against every decoded field-v2 test frame"
        ),
    }


def rights_check(dataset: Path, assets: list[Asset]) -> dict:
    sources, _ = load_manifest(dataset)
    by_source = {source.source_id: source for source in sources}
    records = {}
    for asset in assets:
        source = by_source[asset.source_id]
        permitted = sorted(source.permitted_uses)
        verified = (
            asset.license_status == "verified"
            and source.status == "verified"
            and "evaluation" in permitted
            and bool(source.license)
            and bool(source.version)
        )
        if not verified:
            raise ValueError(f"reserved field-v2 footage lacks evaluation rights: {asset.asset_id}")
        records[asset.asset_id] = {
            "recording_group_id": asset.recording_group_id,
            "source_id": source.source_id,
            "license": source.license,
            "version": source.version,
            "permitted_uses": permitted,
            "evaluation_permitted": True,
            "annotation_status": asset.annotation_status,
            "media_sha256": asset.sha256,
        }
    return records


def test_hashes(dataset: Path, benchmark: dict) -> tuple[list[str], list[int], int]:
    _, assets = load_manifest(dataset)
    test = [asset for asset in assets if asset.split == "test"]
    hashes, phashes = [], []
    for asset in test:
        for frame in Decoder(dataset_path(dataset, asset.relative_path)):
            hashes.append(sha256(frame.image.tobytes()).hexdigest())
            phashes.append(image_perceptual_hash(frame.image))
    expected = benchmark["partitions"]["test"]["counts"]["frames"]
    if len(hashes) != expected:
        raise ValueError("decoded test frames differ from the frozen benchmark")
    return hashes, phashes, len(test)


def split_reservation(output: Path, v2_dataset: Path, v2_benchmark: dict) -> dict:
    """Show the reserved field-v2 test groups supplied no training, selection or tuning input."""
    manifest = read_json(output / "prepared.json")
    v2_split = read_json(V2_SPLIT)["assets"]
    v1_split = read_json(V1_SPLIT)["assets"]
    parts: dict[str, set[str]] = defaultdict(set)
    groups: dict[str, set[str]] = defaultdict(set)
    for asset_id, (group, part, _) in v2_split.items():
        parts[part].add(asset_id)
        groups[part].add(group)
    test_assets, test_groups = parts["test"], groups["test"]
    if {
        entry["asset_id"] for entry in v2_benchmark["clips"] if entry["split"] == "test"
    } != test_assets:
        raise ValueError("the field-v2 test clips differ from the frozen split")
    records = {}
    for name, arm in manifest["arms"].items():
        assets = set(arm["training_assets"])
        recording_groups = set(arm["training_recording_groups"])
        records[name] = {
            "training_images": arm["training_images"],
            "training_assets": sorted(assets),
            "training_recording_groups": sorted(recording_groups),
            "test_assets_in_training": sorted(assets & test_assets),
            "test_recording_groups_in_training": sorted(recording_groups & test_groups),
            "development_images_for_checkpoint_selection": arm[
                "development_images_for_checkpoint_selection"
            ],
        }
        if assets & test_assets or recording_groups & test_groups:
            raise ValueError(f"the {name} arm trained on a reserved field-v2 test group")
    return {
        **records,
        "reserved_test_assets": sorted(test_assets),
        "reserved_test_recording_groups": sorted(test_groups),
        "checkpoint_selection_assets": sorted(
            asset_id for asset_id, (_, part, _) in v1_split.items() if part == "val"
        ),
        "test_frames_decoded_before_preregistration": 0,
        "epoch_choice": (
            "fixed by the pre-registered matched-update arithmetic (270 / 54 = 5), not by any "
            "measured validation performance"
        ),
        "threshold_choice": (
            "fixed by the pre-registered operating point and the configured 0.50 and 0.10 "
            "confidence levels, not by any test frame"
        ),
        "camera_policy_choice": (
            f"{CAMERA_POLICY}: the pipeline's clip-independent default, pre-registered before the "
            "first reserved-test inference pass"
        ),
        "trainer_dataset_descriptor": (
            "the pinned trainer reads images/train for the fit and images/val for its own "
            "checkpoint selection; images/test is never read by either arm"
        ),
    }


def reviewed_rows(
    dataset: Path, benchmark: dict, reviews: Path, split: str
) -> tuple[list[dict], dict, dict[str, Asset]]:
    """Rebuild the reviewed rows without inference, to check a scored file's row fingerprint."""
    _, assets = load_manifest(dataset)
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"] if entry["split"] == split}
    wanted = {asset.asset_id: asset for asset in assets if asset.split == split}
    rows = []
    for asset in (asset for asset in assets if asset.split == split):
        entry = entries[asset.asset_id]
        labels = read_labels(dataset, asset)
        annotations: dict[int, list] = {}
        for annotation in labels.annotations:
            annotations.setdefault(annotation.frame_index, []).append(annotation)
        camouflaged = read_json(reviews / f"{entry['id']}.json")["challenges"].get(
            "camouflage", []
        )
        reviewed_indices = [
            index
            for first, last in labels.reviewed_ranges
            for index in range(first, last + 1)
        ]
        for frame_index in reviewed_indices:
            source_index = frame_index + entry["source_frames"][0]
            rows.append(
                {
                    "asset_id": asset.asset_id,
                    "frame_index": frame_index,
                    "image_area": asset.width * asset.height,
                    "camouflage": any(first <= source_index <= last for first, last in camouflaged),
                    "boxes": [a.bbox_xyxy for a in annotations.get(frame_index, [])],
                }
            )
    return rows, entries, wanted


def verify_scores(
    dataset: Path,
    output: Path,
    name: str,
    split: str,
    checkpoint: Path,
    benchmark: dict,
    prepared: Path,
    reviews: Path,
) -> dict:
    scores = read_json(output / "scores.json")
    rows, entries, wanted = reviewed_rows(dataset, benchmark, reviews, split)
    if (
        scores["checkpoint_sha256"] != checksum(checkpoint)
        or scores["split"] != split
        or scores["benchmark_fingerprint"] != benchmark["fingerprint"]
        or scores["split_fingerprint"] != benchmark["split_fingerprint"]
        or scores["prepared_fingerprint"] != prepared.name
        or scores["reviewed_rows_fingerprint"] != fingerprint(rows)
        or scores["observations_sha256"] != checksum(output / "observations.json")
        or scores["coverage"]["reviewed_frames"] != len(rows)
        or set(scores["per_clip"]) != set(wanted)
    ):
        raise ValueError(f"{name} field-v2 {split} scores have stale provenance")
    for asset_id, entry in entries.items():
        if scores["coverage"]["decoded_frames"][asset_id] != entry["counts"]["frames"]:
            raise ValueError(f"{name} field-v2 {split} coverage differs for {asset_id}")
    return {
        "aggregate": scalars(scores["quality"]),
        "per_clip": {
            clip: {
                **scalars(per_clip),
                "recording_group": entries[clip]["recording_group_id"],
                "recorded_camera_mode": entries[clip]["camera_mode"],
                "measurement_role": (
                    "fixed-camera presence read on one wholly occluded and truncated macro track; "
                    "not static-camera evidence"
                    if clip == "field-v2-brooding-macro"
                    else None
                ),
            }
            for clip, per_clip in scores["per_clip"].items()
        },
        "coverage": scores["coverage"],
        "reviewed_rows_fingerprint": scores["reviewed_rows_fingerprint"],
        "observations_sha256": scores["observations_sha256"],
        "checkpoint_sha256": scores["checkpoint_sha256"],
    }


def verify_replay(
    dataset: Path, output: Path, checkpoint: Path, benchmark: dict, prepared: Path
) -> dict:
    replay = read_json(output / "replay.json")
    _, assets = load_manifest(dataset)
    test = {asset.asset_id: asset for asset in assets if asset.split == "test"}
    if (
        replay["checkpoint_sha256"] != checksum(checkpoint)
        or replay["benchmark_fingerprint"] != benchmark["fingerprint"]
        or replay["split_fingerprint"] != benchmark["split_fingerprint"]
        or replay["prepared_fingerprint"] != prepared.name
        or replay["camera_policy"] != CAMERA_POLICY
        or set(replay["clips"]) != set(test)
        or any(clip["camera_policy"] != CAMERA_POLICY for clip in replay["clips"].values())
    ):
        raise ValueError("the tracking replay has stale provenance")
    return {
        "aggregate": replay["all_clips"],
        "per_clip": {
            clip: {
                key: entry[key]
                for key in (
                    "recording_group",
                    "recorded_camera_mode",
                    "camera_state_counts",
                    "camera_reference_changes",
                    "metrics",
                    "matched_instances",
                    "reference_instances",
                    "matched_forecast_ready_histories",
                )
            }
            for clip, entry in replay["clips"].items()
        },
        "camera_policy": CAMERA_POLICY,
        "tracker": replay["tracker"],
    }


def require_matched_fits(output: Path, v1_dataset: Path) -> dict:
    """Check both fits and the development control before either arm can access field-v2."""
    benchmark, prepared, _ = frozen_field_v1(v1_dataset)
    for name in ARMS:
        body = preregistration(name)
        checkpoint, record = final_checkpoint(output, name)
        resolved = yaml.safe_load(
            (output / "fits" / name / "training/train_config.yaml").read_text()
        )
        if (
            record["fit"] != name
            or record["process_seed"] != PROCESS_SEED
            or record["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
            or record["epochs"] != ARMS[name]["epochs"]
            or record["minibatches_per_epoch"] != ARMS[name]["minibatches"]
            or record["optimizer_updates"] != ARMS[name]["updates"]
            or resolved["epochs"] != ARMS[name]["epochs"]
            or resolved["seed"] != PROCESS_SEED
            or record["preregistration_sha256"] != body["sha256"]
        ):
            raise ValueError(f"{name} did not run and save the pre-registered schedule")
    checkpoint, record = final_checkpoint(output, CONTROL)
    development = output / "fits" / CONTROL / "field-v1-development"
    verify_scores(
        v1_dataset, development, CONTROL, "val", checkpoint, benchmark, prepared, FIELD_V1 / "reviews"
    )
    return instrument_check(read_json(development / "scores.json"), record, prepared)


def report(output: Path, v1_dataset: Path, v2_dataset: Path) -> dict:
    prepared = read_json(output / "prepared.json")
    body = preregistration(CONTROL)
    v1_benchmark, v1_prepared, v1_rebuild = frozen_field_v1(v1_dataset)
    instrument = require_matched_fits(output, v1_dataset)
    v2_benchmark, v2_prepared, v2_rebuild = frozen_field_v2(v2_dataset)
    fits, development_v1, development_v2, test, replay = {}, {}, {}, {}, {}
    for name in ARMS:
        checkpoint, record = final_checkpoint(output, name)
        fits[name] = {
            key: record[key]
            for key in (
                "epochs",
                "batch",
                "train_images",
                "minibatches_per_epoch",
                "optimizer_updates",
                "completed_epochs",
                "best_epoch",
                "updates_at_final_checkpoint",
                "selected_and_final_weights_identical",
                "last_checkpoint_sha256",
                "last_weights_sha256",
                "resolved_training",
                "elapsed_seconds",
                "torch_threads",
                "process_seed",
                "training_fingerprint",
            )
        }
        development_v1[name] = verify_scores(
            v1_dataset,
            output / "fits" / name / "field-v1-development",
            name,
            "val",
            checkpoint,
            v1_benchmark,
            v1_prepared,
            FIELD_V1 / "reviews",
        )
        development_v2[name] = verify_scores(
            v2_dataset,
            output / "fits" / name / "field-v2-val",
            name,
            "val",
            checkpoint,
            v2_benchmark,
            v2_prepared,
            PACK / "reviews",
        )
        test[name] = verify_scores(
            v2_dataset,
            output / "fits" / name / "field-v2-test",
            name,
            "test",
            checkpoint,
            v2_benchmark,
            v2_prepared,
            PACK / "reviews",
        )
        replay[name] = verify_replay(
            v2_dataset,
            output / "fits" / name / "field-v2-replay",
            checkpoint,
            v2_benchmark,
            v2_prepared,
        )

    control_test, treatment_test = test[CONTROL], test[TREATMENT]
    deltas = {
        "aggregate": detection_delta(control_test["aggregate"], treatment_test["aggregate"]),
        "per_clip": {
            clip: detection_delta(control_test["per_clip"][clip], treatment_test["per_clip"][clip])
            for clip in control_test["per_clip"]
        },
        "matched_instances_per_clip": {
            clip: replay[TREATMENT]["per_clip"][clip]["matched_instances"]
            - replay[CONTROL]["per_clip"][clip]["matched_instances"]
            for clip in replay[CONTROL]["per_clip"]
        },
        "matched_instances_aggregate": replay[TREATMENT]["aggregate"]["matched_instances"]
        - replay[CONTROL]["aggregate"]["matched_instances"],
    }
    hashes, phashes, test_clips = test_hashes(v2_dataset, v2_benchmark)
    duplicates = {}
    for name in ARMS:
        root = (
            v1_prepared
            if ARMS[name]["projection"] is None
            else output / "projections" / ARMS[name]["projection"]
        )
        duplicates[name] = duplicate_check(root, hashes, phashes)
    _, assets = load_manifest(v2_dataset)
    test_assets = [asset for asset in assets if asset.split == "test"]
    report_body = {
        "schema_version": 1,
        "ticket": "T-036",
        "benchmark_version": v2_benchmark["benchmark_version"],
        "preregistration": {
            "path": str(PREREGISTRATION.relative_to(PROJECT)),
            "sha256": body["sha256"],
            "recorded": body["recorded"],
            "content": {
                key: body[key]
                for key in (
                    "recipe",
                    "schedule",
                    "frame_selection_rule",
                    "operating_point",
                    "reporting",
                    "tracking",
                    "single_spend",
                )
            },
        },
        "fingerprints": {
            "field_v2_benchmark": v2_benchmark["fingerprint"],
            "field_v2_split": v2_benchmark["split_fingerprint"],
            "field_v2_prepared": v2_prepared.name,
            "field_v1_benchmark": v1_benchmark["fingerprint"],
            "field_v1_prepared": v1_prepared.name,
            "cohort_manifest": read_json(COHORT_MANIFEST)["fingerprint"],
            "cohort_prepared": read_json(COHORT_MANIFEST)["prepared_fingerprint"],
            "treatment_inventory": prepared["arms"][TREATMENT]["inventory_sha256"],
            "control_inventory": prepared["arms"][CONTROL]["inventory_sha256"],
        },
        "benchmark_rebuilds": {"field_v1": v1_rebuild, "field_v2": v2_rebuild},
        "arithmetic": prepared["arithmetic"],
        "frame_selection": prepared["frame_selection"],
        "fits": fits,
        "instrument_check": instrument,
        "development_field_v1": development_v1,
        "development_field_v2_context": {
            "warning": (
                "field-v2 development is not held out for the treatment arm: its "
                "commons-atlantic-white-spotted-vember-2026 group supplies "
                f"{prepared['frame_selection']['cohort_frames_in_field_v2_development']} of the "
                "179 selected cohort frames. No field-v2 development number informed training, "
                "epoch choice, the operating point or this report, so this block is context only "
                "and is not a gate."
            ),
            "arms": development_v2,
        },
        "field_v2_test": {
            "reserved_split_spent": "T-036",
            "operating_point": body["operating_point"],
            "reporting_confidences": list(REPORT_CONFIDENCES),
            "empty_frame_false_positives": (
                "not reported: the field-v2 test split contains zero explicit negatives "
                f"({test[CONTROL]['coverage']['explicit_negative_frames']} negative frames), so "
                "an empty-frame false-positive rate is unmeasurable on it"
            ),
            "static_group_caveat": (
                "the brooding-macro group's per-clip AP is a fixed-camera presence read on one "
                "wholly occluded and truncated 12-frame macro track; it is not static-camera, "
                "BRUV or deployment-view evidence (T-038, docs/field-v2-benchmark.md)"
            ),
            "arms": test,
            "deltas_treatment_minus_control": deltas,
        },
        "tracking": {
            "instrument": (
                "ByteTrack through octopus.evaluation.tracking.mot_metrics: only observed "
                "confirmed tracks; matched instances and matched forecast-ready histories are "
                "ground-truth instances matched at IoU 0.50 on confirmed tracks"
            ),
            "arms": replay,
        },
        "split_reservation": split_reservation(output, v2_dataset, v2_benchmark),
        "duplicate_check": duplicates,
        "rights_check": rights_check(v2_dataset, test_assets),
        "inference": {
            "device": "cpu",
            "hardware": platform.platform(),
            "torch_threads": CPU_THREADS,
            "test_clips": test_clips,
            "dependency_versions": {
                name: version(name)
                for name in ("av", "libreyolo", "opencv-python", "torch", "transformers")
            },
        },
    }
    write_json(REPORT, report_body)
    return report_body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-v1", type=Path, required=True)
    parser.add_argument("--field-v2", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    run = commands.add_parser("run")
    run.add_argument("--fit", choices=tuple(ARMS), required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    score_cmd = commands.add_parser("score")
    score_cmd.add_argument("--fit", choices=tuple(ARMS), required=True)
    score_cmd.add_argument("--split", choices=("val", "test"), required=True)
    replay_cmd = commands.add_parser("replay")
    replay_cmd.add_argument("--fit", choices=tuple(ARMS), required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        manifest = prepare(args.output, args.field_v1, args.field_v2, args.cohort)
        print(args.output / "prepared.json")
        print(manifest["arithmetic"])
    elif args.command == "run":
        run_fit(args.output, args.fit, args.checkpoint, args.field_v1)
    elif args.command == "score":
        require_matched_fits(args.output, args.field_v1)
        checkpoint, _ = final_checkpoint(args.output, args.fit)
        benchmark, prepared, _ = frozen_field_v2(args.field_v2)
        print(
            score_split(
                args.field_v2,
                benchmark,
                prepared,
                PACK / "reviews",
                checkpoint,
                args.output / "fits" / args.fit / f"field-v2-{args.split}",
                args.split,
            )
        )
    elif args.command == "replay":
        require_matched_fits(args.output, args.field_v1)
        checkpoint, _ = final_checkpoint(args.output, args.fit)
        benchmark, prepared, _ = frozen_field_v2(args.field_v2)
        print(
            replay_test(
                args.field_v2,
                checkpoint,
                args.output / "fits" / args.fit / "field-v2-replay",
                benchmark,
                prepared,
            )
        )
    else:
        print(report(args.output, args.field_v1, args.field_v2))


if __name__ == "__main__":
    main()
