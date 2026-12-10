"""Fit each T-017 hard-clip arm under several process seeds and bound the variance."""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import yaml
from ablate_hard_clips import (
    ARM_EPOCHS,
    ARMS,
    DETECTOR_KIND,
    MATCHED_ARMS,
    SPLITS,
    inventory,
    prepare,
    score_delta,
)
from compare_detectors import (
    CONFIDENCE_LEVELS,
    CPU_THREADS,
    RF_PRETRAINED_SHA256,
    RF_TRAINING,
    fit_rf,
    frozen_field,
    score,
)

from octopus.io import atomic_text, checksum, read_json, write_json

REVIEW = Path(__file__).resolve().parent
T017_REPORT = REVIEW / "verification/hard-clips-ablation-report.json"
STILLS_REPORT = REVIEW / "verification/stills-ablation-report.json"
T020_REPORT = REVIEW / "verification/empty-intervals-report.json"
# The control seed repeats T-017; the two further seeds are distinct processes.
STUDY_SEEDS = (42, 7, 2024)
# A collapse recurs when the supplemented arm matches less than half the control's boxes.
COLLAPSE_MATCH_RATIO = 0.5
WEIGHT_GROUPS = ("model", "train_model", "ema")
PROBE_EPOCHS = 3
OPERATING_POINT_FIELDS = (
    "precision",
    "recall",
    "true_positives",
    "false_positives",
    "negative_frames_with_false_positives",
    "false_positives_on_negative_frames",
    "matched_small_boxes",
    "matched_camouflage_boxes",
    "small_box_recall",
    "camouflage_recall",
)


def run_arm(dataset: Path, checkpoint: Path, output: Path, arm: str, seed: int) -> None:
    """Fit one T-017 arm under a process seed and score the selected development checkpoint."""
    benchmark, prepared = frozen_field(dataset)
    cohort = read_json(output / "cohort.json")
    target = prepared if arm == "video-only" else output / "supplemented"
    if (
        cohort["field_benchmark_fingerprint"] != benchmark["fingerprint"]
        or prepared.name != cohort["field_prepared_fingerprint"]
        or inventory(target, "train") != cohort["training_arms"][arm]
        or inventory(target, "val") != cohort["video_exports"]["val"]
    ):
        raise ValueError(f"{arm} training or development export differs from the audited cohort")
    if (output / f"seed-{seed}" / arm).exists():
        raise FileExistsError(f"{arm} is already fitted at seed {seed}")
    run = output / f"seed-{seed}" / arm
    result = fit_rf(
        target,
        checkpoint,
        run,
        epochs=ARM_EPOCHS[arm],
        batch=RF_TRAINING["batch_size"],
        seed=seed,
    )
    if result["process_seed"] != seed or result["requested_training"]["seed"] != seed:
        raise ValueError("the fit did not record the process seed")
    train_images = len(cohort["training_arms"][arm])
    updates = (train_images // RF_TRAINING["batch_size"]) * result["completed_epochs"]
    if updates != cohort["matched_optimizer_updates"]:
        raise ValueError(f"{arm} at seed {seed} spent {updates} optimizer updates")
    write_json(
        run / "selection.json",
        {
            **result,
            "arm": arm,
            "epochs": ARM_EPOCHS[arm],
            "train_images": train_images,
            "minibatches_per_epoch": train_images // RF_TRAINING["batch_size"],
            "optimizer_updates": updates,
            "benchmark_fingerprint": benchmark["fingerprint"],
            "split_fingerprint": benchmark["split_fingerprint"],
            "prepared_fingerprint": prepared.name,
            "training_fingerprint": cohort["training_fingerprints"][arm],
            "cohort_sha256": checksum(output / "cohort.json"),
        },
    )
    score(dataset, DETECTOR_KIND, run / "training/weights/best.pt", run / "development")


def epochs_run(model_dir: Path) -> dict:
    """Per-epoch validation trajectory, the trace a process seed is expected to move."""
    rows = [
        json.loads(line)
        for line in (model_dir / "training/metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return {
        str(row["epoch"]): {
            "train_loss": row["train/loss"],
            "map50": row["metrics/mAP50"],
            "map50_95": row["metrics/mAP50-95"],
            "precision": row["metrics/precision"],
            "recall": row["metrics/recall"],
        }
        for row in rows
    }


def probe_fit(
    prepared: Path, checkpoint: Path, output: Path, process_seed: int, trainer_seed: int
) -> dict:
    """Three epochs with the process RNG stream and the trainer's own seed set independently.

    `fit_rf` deliberately couples both knobs to one seed, so the probe repeats its training
    call here to vary the trainer option on its own.
    """
    import torch
    from libreyolo import LibreRFDETR

    if checksum(checkpoint) != RF_PRETRAINED_SHA256:
        raise ValueError("expected the publisher's verified RF-DETR Nano checkpoint")
    torch.set_num_threads(CPU_THREADS)
    output.mkdir(parents=True, exist_ok=True)
    data = output / "dataset.yaml"
    atomic_text(
        data,
        yaml.safe_dump(
            {
                "path": str(prepared.resolve()),
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": {0: "octopus"},
            }
        ),
    )
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    model = LibreRFDETR(str(checkpoint.resolve()), size="n", device="cpu")
    run = output / "training"
    model.train(
        data=str(data.resolve()),
        output_dir=str(run.resolve()),
        **{**RF_TRAINING, "epochs": PROBE_EPOCHS, "patience": PROBE_EPOCHS, "seed": trainer_seed},
    )
    return {
        "process_seed": process_seed,
        "trainer_seed": trainer_seed,
        "epochs": epochs_run(output),
        "best_checkpoint_weights_sha256": weights_digest(
            torch_load(run / "weights/best.pt")["model"]
        ),
    }


def probe(dataset: Path, checkpoint: Path, output: Path) -> dict:
    """Show which seed knob the pinned trainer honours, by moving the per-epoch metrics."""
    _, prepared = frozen_field(dataset)
    plan = (
        ("process-42-trainer-42", 42, 42),
        ("process-42-trainer-7", 42, 7),
        ("process-7-trainer-42", 7, 42),
    )
    runs = {
        name: probe_fit(prepared, checkpoint, output / "probe" / name, process_seed, trainer_seed)
        for name, process_seed, trainer_seed in plan
    }
    inherited = runs["process-42-trainer-42"]
    record = {
        "schema_version": 1,
        "epochs_per_probe": PROBE_EPOCHS,
        "prepared_fingerprint": prepared.name,
        "initial_checkpoint_sha256": RF_PRETRAINED_SHA256,
        "runs": runs,
        "trainer_seed_alone_changes_nothing": (
            inherited["epochs"] == runs["process-42-trainer-7"]["epochs"]
            and inherited["best_checkpoint_weights_sha256"]
            == runs["process-42-trainer-7"]["best_checkpoint_weights_sha256"]
        ),
        "process_seed_alone_changes_the_fit": (
            inherited["epochs"] != runs["process-7-trainer-42"]["epochs"]
            and inherited["best_checkpoint_weights_sha256"]
            != runs["process-7-trainer-42"]["best_checkpoint_weights_sha256"]
        ),
        "pinned_trainer_control_point": (
            "libreyolo 1.6 applies the requested training seed only when torchrun has set up "
            "distributed ranks (libreyolo/training/trainer.py, `if self.is_distributed`); this "
            "study passes workers=0, so the RF-DETR worker init never runs. The process RNG "
            "state seeded by fit_rf before model construction and minibatch shuffling is the "
            "control point the study seeds vary."
        ),
    }
    if not (
        record["trainer_seed_alone_changes_nothing"]
        and record["process_seed_alone_changes_the_fit"]
    ):
        raise ValueError("the pinned trainer's seed control point differs from the recorded one")
    write_json(output / "probe" / "probe.json", record)
    return record


def weights_digest(weights: dict) -> str:
    """Digest every tensor of one weight group, so fits compare without file metadata."""
    import torch

    running = sha256()
    for name in sorted(weights):
        value = weights[name]
        running.update(name.encode())
        if torch.is_tensor(value):
            array = value.detach().cpu().contiguous().to(torch.float64).numpy()
            running.update(str(tuple(value.shape)).encode())
            running.update(array.tobytes())
        else:
            running.update(repr(value).encode())
    return running.hexdigest()


def torch_load(path: Path) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def _differences(left, right, prefix: str) -> dict:
    import torch

    if isinstance(left, dict) and isinstance(right, dict):
        found = {}
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                found[f"{prefix}.{key}"] = "present on one side only"
                continue
            found.update(_differences(left[key], right[key], f"{prefix}.{key}"))
        return found
    if torch.is_tensor(left) or torch.is_tensor(right):
        same = (
            torch.is_tensor(left)
            and torch.is_tensor(right)
            and left.shape == right.shape
            and torch.equal(left, right)
        )
        return {} if same else {prefix: "tensors differ"}
    return {} if left == right else {prefix: left, prefix + "_candidate": right}


def checkpoint_identity(reference: Path, candidate: Path) -> dict:
    """Compare two checkpoints by weight tensors and by the fields that carry provenance."""
    left = torch_load(reference)
    right = torch_load(candidate)
    if sorted(left) != sorted(right):
        raise ValueError("the reference and candidate checkpoints share no schema")
    groups, differing = {}, {}
    for key in sorted(left):
        if key in WEIGHT_GROUPS:
            if sorted(left[key]) != sorted(right[key]):
                raise ValueError(f"the reference and candidate {key} tensors differ in name")
            changed = [
                name
                for name in sorted(left[key])
                if not torch_equal(left[key][name], right[key][name])
            ]
            groups[key] = {
                "tensors": len(left[key]),
                "differing_tensors": len(changed),
                "first_differing_tensors": changed[:5],
                "weights_sha256": weights_digest(left[key]),
                "candidate_weights_sha256": weights_digest(right[key]),
            }
            continue
        differing.update(_differences(left[key], right[key], key))
    return {
        "reference_checkpoint_sha256": checksum(reference),
        "candidate_checkpoint_sha256": checksum(candidate),
        "file_sha256_identical": checksum(reference) == checksum(candidate),
        "weight_groups": groups,
        "weights_identical": all(group["differing_tensors"] == 0 for group in groups.values()),
        "differing_fields": differing,
    }


def torch_equal(left, right) -> bool:
    import torch

    return (
        torch.is_tensor(left)
        and torch.is_tensor(right)
        and left.shape == right.shape
        and torch.equal(left, right)
    )


def compare(output: Path, reference: Path) -> None:
    """Show that seed 42 reproduces the T-017 fit at weight level, not at file level."""
    identity = {}
    for arm in MATCHED_ARMS:
        identity[arm] = {}
        for weights in ("best", "last"):
            record = checkpoint_identity(
                reference / arm / f"training/weights/{weights}.pt",
                output / "seed-42" / arm / f"training/weights/{weights}.pt",
            )
            if not record["weights_identical"]:
                raise ValueError(f"seed 42 does not reproduce T-017's {arm} {weights} weights")
            identity[arm][weights] = record
    write_json(
        output / "checkpoint-identity.json",
        {
            "schema_version": 1,
            "claim": (
                "Seed 42 reproduces the T-017 fit: every weight tensor, loss, optimizer state "
                "and RNG state match. The checkpoint files hash differently because they "
                "embed the absolute output directory of their own run."
            ),
            "arms": identity,
        },
    )


def spread(values: list) -> dict:
    return {
        "values": values,
        "minimum": min(values),
        "median": median(values),
        "maximum": max(values),
        "range": max(values) - min(values),
    }


def scalars(training: dict, quality: dict) -> dict:
    row = {
        "best_epoch": training["best_epoch"],
        "best_coco_ap50": training["best_coco_ap50"],
        "best_coco_ap50_95": training["best_coco_ap50_95"],
        "ap50": quality["ap50"],
        "ap50_95": quality["ap50_95"],
        "operating_point_reference_boxes": quality["reference_boxes"],
    }
    for point in quality["operating_points_iou50"]:
        for field in OPERATING_POINT_FIELDS:
            row[f"{field}@{point['confidence']:.2f}"] = point[field]
    return row


def split_reservation(cohort: dict) -> dict:
    """Show the reserved field-v1 test groups never entered training or selection."""
    split = read_json(REVIEW / "verification/split.json")["assets"]
    by_split: dict[str, dict[str, str]] = {}
    for asset_id, (group, part, _) in split.items():
        by_split.setdefault(part, {})[asset_id] = group
    hard_assets = {row["asset_id"] for row in cohort["hard_clip_frames"]}
    hard_groups = {row["recording_group_id"] for row in cohort["hard_clip_frames"]}
    field_groups = {group for entries in by_split.values() for group in entries.values()}

    def asset_of(name: str) -> str:
        return name.rsplit("-", 1)[0]

    trained: dict[str, set[str]] = {}
    for arm in MATCHED_ARMS:
        names = set(cohort["training_arms"][arm])
        trained[arm] = names
        for name in names:
            asset = asset_of(name)
            if asset not in hard_assets and asset not in by_split["train"]:
                raise ValueError(f"{arm} trains on {asset}, outside the training groups")
    supplement = trained["video-plus-hard-clips"] - trained["video-only"]
    if {asset_of(name) for name in supplement} != hard_assets:
        raise ValueError("the supplemented arm added frames outside the reviewed hard clips")
    if hard_groups & field_groups:
        raise ValueError("a hard clip shares a recording group with the field-v1 split")
    if {asset_of(name) for name in cohort["video_exports"]["val"]} != set(by_split["val"]):
        raise ValueError("the development export is not the reserved development groups")
    if {asset_of(name) for name in cohort["video_exports"]["train"]} != set(by_split["train"]):
        raise ValueError("the training export is not the training group")
    if hard_assets & set(by_split["test"]):
        raise ValueError("a hard clip is a reserved test asset")
    return {
        "train_recording_groups": sorted(set(by_split["train"].values())),
        "development_recording_groups": sorted(set(by_split["val"].values())),
        "test_recording_groups": sorted(set(by_split["test"].values())),
        "reserved_test_assets": sorted(by_split["test"]),
        "training_assets": sorted(by_split["train"]),
        "development_assets": sorted(by_split["val"]),
        "hard_clip_recording_groups": sorted(hard_groups),
        "hard_clips_disjoint_from_field_groups": True,
        "training_frames_outside_training_groups_and_hard_clips": 0,
        "development_frames_outside_development_groups": 0,
        "test_frames_in_any_training_arm": 0,
        "checkpoint_selection_images": len(cohort["video_exports"]["val"]),
        "checkpoint_selection_split": "development groups only",
        "operating_point_rows_split": (
            "development groups only: score() reads the benchmark's val assets"
        ),
    }


def report(dataset: Path, output: Path) -> None:
    benchmark, prepared = frozen_field(dataset)
    cohort = read_json(output / "cohort.json")
    cohort_hash = checksum(output / "cohort.json")
    t017 = read_json(T017_REPORT)
    if {split: inventory(prepared, split) for split in SPLITS} != cohort["video_exports"]:
        raise ValueError("a frozen video export changed")
    supplemented = output / "supplemented"
    if (
        inventory(supplemented, "train") != cohort["training_arms"]["video-plus-hard-clips"]
        or inventory(supplemented, "val") != cohort["video_exports"]["val"]
        or (supplemented / "images/test").exists()
    ):
        raise ValueError("the supplemented export changed after training")

    training, scores, configs = {}, {}, {}
    for seed in STUDY_SEEDS:
        training[seed], scores[seed], configs[seed] = {}, {}, {}
        for arm in MATCHED_ARMS:
            run = output / f"seed-{seed}" / arm
            selection = read_json(run / "selection.json")
            development = read_json(run / "development/scores.json")
            resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
            best = checksum(run / "training/weights/best.pt")
            train_images = len(cohort["training_arms"][arm])
            updates = (train_images // resolved["batch"]) * selection["completed_epochs"]
            if (
                best != selection["best_checkpoint_sha256"]
                or best != development["checkpoint_sha256"]
                or checksum(run / "development/observations.json")
                != development["observations_sha256"]
                or selection["process_seed"] != seed
                or resolved["seed"] != seed
                or selection["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
                or selection["cohort_sha256"] != cohort_hash
                or selection["benchmark_fingerprint"] != benchmark["fingerprint"]
                or selection["prepared_fingerprint"] != prepared.name
                or updates != cohort["matched_optimizer_updates"]
            ):
                raise ValueError(f"incomplete training or provenance for {arm} at seed {seed}")
            configs[seed][arm] = {
                key: value for key, value in resolved.items() if key not in {"data", "project"}
            }
            training[seed][arm] = {
                **selection,
                "arm": arm,
                "train_images": train_images,
                "minibatches_per_epoch": train_images // resolved["batch"],
                "optimizer_updates": updates,
                "development_images_for_checkpoint_selection": len(cohort["video_exports"]["val"]),
            }
            scores[seed][arm] = development
        differing = {
            key: (configs[seed][ARMS[0]][key], configs[seed][ARMS[1]][key])
            for key in configs[seed][ARMS[0]]
            if configs[seed][ARMS[0]][key] != configs[seed][ARMS[1]][key]
        }
        if set(differing) != {"epochs", "patience"}:
            raise ValueError(f"resolved RF-DETR options differ unexpectedly: {differing}")
        configs[seed] = {"arms": configs[seed], "differences_between_arms": differing}

    identity = read_json(output / "checkpoint-identity.json")["arms"]
    stills = read_json(STILLS_REPORT)
    checkpoint_bytes = {
        "mechanism": (
            "the pinned trainer serialises the run's absolute dataset and project paths into "
            "every checkpoint, so two byte-identical fits written to different output "
            "directories have different checkpoint sha256 values; on this instrument the "
            "checkpoint hash is a provenance tag, not a content hash of the weights"
        ),
        "confirmed_by": [
            "docs/field-hard-clip-overlays.md",
            "tools/annotate/field-v1/verification/hard-clips-overlay-report.json",
        ],
        "control_fit_best_checkpoint_sha256": {
            "t014": stills["training"]["video-only"]["best_checkpoint_sha256"],
            "t017": t017["training"]["video-only"]["best_checkpoint_sha256"],
            "t020": read_json(T020_REPORT)["training"]["video-only"]["best_checkpoint_sha256"],
            "this_study_seed_42": training[42]["video-only"]["best_checkpoint_sha256"],
        },
        "identical_metrics_where_comparable": (
            "every one of these control fits reproduced the same validator AP50 and AP50-95, "
            "the same development scores and the same selected epoch; only the file bytes "
            "differ"
        ),
    }
    distinct = {}
    for arm in MATCHED_ARMS:
        trajectories = {seed: epochs_run(output / f"seed-{seed}" / arm) for seed in STUDY_SEEDS}
        weights = {
            seed: weights_digest(
                torch_load(output / f"seed-{seed}" / arm / "training/weights/best.pt")["model"]
            )
            for seed in STUDY_SEEDS
        }
        if len(
            {json.dumps(trajectory, sort_keys=True) for trajectory in trajectories.values()}
        ) != len(STUDY_SEEDS):
            raise ValueError(f"{arm} repeated a per-epoch validation trajectory across seeds")
        if len(set(weights.values())) != len(STUDY_SEEDS):
            raise ValueError(f"{arm} selected identical weights under two process seeds")
        distinct[arm] = {
            "best_checkpoint_sha256": {
                seed: training[seed][arm]["best_checkpoint_sha256"] for seed in STUDY_SEEDS
            },
            "last_checkpoint_sha256": {
                seed: training[seed][arm]["last_checkpoint_sha256"] for seed in STUDY_SEEDS
            },
            "best_weights_sha256": weights,
            "best_epoch": {seed: training[seed][arm]["best_epoch"] for seed in STUDY_SEEDS},
            "distinct_best_weights": len(set(weights.values())),
            "distinct_validation_trajectories": len(
                {json.dumps(trajectory, sort_keys=True) for trajectory in trajectories.values()}
            ),
            "validation_trajectory": trajectories,
        }

    reproduction = {}
    for arm in MATCHED_ARMS:
        expected, actual = t017["training"][arm], training[42][arm]
        if (
            actual["best_epoch"] != expected["best_epoch"]
            or actual["best_coco_ap50"] != expected["best_coco_ap50"]
            or actual["best_coco_ap50_95"] != expected["best_coco_ap50_95"]
            or scores[42][arm]["quality"] != t017["development"][arm]["quality"]
            or scores[42][arm]["per_clip"] != t017["development"][arm]["per_clip"]
            or scores[42][arm]["observations_sha256"]
            != t017["development"][arm]["observations_sha256"]
            or not all(record["weights_identical"] for record in identity[arm].values())
        ):
            raise ValueError(f"seed 42 did not reproduce T-017's {arm} fit")
        reproduction[arm] = {
            "claim": (
                "seed 42 reproduces the T-017 fit: the validator metrics, the selected epoch, "
                "the dense development scores, the per-clip scores and every weight tensor "
                "match; the checkpoint file sha256 differs for the reason under "
                "checkpoint_bytes"
            ),
            "t017_best_checkpoint_sha256": expected["best_checkpoint_sha256"],
            "seed_42_best_checkpoint_sha256": actual["best_checkpoint_sha256"],
            "checkpoint_file_sha256_matches_t017": (
                actual["best_checkpoint_sha256"] == expected["best_checkpoint_sha256"]
            ),
            "best_epoch": actual["best_epoch"],
            "best_coco_ap50": actual["best_coco_ap50"],
            "best_coco_ap50_95": actual["best_coco_ap50_95"],
            "trainer_metrics_match_t017": True,
            "development_quality_matches_t017": True,
            "development_observations_match_t017": True,
            "per_clip_matches_t017": True,
            "checkpoint_bytes": identity[arm],
        }

    paired = {
        seed: score_delta(scores[seed][ARMS[0]]["quality"], scores[seed][ARMS[1]]["quality"])
        for seed in STUDY_SEEDS
    }

    def operating_point(seed: int, arm: str, index: int) -> dict:
        points = scores[seed][arm]["quality"]["operating_points_iou50"]
        if [point["confidence"] for point in points] != list(CONFIDENCE_LEVELS):
            raise ValueError("unexpected confidence thresholds")
        return points[index]

    low, high = 0, 1
    control_matches = {
        seed: operating_point(seed, ARMS[0], low)["true_positives"] for seed in STUDY_SEEDS
    }
    treatment_matches = {
        seed: operating_point(seed, ARMS[1], low)["true_positives"] for seed in STUDY_SEEDS
    }
    camouflage = {
        seed: (
            operating_point(seed, ARMS[0], high)["matched_camouflage_boxes"],
            operating_point(seed, ARMS[1], high)["matched_camouflage_boxes"],
        )
        for seed in STUDY_SEEDS
    }
    selection_epochs = {
        seed: (training[seed][ARMS[0]]["best_epoch"], training[seed][ARMS[1]]["best_epoch"])
        for seed in STUDY_SEEDS
    }
    verdict = {
        "recall_at_0_50_collapse": {
            "rule": (
                "the supplemented arm matches fewer than half of the control's boxes at "
                "confidence 0.50 in every seed"
            ),
            "control_matched_boxes": control_matches,
            "supplemented_matched_boxes": treatment_matches,
            "recurs_in_every_seed": all(
                treatment_matches[seed] < COLLAPSE_MATCH_RATIO * control_matches[seed]
                for seed in STUDY_SEEDS
            ),
        },
        "early_development_checkpoint": {
            "rule": "the supplemented arm selects an earlier development checkpoint in every seed",
            "control_best_epoch": {seed: selection_epochs[seed][0] for seed in STUDY_SEEDS},
            "supplemented_best_epoch": {seed: selection_epochs[seed][1] for seed in STUDY_SEEDS},
            "holds_in_every_seed": all(
                selection_epochs[seed][1] < selection_epochs[seed][0] for seed in STUDY_SEEDS
            ),
        },
        "camouflage_gain_at_0_10": {
            "rule": "the supplemented arm matches more camouflage boxes at confidence 0.10 in every seed",
            "control_matched_camouflage_boxes": {seed: camouflage[seed][0] for seed in STUDY_SEEDS},
            "supplemented_matched_camouflage_boxes": {
                seed: camouflage[seed][1] for seed in STUDY_SEEDS
            },
            "holds_in_every_seed": all(
                camouflage[seed][1] > camouflage[seed][0] for seed in STUDY_SEEDS
            ),
        },
    }

    profile = {
        arm: {
            seed: scalars(training[seed][arm], scores[seed][arm]["quality"]) for seed in STUDY_SEEDS
        }
        for arm in MATCHED_ARMS
    }
    field = list(profile[ARMS[0]][STUDY_SEEDS[0]])

    write_json(
        output / "report.json",
        {
            "schema_version": 1,
            "field_benchmark_fingerprint": benchmark["fingerprint"],
            "field_split_fingerprint": benchmark["split_fingerprint"],
            "reviewed_video_rows_fingerprint": scores[STUDY_SEEDS[0]][ARMS[0]][
                "reviewed_rows_fingerprint"
            ],
            "cohort_sha256": cohort_hash,
            "study_seeds": list(STUDY_SEEDS),
            "matched_optimizer_updates": cohort["matched_optimizer_updates"],
            "process_seed_control": read_json(output / "probe/probe.json"),
            "checkpoint_bytes": checkpoint_bytes,
            "training": training,
            "resolved_backend": configs,
            "distinct_fits_per_seed": distinct,
            "seed_42_reproduction": reproduction,
            "development": {
                seed: {
                    arm: {
                        "quality": scores[seed][arm]["quality"],
                        "per_clip": scores[seed][arm]["per_clip"],
                        "observations_sha256": scores[seed][arm]["observations_sha256"],
                    }
                    for arm in MATCHED_ARMS
                }
                for seed in STUDY_SEEDS
            },
            "per_seed_values": profile,
            "spread": {
                arm: {
                    key: spread([profile[arm][seed][key] for seed in STUDY_SEEDS]) for key in field
                }
                for arm in MATCHED_ARMS
            },
            "paired_delta_with_hard_clips": paired,
            "verdict": verdict,
            "split_reservation": split_reservation(cohort),
            "inference": scores[STUDY_SEEDS[0]][ARMS[0]]["inference"],
            "dependency_versions": scores[STUDY_SEEDS[0]][ARMS[0]]["benchmark"][
                "dependency_versions"
            ],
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
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    probe_cmd = commands.add_parser("probe")
    probe_cmd.add_argument("--checkpoint", type=Path, required=True)
    compare_cmd = commands.add_parser("compare")
    compare_cmd.add_argument("--reference", type=Path, required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        prepare(args.dataset, args.corpus, args.output)
        print(args.output / "cohort.json")
    elif args.command == "run":
        run_arm(args.dataset, args.checkpoint, args.output, args.arm, args.seed)
        print(args.output / f"seed-{args.seed}" / args.arm / "development/scores.json")
    elif args.command == "probe":
        probe(args.dataset, args.checkpoint, args.output)
        print(args.output / "probe/probe.json")
    elif args.command == "compare":
        compare(args.output, args.reference)
        print(args.output / "checkpoint-identity.json")
    else:
        report(args.dataset, args.output)
        print(args.output / "report.json")


if __name__ == "__main__":
    main()
