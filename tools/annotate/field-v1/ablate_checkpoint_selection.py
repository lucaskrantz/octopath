"""Re-measure the two supplemented arms with checkpoint selection held to the control.

T-018 and T-020 both selected an earlier development checkpoint than the video-only control, so
their matched-update comparison bundled the supplement with an early stop: the overlay-free
hard-clip arm was scored at update 90 of its 270 and the empty-interval arm at update 54. This
runner refits both committed cohorts and scores the checkpoint at the end of the same 270-update
budget (the `final-epoch` rule) instead of the development-selected best, reports the
`development-selected` checkpoint each arm was published with, and repeats the comparison with
the control's 30-epoch schedule as a labelled secondary arm.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import yaml
from ablate_empty_intervals import prepare as prepare_empty_intervals
from ablate_hard_clip_overlays import prepare as prepare_hard_clip_overlays
from ablate_hard_clips import DETECTOR_KIND, inventory, replay, score_delta
from ablate_seed_variance import torch_load, weights_digest
from compare_detectors import (
    CONFIDENCE_LEVELS,
    RF_PRETRAINED_SHA256,
    RF_TRAINING,
    fit_rf,
    frozen_field,
    score,
)

from octopus.datasets.manifest import load_manifest
from octopus.io import checksum, read_json, write_json

REVIEW = Path(__file__).resolve().parent
T017_REPORT = REVIEW / "verification/hard-clips-ablation-report.json"
T018_COHORT = REVIEW / "verification/hard-clips-overlay-cohort.json"
T018_REPORT = REVIEW / "verification/hard-clips-overlay-report.json"
T020_COHORT = REVIEW / "verification/empty-intervals-cohort.json"
T020_REPORT = REVIEW / "verification/empty-intervals-report.json"
STILLS_REPORT = REVIEW / "verification/stills-ablation-report.json"
CONTROL = "video-only"
CONTROL_FIT = "video-only-matched-30"
BATCH = RF_TRAINING["batch_size"]
PROCESS_SEED = RF_TRAINING["seed"]
MATCHED_UPDATES = 270
EQUAL_UPDATES = 540
WEIGHT_GROUPS = ("model", "train_model", "ema")
PRIMARY_RULE = "final-epoch"
PUBLISHED_RULE = "development-selected"
SCORE_DIRS = {PRIMARY_RULE: "development-final", PUBLISHED_RULE: "development-selected"}
TRACKER_WEIGHTS = {PRIMARY_RULE: "last", PUBLISHED_RULE: "best"}
OPERATING_POINT_FIELDS = (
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
# The quantities the ticket asks about: confidence-0.50 precision and recall, the confidence-0.10
# operating point, the empty-frame, small and camouflage strata, and matched forecast histories.
COMPARED_SCALARS = (
    "ap50",
    "ap50_95",
    "precision@0.50",
    "recall@0.50",
    "true_positives@0.50",
    "precision@0.10",
    "recall@0.10",
    "true_positives@0.10",
    "false_positives_on_negative_frames@0.50",
    "false_positives_on_negative_frames@0.10",
    "matched_small_boxes@0.50",
    "matched_small_boxes@0.10",
    "matched_camouflage_boxes@0.50",
    "matched_camouflage_boxes@0.10",
)
COMPARED_TRACKING = ("matched_instances", "matched_forecast_ready_histories")

# The two submitted supplement cohorts, rebuilt through their own prepare paths.
COHORTS = {
    "hard-clips": {
        "prepare": prepare_hard_clip_overlays,
        "committed": T018_COHORT,
        "published_report": T018_REPORT,
        "arm": "video-plus-hard-clips",
        "frames_key": "hard_clip_frames",
        "frames": 37,
    },
    "empty-frames": {
        "prepare": prepare_empty_intervals,
        "committed": T020_COHORT,
        "published_report": T020_REPORT,
        "arm": "video-plus-empty-frames",
        "frames_key": "empty_frames",
        "frames": 38,
    },
}

# Every fit this study reports. The matched-update fits spend 270 optimizer updates; the
# equal-schedule fits spend the control's 30 epochs at the supplement's 18 minibatches.
FITS = {
    CONTROL_FIT: {
        "arm": CONTROL,
        "cohort": None,
        "epochs": 30,
        "minibatches": 9,
        "updates": MATCHED_UPDATES,
        "role": "control",
    },
    "video-plus-hard-clips-matched-15": {
        "arm": "video-plus-hard-clips",
        "cohort": "hard-clips",
        "epochs": 15,
        "minibatches": 18,
        "updates": MATCHED_UPDATES,
        "role": "primary-supplement",
    },
    "video-plus-empty-frames-matched-15": {
        "arm": "video-plus-empty-frames",
        "cohort": "empty-frames",
        "epochs": 15,
        "minibatches": 18,
        "updates": MATCHED_UPDATES,
        "role": "primary-supplement",
    },
    "video-plus-hard-clips-equal-30": {
        "arm": "video-plus-hard-clips",
        "cohort": "hard-clips",
        "epochs": 30,
        "minibatches": 18,
        "updates": EQUAL_UPDATES,
        "role": "equal-schedule-supplement",
    },
    "video-plus-empty-frames-equal-30": {
        "arm": "video-plus-empty-frames",
        "cohort": "empty-frames",
        "epochs": 30,
        "minibatches": 18,
        "updates": EQUAL_UPDATES,
        "role": "equal-schedule-supplement",
    },
}

SELECTION_RULES = {
    PRIMARY_RULE: (
        "Score the checkpoint saved at the end of the last scheduled epoch "
        "(training/weights/last.pt) for every arm, so each arm is measured after exactly the "
        "same number of optimizer updates: 270 for the matched-update comparison and 540 for "
        "the equal-schedule arm. No development-selected checkpoint is consulted, so no arm is "
        "scored before the end of its budget and no arm can stop earlier than another."
    ),
    PUBLISHED_RULE: (
        "Score the checkpoint the pinned trainer selected on the 23 prepared development images "
        "(training/weights/best.pt), which is what T-017, T-018 and T-020 published. Recorded "
        "for reproduction only: it is the confounded selection this ticket separates, because "
        "it stops each supplemented arm at whichever early epoch minimised development loss."
    ),
}


def rights_check(corpus: Path, cohort: dict, frames_key: str) -> dict:
    """Re-read the corpus manifest and record the provenance of every supplement frame."""
    sources, assets = load_manifest(corpus)
    by_id = {asset.asset_id: asset for asset in assets}
    by_source = {source.source_id: source for source in sources}
    supplement = [by_id[row["asset_id"]] for row in cohort[frames_key]]
    split = read_json(REVIEW / "verification/split.json")["assets"]
    field_groups = {entry[0] for entry in split.values()}
    groups = sorted({asset.recording_group_id for asset in supplement})
    record = {
        "recording_groups": groups,
        "frames": len(supplement),
        "training_permitted_frames": sum(
            "training" in by_source[asset.source_id].permitted_uses for asset in supplement
        ),
        "license_verified_frames": sum(
            asset.license_status == "verified"
            and by_source[asset.source_id].status == "verified"
            and bool(by_source[asset.source_id].license)
            and bool(by_source[asset.source_id].version)
            for asset in supplement
        ),
        "frames_in_field_v1_split": sum(asset.asset_id in split for asset in supplement),
        "recording_groups_in_field_v1_split": sorted(group for group in groups if group in field_groups),
    }
    if (
        record["training_permitted_frames"] != len(supplement)
        or record["license_verified_frames"] != len(supplement)
        or record["frames_in_field_v1_split"]
        or record["recording_groups_in_field_v1_split"]
    ):
        raise ValueError("a supplement frame lacks training rights or overlaps the field-v1 split")
    return record


def prepare_cohorts(dataset: Path, corpus: Path, output: Path) -> dict:
    """Rebuild both committed cohorts through their own prepare paths and compare the bytes."""
    benchmark, prepared = frozen_field(dataset)
    records = {}
    for name, spec in COHORTS.items():
        staged = output / name
        rebuilt_now = not (staged / "cohort.json").is_file()
        if rebuilt_now:
            spec["prepare"](dataset, corpus, staged)
        rebuilt = (staged / "cohort.json").read_bytes()
        if rebuilt != spec["committed"].read_bytes():
            raise ValueError(f"the rebuilt {name} cohort differs from the committed one")
        cohort = read_json(staged / "cohort.json")
        fit = FITS[f"{spec['arm']}-matched-15"]
        if (
            cohort["field_benchmark_fingerprint"] != benchmark["fingerprint"]
            or cohort["field_prepared_fingerprint"] != prepared.name
            or len(cohort[spec["frames_key"]]) != spec["frames"]
            or cohort["epochs"][spec["arm"]] != fit["epochs"]
            or cohort["minibatches_per_epoch"][spec["arm"]] != fit["minibatches"]
            or cohort["matched_optimizer_updates"] != fit["updates"]
        ):
            raise ValueError(f"the {name} cohort does not describe the reported supplement arm")
        records[name] = {
            "committed_sha256": checksum(spec["committed"]),
            "rebuilt_sha256": sha256(rebuilt).hexdigest(),
            "byte_identical_to_committed": True,
            "rebuilt_in_this_run": rebuilt_now,
            "version": cohort["version"],
            "review_evidence_sha256": cohort["review_evidence_sha256"],
            "supplement_arm": spec["arm"],
            "supplement_frames": len(cohort[spec["frames_key"]]),
            "training_frames": {arm: len(items) for arm, items in cohort["training_arms"].items()},
            "development_frames": len(cohort["video_exports"]["val"]),
            "duplicate_check": cohort["duplicate_check"],
            "rights_check": rights_check(corpus, cohort, spec["frames_key"]),
        }
    write_json(output / "cohorts.json", {"schema_version": 1, "cohorts": records})
    return records


def digests(checkpoint: Path) -> dict:
    """Per-group weight digests, the identity that is stable across output directories."""
    payload = torch_load(checkpoint)
    return {group: weights_digest(payload[group]) for group in WEIGHT_GROUPS}


def fit_targets(output: Path, spec: dict, prepared: Path) -> tuple[Path, dict, str]:
    reference = read_json(output / (spec["cohort"] or "hard-clips") / "cohort.json")
    training_arm = spec["arm"] if spec["cohort"] else CONTROL
    target = prepared if spec["cohort"] is None else output / spec["cohort"] / "supplemented"
    if (
        inventory(target, "train") != reference["training_arms"][training_arm]
        or inventory(target, "val") != reference["video_exports"]["val"]
    ):
        raise ValueError("training or development export differs from the audited cohort")
    if target != prepared and ((target / "images/test").exists() or (target / "labels/test").exists()):
        raise ValueError("the supplemental projection must contain only train and val")
    return target, reference, training_arm


def run_fit(dataset: Path, checkpoint: Path, output: Path, name: str) -> None:
    """Fit one arm at one schedule and score both the final and the selected checkpoint."""
    spec = FITS[name]
    benchmark, prepared = frozen_field(dataset)
    run = output / "fits" / name
    if run.exists():
        raise FileExistsError(f"{name} is already fitted at {run}")
    if spec["minibatches"] * spec["epochs"] != spec["updates"]:
        raise ValueError(f"{name} does not carry the declared optimizer-update budget")
    target, cohort, training_arm = fit_targets(output, spec, prepared)

    result = fit_rf(target, checkpoint, run, epochs=spec["epochs"], batch=BATCH)
    resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
    train_images = len(cohort["training_arms"][training_arm])
    minibatches = train_images // resolved["batch"]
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
        raise ValueError(f"{name} did not run the declared schedule under the pinned seed")
    selected, final = run / "training/weights/best.pt", run / "training/weights/last.pt"
    selected_digests, final_digests = digests(selected), digests(final)
    record = {
        **result,
        "fit": name,
        "role": spec["role"],
        "arm": spec["arm"],
        "cohort": spec["cohort"],
        "epochs": spec["epochs"],
        "batch": resolved["batch"],
        "train_images": train_images,
        "minibatches_per_epoch": minibatches,
        "optimizer_updates": updates,
        "development_images_for_checkpoint_selection": len(cohort["video_exports"]["val"]),
        "final_epoch": result["completed_epochs"],
        "updates_at_selected_checkpoint": result["best_epoch"] * minibatches,
        "updates_at_final_checkpoint": updates,
        "best_weights_sha256": selected_digests,
        "last_weights_sha256": final_digests,
        "selected_and_final_weights_identical": selected_digests == final_digests,
        "resolved_training": {
            key: value for key, value in resolved.items() if key not in {"data", "project"}
        },
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "cohort_sha256": (
            checksum(output / spec["cohort"] / "cohort.json") if spec["cohort"] else None
        ),
        "training_fingerprint": cohort["training_fingerprints"][training_arm],
    }
    write_json(run / "run.json", record)
    score(dataset, DETECTOR_KIND, selected, run / SCORE_DIRS[PUBLISHED_RULE])
    score(dataset, DETECTOR_KIND, final, run / SCORE_DIRS[PRIMARY_RULE])
    print(run / "run.json")


def replay_fit(dataset: Path, output: Path, name: str, rule: str) -> None:
    """Replay ByteTrack on one fit's final or development-selected checkpoint."""
    run = output / "fits" / name
    weights = TRACKER_WEIGHTS[rule]
    record = read_json(run / "run.json")
    expected = (
        record["last_checkpoint_sha256"]
        if rule == PRIMARY_RULE
        else record["best_checkpoint_sha256"]
    )
    if checksum(run / f"training/weights/{weights}.pt") != expected:
        raise ValueError(f"{name} {rule} checkpoint changed after training")
    report = replay(dataset, output / "fits", name, weights=weights)
    if report["checkpoint_sha256"] != expected or report["weights"] != weights:
        raise ValueError(f"{name} {rule} replay used a different checkpoint")
    print(output / "fits" / f"replay-{name}-{weights}.json")


def schedule_summary(record: dict) -> dict:
    return {
        "fit": record["fit"],
        "role": record["role"],
        "arm": record["arm"],
        "cohort": record["cohort"],
        "epochs": record["epochs"],
        "batch": record["batch"],
        "train_images": record["train_images"],
        "minibatches_per_epoch": record["minibatches_per_epoch"],
        "optimizer_updates": record["optimizer_updates"],
        "completed_epochs": record["completed_epochs"],
        "selected_epoch": record["best_epoch"],
        "final_epoch": record["final_epoch"],
        "updates_at_selected_checkpoint": record["updates_at_selected_checkpoint"],
        "updates_at_final_checkpoint": record["updates_at_final_checkpoint"],
        "selected_coco_ap50": record["best_coco_ap50"],
        "selected_coco_ap50_95": record["best_coco_ap50_95"],
        "best_checkpoint_sha256": record["best_checkpoint_sha256"],
        "last_checkpoint_sha256": record["last_checkpoint_sha256"],
        "best_weights_sha256": record["best_weights_sha256"],
        "last_weights_sha256": record["last_weights_sha256"],
        "selected_and_final_weights_identical": record["selected_and_final_weights_identical"],
        "process_seed": record["process_seed"],
        "torch_threads": record["torch_threads"],
        "elapsed_seconds": record["elapsed_seconds"],
        "training_fingerprint": record["training_fingerprint"],
    }


def scalars(quality: dict) -> dict:
    row = {
        "ap50": quality["ap50"],
        "ap50_95": quality["ap50_95"],
        "reviewed_frames": quality["reviewed_frames"],
        "negative_frames": quality["negative_frames"],
        "reference_boxes": quality["reference_boxes"],
        "reference_small_boxes": quality["reference_small_boxes"],
        "reference_camouflage_boxes": quality["reference_camouflage_boxes"],
    }
    if [point["confidence"] for point in quality["operating_points_iou50"]] != list(
        CONFIDENCE_LEVELS
    ):
        raise ValueError("unexpected confidence thresholds")
    for point in quality["operating_points_iou50"]:
        for field in OPERATING_POINT_FIELDS:
            row[f"{field}@{point['confidence']:.2f}"] = point[field]
    return row


def distance(control: float | int | None, treatment: float | int | None) -> float | None:
    """Absolute gap to the control, undefined when either side has no value at that threshold."""
    if control is None or treatment is None:
        return None
    return abs(treatment - control)


def tracking(entry: dict) -> dict:
    def totals(metrics: dict, history: dict, suppression: dict) -> dict:
        return {
            "matched_instances": metrics["matched_instances"],
            "ground_truth_instances": metrics["ground_truth_instances"],
            "false_positives": metrics["false_positives"],
            "misses": metrics["misses"],
            "matched_forecast_ready_histories": history["matched_history_ready"],
            "forecast_suppression_counts": suppression,
        }

    return {
        "weights": entry["weights"],
        "checkpoint_sha256": entry["checkpoint_sha256"],
        "per_clip": {
            clip: {
                "audited_camera_mode": value["audited_camera_mode"],
                **totals(
                    {
                        "matched_instances": value["forecast_history"]["matched_instances"],
                        "ground_truth_instances": value["forecast_history"]["reference_instances"],
                        "false_positives": value["metrics"]["false_positives"],
                        "misses": value["metrics"]["misses"],
                    },
                    value["forecast_history"],
                    value["forecast_suppression_counts"],
                ),
                "mantle_motion": value.get("mantle_motion", []),
            }
            for clip, value in entry["clips"].items()
        },
        "all_clips": totals(
            entry["all_clips"]["metrics"],
            entry["all_clips"]["forecast_history"],
            entry["all_clips"]["forecast_suppression_counts"],
        ),
    }


def tracking_delta(control: dict, treatment: dict) -> dict:
    def diff(left: dict, right: dict) -> dict:
        return {
            "matched_instances": right["matched_instances"] - left["matched_instances"],
            "matched_forecast_ready_histories": (
                right["matched_forecast_ready_histories"]
                - left["matched_forecast_ready_histories"]
            ),
            "ground_truth_instances": right["ground_truth_instances"]
            - left["ground_truth_instances"],
        }

    return {
        "all_clips": diff(control["all_clips"], treatment["all_clips"]),
        "per_clip": {
            clip: diff(control["per_clip"][clip], treatment["per_clip"][clip])
            for clip in control["per_clip"]
        },
    }


def split_reservation(cohorts: dict[str, dict]) -> dict:
    """Show the reserved field-v1 test groups never entered training, selection or scoring."""
    split = read_json(REVIEW / "verification/split.json")["assets"]
    by_split: dict[str, dict[str, str]] = {}
    for asset_id, (group, part, _) in split.items():
        by_split.setdefault(part, {})[asset_id] = group
    field_groups = {group for entries in by_split.values() for group in entries.values()}

    def asset_of(name: str) -> str:
        return name.rsplit("-", 1)[0]

    records = {}
    for name, cohort in cohorts.items():
        frames = cohort[COHORTS[name]["frames_key"]]
        supplement = {row["asset_id"] for row in frames}
        supplement_groups = {row["recording_group_id"] for row in frames}
        trained = {}
        for arm, items in cohort["training_arms"].items():
            trained[arm] = set(items)
            for image in trained[arm]:
                asset = asset_of(image)
                if asset in by_split["test"] or asset in supplement:
                    continue
                if asset not in by_split["train"]:
                    raise ValueError(f"{arm} trains on {asset}, outside the training groups")
        added = trained[COHORTS[name]["arm"]] - trained[CONTROL]
        if {asset_of(image) for image in added} != supplement:
            raise ValueError(f"the {name} arm added frames outside its reviewed supplement")
        if supplement_groups & field_groups:
            raise ValueError(f"a {name} recording group belongs to the field-v1 split")
        for part in ("train", "val"):
            if {asset_of(image) for image in cohort["video_exports"][part]} != set(
                by_split[part]
            ):
                raise ValueError(f"the {name} {part} export is not the frozen split")
        records[name] = {
            "arm": COHORTS[name]["arm"],
            "supplement_frame_assets": sorted(supplement),
            "supplement_recording_groups": sorted(supplement_groups),
            "train_recording_groups": sorted(set(by_split["train"].values())),
            "development_recording_groups": sorted(set(by_split["val"].values())),
            "test_recording_groups": sorted(set(by_split["test"].values())),
            "reserved_test_assets": sorted(by_split["test"]),
            "supplement_images_in_training_arm": len(added),
            "test_images_in_any_training_arm": sum(
                asset_of(image) in by_split["test"]
                for items in trained.values()
                for image in items
            ),
            "training_frames_outside_training_groups_and_supplement": 0,
            "development_frames_outside_development_groups": 0,
            "checkpoint_selection_images": len(cohort["video_exports"]["val"]),
            "operating_point_rows_split": (
                "development groups only: score() reads the benchmark's val assets"
            ),
        }
    return records


def report(dataset: Path, output: Path) -> None:
    benchmark, prepared = frozen_field(dataset)
    rebuilt = read_json(output / "cohorts.json")["cohorts"]
    cohorts = {}
    for name, spec in COHORTS.items():
        cohort = read_json(output / name / "cohort.json")
        if (
            (output / name / "cohort.json").read_bytes() != spec["committed"].read_bytes()
            or checksum(spec["committed"]) != rebuilt[name]["committed_sha256"]
            or rebuilt[name]["supplement_arm"] != spec["arm"]
            or inventory(prepared, "train") != cohort["training_arms"][CONTROL]
            or inventory(prepared, "val") != cohort["video_exports"]["val"]
            or inventory(output / name / "supplemented", "train")
            != cohort["training_arms"][spec["arm"]]
            or inventory(output / name / "supplemented", "val") != cohort["video_exports"]["val"]
        ):
            raise ValueError(f"the {name} cohort or its training exports changed after fitting")
        cohorts[name] = cohort
    if cohorts["hard-clips"]["video_exports"] != cohorts["empty-frames"]["video_exports"]:
        raise ValueError("the two cohorts disagree about the frozen field-v1 video export")

    fits, development, backends = {}, {}, {}
    for name, spec in FITS.items():
        run = output / "fits" / name
        record = read_json(run / "run.json")
        resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
        backends[name] = {k: v for k, v in resolved.items() if k not in {"data", "project"}}
        if (
            record["fit"] != name
            or record["role"] != spec["role"]
            or record["process_seed"] != PROCESS_SEED
            or record["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
            or record["completed_epochs"] != spec["epochs"]
            or record["epochs"] != spec["epochs"]
            or record["minibatches_per_epoch"] != spec["minibatches"]
            or record["optimizer_updates"] != spec["updates"]
            or resolved["epochs"] != spec["epochs"]
            or resolved["seed"] != PROCESS_SEED
            or checksum(run / "training/weights/best.pt") != record["best_checkpoint_sha256"]
            or checksum(run / "training/weights/last.pt") != record["last_checkpoint_sha256"]
        ):
            raise ValueError(f"{name} did not run and save the declared schedule")
        if spec["cohort"] is not None and record["cohort_sha256"] != checksum(
            output / spec["cohort"] / "cohort.json"
        ):
            raise ValueError(f"{name} was fitted against a different cohort")
        fits[name] = schedule_summary(record)
        development[name] = {}
        for rule, weight in (
            (PRIMARY_RULE, "last_checkpoint_sha256"),
            (PUBLISHED_RULE, "best_checkpoint_sha256"),
        ):
            scores = read_json(run / SCORE_DIRS[rule] / "scores.json")
            if (
                scores["checkpoint_sha256"] != record[weight]
                or checksum(run / SCORE_DIRS[rule] / "observations.json")
                != scores["observations_sha256"]
                or scores["benchmark_fingerprint"] != benchmark["fingerprint"]
                or scores["split_fingerprint"] != benchmark["split_fingerprint"]
                or scores["prepared_fingerprint"] != prepared.name
            ):
                raise ValueError(f"{name} {rule} development scores have stale provenance")
            development[name][rule] = {
                "quality": scores["quality"],
                "per_clip": scores["per_clip"],
                "observations_sha256": scores["observations_sha256"],
                "reviewed_rows_fingerprint": scores["reviewed_rows_fingerprint"],
                "scalars": scalars(scores["quality"]),
            }

    # Instrument check: the control must reproduce the T-014, T-017 and T-018 numbers, and each
    # supplemented arm's development-selected checkpoint the report it was published with.
    t017 = read_json(T017_REPORT)
    t018 = read_json(T018_REPORT)
    stills = read_json(STILLS_REPORT)
    control_scalars = development[CONTROL_FIT][PRIMARY_RULE]["scalars"]
    instrument = {
        "control_fit": CONTROL_FIT,
        "control_at_published_selection": scalars(development[CONTROL_FIT][PUBLISHED_RULE]["quality"]),
        "control_at_final_epoch": scalars(development[CONTROL_FIT][PRIMARY_RULE]["quality"]),
        "t014_control": scalars(stills["development"][CONTROL]["quality"]),
        "t017_control": scalars(t017["development"][CONTROL]["quality"]),
        "t018_control": scalars(t018["development"][CONTROL]["quality"]),
        "same_quality_as_t018": development[CONTROL_FIT][PUBLISHED_RULE]["quality"]
        == t018["development"][CONTROL]["quality"],
        "same_per_clip_as_t018": development[CONTROL_FIT][PUBLISHED_RULE]["per_clip"]
        == t018["development"][CONTROL]["per_clip"],
        "same_observations_as_t018": development[CONTROL_FIT][PUBLISHED_RULE][
            "observations_sha256"
        ]
        == t018["development"][CONTROL]["observations_sha256"],
        "same_quality_as_t014": development[CONTROL_FIT][PUBLISHED_RULE]["quality"]
        == stills["development"][CONTROL]["quality"],
        "same_best_epoch_as_t017": fits[CONTROL_FIT]["selected_epoch"]
        == t017["training"][CONTROL]["best_epoch"],
        "same_selected_coco_ap50_as_t017": fits[CONTROL_FIT]["selected_coco_ap50"]
        == t017["training"][CONTROL]["best_coco_ap50"],
        "same_selected_coco_ap50_95_as_t017": fits[CONTROL_FIT]["selected_coco_ap50_95"]
        == t017["training"][CONTROL]["best_coco_ap50_95"],
        "ap50": control_scalars["ap50"],
        "ap50_95": control_scalars["ap50_95"],
        "recall_at_0_50": control_scalars["recall@0.50"],
        "recall_at_0_50_true_positives": control_scalars["true_positives@0.50"],
        "reference_boxes": control_scalars["reference_boxes"],
        "checkpoint_file_sha256_note": (
            "the pinned trainer serialises the run's absolute dataset and project paths into "
            "every checkpoint, so identical weights written to a different output directory "
            "have a different file sha256; the per-group weight digests carry the identity"
        ),
        "supplement_reproduction": {},
    }
    if not all(
        instrument[key]
        for key in (
            "same_quality_as_t018",
            "same_per_clip_as_t018",
            "same_observations_as_t018",
            "same_quality_as_t014",
            "same_best_epoch_as_t017",
            "same_selected_coco_ap50_as_t017",
            "same_selected_coco_ap50_95_as_t017",
        )
    ):
        raise ValueError("the control arm did not reproduce the T-014 and T-017 video-only run")
    for name, spec in COHORTS.items():
        fit = f"{spec['arm']}-matched-15"
        published = read_json(spec["published_report"])
        ours = development[fit][PUBLISHED_RULE]
        if (
            ours["quality"] != published["development"][spec["arm"]]["quality"]
            or ours["per_clip"] != published["development"][spec["arm"]]["per_clip"]
            or ours["observations_sha256"]
            != published["development"][spec["arm"]]["observations_sha256"]
        ):
            raise ValueError(f"the {name} arm did not reproduce the report it was published in")
        instrument["supplement_reproduction"][fit] = {
            "published_report": str(spec["published_report"].relative_to(REVIEW.parents[2])),
            "same_quality": True,
            "same_per_clip": True,
            "same_observations": True,
            "published_selected_epoch": published["training"][spec["arm"]]["best_epoch"],
            "reproduced_selected_epoch": fits[fit]["selected_epoch"],
            "published_selected_checkpoint_sha256": published["training"][spec["arm"]][
                "best_checkpoint_sha256"
            ],
            "reproduced_selected_checkpoint_sha256": fits[fit]["best_checkpoint_sha256"],
            "checkpoint_file_identical": (
                fits[fit]["best_checkpoint_sha256"]
                == published["training"][spec["arm"]]["best_checkpoint_sha256"]
            ),
        }

    # The comparisons this ticket reports: the primary matched-update rule, the published
    # development-selected rule, and the labelled equal-schedule secondary arm.
    plan = (
        (
            "primary_matched_updates_final_epoch",
            PRIMARY_RULE,
            "primary-supplement",
            "270 optimizer updates per arm; every arm scored at update 270",
        ),
        (
            "secondary_equal_schedule_final_epoch",
            PRIMARY_RULE,
            "equal-schedule-supplement",
            "not a matched-update comparison: the supplements run the control's 30-epoch "
            "schedule at 18 minibatches, so they spend 540 optimizer updates against 270",
        ),
        (
            "published_development_selected",
            PUBLISHED_RULE,
            "primary-supplement",
            "the confounded selection T-018 and T-020 published: the supplements are scored at "
            "update 90 and update 54 while the control is scored at update 270",
        ),
    )
    comparisons = {}
    for label, rule, role, note in plan:
        members = [name for name, spec in FITS.items() if spec["role"] == role]
        scored = (
            "updates_at_final_checkpoint" if rule == PRIMARY_RULE else "updates_at_selected_checkpoint"
        )
        comparisons[label] = {
            "rule": rule,
            "note": note,
            "control_fit": CONTROL_FIT,
            "control_optimizer_updates": fits[CONTROL_FIT]["optimizer_updates"],
            "control_updates_at_scored_checkpoint": fits[CONTROL_FIT][scored],
            "supplements": {
                name: {
                    "fit": name,
                    "arm": FITS[name]["arm"],
                    "cohort": FITS[name]["cohort"],
                    "optimizer_updates": fits[name]["optimizer_updates"],
                    "epochs": fits[name]["epochs"],
                    "selected_epoch": fits[name]["selected_epoch"],
                    "final_epoch": fits[name]["final_epoch"],
                    "updates_at_scored_checkpoint": fits[name][scored],
                    "scalars": development[name][rule]["scalars"],
                    "delta": score_delta(
                        development[CONTROL_FIT][rule]["quality"],
                        development[name][rule]["quality"],
                    ),
                    "per_clip_delta": {
                        clip: score_delta(
                            development[CONTROL_FIT][rule]["per_clip"][clip],
                            development[name][rule]["per_clip"][clip],
                        )
                        for clip in development[CONTROL_FIT][rule]["per_clip"]
                    },
                }
                for name in members
            },
        }
    if comparisons["secondary_equal_schedule_final_epoch"]["supplements"][
        "video-plus-hard-clips-equal-30"
    ]["optimizer_updates"] == fits[CONTROL_FIT]["optimizer_updates"]:
        raise ValueError("the equal-schedule arm must not claim a matched-update comparison")
    for entry in comparisons["primary_matched_updates_final_epoch"]["supplements"].values():
        if (
            entry["updates_at_scored_checkpoint"]
            != comparisons["primary_matched_updates_final_epoch"][
                "control_updates_at_scored_checkpoint"
            ]
        ):
            raise ValueError("the primary comparison does not score both arms at the same update")

    replays = {}
    for path in sorted((output / "fits").glob("replay-*.json")):
        entry = read_json(path)
        name = entry["arm"]
        if name not in FITS:
            raise ValueError(f"unexpected replay for {name}")
        rule = next(rule for rule, weights in TRACKER_WEIGHTS.items() if weights == entry["weights"])
        expected = (
            fits[name]["last_checkpoint_sha256"]
            if rule == PRIMARY_RULE
            else fits[name]["best_checkpoint_sha256"]
        )
        if (
            entry["checkpoint_sha256"] != expected
            or entry["resolved_training_epochs"] != fits[name]["epochs"]
        ):
            raise ValueError(f"the {name} {rule} replay does not match its fit")
        replays[f"{name}:{rule}"] = {"fit": name, "rule": rule, **tracking(entry)}
    required = {
        f"{name}:{rule}"
        for name in (CONTROL_FIT,)
        + tuple(n for n, s in FITS.items() if s["role"] == "primary-supplement")
        for rule in (PRIMARY_RULE, PUBLISHED_RULE)
    } | {
        f"{name}:{PRIMARY_RULE}"
        for name, spec in FITS.items()
        if spec["role"] == "equal-schedule-supplement"
    }
    if set(replays) != required:
        raise ValueError(f"unexpected ByteTrack replays: {sorted(set(replays) ^ required)}")
    tracking_deltas = {
        f"{name}:{rule}": tracking_delta(
            replays[f"{CONTROL_FIT}:{rule}"], replays[f"{name}:{rule}"]
        )
        for name in (n for n, s in FITS.items() if s["role"] == "primary-supplement")
        for rule in (PRIMARY_RULE, PUBLISHED_RULE)
    }

    # Does removing the early selection move each supplement toward the video-only control?
    verdict = {}
    for name in (n for n, s in FITS.items() if s["role"] == "primary-supplement"):
        rows = {}
        for key in COMPARED_SCALARS:
            rows[key] = {
                rule: (
                    development[CONTROL_FIT][rule]["scalars"][key],
                    development[name][rule]["scalars"][key],
                )
                for rule in (PUBLISHED_RULE, PRIMARY_RULE)
            }
        for key in COMPARED_TRACKING:
            rows[key] = {
                rule: (
                    replays[f"{CONTROL_FIT}:{rule}"]["all_clips"][key],
                    replays[f"{name}:{rule}"]["all_clips"][key],
                )
                for rule in (PUBLISHED_RULE, PRIMARY_RULE)
            }
        compared = {}
        for key, values in rows.items():
            published = distance(*values[PUBLISHED_RULE])
            final = distance(*values[PRIMARY_RULE])
            if published is None or final is None:
                movement = "unavailable"
            elif final < published:
                movement = "toward-control"
            elif final > published:
                movement = "away-from-control"
            else:
                movement = "unchanged"
            compared[key] = {
                "control_at_published_selection": values[PUBLISHED_RULE][0],
                "control_at_final_epoch": values[PRIMARY_RULE][0],
                "supplement_at_published_selection": values[PUBLISHED_RULE][1],
                "supplement_at_final_epoch": values[PRIMARY_RULE][1],
                "distance_at_published_selection": published,
                "distance_at_final_epoch": final,
                "movement": movement,
            }
        verdict[name] = {
            "arm": FITS[name]["arm"],
            "control_fit": CONTROL_FIT,
            "updates_at_control_checkpoint": fits[CONTROL_FIT]["updates_at_final_checkpoint"],
            "updates_at_published_selection": fits[name]["updates_at_selected_checkpoint"],
            "updates_at_final_epoch": fits[name]["updates_at_final_checkpoint"],
            "distance_to_control": compared,
            **{
                movement: sorted(
                    key for key, row in compared.items() if row["movement"] == movement
                )
                for movement in (
                    "toward-control",
                    "away-from-control",
                    "unchanged",
                    "unavailable",
                )
            },
        }

    differences = {
        name: {
            key: [backends[CONTROL_FIT][key], backends[name][key]]
            for key in backends[CONTROL_FIT]
            if backends[CONTROL_FIT][key] != backends[name][key]
        }
        for name in FITS
        if name != CONTROL_FIT
    }
    for name, differing in differences.items():
        expected = {"epochs", "patience"} if FITS[name]["epochs"] != FITS[CONTROL_FIT]["epochs"] else set()
        if set(differing) != expected:
            raise ValueError(f"{name} resolved trainer options differ unexpectedly: {differing}")

    control_scores = read_json(output / "fits" / CONTROL_FIT / SCORE_DIRS[PRIMARY_RULE] / "scores.json")
    write_json(
        output / "report.json",
        {
            "schema_version": 1,
            "field_benchmark_fingerprint": benchmark["fingerprint"],
            "field_split_fingerprint": benchmark["split_fingerprint"],
            "reviewed_video_rows_fingerprint": development[CONTROL_FIT][PUBLISHED_RULE][
                "reviewed_rows_fingerprint"
            ],
            "matched_optimizer_updates": MATCHED_UPDATES,
            "equal_schedule_optimizer_updates": EQUAL_UPDATES,
            "selection_rules": SELECTION_RULES,
            "fits": fits,
            "resolved_backends": backends,
            "resolved_backend_differences_vs_control": differences,
            "development": development,
            "comparisons": comparisons,
            "tracking_replay": replays,
            "tracking_deltas": tracking_deltas,
            "verdict": verdict,
            "instrument_check": instrument,
            "split_reservation": split_reservation(cohorts),
            "cohort_rebuild": rebuilt,
            "inference": control_scores["inference"],
            "dependency_versions": control_scores["benchmark"]["dependency_versions"],
        },
    )
    print(output / "report.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--corpus", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--fit", choices=tuple(FITS), required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    replay_cmd = commands.add_parser("replay")
    replay_cmd.add_argument("--fit", choices=tuple(FITS), required=True)
    replay_cmd.add_argument("--rule", choices=tuple(SELECTION_RULES), required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        prepare_cohorts(args.dataset, args.corpus, args.output)
        print(args.output / "cohorts.json")
    elif args.command == "run":
        run_fit(args.dataset, args.checkpoint, args.output, args.fit)
    elif args.command == "replay":
        replay_fit(args.dataset, args.output, args.fit, args.rule)
    else:
        report(args.dataset, args.output)


if __name__ == "__main__":
    main()
