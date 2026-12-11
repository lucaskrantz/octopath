"""Bound seed variance on the overlay-free hard-clip arm under T-021's final-epoch rule.

T-021 scored every arm at the checkpoint ending its own last scheduled epoch and found the
overlay-free hard-clip arm nine confidence-0.50 boxes and five forecast-ready histories short of
the video-only control at a matched 270 optimizer updates, while a labelled 540-update
equal-schedule run passed the control. Both statements rest on one fit per arm, and T-019 showed
what one fit can hide. This runner refits the control and the overlay-free arm under several
process seeds at the matched 270-update budget, refits the 540-update equal-schedule arm under
the same seeds, and reports per-seed values and their spread.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median

import cv2
import yaml
from ablate_checkpoint_selection import (
    COMPARED_SCALARS,
    COMPARED_TRACKING,
    CONTROL,
    PRIMARY_RULE,
    SCORE_DIRS,
    TRACKER_WEIGHTS,
    digests,
    rights_check,
    scalars,
    split_reservation,
    tracking,
)
from ablate_hard_clip_overlays import prepare as prepare_hard_clip_overlays
from ablate_hard_clips import DETECTOR_KIND, MATCHED_UPDATES, inventory, replay, score_delta
from ablate_seed_variance import epochs_run, torch_load, weights_digest
from compare_detectors import RF_PRETRAINED_SHA256, RF_TRAINING, fit_rf, frozen_field, score

from octopus.io import checksum, read_json, write_json

REVIEW = Path(__file__).resolve().parent
T018_COHORT = REVIEW / "verification/hard-clips-overlay-cohort.json"
T018_REPORT = REVIEW / "verification/hard-clips-overlay-report.json"
T021_REPORT = REVIEW / "verification/checkpoint-selection-report.json"
COHORT_FRAMES_KEY = "hard_clip_frames"
COHORT_NAME = "hard-clips"
COHORT_COMMITTED = T018_COHORT
SUPPLEMENT = "video-plus-hard-clips"
BATCH = RF_TRAINING["batch_size"]
MATCHED_MINIBATCHES = 18
CONTROL_MINIBATCHES = 9
EQUAL_UPDATES = 540
# Seed 42 runs the recipe T-021 published, so its final-epoch fit is the instrument check; the
# two further seeds are distinct processes, as in T-019.
STUDY_SEEDS = (42, 7, 2024)
T021_CONTROL_FIT = f"{CONTROL}-matched-30"
T021_SUPPLEMENT_FIT = "video-plus-hard-clips-matched-15"
T021_EQUAL_FIT = "video-plus-hard-clips-equal-30"
# The confidence-0.50 and confidence-0.10 operating points, in the order CONFIDENCE_LEVELS sets.
HIGH, LOW = 0.50, 0.10
VARIED_SEED_FIELD = "seed"


def fits() -> dict[str, dict]:
    """Every fit this study runs: control and supplement at 270 updates, equal arm at 540."""
    plan: dict[str, dict] = {}
    for seed in STUDY_SEEDS:
        plan[f"{CONTROL}-seed-{seed}"] = {
            "arm": CONTROL,
            "cohort": None,
            "epochs": 30,
            "minibatches": CONTROL_MINIBATCHES,
            "updates": MATCHED_UPDATES,
            "role": "control",
            "seed": seed,
        }
        plan[f"{SUPPLEMENT}-seed-{seed}"] = {
            "arm": SUPPLEMENT,
            "cohort": COHORT_NAME,
            "epochs": 15,
            "minibatches": MATCHED_MINIBATCHES,
            "updates": MATCHED_UPDATES,
            "role": "primary-supplement",
            "seed": seed,
        }
        plan[f"{SUPPLEMENT}-equal-30-seed-{seed}"] = {
            "arm": SUPPLEMENT,
            "cohort": COHORT_NAME,
            "epochs": 30,
            "minibatches": MATCHED_MINIBATCHES,
            "updates": EQUAL_UPDATES,
            "role": "equal-schedule-supplement",
            "seed": seed,
        }
    return plan


def fit_name(arm: str, seed: int) -> str:
    return f"{arm}-seed-{seed}"


def equal_fit_name(seed: int) -> str:
    return f"{SUPPLEMENT}-equal-30-seed-{seed}"


def prepare_cohort(dataset: Path, corpus: Path, output: Path) -> dict:
    """Rebuild the committed overlay-free cohort through its own prepare path and compare bytes."""
    benchmark, prepared = frozen_field(dataset)
    staged = output / COHORT_NAME
    rebuilt_now = not (staged / "cohort.json").is_file()
    if rebuilt_now:
        prepare_hard_clip_overlays(dataset, corpus, staged)
    rebuilt = (staged / "cohort.json").read_bytes()
    if rebuilt != COHORT_COMMITTED.read_bytes():
        raise ValueError("the rebuilt overlay-free cohort differs from the committed one")
    cohort = read_json(staged / "cohort.json")
    if (
        cohort["field_benchmark_fingerprint"] != benchmark["fingerprint"]
        or cohort["field_prepared_fingerprint"] != prepared.name
        or len(cohort[COHORT_FRAMES_KEY]) != 37
        or cohort["epochs"][SUPPLEMENT] != 15
        or cohort["minibatches_per_epoch"][SUPPLEMENT] != MATCHED_MINIBATCHES
        or cohort["matched_optimizer_updates"] != MATCHED_UPDATES
    ):
        raise ValueError("the overlay-free cohort does not describe the reported supplement arm")
    record = {
        "committed_sha256": checksum(COHORT_COMMITTED),
        "rebuilt_sha256": sha256(rebuilt).hexdigest(),
        "byte_identical_to_committed": True,
        "rebuilt_in_this_run": rebuilt_now,
        "version": cohort["version"],
        "review_evidence_sha256": cohort["review_evidence_sha256"],
        "supplement_arm": SUPPLEMENT,
        "supplement_frames": len(cohort[COHORT_FRAMES_KEY]),
        "training_frames": {arm: len(items) for arm, items in cohort["training_arms"].items()},
        "development_frames": len(cohort["video_exports"]["val"]),
        "duplicate_check": cohort["duplicate_check"],
        "rights_check": rights_check(corpus, cohort, COHORT_FRAMES_KEY),
    }
    write_json(output / "cohorts.json", {"schema_version": 1, "cohorts": {COHORT_NAME: record}})
    return record


def targets(output: Path, spec: dict, prepared: Path) -> tuple[Path, dict]:
    """The audited training and development export for one arm, checked against the cohort."""
    cohort = read_json(output / COHORT_NAME / "cohort.json")
    target = prepared if spec["cohort"] is None else output / COHORT_NAME / "supplemented"
    if (
        inventory(target, "train") != cohort["training_arms"][spec["arm"]]
        or inventory(target, "val") != cohort["video_exports"]["val"]
    ):
        raise ValueError("training or development export differs from the audited cohort")
    if target != prepared and ((target / "images/test").exists() or (target / "labels/test").exists()):
        raise ValueError("the supplemental projection must contain only train and val")
    return target, cohort


def run_fit(dataset: Path, checkpoint: Path, output: Path, name: str) -> None:
    """Fit one arm at one schedule under one process seed and score its final-epoch checkpoint."""
    spec = fits()[name]
    benchmark, prepared = frozen_field(dataset)
    run = output / "fits" / name
    if run.exists():
        raise FileExistsError(f"{name} is already fitted at {run}")
    if spec["minibatches"] * spec["epochs"] != spec["updates"]:
        raise ValueError(f"{name} does not carry the declared optimizer-update budget")
    target, cohort = targets(output, spec, prepared)

    result = fit_rf(
        target, checkpoint, run, epochs=spec["epochs"], batch=BATCH, seed=spec["seed"]
    )
    resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
    train_images = len(cohort["training_arms"][spec["arm"]])
    minibatches = train_images // resolved["batch"]
    updates = minibatches * result["completed_epochs"]
    if (
        result["process_seed"] != spec["seed"]
        or result["requested_training"]["seed"] != spec["seed"]
        or result["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
        or result["completed_epochs"] != spec["epochs"]
        or resolved["epochs"] != spec["epochs"]
        or resolved["patience"] != spec["epochs"]
        or resolved["seed"] != spec["seed"]
        or minibatches != spec["minibatches"]
        or updates != spec["updates"]
    ):
        raise ValueError(f"{name} did not run the declared schedule under the requested seed")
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
        "last_model_weights_sha256": weights_digest(torch_load(final)["model"]),
        "selected_and_final_weights_identical": selected_digests == final_digests,
        "validation_trajectory": epochs_run(run),
        "resolved_training": {
            key: value for key, value in resolved.items() if key not in {"data", "project"}
        },
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "cohort_sha256": checksum(output / COHORT_NAME / "cohort.json"),
        "training_fingerprint": cohort["training_fingerprints"][spec["arm"]],
    }
    write_json(run / "run.json", record)
    score(dataset, DETECTOR_KIND, final, run / SCORE_DIRS[PRIMARY_RULE])
    print(run / "run.json")


def replay_fit(dataset: Path, output: Path, name: str) -> None:
    """Replay ByteTrack on one fit's final-epoch checkpoint."""
    run = output / "fits" / name
    record = read_json(run / "run.json")
    expected = record["last_checkpoint_sha256"]
    if checksum(run / "training/weights/last.pt") != expected:
        raise ValueError(f"{name} final checkpoint changed after training")
    report = replay(dataset, output / "fits", name, weights=TRACKER_WEIGHTS[PRIMARY_RULE])
    if report["checkpoint_sha256"] != expected or report["weights"] != "last":
        raise ValueError(f"{name} replay used a different checkpoint")
    print(output / "fits" / f"replay-{name}-last.json")


def spread(values: list) -> dict:
    """Minimum, median, maximum and range of one measure across the fitted seeds."""
    defined = [value for value in values if value is not None]
    row = {
        "values": values,
        "defined_values": len(defined),
        "minimum": min(defined) if defined else None,
        "median": median(defined) if defined else None,
        "maximum": max(defined) if defined else None,
        "range": max(defined) - min(defined) if defined else None,
    }
    return row


def scalar_delta(control: dict, treatment: dict) -> dict:
    """Treatment minus control for every scalar measure; undefined where either side has none."""
    return {
        key: (
            None
            if control[key] is None or treatment[key] is None
            else treatment[key] - control[key]
        )
        for key in control
    }


def operating_point(quality: dict, confidence: float) -> dict:
    points = {round(point["confidence"], 2): point for point in quality["operating_points_iou50"]}
    return points[confidence]


def schedule(record: dict) -> dict:
    return {
        "fit": record["fit"],
        "role": record["role"],
        "arm": record["arm"],
        "seed": record["process_seed"],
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
        "torch_threads": record["torch_threads"],
        "elapsed_seconds": record["elapsed_seconds"],
        "training_fingerprint": record["training_fingerprint"],
    }


def trajectory_summary(trajectory: dict) -> dict:
    epochs = sorted(trajectory, key=int)
    return {
        "epochs": len(epochs),
        "first_epoch": trajectory[epochs[0]],
        "last_epoch": trajectory[epochs[-1]],
        "map50": [trajectory[key]["map50"] for key in epochs],
        "map50_95": [trajectory[key]["map50_95"] for key in epochs],
        "train_loss": [trajectory[key]["train_loss"] for key in epochs],
    }


def load_fit(output: Path, name: str, benchmark: dict, prepared: Path, cohort: dict) -> dict:
    """Read one fit back from disk and re-verify its schedule, score provenance and digests."""
    spec = fits()[name]
    run = output / "fits" / name
    record = read_json(run / "run.json")
    resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
    train_images = len(cohort["training_arms"][spec["arm"]])
    update_count = (train_images // resolved["batch"]) * record["completed_epochs"]
    if (
        record["fit"] != name
        or record["role"] != spec["role"]
        or record["arm"] != spec["arm"]
        or record["process_seed"] != spec["seed"]
        or resolved["seed"] != spec["seed"]
        or record["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
        or record["epochs"] != spec["epochs"]
        or record["completed_epochs"] != spec["epochs"]
        or record["minibatches_per_epoch"] != spec["minibatches"]
        or record["optimizer_updates"] != spec["updates"]
        or update_count != spec["updates"]
        or record["cohort_sha256"] != checksum(output / COHORT_NAME / "cohort.json")
        or checksum(run / "training/weights/best.pt") != record["best_checkpoint_sha256"]
        or checksum(run / "training/weights/last.pt") != record["last_checkpoint_sha256"]
    ):
        raise ValueError(f"{name} did not run and save the declared schedule")
    scores = read_json(run / SCORE_DIRS[PRIMARY_RULE] / "scores.json")
    if (
        scores["checkpoint_sha256"] != record["last_checkpoint_sha256"]
        or checksum(run / SCORE_DIRS[PRIMARY_RULE] / "observations.json")
        != scores["observations_sha256"]
        or scores["benchmark_fingerprint"] != benchmark["fingerprint"]
        or scores["split_fingerprint"] != benchmark["split_fingerprint"]
        or scores["prepared_fingerprint"] != prepared.name
    ):
        raise ValueError(f"{name} final-epoch development scores have stale provenance")
    return {
        "run": run,
        "record": record,
        "schedule": schedule(record),
        "trajectory": trajectory_summary(record["validation_trajectory"]),
        "quality": scores["quality"],
        "per_clip": scores["per_clip"],
        "scalars": scalars(scores["quality"]),
        "observations_sha256": scores["observations_sha256"],
        "reviewed_rows_fingerprint": scores["reviewed_rows_fingerprint"],
        "inference": scores["inference"],
        "dependency_versions": scores["benchmark"]["dependency_versions"],
        "budget_label": f"{spec['updates']} optimizer updates",
    }


def report(dataset: Path, output: Path, equal_seeds: tuple[int, ...]) -> None:
    benchmark, prepared = frozen_field(dataset)
    rebuilt = read_json(output / "cohorts.json")["cohorts"][COHORT_NAME]
    cohort = read_json(output / COHORT_NAME / "cohort.json")
    if (
        (output / COHORT_NAME / "cohort.json").read_bytes() != COHORT_COMMITTED.read_bytes()
        or checksum(COHORT_COMMITTED) != rebuilt["committed_sha256"]
        or inventory(prepared, "train") != cohort["training_arms"][CONTROL]
        or inventory(prepared, "val") != cohort["video_exports"]["val"]
        or inventory(output / COHORT_NAME / "supplemented", "train")
        != cohort["training_arms"][SUPPLEMENT]
        or inventory(output / COHORT_NAME / "supplemented", "val") != cohort["video_exports"]["val"]
    ):
        raise ValueError("the overlay-free cohort or its training exports changed after fitting")

    plans = fits()
    fitted = {}
    for seed in STUDY_SEEDS:
        for name in (fit_name(CONTROL, seed), fit_name(SUPPLEMENT, seed)):
            fitted[name] = load_fit(output, name, benchmark, prepared, cohort)
    for seed in equal_seeds:
        name = equal_fit_name(seed)
        fitted[name] = load_fit(output, name, benchmark, prepared, cohort)

    replays = {}
    for name in fitted:
        path = output / "fits" / f"replay-{name}-last.json"
        entry = read_json(path)
        if (
            entry["arm"] != name
            or entry["weights"] != "last"
            or entry["checkpoint_sha256"] != fitted[name]["record"]["last_checkpoint_sha256"]
            or entry["resolved_training_epochs"] != plans[name]["epochs"]
        ):
            raise ValueError(f"the {name} ByteTrack replay does not match its fit")
        replays[name] = tracking(entry)

    # Instrument check: seed 42 is the fit T-021 published, so its final-epoch scores must
    # reproduce T-021 at metric level and at observation level.
    t021 = read_json(T021_REPORT)
    instrument = {}
    reproduced = [
        (fit_name(CONTROL, STUDY_SEEDS[0]), T021_CONTROL_FIT),
        (fit_name(SUPPLEMENT, STUDY_SEEDS[0]), T021_SUPPLEMENT_FIT),
    ]
    if STUDY_SEEDS[0] in equal_seeds:
        reproduced.append((equal_fit_name(STUDY_SEEDS[0]), T021_EQUAL_FIT))
    for name, t021_fit in reproduced:
        ours = read_json(output / "fits" / name / SCORE_DIRS[PRIMARY_RULE] / "scores.json")
        published = t021["development"][t021_fit][PRIMARY_RULE]
        if (
            ours["quality"] != published["quality"]
            or ours["per_clip"] != published["per_clip"]
            or ours["observations_sha256"] != published["observations_sha256"]
            or fitted[name]["record"]["last_weights_sha256"]
            != t021["fits"][t021_fit]["last_weights_sha256"]
            or fitted[name]["schedule"]["selected_epoch"]
            != t021["fits"][t021_fit]["selected_epoch"]
        ):
            raise ValueError(f"{name} did not reproduce T-021's final-epoch fit")
        instrument[name] = {
            "reproduces_t021_fit": t021_fit,
            "same_quality": True,
            "same_per_clip": True,
            "same_observations": True,
            "same_final_weights_digest": True,
            "same_selected_epoch": True,
            "t021_last_checkpoint_sha256": t021["fits"][t021_fit]["last_checkpoint_sha256"],
            "this_checkpoint_sha256": fitted[name]["record"]["last_checkpoint_sha256"],
            "checkpoint_file_identical": (
                fitted[name]["record"]["last_checkpoint_sha256"]
                == t021["fits"][t021_fit]["last_checkpoint_sha256"]
            ),
            "checkpoint_file_sha256_note": (
                "the pinned trainer serialises the run's absolute dataset and project paths "
                "into every checkpoint, so an identical fit written to a different output "
                "directory has a different file sha256; the weight digests carry the identity"
            ),
        }

    # Did each process seed produce a distinct fit? Judge from the per-epoch validation
    # trajectory and the weight digests, never from checkpoint file bytes.
    distinct = {}
    for arm, names in (
        (CONTROL, [fit_name(CONTROL, seed) for seed in STUDY_SEEDS]),
        (SUPPLEMENT, [fit_name(SUPPLEMENT, seed) for seed in STUDY_SEEDS]),
        (f"{SUPPLEMENT}-equal-30", [equal_fit_name(seed) for seed in equal_seeds]),
    ):
        trajectories = {
            fitted[name]["record"]["process_seed"]: fitted[name]["record"]["validation_trajectory"]
            for name in names
        }
        finals = {name: fitted[name]["record"]["last_model_weights_sha256"] for name in names}
        delivered = {name: fitted[name]["record"]["last_checkpoint_sha256"] for name in names}
        if len({repr(trajectory) for trajectory in trajectories.values()}) != len(names):
            raise ValueError(f"{arm} repeated a per-epoch validation trajectory across seeds")
        if len(set(finals.values())) != len(names):
            raise ValueError(f"{arm} ended two process seeds at identical weights")
        distinct[arm] = {
            "fits": names,
            "final_model_weights_sha256": finals,
            "last_checkpoint_sha256": delivered,
            "distinct_validation_trajectories": len(
                {repr(trajectory) for trajectory in trajectories.values()}
            ),
            "distinct_final_weights": len(set(finals.values())),
            "validation_trajectory_first_and_last_epoch": {
                name: {
                    "first": fitted[name]["trajectory"]["first_epoch"],
                    "last": fitted[name]["trajectory"]["last_epoch"],
                }
                for name in names
            },
            "validation_trajectory": trajectories,
        }

    # Per-seed rows: one control and one supplement fit at the matched budget, plus the
    # equal-schedule arm where it was fitted.
    rows = {}
    for seed in STUDY_SEEDS:
        control_name, supplement_name = fit_name(CONTROL, seed), fit_name(SUPPLEMENT, seed)
        control, supplement = fitted[control_name], fitted[supplement_name]
        rows[seed] = {
            "control": {
                **control["schedule"],
                "scalars": control["scalars"],
                "per_clip": control["per_clip"],
                "observations_sha256": control["observations_sha256"],
                "tracking": replays[control_name]["all_clips"],
            },
            "supplement": {
                **supplement["schedule"],
                "scalars": supplement["scalars"],
                "per_clip": supplement["per_clip"],
                "observations_sha256": supplement["observations_sha256"],
                "tracking": replays[supplement_name]["all_clips"],
                "delta_vs_control": scalar_delta(control["scalars"], supplement["scalars"]),
                "per_clip_delta_vs_control": {
                    clip: score_delta(control["per_clip"][clip], supplement["per_clip"][clip])
                    for clip in control["per_clip"]
                },
                "tracking_delta_vs_control": {
                    key: (
                        replays[supplement_name]["all_clips"][key]
                        - replays[control_name]["all_clips"][key]
                    )
                    for key in replays[control_name]["all_clips"]
                    if isinstance(replays[control_name]["all_clips"][key], int)
                },
                "per_clip_tracking": replays[supplement_name]["per_clip"],
            },
        }
        if seed in equal_seeds:
            equal_name = equal_fit_name(seed)
            equal = fitted[equal_name]
            rows[seed]["equal_schedule_supplement"] = {
                **equal["schedule"],
                "scalars": equal["scalars"],
                "per_clip": equal["per_clip"],
                "observations_sha256": equal["observations_sha256"],
                "tracking": replays[equal_name]["all_clips"],
                "delta_vs_same_seed_control": scalar_delta(control["scalars"], equal["scalars"]),
                "per_clip_delta_vs_same_seed_control": {
                    clip: score_delta(control["per_clip"][clip], equal["per_clip"][clip])
                    for clip in control["per_clip"]
                },
                "tracking_delta_vs_same_seed_control": {
                    key: (
                        replays[equal_name]["all_clips"][key]
                        - replays[control_name]["all_clips"][key]
                    )
                    for key in replays[control_name]["all_clips"]
                    if isinstance(replays[control_name]["all_clips"][key], int)
                },
                "per_clip_tracking": replays[equal_name]["per_clip"],
                "matched_update_note": (
                    "not a matched-update comparison: 540 optimizer updates against the "
                    "same seed's control at 270"
                ),
            }

    # Paired per-seed deltas for the measures the ticket asks about, then their spread.
    def value(seed: int, side: str, key: str) -> float | int | None:
        if side == "delta":
            return rows[seed]["supplement"]["delta_vs_control"][key]
        return rows[seed][side]["scalars"][key]

    def tracking_value(seed: int, side: str, key: str) -> int:
        if side == "delta":
            return rows[seed]["supplement"]["tracking_delta_vs_control"][key]
        return rows[seed][side]["tracking"][key]

    measures = {}
    for key in COMPARED_SCALARS:
        measures[key] = {
            side: {seed: value(seed, side, key) for seed in STUDY_SEEDS}
            for side in ("control", "supplement", "delta")
        }
        measures[key]["spread"] = {
            side: spread([measures[key][side][seed] for seed in STUDY_SEEDS])
            for side in ("control", "supplement", "delta")
        }
    for key in COMPARED_TRACKING:
        measures[key] = {
            side: {seed: tracking_value(seed, side, key) for seed in STUDY_SEEDS}
            for side in ("control", "supplement", "delta")
        }
        measures[key]["spread"] = {
            side: spread([measures[key][side][seed] for seed in STUDY_SEEDS])
            for side in ("control", "supplement", "delta")
        }

    equal_measures = {}
    for key in COMPARED_SCALARS:
        equal_measures[key] = {
            "control": {seed: value(seed, "control", key) for seed in equal_seeds},
            "equal_schedule_supplement": {
                seed: rows[seed]["equal_schedule_supplement"]["scalars"][key]
                for seed in equal_seeds
            },
            "delta": {
                seed: rows[seed]["equal_schedule_supplement"]["delta_vs_same_seed_control"][key]
                for seed in equal_seeds
            },
        }
    for key in COMPARED_TRACKING:
        equal_measures[key] = {
            "control": {seed: rows[seed]["control"]["tracking"][key] for seed in equal_seeds},
            "equal_schedule_supplement": {
                seed: rows[seed]["equal_schedule_supplement"]["tracking"][key]
                for seed in equal_seeds
            },
            "delta": {
                seed: rows[seed]["equal_schedule_supplement"]["tracking_delta_vs_same_seed_control"][
                    key
                ]
                for seed in equal_seeds
            },
        }
    for key, entry in equal_measures.items():
        entry["spread"] = {
            side: spread([entry[side][seed] for seed in equal_seeds])
            for side in ("control", "equal_schedule_supplement", "delta")
        }

    verdict = {
        "recall_at_0_50_gap": {
            "rule": (
                "the overlay-free arm matches fewer confidence-0.50 boxes than the same seed's "
                "control in every fitted seed"
            ),
            "control_true_positives": {
                seed: value(seed, "control", "true_positives@0.50") for seed in STUDY_SEEDS
            },
            "supplement_true_positives": {
                seed: value(seed, "supplement", "true_positives@0.50") for seed in STUDY_SEEDS
            },
            "delta": {seed: value(seed, "delta", "true_positives@0.50") for seed in STUDY_SEEDS},
            "reference_boxes": rows[STUDY_SEEDS[0]]["control"]["scalars"]["reference_boxes"],
            "holds_in_every_seed": all(
                value(seed, "supplement", "true_positives@0.50")
                < value(seed, "control", "true_positives@0.50")
                for seed in STUDY_SEEDS
            ),
            "holds_in_no_seed": all(
                value(seed, "supplement", "true_positives@0.50")
                >= value(seed, "control", "true_positives@0.50")
                for seed in STUDY_SEEDS
            ),
        },
        "camouflage_gain_at_0_10": {
            "rule": (
                "the overlay-free arm matches more confidence-0.10 camouflage boxes than the "
                "same seed's control in every fitted seed"
            ),
            "control_matched_camouflage_boxes": {
                seed: value(seed, "control", "matched_camouflage_boxes@0.10")
                for seed in STUDY_SEEDS
            },
            "supplement_matched_camouflage_boxes": {
                seed: value(seed, "supplement", "matched_camouflage_boxes@0.10")
                for seed in STUDY_SEEDS
            },
            "delta": {
                seed: value(seed, "delta", "matched_camouflage_boxes@0.10") for seed in STUDY_SEEDS
            },
            "holds_in_every_seed": all(
                value(seed, "supplement", "matched_camouflage_boxes@0.10")
                > value(seed, "control", "matched_camouflage_boxes@0.10")
                for seed in STUDY_SEEDS
            ),
            "holds_in_no_seed": all(
                value(seed, "supplement", "matched_camouflage_boxes@0.10")
                <= value(seed, "control", "matched_camouflage_boxes@0.10")
                for seed in STUDY_SEEDS
            ),
        },
        "forecast_ready_shortfall_at_270": {
            "rule": (
                "the overlay-free arm matches fewer forecast-ready histories than the same "
                "seed's control at the matched 270-update budget in every fitted seed"
            ),
            "control_matched_histories": {
                seed: tracking_value(seed, "control", "matched_forecast_ready_histories")
                for seed in STUDY_SEEDS
            },
            "supplement_matched_histories": {
                seed: tracking_value(seed, "supplement", "matched_forecast_ready_histories")
                for seed in STUDY_SEEDS
            },
            "delta": {
                seed: tracking_value(seed, "delta", "matched_forecast_ready_histories")
                for seed in STUDY_SEEDS
            },
            "holds_in_every_seed": all(
                tracking_value(seed, "supplement", "matched_forecast_ready_histories")
                < tracking_value(seed, "control", "matched_forecast_ready_histories")
                for seed in STUDY_SEEDS
            ),
            "holds_in_no_seed": all(
                tracking_value(seed, "supplement", "matched_forecast_ready_histories")
                >= tracking_value(seed, "control", "matched_forecast_ready_histories")
                for seed in STUDY_SEEDS
            ),
        },
        "equal_schedule_advantage_at_540": {
            "rule": (
                "at 540 optimizer updates the overlay-free arm matches more confidence-0.50 "
                "boxes and more forecast-ready histories than the same seed's 270-update "
                "control"
            ),
            "seeds_fitted": list(equal_seeds),
            "control_true_positives_at_270": {
                seed: value(seed, "control", "true_positives@0.50") for seed in equal_seeds
            },
            "supplement_true_positives_at_540": {
                seed: rows[seed]["equal_schedule_supplement"]["scalars"]["true_positives@0.50"]
                for seed in equal_seeds
            },
            "delta_true_positives": {
                seed: rows[seed]["equal_schedule_supplement"]["delta_vs_same_seed_control"][
                    "true_positives@0.50"
                ]
                for seed in equal_seeds
            },
            "control_matched_histories_at_270": {
                seed: rows[seed]["control"]["tracking"]["matched_forecast_ready_histories"]
                for seed in equal_seeds
            },
            "supplement_matched_histories_at_540": {
                seed: rows[seed]["equal_schedule_supplement"]["tracking"][
                    "matched_forecast_ready_histories"
                ]
                for seed in equal_seeds
            },
            "delta_matched_histories": {
                seed: rows[seed]["equal_schedule_supplement"]["tracking_delta_vs_same_seed_control"][
                    "matched_forecast_ready_histories"
                ]
                for seed in equal_seeds
            },
            "passes_control_on_boxes_in_every_fitted_seed": all(
                rows[seed]["equal_schedule_supplement"]["scalars"]["true_positives@0.50"]
                > value(seed, "control", "true_positives@0.50")
                for seed in equal_seeds
            ),
            "passes_control_on_histories_in_every_fitted_seed": all(
                rows[seed]["equal_schedule_supplement"]["tracking"][
                    "matched_forecast_ready_histories"
                ]
                > rows[seed]["control"]["tracking"]["matched_forecast_ready_histories"]
                for seed in equal_seeds
            ),
        },
        "empty_frame_false_positives_at_0_10": {
            "rule": (
                "the overlay-free arm emits more confidence-0.10 boxes on the 44 development "
                "negatives than the same seed's control in every fitted seed"
            ),
            "control": {
                seed: value(seed, "control", "false_positives_on_negative_frames@0.10")
                for seed in STUDY_SEEDS
            },
            "supplement": {
                seed: value(seed, "supplement", "false_positives_on_negative_frames@0.10")
                for seed in STUDY_SEEDS
            },
            "delta": {
                seed: value(seed, "delta", "false_positives_on_negative_frames@0.10")
                for seed in STUDY_SEEDS
            },
            "holds_in_every_seed": all(
                value(seed, "supplement", "false_positives_on_negative_frames@0.10")
                > value(seed, "control", "false_positives_on_negative_frames@0.10")
                for seed in STUDY_SEEDS
            ),
        },
    }

    write_json(
        output / "report.json",
        {
            "schema_version": 1,
            "field_benchmark_fingerprint": benchmark["fingerprint"],
            "field_split_fingerprint": benchmark["split_fingerprint"],
            "reviewed_video_rows_fingerprint": fitted[fit_name(CONTROL, STUDY_SEEDS[0])][
                "reviewed_rows_fingerprint"
            ],
            "study_seeds": list(STUDY_SEEDS),
            "equal_schedule_seeds": list(equal_seeds),
            "matched_optimizer_updates": MATCHED_UPDATES,
            "equal_schedule_optimizer_updates": EQUAL_UPDATES,
            "selection_rule": (
                "score the checkpoint saved at the end of the last scheduled epoch "
                "(training/weights/last.pt) for every arm, as T-021 resolved; the "
                "development-selected checkpoint is not consulted, only its epoch and "
                "validator metrics are recorded"
            ),
            "process_seed_control": (
                "libreyolo 1.6 applies the requested training seed only when torchrun has set "
                "up distributed ranks, so a single-process fit is moved by the process RNG "
                "state seeded in compare_detectors.fit_rf; each fit here passes its seed to "
                "that function, which reseeds random, numpy and torch before construction"
            ),
            "cohort_rebuild": rebuilt,
            "fits": {name: entry["schedule"] for name, entry in fitted.items()},
            "resolved_backend": {
                name: read_json(entry["run"] / "run.json")["resolved_training"]
                for name, entry in fitted.items()
            },
            "validation_trajectory": {
                name: entry["record"]["validation_trajectory"] for name, entry in fitted.items()
            },
            "distinct_fits_per_seed": distinct,
            "t021_reproduction": instrument,
            "per_seed": rows,
            "measures": measures,
            "equal_schedule_measures": equal_measures,
            "verdict": verdict,
            "split_reservation": split_reservation({COHORT_NAME: cohort}),
            "inference": fitted[fit_name(CONTROL, STUDY_SEEDS[0])]["inference"],
            "dependency_versions": fitted[fit_name(CONTROL, STUDY_SEEDS[0])][
                "dependency_versions"
            ],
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
    run.add_argument("--fit", choices=tuple(fits()), required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    replay_cmd = commands.add_parser("replay")
    replay_cmd.add_argument("--fit", choices=tuple(fits()), required=True)
    report_cmd = commands.add_parser("report")
    report_cmd.add_argument(
        "--equal-seeds",
        type=int,
        nargs="*",
        default=[],
        help="process seeds of the 540-update equal-schedule arm to include",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "prepare":
        prepare_cohort(args.dataset, args.corpus, args.output)
        print(args.output / "cohorts.json")
    elif args.command == "run":
        run_fit(args.dataset, args.checkpoint, args.output, args.fit)
    elif args.command == "replay":
        replay_fit(args.dataset, args.output, args.fit)
    else:
        unknown = sorted(set(args.equal_seeds) - set(STUDY_SEEDS))
        if unknown:
            raise ValueError(f"unexpected equal-schedule seeds: {unknown}")
        report(args.dataset, args.output, tuple(sorted(args.equal_seeds)))


if __name__ == "__main__":
    main()
