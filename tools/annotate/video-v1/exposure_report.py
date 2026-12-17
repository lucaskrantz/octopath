"""Audit the three final checkpoints and summarize the T-045 exposure diagnostic."""

import argparse
from pathlib import Path

import yaml
from compare import PACK, VERIFY, checksum, fingerprint, read_json, require, rf, write_json
from exposure import REFERENCE, original
from report import arm


def operating(quality):
    [point] = [p for p in quality["operating_points_iou50"] if p["confidence"] == 0.30]
    return {
        "ap50": quality["ap50"],
        "precision": point["precision"],
        "recall": point["recall"],
        "matches": point["true_positives"],
        "boxes": quality["reference_boxes"],
        "empty_false_positives": point["false_positives_on_negative_frames"],
    }


def gaps(control, short, long):
    return {
        "original_loss_pp": 100 * (control - short),
        "recovered_pp": 100 * (long - short),
        "remaining_loss_pp": 100 * (control - long),
    }


def isolation(ledger, assets):
    field = read_json(rf.FIELD_V1_SPLIT)["assets"]
    second = read_json(PACK.parent / "field-v2/verification/split.json")["assets"]
    reserved = {g for table in (field, second) for g, split, _ in table.values() if split == "test"}
    training = {name.rsplit("-", 1)[0] for name in ledger["train"]}
    validation = {name.rsplit("-", 1)[0] for name in ledger["validation"]}
    sources = {name.rsplit("-s", 1)[0] for name in ledger["selected"]}
    groups = {field[k][0] for k in training | validation}
    audit = read_json(VERIFY / "duplicate-audit.json")
    require(
        training == {k for k, v in field.items() if v[1] == "train"}
        and validation == assets == {k for k, v in field.items() if v[1] == "val"}
        and sources == set(read_json(VERIFY / "cohort.json")["sources"])
        and not reserved.intersection(groups | sources)
        and {Path(path).stem for path in audit["benchmark_clips"]} == set(field) | set(second)
        and audit["exact_matches"] == audit["near_duplicates"] == 0,
        "split or duplicate audit mismatch",
    )
    return {
        "field_groups_used": sorted(groups),
        "supplement_sources": sorted(sources),
        "excluded_test_groups": sorted(reserved),
        "scored_assets": sorted(assets),
        "duplicate_audit_sha256": ledger["audit_sha256"],
        "minimum_distance_bits": audit["minimum_distance_bits"],
    }


def settings(run, export, epochs):
    config = yaml.safe_load((run / "training/train_config.yaml").read_text())
    dataset = run / "dataset.yaml"
    data = yaml.safe_load(dataset.read_text())
    require(
        Path(config.pop("data")) == dataset.resolve()
        and Path(config.pop("project")) == run.resolve()
        and Path(data["path"]) == export.resolve()
        and data["train"] == "images/train"
        and data["val"] == "images/val"
        and config.pop("epochs") == config.pop("patience") == epochs
        and config["batch"] == 4
        and config["seed"] == 42,
        "dataset or resolved schedule mismatch",
    )
    return config


def exposure_report(root, archive, output):
    reference = original(root, archive)
    ledger = read_json(output / "ledger.json")
    require(ledger == reference["ledger"], "changed ledger")
    export = output / "export"
    for split in ("train", "val"):
        require(
            fingerprint(rf.inventory(export, split)) == ledger[f"{split}_digest"], "export drift"
        )
    control = reference["control"]
    short = reference["treatment"]
    assets = set(control["per_clip"])
    _, field, _ = rf.local_field(root / "field-v1")
    baseline = root / "bruv-cohort/fits/control"
    prior = archive / "experiment"
    run = output / "fit"
    config = settings(run, export, 30)
    require(
        config == settings(baseline, field, 30) == settings(prior / "fit", prior / "export", 9),
        "resolved trainer options changed",
    )
    record = read_json(run / "run.json")
    long = arm(run, output / "development", record, assets, 120, 30, expected_updates=900)
    for key in ("coverage", "reviewed_rows_fingerprint", "benchmark_fingerprint"):
        require(control[key] == long[key], f"unpaired {key}")
    arms = {}
    for name, result, folder in (
        ("control", control, baseline),
        ("supplement_9", short, prior / "fit"),
        ("supplement_30", long, run),
    ):
        fit = read_json(folder / "run.json")
        require(
            fit["initial_checkpoint_sha256"] == reference["initial_checkpoint_sha256"]
            and fit["process_seed"] == reference["process_seed"] == 42
            and fit["torch_threads"] == 4
            and fit["last_checkpoint_sha256"] == result["checkpoint_sha256"],
            f"{name} fit provenance mismatch",
        )
        arms[name] = {
            **{k: v for k, v in result.items() if k not in ("quality", "per_clip")},
            "elapsed_seconds": fit["elapsed_seconds"],
            "pooled": operating(result["quality"]),
            "per_clip": {k: operating(v) for k, v in result["per_clip"].items()},
        }
    return {
        "ticket": "T-045",
        "plan_sha256": checksum(VERIFY / "exposure-plan.md"),
        "original_report_sha256": REFERENCE,
        "train_digest": ledger["train_digest"],
        "val_digest": ledger["val_digest"],
        "initial_checkpoint_sha256": reference["initial_checkpoint_sha256"],
        "common_config_sha256": fingerprint(config),
        "process_seed": 42,
        "confidence": 0.30,
        "match_iou": 0.50,
        "isolation": isolation(ledger, assets),
        "arms": arms,
        "pooled_changes": {
            metric: gaps(*(item["pooled"][metric] for item in arms.values()))
            for metric in ("ap50", "recall")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output / "exposure.json", exposure_report(args.root, args.archive, args.output))
