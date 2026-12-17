"""Audit the two completed runs and emit the T-044 development report."""

import argparse
from pathlib import Path

from compare import (
    VERIFY,
    checksum,
    control,
    fingerprint,
    read_json,
    require,
    rf,
    select,
    write_json,
)


def validate_scores(scores, assets, checkpoint, observations):
    require(
        scores["split"] == "val"
        and scores["weights"] == "last"
        and scores["checkpoint_sha256"] == checksum(checkpoint)
        and scores["observations_sha256"] == checksum(observations),
        "wrong score inputs",
    )
    counts = {key: len(rows) for key, rows in read_json(observations).items()}
    require(
        counts == scores["coverage"]["decoded_frames"]
        and set(counts) == set(scores["per_clip"]) == assets,
        "unexpected scoring assets",
    )


def arm(run, score_dir, record, assets, count, epochs, *, expected_updates=270):
    checkpoint = run / "training/weights/last.pt"
    scores = read_json(score_dir / "scores.json")
    validate_scores(scores, assets, checkpoint, score_dir / "observations.json")
    updates = rf.torch_load(checkpoint)["ema_updates"]
    require(
        updates == (count // 4) * epochs == expected_updates
        and record["completed_epochs"] == epochs
        and record["requested_training"]["batch_size"] == 4
        and record["last_checkpoint_sha256"] == scores["checkpoint_sha256"],
        "checkpoint schedule mismatch",
    )
    return {
        "train_images": count,
        "epochs": epochs,
        "optimizer_updates": updates,
        "weights_sha256": rf.weight_digests(checkpoint),
        "scores_sha256": checksum(score_dir / "scores.json"),
        **{
            key: scores[key]
            for key in (
                "checkpoint_sha256",
                "observations_sha256",
                "reviewed_rows_fingerprint",
                "benchmark_fingerprint",
                "coverage",
                "quality",
                "per_clip",
            )
        },
    }


def report(root, pool, output):
    ledger = read_json(output / "ledger.json")
    reference, _, gate = control(root)
    require(
        gate == ledger["gate"]
        and ledger["plan_sha256"] == checksum(VERIFY / "plan.md")
        and ledger["audit_sha256"] == checksum(VERIFY / "duplicate-audit.json"),
        "control or registration drift",
    )
    _, field, _ = rf.local_field(root / "field-v1")
    train = rf.inventory(field, "train")
    val = rf.inventory(field, "val")
    available = rf.inventory(pool, "train")
    selected = select(read_json(pool / "detection.json")["samples"])
    expected = train | {name: available[name] for name in selected}
    require(
        list(train) == ledger["train"]
        and list(val) == ledger["validation"]
        and selected == ledger["selected"]
        and len(expected) == 120
        and expected == rf.inventory(output / "export", "train")
        and val == rf.inventory(output / "export", "val")
        and fingerprint(expected) == ledger["train_digest"]
        and fingerprint(val) == ledger["val_digest"],
        "export drift",
    )
    assets = {k for k, v in read_json(rf.FIELD_V1_SPLIT)["assets"].items() if v[1] == "val"}
    archive = root / "bruv-cohort/fits/control"
    baseline = arm(archive, archive / "field-v1-development", reference, assets, 37, 30)
    run = output / "fit"
    fitted = read_json(run / "run.json")
    require(
        fitted["requested_training"] == dict(reference["requested_training"], epochs=9, patience=9)
        and fitted["initial_checkpoint_sha256"] == reference["initial_checkpoint_sha256"]
        and fitted["process_seed"] == reference["process_seed"],
        "recipe drift",
    )
    treatment = arm(run, output / "development", fitted, assets, 120, 9)
    for key in ("coverage", "reviewed_rows_fingerprint", "benchmark_fingerprint"):
        require(baseline[key] == treatment[key], f"unpaired {key}")
    return {
        "ticket": "T-044",
        "control_source": "T-042 archived Linux control",
        "cohort_fingerprint": read_json(VERIFY / "cohort.json")["fingerprint"],
        "ledger": ledger,
        "process_seed": fitted["process_seed"],
        "initial_checkpoint_sha256": fitted["initial_checkpoint_sha256"],
        "control": baseline,
        "treatment": treatment,
        "ap50_change": treatment["quality"]["ap50"] - baseline["quality"]["ap50"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pool", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output / "report.json", report(args.archive, args.pool, args.output))
