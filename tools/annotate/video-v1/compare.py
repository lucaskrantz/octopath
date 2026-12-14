"""Reproduce the T-044 development comparison using the archived Linux control."""

import argparse
import hashlib
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2

PACK = Path(__file__).resolve().parent
VERIFY = PACK / "verification"
sys.path.insert(0, str(PACK.parent / "field-v1"))
import ablate_bruv_cohort as rf  # noqa: E402

from octopus.io import checksum, fingerprint, read_json, write_json  # noqa: E402


def require(ok, message):
    if not ok:
        raise ValueError(message)


def select(samples):
    scenes = defaultdict(list)
    for row in samples:
        scenes[f"{row['source_id']}-s{row['scene_index']:03d}"].append(row)
    counts = rf.allocate({key: len(rows) for key, rows in scenes.items()}, 83)
    return [
        Path(row["image"]).stem
        for key in sorted(scenes)
        for row in rf.stride(sorted(scenes[key], key=lambda r: r["sample_index"]), counts[key])
    ]


def verified_samples(pool):
    samples = read_json(pool / "detection.json")["samples"]
    audit = read_json(VERIFY / "duplicate-audit.json")
    frozen = read_json(VERIFY / "cohort.json")
    require(frozen["split"] == "train" and len(samples) == 300, "wrong pool")
    require(
        audit["benchmark_frames"] == 1961 and not audit["cross_scene_near_duplicates"],
        "incomplete or failed duplicate audit",
    )
    pixels = []
    for row, check in zip(samples, audit["frames"], strict=True):
        stem = f"{row['source_id']}-s{row['scene_index']:03d}-{row['sample_index']:02d}"
        require(row["image"] == f"images/train/{stem}.jpg", "unexpected image path")
        path = pool / row["image"]
        image = cv2.imread(str(path))
        require(
            all(row[k] == check[k] for k in ("source_id", "scene_index", "sample_index"))
            and hashlib.sha256(image.tobytes()).hexdigest() == check["sha256"]
            and not check["exact_match"]
            and check["min_distance_bits"] > 5,
            f"duplicate audit mismatch for {stem}",
        )
        height, width = image.shape[:2]
        [(x, y, a, b)] = row["boxes_xyxy"]
        values = ((a + x) / (2 * width), (b + y) / (2 * height), (a - x) / width, (b - y) / height)
        expected = "0 " + " ".join(f"{n:.9g}" for n in values)
        require((pool / f"labels/train/{stem}.txt").read_text().strip() == expected, "wrong box")
        pixels.append({"image": checksum(path), "label": row["boxes_xyxy"]})
    require(fingerprint(pixels) == frozen["dataset_fingerprint"], "pool fingerprint changed")
    return samples


def control(root):
    archive = root / "bruv-cohort/fits/control"
    record = read_json(rf.REPORT)["arms"]["control"]
    checkpoint = archive / "training/weights/last.pt"
    scores = archive / "field-v1-development/scores.json"
    require(
        checksum(scores) == "a7b970f2eee40ce39f1f28d785b3530b3707d8bb7052e3a828323c3d7db60f9c",
        "control scores changed",
    )
    data = read_json(scores)
    require(
        checksum(checkpoint) == data["checkpoint_sha256"] == record["last_checkpoint_sha256"]
        and rf.weight_digests(checkpoint) == record["last_weights_sha256"]
        and record["optimizer_updates"] == 270
        and record["process_seed"] == 42,
        "wrong control",
    )
    gate = rf.instrument_check(data, record)
    require(gate["passed"], "control outside envelope")
    return record, data, gate


def prepare(root, pool, output):
    record, scores, gate = control(root)
    _, field, _ = rf.local_field(root / "field-v1")
    split = read_json(rf.FIELD_V1_SPLIT)["assets"]
    train = rf.inventory(field, "train")
    val = rf.inventory(field, "val")
    require(
        len(train) == 37
        and len(val) == 23
        and fingerprint([field.name, train]) == record["training_fingerprint"],
        "field drift",
    )
    for part, inventory in (("train", train), ("val", val)):
        require(
            {stem.rsplit("-", 1)[0] for stem in inventory}
            == {k for k, v in split.items() if v[1] == part},
            "split mismatch",
        )
    require(
        set(scores["per_clip"]) == {k for k, v in split.items() if v[1] == "val"},
        "unexpected scoring assets",
    )
    selected = select(verified_samples(pool))
    target = output / "export"
    target.mkdir(parents=True)
    for folder in ("images", "labels"):
        for part in ("train", "val"):
            shutil.copytree(field / folder / part, target / folder / part)
    for stem in selected:
        for folder, ext in (("images", "jpg"), ("labels", "txt")):
            path = f"{folder}/train/{stem}.{ext}"
            shutil.copyfile(pool / path, target / path)
    result = rf.inventory(target, "train")
    require(
        len(result) == 120
        and set(result) == set(train) | set(selected)
        and rf.inventory(target, "val") == val,
        "export mismatch",
    )
    write_json(
        output / "ledger.json",
        dict(
            gate=gate,
            selected=selected,
            train=list(train),
            validation=list(val),
            train_digest=fingerprint(result),
            val_digest=fingerprint(val),
            plan_sha256=checksum(VERIFY / "plan.md"),
            audit_sha256=checksum(VERIFY / "duplicate-audit.json"),
        ),
    )
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pool", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    target = prepare(args.archive, args.pool, args.output)
    run = args.output / "fit"
    result = rf.fit_rf(target, args.archive / "pretrained/rf-detr-nano.pth", run, epochs=9, batch=4)
    write_json(run / "run.json", result)
    require(result["completed_epochs"] == 9 and result["process_seed"] == 42, "wrong schedule")
    rf.score_development(
        args.archive / "field-v1", run / "training/weights/last.pt", args.output / "development"
    )


if __name__ == "__main__":
    main()
