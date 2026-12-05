import math
import random
import tempfile
from pathlib import Path

from octopus.datasets.convert import export
from octopus.datasets.manifest import Split, load_manifest, save_rows
from octopus.datasets.validate import split_snapshot, validate
from octopus.io import checksum, fingerprint, read_json, write_json


def groups_split(groups: list[str], seed: int) -> dict[str, Split]:
    ordered = sorted(set(groups))
    random.Random(seed).shuffle(ordered)
    count = len(ordered)
    val = max(1, round(0.15 * count)) if count >= 3 else int(count == 2)
    test = max(1, round(0.15 * count)) if count >= 3 else 0
    return {
        group: "val" if i < val else "test" if i < val + test else "train"
        for i, group in enumerate(ordered)
    }


def prepare(root: Path, seed: int, sampling_hz: float) -> dict:
    root = root.resolve()
    if not math.isfinite(sampling_hz) or sampling_hz <= 0:
        raise ValueError("sampling rate must be finite and positive")
    report = validate(root)
    if report["errors"]:
        raise ValueError(f"dataset failed validation: {report['errors'][0]}")
    sources, assets = load_manifest(root)
    candidate = [a for a in assets if a.annotation_status != "excluded" and a.split != "demo"]
    if not candidate or any(a.annotation_status != "reviewed" for a in candidate):
        raise ValueError("prepare requires reviewed labels on all train/val/test candidate assets")
    purpose = {s.source_id: set(s.permitted_uses) for s in sources}
    if any(not {"training", "evaluation"} <= purpose[a.source_id] for a in candidate):
        raise ValueError("automatic splitting requires rights for both training and evaluation")
    if len({a.recording_group_id for a in candidate}) < 3:
        raise ValueError("prepare requires at least three reviewed independent recording groups")
    assigned = groups_split([a.recording_group_id for a in candidate], seed)
    frozen_path = root / "manifests" / "split.json"
    for asset in candidate:
        asset.split = assigned[asset.recording_group_id]
    snapshot = split_snapshot(assets)
    freeze = {
        "schema_version": 1,
        "seed": seed,
        "sampling_hz": sampling_hz,
        "assets": snapshot,
        "fingerprint": fingerprint(snapshot),
    }
    predicted_split = {a.asset_id: a.split for a in assets}
    for left, right in report["near_duplicate_pairs"]:
        if predicted_split[left] != predicted_split[right]:
            raise ValueError(f"potential split leakage; review or group {left} with {right}")
    if frozen_path.exists() and read_json(frozen_path) != freeze:
        raise ValueError(
            "frozen split differs; use a new dataset version for different media or settings"
        )
    dataset_key = fingerprint(
        {
            "freeze": freeze,
            "labels": {
                a.asset_id: checksum(root / "annotations" / "canonical" / f"{a.asset_id}.json")
                for a in candidate
            },
        }
    )
    processed = root / "processed"
    processed.mkdir(exist_ok=True)
    prepared = processed / dataset_key
    if not prepared.exists():
        with tempfile.TemporaryDirectory(dir=processed) as temp:
            staging = Path(temp) / "prepared"
            staging.mkdir()
            export(root, staging, assets, sampling_hz)
            staging.rename(prepared)
    save_rows(root, "media", assets)
    write_json(frozen_path, freeze)
    write_json(
        root / "manifests" / "prepared.json",
        {
            "schema_version": 1,
            "path": prepared.relative_to(root).as_posix(),
            "fingerprint": dataset_key,
            "split_fingerprint": freeze["fingerprint"],
        },
    )
    final = validate(root, require_splits=True)
    if final["errors"]:
        raise ValueError(f"prepared dataset failed validation: {final['errors'][0]}")
    return freeze


def prepared_path(root: Path) -> Path:
    from octopus.io import dataset_path

    prepared = read_json(root / "manifests" / "prepared.json")
    freeze = read_json(root / "manifests" / "split.json")
    _, assets = load_manifest(root)
    expected = fingerprint(
        {
            "freeze": freeze,
            "labels": {
                a.asset_id: checksum(root / "annotations" / "canonical" / f"{a.asset_id}.json")
                for a in assets
                if a.split in ("train", "val", "test") and a.annotation_status == "reviewed"
            },
        }
    )
    if prepared["fingerprint"] != expected:
        raise ValueError("prepared detection exports are stale; run data prepare")
    return dataset_path(root, prepared["path"])
