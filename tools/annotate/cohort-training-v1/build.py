"""Build the frozen T-035 training cohort from its committed review record.

The record (``tools/annotate/evidence/training-cohort-v1-report.json``) is the only source
of truth: it names every admitted recording group, every reviewed frame with its decoded
pixel SHA-256, and the box placed on that frame. This module turns it into a prepared
octopus dataset and a versioned cohort manifest, and refuses to finish unless the result
reproduces the committed manifest exactly.
"""

import argparse
import shutil
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

from octopus.datasets.convert import export
from octopus.datasets.manifest import (
    Annotation,
    Asset,
    Labels,
    labels_path,
    load_manifest,
    save_rows,
)
from octopus.datasets.validate import split_snapshot, validate
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
RECORD = PROJECT / "tools" / "annotate" / "evidence" / "training-cohort-v1-report.json"
BENCHMARK = PROJECT / "tools" / "annotate" / "field-v1" / "verification" / "benchmark.json"
PROMPT = PACK / "review-prompt.txt"
COHORT = PACK / "verification" / "cohort.json"
SAMPLE_HZ = 1.5
COHORT_VERSION = "cohort-training-v1"
MINIMUM_GROUPS = 15
RESERVED_PROJECT_GROUPS = {"furvus-tci-ethogram-pilot"}


def reserved_groups(benchmark: dict) -> dict[str, str]:
    """Recording groups owned by the frozen field-v1 benchmark, keyed to their partition."""
    return {clip["recording_group_id"]: clip["split"] for clip in benchmark["clips"]}


def reviewed_groups(record: dict) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for judgment in record["judgments"]:
        group = groups.setdefault(
            judgment["recording_group_id"],
            {
                "recording_group_id": judgment["recording_group_id"],
                "source_id": judgment["source_id"],
                "camera_mode": judgment["camera_mode"],
                "media_type": judgment["media_type"],
                "asset_ids": sorted(
                    {
                        row["asset_id"]
                        for row in record["judgments"]
                        if row["recording_group_id"] == judgment["recording_group_id"]
                    }
                ),
            },
        )
        group.setdefault("media_types", set()).add(judgment["media_type"])
    for group in groups.values():
        group["media_types"] = sorted(group["media_types"])
        group.pop("media_type", None)
    return groups


def judgements_by_asset(record: dict) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    for judgment in record["judgments"]:
        rows.setdefault(judgment["asset_id"], []).append(judgment)
    return {
        asset: sorted(values, key=lambda row: row["source_frame"]) for asset, values in rows.items()
    }


def labels_for(
    asset: Asset, judgments: list[dict], record: dict, prompt_hash: str
) -> tuple[Labels, dict]:
    admitted = [row for row in judgments if row["admitted"]]
    annotations = []
    for row in admitted:
        for box in row["boxes_xyxy"]:
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= asset.width and 0 <= y1 < y2 <= asset.height):
                raise ValueError(
                    f"{asset.asset_id} frame {row['source_frame']}: box outside the frame"
                )
            annotations.append(
                Annotation(
                    video_id=asset.video_id,
                    frame_index=row["source_frame"],
                    timestamp_s=row["timestamp_s"],
                    track_id=0,
                    bbox_xyxy=(x1, y1, x2, y2),
                    truncated=x1 <= 0 or y1 <= 0 or x2 >= asset.width or y2 >= asset.height,
                )
            )
    if not annotations:
        raise ValueError(f"{asset.asset_id}: no admitted frame")
    labels = Labels(
        asset_id=asset.asset_id,
        reviewed_by=f"agent:claude-t035-reviewer@{prompt_hash[:16]}",
        exhaustive=True,
        reviewed_ranges=[[row["source_frame"], row["source_frame"]] for row in admitted],
        motion=judgments[0].get("motion"),
        challenges=sorted({tag for row in judgments for tag in row.get("challenges", [])}),
        annotations=annotations,
    )
    evidence = {
        "schema_version": 1,
        "asset_id": asset.asset_id,
        "asset_sha256": asset.sha256,
        "prompt": PROMPT.read_text(),
        "prompt_sha256": prompt_hash,
        "schema_sha256": fingerprint(Labels.model_json_schema()),
        "labels_sha256": fingerprint(labels.model_dump(mode="json")),
        "response": "\n".join(
            f"{row['source_frame']} {row['outcome']} "
            f"{';'.join(','.join(str(v) for v in box) for box in row['boxes_xyxy']) or '-'} "
            f"{row['note']}"
            for row in judgments
        ),
        "frames": [
            {"frame_index": row["source_frame"], "sha256": row["sha256"]}
            for row in judgments
            if row["sha256"]
        ],
    }
    return labels, evidence


def install(source: Path, output: Path, rehearse: bool = False) -> dict:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise ValueError(f"cohort destination already exists: {output}")
    record = read_json(RECORD)
    benchmark = read_json(BENCHMARK)
    reserved = reserved_groups(benchmark)
    prompt_hash = sha256(PROMPT.read_text().encode()).hexdigest()

    sources, media = load_manifest(source)
    media_by_id = {asset.asset_id: asset for asset in media}
    source_by_id = {row.source_id: row for row in sources}
    reviewed = judgements_by_asset(record)
    groups = reviewed_groups(record)
    leaked = {name: reserved[name] for name in groups if name in reserved}
    if leaked:
        raise ValueError(f"reserved benchmark recording groups in the cohort: {sorted(leaked)}")
    if overlap := RESERVED_PROJECT_GROUPS & groups.keys():
        raise ValueError(f"pilot recording groups in the cohort: {sorted(overlap)}")
    if len(groups) < MINIMUM_GROUPS and not rehearse:
        raise ValueError(
            f"the cohort requires at least {MINIMUM_GROUPS} recording groups, found {len(groups)}"
        )

    cohort_rows = []
    for asset_id, judgments in reviewed.items():
        if asset_id not in media_by_id:
            raise ValueError(f"reviewed asset missing from the corpus manifest: {asset_id}")
        original = media_by_id[asset_id]
        source_row = source_by_id[original.source_id]
        if original.license_status != "verified" or source_row.status != "verified":
            raise ValueError(f"{asset_id}: source or licence is not verified")
        if "training" not in source_row.permitted_uses:
            raise ValueError(f"{asset_id}: source does not permit training")
        if original.recording_group_id != judgments[0]["recording_group_id"]:
            raise ValueError(f"{asset_id}: recording group differs from the review record")
        if checksum(dataset_path(source, original.relative_path)) != original.sha256:
            raise ValueError(f"{asset_id}: acquired media differs from its manifest SHA-256")
        cohort_rows.append(
            original.model_copy(update={"split": "train", "annotation_status": "reviewed"})
        )
    cohort_ids = {row.asset_id for row in cohort_rows}
    if len({row.recording_group_id for row in cohort_rows}) != len(groups):
        raise ValueError("a recording group spans more than one reviewed asset set")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        evidence_dir = staging / "annotations" / "evidence"
        evidence_dir.mkdir(parents=True)
        for asset in cohort_rows:
            original = media_by_id[asset.asset_id]
            target = dataset_path(staging, original.relative_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dataset_path(source, original.relative_path), target)
            labels, evidence = labels_for(asset, reviewed[asset.asset_id], record, prompt_hash)
            write_json(labels_path(staging, asset.asset_id), labels.model_dump(mode="json"))
            write_json(evidence_dir / f"{asset.asset_id}.json", evidence)
        save_rows(
            staging,
            "sources",
            [
                row.model_copy(
                    update={"assets": [a for a in row.assets if a.asset_id in cohort_ids]}
                )
                for row in sources
                if any(a.asset_id in cohort_ids for a in row.assets)
            ],
        )
        save_rows(staging, "media", cohort_rows)
        snapshot = split_snapshot(cohort_rows)
        freeze = {
            "schema_version": 1,
            "assignment": COHORT_VERSION,
            "sampling_hz": SAMPLE_HZ,
            "assets": snapshot,
            "fingerprint": fingerprint(snapshot),
        }
        write_json(staging / "manifests" / "split.json", freeze)
        report = validate(staging, require_splits=True)
        if report["errors"]:
            raise ValueError(f"cohort dataset failed validation: {report['errors'][0]}")
        dataset_key = fingerprint(
            {
                "freeze": freeze,
                "labels": {
                    asset.asset_id: checksum(labels_path(staging, asset.asset_id))
                    for asset in cohort_rows
                },
            }
        )
        prepared = staging / "processed" / dataset_key
        export(staging, prepared, cohort_rows, SAMPLE_HZ)
        write_json(
            staging / "manifests" / "prepared.json",
            {
                "schema_version": 1,
                "path": prepared.relative_to(staging).as_posix(),
                "fingerprint": dataset_key,
                "split_fingerprint": freeze["fingerprint"],
            },
        )
        manifest = cohort_manifest(
            record, cohort_rows, groups, freeze, dataset_key, prepared, reserved
        )
        if COHORT.exists() and not rehearse:
            expected = read_json(COHORT)
            if manifest != expected:
                raise ValueError("the rebuilt cohort differs from the committed cohort manifest")
        if not rehearse:
            write_json(staging / "manifests" / "cohort.json", manifest)
        staging.rename(output)
    return manifest


def cohort_manifest(record, rows, groups, freeze, dataset_key, prepared, reserved) -> dict:
    samples = read_json(prepared / "detection.json")["samples"]
    positives = [row for row in samples if row["boxes"]]
    per_group = Counter(
        groups[row["recording_group_id"]]["recording_group_id"] for row in positives
    )
    manifest = {
        "schema_version": 1,
        "cohort_version": COHORT_VERSION,
        "sampling_hz": SAMPLE_HZ,
        "split_fingerprint": freeze["fingerprint"],
        "prepared_fingerprint": dataset_key,
        "review_record": RECORD.relative_to(PROJECT).as_posix(),
        "review_record_sha256": checksum(RECORD),
        "reviewer": record["method"]["reviewer"],
        "reviewed_on": record["method"]["reviewed_on"],
        "camera_modes": record["camera_modes"],
        "group_isolation": record["group_isolation"],
        "duplicate_audit": record["duplicate_audit"],
        "reserved_groups": dict(sorted(reserved.items())),
        "groups": [
            {
                "recording_group_id": name,
                "source_id": group["source_id"],
                "camera_mode": group["camera_mode"],
                "media_types": group["media_types"],
                "assets": group["asset_ids"],
                "prepared_positive_frames": per_group[name],
            }
            for name, group in sorted(groups.items())
        ],
        "counts": {
            "recording_groups": len(groups),
            "assets": len(rows),
            "reviewed_frames": len(record["judgments"]),
            "admitted_frames": len(positives),
            "admitted_boxes": sum(len(row["boxes"]) for row in positives),
            "abstained_frames": sum(
                1 for row in record["judgments"] if row["outcome"] == "abstain"
            ),
            "negative_frames": sum(
                1 for row in record["judgments"] if row["outcome"] == "negative"
            ),
            "static_camera_groups": sum(1 for g in groups.values() if g["camera_mode"] == "static"),
            "video_groups": sum(1 for g in groups.values() if "video" in g["media_types"]),
            "still_groups": sum(1 for g in groups.values() if "image" in g["media_types"]),
        },
        "frames": [
            {
                "asset_id": row["asset_id"],
                "recording_group_id": row["recording_group_id"],
                "frame_index": row["frame_index"],
                "timestamp_s": row["timestamp_s"],
                "path": row["path"],
                "boxes": row["boxes"],
            }
            for row in samples
        ],
    }
    manifest["fingerprint"] = fingerprint(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="acquired corpus root")
    parser.add_argument("--output", type=Path, required=True, help="new cohort dataset root")
    parser.add_argument(
        "--rehearse",
        action="store_true",
        help="build an unfinished cohort without the group floor or the committed-manifest check",
    )
    args = parser.parse_args()
    try:
        manifest = install(args.source, args.output, args.rehearse)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(
        f"Installed {manifest['cohort_version']} {manifest['fingerprint']} "
        f"{manifest['prepared_fingerprint']} {args.output}"
    )


if __name__ == "__main__":
    main()
