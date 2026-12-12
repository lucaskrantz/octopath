"""Build the frozen T-039 BRUV cohort from its committed review record.

The record (``tools/annotate/evidence/bruv-v1-report.json``) is the only source of truth: it names
every reviewed clip, every judged frame with its decoded pixel SHA-256, and the box placed on that
frame. This module turns it into a prepared octopus dataset with a held-out split, and refuses to
finish unless the result reproduces the committed cohort manifest exactly.
"""

import argparse
import json
import shutil
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml

from octopus.datasets.convert import export
from octopus.datasets.manifest import (
    Annotation,
    Asset,
    Labels,
    Source,
    labels_path,
    save_rows,
)
from octopus.datasets.validate import split_snapshot, validate
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
RECORD = PROJECT / "tools" / "annotate" / "evidence" / "bruv-v1-report.json"
REGISTRATION = PROJECT / "configs" / "bruv-sources.yaml"
HOLDOUT = PACK / "verification" / "holdout.json"
LOG = PACK / "verification" / "acquisition-log.json"
COHORT = PACK / "verification" / "cohort.json"
BENCHMARK_V1 = PROJECT / "tools" / "annotate" / "field-v1" / "verification" / "benchmark.json"
BENCHMARK_V2 = PROJECT / "tools" / "annotate" / "field-v2" / "verification" / "benchmark.json"
SAMPLE_HZ = 1.5
COHORT_VERSION = "cohort-bruv-v1"
PILOT_GROUP = "furvus-tci-ethogram-pilot"


def reserved_groups() -> dict[str, str]:
    """Recording groups owned by the frozen field benchmarks, keyed to their partition."""
    reserved = {}
    for path, label in ((BENCHMARK_V1, "field-v1"), (BENCHMARK_V2, "field-v2")):
        benchmark = read_json(path)
        for clip in benchmark["clips"]:
            reserved[clip["recording_group_id"]] = f"{label}/{clip['split']}"
    return reserved


def media_facts() -> dict[str, dict]:
    """Decoded dimensions and timing per asset, from the acquisition log."""
    return {row["asset_id"]: row for row in read_json(LOG)["files"]}


def registration() -> tuple[list[dict], dict[str, dict]]:
    document = yaml.safe_load(REGISTRATION.read_text())
    assets = {}
    for source in document["sources"]:
        for asset in source["assets"]:
            assets[asset["asset_id"]] = {**asset, "source_id": source["source_id"]}
    return document["sources"], assets


def labels_for(asset: Asset, clip: dict, rows: list[dict], prompt_sha256: str) -> tuple:
    """One canonical label file and its agent evidence, from the clip's judgments."""
    admitted = [row for row in rows if row["outcome"] == "positive"]
    if not admitted:
        raise ValueError(f"{asset.asset_id}: no admitted frame")
    annotations = []
    for row in admitted:
        for index, box in enumerate(row["boxes_xyxy"]):
            x1, y1, x2, y2 = box
            annotations.append(
                Annotation(
                    video_id=asset.video_id,
                    frame_index=row["frame_index"],
                    timestamp_s=row["timestamp_s"],
                    track_id=index,
                    bbox_xyxy=(x1, y1, x2, y2),
                    truncated=x1 <= 0 or y1 <= 0 or x2 >= asset.width or y2 >= asset.height,
                )
            )
    checked = [row for row in rows if row["outcome"] in {"positive", "negative"}]
    labels = Labels(
        asset_id=asset.asset_id,
        reviewed_by=f"agent:claude-t039-reviewer@{prompt_sha256[:16]}",
        exhaustive=True,
        reviewed_ranges=[[row["frame_index"], row["frame_index"]] for row in checked],
        motion=clip.get("motion"),
        challenges=sorted(clip.get("challenges", [])),
        annotations=annotations,
    )
    evidence = {
        "schema_version": 1,
        "asset_id": asset.asset_id,
        "asset_sha256": asset.sha256,
        "prompt": (PACK / "review-prompt.txt").read_text(),
        "prompt_sha256": prompt_sha256,
        "schema_sha256": fingerprint(Labels.model_json_schema()),
        "labels_sha256": fingerprint(labels.model_dump(mode="json")),
        "response": "\n".join(
            f"{row['frame_index']} {row['outcome']} "
            f"{';'.join(','.join(str(value) for value in box) for box in row['boxes_xyxy']) or '-'} "
            f"{row['note'] or row['reason']}"
            for row in rows
        ),
        "frames": [
            {"frame_index": row["frame_index"], "sha256": row["sha256"]}
            for row in rows
            if row["outcome"] in {"positive", "negative"}
        ],
    }
    return labels, evidence


def install(source: Path, output: Path, rehearse: bool = False) -> dict:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise ValueError(f"cohort destination already exists: {output}")
    record = read_json(RECORD)
    holdout = read_json(HOLDOUT)
    held = set(holdout["held_out_recording_groups"])
    reserved = reserved_groups()
    prompt_sha256 = sha256((PACK / "review-prompt.txt").read_bytes()).hexdigest()
    registration_sources, registered_assets = registration()

    clips = record["clips"]
    judgments: dict[str, list[dict]] = {}
    for row in record["judgments"]:
        judgments.setdefault(row["asset_id"], []).append(row)
    admitted = [clip for clip in clips if clip["positive_frames"]]
    groups = {clip["recording_group_id"] for clip in admitted}
    if overlap := reserved.keys() & groups:
        raise ValueError(f"reserved benchmark recording groups in the cohort: {sorted(overlap)}")
    if PILOT_GROUP in groups:
        raise ValueError("the pilot recording group is reserved")
    uncounted = {clip["recording_group_id"] for clip in clips} - held - groups
    if uncounted:
        raise ValueError(f"reviewed clips with no admitted frame but out of the hold-out: {uncounted}")
    held_without_clip = sorted(held - {clip["recording_group_id"] for clip in clips})

    rows, media = [], []
    for clip in admitted:
        asset_id = clip["asset_id"]
        if asset_id not in registered_assets:
            raise ValueError(f"reviewed clip is not registered: {asset_id}")
        registration_asset = registered_assets[asset_id]
        if registration_asset["sha256"] != clip["media_sha256"]:
            raise ValueError(f"{asset_id}: reviewed media differs from the registered SHA-256")
        staged = source / "staging" / registration_asset["source_id"] / registration_asset["reference"].rsplit("/", 1)[-1]
        if not staged.is_file() or checksum(staged) != registration_asset["sha256"]:
            raise ValueError(f"{asset_id}: staged media is missing or differs from its SHA-256")
        media.append((clip, registration_asset, staged, media_facts()[asset_id]))
        rows.append(clip)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        evidence_dir = staging / "annotations" / "evidence"
        evidence_dir.mkdir(parents=True)
        cohort_assets = []
        for clip, registration_asset, staged, facts in media:
            split = "test" if clip["recording_group_id"] in held else "train"
            relative = f"raw/{registration_asset['source_id']}/{staged.name}"
            target = dataset_path(staging, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(staged, target)
            asset = Asset(
                asset_id=clip["asset_id"],
                source_id=registration_asset["source_id"],
                recording_group_id=clip["recording_group_id"],
                video_id=clip["asset_id"],
                relative_path=relative,
                sha256=checksum(target),
                size_bytes=target.stat().st_size,
                media_type="video",
                width=facts["width"],
                height=facts["height"],
                duration_s=facts["duration_s"],
                nominal_fps=facts["nominal_fps"],
                split=split,
                license_status=next(
                    source["status"]
                    for source in registration_sources
                    if source["source_id"] == registration_asset["source_id"]
                ),
                annotation_status="reviewed",
                camera_mode=clip["camera_mode"],
            )
            labels, evidence = labels_for(
                asset, clip, judgments[asset.asset_id], prompt_sha256
            )
            write_json(labels_path(staging, asset.asset_id), labels.model_dump(mode="json"))
            write_json(evidence_dir / f"{asset.asset_id}.json", evidence)
            cohort_assets.append(asset)
        kept = {asset.asset_id for asset in cohort_assets}
        save_rows(
            staging,
            "sources",
            [
                Source.model_validate(
                    {
                        **source,
                        "assets": [row for row in source["assets"] if row["asset_id"] in kept],
                    }
                )
                for source in registration_sources
                if any(row["asset_id"] in kept for row in source["assets"])
            ],
        )
        save_rows(staging, "media", cohort_assets)
        snapshot = split_snapshot(cohort_assets)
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
                    for asset in cohort_assets
                },
            }
        )
        prepared = staging / "processed" / dataset_key
        export(staging, prepared, cohort_assets, SAMPLE_HZ)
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
            record, holdout, cohort_assets, freeze, dataset_key, prepared, reserved, held_without_clip
        )
        if COHORT.exists() and not rehearse:
            expected = read_json(COHORT)
            if manifest != expected:
                raise ValueError("the rebuilt cohort differs from the committed cohort manifest")
        if not rehearse:
            write_json(staging / "manifests" / "cohort.json", manifest)
            write_json(COHORT, manifest)
        staging.rename(output)
    return manifest


def cohort_manifest(
    record, holdout, assets, freeze, dataset_key, prepared, reserved, held_without_clip
) -> dict:
    samples = read_json(prepared / "detection.json")["samples"]
    positives = [row for row in samples if row["boxes"]]
    clips = {clip["asset_id"]: clip for clip in record["clips"]}
    per_group = Counter(row["recording_group_id"] for row in positives)
    per_split = Counter(asset.split for asset in assets)
    per_split_frames = Counter()
    for row in positives:
        per_split_frames[clips[row["asset_id"]]["recording_group_id"] in set(
            holdout["held_out_recording_groups"]
        )] += 1
    manifest = {
        "schema_version": 1,
        "cohort_version": COHORT_VERSION,
        "sampling_hz": SAMPLE_HZ,
        "split_fingerprint": freeze["fingerprint"],
        "prepared_fingerprint": dataset_key,
        "review_record": RECORD.relative_to(PROJECT).as_posix(),
        "review_record_sha256": checksum(RECORD),
        "review_record_fingerprint": record["fingerprint"],
        "reviewer": record["method"]["reviewer"],
        "reviewed_on": record["method"]["reviewed_on"],
        "licensing": record["licensing"],
        "group_accounting": record["group_accounting"],
        "abstentions": record["abstentions"],
        "reserved_benchmark_groups": dict(sorted(reserved.items())),
        "held_out_groups": holdout["held_out_recording_groups"],
        "held_out_groups_without_reviewed_clip": held_without_clip,
        "holdout_selection": json.loads(HOLDOUT.read_text())["selection_sha256"],
        "groups": [
            {
                "recording_group_id": group,
                "source_id": next(
                    clip["source_id"]
                    for clip in record["clips"]
                    if clip["recording_group_id"] == group
                ),
                "split": next(
                    asset.split for asset in assets if asset.recording_group_id == group
                ),
                "camera_mode": next(
                    asset.camera_mode for asset in assets if asset.recording_group_id == group
                ),
                "clips": sorted(
                    asset.asset_id for asset in assets if asset.recording_group_id == group
                ),
                "site": next(
                    clip["site"] for clip in record["clips"] if clip["recording_group_id"] == group
                ),
                "prepared_positive_frames": per_group[group],
            }
            for group in sorted({asset.recording_group_id for asset in assets})
        ],
        "counts": {
            "recording_groups": len({asset.recording_group_id for asset in assets}),
            "clips": len(assets),
            "reviewed_frames": len(record["judgments"]),
            "reviewed_positive_frames": record["group_accounting"]["positive_frames"],
            "admitted_frames": len(positives),
            "admitted_boxes": sum(len(row["boxes"]) for row in positives),
            "abstained_frames": record["group_accounting"]["abstained_frames"],
            "negative_frames": record["group_accounting"]["negative_frames"],
            "train_groups": per_split["train"],
            "test_groups": per_split["test"],
            "train_frames": per_split_frames[False],
            "test_frames": per_split_frames[True],
        },
        "frames": [
            {
                "asset_id": row["asset_id"],
                "recording_group_id": row["recording_group_id"],
                "split": next(
                    asset.split for asset in assets if asset.asset_id == row["asset_id"]
                ),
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
    parser.add_argument("--source", type=Path, required=True, help="dataset root holding staging/")
    parser.add_argument("--output", type=Path, required=True, help="new cohort dataset root")
    parser.add_argument(
        "--rehearse",
        action="store_true",
        help="build without comparing against the committed cohort manifest",
    )
    arguments = parser.parse_args()
    try:
        manifest = install(arguments.source, arguments.output, arguments.rehearse)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(
        f"Installed {manifest['cohort_version']} {manifest['fingerprint']} "
        f"{manifest['prepared_fingerprint']} {arguments.output}"
    )


if __name__ == "__main__":
    main()
