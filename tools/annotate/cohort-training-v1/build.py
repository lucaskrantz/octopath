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
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import av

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
from octopus.video.decode import Decoder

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


def donor_rect(rect: list[int], fill_from: str) -> list[int]:
    """The equal-sized band beyond a rectangle's fill edge, mirrored into it (T-018's rule)."""
    x1, y1, x2, y2 = rect
    height = y2 - y1
    if fill_from == "below":
        return [x1, y2, x2, y2 + height]
    if fill_from == "above":
        return [x1, y1 - height, x2, y1]
    raise ValueError(f"unknown fill direction {fill_from}")


def intersection(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    return None if x1 >= x2 or y1 >= y2 else [x1, y1, x2, y2]


def paint_overlays(image, overlays: list[dict]) -> None:
    """Mirror a recorded background band into each overlay rectangle, in recorded order."""
    for overlay in overlays:
        rect = overlay["rect_xyxy"]
        donor = overlay.get("donor_xyxy") or donor_rect(rect, overlay["fill_from"])
        if not (
            0 <= rect[0] < rect[2] <= image.shape[1] and 0 <= rect[1] < rect[3] <= image.shape[0]
        ):
            raise ValueError(f"overlay rectangle outside the frame: {overlay['name']} {rect}")
        if not (
            0 <= donor[0] < donor[2] <= image.shape[1]
            and 0 <= donor[1] < donor[3] <= image.shape[0]
        ):
            raise ValueError(f"fill band outside the frame: {overlay['name']} {donor}")
        image[rect[1] : rect[3], rect[0] : rect[2]] = image[
            donor[1] : donor[3], donor[0] : donor[2]
        ][::-1]


def masked_media(original: Path, target: Path, asset: Asset, overlays_by_frame: dict) -> None:
    """Re-encode the clip with its overlays painted out, preserving frame indices and timestamps.

    Lossless FFV1 at the source resolution, so the prepared JPEGs carry the painted pixels and
    nothing else changes: the frame indices, the presentation timestamps and the label coordinates
    are the source's.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(target), "w", format="nut", options={"fflags": "+bitexact"}) as output:
        stream = output.add_stream(
            "ffv1", rate=Fraction(asset.nominal_fps or 25).limit_denominator(1001)
        )
        stream.width, stream.height = asset.width, asset.height
        stream.pix_fmt = "bgr0"
        stream.codec_context.thread_count = 4
        for frame in Decoder(original):
            if frame.index == 0:
                stream.time_base = frame.time_base
                stream.codec_context.time_base = frame.time_base
            pixels = frame.image.copy()
            paint_overlays(pixels, overlays_by_frame.get(frame.index, []))
            picture = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            picture.pts, picture.time_base = frame.pts, frame.time_base
            for packet in stream.encode(picture):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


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


def group_accounting(groups: dict[str, dict]) -> dict:
    """Video and still groups counted separately: a single still is not a recording group here."""
    video = {name for name, group in groups.items() if "video" in group["media_types"]}
    still = {name for name, group in groups.items() if "image" in group["media_types"]}
    return {
        "recording_groups": len(groups),
        "video_recording_groups": len(video),
        "still_observations": len(still),
        "static_video_groups": sum(1 for name in video if groups[name]["camera_mode"] == "static"),
    }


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
            {
                "frame_index": row["source_frame"],
                "sha256": row.get("masked_sha256") or row["sha256"],
            }
            for row in judgments
            if row["sha256"]
        ],
    }
    return labels, evidence


def mask_asset(asset: Asset, original: Asset, source: Path, staging: Path, judgments) -> tuple:
    """Write a painted copy of the clip and return the asset row that points at it."""
    overlays_by_frame = {
        row["source_frame"]: row["overlays"] for row in judgments if row.get("overlays")
    }
    painted = {
        row["source_frame"]: row["masked_sha256"] for row in judgments if row.get("masked_sha256")
    }
    admitted = [row for row in judgments if row["admitted"]]
    if sorted(painted) != sorted(row["source_frame"] for row in admitted):
        raise ValueError(f"{asset.asset_id}: every admitted frame needs a painted frame hash")
    relative = f"raw/{original.source_id}/{original.asset_id}-masked.nut"
    target = dataset_path(staging, relative)
    masked_media(dataset_path(source, original.relative_path), target, original, overlays_by_frame)
    decoded = {}
    for frame in Decoder(target):
        decoded[frame.index] = (frame.timestamp, sha256(frame.image.tobytes()).hexdigest())
    source_frames = {
        frame.index: frame.timestamp
        for frame in Decoder(dataset_path(source, original.relative_path))
    }
    if set(decoded) != set(source_frames):
        raise ValueError(f"{asset.asset_id}: masked media lost or added frames")
    for index, timestamp in source_frames.items():
        if abs(decoded[index][0] - timestamp) > 1e-9:
            raise ValueError(f"{asset.asset_id} frame {index}: masked media moved the timestamp")
    for index, digest in painted.items():
        if decoded[index][1] != digest:
            raise ValueError(
                f"{asset.asset_id} frame {index}: painted pixels differ from the record"
            )
    unused = set(overlays_by_frame) - set(painted)
    if unused:
        raise ValueError(f"{asset.asset_id}: overlay geometry for frames that are not admitted")
    metadata = Decoder(target).metadata()
    return (
        original.model_copy(
            update={
                "relative_path": relative,
                "sha256": checksum(target),
                "size_bytes": target.stat().st_size,
                "width": metadata["width"],
                "height": metadata["height"],
                "nominal_fps": metadata["nominal_fps"],
                "duration_s": metadata["duration_s"],
                "split": "train",
                "annotation_status": "reviewed",
            }
        ),
        target,
    )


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
    overlay_rules = record.get("overlay_rules", {})
    leaked = {name: reserved[name] for name in groups if name in reserved}
    if leaked:
        raise ValueError(f"reserved benchmark recording groups in the cohort: {sorted(leaked)}")
    if overlap := RESERVED_PROJECT_GROUPS & groups.keys():
        raise ValueError(f"pilot recording groups in the cohort: {sorted(overlap)}")
    accounting = group_accounting(groups)
    declared = record.get("group_accounting") or {}
    for key, value in accounting.items():
        if declared.get(key) != value:
            raise ValueError(
                f"the record's group accounting disagrees with the cohort at {key}: "
                f"{declared.get(key)!r} != {value!r}"
            )
    if (
        accounting["video_recording_groups"] < MINIMUM_GROUPS
        or accounting["static_video_groups"] < 6
    ) and not declared.get("shortfall_statement"):
        raise ValueError(
            "the cohort misses a group floor and the record does not state the shortfall"
        )
    if len(groups) < 2 and not rehearse:
        raise ValueError("a cohort needs more than one recording group")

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
        written_rows = []
        for asset in cohort_rows:
            original = media_by_id[asset.asset_id]
            target = dataset_path(staging, original.relative_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            if asset.asset_id in overlay_rules:
                asset, target = mask_asset(
                    asset, original, source, staging, reviewed[asset.asset_id]
                )
            else:
                shutil.copyfile(dataset_path(source, original.relative_path), target)
            written_rows.append(asset)
            labels, evidence = labels_for(asset, reviewed[asset.asset_id], record, prompt_hash)
            write_json(labels_path(staging, asset.asset_id), labels.model_dump(mode="json"))
            write_json(evidence_dir / f"{asset.asset_id}.json", evidence)
        cohort_rows = written_rows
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
    video_assets = {row.asset_id for row in rows if row.media_type == "video"}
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
        "group_accounting": record["group_accounting"],
        "overlay_handling": record.get("overlay_handling"),
        "box_provenance": record.get("box_provenance"),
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
            **group_accounting(groups),
            "assets": len(rows),
            "reviewed_frames": len(record["judgments"]),
            "admitted_frames": len(positives),
            "admitted_video_frames": sum(1 for row in positives if row["asset_id"] in video_assets),
            "admitted_still_observations": sum(
                1 for row in positives if row["asset_id"] not in video_assets
            ),
            "admitted_boxes": sum(len(row["boxes"]) for row in positives),
            "abstained_frames": sum(
                1 for row in record["judgments"] if row["outcome"] == "abstain"
            ),
            "negative_frames": sum(
                1 for row in record["judgments"] if row["outcome"] == "negative"
            ),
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
