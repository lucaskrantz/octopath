"""Freeze the field-v2 benchmark from Octopath's acquired corpus."""

import argparse
import json
import shutil
import tempfile
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import av
import yaml

from octopus.config import PipelineConfig
from octopus.datasets.acquire import image_perceptual_hash, media_info
from octopus.datasets.convert import export
from octopus.datasets.manifest import (
    Annotation,
    Asset,
    Labels,
    labels_path,
    load_manifest,
    save_rows,
)
from octopus.datasets.trajectories import collect
from octopus.datasets.validate import split_snapshot, validate
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json
from octopus.video.decode import Decoder

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
PILOT = PACK.parent / "reviewed"
FIELD_V1 = PACK.parent / "field-v1"
SAMPLE_HZ = 1.5
NEAR_DUPLICATE_BITS = 5

# Committed exports that record membership of a training, selection or calibration cohort. A frozen
# test group may appear in none of them; the demo entry is recorded but is not a selection export.
PRIOR_EXPORTS = {
    "training": [
        "tools/annotate/field-v1/verification/empty-intervals-cohort.json",
        "tools/annotate/field-v1/verification/hard-clips-ablation-cohort.json",
        "tools/annotate/field-v1/verification/hard-clips-overlay-cohort.json",
        "tools/annotate/field-v1/verification/hard-clips-seed-variance-cohort.json",
        "tools/annotate/field-v1/verification/stills-ablation-cohort.json",
    ],
    "selection": [
        "tools/annotate/field-v1/verification/empty-interval-pool-cohort.json",
        "tools/annotate/field-v1/verification/checkpoint-selection-cohorts.json",
        "tools/annotate/field-v1/verification/benchmark.json",
        "tools/annotate/field-v1/verification/final-test-scores.json",
        "tools/annotate/field-v1/verification/final-test-gates-report.json",
        "tools/annotate/field-v1/verification/final-test-tracking-replay.json",
    ],
    "demo": ["tools/annotate/field-v1/verification/real-inference-demo.json"],
}


def digest_frame(frame):
    return sha256(frame.image.tobytes()).hexdigest()


def excerpt(original: Path, target: Path, ranges, asset: Asset) -> list:
    """Preserve source pixels and relative PTS for one or more inclusive frame ranges."""
    target.parent.mkdir(parents=True, exist_ok=True)
    wanted = [index for first, last in ranges for index in range(first, last + 1)]
    allowed = set(wanted)
    inputs = []
    with av.open(str(target), "w", format="nut", options={"fflags": "+bitexact"}) as output:
        stream = output.add_stream(
            "ffv1", rate=Fraction(asset.nominal_fps or 25).limit_denominator(1001)
        )
        stream.width, stream.height = asset.width, asset.height
        stream.pix_fmt = "bgr0"
        stream.codec_context.thread_count = 1
        start = None
        for frame in Decoder(original):
            if frame.index > wanted[-1]:
                break
            if frame.index not in allowed:
                continue
            if start is None:
                time_base = frame.time_base
                start = frame.pts * time_base
                stream.time_base = time_base
                stream.codec_context.time_base = time_base
            relative = frame.pts * frame.time_base - start
            ticks = relative / time_base
            if ticks.denominator != 1:
                raise ValueError(f"{asset.asset_id}: excerpt timestamps require resampling")
            picture = av.VideoFrame.from_ndarray(frame.image, format="bgr24")
            picture.pts, picture.time_base = int(ticks), time_base
            for packet in stream.encode(picture):
                output.mux(packet)
            inputs.append((relative, digest_frame(frame)))
        for packet in stream.encode():
            output.mux(packet)
    decoded = [
        (frame.timestamp, digest_frame(frame), frame.pts * frame.time_base)
        for frame in Decoder(target)
    ]
    if (
        len(inputs) != len(wanted)
        or [(elapsed, frame_hash) for _, frame_hash, elapsed in decoded] != inputs
    ):
        raise ValueError(f"{asset.asset_id}: source frame count, pixels or timestamps changed")
    return decoded


def frame_set(ranges):
    return {i for start, end in ranges for i in range(start, end + 1)}


def runs(frames):
    result = []
    for frame in sorted(frames):
        if result and result[-1][1] == frame - 1:
            result[-1][1] = frame
        else:
            result.append([frame, frame])
    return result


def box_at(keyframes, indices, index):
    right = bisect_right(indices, index)
    lower = keyframes[right - 1]
    if right == len(keyframes) or lower[0] == index:
        return lower[1:]
    upper = keyframes[right]
    fraction = (index - lower[0]) / (upper[0] - lower[0])
    return [a + fraction * (b - a) for a, b in zip(lower[1:], upper[1:], strict=True)]


def canonical(clip, review, asset, frames, prompt):
    sources = [index for first, last in clip["source_ranges"] for index in range(first, last + 1)]
    scope = set(sources)
    negative = frame_set(review["negative"])
    uncertain = frame_set(review["presence_uncertain"])
    if negative & uncertain or not (negative | uncertain) <= scope:
        raise ValueError(f"{asset.asset_id}: contradictory or out-of-range presence judgments")
    for name, ranges in review["challenges"].items():
        if not frame_set(ranges) <= scope:
            raise ValueError(f"{asset.asset_id}: challenge {name} extends outside the excerpt")
    judgments = []
    for track in review["tracks"]:
        ambiguous = frame_set(track.get("identity_ambiguous", []))
        occluded = frame_set(track.get("occluded", []))
        truncated = frame_set(track.get("truncated", []))
        for keys in track["segments"]:
            indices = [row[0] for row in keys]
            if indices != sorted(set(indices)):
                raise ValueError(f"{asset.asset_id}: keyframes must be unique and ordered")
            for index in range(indices[0], indices[-1] + 1):
                if index not in scope:
                    raise ValueError(f"{asset.asset_id}: keyframe outside the excerpt")
                x1, y1, x2, y2 = box_at(keys, indices, index)
                judgments.append(
                    Annotation(
                        video_id=asset.video_id,
                        frame_index=sources.index(index),
                        timestamp_s=frames[sources.index(index)][0],
                        track_id=track["id"],
                        bbox_xyxy=(
                            round(x1 * asset.width / 1000, 3),
                            round(y1 * asset.height / 1000, 3),
                            round(x2 * asset.width / 1000, 3),
                            round(y2 * asset.height / 1000, 3),
                        ),
                        occluded=index in occluded,
                        truncated=index in truncated
                        or x1 == 0
                        or y1 == 0
                        or x2 == 1000
                        or y2 == 1000,
                        identity_ambiguous=index in ambiguous,
                    )
                )
    positive = {sources[a.frame_index] for a in judgments}
    if positive & (negative | uncertain) or positive | negative | uncertain != scope:
        raise ValueError(f"{asset.asset_id}: every frame needs one adjudicated presence status")
    prompt_hash = sha256(prompt.encode()).hexdigest()
    labels = Labels(
        asset_id=asset.asset_id,
        reviewed_by=f"agent:claude-t034-reviewer@{prompt_hash[:16]}",
        exhaustive=True,
        reviewed_ranges=runs({sources.index(i) for i in scope - uncertain}),
        challenges=sorted(review["challenges"]),
        annotations=sorted(judgments, key=lambda a: (a.frame_index, a.track_id)),
    )
    evidence = {
        "schema_version": 1,
        "asset_id": asset.asset_id,
        "asset_sha256": asset.sha256,
        "prompt": prompt,
        "prompt_sha256": prompt_hash,
        "schema_sha256": fingerprint(Labels.model_json_schema()),
        "labels_sha256": fingerprint(labels.model_dump(mode="json")),
        "response": json.dumps(review, ensure_ascii=False),
        "frames": [
            {"frame_index": index, "sha256": frame_hash}
            for index, (_, frame_hash, _) in enumerate(frames)
        ],
    }
    return labels, evidence


def prior_export_check(test_groups, test_assets):
    """Prove no field-v2 test group appears in a prior training, selection or calibration export."""
    needles = set(test_groups) | set(test_assets)
    record = {
        "subject_count": len(needles),
        "method": "recording group, asset ID and media SHA-256",
    }
    hits = {}
    for role, files in PRIOR_EXPORTS.items():
        found = []
        for name in files:
            text = (PROJECT / name).read_text()
            for needle in needles:
                if needle in text and name not in found:
                    found.append(name)
        hits[role] = found
    if any(hits[role] for role in ("training", "selection")):
        raise ValueError(f"a field-v2 test group appears in a prior export: {hits}")
    record["training_or_selection_exports"] = hits["training"]
    record["no_training_or_selection_membership"] = True
    record["demo_exports"] = hits["demo"]
    record["scanned"] = sum(len(files) for files in PRIOR_EXPORTS.values())
    return record


def disjoint_from_field_v1(field_v1, groups, assets, hashes):
    recorded = set(field_v1["partitions"]["val"]["recording_groups"])
    recorded |= set(field_v1["partitions"]["test"]["recording_groups"])
    recorded |= {clip["recording_group_id"] for clip in field_v1["clips"]}
    recorded_assets = {clip["source_asset"] for clip in field_v1["clips"]}
    recorded_hashes = {clip["source_sha256"] for clip in field_v1["clips"]}
    overlap = {
        "recording_groups": sorted(recorded & groups),
        "assets": sorted(recorded_assets & assets),
        "media_sha256": sorted(recorded_hashes & hashes),
    }
    if any(overlap.values()):
        raise ValueError(f"field-v2 shares footage with field-v1: {overlap}")
    return {
        "field_v1_recording_groups": sorted(recorded),
        "field_v1_assets": sorted(recorded_assets),
        "overlap": overlap,
    }


def install(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise ValueError(f"benchmark destination already exists: {destination}")
    if source == destination or source.is_relative_to(destination):
        raise ValueError("the acquired dataset must remain outside the destination")
    plan = read_json(PACK / "plan.json")
    pilot = read_json(PILOT / "verification" / "split.json")
    field_v1 = read_json(FIELD_V1 / "verification" / "benchmark.json")
    if pilot["fingerprint"] != fingerprint(pilot["assets"]):
        raise ValueError("first-detector source split fingerprint mismatch")
    sources, media = load_manifest(source)
    originals = {asset.asset_id: asset for asset in media}
    source_by_id = {record.source_id: record for record in sources}
    (train_id,) = [name for name, entry in pilot["assets"].items() if entry[1] == "train"]
    train = originals[train_id].model_copy(
        update={"split": "train", "annotation_status": "reviewed"}
    )
    if split_snapshot([train])[train_id] != pilot["assets"][train_id]:
        raise ValueError("first-detector training video differs from the frozen pilot")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "dataset"
        evidence_dir = staging / "annotations" / "evidence"
        evidence_dir.mkdir(parents=True)
        for dirname, target in (
            ("labels", labels_path(staging, train_id)),
            ("evidence", evidence_dir / f"{train_id}.json"),
        ):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PILOT / dirname / f"{train_id}.json", target)
        train_media = dataset_path(staging, train.relative_path)
        train_media.parent.mkdir(parents=True)
        shutil.copyfile(dataset_path(source, train.relative_path), train_media)
        decoded = {}
        for frame in Decoder(train_media):
            decoded[digest_frame(frame)] = ("train", image_perceptual_hash(frame.image))
        assets = [train]
        entries = []
        source_asset_ids = {train_id}
        groups = {train.recording_group_id: "train"}
        modes = Counter({"train": 1})
        prompt = (PACK / "review-prompt.txt").read_text()
        per_split = {"val": Counter(), "test": Counter()}
        expected_path = PACK / "verification" / "benchmark.json"
        expected = read_json(expected_path) if expected_path.exists() else None
        configuration = PipelineConfig.model_validate(
            expected["forecast_configuration"]
            if expected
            else yaml.safe_load((PROJECT / "configs" / "pipeline.yaml").read_text())
        )
        for clip in plan["clips"]:
            original = originals[clip["source_asset"]]
            source_record = source_by_id[original.source_id]
            split = clip["split"]
            if groups.setdefault(original.recording_group_id, split) != split:
                raise ValueError("an original recording group crosses partitions")
            path = dataset_path(source, original.relative_path)
            if (
                checksum(path) != original.sha256
                or "evaluation" not in source_record.permitted_uses
            ):
                raise ValueError(
                    f"{original.asset_id}: changed source media or missing evaluation rights"
                )
            name = f"field-v2-{clip['id']}"
            relative = f"raw/{original.source_id}/{name}.nut"
            target = dataset_path(staging, relative)
            ranges = clip["source_ranges"]
            if any(later[0] <= earlier[1] for earlier, later in zip(ranges, ranges[1:])):
                raise ValueError(f"{name}: source ranges must be ordered and disjoint")
            frames = excerpt(path, target, ranges, original)
            for frame in Decoder(target):
                frame_hash = digest_frame(frame)
                known = decoded.setdefault(frame_hash, (split, image_perceptual_hash(frame.image)))
                if known[0] != split:
                    raise ValueError(f"{original.asset_id}: decoded duplicate crosses splits")
            asset = original.model_copy(
                update={
                    **media_info(target, "video"),
                    "asset_id": name,
                    "video_id": name,
                    "relative_path": relative,
                    "sha256": checksum(target),
                    "size_bytes": target.stat().st_size,
                    "split": split,
                    "annotation_status": "reviewed",
                }
            )
            review = read_json(PACK / "reviews" / f"{clip['id']}.json")
            if not review["adjudication"]:
                raise ValueError(f"{name}: adjudication is incomplete")
            labels, evidence = canonical(clip, review, asset, frames, prompt)
            write_json(labels_path(staging, name), labels.model_dump(mode="json"))
            write_json(evidence_dir / f"{name}.json", evidence)
            windows = collect(staging, [asset], configuration)
            complete = [window for window in windows.windows if window.mask.all()]
            challenges = {
                challenge: len(frame_set(entry))
                for challenge, entry in review["challenges"].items()
            }
            counts = {
                "frames": len(frames),
                "positive_frames": len({a.frame_index for a in labels.annotations}),
                "negative_frames": len(frame_set(review["negative"])),
                "presence_uncertain_frames": len(frame_set(review["presence_uncertain"])),
                "complete_forecast_windows": len(complete),
                "moving_forecast_windows": sum(window.moving is True for window in complete),
                **{f"challenge_frames:{key}": value for key, value in challenges.items()},
            }
            entries.append(
                {
                    **clip,
                    "asset_id": name,
                    "source_id": original.source_id,
                    "source_catalog_reference": source_record.reference,
                    "source_version": source_record.version,
                    "source_license": source_record.license,
                    "source_attribution": source_record.attribution,
                    "source_permitted_uses": source_record.permitted_uses,
                    "recording_group_id": original.recording_group_id,
                    "source_reference": next(
                        row.reference
                        for row in source_record.assets
                        if row.asset_id == original.asset_id
                    ),
                    "source_sha256": original.sha256,
                    "media_sha256": asset.sha256,
                    "labels_sha256": evidence["labels_sha256"],
                    "review_record_sha256": checksum(PACK / "reviews" / f"{clip['id']}.json"),
                    "first_review_sha256": checksum(PACK / "primary" / f"{clip['id']}.json"),
                    "review_independence": "single agent session; no blind second reviewer",
                    "camera_mode": asset.camera_mode,
                    "counts": counts,
                }
            )
            assets.append(asset)
            source_asset_ids.add(original.asset_id)
            modes[split] += 1
            per_split[split].update(counts)

        test_groups = sorted(g for g, role in groups.items() if role == "test")
        test_assets = sorted(asset.asset_id for asset in assets if asset.split == "test")
        disjoint = disjoint_from_field_v1(
            field_v1,
            set(groups),
            set(source_asset_ids),
            {
                original.sha256
                for original in originals.values()
                if original.asset_id in source_asset_ids
            },
        )
        test_hashes = sorted(
            entry["source_sha256"] for entry in entries if entry["split"] == "test"
        )
        prior = prior_export_check(test_groups + test_hashes, test_assets)
        if len(test_groups) < 2 or len(groups) < 4:
            raise ValueError(
                "field-v2 requires two reserved test groups and two development groups"
            )
        for split, counts in per_split.items():
            if sum(role == split for role in groups.values()) < 2:
                raise ValueError(f"{split} requires two independent benchmark groups")
            if counts["positive_frames"] * 2 < counts["frames"]:
                raise ValueError(f"{split} lacks reviewed positive frames")
        if not any(asset.camera_mode == "static" for asset in assets if asset.split == "test"):
            raise ValueError("the reserved test split requires a static-camera group")
        if len({entry["source_credit"] for entry in entries if entry["split"] == "test"}) < 2:
            raise ValueError("the reserved test split requires two independent uploaders")

        save_rows(
            staging,
            "sources",
            [
                record.model_copy(
                    update={
                        "assets": [row for row in record.assets if row.asset_id in source_asset_ids]
                    }
                )
                for record in sources
                if any(row.asset_id in source_asset_ids for row in record.assets)
            ],
        )
        save_rows(staging, "media", assets)
        snapshot = split_snapshot(assets)
        freeze = {
            "schema_version": 1,
            "assignment": "field-v2",
            "sampling_hz": SAMPLE_HZ,
            "assets": snapshot,
            "fingerprint": fingerprint(snapshot),
        }
        write_json(staging / "manifests" / "split.json", freeze)
        report = validate(staging, require_splits=True)
        if report["errors"]:
            raise ValueError(f"benchmark failed dataset validation: {report['errors'][0]}")
        dataset_key = fingerprint(
            {
                "freeze": freeze,
                "labels": {a.asset_id: checksum(labels_path(staging, a.asset_id)) for a in assets},
            }
        )
        prepared = staging / "processed" / dataset_key
        export(staging, prepared, assets, SAMPLE_HZ)
        write_json(
            staging / "manifests" / "prepared.json",
            {
                "schema_version": 1,
                "path": prepared.relative_to(staging).as_posix(),
                "fingerprint": dataset_key,
                "split_fingerprint": freeze["fingerprint"],
            },
        )
        splits = {hash: split for hash, (split, _) in decoded.items()}
        exact = Counter(splits.values())
        distances = []
        by_split = {}
        degenerate = Counter()
        for frame_hash, (split, phash) in decoded.items():
            # A constant hash carries no frequency information, so it is not evidence of similarity.
            if phash in (0, (1 << 64) - 1):
                degenerate[split] += 1
                continue
            by_split.setdefault(split, set()).add(phash)
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            pair = [
                (a ^ b).bit_count() for a in by_split.get(left, ()) for b in by_split.get(right, ())
            ]
            if not pair:
                raise ValueError(f"{left}/{right} duplicate audit has no frame pairs")
            closest = min(pair)
            if closest < NEAR_DUPLICATE_BITS:
                for split_a, split_b in ((left, right),):
                    values_a = {h: (ph, h) for h, (s2, ph) in decoded.items() if s2 == split_a}
                    values_b = {ph: h for h, (s2, ph) in decoded.items() if s2 == split_b}
                    for ph, h in values_a.items():
                        if ph in values_b:
                            print(
                                "DEBUG collision", split_a, h[:12], split_b, values_b[ph][:12], ph
                            )

                raise ValueError(
                    f"{left}/{right} frames are perceptually inseparable: {closest} bits"
                )
            distances.append(closest)
        benchmark = {
            "schema_version": 1,
            "benchmark_version": plan["benchmark_version"],
            "first_detector_split_fingerprint": pilot["fingerprint"],
            "split_fingerprint": freeze["fingerprint"],
            "prepared_fingerprint": dataset_key,
            "forecast_configuration": configuration.model_dump(mode="json"),
            "clips": entries,
            "partitions": {
                split: {
                    "recording_groups": sorted(g for g, role in groups.items() if role == split),
                    "camera_modes": {
                        mode: sum(
                            1
                            for asset in assets
                            if asset.split == split and asset.camera_mode == mode
                        )
                        for mode in sorted({a.camera_mode for a in assets if a.split == split})
                    },
                    "counts": dict(counts),
                }
                for split, counts in per_split.items()
            },
            "train_partition": {
                "recording_groups": sorted(g for g, role in groups.items() if role == "train"),
                "camera_modes": {train.camera_mode: 1},
                "carried_from": "tools/annotate/reviewed (the frozen recipe's training asset)",
            },
            "disjoint_from_field_v1": disjoint,
            "prior_export_membership_check": prior,
            "duplicate_check": {
                "method": "exact decoded pixel SHA-256 plus 64-bit DCT perceptual hash, every "
                "decoded benchmark frame",
                "frames": len(decoded),
                "frame_count_by_split": dict(sorted(exact.items())),
                "cross_split_exact_matches": 0,
                "minimum_cross_split_perceptual_distance": distances,
                "perceptual_rejection_distance": NEAR_DUPLICATE_BITS,
                "degenerate_perceptual_hashes": dict(sorted(degenerate.items())),
                "pairs": ["train/val", "train/test", "val/test"],
            },
            "reserved_split_rule": {
                "split": "test",
                "spent": False,
                "spend_rule": "The field-v2 test groups may be scored exactly once, by one recorded "
                "run whose recipe, checkpoint, camera policy and operating points are fixed and "
                "committed before the run. After that run the split is spent and cannot select, "
                "tune, calibrate or re-read anything.",
            },
            "agreement_rule": "source-frame presence state, corresponding track count or box IoU "
            "below 0.50",
        }
        benchmark["fingerprint"] = fingerprint(benchmark)
        if expected is not None and benchmark != expected:
            raise ValueError("the rebuilt benchmark differs from the committed field-v2 manifest")
        write_json(staging / "manifests" / "benchmark.json", benchmark)
        staging.rename(destination)
    return benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="acquired dataset root")
    parser.add_argument("--output", type=Path, required=True, help="new field benchmark root")
    args = parser.parse_args()
    try:
        benchmark = install(args.source, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Installed {benchmark['benchmark_version']} {benchmark['fingerprint']} in {args.output}")


if __name__ == "__main__":
    main()
