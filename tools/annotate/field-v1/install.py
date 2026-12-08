"""Install the field-v1 benchmark from Octopath's acquired corpus."""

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
from octopus.datasets.acquire import media_info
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
from octopus.types import iou
from octopus.video.decode import Decoder

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
PILOT = PACK.parent / "reviewed"
SAMPLE_HZ = 1.5


def digest_frame(frame):
    return sha256(frame.image.tobytes()).hexdigest()


def excerpt(original: Path, target: Path, first: int, last: int, asset: Asset) -> list:
    """Preserve all source pixels and relative PTS in a lossless, audio-free excerpt."""
    target.parent.mkdir(parents=True, exist_ok=True)
    inputs = []
    with av.open(str(target), "w", format="nut", options={"fflags": "+bitexact"}) as output:
        stream = output.add_stream(
            "ffv1", rate=Fraction(asset.nominal_fps or 25).limit_denominator(1001)
        )
        stream.width, stream.height = asset.width, asset.height
        stream.pix_fmt = "bgr0"
        stream.codec_context.thread_count = 1
        for frame in Decoder(original):
            if frame.index < first:
                continue
            if frame.index == first:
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
            if frame.index == last:
                break
        for packet in stream.encode():
            output.mux(packet)
    decoded = [
        (frame.timestamp, digest_frame(frame), frame.pts * frame.time_base)
        for frame in Decoder(target)
    ]
    if (
        len(inputs) != last - first + 1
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


def disagreement_frames(source_frames, primary, blind, asset):
    """Compare reviewer-matched identities and visible boxes in source coordinates."""
    primary_status = {
        status: frame_set(primary[key])
        for status, key in (("negative", "negative"), ("uncertain", "presence_uncertain"))
    }
    blind_status = {
        status: frame_set(blind["frame_status_intervals"][status])
        for status in ("negative", "uncertain")
    }
    primary_tracks = {}
    for track in primary["tracks"]:
        for keys in track["segments"]:
            indices = [row[0] for row in keys]
            for index in range(indices[0], indices[-1] + 1):
                primary_tracks.setdefault(index, {})[track["id"]] = tuple(
                    coordinate * size / 1000
                    for coordinate, size in zip(
                        box_at(keys, indices, index),
                        (asset.width, asset.height, asset.width, asset.height),
                        strict=True,
                    )
                )
    blind_tracks = {}
    for track_id, track in enumerate(blind["tracks"]):
        keys = sorted([int(index), *box] for index, box in track["keyframes"].items())
        indices = [row[0] for row in keys]
        for index in frame_set(track["visible_intervals"]):
            blind_tracks.setdefault(index, {})[track_id] = tuple(box_at(keys, indices, index))
    disagreements = set()
    for index in range(source_frames[0], source_frames[1] + 1):
        left = primary_tracks.get(index, {})
        right = blind_tracks.get(index, {})
        if (
            any((index in primary_status[s]) != (index in blind_status[s]) for s in primary_status)
            or left.keys() != right.keys()
            or any(iou(left[key], right[key]) < 0.5 for key in left.keys() & right.keys())
        ):
            disagreements.add(index)
    return runs(disagreements)


def canonical(clip, review, asset, frames, prompt):
    first, last = clip["source_frames"]
    scope = set(range(first, last + 1))
    negative = frame_set(review["negative"])
    uncertain = frame_set(review["presence_uncertain"])
    if negative & uncertain:
        raise ValueError(f"{asset.asset_id}: contradictory negative and uncertain judgments")
    judgments = []
    for name, ranges in review["challenges"].items():
        if not frame_set(ranges) <= scope:
            raise ValueError(f"{asset.asset_id}: challenge {name} extends outside the excerpt")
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
                        frame_index=index - first,
                        timestamp_s=frames[index - first][0],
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
    positive = {a.frame_index + first for a in judgments}
    if positive & (negative | uncertain) or positive | negative | uncertain != scope:
        raise ValueError(f"{asset.asset_id}: every frame needs one adjudicated presence status")
    prompt_hash = sha256(prompt.encode()).hexdigest()
    labels = Labels(
        asset_id=asset.asset_id,
        reviewed_by=f"agent:codex-t010-adjudicator@{prompt_hash[:16]}",
        exhaustive=True,
        reviewed_ranges=runs({index - first for index in scope - uncertain}),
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


def install(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise ValueError(f"benchmark destination already exists: {destination}")
    if source == destination or source.is_relative_to(destination):
        raise ValueError("the acquired dataset must remain outside the destination")
    plan = read_json(PACK / "plan.json")
    pilot = read_json(PILOT / "verification" / "split.json")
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
        frame_splits = {digest_frame(frame): "train" for frame in Decoder(train_media)}
        assets = [train]
        entries = []
        source_asset_ids = {train_id}
        groups = {train.recording_group_id: "train"}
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
                clip["source_sha256"] != original.sha256
                or checksum(path) != original.sha256
                or "evaluation" not in source_record.permitted_uses
            ):
                raise ValueError(
                    f"{original.asset_id}: changed source media or missing evaluation rights"
                )
            name = f"field-v1-{clip['id']}"
            relative = f"raw/{original.source_id}/{name}.nut"
            target = dataset_path(staging, relative)
            first, last = clip["source_frames"]
            frames = excerpt(path, target, first, last, original)
            for _, frame_hash, _ in frames:
                if frame_splits.setdefault(frame_hash, split) != split:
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
            review_path = PACK / "reviews" / f"{clip['id']}.json"
            review = read_json(review_path)
            primary_path = PACK / "primary" / f"{clip['id']}.json"
            primary = read_json(primary_path)
            blind_path = PACK / "independent" / f"{clip['id']}.json"
            blind = read_json(blind_path)
            blind_status = [
                frame_set(blind["frame_status_intervals"][status])
                for status in ("positive", "negative", "uncertain")
            ]
            if (
                blind["clip_id"] != original.asset_id
                or blind["reviewed_inclusive"] != [first, last]
                or set.union(*blind_status) != set(range(first, last + 1))
                or sum(map(len, blind_status)) != len(frames)
                or not review["adjudication"]
            ):
                raise ValueError(f"{name}: independent review or adjudication is incomplete")
            disagreements = disagreement_frames([first, last], primary, blind, asset)
            labels, evidence = canonical(clip, review, asset, frames, prompt)
            write_json(labels_path(staging, name), labels.model_dump(mode="json"))
            write_json(evidence_dir / f"{name}.json", evidence)
            windows = collect(staging, [asset], configuration)
            complete = [window for window in windows.windows if window.mask.all()]
            challenges = {
                challenge: len(frame_set(ranges))
                for challenge, ranges in review["challenges"].items()
            }
            counts = {
                "frames": len(frames),
                "positive_frames": len({a.frame_index for a in labels.annotations}),
                "negative_frames": len(frame_set(review["negative"])),
                "presence_uncertain_frames": len(frame_set(review["presence_uncertain"])),
                "complete_forecast_windows": len(complete),
                "moving_forecast_windows": sum(window.moving is True for window in complete),
                "review_disagreement_frames": len(frame_set(disagreements)),
                **{f"challenge_frames:{key}": count for key, count in challenges.items()},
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
                    "first_review_sha256": checksum(primary_path),
                    "adjudication_sha256": checksum(review_path),
                    "review_disagreement_source_ranges": disagreements,
                    "independent_review_sha256": checksum(blind_path),
                    "camera_mode": asset.camera_mode,
                    "counts": counts,
                }
            )
            assets.append(asset)
            source_asset_ids.add(original.asset_id)
            per_split[split].update(counts)
        if len({entry["source_id"] for entry in entries}) < 2:
            raise ValueError("the benchmark requires two independent field sources")
        for split, counts in per_split.items():
            if sum(role == split for role in groups.values()) < 2:
                raise ValueError(f"{split} requires two independent benchmark groups")
            if counts["moving_forecast_windows"] < 1:
                raise ValueError(f"{split} lacks a complete two-second moving forecast window")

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
            "assignment": "field-v1",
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
                    "recording_groups": sorted(
                        group for group, role in groups.items() if role == split
                    ),
                    "counts": dict(counts),
                }
                for split, counts in per_split.items()
            },
            "agreement_rule": "source-frame presence state, corresponding track count or box IoU below 0.50",
            "duplicate_check": {"method": "all decoded BGR frames", "cross_split_matches": 0},
        }
        benchmark["fingerprint"] = fingerprint(benchmark)
        if expected is not None and benchmark != expected:
            raise ValueError("the rebuilt benchmark differs from the committed field-v1 manifest")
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
