from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from av.error import FFmpegError

from octopus.datasets.acquire import media_info
from octopus.datasets.manifest import load_manifest, read_labels, reviewed
from octopus.datasets.review_evidence import agent_frame_hashes
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json
from octopus.types import clip_box
from octopus.video.decode import Decoder


def validate(root: Path, require_splits: bool = False) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    groups: dict[str, set] = defaultdict(set)
    duplicates: dict[str, list[str]] = defaultdict(list)
    counts: Counter = Counter()
    coverage: Counter = Counter()
    image_hashes: dict[str, tuple[int, str]] = {}
    near_duplicates: list[list[str]] = []
    try:
        sources, assets = load_manifest(root)
    except (OSError, ValueError, TypeError, KeyError) as error:
        sources, assets = [], []
        errors.append(str(error))
    source_by_id = {source.source_id: source for source in sources}
    if len(source_by_id) != len(sources) or len({asset.asset_id for asset in assets}) != len(
        assets
    ):
        errors.append("duplicate source or asset ID")
    if not assets:
        errors.append("dataset contains no acquired assets")
    parents = {a.video_id: a for a in assets if a.media_type == "video"}
    if len(parents) != sum(a.media_type == "video" for a in assets):
        errors.append("duplicate video ID")
    for a in assets:
        counts[f"{a.split or 'unassigned'}:{a.media_type}:{a.annotation_status}"] += 1
        counts[f"source:{a.source_id}"] += 1
        groups[a.recording_group_id].add(a.split)
        duplicates[a.sha256].append(a.asset_id)
        source = source_by_id.get(a.source_id)
        if (
            source is None
            or source.status != "verified"
            or a.license_status != "verified"
            or not source.license
            or not source.creator
            or not source.attribution
            or not source.version
            or not source.acquired_on
            or not source.permitted_uses
        ):
            errors.append(f"{a.asset_id}: missing verified source provenance")
        elif (
            a.split
            and {"train": "training", "val": "evaluation", "test": "evaluation", "demo": "demo"}[
                a.split
            ]
            not in source.permitted_uses
        ):
            errors.append(f"{a.asset_id}: license provenance does not permit the assigned split")
        if a.media_type == "video" and not a.video_id:
            errors.append(f"{a.asset_id}: video requires a video_id")
        if a.media_type == "image" and a.video_id:
            parent = parents.get(a.video_id)
            if parent is None or parent.recording_group_id != a.recording_group_id:
                errors.append(f"{a.asset_id}: parent video or recording group mismatch")
        if require_splits and a.split is None and a.annotation_status != "excluded":
            errors.append(f"{a.asset_id}: split is unassigned")
        if a.perceptual_hash:
            image_hashes[a.asset_id] = (int(a.perceptual_hash, 16), a.recording_group_id)
        try:
            path = dataset_path(root, a.relative_path)
            if path.stat().st_size != a.size_bytes or checksum(path) != a.sha256:
                raise ValueError("file size or SHA-256 mismatch")
            info = media_info(path, a.media_type)
            if (info["width"], info["height"]) != (a.width, a.height):
                raise ValueError("decoded media dimensions differ from manifest")
            if a.annotation_status not in {"reviewed", "draft"}:
                if a.annotation_status == "unannotated":
                    coverage["unannotated"] += 1
                if a.media_type == "video":
                    for frame in Decoder(path):
                        if frame.image.shape[:2] != (a.height, a.width):
                            raise ValueError("changing video dimensions")
                continue
            labels = read_labels(root, a)
            if labels.asset_id != a.asset_id:
                raise ValueError("mismatched canonical labels asset ID")
            if a.annotation_status == "reviewed" and not (
                labels.exhaustive and labels.reviewed_by and labels.reviewed_ranges
            ):
                raise ValueError(
                    "reviewed labels require reviewer, exhaustive flag and frame ranges"
                )
            for i, (start, end) in enumerate(labels.reviewed_ranges):
                if start < 0 or end < start or (i and labels.reviewed_ranges[i - 1][1] >= start):
                    raise ValueError("invalid or overlapping review ranges")
            evidence_hashes = agent_frame_hashes(root, a, labels)
            needed = {label.frame_index for label in labels.annotations}
            timestamps = {}
            last = 0
            if a.media_type == "video":
                for frame in Decoder(path):
                    last = frame.index
                    if frame.image.shape[:2] != (a.height, a.width):
                        raise ValueError("changing video dimensions")
                    if last in needed:
                        timestamps[last] = frame.timestamp
                    expected_hash = evidence_hashes.get(last)
                    if (
                        expected_hash is not None
                        and sha256(frame.image.tobytes()).hexdigest() != expected_hash
                    ):
                        raise ValueError(f"agent review evidence SHA-256 mismatch for frame {last}")
            else:
                timestamps = {0: 0.0}
                if 0 in evidence_hashes and evidence_hashes[0] != a.sha256:
                    raise ValueError("agent review evidence SHA-256 mismatch for frame 0")
            if evidence_hashes and max(evidence_hashes) > last:
                raise ValueError("agent review evidence frame index extends beyond decoded media")
            if any(end > last for _, end in labels.reviewed_ranges):
                raise ValueError("review ranges extend beyond decoded media")
            identities = set()
            previous = -1
            by_frame: Counter = Counter()
            for label in labels.annotations:
                index = label.frame_index
                if index < previous:
                    raise ValueError("labels are not ordered by frame")
                previous = index
                if index not in timestamps or abs(label.timestamp_s - timestamps[index]) > 1e-6:
                    raise ValueError(f"annotation timestamp/index mismatch at frame {index}")
                if label.video_id != a.video_id:
                    raise ValueError("annotation video ID differs from media")
                if a.annotation_status == "reviewed" and not reviewed(labels, index):
                    raise ValueError("label outside reviewed intervals")
                identity = index, label.track_id
                if identity in identities:
                    raise ValueError(f"duplicate track annotation in frame {index}")
                identities.add(identity)
                if clip_box(label.bbox_xyxy, a.width, a.height) != label.bbox_xyxy:
                    raise ValueError(f"invalid bounding box in frame {index}")
                if label.visibility <= 0:
                    raise ValueError("fully invisible labels must be absent")
                if label.mantle_xy is not None:
                    x, y = label.mantle_xy
                    x1, y1, x2, y2 = label.bbox_xyxy
                    if not (x1 <= x <= x2 and y1 <= y <= y2):
                        raise ValueError("mantle landmark outside visible box")
                by_frame[index] += 1
                coverage["instances"] += 1
                coverage["occluded" if label.occluded else "unoccluded"] += 1
            if a.annotation_status == "reviewed":
                coverage["reviewed_positive_frames"] += len(by_frame)
                coverage["reviewed_negative_frames"] += sum(
                    end - start + 1 for start, end in labels.reviewed_ranges
                ) - len(by_frame)
                if labels.motion:
                    coverage[f"motion:{labels.motion}"] += 1
        except (OSError, ValueError, TypeError, FFmpegError) as error:
            errors.append(f"{a.asset_id}: {error}")
    for key, splits in groups.items():
        if len(splits - {None}) > 1:
            errors.append(f"recording group crosses splits: {key}")
    by_id = {asset.asset_id: asset for asset in assets}
    for sha, ids in duplicates.items():
        if len(ids) > 1:
            if len({by_id[asset_id].recording_group_id for asset_id in ids}) > 1:
                errors.append(f"exact duplicates cross recording groups: {', '.join(ids)}")
            else:
                warnings.append(f"exact duplicate {sha}: {', '.join(ids)}")
    hashes = list(image_hashes.items())
    # Eight bands guarantee discovery within Hamming distance six.
    bands: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (left, (lhash, lgroup)) in enumerate(hashes):
        keys = [(band, (lhash >> (8 * band)) & 255) for band in range(8)]
        neighbors = {j for key in keys for j in bands[key]}
        for j in sorted(neighbors):
            right, (rhash, rgroup) = hashes[j]
            if lgroup != rgroup and (lhash ^ rhash).bit_count() <= 6:
                near_duplicates.append([right, left])
                if (
                    by_id[right].split
                    and by_id[left].split
                    and by_id[right].split != by_id[left].split
                ):
                    errors.append(f"potential duplicate crosses splits: {right}, {left}")
        for key in keys:
            bands[key].append(i)
    if near_duplicates:
        warnings.append(f"{len(near_duplicates)} visually similar cross-group pairs require review")
    for split in ("train", "val", "test"):
        size = sum(split in assigned for assigned in groups.values())
        if size < 3:
            warnings.append(f"{split} has {size} independent groups")
    if coverage["reviewed_negative_frames"] == 0 or coverage["reviewed_positive_frames"] == 0:
        warnings.append("no reviewed coverage of both positives and negatives")
    freeze_path = root / "manifests" / "split.json"
    if require_splits:
        if not freeze_path.is_file():
            errors.append("frozen split manifest missing; run data prepare")
        else:
            frozen = read_json(freeze_path)
            current = split_snapshot(assets)
            if frozen.get("assets") != current or frozen.get("fingerprint") != fingerprint(current):
                errors.append("media manifest does not match frozen split")
    report = {
        "schema_version": 1,
        "errors": errors,
        "warnings": warnings,
        "counts": dict(counts),
        "coverage": dict(coverage),
        "near_duplicate_pairs": near_duplicates,
        "independent_groups": len(groups),
    }
    write_json(root / "manifests" / "quality.json", report)
    return report


def split_snapshot(assets: list) -> dict:
    return {a.asset_id: [a.recording_group_id, a.split, a.sha256] for a in assets}


def require_ready(root: Path, splits: tuple[str, ...]) -> str:
    report = validate(root, require_splits=True)
    if report["errors"]:
        raise ValueError(
            f"dataset failed validation: {report['errors'][0]}; see manifests/quality.json"
        )
    _, assets = load_manifest(root)
    for split in splits:
        cohort = [a for a in assets if a.split == split and a.annotation_status != "excluded"]
        if not cohort or any(a.annotation_status != "reviewed" for a in cohort):
            raise ValueError(f"{split} requires acquired, exhaustively reviewed data")
    from octopus.datasets.manifest import labels_path

    return fingerprint(
        {
            "split": read_json(root / "manifests" / "split.json")["fingerprint"],
            "annotations": {
                a.asset_id: checksum(labels_path(root, a.asset_id))
                for a in assets
                if a.split in {"train", "val", "test"} and a.annotation_status == "reviewed"
            },
        }
    )
