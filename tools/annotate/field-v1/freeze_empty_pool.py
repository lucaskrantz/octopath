"""Freeze the reviewed empty-interval pool and audit it against field-v1.

The review record authored for T-023 lives in `tools/annotate/evidence/empty-interval-pool-report.json`.
This command re-verifies every admitted frame against the corpus, proves the rights and
recording-group conditions the ticket requires, runs the perceptual duplicate audit against every
decoded field-v1 frame, and writes the frozen cohort with its fingerprint.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.manifest import load_manifest
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json
from octopus.video.decode import Decoder

REVIEW = Path(__file__).resolve().parents[2] / "annotate"
EVIDENCE = REVIEW / "evidence/empty-interval-pool-report.json"
SPLIT = Path(__file__).resolve().parent / "verification/split.json"
BENCHMARK = Path(__file__).resolve().parent / "verification/benchmark.json"
COHORT = Path(__file__).resolve().parent / "verification/empty-interval-pool-cohort.json"
NEAR_DUPLICATE_BITS = 5
MIN_CROSS_SCENE_BITS = 12
MIN_SCENES = 20
MIN_GROUPS = 3
RESERVED_EXTRA = ("commons-kora27-red-sea",)


def source_rights(sources, source_id: str) -> dict:
    by_id = {source.source_id: source for source in sources}
    if source_id not in by_id:
        raise ValueError(f"unknown source {source_id}")
    source = by_id[source_id]
    if (
        source.status != "verified"
        or "training" not in source.permitted_uses
        or not source.license
        or not source.version
        or not source.creator
        or not source.attribution
    ):
        raise ValueError(f"source {source_id} does not carry verified training rights")
    return {
        "source_id": source_id,
        "license": source.license,
        "version": source.version,
        "permitted_uses": list(source.permitted_uses),
        "attribution": source.attribution,
    }


def verify_frames(corpus: Path, evidence: dict) -> tuple[list[dict], dict[str, dict]]:
    """Re-decode every admitted frame and check the recorded hash, size and span membership."""
    sources, assets = load_manifest(corpus)
    by_id = {asset.asset_id: asset for asset in assets}
    scenes = {scene["scene_id"]: scene for scene in evidence["scenes"]}
    reserved = set(evidence["reserved_groups"])
    admitted: list[dict] = []
    decoded_cache: dict[str, list[tuple[int, object, float]]] = {}
    for scene in scenes.values():
        if scene["recording_group_id"] in reserved:
            raise ValueError(f"scene {scene['scene_id']} overlaps a reserved field group")
    for judgment in evidence["judgments"]:
        scene = scenes[judgment["scene_id"]]
        asset = by_id[judgment["asset_id"]]
        if (
            not judgment["admitted"]
            or judgment["outcome"] != "empty"
            or judgment["boxes_xyxy"]
            or asset.media_type != "video"
            or asset.split is not None
            or asset.license_status != "verified"
            or asset.recording_group_id != scene["recording_group_id"]
            or judgment["recording_group_id"] != asset.recording_group_id
            or (judgment["width"], judgment["height"]) != (asset.width, asset.height)
            or not scene["first_frame"] <= judgment["source_frame"] <= scene["last_frame"]
        ):
            raise ValueError(f"unverified negative or clip provenance for {judgment['asset_id']}")
        if asset.asset_id not in decoded_cache:
            path = dataset_path(corpus, asset.relative_path)
            if checksum(path) != asset.sha256:
                raise ValueError(f"acquired asset changed: {asset.asset_id}")
            decoded_cache[asset.asset_id] = [
                (frame.index, frame.image, frame.timestamp) for frame in Decoder(path)
            ]
        frame = next(
            (row for row in decoded_cache[asset.asset_id] if row[0] == judgment["source_frame"]),
            None,
        )
        if frame is None:
            raise ValueError(f"missing frame {judgment['source_frame']} of {asset.asset_id}")
        index, image, timestamp = frame
        pixel_hash = sha256(image.tobytes()).hexdigest()
        phash = image_perceptual_hash(image)
        if (
            pixel_hash != judgment["sha256"]
            or f"{phash:016x}" != judgment["phash"]
            or image.shape[:2] != (judgment["height"], judgment["width"])
            or abs(timestamp - judgment["timestamp_s"]) > 1e-3
        ):
            raise ValueError(f"frame {index} of {asset.asset_id} differs from the review record")
        admitted.append(
            {
                "scene_id": judgment["scene_id"],
                "asset_id": asset.asset_id,
                "recording_group_id": asset.recording_group_id,
                "source_id": asset.source_id,
                "source_frame": index,
                "timestamp_s": round(float(timestamp), 3),
                "sha256": pixel_hash,
                "phash": f"{phash:016x}",
                "width": image.shape[1],
                "height": image.shape[0],
                "note": judgment["note"],
            }
        )
    rights = {}
    for scene in scenes.values():
        source_id = by_id[scene["asset_id"]].source_id
        rights[source_id] = source_rights(sources, source_id)
    return admitted, rights


def verify_sampling(evidence: dict) -> None:
    """Every scene must carry the review sample its recorded rule prescribes."""
    for scene in evidence["scenes"]:
        count = scene["reviewed_frames"]
        expected = [
            round(scene["first_frame"] + i * (scene["last_frame"] - scene["first_frame"]) / (count - 1))
            for i in range(count)
        ]
        recorded = sorted(
            judgment["source_frame"]
            for judgment in evidence["judgments"]
            if judgment["scene_id"] == scene["scene_id"]
        )
        if recorded != expected:
            raise ValueError(f"{scene['scene_id']} frames differ from the sampling rule")


def scene_distances(admitted: list[dict]) -> dict:
    """Reject cross-scene near-duplicates and report the closest independent pair."""
    by_scene: dict[str, list[tuple[int, int]]] = {}
    for row in admitted:
        by_scene.setdefault(row["scene_id"], []).append((row["source_frame"], int(row["phash"], 16)))
    closest = 64
    closest_pair = None
    within = 64
    for (left, rows), (right, other) in combinations(by_scene.items(), 2):
        for frame, value in rows:
            for frame2, value2 in other:
                distance = (value ^ value2).bit_count()
                if distance < closest:
                    closest, closest_pair = distance, [left, frame, right, frame2]
                if distance <= MIN_CROSS_SCENE_BITS:
                    raise ValueError(f"scenes {left} and {right} are not independent enough")
    for rows in by_scene.values():
        for (_, value), (_, value2) in combinations(rows, 2):
            within = min(within, (value ^ value2).bit_count())
    return {
        "minimum_cross_scene_perceptual_distance": closest,
        "closest_scene_pair": closest_pair,
        "minimum_within_scene_perceptual_distance": within,
        "cross_scene_rejection_distance": MIN_CROSS_SCENE_BITS,
    }


def duplicate_check(corpus: Path, admitted: list[dict]) -> dict:
    """Compare every admitted frame with every decoded field-v1 frame."""
    split = read_json(SPLIT)
    video_splits = {group: name for group, name, _ in split["assets"].values()}
    reserved = set(video_splits)
    _, assets = load_manifest(corpus)
    by_id = {asset.asset_id: asset for asset in assets}
    field_assets = sorted(
        asset.asset_id
        for asset in assets
        if asset.media_type == "video" and asset.recording_group_id in reserved
    )
    groups = {row["recording_group_id"] for row in admitted}
    media = {by_id[row["asset_id"]].sha256 for row in admitted}
    pixels = {row["sha256"] for row in admitted}
    perceptual = [int(row["phash"], 16) for row in admitted]
    closest, closest_frame = 64, None
    counts: Counter[str] = Counter()
    for asset_id in field_assets:
        asset = by_id[asset_id]
        path = dataset_path(corpus, asset.relative_path)
        if asset.recording_group_id in groups or asset.sha256 in media or checksum(path) != asset.sha256:
            raise ValueError(f"field-v1 video overlaps the pool or changed: {asset_id}")
        for frame in Decoder(path):
            if sha256(frame.image.tobytes()).hexdigest() in pixels:
                raise ValueError(f"an admitted frame duplicates a frame of {asset_id}")
            phash = image_perceptual_hash(frame.image)
            distance = min((value ^ phash).bit_count() for value in perceptual)
            if distance < closest:
                closest, closest_frame = distance, [asset_id, frame.index]
            if distance <= NEAR_DUPLICATE_BITS:
                raise ValueError(f"perceptual overlap in {asset_id} at frame {frame.index}")
            counts[video_splits[asset.recording_group_id]] += 1
    return {
        "field_videos_checked": len(field_assets),
        "video_frames_checked": dict(counts),
        "including_test_integrity_only": True,
        "minimum_field_perceptual_distance": closest,
        "closest_field_frame": closest_frame,
        "perceptual_rejection_distance": NEAR_DUPLICATE_BITS,
        "recording_group_overlaps": 0,
        "exact_duplicates": 0,
        "near_duplicates_at_threshold": 0,
    }


def build(corpus: Path) -> dict:
    evidence = read_json(EVIDENCE)
    verify_sampling(evidence)
    admitted, rights = verify_frames(corpus, evidence)
    scenes = evidence["scenes"]
    groups = sorted({scene["recording_group_id"] for scene in scenes})
    independence = scene_distances(admitted)
    duplicates = duplicate_check(corpus, admitted)
    cohort = {
        "schema_version": 1,
        "version": evidence["version"],
        "corpus_root": str(corpus),
        "review_evidence_sha256": checksum(EVIDENCE),
        "field_benchmark_fingerprint": read_json(BENCHMARK)["fingerprint"],
        "field_split_fingerprint": read_json(SPLIT)["fingerprint"],
        "reserved_field_groups": sorted(evidence["reserved_groups"]),
        "excluded_extra_groups": list(RESERVED_EXTRA),
        "sources": rights,
        "scenes": [
            {key: value for key, value in scene.items() if key != "note"} for scene in scenes
        ],
        "frames": admitted,
        "metrics": {
            "scenes": len({scene["scene_id"] for scene in scenes}),
            "recording_groups": len(groups),
            "admitted_frames": len(admitted),
            "candidates_audited": len(evidence["candidate_audit"]),
            "target_scenes": MIN_SCENES,
            "target_groups": MIN_GROUPS,
            "target_reached": len(scenes) >= MIN_SCENES and len(groups) >= MIN_GROUPS,
        },
        "independence": independence,
        "duplicate_check": duplicates,
    }
    cohort["fingerprint"] = fingerprint(cohort)
    return cohort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=COHORT)
    options = parser.parse_args()
    cohort = build(options.corpus.resolve())
    write_json(options.output, cohort)
    print(
        f"{cohort['metrics']['scenes']} scenes in {cohort['metrics']['recording_groups']} groups, "
        f"{cohort['metrics']['admitted_frames']} frames, fingerprint {cohort['fingerprint']}"
    )


if __name__ == "__main__":
    main()
