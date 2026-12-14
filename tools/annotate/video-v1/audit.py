"""Perceptual-hash audit for cohort-video-v1.

Compares every admitted cohort frame with every decoded field-v1 and field-v2 benchmark frame and
with every other cohort scene. Writes the distances and every exact or near duplicate to
``verification/duplicate-audit.json``.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import cv2

from octopus.datasets.acquire import image_perceptual_hash
from octopus.io import read_json, write_json

import build

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
REVIEW = PACK / "review.json"
AUDIT = PACK / "verification" / "duplicate-audit.json"
NEAR_DUPLICATE_BITS = 5
VIDEO_SUFFIXES = {".nut", ".mp4", ".webm", ".mkv", ".mov"}


def decoded_frames(root: Path):
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
            continue
        with build.av.open(str(path)) as container:
            stream = container.streams.video[0]
            for index, frame in enumerate(container.decode(stream)):
                image = frame.to_ndarray(format="bgr24")
                yield (
                    image_perceptual_hash(image),
                    hashlib.sha256(image.tobytes()).hexdigest(),
                    path.relative_to(root).as_posix(),
                    index,
                )


def cohort_frames(record: dict, media_dir: Path, work: Path) -> list[dict]:
    manifest = build.build(record, media_dir, work)
    rows = []
    for sample in manifest["samples"]:
        image = cv2.imread(str(work / sample["image"]))
        if image is None:
            raise ValueError(f"missing prepared image {sample['image']}")
        rows.append({
            "source_id": sample["source_id"],
            "scene_index": sample["scene_index"],
            "sample_index": sample["sample_index"],
            "sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "perceptual_hash": f"{image_perceptual_hash(image):016x}",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, default=build.DEFAULT_MEDIA)
    parser.add_argument("--benchmark-v1", type=Path, required=True)
    parser.add_argument("--benchmark-v2", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=AUDIT)
    args = parser.parse_args()
    record = read_json(REVIEW)
    with tempfile.TemporaryDirectory() as temp:
        cohort = cohort_frames(record, args.media, Path(temp) / "cohort")

    benchmark = list(decoded_frames(args.benchmark_v1)) + list(decoded_frames(args.benchmark_v2))
    if not benchmark:
        raise ValueError("no decoded benchmark frames")
    benchmark_hashes = {row[1] for row in benchmark}
    rows = []
    for row in cohort:
        phash = int(row["perceptual_hash"], 16)
        best = min(benchmark, key=lambda other: (phash ^ other[0]).bit_count())
        distance = (phash ^ best[0]).bit_count()
        exact = row["sha256"] in benchmark_hashes
        rows.append({**row, "min_distance_bits": distance, "exact_match": exact,
                     "nearest_clip": best[2], "nearest_frame": best[3]})
    exact_matches = sum(1 for row in rows if row["exact_match"])
    near = [row for row in rows if row["min_distance_bits"] <= NEAR_DUPLICATE_BITS]
    if exact_matches or near:
        raise ValueError(
            f"cohort frames overlap the benchmark: {exact_matches} exact, {len(near)} near"
        )

    scenes = {}
    for row in cohort:
        scenes.setdefault((row["source_id"], row["scene_index"]), []).append(row)
    cross = []
    scene_keys = sorted(scenes)
    for i, left in enumerate(scene_keys):
        for right in scene_keys[i + 1:]:
            best = None
            for a in scenes[left]:
                ah = int(a["perceptual_hash"], 16)
                for b in scenes[right]:
                    distance = (ah ^ int(b["perceptual_hash"], 16)).bit_count()
                    if best is None or distance < best[0]:
                        best = (distance, a, b)
            if best is not None and best[0] <= NEAR_DUPLICATE_BITS:
                cross.append({
                    "left": f"{left[0]}/s{left[1]:03d}",
                    "right": f"{right[0]}/s{right[1]:03d}",
                    "distance_bits": best[0],
                    "left_sample": best[1]["sample_index"],
                    "right_sample": best[2]["sample_index"],
                    "exact": best[1]["sha256"] == best[2]["sha256"],
                })
    if cross:
        raise ValueError(f"cohort scenes share near-duplicate frames: {cross}")

    closest = min(rows, key=lambda row: row["min_distance_bits"])
    document = {
        "schema_version": 1,
        "method": (
            "64-bit DCT perceptual hash (octopus.datasets.acquire.image_perceptual_hash) of every "
            "admitted painted cohort frame against every decoded frame of field-v1 and field-v2, "
            "plus exact decoded-pixel SHA-256 equality; every cohort scene against every other "
            "cohort scene"
        ),
        "threshold_bits": NEAR_DUPLICATE_BITS,
        "cohort_frames": len(rows),
        "cohort_scenes": len(scenes),
        "benchmark_frames": len(benchmark),
        "benchmark_clips": sorted({row[2] for row in benchmark}),
        "exact_matches": exact_matches,
        "near_duplicates": len(near),
        "minimum_distance_bits": closest["min_distance_bits"],
        "minimum_pair": {
            "source_id": closest["source_id"],
            "scene_index": closest["scene_index"],
            "sample_index": closest["sample_index"],
            "clip": closest["nearest_clip"],
            "frame": closest["nearest_frame"],
        },
        "cross_scene_near_duplicates": cross,
        "frames": rows,
    }
    write_json(args.output, document)
    print(json.dumps({k: document[k] for k in (
        "cohort_frames", "benchmark_frames", "exact_matches", "near_duplicates",
        "minimum_distance_bits", "cross_scene_near_duplicates")}, indent=2))


if __name__ == "__main__":
    main()
