"""Build the frozen cohort-video-v1 training pool from its committed review record.

The review record (``review.json``) is the only source of truth: it names every admitted source,
scene, sampled frame, decoded-pixel SHA-256 and box. This module re-decodes those frames from the
source media, verifies the hashes, paints the recorded publisher overlays with T-018's mirrored-band
rule, writes a training-only prepared dataset and refuses to finish unless the result reproduces the
committed cohort manifest exactly.
"""

import argparse
import json
import hashlib
import tempfile
from pathlib import Path

import av
import cv2

from octopus.datasets.acquire import image_perceptual_hash
from octopus.io import fingerprint, read_json, write_json

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
REVIEW = PACK / "review.json"
COHORT = PACK / "verification" / "cohort.json"
DEFAULT_MEDIA = PROJECT / "artifacts" / "scratch" / "media"
COHORT_VERSION = "cohort-video-v1"
NEAR_DUPLICATE_BITS = 5


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def source_media(record: dict, media_dir: Path) -> dict[str, Path]:
    paths = {}
    for source in record["sources"]:
        if source.get("media_sha256") is None:
            continue
        path = media_dir / source["media_filename"]
        if not path.is_file():
            raise ValueError(f"missing media for {source['source_id']}: {path}")
        if file_sha256(path) != source["media_sha256"]:
            raise ValueError(f"{source['source_id']}: media SHA-256 differs from the review")
        paths[source["source_id"]] = path
    return paths


def paint_overlays(image, overlays: list[dict]) -> None:
    """Mirror the recorded background band into each overlay rectangle (T-018's rule)."""
    for overlay in overlays:
        x1, y1, x2, y2 = overlay["rect_xyxy"]
        height = y2 - y1
        if overlay["fill_from"] == "above":
            donor = [x1, y1 - height, x2, y1]
        elif overlay["fill_from"] == "below":
            donor = [x1, y2, x2, y2 + height]
        else:
            raise ValueError(f"unknown overlay fill direction {overlay['fill_from']}")
        if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
            raise ValueError(f"overlay rectangle outside the frame: {overlay}")
        if not (
            0 <= donor[0] < donor[2] <= image.shape[1]
            and 0 <= donor[1] < donor[3] <= image.shape[0]
        ):
            raise ValueError(f"overlay donor band outside the frame: {overlay}")
        image[y1:y2, x1:x2] = image[donor[1]:donor[3], donor[0]:donor[2]][::-1]


def intersects(left, right) -> bool:
    return not (
        left[2] <= right[0] or right[2] <= left[0] or left[3] <= right[1] or right[3] <= left[1]
    )


def decode_scene(path: Path, start_s: float, target_timestamps: list[float]) -> dict:
    """Decode the first frame at or after each target, matching the review extraction rule."""
    targets = sorted(target_timestamps)
    rows = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(start_s / float(stream.time_base)), stream=stream)
        index = 0
        for frame in container.decode(stream):
            timestamp = float(frame.pts * frame.time_base)
            if timestamp < start_s - 1e-6:
                continue
            if index >= len(targets):
                break
            if timestamp + 1e-3 >= targets[index]:
                image = frame.to_ndarray(format="bgr24")
                rows[targets[index]] = (timestamp, image, sha256_bytes(image.tobytes()))
                index += 1
    if index < len(targets):
        raise ValueError(f"could not decode all targets in {path.name} from {start_s}")
    return rows


def overlays_for(record: dict, source_id: str) -> list[dict]:
    if source_id.startswith("natgeo"):
        return [record["overlays"]["natgeo"]]
    if source_id == "mbari-garden":
        return [record["overlays"]["mbari"]]
    return []


def build(record: dict, media_dir: Path, output: Path) -> dict:
    media = source_media(record, media_dir)
    scenes = {
        (row["source_id"], row["scene_index"]): row
        for row in record["scenes"]
        if row["status"] == "admitted"
    }
    judgments: dict[tuple[str, int], list[dict]] = {}
    for row in record["judgments"]:
        judgments.setdefault((row["source_id"], row["scene_index"]), []).append(row)
    for rows in judgments.values():
        rows.sort(key=lambda row: row["sample_index"])

    output.mkdir(parents=True, exist_ok=True)
    samples = []
    excluded = []
    for (source_id, scene_index), rows in sorted(judgments.items()):
        scene = scenes[(source_id, scene_index)]
        targets = [row["timestamp_s"] for row in rows]
        decoded = decode_scene(media[source_id], scene["start_s"], targets)
        overlays = overlays_for(record, source_id)
        for row in rows:
            timestamp, image, digest = decoded[row["timestamp_s"]]
            if digest != row["decoded_sha256"]:
                raise ValueError(f"{source_id} scene {scene_index}: decoded hash differs")
            if image.shape[:2] != (row["height"], row["width"]):
                raise ValueError(f"{source_id} scene {scene_index}: frame dimensions differ")
            for overlay in overlays:
                for box in row["boxes_xyxy"]:
                    if intersects(box, overlay["rect_xyxy"]):
                        excluded.append({"source_id": source_id, "scene_index": scene_index,
                                         "sample_index": row["sample_index"],
                                         "reason": "label box intersects the painted overlay"})
                        raise ValueError(
                            f"{source_id} scene {scene_index} sample {row['sample_index']}: "
                            "label box intersects the painted overlay"
                        )
            paint_overlays(image, overlays)
            stem = f"{source_id}-s{scene_index:03d}-{row['sample_index']:02d}"
            image_path = output / "images" / "train" / f"{stem}.jpg"
            label_path = output / "labels" / "train" / f"{stem}.txt"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise ValueError(f"failed to write {image_path}")
            height, width = image.shape[:2]
            label_path.write_text(
                "".join(
                    "0 " + " ".join(
                        f"{n:.9g}"
                        for n in (
                            (x1 + x2) / (2 * width),
                            (y1 + y2) / (2 * height),
                            (x2 - x1) / width,
                            (y2 - y1) / height,
                        )
                    ) + "\n"
                    for x1, y1, x2, y2 in row["boxes_xyxy"]
                )
            )
            samples.append({
                "source_id": source_id,
                "scene_index": scene_index,
                "sample_index": row["sample_index"],
                "timestamp_s": timestamp,
                "image": image_path.relative_to(output).as_posix(),
                "label": label_path.relative_to(output).as_posix(),
                "sha256_reviewed": digest,
                "sha256_painted": file_sha256(image_path),
                "perceptual_hash": f"{image_perceptual_hash(image):016x}",
                "boxes_xyxy": row["boxes_xyxy"],
                "overlays": overlays,
            })

    if not samples:
        raise ValueError("no admitted frames in the review record")
    sources = sorted({s["source_id"] for s in samples})
    scene_keys = sorted({(s["source_id"], s["scene_index"]) for s in samples})
    if len(samples) < 300 or len(scene_keys) < 20 or len(sources) < 3:
        raise ValueError(
            f"floor not met: {len(samples)} frames, {len(scene_keys)} scenes, {len(sources)} sources"
        )
    train_list = "".join(f"./{s['image']}\n" for s in samples)
    (output / "train.txt").write_text(train_list)
    (output / "val.txt").write_text("")
    (output / "test.txt").write_text("")
    (output / "dataset.yaml").write_text(
        "train: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: octopus\nnc: 1\n"
    )
    write_json(output / "detection.json", {
        "schema_version": 1,
        "samples": [
            {k: s[k] for k in ("source_id", "scene_index", "sample_index", "timestamp_s",
                                "image", "boxes_xyxy", "sha256_painted")}
            for s in samples
        ],
    })
    prepared = {
        "schema_version": 1,
        "cohort_version": COHORT_VERSION,
        "split": "train",
        "samples": samples,
        "counts": {
            "frames": len(samples),
            "scenes": len(scene_keys),
            "sources": len(sources),
            "boxes": sum(len(s["boxes_xyxy"]) for s in samples),
        },
        "per_scene": [
            {
                "source_id": source_id,
                "scene_index": scene_index,
                "frames": sum(
                    1 for s in samples
                    if (s["source_id"], s["scene_index"]) == (source_id, scene_index)
                ),
                "boxes": sum(
                    len(s["boxes_xyxy"]) for s in samples
                    if (s["source_id"], s["scene_index"]) == (source_id, scene_index)
                ),
            }
            for source_id, scene_index in scene_keys
        ],
        "sources": sources,
        "excluded": excluded,
    }
    prepared["fingerprint"] = fingerprint(prepared)
    prepared["dataset_fingerprint"] = fingerprint(
        [{"image": s["sha256_painted"], "label": s["boxes_xyxy"]} for s in samples]
    )
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, default=DEFAULT_MEDIA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rehearse", action="store_true")
    args = parser.parse_args()
    record = read_json(REVIEW)
    with tempfile.TemporaryDirectory(dir=args.output.parent if args.output.parent.exists() else None) as temp:
        built = build(record, args.media, Path(temp) / "cohort")
        manifest = {
            k: built[k]
            for k in ("schema_version", "cohort_version", "split", "counts", "per_scene",
                      "sources", "excluded", "fingerprint", "dataset_fingerprint")
        }
        manifest["notes"] = record["notes"]
        if COHORT.exists() and not args.rehearse:
            if manifest != read_json(COHORT):
                raise ValueError("rebuilt cohort differs from the committed manifest")
        if not args.rehearse:
            write_json(COHORT, manifest)
        if args.output.exists():
            raise ValueError(f"output already exists: {args.output}")
        Path(temp, "cohort").rename(args.output)
        print(json.dumps(manifest["counts"], sort_keys=True))
        print("fingerprint", manifest["fingerprint"])


if __name__ == "__main__":
    main()
