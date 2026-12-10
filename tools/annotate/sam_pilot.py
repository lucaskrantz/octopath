"""Prepare and run the offline T-011 SAM 2.1 draft comparison."""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from pilot import load_agent

from octopus.config import DetectorConfig
from octopus.datasets.manifest import load_manifest, read_labels, reviewed
from octopus.detection.yolo import YoloDetector
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json
from octopus.video.decode import Decoder

PACK = Path(__file__).resolve().parent
FIELD = PACK / "field-v1"
SAM_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
SAM_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
DETECTOR_CONFIDENCE = 0.50
DETECTOR_PROMPTS_PER_CLIP = 5
FIELD_ANCHORS = {
    "reef-exit": [96, 160, 216],
    "observatory-kelp": [82, 90, 100],
    "red-sea-camouflage": [2073, 2091],
    "mimic-reappearance": [342, 378],
}
ROUTES = ("anchors", "specialist")


def verified(path, digest):
    if checksum(path) != digest:
        raise ValueError(f"{path}: SHA-256 differs from the frozen input")
    return path


def save_frame(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"could not write {path}")


def frame_path(output, clip_id, index):
    return output / "frames" / clip_id / f"{index:06d}.jpg"


def prepare_pilot(source, output):
    frozen_path = PACK / "evidence/frames.json"
    frozen = read_json(frozen_path)
    agent_path = PACK / "evidence/agent-boxes.json"
    _, judgments = load_agent(agent_path, frozen)
    _, assets = load_manifest(source)
    assets = {asset.asset_id: asset for asset in assets}
    grouped = defaultdict(dict)
    for row in frozen["frames"]:
        grouped[row["asset_id"]][row["frame_index"]] = row

    for clip_id, rows in grouped.items():
        started = time.perf_counter()
        asset = assets[clip_id]
        media = verified(dataset_path(source, asset.relative_path), asset.sha256)
        anchors, frames = {}, []
        paths = {
            index: dataset_path(source, str(Path(row["path"]).relative_to("data")))
            for index, row in rows.items()
        }
        missing = {index for index, path in paths.items() if not path.is_file()}
        if missing:
            for frame in Decoder(media):
                if frame.index in missing:
                    if abs(frame.timestamp - rows[frame.index]["timestamp_s"]) > 1e-6:
                        raise ValueError(f"{clip_id}:{frame.index} changed timestamp")
                    save_frame(frame_path(output, clip_id, frame.index), frame.image)
                    missing.remove(frame.index)
                    if not missing:
                        break
        for index, row in rows.items():
            target = frame_path(output, clip_id, index)
            if paths[index].is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(verified(paths[index], row["sha256"]), target)
            else:
                verified(target, row["sha256"])
            entry = judgments.get(f"{clip_id}:{index}")
            reference = None
            if entry:
                box = entry["boxes"][0]["bbox_xyxy"] if entry["boxes"] else None
                reference = {"status": entry["review"], "box": box}
                if index == row["window_start"]:
                    anchors[index] = reference
            frames.append(
                {
                    "index": index,
                    "timestamp_s": row["timestamp_s"],
                    "frozen": True,
                    "reference": reference,
                }
            )
        if missing or len(anchors) != frozen["windows"]:
            raise ValueError(f"{clip_id}: incomplete frozen windows")
        yield {
            "id": clip_id,
            "cohort": "pilot",
            "media_sha256": asset.sha256,
            "dimensions": [asset.width, asset.height],
            "frames": frames,
            "anchors": anchors,
            "reference_sha256": checksum(agent_path),
            "frozen_frames_sha256": checksum(frozen_path),
            "prepare_seconds": time.perf_counter() - started,
        }


def primary_anchor(primary, index, width, height):
    for track in primary["tracks"]:
        for segment in track["segments"]:
            for key, x1, y1, x2, y2 in segment:
                if key == index:
                    return {
                        "status": "visible",
                        "box": [
                            x1 * width / 1000,
                            y1 * height / 1000,
                            x2 * width / 1000,
                            y2 * height / 1000,
                        ],
                    }
    if any(first <= index <= last for first, last in primary["negative"]):
        return {"status": "no_visible_octopus", "box": None}
    raise ValueError(f"field anchor has no verified judgment at source frame {index}")


def prepare_field(dataset, output):
    benchmark = read_json(FIELD / "verification/benchmark.json")
    for name in ("benchmark", "split"):
        if read_json(dataset / f"manifests/{name}.json") != read_json(
            FIELD / f"verification/{name}.json"
        ):
            raise ValueError(f"expected frozen field-v1 {name}")
    _, assets = load_manifest(dataset)
    assets = {asset.asset_id: asset for asset in assets}
    for clip in benchmark["clips"]:
        if clip["split"] != "val":
            continue
        started = time.perf_counter()
        clip_id = clip["id"]
        asset = assets[clip["asset_id"]]
        if asset.split != "val":
            raise ValueError(f"{clip_id}: expected development asset")
        media = verified(dataset_path(dataset, asset.relative_path), clip["media_sha256"])
        primary = read_json(
            verified(FIELD / f"primary/{clip_id}.json", clip["first_review_sha256"])
        )
        adjudication = read_json(
            verified(FIELD / f"reviews/{clip_id}.json", clip["adjudication_sha256"])
        )
        labels = read_labels(dataset, asset)
        if fingerprint(labels.model_dump(mode="json")) != clip["labels_sha256"]:
            raise ValueError(f"{clip_id}: canonical labels differ from the frozen review")
        boxes = {entry.frame_index: entry.bbox_xyxy for entry in labels.annotations}
        if len(boxes) != len(labels.annotations):
            raise ValueError(f"{clip_id}: this benchmark expects one subject per frame")
        first, last = clip["source_frames"]
        anchors = {
            index - first: primary_anchor(primary, index, asset.width, asset.height)
            for index in FIELD_ANCHORS[clip_id]
        }
        frames = []
        for frame in Decoder(media):
            box = boxes.get(frame.index)
            status = (
                "visible"
                if box
                else ("no_visible_octopus" if reviewed(labels, frame.index) else "uncertain")
            )
            save_frame(frame_path(output, clip_id, frame.index), frame.image)
            frames.append(
                {
                    "index": frame.index,
                    "timestamp_s": frame.timestamp,
                    "frozen": True,
                    "reference": {"status": status, "box": box},
                }
            )
        if len(frames) != last - first + 1:
            raise ValueError(f"{clip_id}: incomplete field excerpt")
        recovery = [
            [lo - first, hi - first]
            for lo, hi in adjudication["challenges"].get("reappearance", [])
        ]
        yield {
            "id": clip_id,
            "cohort": "field",
            "media_sha256": clip["media_sha256"],
            "dimensions": [asset.width, asset.height],
            "frames": frames,
            "anchors": anchors,
            "reference_sha256": clip["labels_sha256"],
            "anchor_sha256": clip["first_review_sha256"],
            "source_first": first,
            "recovery": recovery,
            "prepare_seconds": time.perf_counter() - started,
        }


def prepare(source, field, output):
    if (output / "frames").exists():
        raise ValueError("use a fresh output directory to prepare images")
    cv2.setNumThreads(1)
    clips = [*prepare_pilot(source, output), *prepare_field(field, output)]
    frozen_field = read_json(FIELD / "verification/benchmark.json")
    write_json(
        output / "inputs.json",
        {
            "fingerprints": {
                "pilot": fingerprint(
                    [
                        (
                            clip["id"],
                            clip["media_sha256"],
                            clip["frozen_frames_sha256"],
                            clip["reference_sha256"],
                        )
                        for clip in clips
                        if clip["cohort"] == "pilot"
                    ]
                ),
                "field": frozen_field["fingerprint"],
                "field_split": frozen_field["split_fingerprint"],
            },
            "clips": clips,
        },
    )


def detector_prompts(detector, rows, anchors, directory):
    candidates = []
    for row in rows:
        index = row["index"]
        if index in anchors:
            continue
        detections = detector.detect_image(cv2.imread(str(directory / f"{index:06d}.jpg")))
        if detections:
            best = max(detections, key=lambda detection: detection.confidence)
            candidates.append((index, {"box": best.bbox_xyxy, "confidence": best.confidence}))
    picks = np.linspace(0, len(candidates) - 1, min(len(candidates), DETECTOR_PROMPTS_PER_CLIP))
    return dict(candidates[int(i)] for i in picks), len(candidates)


def mask_box(mask):
    """Use all visible components and flag substantial fragmentation for review."""
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    if not np.any(mask):
        return None, 0
    x, y, width, height = cv2.boundingRect(mask)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    substantial = int(np.count_nonzero(areas >= max(4, areas.sum() * 0.01)))
    return [x, y, x + width, y + height], substantial


def propagate(predictor, state, rows, anchors, detections):
    offsets = {row["index"]: offset for offset, row in enumerate(rows)}
    prompts, results = [], {}
    starts = list(anchors)
    if starts != sorted(starts) or starts[0] != rows[0]["index"]:
        raise ValueError("shared anchors must be ordered and start at the first frame")
    for anchor, next_anchor in pairwise([*starts, None]):
        predictor.reset_state(state)
        shared = anchors[anchor]
        prompts.append({"kind": "reviewed_anchor", "index": anchor, **shared})
        boxes = {anchor: shared["box"]} if shared["box"] else {}
        for index, detection in detections.items():
            if index > anchor and (next_anchor is None or index < next_anchor):
                boxes[index] = detection["box"]
                prompts.append({"kind": "specialist", "index": index, **detection})
        if not boxes:
            continue
        # Offline detector conditioning may use later detections in the same interval.
        # The next reviewed anchor is never added until its incoming prediction is stored.
        for index, box in boxes.items():
            predictor.add_new_points_or_box(state, frame_idx=offsets[index], obj_id=1, box=box)
        start = offsets[min(boxes)]
        end = offsets[next_anchor] if next_anchor is not None else len(rows) - 1
        for offset, _, masks in predictor.propagate_in_video(
            state, start_frame_idx=start, max_frame_num_to_track=end - start
        ):
            row = rows[offset]
            if not row["frozen"] or row["index"] == anchor:
                continue
            box, components = mask_box((masks[0, 0] > 0).cpu().numpy())
            results[row["index"]] = {
                "box": box,
                "components": components,
                "segment_anchor": anchor,
                "detector_prompt_on_frame": row["index"] in detections,
            }
    for prompt in prompts:
        prompt["timestamp_s"] = rows[offsets[prompt["index"]]]["timestamp_s"]
    for row in rows:
        index = row["index"]
        if row["frozen"] and index != starts[0]:
            results.setdefault(
                index,
                {
                    "box": None,
                    "components": 0,
                    "segment_anchor": None,
                    "detector_prompt_on_frame": False,
                },
            )
    return prompts, results


def descriptor(sam_checkpoint, detector_checkpoint):
    import sam2

    sam_root = Path(sam2.__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(sam_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SAM_REVISION or subprocess.check_output(
        ["git", "-C", str(sam_root), "status", "--porcelain", "--untracked-files=no"]
    ):
        raise ValueError("expected a clean SAM 2 checkout at the pinned revision")
    detector = read_json(PACK.parents[1] / "docs/detector-pilot.json")
    detector_sha = detector["checkpoints"]["best.pt"]
    verified(sam_checkpoint, SAM_SHA256)
    verified(detector_checkpoint, detector_sha)
    return {
        "sam": {"revision": revision, "config": SAM_CONFIG, "checkpoint_sha256": SAM_SHA256},
        "detector": {
            "model": "YOLOX-Nano",
            "revision": detector["source_commit"],
            "checkpoint_sha256": detector_sha,
            "confidence": DETECTOR_CONFIDENCE,
            "max_prompts_per_clip": DETECTOR_PROMPTS_PER_CLIP,
        },
        "dependencies": {
            name: version(name)
            for name in (
                "av",
                "opencv-python",
                "numpy",
                "torch",
                "torchvision",
                "libreyolo",
                "hydra-core",
                "iopath",
                "pillow",
            )
        },
        "hardware": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "processor": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if sys.platform == "darwin"
            else platform.processor(),
        },
    }


def run(output, sam_checkpoint, detector_checkpoint, device):
    wall_started = time.time()
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    metadata = descriptor(sam_checkpoint, detector_checkpoint)
    metadata["hardware"].update(sam_device=device, detector_device="cpu", torch_threads=4)
    index = read_json(output / "inputs.json")
    (output / "run.json").unlink(missing_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    started = time.perf_counter()
    predictor = build_sam2_video_predictor(
        SAM_CONFIG, str(sam_checkpoint), device=device, apply_postprocessing=False
    )
    sam_setup_seconds = time.perf_counter() - started
    started = time.perf_counter()
    detector = YoloDetector(
        detector_checkpoint, DetectorConfig(device="cpu", confidence=DETECTOR_CONFIDENCE)
    )
    detector_setup_seconds = time.perf_counter() - started
    for clip in index["clips"]:
        clip_id = clip["id"]
        rows = clip["frames"]
        anchors = {int(key): value for key, value in clip["anchors"].items()}
        directory = output / "frames" / clip_id
        for route in ROUTES:
            print(f"{clip_id} {route}", flush=True)
            started = time.perf_counter()
            detections, candidates = (
                detector_prompts(detector, rows, anchors, directory)
                if route == "specialist"
                else ({}, 0)
            )
            with torch.inference_mode():
                state = predictor.init_state(str(directory), offload_video_to_cpu=True)
                prompts, proposals = propagate(predictor, state, rows, anchors, detections)
            del state
            write_json(
                output / f"{clip_id}-{route}.json",
                {
                    "seconds": time.perf_counter() - started,
                    "detector_candidate_frames": candidates,
                    "prompts": prompts,
                    "proposals": proposals,
                },
            )
    write_json(
        output / "run.json",
        {
            **metadata,
            "timing_clock": time.get_clock_info("perf_counter").implementation,
            "combined_model_command_realtime_seconds": time.time() - wall_started,
            "setup_seconds": {"sam": sam_setup_seconds, "detector": detector_setup_seconds},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--source", type=Path, required=True)
    prepare_parser.add_argument("--field", type=Path, required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--sam-checkpoint", type=Path, required=True)
    run_parser.add_argument("--detector-checkpoint", type=Path, required=True)
    run_parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    for command in (prepare_parser, run_parser):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.field, args.output)
    else:
        run(args.output, args.sam_checkpoint, args.detector_checkpoint, args.device)


if __name__ == "__main__":
    main()
