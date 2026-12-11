"""Fine-tune and score field-v1 detector candidates using its development split."""

from __future__ import annotations

import argparse
import platform
import random
import resource
import sys
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import yaml

from octopus.config import DEFAULT_INPUT_SIZES, DetectorConfig, load_config
from octopus.datasets.manifest import Annotation, load_manifest, read_labels, reviewed
from octopus.datasets.split import prepared_path
from octopus.detection.yolo import YoloDetector
from octopus.evaluation.detection import detection_metrics, evaluate_visible
from octopus.io import atomic_text, checksum, dataset_path, fingerprint, read_json, write_json
from octopus.types import Box, Detection, VideoFrame, area, clip_box
from octopus.video.decode import Decoder

REVIEW = Path(__file__).resolve().parent
RF_PRETRAINED_SHA256 = "d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d"
# The tables this adapter writes are scored at the resolution DetectorConfig resolves for RF-DETR,
# so the CLI and these reports cannot drift apart without this line changing.
RF_INPUT_SIZE = DEFAULT_INPUT_SIZES["rfdetr-nano"]
CPU_THREADS = 4
SCORE_FLOOR = 0.01
CONFIDENCE_LEVELS = (0.50, 0.10)
SMALL_MAX_AREA_FRACTION = 0.01
WARMUP_FRAMES = 12
RF_TRAINING = {
    "device": "cpu",
    "epochs": 30,
    "batch_size": 4,
    "nbs": 4,
    "patience": 10,
    "eval_interval": 1,
    "imgsz": RF_INPUT_SIZE,
    "lr": 1e-4,
    "seed": 42,
    "workers": 0,
    "amp": False,
    "multi_scale": False,
    "freeze": "backbone.encoder",
    "save_plots": False,
}


def frozen_field(dataset: Path) -> tuple[dict, Path]:
    benchmark = read_json(REVIEW / "verification/benchmark.json")
    for name in ("benchmark", "split"):
        if read_json(dataset / f"manifests/{name}.json") != read_json(
            REVIEW / f"verification/{name}.json"
        ):
            raise ValueError(f"expected the committed field-v1 {name} manifest")
    prepared = prepared_path(dataset)
    if prepared.name != benchmark["prepared_fingerprint"]:
        raise ValueError("expected the frozen labels and prepared field-v1 export")
    return benchmark, prepared


def fit_rf(
    prepared: Path,
    checkpoint: Path,
    output: Path,
    epochs: int | None = None,
    batch: int | None = None,
    seed: int | None = None,
) -> dict:
    import torch
    from libreyolo import LibreRFDETR

    if checksum(checkpoint) != RF_PRETRAINED_SHA256:
        raise ValueError("expected the publisher's verified RF-DETR Nano checkpoint")
    torch.set_num_threads(CPU_THREADS)

    # Keep the evaluation asset list outside the alternative trainer's data descriptor.
    output.mkdir(parents=True, exist_ok=True)
    data = output / "dataset.yaml"
    atomic_text(
        data,
        yaml.safe_dump(
            {
                "path": str(prepared.resolve()),
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": {0: "octopus"},
            }
        ),
    )
    # LibreYOLO 1.6 seeds workers and distributed ranks, but not this CPU process, and it
    # applies the requested seed only under torchrun; the process RNG state below is what
    # every minibatch shuffle and augmentation draw reads. A caller may pass a different
    # seed to fit an arm under another process RNG stream; the trainer still records it.
    process_seed = int(RF_TRAINING["seed"] if seed is None else seed)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    model = LibreRFDETR(str(checkpoint.resolve()), size="n", device="cpu")
    started = time.monotonic()
    run = output / "training"
    schedule = dict(RF_TRAINING)
    schedule["seed"] = process_seed
    if epochs is not None:
        # A shorter budget must not stop early: the matched-update ablations need every epoch.
        schedule.update(epochs=epochs, patience=epochs)
    if batch is not None:
        schedule["batch_size"] = batch
    result = model.train(data=str(data.resolve()), output_dir=str(run.resolve()), **schedule)
    best = run / "weights/best.pt"
    last = run / "weights/last.pt"
    status = read_json(run / "status.json")
    if status["state"] != "completed":
        raise ValueError("RF-DETR training did not reach completion")
    return {
        "schema_version": 1,
        "model": "rf-detr-nano",
        "initial_checkpoint_sha256": RF_PRETRAINED_SHA256,
        "best_checkpoint_sha256": checksum(best),
        "last_checkpoint_sha256": checksum(last),
        "requested_training": schedule,
        "process_seed": process_seed,
        "torch_threads": CPU_THREADS,
        "elapsed_seconds": time.monotonic() - started,
        "completed_epochs": status["completed_epochs"],
        "best_epoch": result["best_epoch"],
        "best_coco_ap50": result["best_mAP50"],
        "best_coco_ap50_95": result["best_mAP50_95"],
    }


def train_rf(
    dataset: Path,
    checkpoint: Path,
    output: Path,
    epochs: int | None = None,
    batch: int | None = None,
    seed: int | None = None,
) -> None:
    benchmark, prepared = frozen_field(dataset)
    result = fit_rf(prepared, checkpoint, output, epochs, batch, seed)
    _, assets = load_manifest(dataset)
    write_json(
        output / "selection.json",
        {
            **result,
            "benchmark_fingerprint": benchmark["fingerprint"],
            "split_fingerprint": benchmark["split_fingerprint"],
            "prepared_fingerprint": prepared.name,
            "train_assets": [a.asset_id for a in assets if a.split == "train"],
        },
    )


class RFDETRDetector:
    def __init__(self, checkpoint: Path, confidence: float = SCORE_FLOOR):
        from libreyolo import LibreRFDETR

        self.confidence = confidence
        self.model = LibreRFDETR(str(checkpoint.resolve(strict=True)), size="n", device="cpu")
        if self.model.nb_classes != 1 or self.model.names != {0: "octopus"}:
            raise ValueError("expected a one-class RF-DETR Nano checkpoint trained for octopus")

    def detect(self, frame: VideoFrame) -> list[Detection]:
        height, width = frame.image.shape[:2]
        result = self.model(
            frame.image, conf=self.confidence, imgsz=RF_INPUT_SIZE, color_format="bgr"
        )
        detections = []
        for raw, confidence, class_id in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
            strict=True,
        ):
            box = clip_box(cast(Box, tuple(raw)), width, height)
            if class_id == 0 and box is not None:
                detections.append(
                    Detection(detection_id=len(detections), confidence=confidence, bbox_xyxy=box)
                )
        return detections


def quality(rows: list[dict], predictions: list[list[Detection]]) -> dict:
    ap = detection_metrics(rows, predictions)
    ordered = sorted(
        (
            (i, detection)
            for i, items in enumerate(predictions)
            for detection in sorted(items, key=lambda d: -d.confidence)[:100]
        ),
        key=lambda item: -item[1].confidence,
    )
    small = {
        (i, j)
        for i, row in enumerate(rows)
        for j, box in enumerate(row["boxes"])
        if area(box) / row["image_area"] <= SMALL_MAX_AREA_FRACTION
    }
    camouflage = {
        (i, j) for i, row in enumerate(rows) if row["camouflage"] for j in range(len(row["boxes"]))
    }
    operating_points = []
    for confidence in CONFIDENCE_LEVELS:
        matched = evaluate_visible(rows, ordered, confidence, 0.50)
        visible = [i for i, d in ordered if d.confidence >= confidence]
        on_negatives = [i for i in visible if not rows[i]["boxes"]]
        tp = len(matched)
        small_matches = len(small & matched)
        camouflage_matches = len(camouflage & matched)
        operating_points.append(
            {
                "confidence": confidence,
                "precision": tp / len(visible) if visible else None,
                "recall": tp / ap["ground_truth_boxes"] if ap["ground_truth_boxes"] else None,
                "true_positives": tp,
                "false_positives": len(visible) - tp,
                "false_negatives": ap["ground_truth_boxes"] - tp,
                "negative_frames_with_false_positives": len(set(on_negatives)),
                "false_positives_on_negative_frames": len(on_negatives),
                "matched_small_boxes": small_matches,
                "matched_camouflage_boxes": camouflage_matches,
                "small_box_recall": small_matches / len(small) if small else None,
                "camouflage_recall": camouflage_matches / len(camouflage) if camouflage else None,
            }
        )
    return {
        "ap50": ap["map50"],
        "ap50_95": ap["map50_95"],
        "reviewed_frames": len(rows),
        "negative_frames": ap["negative_frames"],
        "reference_boxes": ap["ground_truth_boxes"],
        "reference_small_boxes": len(small),
        "reference_camouflage_boxes": len(camouflage),
        "operating_points_iou50": operating_points,
    }


def score(dataset: Path, family: str, checkpoint: Path, output: Path) -> None:
    import torch

    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    benchmark, prepared = frozen_field(dataset)
    config = load_config(
        DetectorConfig, Path("configs/detector.yaml"), {"device": "cpu", "confidence": SCORE_FLOOR}
    )
    if family == "yolox-nano":
        detector = YoloDetector(checkpoint, config)
        input_size = config.input_size
    else:
        detector = RFDETRDetector(checkpoint)
        input_size = RF_INPUT_SIZE
    if any(
        p.dtype != torch.float32 for p in detector.model.model.parameters() if p.is_floating_point()
    ):
        raise ValueError("latency comparison requires float32 model parameters")

    _, assets = load_manifest(dataset)
    entries = {entry["asset_id"]: entry for entry in benchmark["clips"] if entry["split"] == "val"}
    rows = []
    predictions: list[list[Detection]] = []
    observations: dict[str, list[dict]] = {}
    decode_ms, inference_ms, combined_ms = [], [], []
    decoded = 0
    for asset in (a for a in assets if a.split == "val"):
        entry = entries[asset.asset_id]
        media = dataset_path(dataset, asset.relative_path)
        if checksum(media) != entry["media_sha256"]:
            raise ValueError(f"unverified development footage for {asset.asset_id}")
        labels = read_labels(dataset, asset)
        annotations: dict[int, list[Annotation]] = defaultdict(list)
        for annotation in labels.annotations:
            annotations[annotation.frame_index].append(annotation)
        review = read_json(REVIEW / "reviews" / (entry["id"] + ".json"))
        camouflaged = review["challenges"].get("camouflage", [])
        clip_predictions = observations.setdefault(asset.asset_id, [])
        start = time.perf_counter()
        for frame in Decoder(media):
            before_inference = time.perf_counter()
            detected = detector.detect(frame)
            end = time.perf_counter()
            if decoded >= WARMUP_FRAMES:
                decode_ms.append((before_inference - start) * 1000)
                inference_ms.append((end - before_inference) * 1000)
                combined_ms.append((end - start) * 1000)
            decoded += 1
            if reviewed(labels, frame.index):
                truth = annotations[frame.index]
                if any(a.identity_ambiguous for a in truth):
                    raise ValueError("comparison expects unambiguous development detections")
                source_index = frame.index + entry["source_frames"][0]
                rows.append(
                    {
                        "asset_id": asset.asset_id,
                        "frame_index": frame.index,
                        "image_area": asset.width * asset.height,
                        "camouflage": any(
                            first <= source_index <= last for first, last in camouflaged
                        ),
                        "boxes": [annotation.bbox_xyxy for annotation in truth],
                    }
                )
                predictions.append(detected)
                clip_predictions.append(
                    {
                        "frame_index": frame.index,
                        "detections": [d.model_dump(mode="json") for d in detected],
                    }
                )
            start = time.perf_counter()
    counts = benchmark["partitions"]["val"]["counts"]
    reviewed_frames = counts["positive_frames"] + counts["negative_frames"]
    if (
        set(observations) != set(entries)
        or decoded != counts["frames"]
        or len(rows) != reviewed_frames
        or not combined_ms
    ):
        raise ValueError("development coverage differs from the frozen benchmark")

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(output / "observations.json", observations)
    write_json(
        output / "scores.json",
        {
            "schema_version": 1,
            "model": family,
            "checkpoint_sha256": checksum(checkpoint),
            "benchmark_fingerprint": benchmark["fingerprint"],
            "split_fingerprint": benchmark["split_fingerprint"],
            "prepared_fingerprint": prepared.name,
            "reviewed_rows_fingerprint": fingerprint(rows),
            "observations_sha256": checksum(output / "observations.json"),
            "inference": {
                "input_size": input_size,
                "confidence_floor": SCORE_FLOOR,
                "yolox_nms_iou": config.nms_iou if family == "yolox-nano" else None,
            },
            "benchmark": {
                "device": "cpu",
                "hardware": platform.platform(),
                "precision": "float32",
                "batch_size": 1,
                "torch_threads": torch.get_num_threads(),
                "opencv_threads": cv2.getNumThreads(),
                "warmup_frames": WARMUP_FRAMES,
                "decoded_frames": decoded,
                "timed_frames": len(combined_ms),
                "peak_rss_bytes": peak_rss if sys.platform == "darwin" else peak_rss * 1024,
                "latency_ms": {
                    name: {f"p{q}": float(np.percentile(samples, q)) for q in (50, 95)}
                    for name, samples in (
                        ("decode", decode_ms),
                        ("inference", inference_ms),
                        ("combined", combined_ms),
                    )
                },
                "dependency_versions": {
                    name: version(name)
                    for name in ("av", "libreyolo", "opencv-python", "torch", "transformers")
                },
            },
            "small_max_area_fraction": SMALL_MAX_AREA_FRACTION,
            "quality": quality(rows, predictions),
            "per_clip": {
                clip: quality(
                    [row for row in rows if row["asset_id"] == clip],
                    [
                        items
                        for row, items in zip(rows, predictions, strict=True)
                        if row["asset_id"] == clip
                    ],
                )
                for clip in observations
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train-rf")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--dataset", type=Path, required=True)
    evaluate.add_argument("--family", choices=("yolox-nano", "rf-detr-nano"), required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train-rf":
        train_rf(args.dataset, args.checkpoint, args.output)
    else:
        score(args.dataset, args.family, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
