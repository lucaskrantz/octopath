from collections import defaultdict
from pathlib import Path
from typing import cast

import cv2
import yaml
from defusedxml.ElementTree import parse

from octopus.datasets.manifest import (
    Annotation,
    Asset,
    Labels,
    labels_path,
    load_manifest,
    read_labels,
    reviewed,
    save_rows,
)
from octopus.io import atomic_text, dataset_path, read_json, write_json
from octopus.types import Box, clip_box
from octopus.video.decode import Decoder


def import_labels(incoming: Path, root: Path) -> int:
    _, assets = load_manifest(root)
    paths = (
        sorted([*incoming.glob("*.json"), *incoming.glob("*.xml")])
        if incoming.is_dir()
        else [incoming]
    )
    by_id = {a.asset_id: a for a in assets}
    staged = {}
    for path in paths:
        if path.name.endswith(".review.json"):
            continue
        if path.stem not in by_id:
            raise ValueError(f"annotation filename must match acquired asset ID: {path.name}")
        if path.stem in staged:
            raise ValueError(f"multiple label exports for {path.stem}")
        a = by_id[path.stem]
        if path.suffix not in {".xml", ".json"}:
            raise ValueError("expected canonical JSON or CVAT for video XML")
        label = (
            import_cvat(path, root, a)
            if path.suffix == ".xml"
            else Labels.model_validate(read_json(path))
        )
        if label.asset_id != a.asset_id:
            raise ValueError(f"annotation asset_id does not match {path.stem}")
        is_reviewed = bool(label.exhaustive and label.reviewed_by and label.reviewed_ranges)
        stage = "reviewed" if is_reviewed else "draft"
        if a.annotation_status == "reviewed" and not is_reviewed:
            raise ValueError(f"refusing to replace reviewed annotations with draft: {a.asset_id}")
        staged[a.asset_id] = label
        a.annotation_status = stage
    if not staged:
        raise ValueError("no annotation imports found")
    for asset_id, label in staged.items():
        write_json(labels_path(root, asset_id), label.model_dump(mode="json"))
    save_rows(root, "media", assets)
    return len(staged)


def import_cvat(path: Path, root: Path, asset: Asset) -> Labels:
    if asset.media_type != "video":
        raise ValueError("CVAT XML importer expects CVAT for video; use canonical JSON for stills")
    xml = parse(path).getroot()
    if xml is None:
        raise ValueError(f"empty CVAT export: {path}")
    tracks = xml.findall("track")
    if xml.find("image") is not None:
        raise ValueError("expected CVAT for video (track mode)")
    class_schema = {
        node.text.strip().lower()
        for node in xml.findall("./meta/task/labels/label/name")
        if node.text
    }
    if class_schema and "octopus" not in class_schema:
        raise ValueError("CVAT task label schema has no octopus class")
    decoder = Decoder(dataset_path(root, asset.relative_path))
    timestamps = {f.index: f.timestamp for f in decoder}
    labels = []
    for track in tracks:
        if track.get("label", "").strip().lower() != "octopus":
            raise ValueError(
                f"unexpected CVAT class {track.get('label')!r}; import only reviewed octopus boxes"
            )
        for box in track.findall("box"):
            if box.get("outside") == "1":
                continue
            if any(box.get(field) is None for field in ("frame", "xtl", "ytl", "xbr", "ybr")):
                raise ValueError(f"incomplete CVAT box for {asset.asset_id}")
            index = int(box.attrib["frame"])
            if index not in timestamps:
                raise ValueError(f"CVAT frame {index} has no decoded PTS")
            values = tuple(float(box.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr"))
            attributes = {a.attrib["name"]: a.text or "" for a in box.findall("attribute")}
            labels.append(
                Annotation(
                    video_id=asset.video_id,
                    frame_index=index,
                    timestamp_s=timestamps[index],
                    track_id=int(track.attrib["id"]),
                    bbox_xyxy=cast(Box, values),
                    occluded=box.get("occluded") == "1",
                    visibility=float(attributes.get("visibility", "1")),
                    truncated=attributes.get("truncated", "").lower() in {"true", "1"},
                    identity_ambiguous=attributes.get("identity_ambiguous", "").lower()
                    in {"true", "1"},
                )
            )
    review_path = path.with_suffix(".review.json")
    review = read_json(review_path) if review_path.exists() else {}
    forbidden = set(review) - {
        "reviewed_by",
        "exhaustive",
        "reviewed_ranges",
        "motion",
        "challenges",
    }
    if forbidden:
        raise ValueError(f"unexpected CVAT review fields: {sorted(forbidden)}")
    return Labels(
        asset_id=asset.asset_id,
        annotations=sorted(labels, key=lambda a: (a.frame_index, a.track_id)),
        **review,
    )


def yolo_label(box: Box, width: int, height: int) -> str:
    if clip_box(box, width, height) != box:
        raise ValueError("invalid or out-of-bounds box")
    x1, y1, x2, y2 = box
    return "0 " + " ".join(
        f"{n:.9g}"
        for n in (
            (x1 + x2) / (2 * width),
            (y1 + y2) / (2 * height),
            (x2 - x1) / width,
            (y2 - y1) / height,
        )
    )


def export(root: Path, output: Path, assets: list[Asset], sample_rate: float) -> None:
    detection, sequences = [], []
    yolo_paths: dict[str, list[str]] = defaultdict(list)
    exported_hashes = set()
    for asset in assets:
        if asset.annotation_status != "reviewed" or asset.split not in {"train", "val", "test"}:
            continue
        if asset.sha256 in exported_hashes:
            continue
        exported_hashes.add(asset.sha256)
        labels = read_labels(root, asset)
        annotated: dict[int, list[Annotation]] = defaultdict(list)
        for label in labels.annotations:
            annotated[label.frame_index].append(label)
        source = dataset_path(root, asset.relative_path)
        if asset.media_type == "image":
            frames = [(0, 0.0, cv2.imread(str(source)))]
        else:
            frames = ((f.index, f.timestamp, f.image) for f in Decoder(source))
            sequences.append(
                {
                    "asset_id": asset.asset_id,
                    "video_id": asset.video_id,
                    "split": asset.split,
                    "group": asset.recording_group_id,
                    "labels": labels_path(root, asset.asset_id).relative_to(root).as_posix(),
                }
            )
            mot_rows = []
            for label in labels.annotations:
                if label.identity_ambiguous:
                    continue
                x1, y1, x2, y2 = label.bbox_xyxy
                mot_rows.append(
                    f"{label.frame_index + 1},{label.track_id + 1},{x1},{y1},{x2 - x1},{y2 - y1},1,1,{label.visibility}\n"
                )
            atomic_text(output / "mot" / asset.asset_id / "gt.txt", "".join(mot_rows))
            atomic_text(
                output / "mot" / asset.asset_id / "timestamps.csv",
                "frame_index,timestamp_s\n"
                + "".join(f"{f.index},{f.timestamp:.12g}\n" for f in Decoder(source)),
            )
        next_timestamp = float("-inf")
        for index, timestamp, image in frames:
            if not reviewed(labels, index) or timestamp < next_timestamp - 1e-8:
                continue
            next_timestamp = timestamp + 1 / sample_rate
            stem = f"{asset.asset_id}-{index:08d}"
            relative = f"images/{asset.split}/{stem}.jpg"
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if image is None or not cv2.imwrite(str(target), image):
                raise ValueError(f"failed to encode detection frame: {asset.asset_id}/{index}")
            boxes = [a.bbox_xyxy for a in annotated[index]]
            atomic_text(
                output / f"labels/{asset.split}/{stem}.txt",
                "".join(yolo_label(box, asset.width, asset.height) + "\n" for box in boxes),
            )
            yolo_paths[asset.split].append(relative)
            detection.append(
                {
                    "asset_id": asset.asset_id,
                    "source_id": asset.source_id,
                    "recording_group_id": asset.recording_group_id,
                    "split": asset.split,
                    "frame_index": index,
                    "timestamp_s": timestamp,
                    "path": relative,
                    "boxes": boxes,
                    "challenges": labels.challenges,
                    "occluded": any(a.occluded for a in annotated[index]),
                    "truncated": any(a.truncated for a in annotated[index]),
                }
            )
    write_json(output / "detection.json", {"schema_version": 1, "samples": detection})
    write_json(output / "sequences.json", {"schema_version": 1, "sequences": sequences})
    for split in ("train", "val", "test"):
        # Dataset loader reads paths relative to the list file.
        atomic_text(output / f"{split}.txt", "".join(f"./{p}\n" for p in yolo_paths[split]))
    atomic_text(
        output / "dataset.yaml",
        yaml.safe_dump(
            {
                "train": "train.txt",
                "val": "val.txt",
                "test": "test.txt",
                "names": {0: "octopus"},
                "nc": 1,
            }
        ),
    )
