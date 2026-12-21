"""Single-track sparse optical flow. Only emit review proposals, never dataset labels."""

import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from octopus.annotation.references import Selection, check_window
from octopus.annotation.review import Instance, Rect, check_rect
from octopus.harvest import SEGMENT_DEFAULTS
from octopus.io import checksum, fingerprint, read_json
from octopus.types import Image, iou
from octopus.video.decode import Decoder
from octopus.video.fades import FadeDetector, thumbnail

BACKEND = "sparse-lk-box-v2"


def gray(image: Image) -> Image:
    h, w = image.shape[:2]
    scale = min(1.0, 640 / w)
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


def advance(
    previous: Image, current: Image, box: Rect, size: tuple[int, int]
) -> tuple[Rect | None, str | None]:
    """Estimate translation and uniform scale from round-trip consistent corners."""
    if cv2.absdiff(previous, current).mean() / 255 >= SEGMENT_DEFAULTS["threshold"]:
        return None, "cut"
    w, h = size
    sy, sx = current.shape[0] / h, current.shape[1] / w
    scale = np.array([sx, sy])
    bounds = np.array(box).reshape(2, 2) * scale
    (x, y), (a, b) = np.rint(bounds).astype(int)
    mask = np.zeros_like(previous)
    mask[y:b, x:a] = 255
    points = cv2.goodFeaturesToTrack(previous, 120, 0.01, 4, mask=mask)
    if points is None or len(points) < 6:
        return None, "lost"
    next_points, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, np.empty_like(points))
    back, returned, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, next_points, np.empty_like(points)
    )
    good = np.logical_and(ok, returned).ravel().astype(bool) & (
        np.linalg.norm(back - points, axis=2).ravel() < 1.5
    )
    if good.sum() < 6:
        return None, "lost"
    if good.mean() < 0.5:
        return None, "occlusion"
    src, dst = points[good, 0], next_points[good, 0]
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3)
    if matrix is None or inliers.sum() < 6:
        return None, "lost"
    if inliers.mean() < 0.5:
        return None, "identity_conflict"
    center = matrix @ np.append(bounds.mean(axis=0), 1.0)
    radius = (bounds[1] - bounds[0]) * np.linalg.norm(matrix[:, 0]) / 2
    edges = np.clip(np.rint(np.array([center - radius, center + radius]) / scale), 0, size)
    left, top, right, bottom = map(int, edges.ravel())
    proposal = (left, top, right, bottom)
    if left >= right or top >= bottom:
        return None, "lost"
    if iou(box, proposal) < 0.35:
        return None, "jump"
    return proposal, None


def propagate(folder: Path, inputs: Path, selection: Selection) -> dict:
    seeds = read_json(inputs)
    clip = folder / "clip.nut"
    record = read_json(folder / "map.json")
    if (
        seeds["version"] != 1
        or checksum(folder / "map.json") != selection.map_sha256
        or seeds["map_sha256"] != selection.map_sha256
        or selection.source != record["source"]
        or checksum(clip) != record["asset_sha256"]
        or any(seeds[k] != record[k] for k in ("asset_id", "asset_sha256", "source"))
    ):
        raise ValueError("changed propagation inputs")
    check_window(record, selection)
    start, end = seeds["endpoints"]
    rows = record["frames"]
    for seed, number in zip((start, end), (selection.frames[0], selection.frames[-1]), strict=True):
        row = rows[number - rows[0]["source_frame"]]
        if (
            not 0.85 <= seed["iou"] <= 1
            or seed["source_frame"] != number
            or any(seed[k] != v for k, v in row.items())
        ):
            raise ValueError("endpoint mismatch")
    first, last = [
        Instance.model_validate_json(json.dumps(item["object"])) for item in (start, end)
    ]
    result: dict = dict(
        backend=BACKEND,
        status="draft",
        asset_id=seeds["asset_id"],
        inputs_sha256=fingerprint(seeds),
        selection_sha256=fingerprint(selection.model_dump()),
        proposals=[],
        corrections=[],
    )

    def stop(index: int, reason: str) -> dict:
        result["corrections"].append(dict(clip_frame=index, reason=reason))
        return result

    begin, finish = start["clip_frame"], end["clip_frame"]
    if first.track_id != last.track_id:
        return stop(finish, "identity_conflict")
    for index, obj in ((begin, first), (finish, last)):
        if obj.occluded:
            return stop(index, "occlusion")
        if any(iou(obj.bbox_xyxy, m) > 0 for m in record["overlays"]):
            return stop(index, "graphic_overlap")
    previous = None
    box = first.bbox_xyxy
    fades = FadeDetector()
    for frame in Decoder(clip):
        index = frame.index
        fade = fades.update(thumbnail(frame.image))
        if index < begin:
            continue
        row = rows[index]
        if (
            row["clip_frame"] != index
            or row["source_frame"] != start["source_frame"] + index - begin
            or sha256(frame.image.tobytes()).hexdigest() != row["pixels_sha256"]
        ):
            raise ValueError("frame mismatch")
        if index > begin and (fade or (fades.pending and index == finish)):
            return stop(index, "fade")
        h, w = frame.image.shape[:2]
        current = gray(frame.image)
        if previous is None:
            check_rect(box, w, h)
            check_rect(last.bbox_xyxy, w, h)
        else:
            candidate, reason = advance(previous, current, box, (w, h))
            if candidate is None:
                return stop(index, reason or "lost")
            box = candidate
            if any(iou(box, m) > 0 for m in record["overlays"]):
                return stop(index, "graphic_overlap")
            if index == finish:
                result["endpoint_iou"] = iou(box, last.bbox_xyxy)
                # Distribute accumulated drift across the verified shot. Never
                # bridge disjoint tracks, or hide a poor raw endpoint match.
                if result["endpoint_iou"] < 0.25:
                    return stop(index, "identity_conflict")
                delta = np.subtract(last.bbox_xyxy, box)
                adjusted = []
                for proposal in result["proposals"]:
                    t = (proposal["clip_frame"] - begin) / (finish - begin)
                    corrected = np.rint(proposal["bbox_xyxy"] + t * delta)
                    rect = np.clip(corrected, 0, [w, h, w, h]).astype(int).tolist()
                    if rect[0] >= rect[2] or rect[1] >= rect[3]:
                        return stop(proposal["clip_frame"], "lost")
                    if any(iou(rect, m) > 0 for m in record["overlays"]):
                        return stop(proposal["clip_frame"], "graphic_overlap")
                    adjusted.append(
                        {**proposal, "raw_xyxy": proposal["bbox_xyxy"], "bbox_xyxy": rect}
                    )
                result["proposals"] = adjusted
                if result["endpoint_iou"] < 0.5:
                    return stop(index, "identity_conflict")
                return result
            if not fades.pending:
                result["proposals"].append(dict(**row, track_id=first.track_id, bbox_xyxy=box))
        previous = current
    raise ValueError("incomplete clip")
