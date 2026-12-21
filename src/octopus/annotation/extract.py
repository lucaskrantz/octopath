"""Isolated FFV1 excerpts and blind native-resolution reviewer packets."""

import hashlib
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from octopus.annotation.review import PROMPT, Answer, Rect, check_rect
from octopus.harvest import HarvestQueue
from octopus.io import checksum, fingerprint, read_json, write_json
from octopus.video.decode import Decoder


def excerpt(path: Path, target: Path, start: float, end: float) -> list[dict]:
    """Preserve source pixels and relative PTS. Include frames starting in [start,end)."""
    rows = []
    origin = first = base = Fraction(0)
    stream: Any = None
    with av.open(str(path)) as original:
        rate = original.streams.video[0].average_rate or Fraction(25)
    with av.open(str(target), "w", format="nut", options={"fflags": "+bitexact"}) as out:
        for frame in Decoder(path):
            stamp = frame.pts * frame.time_base
            if frame.index == 0:
                origin = stamp
            time_s = float(stamp - origin)
            if time_s >= end:
                break
            if time_s < start:
                continue
            if not rows:
                first = stamp
                base = frame.time_base
                stream = out.add_stream("ffv1", rate=rate)
                stream.width, stream.height = frame.image.shape[1], frame.image.shape[0]
                stream.pix_fmt = "bgr0"
                stream.codec_context.thread_count = 1
                stream.time_base = stream.codec_context.time_base = base
            ticks = (stamp - first) / base
            if ticks.denominator != 1:
                raise ValueError("timestamp requires resampling")
            picture = av.VideoFrame.from_ndarray(frame.image, format="bgr24")
            picture.pts, picture.time_base = int(ticks), base
            for packet in stream.encode(picture):
                out.mux(packet)
            rows.append(
                dict(
                    source_frame=frame.index,
                    source_pts=frame.pts,
                    time_base=str(frame.time_base),
                    time_s=time_s,
                    clip_frame=len(rows),
                    relative=str(stamp - first),
                    pixels_sha256=hashlib.sha256(frame.image.tobytes()).hexdigest(),
                )
            )
        if not rows:
            raise ValueError("no frames in requested interval")
        for packet in stream.encode():
            out.mux(packet)
    return rows


def packet_for(clip: Path, rows: list[dict], key: int, packet: Path) -> dict:
    packet.mkdir()
    context = []
    selected = {round(i * (len(rows) - 1) / 5) for i in range(6)}
    request = {}
    for frame, row in zip(Decoder(clip), rows, strict=True):
        image = frame.image
        if (
            row["pixels_sha256"] != hashlib.sha256(image.tobytes()).hexdigest()
            or Fraction(row["relative"]) != frame.pts * frame.time_base
        ):
            raise ValueError("lossless clip failed pixel or PTS round trip")
        row.update(clip_pts=frame.pts, clip_time_base=str(frame.time_base))
        if frame.index in selected:
            context.append(
                cv2.resize(
                    image,
                    (384, round(384 * image.shape[0] / image.shape[1])),
                    interpolation=cv2.INTER_AREA,
                )
            )
        if row["source_frame"] != key:
            continue
        request = render_key(image, row["pixels_sha256"], packet)
    if not request:
        raise ValueError("keyframe outside clip")
    if not cv2.imwrite(str(packet / "context.jpg"), np.hstack(context)):
        raise OSError("could not write context")
    return finish_request(packet, request)


def render_key(image: np.ndarray, pixels_sha256: str, packet: Path) -> dict:
    h, w = image.shape[:2]
    request = dict(
        version=1,
        prompt=PROMPT,
        schema=Answer.model_json_schema(),
        width=w,
        height=h,
        pixels_sha256=pixels_sha256,
    )
    grid = image.copy()
    for x in range(0, w, 100):
        cv2.line(grid, (x, 0), (x, h), (60, 220, 210))
    for y in range(0, h, 100):
        cv2.line(grid, (0, y), (w, y), (60, 220, 210))
    for y in range(0, h, 200):
        for x in range(0, w, 200):
            for color, thick in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
                cv2.putText(
                    grid,
                    f"{x},{y}",
                    (x + 2, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    thick,
                )
    if not cv2.imwrite(str(packet / "key.png"), image) or not cv2.imwrite(
        str(packet / "grid.png"), grid
    ):
        raise OSError("could not write keyframe")
    return request


def finish_request(packet: Path, request: dict) -> dict:
    request["images"] = {
        name: checksum(packet / name) for name in ("key.png", "grid.png", "context.jpg")
    }
    write_json(packet / "request.json", request)
    return request


def extract_one(
    queue: HarvestQueue,
    owner: str,
    stage: str,
    domain: str,
    overlays: list[Rect],
    job_id: str | None = None,
) -> dict:
    if stage not in {"candidate", "native_review"} or not domain.strip():
        raise ValueError("expected a discovery interval and domain")
    job = queue.claim(stage, owner, 1800, job_id=job_id)
    if not job:
        return {"claimed": False}
    key = job["id"], job["lease"]
    try:
        args = job["inputs"]
        source = job["source"]
        review = queue.completed(args["parent"], source, "discover")
        span = next((s for s in review["spans"] if s.get("child") == job["id"]), None)
        if (
            not span
            or span["route"] != stage
            or any(span[k] != args[k] for k in ("first", "last", "start_s", "end_s", "scene"))
        ):
            raise ValueError("interval differs from discovery evidence")
        if span["overlay"] and not overlays:
            raise ValueError("visible graphics require overlay geometry")
        parent = queue.completed(review["parent"], source, "segment")
        index = Path(parent["index"])
        if checksum(index) != review["index_sha256"]:
            raise ValueError("sampling index changed")
        manifest = read_json(index)
        tiles = manifest["sheets"][review["sheet"]]["tiles"][span["first"] : span["last"] + 1]
        if not tiles or any(t["scene"] != span["scene"] for t in tiles):
            raise ValueError("interval crosses a cut")
        target = tiles[len(tiles) // 2]
        folder = queue.path.parent / "clips" / job["id"] / job["lease"]
        folder.mkdir(parents=True)
        clip = folder / "clip.nut"
        path = queue.source_path(source)
        rows = excerpt(path, clip, tiles[0]["time_s"], span["end_s"])
        hashes = {r["source_frame"]: r["pixels_sha256"] for r in rows}
        if checksum(path) != source or any(
            hashes.get(t["frame"]) != t["pixels_sha256"] for t in tiles
        ):
            raise ValueError("source no longer matches discovery samples")
        request = packet_for(clip, rows, target["frame"], folder / "packet")
        for rect in overlays:
            check_rect(rect, request["width"], request["height"])
        record = dict(
            asset_id="clip-" + job["id"],
            asset_sha256=checksum(clip),
            source=source,
            interval=args,
            scene=manifest["scenes"][span["scene"]],
            index_sha256=review["index_sha256"],
            domain=domain,
            overlays=overlays,
            keyframe=target["frame"],
            frames=rows,
        )
        write_json(folder / "map.json", record)
        evidence: dict = dict(
            directory=str(folder),
            map_sha256=checksum(folder / "map.json"),
            request_sha256=checksum(folder / "packet/request.json"),
            keyframe=target["frame"],
            frames=len(rows),
            clip_sha256=record["asset_sha256"],
        )
        child = {"parent": job["id"], "stage": stage, "map_sha256": evidence["map_sha256"]}
        children = tuple((f"annotate_{slot}", child) for slot in ("a", "b"))
        evidence["reviews"] = [fingerprint([source, s, i]) for s, i in children]
        queue.complete(*key, evidence, children=children)
        return {"claimed": True, "job": job["id"], **evidence}
    except (Exception, KeyboardInterrupt) as error:
        with suppress(ValueError):
            queue.fail(*key, str(error) or type(error).__name__)
        raise
