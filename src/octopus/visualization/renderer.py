from collections import defaultdict, deque
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import cv2
import numpy as np

from octopus.config import RenderConfig
from octopus.io import checksum, read_json
from octopus.types import FrameRecord, Image, Point, VideoFrame, transform
from octopus.video.decode import Decoder
from octopus.video.encode import Encoder, copy_audio, ffprobe


class Renderer:
    def __init__(self, config: RenderConfig):
        self.config = config
        self.trails: dict[int, deque[tuple[float, Point | None]]] = defaultdict(deque)
        self.reference_id: str | None = None

    def overlay(self, image: Image, record: FrameRecord) -> Image:
        canvas = image.copy()
        cfg = self.config
        if record.camera.reference_id != self.reference_id:
            self.trails.clear()
            self.reference_id = record.camera.reference_id
        for track_id in list(self.trails):
            trail = self.trails[track_id]
            while trail and trail[0][0] < record.timestamp_s - cfg.trail_seconds:
                trail.popleft()
            if not trail:
                del self.trails[track_id]
        matrix = record.camera.image_to_reference
        inverse = np.linalg.inv(matrix) if matrix is not None else None
        detections = {d.detection_id: d for d in record.detections}
        drawn_ids = set()
        for track in record.tracks:
            trail = self.trails[track.track_id]
            trail.append(
                (record.timestamp_s, track.reference_position_xy if track.observed else None)
            )
            detection = (
                detections.get(track.matched_detection_id)
                if track.matched_detection_id is not None
                else None
            )
            if detection is not None and detection.confidence >= cfg.visible_confidence:
                if inverse is not None:
                    points = [transform(p, inverse) if p is not None else None for _, p in trail]
                    for left, right in zip(points, points[1:]):
                        if left is not None and right is not None:
                            line(canvas, left, right, cfg.box_color, 2)
                drawn_ids.add(detection.detection_id)
                draw_box(
                    canvas,
                    detection.bbox_xyxy,
                    f"octopus #{track.track_id} {detection.confidence:.2f}",
                    cfg.box_color,
                )
            if track.forecast is None:
                continue
            origin = track.position_xy
            cv2.circle(canvas, pixel(origin), 3, cfg.forecast_color, -1, cv2.LINE_AA)
            previous = origin
            for index, step in enumerate(track.forecast.steps):
                point = step.projected_image_xy
                if point is None:
                    continue
                dash(canvas, previous, point, cfg.forecast_color)
                previous = point
                if index == len(track.forecast.steps) - 1 and on_screen(canvas, point):
                    cv2.putText(
                        canvas,
                        f"+{step.dt_s:g}s",
                        pixel(point),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        cfg.forecast_color,
                        1,
                        cv2.LINE_AA,
                    )
                radius = step.uncertainty_radius_reference_px
                if (
                    cfg.uncertainty
                    and (cfg.preset == "diagnostic" or index == len(track.forecast.steps) - 1)
                    and radius
                    and inverse is not None
                ):
                    angles = np.linspace(0, 2 * np.pi, 25)
                    x, y = step.reference_xy
                    circle = [
                        transform((x + radius * np.cos(theta), y + radius * np.sin(theta)), inverse)
                        for theta in angles
                    ]
                    for begin, end in zip(circle, circle[1:]):
                        line(canvas, begin, end, cfg.forecast_color, 1)
        for detection in record.detections:
            if (
                detection.detection_id not in drawn_ids
                and detection.confidence >= cfg.visible_confidence
            ):
                draw_box(
                    canvas,
                    detection.bbox_xyxy,
                    f"octopus {detection.confidence:.2f}",
                    cfg.box_color,
                )
        if cfg.preset == "diagnostic":
            timing = f"  {record.inference_ms:.1f} ms" if record.inference_ms is not None else ""
            label = (
                f"#{record.frame_index}  {record.timestamp_s:.3f}s  "
                f"{len(record.tracks)} tracks  {record.camera.status}{timing}"
            )
            cv2.putText(
                canvas,
                label,
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas


def pixel(point: Point) -> tuple[int, int]:
    return cast(tuple[int, int], tuple(round(float(np.clip(value, -1e8, 1e8))) for value in point))


def on_screen(image: Image, point: Point) -> bool:
    return 0 <= point[0] < image.shape[1] and 0 <= point[1] < image.shape[0]


def line(image: Image, first: Point, last: Point, color: tuple[int, int, int], weight: int) -> None:
    height, width = image.shape[:2]
    inside, a, b = cv2.clipLine((0, 0, width, height), pixel(first), pixel(last))
    if inside:
        cv2.line(image, a, b, color, weight, cv2.LINE_AA)


def dash(image: Image, first: Point, last: Point, color: tuple[int, int, int]) -> None:
    height, width = image.shape[:2]
    inside, a, b = cv2.clipLine((0, 0, width, height), pixel(first), pixel(last))
    if not inside:
        return
    vector = np.array(b) - a
    distance = float(np.linalg.norm(vector))
    if distance < 1:
        return
    for start in range(0, round(distance), 12):
        begin = cast(Point, tuple(np.array(a) + vector * (start / distance)))
        end = cast(Point, tuple(np.array(a) + vector * (min(start + 7, distance) / distance)))
        line(image, begin, end, color, 2)


def draw_box(image: Image, box: tuple, label: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (round(value) for value in box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    cv2.putText(
        image, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA
    )


def match_frame(frame: VideoFrame, record: FrameRecord, video_id: str) -> None:
    if (
        frame.index != record.frame_index
        or abs(frame.timestamp - record.timestamp_s) > 1e-7
        or frame.image.shape[:2] != (record.image_height, record.image_width)
        or record.video_id != video_id
    ):
        raise ValueError(f"frame record does not match source presentation frame {frame.index}")


def render_file(
    source: Path, records: Path, metadata: Path, output: Path, config: RenderConfig | None = None
) -> dict:
    info = read_json(metadata)
    if info.get("schema_version") != 1 or info.get("status") != "finished":
        raise ValueError("render requires finished schema-version 1 run metadata")
    if checksum(source) != info["input_sha256"]:
        raise ValueError("input video checksum does not match run metadata")
    if "output_sha256" in info and checksum(records) != info["output_sha256"]["frames.jsonl"]:
        raise ValueError("frame records checksum does not match run metadata")
    if output.exists():
        raise ValueError(f"render output already exists: {output}")
    cfg = config or RenderConfig.model_validate(info["configuration"]["render"])
    output.parent.mkdir(parents=True, exist_ok=True)
    decoder = Decoder(source)
    renderer = Renderer(cfg)
    video = decoder.metadata()
    with TemporaryDirectory(dir=output.parent) as temp, records.open() as stream:
        staged = Path(temp) / "render.mp4"
        origin = 0.0
        with Encoder(staged, video["nominal_fps"]) as encoder:
            for frame, raw in zip_longest(decoder, stream):
                if frame is None or raw is None:
                    raise ValueError("record count differs from decoded frame count")
                if frame.index == 0:
                    origin = frame.timestamp
                record = FrameRecord.model_validate_json(raw)
                match_frame(frame, record, info["video_id"])
                encoder.push(frame, renderer.overlay(frame.image, record))
        result = encoder.validate()
        if cfg.audio and video["has_audio"]:
            remuxed = Path(temp) / "audio.mp4"
            copy_audio(source, staged, remuxed, origin)
            remuxed_stream = ffprobe(remuxed)["streams"][0]
            if (
                int(remuxed_stream["nb_read_frames"]) != result["frames"]
                or abs(float(remuxed_stream["duration"]) - result["duration_s"]) > 0.002
            ):
                raise ValueError("audio remux changed video timeline")
            staged = remuxed
        staged.rename(output)
    return result
