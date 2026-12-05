from __future__ import annotations

import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import av
import cv2

from octopus.types import Image, VideoFrame

TIME_BASE = Fraction(1, 90000)


def ffprobe(path: Path) -> dict:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-show_format",
                "-count_frames",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError as error:
        raise ValueError("FFprobe is required to validate the rendered MP4") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(f"FFprobe failed: {error.stderr.strip()}") from error
    result = json.loads(result.stdout)
    if not result.get("streams"):
        raise ValueError(f"FFprobe found no video stream in {path}")
    return result


class Encoder:
    """H.264 writer with source presentation spacing and explicit final-frame duration."""

    def __init__(self, path: Path, fps: float | None):
        self.path = path
        self.fps = fps
        self.container: Any = None
        self.stream: Any = None
        self.origin: Fraction | None = None
        self.pending: tuple[VideoFrame, Image, int] | None = None
        self.durations: dict[int, int] = {}
        self.frame_count = 0
        self.last_gap: int | None = None
        self.expected_duration = 0.0
        self.width = self.height = 0

    def __enter__(self) -> Encoder:
        self.container = av.open(
            str(self.path), mode="w", format="mp4", options={"movflags": "+faststart"}
        )
        return self

    def push(self, source: VideoFrame, image: Image) -> None:
        height, width = image.shape[:2]
        stamp = source.pts * source.time_base
        if self.stream is None:
            self.origin = stamp
            self.height, self.width = height + height % 2, width + width % 2
            self.stream = self.container.add_stream(
                "libx264",
                rate=Fraction(self.fps or 30).limit_denominator(1001),
                options={"preset": "veryfast", "crf": "20", "tune": "zerolatency", "threads": "2"},
            )
            self.stream.width, self.stream.height = self.width, self.height
            self.stream.pix_fmt = "yuv420p"
            self.stream.time_base = TIME_BASE
            self.stream.codec_context.time_base = TIME_BASE
            self.stream.codec_context.max_b_frames = 0
        assert self.origin is not None
        tick = round((stamp - self.origin) / TIME_BASE)
        if self.pending is not None:
            previous, pending_image, previous_tick = self.pending
            gap = tick - previous_tick
            if gap <= 0 or previous.image.shape != source.image.shape:
                raise ValueError("unsupported changing dimensions or presentation timestamps")
            self._encode(pending_image, previous_tick, gap)
            self.last_gap = gap
        self.pending = source, image, tick
        self.frame_count += 1

    def _encode(self, image: Image, tick: int, duration: int) -> None:
        height, width = image.shape[:2]
        if (height, width) != (self.height, self.width):
            image = cast(
                Image,
                cv2.copyMakeBorder(
                    image, 0, self.height - height, 0, self.width - width, cv2.BORDER_CONSTANT
                ),
            )
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = tick
        frame.time_base = TIME_BASE
        self.durations[tick] = duration
        self._mux(self.stream.encode(frame))

    def _mux(self, packets: Any) -> None:
        for packet in packets:
            tick = round(packet.pts * packet.time_base / TIME_BASE)
            duration = self.durations.pop(tick)
            packet.duration = round(duration * TIME_BASE / packet.time_base)
            self.container.mux(packet)

    def __exit__(self, error_type, error, traceback) -> None:
        try:
            if error_type is not None:
                return
            if self.pending is None:
                raise ValueError("cannot render an empty video")
            source, image, tick = self.pending
            duration = round(source.duration / TIME_BASE) if source.duration else self.last_gap
            if not duration and self.fps:
                duration = round(1 / self.fps / TIME_BASE)
            if not duration:
                raise ValueError("cannot establish final-frame presentation duration")
            self._encode(image, tick, duration)
            self._mux(self.stream.encode())
            self.expected_duration = float((tick + duration) * TIME_BASE)
        finally:
            self.container.close()

    def validate(self) -> dict:
        info = ffprobe(self.path)["streams"][0]
        if (
            info["codec_name"] != "h264"
            or info["pix_fmt"] != "yuv420p"
            or int(info.get("nb_read_frames", 0)) != self.frame_count
            or (info["width"], info["height"]) != (self.width, self.height)
            or not math.isclose(
                float(info.get("duration", -1)), self.expected_duration, abs_tol=0.002
            )
        ):
            raise ValueError(
                "rendered MP4 failed codec, dimensions, frame count or duration validation"
            )
        return {
            "codec": "h264",
            "pixel_format": "yuv420p",
            "width": self.width,
            "height": self.height,
            "frames": self.frame_count,
            "duration_s": self.expected_duration,
        }


def copy_audio(source: Path, rendered: Path, target: Path, source_origin: float) -> None:
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-i",
                str(rendered),
                "-itsoffset",
                str(-source_origin),
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-af",
                "apad",
                "-shortest",
                "-f",
                "mp4",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise ValueError("FFmpeg is required when remuxing audio") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(f"FFmpeg audio remux failed: {error.stderr.strip()}") from error
