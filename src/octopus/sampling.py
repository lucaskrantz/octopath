"""Chronological discovery sheets from a bounded-memory, presentation-order decode."""

import hashlib
import math
import time
from collections.abc import Callable, Generator
from contextlib import closing, suppress
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from octopus.harvest import SEGMENT_DEFAULTS, SEGMENT_V1, HarvestQueue
from octopus.io import checksum, fingerprint, write_json
from octopus.types import VideoFrame
from octopus.video.decode import Decoder
from octopus.video.fades import FadeDetector, thumbnail

COLS, ROWS = 4, 6
WIDTH, HEIGHT, LABEL = 384, 216, 26


def dense_inputs(start: float, end: float) -> dict:
    if not 0 <= start < end < math.inf:
        raise ValueError("expected a finite interval with 0 <= start < end")
    return {**SEGMENT_DEFAULTS, "hz": 5, "start_s": start, "end_s": end}


def recheck(queue: HarvestQueue, source: str, start: float, end: float) -> str:
    return queue.enqueue(source, "segment", dense_inputs(start, end))


def _timeline(
    decoder: Decoder,
    detect_fades: bool,
) -> Generator[tuple[VideoFrame, Fraction, Fraction, float | None, bool], None, None]:
    """Score each transition against the quieter of its two neighbors."""
    with closing(decoder.__iter__()) as frames:
        current = next(frames)
        origin = current.pts * current.time_base
        start = Fraction(0)
        thumb = thumbnail(current.image)
        fades = FadeDetector() if detect_fades else None
        if fades:
            fades.update(thumb)
        gap = None
        pending = None
        before = 0.0
        for following in frames:
            end = following.pts * following.time_base - origin
            other = thumbnail(following.image)
            difference = float(cv2.absdiff(thumb, other).mean()) / 255
            # A one-frame shot creates two adjacent spikes. Compare each to the
            # quieter side to preserve both, but discount sustained camera motion.
            if pending is not None:
                frame, begin, delta, fade = pending
                yield frame, begin, start, delta - min(before, difference), fade
                before = delta
            pending = current, start, difference, fades.update(other) if fades else False
            gap = end - start
            current, start, thumb = following, end, other
        if pending is not None:
            frame, begin, delta, fade = pending
            yield frame, begin, start, delta, fade
        duration = current.duration or gap
        if not duration:
            raise ValueError("no duration for single-frame video")
        yield current, start, start + duration, None, False


def continuous_frames(decoder: Decoder, first: int, last: int) -> Generator[VideoFrame]:
    """Replay the source prefix and veto cuts or unresolved darkness in a window."""
    fades = FadeDetector()
    with closing(_timeline(decoder, detect_fades=False)) as spans:
        for frame, _, _, score, _ in spans:
            fade = fades.update(thumbnail(frame.image))
            if first <= frame.index <= last:
                if fades.pending or (fade and frame.index > first):
                    raise ValueError("unresolved fade in temporal window")
                if (
                    frame.index < last
                    and score is not None
                    and score >= SEGMENT_DEFAULTS["threshold"]
                ):
                    raise ValueError("temporal window crosses a cut")
            yield frame


def _save(path: Path, image: np.ndarray) -> dict:
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"cannot write {path}")
    return {"file": path.name, "sha256": checksum(path)}


class _Sheets:
    def __init__(self, directory: Path):
        self.directory = directory
        self.pages: list[dict] = []
        self.canvas = np.zeros((ROWS * (HEIGHT + LABEL), COLS * WIDTH, 3), np.uint8)

    def add(self, frame: VideoFrame, start: Fraction, entry: dict) -> None:
        if not self.pages or len(self.pages[-1]["tiles"]) == ROWS * COLS:
            if self.pages:
                self.finish(start)
            self.pages.append({"start_s": float(start), "tiles": []})
            self.canvas.fill(0)
        tiles = self.pages[-1]["tiles"]
        row, col = divmod(len(tiles), COLS)
        x, y = col * WIDTH, row * (HEIGHT + LABEL)
        h, w = frame.image.shape[:2]
        scale = min(WIDTH / w, HEIGHT / h)
        tw, th = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = x + (WIDTH - tw) // 2, y + (HEIGHT - th) // 2
        self.canvas[top : top + th, left : left + tw] = cv2.resize(
            frame.image, (tw, th), interpolation=cv2.INTER_AREA
        )
        label = f"{entry['time_s']:.3f}s   S{entry['scene']:04d}   F{frame.index}"
        cv2.putText(
            self.canvas,
            label,
            (x + 8, y + HEIGHT + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(entry)

    def finish(self, end: Fraction) -> None:
        image = _save(self.directory / f"sheet-{len(self.pages):05d}.jpg", self.canvas)
        self.pages[-1].update(image, end_s=float(end))


def sample(
    path: Path, source: str, settings: dict, directory: Path, heartbeat: Callable[[], None]
) -> dict:
    """Sample the displayed frame at each tick. Keep every shot's two edges as well."""
    hz = settings["hz"]
    threshold = settings["threshold"]
    if hz not in (2, 5) or not 0 < threshold <= 1 or settings["version"] not in (1, 2):
        raise ValueError("unsupported sampling settings")
    lo = Fraction(str(settings.get("start_s", 0)))
    hi = Fraction(str(settings["end_s"])) if "end_s" in settings else None
    if lo < 0 or (hi is not None and hi <= lo):
        raise ValueError("invalid sampling interval")
    directory.mkdir(parents=True)
    sheets = _Sheets(directory)
    scenes: list[dict] = []
    first = True
    tick = 0
    last_end = None
    with closing(_timeline(Decoder(path), settings["version"] == 2)) as spans:
        for frame, start, end, difference, fade in spans:
            heartbeat()
            # Intervals copied from JSON can round a rational PTS either way.
            if float(end) == float(lo):
                lo = end
            if hi is not None and float(end) == float(hi):
                hi = end
            if end <= lo:
                continue
            begin = max(start, lo)
            stop = min(end, hi) if hi is not None else end
            if first:
                scenes.append({"start_s": float(begin), "first_frame": frame.index})
            # Grid is anchored to the requested interval. A long VFR hold needs only one tile.
            until = math.ceil((stop - lo) * hz)
            last = fade or difference is None or difference >= threshold or stop == hi
            if first or last or tick < until:
                entry = {
                    "scene": len(scenes) - 1,
                    "frame": frame.index,
                    "pts": frame.pts,
                    "time_base": str(frame.time_base),
                    "time_s": float(start),
                    "ticks": [tick, until],
                    "pixels_sha256": hashlib.sha256(frame.image.tobytes()).hexdigest(),
                }
                if first or last:
                    entry["boundary"] = _save(
                        directory / f"edge-{frame.index:08d}.jpg", frame.image
                    )
                sheets.add(frame, begin, entry)
            tick = until
            if last:
                scenes[-1].update(end_s=float(stop), last_frame=frame.index)
                if fade and stop == end:
                    scenes[-1]["break_after"] = "fade"
            first = last
            last_end = stop
            if stop == hi:
                break
    if last_end is None or (hi is not None and last_end != hi):
        raise ValueError("requested interval exceeds source duration")
    sheets.finish(last_end)
    manifest = {
        "source": source,
        "settings": settings,
        "input_sha256": fingerprint([source, settings]),
        "start_s": float(lo),
        "end_s": float(last_end),
        "ticks": tick,
        "scenes": scenes,
        "sheets": sheets.pages,
    }
    write_json(directory / "index.json", manifest)
    return manifest


def run_segment(queue: HarvestQueue, owner: str) -> dict:
    job = queue.claim("segment", owner)
    if not job:
        return {"claimed": False}
    key = job["id"], job["lease"]
    directory = queue.path.parent / "sheets" / job["id"] / job["lease"]
    renewed = time.monotonic()

    def heartbeat() -> None:
        nonlocal renewed
        if time.monotonic() - renewed >= 60:
            queue.renew(*key)
            renewed = time.monotonic()

    try:
        path = queue.source_path(job["source"])
        settings = {**SEGMENT_V1, **job["inputs"]}
        manifest = sample(path, job["source"], settings, directory, heartbeat)
        if checksum(path) != job["source"]:
            raise ValueError("media changed during segmentation")
        index = directory / "index.json"
        evidence = {
            "index": str(index),
            "index_sha256": checksum(index),
            "input_sha256": manifest["input_sha256"],
            "scenes": len(manifest["scenes"]),
            "sheets": len(manifest["sheets"]),
            "ticks": manifest["ticks"],
        }
        children = tuple(
            (
                "discover",
                {
                    "parent": job["id"],
                    "input_sha256": manifest["input_sha256"],
                    "index_sha256": evidence["index_sha256"],
                    "sheet": number,
                    "start_s": page["start_s"],
                    "end_s": page["end_s"],
                },
            )
            for number, page in enumerate(manifest["sheets"])
        )
        queue.complete(*key, evidence, children=children)
        return {"claimed": True, "job": job["id"], **evidence}
    except (Exception, KeyboardInterrupt) as error:
        with suppress(ValueError):
            queue.fail(*key, str(error) or type(error).__name__)
        raise
