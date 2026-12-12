"""Render and inspect the T-039 review material.

One decode pass per clip writes every sampled frame at native resolution with the SHA-256 of its
decoded pixels, which is what the review record cites. Sheets and crops are then rendered from
those frames, so a judgment can always be re-derived from the committed hashes and the publisher's
bytes without decoding again.

Subcommands:

``extract``   write the 1.5 Hz sampled frames of a clip and their pixel hashes
``info``      list the catalogue with dimensions, duration and sampled frame count
``triage``    contact sheets across a whole clip for finding the animal
``sheet``     contact sheets of consecutive sampled frames inside a time window
``crop``      a native-resolution crop with a 25-pixel grid, for measuring a box
``draw``      a half-scale frame with candidate boxes drawn on it
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from catalogue import NOAA_ITEMS

from octopus.video.decode import Decoder

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
SAMPLE_HZ = 1.5
STAGING = PROJECT / "data" / "staging"
SCRATCH = PROJECT / "artifacts" / "scratch"
FRAMES = SCRATCH / "frames"
SHEETS = SCRATCH / "sheets"
GREEN = (0, 220, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)


NOAA_FILES = {item["asset_id"]: item["path"].rsplit("/", 1)[-1] for item in NOAA_ITEMS}


def clip_path(asset_id: str) -> Path:
    """The staged file for an asset: Tasman filenames are the asset IDs, NOAA files are not."""
    candidates = list(STAGING.rglob("*.mp4"))
    for candidate in candidates:
        if "bruv-" + candidate.name.removesuffix(".mp4").lower().replace("_", "-") == asset_id:
            return candidate
    if asset_id in NOAA_FILES:
        for candidate in candidates:
            if candidate.name == NOAA_FILES[asset_id]:
                return candidate
    raise SystemExit(f"no staged clip for {asset_id}")


def sample_index(asset_id: str) -> list[dict]:
    """The 1.5 Hz review grid: the exporter's greedy stride over the decoded presentation times."""
    path = clip_path(asset_id)
    rows, next_timestamp = [], float("-inf")
    for frame in Decoder(path):
        if frame.timestamp < next_timestamp - 1e-8:
            continue
        next_timestamp = frame.timestamp + 1 / SAMPLE_HZ
        rows.append({"frame_index": frame.index, "timestamp_s": round(frame.timestamp, 6)})
    return rows


def frames_dir(asset_id: str) -> Path:
    return FRAMES / asset_id


def hashes(asset_id: str) -> dict[str, dict]:
    path = frames_dir(asset_id) / "hashes.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def extract(asset_id: str) -> dict:
    """Decode once: keep every sampled frame as a PNG and record its decoded-pixel SHA-256."""
    from hashlib import sha256

    path = clip_path(asset_id)
    target = frames_dir(asset_id)
    target.mkdir(parents=True, exist_ok=True)
    grid = {row["frame_index"]: row for row in sample_index(asset_id)}
    records = {}
    for frame in Decoder(path):
        row = grid.get(frame.index)
        if row is None:
            continue
        image_path = target / f"{frame.index:08d}.png"
        if not image_path.is_file():
            cv2.imwrite(str(image_path), frame.image)
        records[str(frame.index)] = {
            "frame_index": frame.index,
            "timestamp_s": round(frame.timestamp, 6),
            "sha256": sha256(frame.image.tobytes()).hexdigest(),
            "path": image_path.relative_to(PROJECT).as_posix(),
        }
    missing = set(grid) - {int(k) for k in records}
    if missing:
        raise SystemExit(f"{asset_id}: sampled frames not decoded: {sorted(missing)[:5]}")
    document = {
        "schema_version": 1,
        "asset_id": asset_id,
        "sample_hz": SAMPLE_HZ,
        "clip": path.relative_to(PROJECT).as_posix(),
        "frames": [records[key] for key in sorted(records, key=int)],
    }
    (target / "hashes.json").write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    return document


def load_frame(asset_id: str, frame_index: int) -> np.ndarray:
    image = cv2.imread(str(frames_dir(asset_id) / f"{frame_index:08d}.png"))
    if image is None:
        raise SystemExit(f"{asset_id}: no extracted frame {frame_index}; run extract first")
    return image


def grid_lines(
    image: np.ndarray, native_step: int, scale: float, origin: tuple[int, int] = (0, 0),
    alpha: float = 0.45,
):
    """A grid whose labels are absolute native source pixels, whatever the display scale."""
    overlay = image.copy()
    height, width = image.shape[:2]
    left, top = origin
    step = max(4, round(native_step * scale))
    first_y = (-top * scale) % step
    first_x = (-left * scale) % step
    for x in range(round(first_x), width, step):
        cv2.line(overlay, (x, 0), (x, height), (255, 255, 255), 1)
    for y in range(round(first_y), height, step):
        cv2.line(overlay, (0, y), (width, y), (255, 255, 255), 1)
    image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
    for x in range(round(first_x), width, step * 2):
        cv2.putText(
            image,
            str(round(left + x / scale)),
            (x + 2, 14),
            cv2.FONT_HERSHEY_PLAIN,
            0.9,
            YELLOW,
            1,
        )
    for y in range(round(first_y), height, step * 2):
        cv2.putText(
            image,
            str(round(top + y / scale)),
            (2, y - 3),
            cv2.FONT_HERSHEY_PLAIN,
            0.9,
            YELLOW,
            1,
        )
    return image


def label(image: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(image, (0, image.shape[0] - 22), (len(text) * 11 + 8, image.shape[0]), (0, 0, 0), -1)
    cv2.putText(image, text, (4, image.shape[0] - 6), cv2.FONT_HERSHEY_PLAIN, 1.2, GREEN, 2)
    return image


def montage(tiles: list[np.ndarray], columns: int) -> np.ndarray:
    rows = []
    for start in range(0, len(tiles), columns):
        chunk = tiles[start : start + columns]
        while len(chunk) < columns:
            chunk.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(chunk))
    return np.vstack(rows)


def sheet(asset_id: str, frame_indices: list[int], scale: float, columns: int, tag: str) -> Path:
    """A contact sheet of named frames, optionally half scale, with a native-pixel grid."""
    tiles = []
    for index in frame_indices:
        image = load_frame(asset_id, index)
        if scale != 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        image = grid_lines(image, 100, scale)
        image = label(image, f"frame {index}  scale {scale:g}")
        tiles.append(image)
    SHEETS.mkdir(parents=True, exist_ok=True)
    path = SHEETS / f"{asset_id}-{tag}.png"
    cv2.imwrite(str(path), montage(tiles, columns))
    return path


def triage(asset_id: str, step: int, columns: int = 2, scale: float = 0.5) -> list[Path]:
    """Coarse pass over a whole clip: every ``step``-th sampled frame, uncropped."""
    document = hashes(asset_id)
    indices = [row["frame_index"] for row in document["frames"]][::step]
    paths = []
    for start in range(0, len(indices), 4):
        chunk = indices[start : start + 4]
        paths.append(
            sheet(asset_id, chunk, scale, columns, f"triage-{chunk[0]:08d}")
        )
    return paths


def window(asset_id: str, first: float, last: float, columns: int = 2, scale: float = 0.5):
    document = hashes(asset_id)
    indices = [
        row["frame_index"]
        for row in document["frames"]
        if first - 1e-9 <= row["timestamp_s"] <= last + 1e-9
    ]
    paths = []
    for start in range(0, len(indices), 4):
        chunk = indices[start : start + 4]
        paths.append(sheet(asset_id, chunk, scale, columns, f"window-{chunk[0]:08d}"))
    return paths


def parse_box(text: str) -> tuple[int, int, int, int]:
    values = [int(value) for value in text.split(",")]
    if len(values) != 4:
        raise SystemExit("box must be x1,y1,x2,y2")
    return values[0], values[1], values[2], values[3]


def crop(asset_id: str, frame_index: int, box: str | None, pad: int, scale: float) -> Path:
    image = load_frame(asset_id, frame_index)
    left, top = 0, 0
    if box:
        x1, y1, x2, y2 = parse_box(box)
        left = max(0, x1 - pad)
        top = max(0, y1 - pad)
        right = min(image.shape[1], x2 + pad)
        bottom = min(image.shape[0], y2 + pad)
    else:
        right, bottom = image.shape[1], image.shape[0]
    piece = image[top:bottom, left:right]
    if scale != 1.0:
        piece = cv2.resize(piece, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    piece = grid_lines(piece, 25, scale, (left, top))
    if box:
        x1, y1, x2, y2 = parse_box(box)
        cv2.rectangle(
            piece,
            (int((x1 - left) * scale), int((y1 - top) * scale)),
            (int((x2 - left) * scale), int((y2 - top) * scale)),
            GREEN,
            2,
        )
    piece = label(piece, f"frame {frame_index} origin {left},{top} scale {scale:g}")
    SHEETS.mkdir(parents=True, exist_ok=True)
    path = SHEETS / f"{asset_id}-crop-{frame_index:08d}-{left}-{top}.png"
    cv2.imwrite(str(path), piece)
    return path


def draw(asset_id: str, frame_index: int, boxes: list[str], scale: float) -> Path:
    image = load_frame(asset_id, frame_index)
    for text in boxes:
        x1, y1, x2, y2 = parse_box(text)
        cv2.rectangle(image, (x1, y1), (x2, y2), GREEN, 2)
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    image = label(image, f"frame {frame_index}")
    SHEETS.mkdir(parents=True, exist_ok=True)
    path = SHEETS / f"{asset_id}-drawn-{frame_index:08d}.png"
    cv2.imwrite(str(path), image)
    return path


def check(asset_id: str, judgments: list[dict], scale: float = 0.5) -> list[Path]:
    """Drawn-box sheets for a review so every box can be re-inspected on its own frame."""
    paths = []
    for start in range(0, len(judgments), 4):
        chunk = judgments[start : start + 4]
        tiles = []
        for row in chunk:
            image = load_frame(asset_id, row["frame_index"])
            for text in row.get("boxes_xyxy") or []:
                x1, y1, x2, y2 = [int(round(value)) for value in text]
                cv2.rectangle(image, (x1, y1), (x2, y2), GREEN, 3)
            if scale != 1.0:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            image = grid_lines(image, 100, scale)
            image = label(image, f"frame {row['frame_index']} {row['outcome']}")
            tiles.append(image)
        SHEETS.mkdir(parents=True, exist_ok=True)
        path = SHEETS / f"{asset_id}-check-{chunk[0]['frame_index']:08d}.png"
        cv2.imwrite(str(path), montage(tiles, 2))
        paths.append(path)
    return paths


def info() -> list[dict]:
    from catalogue import NOAA_ITEMS, TASMAN_FILES

    rows = []
    for asset_id in [
        "bruv-" + name.removesuffix(".mp4").lower().replace("_", "-") for name in TASMAN_FILES
    ] + [item["asset_id"] for item in NOAA_ITEMS]:
        try:
            path = clip_path(asset_id)
        except SystemExit:
            rows.append({"asset_id": asset_id, "missing": True})
            continue
        details = Decoder(path).metadata()
        document = hashes(asset_id)
        rows.append(
            {
                "asset_id": asset_id,
                "width": details["width"],
                "height": details["height"],
                "duration_s": round(details["duration_s"] or 0, 2),
                "sampled": len(document["frames"]) if document else None,
                "extracted": bool(document),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("extract", "sheet", "draw", "triage", "crop", "check"):
        sub = commands.add_parser(name)
        sub.add_argument("asset_id")
        if name == "sheet":
            sub.add_argument("--frames", required=True)
            sub.add_argument("--tag", required=True)
        elif name == "draw":
            sub.add_argument("--frame", type=int, required=True)
            sub.add_argument("--boxes", nargs="+", default=[])
        elif name == "triage":
            sub.add_argument("--step", type=int, default=8)
        elif name == "check":
            sub.add_argument("--judgments", required=True)
        elif name == "crop":
            sub.add_argument("--frame", type=int, required=True)
            sub.add_argument("--box", default=None)
            sub.add_argument("--pad", type=int, default=24)
            sub.add_argument("--scale", type=float, default=1.0)
        if name in ("sheet", "draw"):
            sub.add_argument("--scale", type=float, default=0.5)
    commands.add_parser("info")
    arguments = parser.parse_args()
    if arguments.command == "info":
        print(json.dumps(info(), indent=1))
    elif arguments.command == "extract":
        document = extract(arguments.asset_id)
        print(f"{arguments.asset_id}: {len(document['frames'])} sampled frames")
    elif arguments.command == "triage":
        for path in triage(arguments.asset_id, arguments.step):
            print(path)
    elif arguments.command == "sheet":
        indices = [int(value) for value in arguments.frames.split(",")]
        print(sheet(arguments.asset_id, indices, arguments.scale, 2, arguments.tag))
    elif arguments.command == "draw":
        print(draw(arguments.asset_id, arguments.frame, arguments.boxes, arguments.scale))
    elif arguments.command == "check":
        document = json.loads(Path(arguments.judgments).read_text())
        for path in check(arguments.asset_id, document["judgments"]):
            print(path)
    elif arguments.command == "crop":
        print(crop(arguments.asset_id, arguments.frame, arguments.box, arguments.pad, arguments.scale))


if __name__ == "__main__":
    main()
