"""Measure candidate annotation routes on a fixed pilot frame set.

Nothing here writes dataset labels. It samples frames, runs one named route over them and
scores the result, so a route is chosen from measurement rather than from a guess. Follows
the aerial review-automation discipline: frozen inputs, one artifact per run, route output
kept separate from labels, and no claim of accuracy where no ground truth exists.

    uv run --no-sync python tools/annotate/pilot.py sample
    uv run --no-sync --with 'transformers>=4.57,<5' python tools/annotate/pilot.py run-owlv2
    uv run --no-sync python tools/annotate/pilot.py run-track --seed data/pilot/routes/owlv2/boxes.json
    uv run --no-sync python tools/annotate/pilot.py import-agent --input data/pilot/agent-boxes.json
    uv run --no-sync python tools/annotate/pilot.py score

The agent route is produced by an annotating agent reading the sampled frames and writing
`agent-boxes.json`; `import-agent` binds it to the frame manifest before it can be scored.
"""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import cv2

from octopus.video.decode import Decoder

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "data" / "pilot"
FRAMES = PILOT / "frames"
ROUTES = PILOT / "routes"
MANIFEST = PILOT / "frames.json"
DEFAULT_TEXT = "an octopus"

# Pilot cohort: the three ethogram clips plus the four Kora27 Red Sea clips. The Kora clips are
# the only multi-species.field footage with both a static-ish camera and a moving subject.
CLIPS = (
    "furvus-bipedal-04",
    "furvus-eyebrow-01",
    "furvus-trumpetfish-06",
    "krake-octopus-vulgaris-im-roten-en-dscf1592",
    "krake-octopus-vulgaris-im-roten-en-dscf1708",
    "krake-octopus-vulgaris-im-roten-en-dscf1712",
    "krake-octopus-vulgaris-im-roten-en-dscf1713",
)
WINDOWS = 4
WINDOW_FRAMES = 3


def read(path: Path):
    return json.loads(Path(path).read_text())


def write(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paths_by_asset() -> dict[str, Path]:
    _, assets = _load_media()
    return {a["asset_id"]: ROOT / "data" / a["relative_path"] for a in assets}


def _load_media() -> tuple[dict, list]:
    document = read(ROOT / "data" / "manifests" / "media.json")
    return document, document["media"]


def sample(force: bool = False) -> None:
    """Write evenly spaced windows of consecutive frames; never resample a frozen manifest."""
    if MANIFEST.exists() and not force:
        print(f"sample: {MANIFEST.relative_to(ROOT)} exists; pass --force for a new pilot cohort")
        return
    paths = paths_by_asset()
    frames, missing = [], []
    for asset_id in CLIPS:
        path = paths.get(asset_id)
        if path is None or not path.is_file():
            missing.append(asset_id)
            continue
        decoder = Decoder(path)
        info = decoder.metadata()
        stills = [frame for frame in decoder]
        last = len(stills) - 1
        targets = [int(last * share / WINDOWS) for share in range(WINDOWS)]
        folder = FRAMES / asset_id
        for start in targets:
            for offset in range(WINDOW_FRAMES):
                index = min(start + offset, last)
                still = stills[index]
                written = folder / f"{index:06d}.jpg"
                if not written.exists():
                    folder.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(written), still.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                frames.append(
                    {
                        "asset_id": asset_id,
                        "frame_index": index,
                        "timestamp_s": still.timestamp,
                        "window_start": start,
                        "width": info["width"],
                        "height": info["height"],
                        "path": written.relative_to(ROOT).as_posix(),
                        "sha256": sha256(written),
                    }
                )
        print(f"  {asset_id[:52]:<52} {len(stills):5d} frames -> {WINDOWS * WINDOW_FRAMES} stills")
    write(
        MANIFEST,
        {
            "schema_version": 1,
            "created_by": "tools/annotate/pilot.py sample",
            "clips": [c for c in CLIPS if c not in missing],
            "missing": missing,
            "windows": WINDOWS,
            "window_frames": WINDOW_FRAMES,
            "frames": frames,
        },
    )
    print(
        f"sample: {len(frames)} frames from {len(CLIPS) - len(missing)} clips -> {MANIFEST.relative_to(ROOT)}"
    )


def boxed(frames: list, width: float, height: float, score: float, label: str) -> dict:
    return {
        "bbox_xyxy": [
            round(max(0.0, frames[0]), 1),
            round(max(0.0, frames[1]), 1),
            round(min(width, frames[2]), 1),
            round(min(height, frames[3]), 1),
        ],
        "score": round(float(score), 4),
        "label": label,
    }


def save_route(name: str, text: str, per_frame: dict, seconds: float, notes: str) -> None:
    run = ROUTES / name
    write(
        run / "boxes.json",
        {
            "schema_version": 1,
            "route": name,
            "query": text,
            "notes": notes,
            "frames_scored": len(per_frame),
            "seconds": round(seconds, 1),
            "frames": per_frame,
        },
    )
    print(
        f"{name}: {len(per_frame)} frames in {seconds:.1f}s -> {(run / 'boxes.json').relative_to(ROOT)}"
    )


def run_owlv2(text: str, threshold: float, max_boxes: int) -> None:
    """Zero-shot text-prompted detection, one independent call per frame."""
    import torch
    from transformers import OwlViTForObjectDetection, OwlViTProcessor

    manifest = read(MANIFEST)
    model_id = "google/owlvit-base-patch32"
    processor = OwlViTProcessor.from_pretrained(model_id)
    model = OwlViTForObjectDetection.from_pretrained(model_id).eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    started = time.time()
    per_frame = {}
    for record in manifest["frames"]:
        image = cv2.imread(str(ROOT / record["path"]))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        inputs = processor(text=[[text]], images=rgb, return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs)
        results = processor.post_process_grounded_object_detection(
            output,
            threshold=threshold,
            target_sizes=torch.tensor([[record["height"], record["width"]]]),
        )[0]
        key = f"{record['asset_id']}:{record['frame_index']}"
        ranked = sorted(zip(results["boxes"], results["scores"]), key=lambda pair: -float(pair[1]))[
            :max_boxes
        ]
        per_frame[key] = [
            boxed(box.tolist(), record["width"], record["height"], score, text)
            for box, score in ranked
            if float(box[2]) - float(box[0]) > 1 and float(box[3]) - float(box[1]) > 1
        ]
    save_route(
        "owlv2",
        text,
        per_frame,
        time.time() - started,
        f"{model_id}, one independent call per frame, score threshold {threshold}, "
        f"top {max_boxes} boxes kept",
    )


def run_track(seed_name: str, tracker_name: str) -> None:
    """Propagate the seed route's per-clip best box across every decoded frame.

    Propagation runs over the whole clip rather than between adjacent samples, so drift is
    measured instead of being hidden by a short three-frame window.
    """
    manifest = read(MANIFEST)
    seed = read(ROUTES / seed_name / "boxes.json")["frames"]
    factories = {
        "mil": cv2.TrackerMIL_create,
        "dasiam": cv2.TrackerDaSiamRPN_create,
    }
    if tracker_name not in factories:
        raise SystemExit(f"unknown tracker {tracker_name}; choose from {sorted(factories)}")
    factory = factories[tracker_name]
    paths = paths_by_asset()
    wanted: dict[str, dict[int, dict]] = {}
    for record in manifest["frames"]:
        wanted.setdefault(record["asset_id"], {})[record["frame_index"]] = record
    started = time.time()
    per_frame = {}
    for asset_id, records in sorted(wanted.items()):
        decoder = Decoder(paths[asset_id])
        decoded = [frame for frame in decoder]
        last = len(decoded) - 1
        seeded = sorted(records)
        candidates = seed.get(f"{asset_id}:{seeded[0]}") or []
        if not candidates:
            for index in seeded:
                per_frame[f"{asset_id}:{index}"] = []
            continue
        best = max(candidates, key=lambda b: b["score"])
        x1, y1, x2, y2 = best["bbox_xyxy"]
        height, width = decoded[seeded[0]].image.shape[:2]
        tracker = factory()
        tracker.init(decoded[seeded[0]].image, (int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
        per_frame[f"{asset_id}:{seeded[0]}"] = [dict(best)]
        for index in range(seeded[0] + 1, last + 1):
            ok, raw = tracker.update(decoded[index].image)
            if index not in records:
                continue
            if not ok:
                per_frame[f"{asset_id}:{index}"] = []
                continue
            x, y, w, h = raw
            per_frame[f"{asset_id}:{index}"] = [
                boxed([x, y, x + w, y + h], width, height, best["score"], best["label"])
            ]
    save_route(
        f"track-{tracker_name}",
        read(ROUTES / seed_name / "boxes.json")["query"],
        per_frame,
        time.time() - started,
        f"seeded from {seed_name} box on the first sampled frame, propagated with OpenCV "
        f"{tracker_name.upper()} across every decoded frame of the clip",
    )


def import_agent(input_path: Path) -> None:
    """Bind an agent-written box file to the frozen frame manifest."""
    manifest = read(MANIFEST)
    keys = {f"{record['asset_id']}:{record['frame_index']}" for record in manifest["frames"]}
    hashes = {f"{r['asset_id']}:{r['frame_index']}": r["sha256"] for r in manifest["frames"]}
    payload = read(input_path)
    if payload.get("schema_version") != 1:
        raise SystemExit("agent box file must declare schema_version 1")
    frames = {}
    for entry in payload["frames"]:
        key = f"{entry['asset_id']}:{entry['frame_index']}"
        if key not in keys:
            raise SystemExit(f"agent box file cites a frame outside the frozen manifest: {key}")
        if entry.get("sha256") != hashes[key]:
            raise SystemExit(f"agent box file was produced from a different image: {key}")
        frames[key] = entry["boxes"]
    started = payload.get("seconds", 0.0)
    save_route(
        "agent",
        payload.get("query", DEFAULT_TEXT),
        frames,
        float(started),
        f"annotating agent, {payload.get('annotator', 'unnamed')}, "
        f"{len(frames)} of {len(keys)} frames",
    )


def iou(first: list, second: list) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    width = min(ax2, bx2) - max(ax1, bx1)
    height = min(ay2, by2) - max(ay1, by1)
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - overlap
    return overlap / union if union > 0 else 0.0


def score() -> None:
    manifest = read(MANIFEST)
    sizes = {
        f"{r['asset_id']}:{r['frame_index']}": (r["width"], r["height"]) for r in manifest["frames"]
    }
    window_of = {(r["asset_id"], r["frame_index"]): r["window_start"] for r in manifest["frames"]}
    routes = sorted(
        path
        for path in (ROUTES.iterdir() if ROUTES.is_dir() else [])
        if (path / "boxes.json").is_file()
    )
    if not routes:
        raise SystemExit("no routes to score; run a route first")
    scored = {}
    for folder in routes:
        document = read(folder / "boxes.json")
        frames = document["frames"]
        with_box = [k for k, boxes in frames.items() if boxes]
        areas, aspects, inside = [], [], 0
        boxes_total = 0
        for key, boxes in frames.items():
            width, height = sizes[key]
            for entry in boxes:
                x1, y1, x2, y2 = entry["bbox_xyxy"]
                boxes_total += 1
                if 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height:
                    inside += 1
                area = (x2 - x1) * (y2 - y1) / (width * height)
                areas.append(area)
                aspects.append((y2 - y1) / max(1e-6, x2 - x1))
        stability = []
        by_window: dict[tuple[str, int], list] = {}
        for key in frames:
            asset_id, index = key.split(":")
            by_window.setdefault((asset_id, window_of[(asset_id, int(index))]), []).append(
                int(index)
            )
        for (asset_id, _), indices in by_window.items():
            indices.sort()
            for previous, current in zip(indices, indices[1:]):
                before = frames.get(f"{asset_id}:{previous}") or []
                after = frames.get(f"{asset_id}:{current}") or []
                if before and after:
                    stability.append(iou(before[0]["bbox_xyxy"], after[0]["bbox_xyxy"]))
        scored[folder.name] = {
            "frames": len(frames),
            "coverage": round(len(with_box) / len(frames), 3),
            "boxes": boxes_total,
            "boxes_per_frame": round(boxes_total / len(frames), 2),
            "inside_image": round(inside / boxes_total, 3) if boxes_total else None,
            "median_area_fraction": round(statistics.median(areas), 3) if areas else None,
            "median_aspect": round(statistics.median(aspects), 2) if aspects else None,
            "temporal_iou": round(statistics.median(stability), 3) if stability else None,
            "seconds": document.get("seconds"),
            "seconds_per_frame": round((document.get("seconds") or 0) / len(frames), 2),
        }
    agreements = {}
    names = sorted(scored)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            pairs = []
            a = read(ROUTES / first / "boxes.json")["frames"]
            b = read(ROUTES / second / "boxes.json")["frames"]
            for key in set(a) & set(b):
                if a[key] and b[key]:
                    pairs.append(iou(a[key][0]["bbox_xyxy"], b[key][0]["bbox_xyxy"]))
            if pairs:
                agreements[f"{first} vs {second}"] = {
                    "frames": len(pairs),
                    "median_iou": round(statistics.median(pairs), 3),
                }
    report = {
        "schema_version": 1,
        "pilot_frames": len(manifest["frames"]),
        "clips": manifest["clips"],
        "routes": scored,
        "cross_route": agreements,
        "caveat": "No ground truth exists for these frames; every number is agreement or "
        "self-consistency, never accuracy. Agent route frames were judged by eye.",
    }
    write(PILOT / "report.json", report)
    print(f"pilot frames {report['pilot_frames']} over {len(manifest['clips'])} clips")
    header = f"{'route':<14}{'cover':>7}{'box/fr':>8}{'area':>7}{'aspect':>8}{'temporal':>10}{'s/frame':>9}{'in-image':>10}"
    print(header)
    for name, row in scored.items():
        print(
            f"{name:<14}{row['coverage']:>7}{row['boxes_per_frame']:>8}"
            f"{row['median_area_fraction'] or 0:>7}{row['median_aspect'] or 0:>8}"
            f"{row['temporal_iou'] or 0:>10}{row['seconds_per_frame']:>9}{row['inside_image'] or 0:>10}"
        )
    for pair, row in agreements.items():
        print(f"  {pair}: median IoU {row['median_iou']} over {row['frames']} frames")
    print(f"report -> {(PILOT / 'report.json').relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sampler = commands.add_parser("sample")
    sampler.add_argument("--force", action="store_true")
    owl = commands.add_parser("run-owlv2")
    owl.add_argument("--text", default=DEFAULT_TEXT)
    owl.add_argument("--threshold", type=float, default=0.01)
    owl.add_argument("--max-boxes", type=int, default=5)
    track = commands.add_parser("run-track")
    track.add_argument("--seed", default="owlv2")
    track.add_argument("--tracker", default="mil")
    agent = commands.add_parser("import-agent")
    agent.add_argument("--input", type=Path, required=True)
    commands.add_parser("score")
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.force)
    elif args.command == "run-owlv2":
        run_owlv2(args.text, args.threshold, args.max_boxes)
    elif args.command == "run-track":
        run_track(args.seed, args.tracker)
    elif args.command == "import-agent":
        import_agent(args.input)
    elif args.command == "score":
        score()


if __name__ == "__main__":
    main()
