"""Measure candidate annotation routes on a fixed pilot frame set.

Nothing here writes dataset labels. It samples frames, runs one named route over them and
scores the result, so a route is chosen from measurement rather than from a guess. Follows
the aerial review-automation discipline: frozen inputs, one artifact per run, route output
kept separate from labels, and no claim of accuracy where no ground truth exists.

    uv run --no-sync python tools/annotate/pilot.py sample
    uv run --no-sync --with 'transformers>=4.57,<5' python tools/annotate/pilot.py run-owlv2
    uv run --no-sync python tools/annotate/pilot.py run-track --seed owlv2
    uv run --no-sync python tools/annotate/pilot.py import-agent --input tools/annotate/evidence/agent-boxes.json
    uv run --no-sync python tools/annotate/pilot.py run-hybrid
    uv run --no-sync python tools/annotate/pilot.py score

The agent evidence supplies hybrid seeds at window starts and separate comparisons on window
interiors. Both routes use the SHA-256 of each sampled image to identify the reviewed input.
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
AGENT_EVIDENCE = ROOT / "tools" / "annotate" / "evidence" / "agent-boxes.json"
HYBRID_MAX_WIDTH = 640
AGREEMENT_IOU = 0.5
MIN_AGREEMENT = 0.8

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


def save_route(
    name: str,
    text: str,
    per_frame: dict,
    seconds: float | None,
    notes: str,
    *,
    diagnostics: dict | None = None,
) -> None:
    run = ROUTES / name
    write(
        run / "boxes.json",
        {
            "schema_version": 1,
            "route": name,
            "query": text,
            "notes": notes,
            "frames_scored": len(per_frame),
            "seconds": round(seconds, 1) if seconds is not None else None,
            "frames": per_frame,
            **({"diagnostics": diagnostics} if diagnostics is not None else {}),
        },
    )
    print(
        f"{name}: {len(per_frame)} frames -> {(run / 'boxes.json').relative_to(ROOT)}"
        + (f" ({seconds:.1f}s)" if seconds is not None else "")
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


def frame_key(record: dict) -> str:
    return f"{record['asset_id']}:{record['frame_index']}"


def load_agent(input_path: Path, manifest: dict) -> tuple[dict, dict]:
    records = {frame_key(record): record for record in manifest["frames"]}
    payload = read(input_path)
    if payload.get("schema_version") != 1:
        raise SystemExit("agent box file must declare schema_version 1")
    frames = {}
    for entry in payload["frames"]:
        key = frame_key(entry)
        if key not in records:
            raise SystemExit(f"agent box file cites a frame outside the frozen manifest: {key}")
        if key in frames:
            raise SystemExit(f"agent box file repeats a reference: {key}")
        record = records[key]
        if entry.get("sha256") != record["sha256"]:
            raise SystemExit(f"agent box file was produced from a different image: {key}")
        boxes = entry["boxes"]
        review = entry.get("review", "visible" if boxes else "no_visible_octopus")
        if review not in {"visible", "no_visible_octopus", "uncertain"} or (
            (review == "visible") != bool(boxes)
        ):
            raise SystemExit(f"agent review status and boxes disagree: {key}")
        for box in boxes:
            x1, y1, x2, y2 = box["bbox_xyxy"]
            if not (0 <= x1 < x2 <= record["width"] and 0 <= y1 < y2 <= record["height"]):
                raise SystemExit(f"agent box is outside the frozen frame: {key}")
        frames[key] = {**entry, "review": review}
    return payload, frames


def import_agent(input_path: Path) -> None:
    """Bind an agent-written box file to the frozen frame manifest."""
    manifest = read(MANIFEST)
    payload, frames = load_agent(input_path, manifest)
    save_route(
        "agent",
        payload.get("query", DEFAULT_TEXT),
        {key: entry["boxes"] for key, entry in frames.items()},
        payload.get("seconds") or None,
        f"annotating agent, {payload.get('annotator', 'unnamed')}, "
        f"{len(frames)} of {len(manifest['frames'])} frames",
    )


def review_agreement(predictions: dict, references: dict) -> dict:
    overlaps = []
    negatives = false_boxes = uncertain = 0
    for key in predictions.keys() & references.keys():
        prediction = predictions[key]
        reference = references[key]
        if reference["review"] == "uncertain":
            uncertain += 1
        elif reference["boxes"]:
            overlaps.append(
                iou(prediction[0]["bbox_xyxy"], reference["boxes"][0]["bbox_xyxy"])
                if prediction
                else 0.0
            )
        else:
            negatives += 1
            false_boxes += bool(prediction)
    passing = sum(overlap >= AGREEMENT_IOU for overlap in overlaps)
    return {
        "positive_references": len(overlaps),
        "median_iou": round(statistics.median(overlaps), 3) if overlaps else None,
        "positive_references_at_min_iou": passing,
        "positive_agreement": round(passing / len(overlaps), 3) if overlaps else None,
        "meets_min_agreement": bool(overlaps) and passing / len(overlaps) >= MIN_AGREEMENT,
        "negative_references": negatives,
        "negative_references_with_box": false_boxes,
        "uncertain_references": uncertain,
    }


def run_hybrid(agent_path: Path) -> None:
    """Track every decoded frame until the next reviewed window start, then re-anchor."""
    started = time.perf_counter()
    manifest = read(MANIFEST)
    payload, references = load_agent(agent_path, manifest)
    paths = paths_by_asset()
    sampled: dict[str, dict[int, dict]] = {}
    anchors = {}
    for record in manifest["frames"]:
        key = frame_key(record)
        sampled.setdefault(record["asset_id"], {})[record["frame_index"]] = record
        if record["frame_index"] == record["window_start"]:
            if key not in references:
                raise SystemExit(f"hybrid needs agent review at every window start: {key}")
            boxes = references[key]["boxes"]
            if len(boxes) > 1:
                raise SystemExit(f"hybrid needs at most one anchor box per frame: {key}")
            anchors[key] = boxes
        if key in references and sha256(ROOT / record["path"]) != record["sha256"]:
            raise SystemExit(f"sampled image does not match the frozen manifest: {key}")
    cv2.setNumThreads(1)
    per_frame, interiors, before_reset = {}, {}, {}
    for asset_id, records in sampled.items():
        tracker = seed = None
        first_index, final_index = min(records), max(records)
        print(f"  hybrid tracking {asset_id}", flush=True)
        for frame in Decoder(paths[asset_id]):
            record = records.get(frame.index)
            if tracker is None and record is None:
                continue
            height, width = frame.image.shape[:2]
            scale = min(1.0, HYBRID_MAX_WIDTH / width)
            tracker_width, tracker_height = round(width * scale), round(height * scale)
            image = cv2.resize(
                frame.image, (tracker_width, tracker_height), interpolation=cv2.INTER_AREA
            )
            scale_x, scale_y = tracker_width / width, tracker_height / height
            prediction = []
            if tracker is not None and seed is not None:
                ok, (x, y, w, h) = tracker.update(image)
                if ok and record is not None:
                    box = boxed(
                        [x / scale_x, y / scale_y, (x + w) / scale_x, (y + h) / scale_y],
                        width,
                        height,
                        seed["score"],
                        seed["label"],
                    )
                    x1, y1, x2, y2 = box["bbox_xyxy"]
                    if x1 < x2 and y1 < y2:
                        prediction = [box]
            if record is None:
                continue
            key = frame_key(record)
            if key in anchors:
                if frame.index != first_index:
                    before_reset[key] = prediction
                tracker = seed = None
                if anchors[key]:
                    seed = anchors[key][0]
                    x1, y1, x2, y2 = seed["bbox_xyxy"]
                    left, top = int(x1 * scale_x), int(y1 * scale_y)
                    right, bottom = round(x2 * scale_x), round(y2 * scale_y)
                    tracker = cv2.TrackerMIL_create()
                    tracker.init(image, (left, top, max(1, right - left), max(1, bottom - top)))
                per_frame[key] = anchors[key]
            else:
                interiors[key] = per_frame[key] = prediction
            if frame.index == final_index:
                break
        else:
            raise SystemExit(f"video ended before frozen frame {asset_id}:{final_index}")

    save_route(
        "hybrid",
        payload.get("query", DEFAULT_TEXT),
        per_frame,
        time.perf_counter() - started,
        f"Agent window-start review and OpenCV {cv2.__version__} MIL on every intervening "
        f"decoded frame (maximum width {HYBRID_MAX_WIDTH}px, one OpenCV thread). "
        "Wall time includes evidence checks, decode and tracking. Agent review time is unavailable.",
        diagnostics={
            "manifest_sha256": sha256(MANIFEST),
            "agent_evidence_sha256": sha256(agent_path),
            "window_starts_reviewed": len(anchors),
            "window_starts_seeded": sum(bool(boxes) for boxes in anchors.values()),
            "min_iou": AGREEMENT_IOU,
            "min_positive_agreement": MIN_AGREEMENT,
            "interiors": review_agreement(interiors, references),
            "before_reset": review_agreement(before_reset, references),
        },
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
    documents = {folder.name: read(folder / "boxes.json") for folder in routes}
    scored = {}
    for name, document in documents.items():
        frames = document["frames"]
        if name == "hybrid" and (
            set(frames) != set(sizes)
            or document["diagnostics"]["manifest_sha256"] != sha256(MANIFEST)
        ):
            raise SystemExit("hybrid output does not match the frozen frame cohort")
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
        scored[name] = {
            "frames": len(frames),
            "coverage": round(len(with_box) / len(frames), 3),
            "boxes": boxes_total,
            "boxes_per_frame": round(boxes_total / len(frames), 2),
            "inside_image": round(inside / boxes_total, 3) if boxes_total else None,
            "median_area_fraction": round(statistics.median(areas), 3) if areas else None,
            "median_aspect": round(statistics.median(aspects), 2) if aspects else None,
            "temporal_iou": round(statistics.median(stability), 3) if stability else None,
            "seconds": document.get("seconds"),
            "seconds_per_frame": (
                round(document["seconds"] / len(frames), 2)
                if document.get("seconds") is not None
                else None
            ),
        }
        if name == "hybrid":
            scored[name]["diagnostics"] = document["diagnostics"]
            scored[name]["notes"] = document["notes"]
    agreements = {}
    names = sorted(scored)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            pairs = []
            a = documents[first]["frames"]
            b = documents[second]["frames"]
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
        timing = row["seconds_per_frame"] if row["seconds_per_frame"] is not None else "—"
        print(
            f"{name:<14}{row['coverage']:>7}{row['boxes_per_frame']:>8}"
            f"{row['median_area_fraction'] or 0:>7}{row['median_aspect'] or 0:>8}"
            f"{row['temporal_iou'] or 0:>10}{timing:>9}{row['inside_image'] or 0:>10}"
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
    hybrid = commands.add_parser("run-hybrid")
    hybrid.add_argument("--agent", type=Path, default=AGENT_EVIDENCE)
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
    elif args.command == "run-hybrid":
        run_hybrid(args.agent)
    elif args.command == "score":
        score()


if __name__ == "__main__":
    main()
