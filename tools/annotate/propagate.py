"""Run pilot, blind prediction and post-hoc scoring in separate invocations."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2

from octopus.annotation.propagation import BACKEND, advance, gray, propagate
from octopus.annotation.references import Selection
from octopus.io import checksum, read_json, write_json
from octopus.types import iou
from octopus.video.decode import Decoder
from octopus.video.fades import FadeDetector, thumbnail

ROOT = Path(__file__).parent
PILOT = ROOT / "evidence"


def compare(rows):
    scores = [r["iou"] for r in rows if r["iou"] is not None]
    return dict(
        frames=len(rows),
        covered=sum(r["box"] is not None for r in rows),
        positives=len(scores),
        mean_iou=sum(scores) / len(scores) if scores else None,
        passing=sum(v >= 0.5 for v in scores),
        corrections=sum(v < 0.5 for v in scores),
        false_boxes=sum(r["review"] == "no_visible_octopus" and r["box"] is not None for r in rows),
        uncertain=sum(r["review"] == "uncertain" for r in rows),
    )


def pilot(data):
    manifest = read_json(PILOT / "frames.json")
    refs = {
        (r["asset_id"], r["frame_index"]): r
        for r in read_json(PILOT / "agent-boxes.json")["frames"]
    }
    media = {m["asset_id"]: m for m in read_json(data / "manifests/media.json")["media"]}
    rows = []
    stops = Counter()
    resets = 0
    for asset in manifest["clips"]:
        records = {r["frame_index"]: r for r in manifest["frames"] if r["asset_id"] == asset}
        path = data / media[asset]["relative_path"]
        if checksum(path) != media[asset]["sha256"]:
            raise ValueError(asset)
        box = previous = None
        fades = FadeDetector()
        for frame in Decoder(path):
            index = frame.index
            fade = fades.update(thumbnail(frame.image))
            if index < min(records):
                continue
            current = gray(frame.image)
            if box is not None:
                if fade:
                    box, reason = None, "fade"
                else:
                    box, reason = advance(previous, current, box, frame.image.shape[1::-1])
                if reason:
                    stops[reason] += 1
            previous = current
            if index not in records:
                continue
            r = records[index]
            ref = refs.get((asset, index))
            anchor = r["window_start"] == index
            if ref:
                if ref["sha256"] != r["sha256"] or checksum(data.parent / r["path"]) != r["sha256"]:
                    raise ValueError("pilot mismatch")
                target = ref["boxes"][0]["bbox_xyxy"] if ref["boxes"] else None
                if index != min(records):
                    proposal = None if fades.pending else box
                    score = (iou(proposal, target) if proposal else 0.0) if target else None
                    rows.append(
                        dict(
                            asset=asset,
                            frame=index,
                            group="boundary" if anchor else "interior",
                            review=ref["review"],
                            box=proposal,
                            iou=score,
                        )
                    )
                if anchor:
                    resets += 1
                    box = tuple(round(x) for x in target) if target else None
            if index == max(records):
                break
        else:
            raise ValueError("incomplete pilot")
    return dict(
        backend=BACKEND,
        resets=resets,
        stops=stops,
        rows=rows,
        **{k: compare([r for r in rows if r["group"] == k]) for k in ("interior", "boundary")},
    )


def score(predictions, reference):
    result = read_json(predictions)
    truth = read_json(reference)
    if any(result[k] != truth[k] for k in ("selection_sha256", "inputs_sha256")):
        raise ValueError("different window")
    boxes = {r["clip_frame"]: r for r in result["proposals"]}
    rows = []
    for ref in truth["interiors"]:
        index = ref["clip_frame"]
        proposal = boxes.get(index)
        box = proposal["bbox_xyxy"] if proposal else None
        match = proposal and proposal["track_id"] == ref["object"]["track_id"]
        rows.append(
            dict(
                frame=index,
                review="visible",
                box=box,
                iou=iou(box, ref["object"]["bbox_xyxy"]) if match else 0.0,
            )
        )
    return dict(predictions_sha256=checksum(predictions), rows=rows, **compare(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pilot").add_argument("data", type=Path)
    predict = commands.add_parser("predict")
    for name in ("folder", "inputs", "selection"):
        predict.add_argument(name, type=Path)
    evaluate = commands.add_parser("score")
    for name in ("predictions", "reference"):
        evaluate.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use fresh output")
    cv2.setNumThreads(1)
    start = perf_counter()
    if args.command == "pilot":
        report = pilot(args.data)
    elif args.command == "predict":
        report = propagate(
            args.folder, args.inputs, Selection.model_validate(read_json(args.selection))
        )
    else:
        report = score(args.predictions, args.reference)
    print(f"{args.command}: {perf_counter() - start:.3f}s")
    write_json(args.output, report)
