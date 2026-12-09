"""Generate matched, timed review sheets and score the T-011 offline comparison."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from pilot import AGREEMENT_IOU, MIN_AGREEMENT
from sam_pilot import ROUTES, frame_path

from octopus.io import checksum, fingerprint, read_json, write_json
from octopus.types import iou

PROMPT = Path(__file__).with_name("sam-review-prompt.txt")
SAMPLE = (
    ("furvus-bipedal-04", 2),
    ("furvus-bipedal-04", 235),
    ("krake-octopus-vulgaris-im-roten-en-dscf1708", 971),
    ("krake-octopus-vulgaris-im-roten-en-dscf1708", 973),
    ("reef-exit", 120),
    ("reef-exit", 132),
    ("observatory-kelp", 11),
    ("observatory-kelp", 25),
    ("red-sea-camouflage", 18),
    ("red-sea-camouflage", 24),
    ("mimic-reappearance", 14),
    ("mimic-reappearance", 26),
)


def proposals(output, clip_id, route):
    return read_json(output / f"{clip_id}-{route}.json")


def flags(first, second):
    if (first and second and iou(first, second) < AGREEMENT_IOU) or bool(first) != bool(second):
        return "route disagreement"
    return ""


def review_sheets(output, route, batches=range(2)):
    """Render only source pixels, route proposals and review flags."""
    width, height = 490, 310
    review_dir = output / "review"
    for batch in batches:
        sheet = np.full((2 * height, 3 * width, 3), 24, dtype=np.uint8)
        inputs = []
        for slot, (clip_id, index) in enumerate(SAMPLE[batch * 6 : (batch + 1) * 6]):
            path = frame_path(output, clip_id, index)
            image = cv2.imread(str(path))
            h, w = image.shape[:2]
            scale = min((width - 10) / w, (height - 35) / h)
            scaled = cv2.resize(
                image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
            y, x = (slot // 3) * height, (slot % 3) * width
            label = f"{batch * 6 + slot + 1:02} | "
            proposal = None
            if route != "direct":
                pair = [
                    proposals(output, clip_id, name)["proposals"][str(index)] for name in ROUTES
                ]
                proposal = pair[ROUTES.index(route)]
                box = proposal["box"]
                label += "box" if box else "no proposal"
                if box:
                    x1, y1, x2, y2 = (round(value * scale) for value in box)
                    cv2.rectangle(scaled, (x1, y1), (x2, y2), (60, 236, 250), 2)
                if proposal["components"] > 1:
                    label += " | fragmented"
                disagreement = flags(pair[0]["box"], pair[1]["box"])
                if disagreement:
                    label += " | " + disagreement
            else:
                label += "direct review"
            cv2.putText(
                sheet, label, (x + 5, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1
            )
            sh, sw = scaled.shape[:2]
            sheet[y + 35 : y + 35 + sh, x + 5 : x + 5 + sw] = scaled
            inputs.append(
                {
                    "clip": clip_id,
                    "index": index,
                    "image_sha256": checksum(path),
                    "panel_image_xywh": [x + 5, y + 35, sw, sh],
                    "source_dimensions": [w, h],
                    "proposal": proposal,
                }
            )
        review_dir.mkdir(parents=True, exist_ok=True)
        path = review_dir / f"{route}-{batch + 1}.png"
        if not cv2.imwrite(str(path), sheet):
            raise OSError(f"could not write {path}")
        write_json(
            path.with_suffix(".json"), {"route": route, "sha256": checksum(path), "inputs": inputs}
        )


def metrics(items):
    overlaps, negatives, uncertain, skipped = [], 0, 0, 0
    false_boxes = uncertain_boxes = unknown = 0
    for reference, box, abstained in items:
        skipped += abstained
        if reference["status"] == "visible":
            overlaps.append(iou(box, reference["box"]) if box else 0.0)
        elif reference["status"] == "no_visible_octopus":
            negatives += 1
            false_boxes += box is not None
        elif reference["status"] == "uncertain":
            uncertain += 1
            uncertain_boxes += box is not None
        else:
            unknown += 1
    passing = sum(value >= AGREEMENT_IOU for value in overlaps)
    return {
        "frames": len(items),
        "positive": len(overlaps),
        "iou50": passing,
        "fraction_at_iou50": passing / len(overlaps) if overlaps else None,
        "median_iou": statistics.median(overlaps) if overlaps else None,
        "passes_rule": bool(overlaps) and passing / len(overlaps) >= MIN_AGREEMENT,
        "negatives": negatives,
        "false_boxes_on_negatives": false_boxes,
        "uncertain": uncertain,
        "boxes_on_uncertain": uncertain_boxes,
        "without_reference": unknown,
        "abstentions": skipped,
    }


def targets(clip):
    anchors = {int(key) for key in clip["anchors"]}
    return {
        row["index"]: ("boundary" if row["index"] in anchors else "interior", row)
        for row in clip["frames"]
        if row["frozen"] and row["index"] != min(anchors)
    }


def recovery(clip, items):
    by_index = {idx: (reference, box) for idx, reference, box in items}
    times = {row["index"]: row["timestamp_s"] for row in clip["frames"]}
    events = []
    for lo, hi in clip.get("recovery", []):
        first_anchor = min((int(i) for i in clip["anchors"] if lo <= int(i) <= hi), default=hi + 1)
        check = range(lo, first_anchor)
        hits = [
            idx
            for idx in check
            if idx in by_index
            and by_index[idx][1]
            and by_index[idx][0]["status"] == "visible"
            and iou(by_index[idx][1], by_index[idx][0]["box"]) >= AGREEMENT_IOU
        ]
        first = hits[0] if hits else None
        events.append(
            {
                "clip": clip["id"],
                "source_start": lo + clip["source_first"],
                "source_last_before_reanchor": first_anchor - 1 + clip["source_first"],
                "frames_with_review": sum(idx in by_index for idx in check),
                "iou50": len(hits),
                "first_iou50_source_frame": (
                    first + clip["source_first"] if first is not None else None
                ),
                "seconds_from_start": times[first] - times[lo] if first is not None else None,
            }
        )
    return events


def machine_scores(output, clips, route, run):
    buckets = {
        name: {"boundary": [], "interior": [], "unreferenced": [], "unprompted": []}
        for name in ("pilot", "field")
    }
    details, events = [], []
    counters = {cohort: Counter() for cohort in buckets}
    for clip in clips:
        raw = proposals(output, clip["id"], route)
        eligible = targets(clip)
        shared = {
            str(prompt["index"]): {"status": prompt["status"], "box": prompt["box"]}
            for prompt in raw["prompts"]
            if prompt["kind"] == "reviewed_anchor"
        }
        if shared != clip["anchors"]:
            raise ValueError(f"{clip['id']}: route used different reviewed anchors")
        anchor_indices = tuple(map(int, shared))
        counts = counters[clip["cohort"]]
        recovered = []
        if set(map(int, raw["proposals"])) != set(eligible):
            raise ValueError(f"{clip['id']}: route is missing held-out targets")
        for index, (category, row) in eligible.items():
            proposal = raw["proposals"][str(index)]
            anchor = proposal["segment_anchor"]
            expected_anchor = max(prior for prior in anchor_indices if prior < index)
            if (anchor is None and proposal["box"]) or (
                anchor is not None and anchor != expected_anchor
            ):
                raise ValueError(
                    f"{clip['id']}:{index}: expected a prediction from the prior anchor"
                )
            if category == "boundary" and proposal["detector_prompt_on_frame"]:
                raise ValueError(f"{clip['id']}:{index}: boundary has an on-frame detector prompt")
            reference = row["reference"] or {"status": "unreferenced", "box": None}
            box = proposal["box"]
            entry = (reference, box, box is None)
            bucket = buckets[clip["cohort"]]
            bucket[category if row["reference"] else "unreferenced"].append(entry)
            if (
                category == "interior"
                and row["reference"]
                and not proposal["detector_prompt_on_frame"]
            ):
                bucket["unprompted"].append(entry)
            recovered.append((index, reference, box))
            counts["scored_frame_proposals"] += box is not None
            counts["fragmented"] += proposal["components"] > 1
            counts["detector_prompts_on_scored_frames"] += proposal["detector_prompt_on_frame"]
        counts["frozen_frames_loaded"] += sum(row["frozen"] for row in clip["frames"])
        counts["model_input_frames"] += len(clip["frames"])
        counts["initial_anchors_excluded"] += 1
        counts["detector_candidate_frames"] += raw["detector_candidate_frames"]
        counts["detector_prompts"] += sum(p["kind"] == "specialist" for p in raw["prompts"])
        counts["model_seconds"] += raw["seconds"]
        counts["prepare_seconds"] += clip["prepare_seconds"]
        details.append(
            {
                "clip": clip["id"],
                "cohort": clip["cohort"],
                "source_first": clip.get("source_first", 0),
                "media_sha256": clip["media_sha256"],
                "reference_sha256": clip["reference_sha256"],
                "anchor_evidence_sha256": clip.get("anchor_sha256", clip["reference_sha256"]),
                "proposals_fingerprint": fingerprint(raw["proposals"]),
                "prompts": raw["prompts"],
                "model_seconds": raw["seconds"],
            }
        )
        events.extend(recovery(clip, recovered))
    setup = run["setup_seconds"]["sam"]
    if route == "specialist":
        setup += run["setup_seconds"]["detector"]
    return {
        "cohorts": {
            name: {
                **{category: metrics(items) for category, items in sets.items()},
                **counters[name],
                "meets_both_sets": all(
                    metrics(sets[k])["passes_rule"] for k in ("interior", "boundary")
                ),
            }
            for name, sets in buckets.items()
        },
        "recovery_before_reviewed_reset": events,
        "clips": details,
        "setup_seconds": setup,
        "total_inference_wall_seconds": setup
        + sum(c["prepare_seconds"] + c["model_seconds"] for c in counters.values()),
    }


def timing_scores(output, clips, recordings):
    if recordings["prompt_sha256"] != checksum(PROMPT):
        raise ValueError("timed review used a different prompt")
    by_clip = {clip["id"]: clip for clip in clips}
    reports = {}
    for route in ("direct", *ROUTES):
        sets = {cohort: {"boundary": [], "interior": []} for cohort in ("pilot", "field")}
        actions = Counter()
        reviewed_items = {key: [] for key in by_clip}
        seconds = 0.0
        batches = recordings["routes"][route]
        if len(batches) != 2:
            raise ValueError("each route requires two timed sheets")
        for batch, record in enumerate(batches, start=1):
            sheet_path = output / f"review/{route}-{batch}"
            sheet = read_json(sheet_path.with_suffix(".json"))
            if (
                record["sheet_sha256"] != sheet["sha256"]
                or checksum(sheet_path.with_suffix(".png")) != sheet["sha256"]
            ):
                raise ValueError("timed review referenced a different contact sheet")
            if [(row["clip"], row["index"]) for row in sheet["inputs"]] != list(
                SAMPLE[(batch - 1) * 6 : batch * 6]
            ):
                raise ValueError("timed review sheet does not match the fixed sample")
            supplied_inputs = [
                {key: row[key] for key in ("clip", "index", "image_sha256", "proposal")}
                for row in sheet["inputs"]
            ]
            if record["inputs"] != supplied_inputs:
                raise ValueError("timed review input evidence differs from the rendered sheet")
            start = datetime.fromisoformat(record["started_at"])
            end = datetime.fromisoformat(record["ended_at"])
            elapsed = (end - start).total_seconds()
            if elapsed <= 0:
                raise ValueError("review requires positive elapsed wall time")
            seconds += elapsed
            for row, response in zip(sheet["inputs"], record["responses"], strict=True):
                clip = by_clip[row["clip"]]
                category, frame = targets(clip)[row["index"]]
                reference = frame["reference"]
                if reference is None:
                    raise ValueError("timed sample must have a reference judgment")
                action = response["action"]
                if action == "accept":
                    if not row["proposal"] or not row["proposal"]["box"]:
                        raise ValueError("accept requires an actual box proposal")
                    box = row["proposal"]["box"]
                elif action == "box":
                    box = response["box"]
                    w, h = row["source_dimensions"]
                    x1, y1, x2, y2 = box
                    if not all(map(math.isfinite, box)) or not (
                        0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
                    ):
                        raise ValueError("reviewed box extends beyond the source image")
                elif action in {"negative", "abstain"}:
                    box = None
                else:
                    raise ValueError(f"unknown review action: {action}")
                actions[action] += 1
                sets[clip["cohort"]][category].append((reference, box, action == "abstain"))
                reviewed_items[clip["id"]].append((row["index"], reference, box))
        if sum(actions.values()) != len(SAMPLE):
            raise ValueError("every route must review the same sample")
        reports[route] = {
            "review_seconds": seconds,
            "actions": actions,
            "matched_sample": metrics(
                [
                    item
                    for categories in sets.values()
                    for series in categories.values()
                    for item in series
                ]
            ),
            "cohorts": {
                cohort: {key: metrics(items) for key, items in categories.items()}
                for cohort, categories in sets.items()
            },
            "recovery_samples": [
                event
                for clip in clips
                for event in recovery(clip, reviewed_items[clip["id"]])
                if event["frames_with_review"]
            ],
        }
    return reports


def review_flags(output, clips):
    result = {}
    for clip in clips:
        clip_id = clip["id"]
        left, right = [proposals(output, clip_id, route)["proposals"] for route in ROUTES]
        result[clip_id] = {
            "route_disagreement": [
                int(key) for key in left if flags(left[key]["box"], right[key]["box"])
            ],
            "fragmented": {
                route: [int(key) for key, row in rows.items() if row["components"] > 1]
                for route, rows in zip(ROUTES, (left, right), strict=True)
            },
        }
    return result


def score(output, timed, report):
    index = read_json(output / "inputs.json")
    run = read_json(output / "run.json")
    clips = index["clips"]
    timing = timing_scores(output, clips, read_json(timed))
    routes = {route: machine_scores(output, clips, route, run) for route in ROUTES}
    for route, result in routes.items():
        timing[route]["wall_seconds_including_full_cohort_inference"] = (
            result["total_inference_wall_seconds"] + timing[route]["review_seconds"]
        )
    timing["direct"]["wall_seconds"] = timing["direct"]["review_seconds"]
    write_json(
        report,
        {
            "schema_version": 1,
            **run,
            "fingerprints": index["fingerprints"],
            "rule": {"iou": AGREEMENT_IOU, "required_fraction_in_each_set": MIN_AGREEMENT},
            "routes": routes,
            "review_flags": review_flags(output, clips),
            "timed_review": timing,
            "timed_review_sha256": checksum(timed),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sheets = sub.add_parser("sheets")
    sheets.add_argument("--route", choices=("direct", *ROUTES), required=True)
    sheets.add_argument("--batch", type=int, choices=(1, 2))
    report = sub.add_parser("score")
    report.add_argument("--timed", type=Path, required=True)
    report.add_argument("--report", type=Path, required=True)
    for command in (sheets, report):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sheets":
        batches = range(2) if args.batch is None else (args.batch - 1,)
        review_sheets(args.output, args.route, batches)
    else:
        score(args.output, args.timed, args.report)


if __name__ == "__main__":
    main()
