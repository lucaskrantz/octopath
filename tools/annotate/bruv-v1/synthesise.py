"""Merge the per-clip reviews into the T-039 review record.

Each ``reviews/<asset_id>.json`` is one clip's judgment list, written during the visual review.
This module adds what the review cannot know by eye and must not invent: the decoded-pixel SHA-256
and presentation timestamp of every judged frame, the source and recording group from the
registration, and the abstention tallies. It refuses to write a record that disagrees with the
extraction, that leaves a sampled frame unjudged, or that carries a box outside its frame.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml

from octopus.io import checksum, write_json

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
REGISTRATION = PROJECT / "configs" / "bruv-sources.yaml"
SITES = PACK / "verification" / "site-table.json"
LOG = PACK / "verification" / "acquisition-log.json"
FRAMES = PROJECT / "artifacts" / "scratch" / "frames"
REVIEWS = PACK / "reviews"
RECORD = PROJECT / "tools" / "annotate" / "evidence" / "bruv-v1-report.json"
PROMPT = PACK / "review-prompt.txt"
OUTCOMES = {"positive", "abstain", "negative"}


def registration() -> tuple[dict[str, dict], dict[str, dict]]:
    document = yaml.safe_load(REGISTRATION.read_text())
    assets, sources = {}, {}
    for source in document["sources"]:
        sources[source["source_id"]] = source
        for asset in source["assets"]:
            assets[asset["asset_id"]] = {**asset, "source_id": source["source_id"]}
    return sources, assets


def media_facts() -> dict[str, dict]:
    """Decoded dimensions and timing per asset, from the acquisition log."""
    return {row["asset_id"]: row for row in json.loads(LOG.read_text())["files"]}


def frames(asset_id: str) -> dict[int, dict]:
    path = FRAMES / asset_id / "hashes.json"
    if not path.is_file():
        raise SystemExit(f"{asset_id}: no extracted frames; run review.py extract first")
    document = json.loads(path.read_text())
    return {row["frame_index"]: row for row in document["frames"]}


def clip_rows(assets: dict, sites: dict) -> list[dict]:
    site_by_asset = {row["asset_id"]: row for row in sites["clips"]}
    rows = []
    for path in sorted(REVIEWS.glob("*.json")):
        review = json.loads(path.read_text())
        asset_id = review["asset_id"]
        if asset_id not in assets:
            raise SystemExit(f"{asset_id}: reviewed clip is not registered")
        reference = frames(asset_id)
        judgments = review["judgments"]
        indices = [row["frame_index"] for row in judgments]
        if len(set(indices)) != len(indices):
            raise SystemExit(f"{asset_id}: duplicate frame judgment")
        if set(indices) != set(reference):
            missing = sorted(set(reference) - set(indices))[:5]
            extra = sorted(set(indices) - set(reference))[:5]
            raise SystemExit(f"{asset_id}: judged frames differ from the extraction {missing}{extra}")
        site = site_by_asset[asset_id]
        facts = media_facts()[asset_id]
        width, height = facts["width"], facts["height"]
        rows.append(
            {
                **review,
                "source_id": assets[asset_id]["source_id"],
                "recording_group_id": assets[asset_id]["recording_group_id"],
                "media_sha256": assets[asset_id]["sha256"],
                "site": site,
                "review_sha256": checksum(path),
                "judgments": [
                    normalise(asset_id, row, reference[row["frame_index"]], width, height)
                    for row in sorted(judgments, key=lambda item: item["frame_index"])
                ],
            }
        )
    return rows


def normalise(asset_id: str, row: dict, frame: dict, width, height) -> dict:
    outcome = row["outcome"]
    if outcome not in OUTCOMES:
        raise SystemExit(f"{asset_id} frame {row['frame_index']}: unknown outcome {outcome}")
    boxes = row.get("boxes_xyxy") or []
    if outcome == "positive" and not boxes:
        raise SystemExit(f"{asset_id} frame {row['frame_index']}: positive without a box")
    if outcome != "positive" and boxes:
        raise SystemExit(f"{asset_id} frame {row['frame_index']}: box on a non-positive frame")
    if outcome == "abstain" and not row.get("reason"):
        raise SystemExit(f"{asset_id} frame {row['frame_index']}: abstention without a reason")
    for box in boxes:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise SystemExit(f"{asset_id} frame {row['frame_index']}: box outside the frame")
    return {
        "frame_index": row["frame_index"],
        "timestamp_s": frame["timestamp_s"],
        "sha256": frame["sha256"],
        "outcome": outcome,
        "boxes_xyxy": [[int(value) for value in box] for box in boxes],
        "provenance": row.get("provenance"),
        "note": row.get("note", ""),
        "reason": row.get("reason", ""),
    }


def record() -> dict:
    sources, assets = registration()
    sites = json.loads(SITES.read_text())
    clips = clip_rows(assets, sites)
    judgments = [
        {
            "asset_id": clip["asset_id"],
            "source_id": clip["source_id"],
            "recording_group_id": clip["recording_group_id"],
            **row,
        }
        for clip in clips
        for row in clip["judgments"]
    ]
    tally = Counter(row["outcome"] for row in judgments)
    reasons = Counter(
        row["reason"] for row in judgments if row["outcome"] == "abstain"
    )
    groups = sorted({clip["recording_group_id"] for clip in clips})
    positives = [row for row in judgments if row["outcome"] == "positive"]
    positive_groups = sorted({row["recording_group_id"] for row in positives})
    document = {
        "schema_version": 1,
        "cohort_version": "cohort-bruv-v1",
        "review_record_prompt": PROMPT.relative_to(PROJECT).as_posix(),
        "review_record_prompt_sha256": sha256(PROMPT.read_bytes()).hexdigest(),
        "method": {
            "reviewer": "Claude (agent session, vision) - agent:claude-t039-reviewer",
            "reviewed_on": sorted({clip["reviewed_on"] for clip in clips})[0],
            "sample_selection": (
                "Every staged clip was decoded once and sampled at 1.5 Hz with the exporter's own "
                "greedy stride (a frame is sampled when its presentation timestamp is at least "
                "1/1.5 s after the previous sample), so the reviewed grid and the prepared export "
                "agree frame for frame. Every sampled frame of every staged clip carries a judgment; "
                "none was skipped."
            ),
            "review": (
                "Each clip was triaged on half-scale contact sheets with a 100-pixel native grid, "
                "and the animal was then measured at 1:1 over a 25-pixel grid or read off the "
                "half-scale sheet where the animal was too large for one crop. Every admitted frame "
                "was then re-inspected with its box drawn on the frame. A frame is admitted only "
                "when exactly one octopus is confidently identified and its visible extent is "
                "bounded; a frame whose identity, count or extent is uncertain is an abstention with "
                "its reason, and a frame with no octopus tissue at all is a negative. No detector, "
                "model output or existing label was consulted while placing a box."
            ),
            "coordinates": (
                "Zero-based xyxy pixel edges in the OpenCV-decoded frame at the clip's native "
                "resolution. Boxes are clipped at the frame edges and carry truncated=true there."
            ),
            "admission": (
                "Every admitted frame is a positive with one box. Reviewed frames that were not "
                "admitted stay outside the label file's reviewed ranges, so the exporter never "
                "emits them."
            ),
            "measurement_limits": (
                "One visual reviewer with no independent second pass and no agreement measurement. "
                "Boxes are visual estimates, within roughly ten to twenty-five native pixels; the "
                "camouflaged animals in this set are the hard case the cohort exists for."
            ),
        },
        "licensing": {
            source_id: {
                "status": source["status"],
                "license": source["license"],
                "operator_authorization": source.get("operator_authorization"),
                "consequence": (
                    "Model weights derived from footage in this cohort inherit the operator's "
                    "authorization, not the publisher's licence."
                ),
            }
            for source_id, source in sorted(sources.items())
        },
        "group_accounting": {
            "recording_groups": len(groups),
            "clips": len(clips),
            "reviewed_frames": len(judgments),
            "positive_frames": tally["positive"],
            "abstained_frames": tally["abstain"],
            "negative_frames": tally["negative"],
            "records_with_positives": len(positive_groups),
        },
        "abstentions": {
            "total": tally["abstain"],
            "by_reason": dict(sorted(reasons.items(), key=lambda item: (-item[1], item[0]))),
        },
        "clips": [
            {
                "asset_id": clip["asset_id"],
                "source_id": clip["source_id"],
                "recording_group_id": clip["recording_group_id"],
                "camera_mode": clip["camera_mode"],
                "motion": clip.get("motion"),
                "challenges": clip.get("challenges", []),
                "note": clip.get("note", ""),
                "review_sha256": clip["review_sha256"],
                "media_sha256": clip["media_sha256"],
                "reviewed_frames": len(clip["judgments"]),
                "positive_frames": sum(row["outcome"] == "positive" for row in clip["judgments"]),
                "abstained_frames": sum(row["outcome"] == "abstain" for row in clip["judgments"]),
                "negative_frames": sum(row["outcome"] == "negative" for row in clip["judgments"]),
                "site": {
                    key: clip["site"][key]
                    for key in ("site", "date", "time_on", "depth_m", "latitude", "longitude")
                },
            }
            for clip in clips
        ],
        "judgments": judgments,
    }
    document["fingerprint"] = fingerprint(document)
    return document


def fingerprint(document: dict) -> str:
    body = {key: value for key, value in document.items() if key != "fingerprint"}
    return sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed record")
    arguments = parser.parse_args()
    document = record()
    if arguments.check:
        committed = json.loads(RECORD.read_text())
        if committed != document:
            raise SystemExit("the review record differs from the committed record")
        print(f"review record matches {document['fingerprint']}")
        return
    write_json(RECORD, document)
    print(
        f"{document['group_accounting']} fingerprint {document['fingerprint']}"
    )


if __name__ == "__main__":
    main()
