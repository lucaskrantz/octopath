"""Reconcile T-047's two 1080p discovery exports against MP4 packet timestamps."""

import argparse
import math
from fractions import Fraction
from pathlib import Path

import av

from octopus.harvest import SEGMENT_DEFAULTS, HarvestQueue
from octopus.io import checksum, fingerprint, read_json, write_json

PACK = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(queue, jobs, source, prior_scenes):
    digest = source["media_sha256"]
    path = queue.source_path(digest)
    # Both pilot MP4 files have one timestamped packet per frame, in decode order.
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        base = stream.time_base
        pts = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
        check(pts[0] == 0 and len(set(pts)) == len(pts), "unexpected packet timeline")
        pts.append(stream.duration)
    times = [float(t * base) for t in pts]
    (parent,) = [
        j
        for j in jobs
        if j["stage"] == "segment"
        and j["source"] == digest
        and j["inputs"] in ({}, SEGMENT_DEFAULTS)
    ]
    check(parent["state"] == "done", "segmentation incomplete")
    evidence = parent["evidence"]
    index = Path(evidence["index"])
    check(checksum(index) == evidence["index_sha256"], "index hash")
    data = read_json(index)
    check(
        data["source"] == digest
        and data["settings"] == SEGMENT_DEFAULTS
        and data["input_sha256"] == fingerprint([digest, SEGMENT_DEFAULTS]),
        "wrong input",
    )
    check(data["start_s"] == 0 and data["end_s"] == times[-1], "source extent")
    edge_frames = set()
    cursor = 0
    for scene in data["scenes"]:
        first, last = scene["first_frame"], scene["last_frame"]
        check(
            first == cursor
            and last >= first
            and (scene["start_s"], scene["end_s"]) == (times[first], times[last + 1]),
            "scene coverage",
        )
        edge_frames.update((first, last))
        cursor = last + 1
    check(cursor == len(pts) - 1, "missing final frame")
    children = [
        j for j in jobs if j["stage"] == "discover" and j["inputs"].get("parent") == parent["id"]
    ]
    inputs = {j["inputs"]["sheet"]: j["inputs"] for j in children}
    check(len(children) == len(inputs) == len(data["sheets"]), "discovery job count")
    previous = -1
    tick = 0
    boundaries = 0
    tiles = 0
    cursor = 0
    for n, page in enumerate(data["sheets"]):
        check(page["start_s"] == cursor == times[page["tiles"][0]["frame"]], "sheet gap")
        cursor = page["end_s"]
        check(
            inputs[n]["start_s"] == page["start_s"]
            and inputs[n]["end_s"] == cursor
            and inputs[n]["index_sha256"] == evidence["index_sha256"],
            "job input",
        )
        check(checksum(index.parent / page["file"]) == page["sha256"], "sheet bytes")
        check(
            0 < len(page["tiles"]) <= 24 and (len(page["tiles"]) == 24 or cursor == times[-1]),
            "page size",
        )
        for tile in page["tiles"]:
            frame = tile["frame"]
            check(
                previous < frame
                and pts[frame] == tile["pts"]
                and Fraction(tile["time_base"]) == base
                and times[frame] == tile["time_s"] < cursor,
                "tile PTS",
            )
            scene = data["scenes"][tile["scene"]]
            check(scene["first_frame"] <= frame <= scene["last_frame"], "scene membership")
            previous = frame
            tiles += 1
            start, end = tile["ticks"]
            check(
                start == tick == math.ceil(pts[frame] * base * 2)
                and end == math.ceil(pts[frame + 1] * base * 2),
                "grid mismatch",
            )
            tick = end
            if frame in edge_frames:
                edge = tile["boundary"]
                check(checksum(index.parent / edge["file"]) == edge["sha256"], "edge bytes")
                edge_frames.remove(frame)
                boundaries += 1
            else:
                check(start < end, "extra tile")
    check(
        not edge_frames
        and cursor == times[-1]
        and tick == data["ticks"] == math.ceil(pts[-1] * base * 2),
        "incomplete coverage",
    )
    prior = [
        row["start_s"]
        for row in prior_scenes
        if row["source_id"] == source["source_id"] and row["scene_index"]
    ]
    detected = [row["start_s"] for row in data["scenes"][1:]]
    unmatched = [t for t in prior if not any(abs(t - u) <= 0.05 for u in detected)]
    return dict(
        prior_cuts=len(prior),
        prior_cuts_without_match_within_50ms=len(unmatched),
        source=source["source_id"],
        sha256=digest,
        frames=len(pts) - 1,
        duration_s=times[-1],
        boundary_frames=boundaries,
        tiles=tiles,
        final_tiles=len(page["tiles"]),
        **{k: v for k, v in evidence.items() if k != "index"},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    queue = HarvestQueue(args.db)
    jobs = queue.status()["jobs"]
    review = read_json(PACK / "review.json")
    sources = review["sources"]
    result = [
        verify(queue, jobs, s, review["scenes"])
        for s in sources
        if s["source_id"].startswith("natgeo-")
    ]
    check(len(result) == 2, "expected both documentaries")
    write_json(args.output, result)
