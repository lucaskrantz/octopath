"""Re-derive the T-039 cohort's rights, group-isolation and duplicate audits.

The duplicate audit compares every admitted cohort frame with every decoded frame of the frozen
field-v1 and field-v2 benchmarks: exact decoded-pixel SHA-256 first, then the project's 64-bit DCT
perceptual hash. The benchmark media is read from the acquired corpus manifest at ``--corpus``.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2

from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.manifest import load_manifest
from octopus.io import dataset_path, read_json, write_json
from octopus.video.decode import Decoder

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
RECORD = PROJECT / "tools" / "annotate" / "evidence" / "bruv-v1-report.json"
REGISTRATION = PROJECT / "configs" / "bruv-sources.yaml"
HOLDOUT = PACK / "verification" / "holdout.json"
OUT = PACK / "verification"
BENCHMARKS = {
    "field-v1": PROJECT / "tools" / "annotate" / "field-v1" / "verification" / "benchmark.json",
    "field-v2": PROJECT / "tools" / "annotate" / "field-v2" / "verification" / "benchmark.json",
}
PILOT_GROUP = "furvus-tci-ethogram-pilot"
NEAR_DUPLICATE_BITS = 5


def cohort_frames(record: dict) -> dict[str, list[dict]]:
    frames: dict[str, list[dict]] = {}
    for row in record["judgments"]:
        if row["outcome"] == "positive":
            frames.setdefault(row["asset_id"], []).append(row)
    return {asset: sorted(rows, key=lambda row: row["frame_index"]) for asset, rows in frames.items()}


def corpus_asset(corpus: Path, asset_id: str):
    _, media = load_manifest(corpus)
    for asset in media:
        if asset.asset_id == asset_id:
            return asset
    raise ValueError(f"{asset_id}: not in the corpus manifest at {corpus}")


def benchmark_frames(corpus: Path, path: Path) -> list[dict]:
    """Every decoded frame of every clip in a frozen benchmark, with its two hashes."""
    benchmark = read_json(path)
    rows = []
    for clip in benchmark["clips"]:
        asset = corpus_asset(corpus, clip["source_asset"])
        media = dataset_path(corpus, asset.relative_path)
        if sha256(media.read_bytes()).hexdigest() != asset.sha256:
            raise ValueError(f"{asset.asset_id}: corpus media differs from its manifest SHA-256")
        for frame in Decoder(media):
            rows.append(
                {
                    "benchmark": path.parent.parent.name,
                    "clip": clip["asset_id"],
                    "recording_group_id": clip["recording_group_id"],
                    "split": clip["split"],
                    "frame_index": frame.index,
                    "sha256": sha256(frame.image.tobytes()).hexdigest(),
                    "perceptual_hash": image_perceptual_hash(frame.image),
                }
            )
    return rows


def duplicate_audit(record: dict, corpus: Path) -> dict:
    admitted = cohort_frames(record)
    cohort, distance_rows = [], []
    for asset_id, rows in sorted(admitted.items()):
        source = RECORD.parent.parent.parent / "data" / "staging"
        del source
        for row in rows:
            path = PROJECT / "artifacts" / "scratch" / "frames" / asset_id / f"{row['frame_index']:08d}.png"
            if not path.is_file():
                path = FRAMES_FALLBACK / asset_id / f"{row['frame_index']:08d}.png"
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"{asset_id} frame {row['frame_index']}: no extracted frame")
            if sha256(image.tobytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"{asset_id} frame {row['frame_index']}: pixels differ from the record")
            cohort.append(
                {
                    "asset_id": asset_id,
                    "recording_group_id": row["recording_group_id"],
                    "frame_index": row["frame_index"],
                    "sha256": row["sha256"],
                    "perceptual_hash": image_perceptual_hash(image),
                }
            )
    field = []
    for name, path in BENCHMARKS.items():
        field.extend(benchmark_frames(corpus, path))
    by_hash = {row["sha256"]: row for row in field}
    exact = [
        {"cohort": [row["asset_id"], row["frame_index"]], "field": [by_hash[row["sha256"]]["clip"], by_hash[row["sha256"]]["frame_index"]]}
        for row in cohort
        if row["sha256"] in by_hash
    ]
    for row in cohort:
        best = min(field, key=lambda other: (row["perceptual_hash"] ^ other["perceptual_hash"]).bit_count())
        distance_rows.append(
            {
                "cohort_asset": row["asset_id"],
                "cohort_frame": row["frame_index"],
                "nearest_benchmark_clip": best["clip"],
                "nearest_benchmark_frame": best["frame_index"],
                "distance_bits": (row["perceptual_hash"] ^ best["perceptual_hash"]).bit_count(),
            }
        )
    distances = sorted(row["distance_bits"] for row in distance_rows)
    return {
        "method": "exact decoded-pixel SHA-256 plus 64-bit DCT perceptual hash, every admitted cohort frame against every decoded benchmark frame",
        "cohort_frames": len(cohort),
        "benchmark_frames": len(field),
        "benchmark_frames_by_set": {
            name: sum(1 for row in field if row["benchmark"] == name) for name in BENCHMARKS
        },
        "exact_matches": len(exact),
        "exact_match_pairs": exact,
        "perceptual_rejection_distance": NEAR_DUPLICATE_BITS,
        "matches_at_or_below_rejection_distance": sum(
            1 for row in distance_rows if row["distance_bits"] <= NEAR_DUPLICATE_BITS
        ),
        "minimum_distance_bits": distances[0],
        "distance_histogram": {
            str(bits): distances.count(bits) for bits in sorted(set(distances))
        },
        "closest_pairs": sorted(distance_rows, key=lambda row: row["distance_bits"])[:5],
    }


def group_isolation(record: dict) -> dict:
    holdout = read_json(HOLDOUT)
    held = set(holdout["held_out_recording_groups"])
    groups = sorted({clip["recording_group_id"] for clip in record["clips"]})
    reserved = {}
    for name, path in BENCHMARKS.items():
        for clip in read_json(path)["clips"]:
            reserved[clip["recording_group_id"]] = f"{name}/{clip['split']}"
    return {
        "cohort_groups": groups,
        "held_out_groups": sorted(held),
        "train_groups": [group for group in groups if group not in held],
        "reserved_benchmark_groups": dict(sorted(reserved.items())),
        "overlap_with_reserved": sorted(set(groups) & set(reserved)),
        "pilot_group": PILOT_GROUP,
        "overlap_with_pilot": PILOT_GROUP in groups,
        "held_out_selection_sha256": holdout["selection_sha256"],
        "held_out_selector": holdout["rule"],
    }


def rights_audit(record: dict) -> dict:
    import yaml

    registration = yaml.safe_load(REGISTRATION.read_text())
    sources = {row["source_id"]: row for row in registration["sources"]}
    rows = []
    for clip in record["clips"]:
        source = sources[clip["source_id"]]
        rows.append(
            {
                "asset_id": clip["asset_id"],
                "source_id": clip["source_id"],
                "status": source["status"],
                "license": source["license"],
                "operator_authorization": source.get("operator_authorization"),
                "permitted_uses": source["permitted_uses"],
                "attribution": source["attribution"],
                "media_sha256": clip["media_sha256"],
            }
        )
    return {
        "sources": [
            {
                "source_id": source["source_id"],
                "status": source["status"],
                "license": source["license"],
                "operator_authorization": source.get("operator_authorization"),
            }
            for source in registration["sources"]
        ],
        "consequence": (
            "Model weights derived from this cohort inherit the operator's authorization, not the "
            "publishers' licences."
        ),
        "clips": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="acquired corpus root")
    parser.add_argument("--check", action="store_true", help="compare with the committed audits")
    arguments = parser.parse_args()
    record = read_json(RECORD)
    documents = {
        "rights-audit.json": rights_audit(record),
        "group-isolation.json": group_isolation(record),
        "duplicate-audit.json": duplicate_audit(record, arguments.corpus.resolve()),
    }
    for name, document in documents.items():
        if arguments.check:
            if read_json(OUT / name) != document:
                raise SystemExit(f"{name} differs from the committed audit")
        else:
            write_json(OUT / name, document)
    print(json.dumps({name: _summary(name, document) for name, document in documents.items()}, indent=1))


def _summary(name: str, document: dict) -> dict:
    if name == "duplicate-audit.json":
        return {
            "cohort_frames": document["cohort_frames"],
            "benchmark_frames": document["benchmark_frames"],
            "exact_matches": document["exact_matches"],
            "minimum_distance_bits": document["minimum_distance_bits"],
        }
    if name == "group-isolation.json":
        return {
            "cohort_groups": len(document["cohort_groups"]),
            "held_out_groups": len(document["held_out_groups"]),
            "overlap_with_reserved": document["overlap_with_reserved"],
        }
    return {"sources": [row["source_id"] for row in document["sources"]]}


FRAMES_FALLBACK = PROJECT / "artifacts" / "scratch" / "frames"


if __name__ == "__main__":
    main()
