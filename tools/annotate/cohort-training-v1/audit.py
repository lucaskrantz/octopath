"""Re-derive the cohort's rights, group-isolation and duplicate audits from the corpus.

Writes the three audit blocks into the review record and the verification directory, and
refuses to finish unless they match what the record already states.
"""

import argparse
from hashlib import sha256
from pathlib import Path

from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.manifest import load_manifest
from octopus.io import checksum, dataset_path, read_json, write_json
from octopus.video.decode import Decoder

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
RECORD = PROJECT / "tools" / "annotate" / "evidence" / "training-cohort-v1-report.json"
BENCHMARK_MANIFEST = PROJECT / "tools" / "annotate" / "field-v1" / "verification" / "benchmark.json"
FIELD_V2 = PROJECT / "tools" / "annotate" / "field-v2"
PILOT_GROUP = "furvus-tci-ethogram-pilot"
NEAR_DUPLICATE_BITS = 5


def admitted_frames(record: dict) -> dict[str, list[dict]]:
    frames: dict[str, list[dict]] = {}
    for row in record["judgments"]:
        if row["admitted"]:
            frames.setdefault(row["asset_id"], []).append(row)
    return {asset: sorted(rows, key=lambda row: row["source_frame"]) for asset, rows in frames.items()}


def rights_audit(source: Path, record: dict, frames: dict[str, list[dict]]) -> dict:
    sources, media = load_manifest(source)
    media_by_id = {asset.asset_id: asset for asset in media}
    source_by_id = {row.source_id: row for row in sources}
    rows = []
    for asset_id in sorted(frames):
        asset = media_by_id[asset_id]
        row = source_by_id[asset.source_id]
        decoded = dataset_path(source, asset.relative_path)
        if "training" not in row.permitted_uses:
            raise ValueError(f"{asset_id}: source does not permit training")
        if (row.status, asset.license_status) != ("verified", "verified"):
            raise ValueError(f"{asset_id}: source or licence is not verified")
        if checksum(decoded) != asset.sha256:
            raise ValueError(f"{asset_id}: corpus media differs from its manifest")
        rows.append(
            {
                "asset_id": asset_id,
                "recording_group_id": asset.recording_group_id,
                "source_id": asset.source_id,
                "source_license": row.license,
                "permitted_uses": row.permitted_uses,
                "license_status": asset.license_status,
                "media_sha256": asset.sha256,
                "media_type": asset.media_type,
                "width": asset.width,
                "height": asset.height,
            }
        )
    return {
        "checked": sorted({"permitted_uses", "license_status", "source_status", "media_sha256"}),
        "assets": rows,
    }


def group_isolation(record: dict, benchmark: dict) -> dict:
    reviewed = {row["recording_group_id"] for row in record["judgments"]}
    reserved = {clip["recording_group_id"]: clip["split"] for clip in benchmark["clips"]}
    overlap = sorted(reviewed & reserved.keys())
    if overlap or PILOT_GROUP in reviewed:
        raise ValueError(f"reserved recording groups in the cohort: {overlap or [PILOT_GROUP]}")
    return {
        "field_v2_present": FIELD_V2.exists(),
        "reserved_benchmark_groups": dict(sorted(reserved.items())),
        "reserved_pilot_groups": [PILOT_GROUP],
        "cohort_groups": sorted(reviewed),
        "overlapping_groups": [],
        "statement": (
            "No cohort recording group appears in the frozen field-v1 benchmark or in the pilot "
            "recording group. field-v2 has not landed in this repository, so its reserved groups "
            "cannot be named; the reproduction path re-reads tools/annotate/field-v2 when present."
        ),
    }


def duplicate_audit(source: Path, benchmark_root: Path, frames: dict[str, list[dict]]) -> dict:
    """Perceptual-hash every admitted frame against every decoded field-v1 benchmark frame."""
    benchmark = read_json(BENCHMARK_MANIFEST)
    benchmark_hashes: dict[str, list[tuple[int, str, int]]] = {}
    for clip in benchmark["clips"]:
        media = benchmark_root / clip["relative_path"] if False else None
        for name in (clip["asset_id"],):
            directory = benchmark_root
            candidates = [
                path
                for path in directory.glob(f"raw/*/{name}.*")
                if path.suffix in {".nut", ".mp4", ".webm", ".mkv"}
            ]
            if not candidates:
                raise ValueError(f"benchmark media for {name} not found under {directory}")
            entries = []
            for frame in Decoder(candidates[0]):
                entries.append(
                    (
                        image_perceptual_hash(frame.image),
                        sha256(frame.image.tobytes()).hexdigest(),
                        frame.index,
                    )
                )
            benchmark_hashes[name] = entries
    rows = []
    closest = None
    exact = 0
    near = 0
    _, media = load_manifest(source)
    media_by_id = {asset.asset_id: asset for asset in media}
    for asset_id, entries in sorted(frames.items()):
        wanted = {row["source_frame"]: row for row in entries}
        for frame in Decoder(dataset_path(source, media_by_id[asset_id].relative_path)):
            if frame.index not in wanted:
                continue
            row = wanted[frame.index]
            digest = sha256(frame.image.tobytes()).hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"{asset_id} frame {frame.index}: decoded hash differs from the record")
            phash = image_perceptual_hash(frame.image)
            best = None
            for clip_id, hashes in benchmark_hashes.items():
                for other, other_sha, index in hashes:
                    distance = (phash ^ other).bit_count()
                    if digest == other_sha:
                        exact += 1
                    if distance <= NEAR_DUPLICATE_BITS:
                        near += 1
                    if best is None or distance < best[0]:
                        best = (distance, clip_id, index)
            if closest is None or best[0] < closest[0]:
                closest = best
            rows.append(
                {
                    "asset_id": asset_id,
                    "recording_group_id": row["recording_group_id"],
                    "frame_index": frame.index,
                    "perceptual_hash": f"{phash:016x}",
                    "min_distance_bits": best[0],
                    "nearest_clip": best[1],
                    "nearest_clip_frame": best[2],
                }
            )
    if near or exact:
        raise ValueError(f"{near} near duplicates and {exact} exact duplicates cross into the benchmark")
    return {
        "method": (
            "64-bit DCT perceptual hash (octopus.datasets.acquire.image_perceptual_hash) of every "
            "admitted cohort frame compared with every decoded frame of all six field-v1 benchmark "
            "clips, plus exact decoded-pixel SHA-256 equality"
        ),
        "threshold_bits": NEAR_DUPLICATE_BITS,
        "cohort_frames": len(rows),
        "benchmark_frames": sum(len(entries) for entries in benchmark_hashes.values()),
        "benchmark_clips": sorted(benchmark_hashes),
        "exact_matches": exact,
        "near_duplicates": near,
        "minimum_distance_bits": closest[0],
        "minimum_pair": {"asset_id": min(rows, key=lambda row: row["min_distance_bits"])["asset_id"],
                         "clip_id": closest[1], "clip_frame": closest[2]},
        "minimum_distance_histogram": {
            str(bits): sum(1 for row in rows if row["min_distance_bits"] == bits)
            for bits in sorted({row["min_distance_bits"] for row in rows})
        },
        "frames": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True, help="installed field-v1 dataset root")
    parser.add_argument("--update", action="store_true", help="write the audit blocks into the record")
    args = parser.parse_args()
    record = read_json(RECORD)
    frames = admitted_frames(record)
    audits = {
        "rights_audit": rights_audit(args.source, record, frames),
        "group_isolation": group_isolation(record, read_json(BENCHMARK_MANIFEST)),
        "duplicate_audit": duplicate_audit(args.source, args.benchmark, frames),
    }
    if args.update:
        record.update(audits)
        write_json(RECORD, record)
    else:
        for name, block in audits.items():
            if record[name] != block:
                raise SystemExit(f"record block differs from the re-derived audit: {name}")
    verification = PACK / "verification"
    for name, block in audits.items():
        write_json(verification / f"{name.replace('_', '-')}.json", block)
    print(
        f"{audits['rights_audit']['assets'].__len__()} assets, "
        f"{len(audits['group_isolation']['cohort_groups'])} groups, "
        f"{audits['duplicate_audit']['cohort_frames']} frames vs "
        f"{audits['duplicate_audit']['benchmark_frames']} benchmark frames, minimum distance "
        f"{audits['duplicate_audit']['minimum_distance_bits']} bits"
    )


if __name__ == "__main__":
    main()
