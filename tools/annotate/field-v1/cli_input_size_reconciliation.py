"""T-032: record the detector input size the CLI resolves against the field-v1 report tables.

Every field-v1 table scores RF-DETR Nano at 384 pixels through the out-of-tree adapter. This
record puts two `octopus process` runs of the T-029 demo clip beside those tables: `before` pins
`detector.input_size` to the pre-T-032 416 default, `after` uses the shipped config, which now
resolves the family's published size. Both runs use the same refitted field checkpoint.

    artifacts/rfdetr-env/bin/python tools/annotate/field-v1/cli_input_size_reconciliation.py \
      --before artifacts/cli-input-size/before --after artifacts/cli-input-size/after \
      --checkpoint artifacts/real-inference-demo/fit-video-only/training/weights/last.pt \
      --instrument artifacts/real-inference-demo/instrument.json \
      --output tools/annotate/field-v1/verification/cli-input-size-reconciliation.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import pyarrow.parquet as pq

from octopus.config import DEFAULT_INPUT_SIZES
from octopus.detection.family import input_size_mismatch
from octopus.io import checksum, read_json, write_json

REVIEW = Path(__file__).resolve().parent
PROJECT = REVIEW.parents[2]
CONFIG = PROJECT / "configs/pipeline.yaml"
# The input size every field-v1 report scores RF-DETR Nano at.
TABLE_INPUT_SIZE = DEFAULT_INPUT_SIZES["rfdetr-nano"]
FIELD_DETECTIONS = REVIEW / "verification/real-inference-demo.json"
DISPLAY_THRESHOLD = 0.50
CONFIDENCE_FLOOR = 0.10
# The corpus lives in the main checkout, which the ticket CLI names by appending
# "-ticket-worktrees" to the repository directory; committed records replace both roots.
CORPUS = Path(
    os.environ.get(
        "OCTOPATH_DATA",
        PROJECT.parent.parent / PROJECT.parent.name.replace("-ticket-worktrees", "") / "data",
    )
).resolve()
PATH_REWRITES = ((str(PROJECT), "$OCTOPATH_WORKTREE"), (str(CORPUS), "$OCTOPATH_CORPUS"))
# The published demo record stores its adapter-run counts under these keys.
COMPARABLE_DETECTIONS = {
    "detections": "detections",
    "detections_per_frame": "detections_per_frame",
    "frames_with_detection_at_floor": "frames_with_detection_at_floor",
    "frames_with_detection_at_display_threshold": "frames_with_detection_at_display_threshold",
    "mean_confidence": "mean_confidence",
    "median_confidence": "median_confidence",
    "max_confidence": "max_confidence",
    "tracks": "tracks",
}


def rewrite(text: str) -> str:
    for root, placeholder in PATH_REWRITES:
        text = text.replace(root, placeholder)
    return text


def run_record(root: Path) -> dict:
    """Summarise one `octopus process` run from its own record and frame records."""
    run_dirs = sorted(root.glob("run-*"))
    if len(run_dirs) != 1:
        raise ValueError(f"expected one run directory under {root}, found {len(run_dirs)}")
    run = read_json(run_dirs[0] / "run.json")
    summary = read_json(run_dirs[0] / "summary.json")
    records = [
        json.loads(line) for line in (run_dirs[0] / "frames.jsonl").read_text().splitlines() if line
    ]
    confidences = [item["confidence"] for record in records for item in record["detections"]]
    detector = run["detector"]
    return {
        "run_id": run["run_id"],
        "source_commit": run["source_commit"],
        "command": [rewrite(part) for part in run["command"]],
        "detector": {
            "name": detector["name"],
            "version": detector["version"],
            "checkpoint_sha256": detector["checkpoint_sha256"],
            "input_size": detector["input_size"],
            "checkpoint_input_size": detector["checkpoint_input_size"],
        },
        "resolved_detector": {
            key: run["configuration"]["detector"][key] for key in ("model", "input_size")
        },
        "frames": len(records),
        "detections": len(confidences),
        "detections_per_frame": round(len(confidences) / len(records), 4),
        "frames_with_detection_at_floor": sum(
            1
            for record in records
            if any(item["confidence"] >= CONFIDENCE_FLOOR for item in record["detections"])
        ),
        "frames_with_detection_at_display_threshold": sum(
            1
            for record in records
            if any(item["confidence"] >= DISPLAY_THRESHOLD for item in record["detections"])
        ),
        "mean_confidence": round(statistics.fmean(confidences), 4),
        "median_confidence": round(statistics.median(confidences), 4),
        "max_confidence": round(max(confidences), 4),
        "tracks": summary["track_count"],
        "track_frames": summary["track_frame_count"],
        "trajectory_rows": pq.read_table(run_dirs[0] / "trajectories.parquet").num_rows,
        "forecast_availability_rate": round(summary["forecast_availability_rate"], 5),
        "forecast_suppression_counts": summary["forecast_suppression_counts"],
        "camera_status_counts": summary["camera_status_counts"],
        "elapsed_s": round(summary["elapsed_s"], 3),
        "effective_fps": round(summary["effective_fps"], 3),
        "warnings": summary["warnings"],
        "artifacts": {
            name: {
                "sha256": digest,
                "bytes": (run_dirs[0] / name).stat().st_size,
            }
            for name, digest in run["output_sha256"].items()
        },
    }


def counts(record: dict) -> dict:
    keys = (
        "detections",
        "detections_per_frame",
        "frames_with_detection_at_floor",
        "frames_with_detection_at_display_threshold",
        "mean_confidence",
        "median_confidence",
        "max_confidence",
        "tracks",
        "track_frames",
        "forecast_availability_rate",
    )
    return {key: record[key] for key in keys}


def command(before: Path, after: Path, checkpoint: Path, instrument: Path, output: Path) -> dict:
    before_run = run_record(before)
    after_run = run_record(after)
    published = read_json(FIELD_DETECTIONS)
    fitted = read_json(instrument)
    record = {
        "schema_version": 1,
        "ticket": "T-032",
        "config": {
            "path": "configs/pipeline.yaml",
            "sha256": checksum(CONFIG),
            "resolved_input_sizes": DEFAULT_INPUT_SIZES,
        },
        "checkpoint": {
            "path": "$OCTOPATH_WORKTREE/artifacts/real-inference-demo/fit-video-only/training/weights/last.pt",
            "file_sha256": checksum(checkpoint),
            "recorded_input_size": after_run["detector"]["checkpoint_input_size"],
            "instrument_reproduced": fitted["reproduced"],
            "model_weights_sha256": fitted["final_weights_sha256"]["model"],
            "observations_sha256": fitted["observations_sha256"],
            "published_model_weights_sha256": published["fit"]["instrument_check"][
                "final_weights_sha256"
            ]["model"],
        },
        "field_v1_tables": {
            "input_size": TABLE_INPUT_SIZE,
            "measured_by": "tools/annotate/field-v1/compare_detectors.py:RF_INPUT_SIZE",
            "published_detections": published["detections"],
        },
        "runs": {"before": before_run, "after": after_run},
        "reconciliation": {
            "before": counts(before_run),
            "after": counts(after_run),
            "delta": {
                key: round(after_run[key] - before_run[key], 4) for key in counts(before_run)
            },
            "mismatch_reported_before": before_run["detector"]["input_size"]
            != before_run["detector"]["checkpoint_input_size"],
            "mismatch_message": rewrite(
                input_size_mismatch(
                    checkpoint.resolve(strict=True),
                    before_run["detector"]["checkpoint_input_size"],
                    before_run["detector"]["input_size"],
                )
            )
            if before_run["detector"]["input_size"]
            != before_run["detector"]["checkpoint_input_size"]
            else None,
            "after_matches_field_v1_tables": {
                key: after_run[key] == published["detections"][published_key]
                for key, published_key in COMPARABLE_DETECTIONS.items()
            },
            "after_reproduces_published_artifacts": {
                name: after_run["artifacts"][name]["sha256"]
                == published["artifacts"][name]["sha256"]
                for name in ("trajectories.parquet", "annotated.mp4")
            },
        },
    }
    write_json(output, record)
    print(json.dumps(record["reconciliation"], indent=2))
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--instrument", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    command(
        arguments.before,
        arguments.after,
        arguments.checkpoint,
        arguments.instrument,
        arguments.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
