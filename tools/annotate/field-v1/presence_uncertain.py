"""Freeze and measure the presence-uncertain interval set that stands beside field-v1.

field-v1 is frozen at its recorded fingerprint, so an interval where no reviewer can adjudicate
presence cannot enter it: adding a case would change the fingerprint every comparison built on it
was measured against. This runner freezes those intervals as a separate set with its own
fingerprint, re-checks that every field-v1 file it reads is byte-identical to the committed
copies, fits the current default detector recipe (the video-only arm) from the pinned weights,
replays ByteTrack under the audited per-clip camera policy, and reports what the detector and the
forecast gate do while the animal is unidentifiable.

`freeze` re-decodes every declared interval frame from its original media, so a mismatch between
the review record and the footage stops the run before anything is measured.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import yaml
from ablate_seed_variance import torch_load, weights_digest
from compare_detectors import (
    RF_PRETRAINED_SHA256,
    RF_TRAINING,
    RFDETRDetector,
    fit_rf,
    frozen_field,
    score,
)

from octopus.config import PipelineConfig, load_config
from octopus.datasets.manifest import labels_path, load_manifest
from octopus.forecasting.baselines import Baseline
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json
from octopus.pipeline import Pipeline
from octopus.video.camera import Camera
from octopus.video.decode import Decoder

REVIEW = Path(__file__).resolve().parent
PROJECT = REVIEW.parents[2]
REVIEW_RECORD = PROJECT / "tools/annotate/evidence/presence-uncertain-intervals.json"
INSTANCE_REVIEW = REVIEW / "presence-uncertain-instances.json"
SET_MANIFEST = REVIEW / "verification/presence-uncertain-intervals.json"
REPORT = REVIEW / "verification/presence-uncertain-report.json"
AUDIT = REVIEW / "verification/tracking-audit.json"
EMPTY_INTERVALS = PROJECT / "tools/annotate/evidence/empty-intervals-report.json"
BENCHMARK = REVIEW / "verification/benchmark.json"
SPLIT = REVIEW / "verification/split.json"
QUALITY = REVIEW / "verification/quality.json"
FIELD_V1_FILES = (BENCHMARK, SPLIT, QUALITY)
FIELD_V1_FINGERPRINT = "0ab35ceea32bbffbdd164e5f91bfec6606aa36d04e163962aa1660da1c4e3c20"
SET_VERSION = "presence-uncertain-v1"
TRAIN_IMAGES = 37
DEVELOPMENT_IMAGES = 23
EPOCHS = 30
MINIBATCHES = 9
BATCH = RF_TRAINING["batch_size"]
VERDICTS = ("no_tissue", "unresolved", "tissue_identifiable")
WEIGHT_GROUPS = ("model", "train_model", "ema")
# The pinned trainer serialises the run's absolute dataset and project paths into every
# checkpoint, so the same weights written under another output directory have another file
# hash. The per-group weight digests are the identity that survives a fresh clone.
PATH_DEPENDENT = ("checkpoint_file_sha256",)
CONTROL_EXPECTED = {
    "ap50": 0.7108,
    "ap50_95": 0.5093,
    "recall": 0.5288,
    "true_positives": 110,
    "reference_boxes": 208,
}
# The fingerprint covers what a consumer must reproduce: which frames, from which bytes, at which
# timestamps. Prose fields document those frames and stay outside it, so a wording edit is not
# measured as a new set.
FROZEN_FIELDS = (
    "interval_id",
    "asset_id",
    "source",
    "clip",
    "recording_group_id",
    "source_id",
    "media_sha256",
    "width",
    "height",
    "source_frames",
    "excerpt_frames",
    "frame_count",
    "first_timestamp_s",
    "last_timestamp_s",
    "frame_hashes",
    "presence",
)


def digest_frame(frame) -> str:
    return sha256(frame.image.tobytes()).hexdigest()


def set_fingerprint(intervals: list[dict]) -> str:
    """The set's identity: the frozen fields of its intervals, never the field-v1 content."""
    return fingerprint(
        [{field: interval[field] for field in FROZEN_FIELDS} for interval in intervals]
    )


def field_v1_identity(dataset: Path) -> dict:
    """Prove the installed field-v1 the run reads is the frozen one, byte for byte."""
    manifest_sha256 = {}
    for path in FIELD_V1_FILES:
        installed = dataset / "manifests" / path.name
        if not installed.is_file() or installed.read_bytes() != path.read_bytes():
            raise ValueError(f"the installed field-v1 {path.name} differs from the committed copy")
        manifest_sha256[path.name] = checksum(path)
    benchmark = read_json(BENCHMARK)
    if benchmark["fingerprint"] != FIELD_V1_FINGERPRINT:
        raise ValueError("the committed field-v1 benchmark fingerprint changed")
    if (
        fingerprint({k: v for k, v in benchmark.items() if k != "fingerprint"})
        != FIELD_V1_FINGERPRINT
    ):
        raise ValueError(
            "the committed field-v1 benchmark does not hash to its recorded fingerprint"
        )
    prepared = read_json(dataset / "manifests/prepared.json")
    if prepared["fingerprint"] != benchmark["prepared_fingerprint"]:
        raise ValueError("the installed field-v1 prepared export is not the frozen one")
    # Every canonical label file still hashes to the value the frozen benchmark recorded for it,
    # so the intervals this run reads did not enter a field-v1 label.
    for clip in benchmark["clips"]:
        if fingerprint(read_json(labels_path(dataset, clip["asset_id"]))) != clip["labels_sha256"]:
            raise ValueError(f"the installed field-v1 labels for {clip['id']} changed")
    return {
        "benchmark_fingerprint": FIELD_V1_FINGERPRINT,
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": benchmark["prepared_fingerprint"],
        "manifest_sha256": manifest_sha256,
        "prepared_manifest_sha256": checksum(dataset / "manifests/prepared.json"),
        "label_fingerprints_verified": len(benchmark["clips"]),
        "installed_manifests_identical_to_committed": True,
        "installed_labels_identical_to_benchmark_record": True,
        "committed_files_unchanged_in_this_run": True,
    }


def decode_interval(media: Path, first: int, last: int) -> list[dict]:
    """Every declared frame, with its decoded pixel hash and presentation timestamp."""
    if not media.is_file():
        raise ValueError(f"missing interval media: {media}")
    rows = []
    for frame in Decoder(media):
        if frame.index < first:
            continue
        rows.append(
            {
                "source_frame": frame.index,
                "timestamp_s": round(float(frame.timestamp), 6),
                "sha256": digest_frame(frame),
                "width": int(frame.image.shape[1]),
                "height": int(frame.image.shape[0]),
            }
        )
        if frame.index >= last:
            break
    if len(rows) != last - first + 1 or rows[0]["source_frame"] != first:
        raise ValueError(f"{media.name}: decoded {len(rows)} frames for {first}-{last}")
    return rows


def review_anchors(interval: dict, empty: dict, field_review: dict | None) -> dict:
    """Cite the existing review record that makes the interval presence-uncertain."""
    if interval["source"] == "corpus":
        declared = {row["source_frame"]: row for row in interval["empty_interval_judgments"]}
        judged = {
            row["source_frame"]: row
            for row in empty["judgments"]
            if row["asset_id"] == interval["asset_id"]
            and interval["source_frames"][0] <= row["source_frame"] <= interval["source_frames"][1]
        }
        if set(judged) != set(declared):
            raise ValueError(f"{interval['interval_id']}: cited judgment frames do not exist")
        mismatched = [
            frame
            for frame, row in declared.items()
            if judged[frame]["outcome"] != row["outcome"]
            or judged[frame]["sha256"] != row["sha256"]
        ]
        if mismatched:
            raise ValueError(f"{interval['interval_id']}: review record disagrees at {mismatched}")
        outcomes = Counter(row["outcome"] for row in judged.values())
        boundaries = set(interval["source_frames"])
        interior = [
            frame
            for frame, row in judged.items()
            if frame not in boundaries and row["outcome"] != "abstain"
        ]
        if interior:
            raise ValueError(
                f"{interval['interval_id']}: reviewed frames {sorted(interior)} are not abstentions"
            )
        return {
            "record": "tools/annotate/evidence/empty-intervals-report.json",
            "judged_frames": sorted(judged),
            "outcomes": dict(outcomes),
            "abstentions": outcomes.get("abstain", 0),
            "judgment_sha256_matched": True,
        }
    if field_review is None:
        raise ValueError(f"{interval['interval_id']}: no review citation")
    first = interval["excerpt_first_source_frame"]
    uncertain = sorted(
        index
        for start, end in field_review["presence_uncertain"]
        for index in range(start, end + 1)
    )
    if not set(interval["excerpt_frames"]) <= {index - first for index in uncertain}:
        raise ValueError(f"{interval['interval_id']}: field-v1 review does not mark these frames")
    return {
        "record": "tools/annotate/field-v1/reviews/" + interval["clip"] + ".json",
        "adjudication": field_review["adjudication"],
        "presence_uncertain_source_frames": uncertain,
        "abstentions": len(set(interval["excerpt_frames"])),
    }


def freeze(dataset: Path, corpus: Path, output: Path) -> dict:
    """Freeze the set from the review record and the footage, and check field-v1 is untouched."""
    identity = field_v1_identity(dataset)
    review = read_json(REVIEW_RECORD)
    empty = read_json(EMPTY_INTERVALS)
    _, corpus_assets = load_manifest(corpus)
    corpus_by_id = {asset.asset_id: asset for asset in corpus_assets}
    _, field_assets = load_manifest(dataset)
    field_by_id = {asset.asset_id: asset for asset in field_assets}
    benchmark = read_json(BENCHMARK)
    clips = {clip["id"]: clip for clip in benchmark["clips"]}
    intervals = []
    for interval in review["intervals"]:
        if interval["source"] == "corpus":
            asset = corpus_by_id[interval["asset_id"]]
            media = dataset_path(corpus, asset.relative_path)
            if (
                asset.sha256 != interval["media_sha256"]
                or checksum(media) != interval["media_sha256"]
            ):
                raise ValueError(f"{interval['interval_id']}: corpus media hash changed")
            excerpt_first = 0
            field_review = None
        else:
            asset = field_by_id[interval["asset_id"]]
            clip = clips[interval["clip"]]
            media = dataset_path(dataset, asset.relative_path)
            if asset.sha256 != clip["media_sha256"] or checksum(media) != asset.sha256:
                raise ValueError(f"{interval['interval_id']}: field-v1 excerpt hash changed")
            excerpt_first = clip["source_frames"][0]
            if interval["excerpt_first_source_frame"] != excerpt_first:
                raise ValueError(f"{interval['interval_id']}: wrong excerpt origin")
            field_review = read_json(REVIEW / "reviews" / (clip["id"] + ".json"))
        first, last = interval["source_frames"]
        if interval["excerpt_frames"] != [first - excerpt_first, last - excerpt_first]:
            raise ValueError(f"{interval['interval_id']}: excerpt frames do not match the source")
        # A field-v1 asset is already the excerpt, so its media is indexed from the excerpt origin.
        local_first, local_last = (
            interval["source_frames"] if excerpt_first == 0 else interval["excerpt_frames"]
        )
        frames = decode_interval(media, local_first, local_last)
        declared = interval["frame_hashes"]
        if len(declared) != len(frames):
            raise ValueError(f"{interval['interval_id']}: declared frame count differs")
        for row, declared_hash in zip(frames, declared, strict=True):
            if row["sha256"] != declared_hash:
                raise ValueError(
                    f"{interval['interval_id']}: frame {row['source_frame']} hash differs"
                )
        if [frames[0]["timestamp_s"], frames[-1]["timestamp_s"]] != interval["time_range_s"]:
            raise ValueError(f"{interval['interval_id']}: declared time range differs")
        intervals.append(
            {
                "interval_id": interval["interval_id"],
                "asset_id": interval["asset_id"],
                "source": interval["source"],
                "clip": interval["clip"],
                "recording_group_id": asset.recording_group_id,
                "source_id": asset.source_id,
                "media_sha256": interval["media_sha256"],
                "width": frames[0]["width"],
                "height": frames[0]["height"],
                "source_frames": interval["source_frames"],
                "excerpt_frames": interval["excerpt_frames"],
                "frame_count": len(frames),
                "first_timestamp_s": frames[0]["timestamp_s"],
                "last_timestamp_s": frames[-1]["timestamp_s"],
                "frame_hashes": [row["sha256"] for row in frames],
                "presence": "presence-uncertain",
                "presence_reason": interval["presence_reason"],
                "review_evidence": review_anchors(interval, empty, field_review),
                "replay_window": interval["replay_window"],
                "notes": interval["notes"],
            }
        )
    intervals.sort(key=lambda row: (row["source"], row["interval_id"]))
    # The field-v1 frames this set uses must be exactly the frames its labels leave out: an
    # interval frame inside a reviewed range would already carry a positive or negative target.
    split_assets = read_json(SPLIT)["assets"]
    reviewed_ranges = {
        asset_id: read_json(labels_path(dataset, asset_id))["reviewed_ranges"]
        for asset_id in split_assets
    }
    inside = sum(
        1
        for row in intervals
        if row["source"] == "field_v1_asset"
        for index in row["excerpt_frames"]
        if any(first <= index <= last for first, last in reviewed_ranges[row["asset_id"]])
    )
    record = {
        "schema_version": 1,
        "set_version": SET_VERSION,
        "role": (
            "supplementary adjudication set that stands beside field-v1: it is never merged into "
            "a field-v1 split, manifest, prepared export or fingerprint"
        ),
        "field_v1": identity,
        "adjudication_rule": review["adjudication_rule"],
        "intervals": intervals,
        "totals": {
            "intervals": len(intervals),
            "frames": sum(row["frame_count"] for row in intervals),
            "assets": len({row["asset_id"] for row in intervals}),
            "recording_groups": len({row["recording_group_id"] for row in intervals}),
            "field_v1_clips": sorted(
                {row["clip"] for row in intervals if row["source"] == "field_v1_asset"}
            ),
            "corpus_clips": sorted(
                {row["asset_id"] for row in intervals if row["source"] == "corpus"}
            ),
            "abstentions": sum(row["review_evidence"]["abstentions"] for row in intervals),
            "field_v1_split_assets_referenced": sorted(
                {row["asset_id"] for row in intervals if row["asset_id"] in split_assets}
            ),
            "frames_inside_field_v1_excerpts": sum(
                row["frame_count"] for row in intervals if row["asset_id"] in split_assets
            ),
            "field_v1_frames_inside_reviewed_ranges": inside,
            "new_field_v1_split_entries": len(read_json(dataset / "manifests/split.json")["assets"])
            - len(split_assets),
        },
    }
    record["fingerprint"] = set_fingerprint(record["intervals"])
    if SET_MANIFEST.is_file() and read_json(SET_MANIFEST) != record:
        raise ValueError("the rebuilt set manifest differs from the committed one")
    write_json(output / "set.json", record)
    return record


def weight_digests(checkpoint: Path) -> dict:
    payload = torch_load(checkpoint)
    return {group: weights_digest(payload[group]) for group in WEIGHT_GROUPS}


def fit(dataset: Path, checkpoint: Path, output: Path) -> dict:
    """Fit the current default recipe: the video-only arm at 30 epochs of nine minibatches."""
    benchmark, prepared = frozen_field(dataset)
    run = output / "fit-video-only"
    if (run / "run.json").exists():
        raise FileExistsError(f"{run} already holds a fit")
    result = fit_rf(prepared, checkpoint, run, epochs=EPOCHS, batch=BATCH)
    resolved = yaml.safe_load((run / "training/train_config.yaml").read_text())
    minibatches = TRAIN_IMAGES // resolved["batch"]
    if (
        result["process_seed"] != RF_TRAINING["seed"]
        or result["initial_checkpoint_sha256"] != RF_PRETRAINED_SHA256
        or result["completed_epochs"] != EPOCHS
        or resolved["epochs"] != EPOCHS
        or resolved["patience"] != EPOCHS
        or minibatches != MINIBATCHES
    ):
        raise ValueError("the control did not run the declared schedule under the pinned seed")
    selected, final = run / "training/weights/best.pt", run / "training/weights/last.pt"
    record = {
        **result,
        "arm": "video-only",
        "epochs": EPOCHS,
        "batch": resolved["batch"],
        "train_images": TRAIN_IMAGES,
        "minibatches_per_epoch": minibatches,
        "optimizer_updates": minibatches * result["completed_epochs"],
        "development_images_for_checkpoint_selection": DEVELOPMENT_IMAGES,
        "final_epoch": result["completed_epochs"],
        "best_checkpoint_sha256": checksum(selected),
        "last_checkpoint_sha256": checksum(final),
        "best_weights_sha256": weight_digests(selected),
        "last_weights_sha256": weight_digests(final),
        "selected_and_final_weights_identical": weight_digests(selected) == weight_digests(final),
        "resolved_training": {
            key: value for key, value in resolved.items() if key not in {"data", "project"}
        },
        "benchmark_fingerprint": benchmark["fingerprint"],
        "split_fingerprint": benchmark["split_fingerprint"],
        "prepared_fingerprint": prepared.name,
        "checkpoint_selection_rule": (
            "development is scored with the development-selected checkpoint (best.pt) for the "
            "instrument check; tracking is replayed with the final-epoch checkpoint (last.pt), "
            "which T-021 showed is weight-identical to the selected one for this arm"
        ),
    }
    write_json(run / "run.json", record)
    score(dataset, "rf-detr-nano", selected, run / "development-selected")
    score(dataset, "rf-detr-nano", final, run / "development-final")
    return record


def instrument_check(run: Path) -> dict:
    """The control must reproduce AP50 71.08% / AP50-95 50.93% / recall 110 of 208 at 0.50."""
    record = read_json(run / "run.json")
    scores = read_json(run / "development-selected/scores.json")
    final = read_json(run / "development-final/scores.json")
    point = next(p for p in scores["quality"]["operating_points_iou50"] if p["confidence"] == 0.50)
    observed = {
        "ap50": round(scores["quality"]["ap50"], 4),
        "ap50_95": round(scores["quality"]["ap50_95"], 4),
        "precision": round(point["precision"], 4),
        "recall": round(point["recall"], 4),
        "true_positives": point["true_positives"],
        "reference_boxes": scores["quality"]["reference_boxes"],
    }
    if any(observed[key] != value for key, value in CONTROL_EXPECTED.items()):
        raise ValueError(
            f"the control did not reproduce the published video-only metrics: {observed}"
        )
    if scores["quality"] != final["quality"] or scores["per_clip"] != final["per_clip"]:
        raise ValueError("the control's selected and final-epoch checkpoints scored differently")
    return {
        "expected_at_confidence_0_50": CONTROL_EXPECTED,
        "observed": observed,
        "reproduced": True,
        "selected_equals_final_quality": True,
        "selected_equals_final_per_clip": True,
        "selected_equals_final_observations": (
            scores["observations_sha256"] == final["observations_sha256"]
        ),
        "selected_weights_sha256": weight_digests(run / "training/weights/best.pt"),
        "final_weights_sha256": weight_digests(run / "training/weights/last.pt"),
        "selected_epoch": record["best_epoch"],
        "final_epoch": record["final_epoch"],
        "process_seed": record["process_seed"],
        "benchmark_fingerprint": scores["benchmark_fingerprint"],
        "observations_sha256": scores["observations_sha256"],
        "quality": scores["quality"],
        "per_clip": scores["per_clip"],
    }


def camera_policy(clip: str | None, config: PipelineConfig) -> tuple[str, str]:
    """The audited per-clip policy where the audit covers the clip, else the pipeline default."""
    audited = read_json(AUDIT)["clips"]
    if clip in audited:
        return audited[clip]["audited_camera_mode"], "audited per-clip policy (T-013)"
    if config.camera.mode != "auto":
        raise ValueError("expected the pipeline's auto camera mode as the uncovered-clip default")
    return "auto", "pipeline default: the T-013 camera audit covers field-v1 development clips only"


def replay_clip(
    media: Path,
    clip_id: str,
    mode: str,
    config: PipelineConfig,
    detector: RFDETRDetector,
    first_frame: int,
    last_frame: int,
) -> dict:
    """Replay the pipeline over one clip and keep every per-frame track and gate decision."""
    camera_config = config.camera.model_copy(update={"mode": mode})
    pipe = Pipeline(
        config.model_copy(update={"camera": camera_config}),
        detector,
        Baseline("stationary", config.forecast),
        camera=Camera(camera_config),
    )
    frames = []
    for frame in Decoder(media):
        if frame.index < first_frame:
            continue
        record = pipe.update(frame, clip_id)
        frames.append(
            {
                "frame_index": frame.index,
                "timestamp_s": round(float(record.timestamp_s), 6),
                "camera_status": record.camera.status,
                "camera_reason": record.camera.reason,
                "detections": [
                    {
                        "confidence": round(detection.confidence, 6),
                        "bbox_xyxy": [round(value, 3) for value in detection.bbox_xyxy],
                    }
                    for detection in record.detections
                ],
                "tracks": [
                    {
                        "track_id": track.track_id,
                        "status": track.status,
                        "observed": track.observed,
                        "bbox_xyxy": [round(value, 3) for value in track.bbox_xyxy],
                        "forecast_status": track.forecast_status,
                        "forecast_reasons": list(track.forecast_reasons),
                        "forecast_available": track.forecast is not None,
                    }
                    for track in record.tracks
                ],
            }
        )
        if frame.index >= last_frame:
            break
    if (
        not frames
        or frames[0]["frame_index"] != first_frame
        or frames[-1]["frame_index"] != last_frame
    ):
        raise ValueError(f"{clip_id}: replayed {len(frames)} frames for {first_frame}-{last_frame}")
    return {
        "clip": clip_id,
        "camera_mode": mode,
        "frames": frames,
        "camera_state_counts": dict(Counter(row["camera_status"] for row in frames)),
    }


def contiguous(values: list[int]) -> list[list[int]]:
    """Group sorted frame numbers into inclusive runs."""
    runs: list[list[int]] = []
    for value in sorted(values):
        if runs and runs[-1][1] == value - 1:
            runs[-1][1] = value
        else:
            runs.append([value, value])
    return runs


def clip_context(clip: dict) -> dict:
    """Where the same replay produced a confirmed instance outside the interval."""
    confirmed = [
        frame["frame_index"]
        for frame in clip["frames"]
        if any(track["status"] == "confirmed" and track["observed"] for track in frame["tracks"])
    ]
    return {
        "replay_window": [clip["frames"][0]["frame_index"], clip["frames"][-1]["frame_index"]],
        "confirmed_frame_ranges": contiguous(confirmed),
        "confirmed_frames": len(confirmed),
        "confirmed_track_ids": sorted(
            {
                track["track_id"]
                for frame in clip["frames"]
                for track in frame["tracks"]
                if track["status"] == "confirmed" and track["observed"]
            }
        ),
    }


def interval_counts(interval: dict, clip: dict, config: PipelineConfig) -> dict:
    """Detection, track and forecast counts restricted to one interval's frames."""
    first, last = interval["excerpt_frames"]
    rows = [frame for frame in clip["frames"] if first <= frame["frame_index"] <= last]
    if len(rows) != interval["frame_count"]:
        raise ValueError(f"{interval['interval_id']}: replay did not cover every interval frame")
    high, low = config.tracker.high_confidence, config.tracker.low_confidence
    detections = Counter()
    confidences = []
    for frame in rows:
        for detection in frame["detections"]:
            confidences.append(detection["confidence"])
            if detection["confidence"] >= high:
                detections["above_high_gate"] += 1
            elif detection["confidence"] >= low:
                detections["between_gates"] += 1
            else:
                detections["below_low_gate"] += 1
    detections["total"] = sum(len(frame["detections"]) for frame in rows)
    detections["frames_with_detection_above_high_gate"] = sum(
        any(detection["confidence"] >= high for detection in frame["detections"]) for frame in rows
    )
    detections["max_confidence"] = max(confidences) if confidences else None
    clip_first_frame: dict[int, int] = {}
    for frame in clip["frames"]:
        for track in frame["tracks"]:
            clip_first_frame.setdefault(track["track_id"], frame["frame_index"])
    instances: dict[int, dict] = {}
    per_frame_tracks = []
    statuses = Counter()
    reasons = Counter()
    records = 0
    available = 0
    for frame in rows:
        confirmed = [track for track in frame["tracks"] if track["status"] == "confirmed"]
        per_frame_tracks.append(len(confirmed))
        for track in frame["tracks"]:
            records += 1
            statuses[track["forecast_status"]] += 1
            reasons.update(track["forecast_reasons"])
            available += track["forecast_available"]
            entry = instances.setdefault(
                track["track_id"],
                {
                    "track_id": track["track_id"],
                    "first_frame": frame["frame_index"],
                    "last_frame": frame["frame_index"],
                    "first_timestamp_s": frame["timestamp_s"],
                    "last_timestamp_s": frame["timestamp_s"],
                    "frames": 0,
                    "observed_frames": 0,
                    "confirmed_frames": 0,
                    "best_confidence": None,
                    "best_frame": None,
                    "best_box": None,
                    "forecast_status_counts": Counter(),
                },
            )
            entry["last_frame"] = frame["frame_index"]
            entry["last_timestamp_s"] = frame["timestamp_s"]
            entry["frames"] += 1
            entry["observed_frames"] += int(track["observed"])
            entry["confirmed_frames"] += int(track["status"] == "confirmed")
            entry["forecast_status_counts"][track["forecast_status"]] += 1
            if track["observed"]:
                confidence = next(
                    (
                        detection["confidence"]
                        for detection in frame["detections"]
                        if detection["bbox_xyxy"] == track["bbox_xyxy"]
                    ),
                    None,
                )
                if confidence is not None and (
                    entry["best_confidence"] is None or confidence > entry["best_confidence"]
                ):
                    entry.update(
                        best_confidence=confidence,
                        best_box=track["bbox_xyxy"],
                        best_frame=frame["frame_index"],
                    )
    for entry in instances.values():
        entry["forecast_status_counts"] = dict(entry["forecast_status_counts"])
        entry["first_frame_in_clip"] = clip_first_frame[entry["track_id"]]
        entry["spawned_inside_interval"] = clip_first_frame[entry["track_id"]] >= first
    return {
        "interval_id": interval["interval_id"],
        "asset_id": interval["asset_id"],
        "clip": interval["clip"],
        "source_frames": interval["source_frames"],
        "excerpt_frames": interval["excerpt_frames"],
        "time_range_s": [rows[0]["timestamp_s"], rows[-1]["timestamp_s"]],
        "frames": len(rows),
        "camera_mode": clip["camera_mode"],
        "camera_state_counts": dict(Counter(row["camera_status"] for row in rows)),
        "camera_reasons": dict(
            Counter(row["camera_reason"] for row in rows if row["camera_reason"])
        ),
        "tracker_gates": {"high_confidence": high, "low_confidence": low},
        "clip_context": clip_context(clip),
        "detections": detections,
        "tracks": {
            "distinct_ids": len(instances),
            "confirmed_ids": sorted(
                entry["track_id"] for entry in instances.values() if entry["confirmed_frames"]
            ),
            "confirmed_instance_frames": sum(per_frame_tracks),
            "frames_with_confirmed_instance": sum(count > 0 for count in per_frame_tracks),
            "max_simultaneous_confirmed": max(per_frame_tracks),
            "ids_spawned_inside_interval": sorted(
                entry["track_id"]
                for entry in instances.values()
                if entry["spawned_inside_interval"]
            ),
            "confirmed_at_first_frame": per_frame_tracks[0],
            "confirmed_at_last_frame": per_frame_tracks[-1],
            "instances": sorted(instances.values(), key=lambda entry: entry["track_id"]),
        },
        "forecast": {
            "track_records": records,
            "forecasts_available": available,
            "forecast_status_counts": dict(statuses),
            "forecast_reasons_counts": dict(reasons),
        },
    }


def measure(dataset: Path, corpus: Path, output: Path) -> dict:
    """Replay the frozen set's intervals with the fitted control and count what happens."""
    frozen = read_json(output / "set.json")
    identity = field_v1_identity(dataset)
    if frozen["field_v1"]["benchmark_fingerprint"] != identity["benchmark_fingerprint"]:
        raise ValueError("the set was frozen against a different field-v1")
    if set_fingerprint(frozen["intervals"]) != frozen["fingerprint"]:
        raise ValueError("the frozen set's intervals no longer hash to its fingerprint")
    run = output / "fit-video-only"
    fit_record = read_json(run / "run.json")
    checkpoint = run / "training/weights/last.pt"
    if checksum(checkpoint) != fit_record["last_checkpoint_sha256"]:
        raise ValueError("the final-epoch checkpoint changed after fitting")
    final_weights = weight_digests(checkpoint)
    if final_weights != weight_digests(run / "training/weights/best.pt"):
        raise ValueError("the control's final and development-selected weights differ")
    detector = RFDETRDetector(checkpoint)
    config = load_config(
        PipelineConfig, PROJECT / "configs/pipeline.yaml", {"detector": {"device": "cpu"}}
    )
    _, corpus_assets = load_manifest(corpus)
    corpus_by_id = {asset.asset_id: asset for asset in corpus_assets}
    _, field_assets = load_manifest(dataset)
    field_by_id = {asset.asset_id: asset for asset in field_assets}
    windows: dict[str, list[dict]] = defaultdict(list)
    media_of = {}
    for interval in frozen["intervals"]:
        asset = (
            corpus_by_id[interval["asset_id"]]
            if interval["source"] == "corpus"
            else field_by_id[interval["asset_id"]]
        )
        root = corpus if interval["source"] == "corpus" else dataset
        media_of[interval["asset_id"]] = dataset_path(root, asset.relative_path)
        windows[interval["asset_id"]].append(interval)
    replay, results = {}, {}
    for asset_id, intervals in windows.items():
        clip_id = intervals[0]["clip"] or intervals[0]["asset_id"]
        mode, source = camera_policy(intervals[0]["clip"], config)
        window_first, window_last = intervals[0]["replay_window"]
        if any(interval["replay_window"] != [window_first, window_last] for interval in intervals):
            raise ValueError(f"{asset_id}: intervals on one clip need one replay window")
        clip = replay_clip(
            media_of[asset_id], clip_id, mode, config, detector, window_first, window_last
        )
        replay[asset_id] = clip
        for interval in intervals:
            counts = interval_counts(interval, clip, config)
            counts["camera_policy_source"] = source
            counts["replay_window"] = [window_first, window_last]
            results[interval["interval_id"]] = counts
    write_json(output / "replay.json", replay)
    record = {
        "schema_version": 1,
        "set_version": frozen["set_version"],
        "set_fingerprint": frozen["fingerprint"],
        "field_v1": identity,
        "detector": {
            "arm": "video-only",
            "family": "rf-detr-nano",
            "checkpoint": "final epoch (training/weights/last.pt)",
            "checkpoint_file_sha256": checksum(checkpoint),
            "weights_sha256": final_weights,
            "selected_and_final_weights_identical": True,
            "initial_checkpoint_sha256": fit_record["initial_checkpoint_sha256"],
            "process_seed": fit_record["process_seed"],
            "epochs": fit_record["epochs"],
            "minibatches_per_epoch": fit_record["minibatches_per_epoch"],
            "train_images": fit_record["train_images"],
            "confidence_floor": detector.confidence,
            "input_size": 384,
        },
        "instrument_check": instrument_check(run),
        "configuration": config.model_dump(mode="json"),
        "intervals": results,
    }
    write_json(output / "measurement.json", record)
    return record


def adjudicate(measurement: dict) -> dict:
    """Attach the box-level review to every measured instance and count false instances."""
    review = read_json(INSTANCE_REVIEW)
    verdicts = {(row["interval_id"], row["track_id"]): row for row in review["instances"]}
    adjudicated = {}
    for interval_id, counts in measurement["intervals"].items():
        instances = []
        for entry in counts["tracks"]["instances"]:
            key = (interval_id, entry["track_id"])
            if key not in verdicts:
                raise ValueError(f"{interval_id}: track {entry['track_id']} has no box review")
            verdict = verdicts[key]
            if entry["best_box"] is None:
                if verdict["verdict"] != "unresolved" or verdict["crop_sha256"] is not None:
                    raise ValueError(
                        f"{interval_id}: track {entry['track_id']} has no detection to review"
                    )
            elif (
                verdict["best_box"] != entry["best_box"]
                or verdict["best_frame"] != entry["best_frame"]
                or verdict["crop_sha256"] is None
            ):
                raise ValueError(f"{interval_id}: track {entry['track_id']} review is stale")
            if verdict["verdict"] not in VERDICTS:
                raise ValueError(f"{interval_id}: unknown verdict {verdict['verdict']}")
            instances.append(
                {
                    **entry,
                    "best_crop_sha256": verdict["crop_sha256"],
                    "verdict": verdict["verdict"],
                    "verdict_note": verdict["note"],
                }
            )
        used = {entry["track_id"] for entry in instances}
        if {track for interval, track in verdicts if interval == interval_id} != used:
            raise ValueError(f"{interval_id}: the review covers tracks that were not measured")
        adjudicated[interval_id] = {
            **counts,
            "tracks": {**counts["tracks"], "instances": instances},
            "instance_counts": {
                verdict: sum(entry["verdict"] == verdict for entry in instances)
                for verdict in VERDICTS
            },
            "false_instances": sum(entry["verdict"] == "no_tissue" for entry in instances),
            "confirmed_ids": sorted(
                entry["track_id"] for entry in instances if entry["confirmed_frames"]
            ),
        }
    return {"reviewer": review["reviewer"], "method": review["method"], "intervals": adjudicated}


def verdict(intervals: dict) -> dict:
    """State what the detector does where no reference box exists, from the counted facts."""
    rows = []
    for interval_id, counts in intervals.items():
        instances = counts["tracks"]["instances"]
        rows.append(
            {
                "interval_id": interval_id,
                "fires_above_high_gate": counts["detections"].get("above_high_gate", 0) > 0,
                "detections_above_high_gate": counts["detections"].get("above_high_gate", 0),
                "detections_between_gates": counts["detections"].get("between_gates", 0),
                "max_confidence": counts["detections"]["max_confidence"],
                "claims_two_instances": counts["tracks"]["max_simultaneous_confirmed"] > 1,
                "ids_spawned_inside_interval": counts["tracks"]["ids_spawned_inside_interval"],
                "spawned_ids_adjudicated_false": [
                    entry["track_id"]
                    for entry in instances
                    if entry["spawned_inside_interval"] and entry["verdict"] == "no_tissue"
                ],
                "confirmed_instance_frames": counts["tracks"]["confirmed_instance_frames"],
                "track_survives_the_interval": (
                    counts["tracks"]["confirmed_at_first_frame"] > 0
                    and counts["tracks"]["confirmed_at_last_frame"] > 0
                ),
                "forecasts_available": counts["forecast"]["forecasts_available"],
                "forecast_reasons": counts["forecast"]["forecast_reasons_counts"],
                "false_instances": counts["false_instances"],
                "unresolved_instances": counts["instance_counts"]["unresolved"],
            }
        )
    fired = [row["interval_id"] for row in rows if row["fires_above_high_gate"]]
    duplicated = [row["interval_id"] for row in rows if row["claims_two_instances"]]
    spawned = {row["interval_id"]: row["ids_spawned_inside_interval"] for row in rows}
    available = sum(row["forecasts_available"] for row in rows)
    return {
        "intervals_firing_above_high_gate": fired,
        "intervals_claiming_two_simultaneous_instances": duplicated,
        "intervals_with_a_confirmed_instance": [
            row["interval_id"] for row in rows if row["confirmed_instance_frames"]
        ],
        "forecasts_available": available,
        "ids_spawned_inside_intervals": spawned,
        "rows": rows,
        "statements": {
            "claims_two_simultaneous_instances": bool(duplicated),
            "detector_fires_where_no_reference_exists": bool(fired),
            "forecast_gate_suppresses_every_track": available == 0,
        },
    }


def strip_path_dependent(value):
    """Drop the output-directory-dependent checkpoint file hashes before comparing runs."""
    if isinstance(value, dict):
        return {
            key: strip_path_dependent(item)
            for key, item in value.items()
            if key not in PATH_DEPENDENT
        }
    if isinstance(value, list):
        return [strip_path_dependent(item) for item in value]
    return value


def report(dataset: Path, output: Path) -> dict:
    """Write the behaviour report and refuse it unless the set and field-v1 still check out."""
    frozen = read_json(output / "set.json")
    measurement = read_json(output / "measurement.json")
    identity = field_v1_identity(dataset)
    if (
        frozen["fingerprint"] != measurement["set_fingerprint"]
        or set_fingerprint(frozen["intervals"]) != frozen["fingerprint"]
        or measurement["field_v1"] != identity
    ):
        raise ValueError("the set, its measurement and the installed field-v1 disagree")
    if SET_MANIFEST.is_file() and read_json(SET_MANIFEST)["fingerprint"] != frozen["fingerprint"]:
        raise ValueError("the committed set manifest carries a different fingerprint")
    intervals = adjudicate(measurement)
    record = {
        "schema_version": 1,
        "set_version": frozen["set_version"],
        "set_fingerprint": frozen["fingerprint"],
        "set_manifest": str(SET_MANIFEST.relative_to(PROJECT)),
        "review_record": str(REVIEW_RECORD.relative_to(PROJECT)),
        "field_v1": identity,
        "detector": measurement["detector"],
        "instrument_check": measurement["instrument_check"],
        "adjudication_rule": frozen["adjudication_rule"],
        "presence_review": intervals["reviewer"],
        "presence_review_method": intervals["method"],
        "totals": {
            "intervals": len(intervals["intervals"]),
            "frames": sum(row["frames"] for row in intervals["intervals"].values()),
            "abstentions": frozen["totals"]["abstentions"],
            "detections": sum(
                row["detections"]["total"] for row in intervals["intervals"].values()
            ),
            "detections_above_high_gate": sum(
                row["detections"].get("above_high_gate", 0)
                for row in intervals["intervals"].values()
            ),
            "detections_between_gates": sum(
                row["detections"].get("between_gates", 0) for row in intervals["intervals"].values()
            ),
            "confirmed_instance_frames": sum(
                row["tracks"]["confirmed_instance_frames"]
                for row in intervals["intervals"].values()
            ),
            "instances_reviewed": sum(
                len(row["tracks"]["instances"]) for row in intervals["intervals"].values()
            ),
            "false_instances": sum(
                row["false_instances"] for row in intervals["intervals"].values()
            ),
            "unresolved_instances": sum(
                row["instance_counts"]["unresolved"] for row in intervals["intervals"].values()
            ),
            "tissue_identifiable_instances": sum(
                row["instance_counts"]["tissue_identifiable"]
                for row in intervals["intervals"].values()
            ),
            "forecasts_available": sum(
                row["forecast"]["forecasts_available"] for row in intervals["intervals"].values()
            ),
            "track_records": sum(
                row["forecast"]["track_records"] for row in intervals["intervals"].values()
            ),
        },
        "intervals": intervals["intervals"],
        "verdict": verdict(intervals["intervals"]),
    }
    committed = read_json(REPORT) if REPORT.is_file() else None
    if committed is not None and strip_path_dependent(committed) != strip_path_dependent(record):
        raise ValueError("the rebuilt report differs from the committed one")
    write_json(output / "report.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_cmd = commands.add_parser("freeze")
    freeze_cmd.add_argument("--dataset", type=Path, required=True)
    freeze_cmd.add_argument("--corpus", type=Path, required=True)
    fit_cmd = commands.add_parser("fit")
    fit_cmd.add_argument("--dataset", type=Path, required=True)
    fit_cmd.add_argument("--checkpoint", type=Path, required=True)
    measure_cmd = commands.add_parser("measure")
    measure_cmd.add_argument("--dataset", type=Path, required=True)
    measure_cmd.add_argument("--corpus", type=Path, required=True)
    report_cmd = commands.add_parser("report")
    report_cmd.add_argument("--dataset", type=Path, required=True)
    for command in (freeze_cmd, fit_cmd, measure_cmd, report_cmd):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        record = freeze(args.dataset, args.corpus, args.output)
        print(f"froze {len(record['intervals'])} intervals {record['fingerprint']}")
    elif args.command == "fit":
        record = fit(args.dataset, args.checkpoint, args.output)
        print(f"fitted {record['arm']} {record['last_checkpoint_sha256']}")
    elif args.command == "measure":
        record = measure(args.dataset, args.corpus, args.output)
        print(f"measured {len(record['intervals'])} intervals {record['set_fingerprint']}")
    else:
        record = report(args.dataset, args.output)
        print(f"reported {len(record['intervals'])} intervals {record['set_fingerprint']}")


if __name__ == "__main__":
    main()
