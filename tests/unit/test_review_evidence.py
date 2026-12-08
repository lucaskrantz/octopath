from hashlib import sha256

import cv2
import numpy as np
import pytest

from octopus.datasets.acquire import media_info
from octopus.datasets.manifest import Annotation, Asset, Labels, Source, labels_path, save_rows
from octopus.datasets.validate import validate
from octopus.io import checksum, fingerprint, write_json
from octopus.video.decode import Decoder


def seed_review(root, media, media_type, annotation, review_range, frames):
    asset = Asset(
        asset_id="synthetic",
        source_id="test",
        recording_group_id="test",
        video_id=annotation.video_id,
        relative_path=media.name,
        sha256=checksum(media),
        size_bytes=media.stat().st_size,
        media_type=media_type,
        license_status="verified",
        annotation_status="reviewed",
        **media_info(media, media_type),
    )
    source = Source(
        source_id="test",
        reference="synthetic fixture",
        creator="test",
        version="test-1",
        license="synthetic test fixture",
        attribution="generated",
        permitted_uses=["annotation"],
        access="local",
        status="verified",
        notes="temporary",
        acquired_on="2026-12-01",
    )
    save_rows(root, "sources", [source])
    save_rows(root, "media", [asset])

    prompt = "Review the supplied frames for octopus boxes and negatives."
    prompt_hash = sha256(prompt.encode("utf-8")).hexdigest()
    labels = Labels(
        asset_id=asset.asset_id,
        reviewed_by=f"agent:test-model@{prompt_hash[:12]}",
        exhaustive=True,
        reviewed_ranges=[review_range],
        annotations=[annotation],
    )
    write_json(labels_path(root, asset.asset_id), labels.model_dump(mode="json"))
    evidence_path = root / "annotations" / "evidence" / "synthetic.json"
    evidence = {
        "schema_version": 1,
        "asset_id": asset.asset_id,
        "asset_sha256": asset.sha256,
        "prompt": prompt,
        "prompt_sha256": prompt_hash,
        "schema_sha256": fingerprint(Labels.model_json_schema()),
        "labels_sha256": fingerprint(labels.model_dump(mode="json")),
        "response": "One annotated frame and all remaining reviewed frames are negative.",
        "frames": frames,
    }
    return asset, labels, evidence_path, evidence


@pytest.fixture
def video_review(tmp_path, synthetic_video):
    positive, negative = list(Decoder(synthetic_video))[2:4]
    annotation = Annotation(
        video_id="test",
        frame_index=positive.index,
        timestamp_s=positive.timestamp,
        track_id=0,
        bbox_xyxy=(2, 4, 30, 35),
    )
    frames = [
        {"frame_index": frame.index, "sha256": sha256(frame.image.tobytes()).hexdigest()}
        for frame in (positive, negative)
    ]
    return seed_review(tmp_path, synthetic_video, "video", annotation, (2, 3), frames)


def test_agent_review_accepts_matching_evidence(tmp_path, video_review):
    _, _, path, evidence = video_review
    write_json(path, evidence)
    report = validate(tmp_path)
    assert not report["errors"]
    assert report["coverage"]["reviewed_negative_frames"] == 1


@pytest.mark.parametrize("status", ["draft", "reviewed"])
def test_agent_review_requires_evidence_file(tmp_path, video_review, status):
    asset, _, _, _ = video_review
    asset.annotation_status = status
    save_rows(tmp_path, "media", [asset])
    assert validate(tmp_path)["errors"] == [
        "synthetic: missing agent review evidence file annotations/evidence/synthetic.json"
    ]


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("asset_sha256", "asset ID or SHA-256 differs from media"),
        ("prompt_sha256", "prompt SHA-256 mismatch"),
        ("schema_sha256", "schema SHA-256 mismatch"),
        ("labels_sha256", "labels SHA-256 mismatch"),
    ],
)
def test_agent_review_rejects_mismatched_hash(tmp_path, video_review, field, error):
    _, _, path, evidence = video_review
    evidence[field] = "0" * 64
    write_json(path, evidence)
    assert error in validate(tmp_path)["errors"][0]


def test_agent_review_checks_signer_prompt_prefix(tmp_path, video_review):
    asset, labels, path, evidence = video_review
    labels.reviewed_by = "agent:test-model@0000"
    write_json(labels_path(tmp_path, asset.asset_id), labels.model_dump(mode="json"))
    evidence["labels_sha256"] = fingerprint(labels.model_dump(mode="json"))
    write_json(path, evidence)
    assert "prompt SHA-256 mismatch" in validate(tmp_path)["errors"][0]


def test_agent_review_checks_negative_frame_coverage_and_hash(tmp_path, video_review):
    _, _, path, evidence = video_review
    negative = evidence["frames"].pop()
    write_json(path, evidence)
    assert "missing SHA-256 for frame 3" in validate(tmp_path)["errors"][0]

    negative["sha256"] = "0" * 64
    evidence["frames"].append(negative)
    write_json(path, evidence)
    assert "SHA-256 mismatch for frame 3" in validate(tmp_path)["errors"][0]


def test_agent_review_hashes_a_still_as_the_acquired_file(tmp_path):
    path = tmp_path / "synthetic.png"
    assert cv2.imwrite(str(path), np.full((40, 60, 3), 50, dtype=np.uint8))
    annotation = Annotation(frame_index=0, timestamp_s=0, track_id=0, bbox_xyxy=(2, 4, 30, 35))
    frames = [{"frame_index": 0, "sha256": checksum(path)}]
    _, _, path, evidence = seed_review(tmp_path, path, "image", annotation, (0, 0), frames)
    write_json(path, evidence)
    assert not validate(tmp_path)["errors"]

    evidence["frames"][0]["sha256"] = "0" * 64
    write_json(path, evidence)
    assert "SHA-256 mismatch for frame 0" in validate(tmp_path)["errors"][0]
