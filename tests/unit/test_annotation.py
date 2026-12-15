import hashlib
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from octopus.annotation.extract import extract_one
from octopus.annotation.review import preview, validate
from octopus.annotation.worker import annotate, compare, reconcile, run_reviewer
from octopus.datasets.manifest import Asset, Labels, labels_path
from octopus.datasets.review_evidence import agent_frame_hashes
from octopus.discovery import review_one
from octopus.harvest import HarvestQueue
from octopus.io import read_json
from octopus.sampling import run_segment
from octopus.types import VideoFrame
from octopus.video.decode import Decoder
from octopus.video.encode import Encoder

FIXTURE = Path(__file__).parents[1] / "fixtures/discovery_shapes.py"


def answer(request, *boxes, verdict="positive"):
    return json.dumps(
        dict(
            pixels_sha256=request["pixels_sha256"],
            verdict=verdict,
            reason="synthetic silhouette test",
            objects=[
                dict(track_id=i + 1, bbox_xyxy=box, visibility=0.8, occluded=True, truncated=False)
                for i, box in enumerate(boxes)
            ],
        )
    )


@pytest.mark.parametrize("route", ["positive", "negative", "abstain", "excluded_overlay"])
def test_review_pipeline(tmp_path, route):
    path = tmp_path / "sample.mp4"
    with Encoder(path, 10) as encoder:
        for i, t in enumerate([0, 2, 3, 5, 6, 9, 10, 12]):
            image = np.full((108, 192, 3), 35 if i < 6 else 210, np.uint8)
            if i < 6:
                cv2.circle(image, (65, 50), 35, (0, 0, 220), -1)
                cv2.circle(image, (110, 50), 35, (0, 0, 180), -1)
                cv2.rectangle(image, (140, 65), (162, 90), (10, 240, 240), -1)
            encoder.push(VideoFrame(i, t, Fraction(1, 10), Fraction(1, 10), image), image)
    queue = HarvestQueue(tmp_path / "jobs.db")
    queue.ingest(path)
    result = run_segment(queue, "sampler")
    assert result["scenes"] >= 2
    review_one(queue, "discovery", [sys.executable, str(FIXTURE), "sensitive"])
    job = extract_one(queue, "worker", "candidate", "fixture", [(140, 65, 163, 91)])
    folder = Path(job["directory"])
    record = read_json(folder / "map.json")
    frames = list(Decoder(path))
    assert len(record["frames"]) == 3
    for frame, row in zip(Decoder(folder / "clip.nut"), record["frames"], strict=True):
        original = frames[row["source_frame"]]
        assert original.index < 6
        assert np.array_equal(frame.image, original.image)
        assert frame.pts * frame.time_base == original.pts * original.time_base
        assert row["pixels_sha256"] == hashlib.sha256(original.image.tobytes()).hexdigest()
    packet = folder / "packet"
    request = read_json(packet / "request.json")
    boxes = [[30, 15, 100, 86], [75, 15, 145 if route == "excluded_overlay" else 140, 86]]
    raw = (
        answer(request, *boxes)
        if route in ("positive", "excluded_overlay")
        else answer(request, verdict=route)
    )
    response = tmp_path / "a.json"
    response.write_text(raw)
    preview(packet, raw, tmp_path / "preview.png", (20, 10, 150, 90))
    assert cv2.imread(str(tmp_path / "preview.png")).shape == (80, 130, 3)
    a, b = job["reviews"]
    annotate(queue, "a", "agent-a", a, response)
    with pytest.raises(ValueError, match="missing completed"):
        reconcile(queue, job["job"], tmp_path)
    with pytest.raises(ValueError, match="different owner"):
        annotate(queue, "b", "agent-a", b, response)
    command = [
        sys.executable,
        "-c",
        """import json,sys,os
assert set(os.listdir())=={"request.json","key.png","grid.png","context.jpg"}
assert json.load(sys.stdin)==json.load(open("request.json"))
print(sys.argv[1])""",
        raw,
    ]
    annotate(queue, "b", "agent-b", b, command=command)
    report = reconcile(queue, job["job"], tmp_path)
    assert report["status"] == route
    asset = Asset.model_construct(asset_id=record["asset_id"], sha256=record["asset_sha256"])
    label_file = labels_path(tmp_path, asset.asset_id)
    if route in ("positive", "negative"):
        labels = Labels.model_validate(read_json(label_file))
        assert not labels.exhaustive and labels.reviewed_ranges == [(0, 0)]
        assert agent_frame_hashes(tmp_path, asset, labels) == {0: request["pixels_sha256"]}
        assert [list(o.bbox_xyxy) for o in labels.annotations] == (
            boxes if route == "positive" else []
        )
    else:
        assert not label_file.exists()
    (packet / "key.png").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="images changed"):
        reconcile(queue, job["job"], tmp_path)


def test_native_geometry():
    req = dict(width=100, height=100, pixels_sha256="a" * 64)

    def box(width):
        return validate(answer(req, [0, 0, width, 100]), req)

    for width, status in [(85, "positive"), (84, "refine"), (65, "refine"), (64, "adjudicate")]:
        assert compare(box(100), box(width), [])[0] == status
    with pytest.raises(ValueError, match="rectangle"):
        box(101)
    with pytest.raises(ValueError, match="another keyframe"):
        validate(answer(req, verdict="negative"), dict(req, pixels_sha256="b" * 64))
    with pytest.raises(ValueError, match="positives"):
        validate(answer(req, [0, 0, 1, 1], verdict="abstain"), req)
    assert compare(box(50), validate(answer(req, verdict="negative"), req), [])[0] == "adjudicate"


def test_pi_passes(tmp_path, monkeypatch):
    image = np.zeros((100, 100, 3), np.uint8)
    packet = tmp_path / "packet"
    packet.mkdir()
    for name in ("key.png", "grid.png", "context.jpg"):
        cv2.imwrite(str(packet / name), image)
    req = dict(width=100, height=100, pixels_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    (packet / "request.json").write_text(json.dumps(req))
    fake = tmp_path / "pi"
    fake.write_text(f"""#!{sys.executable}
import sys,os
assert set(["@key.png","@grid.png","@context.jpg","--no-session","--no-tools","test-model"])<=set(sys.argv)
if "@preview.png" in sys.argv:
    assert os.path.isfile("preview.png")
    print({answer(req, [1, 1, 99, 99])!r})
else:
    print({answer(req, [2, 2, 99, 99])!r})
""")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    adapter = Path(__file__).parents[2] / "tools/annotate/pi_reviewer.py"
    raw = run_reviewer(packet, [sys.executable, str(adapter), "test-model"])
    assert validate(raw, req).objects[0].bbox_xyxy == (1, 1, 99, 99)
