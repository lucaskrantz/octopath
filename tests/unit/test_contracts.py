from collections import deque
from fractions import Fraction

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from octopus.config import CameraConfig, ForecastConfig, PipelineConfig, TrackerConfig, load_config
from octopus.datasets.convert import yolo_label
from octopus.datasets.split import groups_split
from octopus.forecasting.baselines import Baseline, features
from octopus.tracking.association import AssociationTracker
from octopus.tracking.history import Observation, prune, sample
from octopus.types import Detection, VideoFrame, clip_box, transform
from octopus.video.camera import Camera


def test_bbox_and_group_assignment():
    assert clip_box((-2, 2, 100, 30), 80, 40) == (0, 2, 80, 30)
    assert clip_box((0, 0, float("nan"), 2), 80, 40) is None
    assert yolo_label((0, 0, 80, 20), 80, 40) == "0 0.5 0.25 1 0.5"
    with pytest.raises(ValueError, match="out-of-bounds"):
        yolo_label((0, 0, 0, 20), 80, 40)
    groups = [f"source{i}" for i in range(20)]
    assignment = groups_split(groups, 42)
    assert assignment == groups_split(groups[::-1] + groups[:2], 42)
    assert list(assignment.values()).count("train") == 14


def test_yaml_precedence(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("camera:\n  mode: auto\n  min_matches: 12\n")
    config = load_config(PipelineConfig, path, {"camera": {"mode": "static"}})
    assert config.camera.mode == "static"
    assert config.camera.min_matches == 12
    path.write_text("forecast:\n  invented_key: 42\n")
    with pytest.raises(ValidationError, match="invented_key"):
        load_config(PipelineConfig, path)


def test_tracker_id_recovery_and_namespace():
    tracker = AssociationTracker(TrackerConfig())
    image = np.zeros((70, 120, 3), dtype=np.uint8)
    a = Detection(detection_id=0, confidence=0.9, bbox_xyxy=(10, 10, 30, 30))
    b = Detection(detection_id=1, confidence=0.8, bbox_xyxy=(70, 10, 90, 30))
    for i in range(3):
        tracks = tracker.update([a, b], i / 10, image)
    assert [t.observations for t in tracks] == [3, 3]
    assert [t.track_id for t in tracks] == [1, 2]
    lost = tracker.update([], 0.3, image)
    assert all(t.detection is None for t in lost)
    recovered = tracker.update([b, a], 0.4, image)
    assert [t.detection.detection_id for t in recovered] == [0, 1]
    low = a.model_copy(update={"confidence": 0.2})
    assert tracker.update([low], 0.5, image)[0].detection == low
    assert tracker.update([], 1.4, image) == []
    tracker.reset()
    assert tracker.update([a], 0, image)[0].track_id == 3


def test_causal_sampling_and_baselines():
    cfg = ForecastConfig()
    history = deque()
    for i in range(101):
        t = i / 10
        history.append(Observation(t, (2 * t, 3 * t), (8, 4)))
        prune(history, t, cfg)
    assert len(history) <= 25
    past = sample(history, 10, cfg)
    assert past is not None
    assert past.positions.shape == (11, 2)
    assert features(past, 100).shape == (11, 11)
    assert sample(history, 11, cfg) is None
    expected = np.arange(0.2, 2.01, 0.2)[:, None] * np.array([2, 3]) / 100
    np.testing.assert_allclose(Baseline("constant_velocity", cfg).predict(past, 100), expected)
    np.testing.assert_allclose(Baseline("stationary", cfg).predict(past, 100), 0)
    assert Baseline("kalman", cfg).predict(past, 100).shape == (10, 2)
    sparse = deque([p for p in history if not 8.3 < p.timestamp < 9.0])
    assert sample(sparse, 10, cfg) is None


def test_camera_inverse_unreliable_cut_and_motion():
    rng = np.random.default_rng(42)
    base = rng.integers(10, 210, (140, 180, 3), dtype=np.uint8)
    estimator = Camera(CameraConfig(recovery_frames=2))

    def update(index, image):
        return estimator.update(VideoFrame(index, index, Fraction(1, 10), None, image), [])

    first = update(0, base)
    assert first.status == "unreliable"
    for i in (1, 2, 3):
        moved = cv2.warpAffine(base, np.float32([[1, 0, 2 * i], [0, 1, i]]), (180, 140))
        state = update(i, moved)
    assert state.status == "stabilized"
    assert state.image_to_reference is not None
    point = transform((100, 80), state.image_to_reference)
    assert point == pytest.approx((94, 77), abs=0.3)
    assert transform(point, np.linalg.inv(state.image_to_reference)) == pytest.approx((100, 80))
    dark = update(4, np.zeros_like(base))
    assert dark.status == "unreliable"
    assert dark.reference_id != state.reference_id
