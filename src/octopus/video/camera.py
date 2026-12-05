from __future__ import annotations

import math
from typing import cast

import cv2
import numpy as np

from octopus.config import CameraConfig
from octopus.types import Box, CameraState, Matrix, VideoFrame


class Camera:
    """Causal background affine registration with conservative reset and quality gates."""

    def __init__(self, config: CameraConfig):
        self.config = config
        self.scene = 0
        self.previous: np.ndarray | None = None
        self.previous_stamp: float | None = None
        self.previous_boxes: list[Box] = []
        self.reference = np.eye(3)
        self.step = np.eye(3)
        self.streak = 0
        self.moving = config.mode == "stabilized"

    def update(self, frame: VideoFrame, foreground: list[Box]) -> CameraState:
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        previous, stamp, boxes = self.previous, self.previous_stamp, self.previous_boxes
        self.previous, self.previous_stamp, self.previous_boxes = gray, frame.timestamp, foreground
        self.step = np.eye(3)
        if previous is None or stamp is None:
            return self._state("initial_frame")
        discontinuity = (
            gray.shape != previous.shape or frame.timestamp - stamp > self.config.max_frame_gap_s
        )
        if discontinuity or self._cut(previous, gray):
            self._reset()
            return self._state("scene_reset")
        if self.config.mode == "static":
            return self._state()
        motion = self._estimate(previous, gray, boxes, foreground)
        if motion is None:
            if self.streak:
                self._reset()
            return self._state("insufficient_background_match")
        self.step, magnitude = motion
        self.streak += 1
        self.reference = self.reference @ np.linalg.inv(self.step)
        height, width = gray.shape
        diagonal = math.hypot(width, height)
        corners = np.array([[0, 0], [width, 0], [0, height], [width, height]])
        projected = corners @ self.reference[:2, :2].T + self.reference[:2, 2]
        accumulated = np.linalg.norm(projected - corners, axis=1).max()
        scale = np.linalg.norm(self.reference[:2, 0])
        if accumulated > diagonal * self.config.max_drift_fraction or not 0.75 < scale < 1.25:
            self._reset()
            return self._state("reference_drift")
        if not self.moving and (
            magnitude > self.config.static_motion_px
            or accumulated > self.config.static_motion_px * self.config.recovery_frames
        ):
            self.scene += 1
            self.moving = True
        return self._state()

    def _reset(self) -> None:
        self.scene += 1
        self.streak = 0
        self.reference = np.eye(3)
        self.moving = self.config.mode == "stabilized"

    def _state(self, reason: str | None = None) -> CameraState:
        reference_id = f"scene-{self.scene:04}"
        if self.config.mode == "static":
            return CameraState(
                status="static",
                reference_id=reference_id,
                image_to_reference=cast(Matrix, tuple(map(tuple, np.eye(3)))),
                reason=reason,
            )
        if reason or self.streak < self.config.recovery_frames:
            return CameraState(
                status="unreliable",
                reference_id=reference_id,
                image_to_reference=None,
                reason=reason or "reference_warmup",
            )
        reference = self.reference if self.moving else np.eye(3)
        matrix = cast(Matrix, tuple(map(tuple, reference.tolist())))
        return CameraState(
            status="stabilized" if self.moving else "static",
            reference_id=reference_id,
            image_to_reference=matrix,
        )

    def _cut(self, previous: np.ndarray, current: np.ndarray) -> bool:
        histograms = [
            cv2.normalize(
                cv2.calcHist([image], [0], None, [32], [0, 256]),
                np.empty((32, 1), dtype=np.float32),
                alpha=1,
                norm_type=cv2.NORM_L1,
            )
            for image in (previous, current)
        ]
        return (
            cv2.compareHist(histograms[0], histograms[1], cv2.HISTCMP_BHATTACHARYYA)
            > self.config.cut_histogram_distance
        )

    def _estimate(
        self, previous: np.ndarray, current: np.ndarray, old_boxes: list[Box], boxes: list[Box]
    ) -> tuple[np.ndarray, float] | None:
        mask = np.full(previous.shape, 255, dtype=np.uint8)
        for x1, y1, x2, y2 in old_boxes:
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 0, -1)
        detected = cv2.goodFeaturesToTrack(previous, 500, 0.01, 7, mask=mask)
        if detected is None or len(detected) < self.config.min_matches:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, detected, np.empty_like(detected)
        )
        if moved is None or status is None:
            return None
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            current, previous, moved, np.empty_like(moved)
        )
        if backward is None or backward_status is None:
            return None
        good = (status.ravel() > 0) & (backward_status.ravel() > 0)
        good &= np.linalg.norm((backward - detected).reshape(-1, 2), axis=1) < 1.5
        points = moved.reshape(-1, 2)
        for x1, y1, x2, y2 in boxes:
            x, y = points.T
            good &= ~((x >= x1) & (x <= x2) & (y >= y1) & (y <= y2))
        source, target = detected.reshape(-1, 2)[good], points[good]
        if len(source) < self.config.min_matches:
            return None
        affine, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=self.config.max_residual_px
        )
        if affine is None or inliers is None:
            return None
        accepted = inliers.ravel().astype(bool)
        if (
            accepted.sum() < self.config.min_matches
            or accepted.mean() < self.config.min_inlier_ratio
        ):
            return None
        height, width = current.shape
        span = np.ptp(source[accepted], axis=0)
        if min(span / (width, height)) < 0.2:
            return None
        residual = np.linalg.norm(
            source[accepted] @ affine[:, :2].T + affine[:, 2] - target[accepted], axis=1
        )
        corners = np.array([[0, 0], [width, 0], [0, height], [width, height]])
        magnitude = float(
            np.linalg.norm(corners @ affine[:, :2].T + affine[:, 2] - corners, axis=1).max()
        )
        scale = np.linalg.norm(affine[:, 0])
        if (
            np.median(residual) > self.config.max_residual_px
            or magnitude > math.hypot(width, height) * self.config.max_step_fraction
            or not 0.9 < scale < 1.1
        ):
            return None
        return np.vstack((affine, (0, 0, 1))), magnitude
