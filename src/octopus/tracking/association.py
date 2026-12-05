from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from octopus.config import TrackerConfig
from octopus.types import Box, Detection, Image, center, iou


def associate(scores: np.ndarray, valid: np.ndarray) -> list[tuple[int, int]]:
    if not scores.size:
        return []
    # Maximizing valid matches takes precedence over similarity.
    cost = np.where(valid, -scores - min(scores.shape) - 1, 0)
    rows, columns = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, columns, strict=True) if valid[i, j]]


def measurement(box: Box) -> np.ndarray:
    return np.array((*center(box), box[2] - box[0], box[3] - box[1]))


@dataclass
class Track:
    track_id: int
    start: float
    last_seen: float
    timestamp: float
    detection: Detection | None
    state: np.ndarray
    covariance: np.ndarray
    appearance: np.ndarray | None
    observations: int = 1

    @property
    def box(self) -> Box:
        if self.detection is not None:
            return self.detection.bbox_xyxy
        x, y, w, h = self.state[:4].tolist()
        w, h = max(1, w), max(1, h)
        return x - w / 2, y - h / 2, x + w / 2, y + h / 2

    def predict(self, now: float, motion: np.ndarray | None) -> None:
        dt = now - self.timestamp
        self.timestamp = now
        self.detection = None
        transition = np.eye(8)
        transition[:4, 4:] = dt * np.eye(4)
        scale = max(4.0, self.state[3]) / 20
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + np.eye(8) * scale**2
        if motion is not None:
            rotation, size_scale = motion[:2, :2], np.linalg.norm(motion[:2, 0])
            jacobian = np.zeros((8, 8))
            jacobian[:2, :2] = jacobian[4:6, 4:6] = rotation
            jacobian[2:4, 2:4] = jacobian[6:8, 6:8] = np.eye(2) * size_scale
            self.state = jacobian @ self.state
            self.state[:2] += motion[:2, 2]
            self.covariance = jacobian @ self.covariance @ jacobian.T

    def update(self, detection: Detection, appearance: np.ndarray | None) -> None:
        noise = (max(4.0, self.state[3]) / 20) ** 2
        innovation = self.covariance[:4, :4] + np.eye(4) * noise
        gain = np.linalg.solve(innovation, self.covariance[:4, :]).T
        self.state += gain @ (measurement(detection.bbox_xyxy) - self.state[:4])
        self.covariance -= gain @ self.covariance[:4, :]
        self.detection = detection
        self.last_seen = self.timestamp
        self.observations += 1
        if appearance is not None:
            self.appearance = (
                appearance
                if self.appearance is None
                else (self.appearance * 0.9 + appearance * 0.1)
            )


def descriptor(image: Image, box: Box) -> np.ndarray | None:
    x1, y1, x2, y2 = map(int, box)
    crop = image[y1:y2, x1:x2]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return histogram / histogram.sum()


class AssociationTracker:
    """Timestamped ByteTrack association, with BoT-SORT motion/appearance variant."""

    def __init__(self, config: TrackerConfig):
        self.config = config
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.last_timestamp: float | None = None

    def reset(self) -> None:
        self.tracks.clear()
        self.last_timestamp = None

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        image: Image,
        motion: np.ndarray | None = None,
    ) -> list[Track]:
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError("tracker timestamps must increase")
        self.last_timestamp = timestamp
        cfg = self.config
        active_ids = {t.track_id for t in self.tracks.values() if t.detection is not None}
        for track in list(self.tracks.values()):
            if timestamp - track.last_seen > cfg.lost_seconds:
                del self.tracks[track.track_id]
            else:
                track.predict(timestamp, motion if cfg.backend == "botsort" else None)
        high = [d for d in detections if d.confidence >= cfg.high_confidence]
        low = [d for d in detections if cfg.low_confidence <= d.confidence < cfg.high_confidence]
        appearances = (
            {d.detection_id: descriptor(image, d.bbox_xyxy) for d in high}
            if cfg.backend == "botsort"
            else {}
        )
        tracks = list(self.tracks.values())
        confirmed = [t for t in tracks if t.observations >= cfg.minimum_confirmed_observations]
        tentative = [t for t in tracks if t.observations < cfg.minimum_confirmed_observations]
        high = self._match(confirmed, high, cfg.high_match_iou, appearances)
        self._match(
            [t for t in confirmed if t.detection is None and t.track_id in active_ids],
            low,
            cfg.low_match_iou,
            {},
        )
        high = self._match(tentative, high, cfg.high_match_iou, appearances)
        for track in tentative:
            if track.detection is None:
                del self.tracks[track.track_id]
        for detection in high:
            z = measurement(detection.bbox_xyxy)
            variance = max(4.0, z[3]) ** 2
            track = Track(
                self.next_id,
                timestamp,
                timestamp,
                timestamp,
                detection,
                np.r_[z, np.zeros(4)],
                np.diag([variance] * 4 + [variance * 4] * 4),
                appearances.get(detection.detection_id),
            )
            self.tracks[track.track_id] = track
            self.next_id += 1
        return list(self.tracks.values())

    def _match(
        self,
        tracks: list[Track],
        detections: list[Detection],
        threshold: float,
        appearances: dict[int, np.ndarray | None],
    ) -> list[Detection]:
        overlap = np.zeros((len(tracks), len(detections)))
        scores = overlap.copy()
        for row, track in enumerate(tracks):
            for col, detection in enumerate(detections):
                similarity = iou(track.box, detection.bbox_xyxy)
                overlap[row, col] = similarity
                appearance = appearances.get(detection.detection_id)
                if track.appearance is not None and appearance is not None:
                    color = 1 - cv2.compareHist(
                        track.appearance, appearance, cv2.HISTCMP_BHATTACHARYYA
                    )
                    weight = self.config.appearance_weight
                    similarity = similarity * (1 - weight) + color * weight
                scores[row, col] = similarity
        matches = associate(scores, overlap >= threshold)
        for row, col in matches:
            detection = detections[col]
            tracks[row].update(detection, appearances.get(detection.detection_id))
        used = {col for _, col in matches}
        return [d for i, d in enumerate(detections) if i not in used]
