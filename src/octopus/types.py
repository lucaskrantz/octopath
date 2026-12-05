from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

Image = NDArray[np.uint8]
Point = tuple[float, float]
Box = tuple[float, float, float, float]
Matrix = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
ForecastStatus = Literal[
    "available",
    "insufficient_history",
    "unconfirmed",
    "lost",
    "stale_observation",
    "camera_unreliable",
    "model_unavailable",
    "invalid_input",
]


@dataclass(frozen=True)
class VideoFrame:
    index: int
    pts: int
    time_base: Fraction
    duration: Fraction | None
    image: Image

    @property
    def timestamp(self) -> float:
        return float(self.pts * self.time_base)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Detection(Record):
    detection_id: int = Field(ge=0)
    class_name: Literal["octopus"] = "octopus"
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: Box

    @model_validator(mode="after")
    def valid_box(self) -> Detection:
        if area(self.bbox_xyxy) <= 0:
            raise ValueError("detection box must have positive area")
        return self


class CameraState(Record):
    status: Literal["static", "stabilized", "unreliable"]
    reference_id: str
    image_to_reference: Matrix | None
    reason: str | None = None

    @model_validator(mode="after")
    def valid_transform(self) -> CameraState:
        if (self.status == "unreliable") != (self.image_to_reference is None):
            raise ValueError("camera status and transform disagree")
        if self.image_to_reference is not None:
            if abs(np.linalg.det(self.image_to_reference)) < 1e-10:
                raise ValueError("singular camera transform")
        return self


class Uncertainty(Record):
    status: Literal["available", "unavailable"]
    method: str | None = None
    nominal_coverage: float | None = None
    validation_calibration_id: str | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def valid_fields(self) -> Uncertainty:
        fields = self.method, self.nominal_coverage, self.validation_calibration_id
        if self.status == "available":
            if not all(fields) or not 0 < float(self.nominal_coverage or 0) < 1:
                raise ValueError("available uncertainty requires method, coverage and identifier")
        elif any(value is not None for value in fields):
            raise ValueError("unavailable uncertainty requires null metadata")
        return self


class ForecastStep(Record):
    dt_s: float = Field(gt=0)
    target_timestamp_s: float
    reference_xy: Point
    projected_image_xy: Point | None
    uncertainty_radius_reference_px: float | None = Field(default=None, ge=0)


class Forecast(Record):
    model_id: str
    origin_timestamp_s: float
    reference_id: str
    position_reference: Literal["bbox_center"] = "bbox_center"
    sample_rate_hz: int = Field(gt=0)
    horizon_s: float = Field(gt=0, le=2)
    steps: list[ForecastStep]
    uncertainty: Uncertainty

    @model_validator(mode="after")
    def valid_grid(self) -> Forecast:
        if not self.steps or not math.isclose(
            len(self.steps) / self.sample_rate_hz, self.horizon_s
        ):
            raise ValueError("forecast step count disagrees with horizon")
        for index, step in enumerate(self.steps, 1):
            if not math.isclose(step.dt_s, index / self.sample_rate_hz, abs_tol=1e-8):
                raise ValueError("forecast steps do not follow the future grid")
            if not math.isclose(step.target_timestamp_s, self.origin_timestamp_s + step.dt_s):
                raise ValueError("forecast target timestamp disagrees with origin")
            if (
                self.uncertainty.status == "unavailable"
                and step.uncertainty_radius_reference_px is not None
            ):
                raise ValueError("an uncalibrated forecast cannot have an uncertainty radius")
        return self


class TrackRecord(Record):
    track_id: int = Field(gt=0)
    status: Literal["tentative", "confirmed", "lost"]
    observed: bool
    matched_detection_id: int | None
    bbox_xyxy: Box
    position_reference: Literal["bbox_center"] = "bbox_center"
    position_xy: Point
    reference_position_xy: Point | None
    last_observed_timestamp_s: float
    age_s: float = Field(ge=0)
    missing_duration_s: float = Field(ge=0)
    forecast_status: ForecastStatus
    forecast: Forecast | None = None
    forecast_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_state(self) -> TrackRecord:
        if self.observed != (self.matched_detection_id is not None):
            raise ValueError("observed tracks must reference a matched detection")
        if self.observed == (self.status == "lost"):
            raise ValueError("observed and lost states disagree")
        if (self.forecast_status == "available") != (self.forecast is not None):
            raise ValueError("forecast status and payload disagree")
        if self.forecast is not None and (not self.observed or self.status != "confirmed"):
            raise ValueError("forecasts require a confirmed observed track")
        return self


class FrameRecord(Record):
    schema_version: Literal[1] = 1
    video_id: str
    frame_index: int = Field(ge=0)
    timestamp_s: float
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    camera: CameraState
    detections: list[Detection]
    tracks: list[TrackRecord]
    inference_ms: Annotated[float, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def valid_references(self) -> FrameRecord:
        detections = {d.detection_id: d for d in self.detections}
        tracks = {t.track_id for t in self.tracks}
        if len(detections) != len(self.detections) or len(tracks) != len(self.tracks):
            raise ValueError("duplicate IDs within frame")
        for detection in self.detections:
            if (
                clip_box(detection.bbox_xyxy, self.image_width, self.image_height)
                != detection.bbox_xyxy
            ):
                raise ValueError("detection outside image bounds")
        matched = set()
        for track in self.tracks:
            if track.matched_detection_id is not None:
                detection = detections.get(track.matched_detection_id)
                if (
                    detection is None
                    or detection.bbox_xyxy != track.bbox_xyxy
                    or track.matched_detection_id in matched
                ):
                    raise ValueError("track detection reference is inconsistent")
                matched.add(track.matched_detection_id)
            if self.camera.status == "unreliable" and track.reference_position_xy is not None:
                raise ValueError("unreliable frames cannot have reference coordinates")
            if track.forecast is not None:
                if (
                    self.camera.status == "unreliable"
                    or track.forecast.reference_id != self.camera.reference_id
                    or not math.isclose(track.forecast.origin_timestamp_s, self.timestamp_s)
                ):
                    raise ValueError("forecast camera reference or origin is inconsistent")
        return self


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(first: Box, second: Box) -> float:
    intersection = area(
        (
            max(first[0], second[0]),
            max(first[1], second[1]),
            min(first[2], second[2]),
            min(first[3], second[3]),
        )
    )
    union = area(first) + area(second) - intersection
    return intersection / union if union else 0.0


def clip_box(box: Box, width: int, height: int) -> Box | None:
    if not all(math.isfinite(value) for value in box):
        return None
    x1, y1, x2, y2 = box
    clipped = (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
    return clipped if area(clipped) else None


def center(box: Box) -> Point:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def transform(point: Point, matrix: Matrix | np.ndarray) -> Point:
    x, y, w = np.asarray(matrix) @ (*point, 1.0)
    if abs(w) < 1e-10 or not np.isfinite((x, y, w)).all():
        raise ValueError("invalid point projection")
    return float(x / w), float(y / w)
