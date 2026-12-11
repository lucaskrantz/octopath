from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Device = Literal["auto", "cpu", "cuda", "mps"]
CameraMode = Literal["auto", "static", "stabilized"]
BaselineName = Literal["stationary", "constant_velocity", "kalman"]
DetectorModel = Literal["yolox-nano", "rfdetr-nano"]

# The image size each detector family resolves to when a config leaves `input_size` unset.
# RF-DETR Nano's native resolution is 384 and every field-v1 report from T-012 scores it there;
# YOLOX-Nano keeps the pilot's 416. A config that sets `input_size` explicitly keeps that value.
DEFAULT_INPUT_SIZES: dict[DetectorModel, int] = {"yolox-nano": 416, "rfdetr-nano": 384}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class DetectorConfig(Config):
    model: DetectorModel = "yolox-nano"
    num_classes: Literal[1] = 1
    class_names: tuple[Literal["octopus"]] = ("octopus",)
    input_size: int = Field(416, ge=128, le=1280, multiple_of=32)
    max_epochs: int = Field(100, gt=0)
    patience: int = Field(20, gt=0)
    batch_size: Literal["auto"] | int = Field("auto")
    seed: int = Field(42, ge=0)
    pretrained: bool = True
    device: Device = "auto"
    confidence: float = Field(0.10, gt=0, le=1)
    nms_iou: float = Field(0.45, gt=0, lt=1)
    optimizer: Literal["SGD", "AdamW"] = "SGD"
    learning_rate: float = Field(0.01, gt=0)

    @model_validator(mode="after")
    def valid_batch(self) -> DetectorConfig:
        if isinstance(self.batch_size, int) and self.batch_size < 1:
            raise ValueError("batch_size must be positive or auto")
        return self

    @model_validator(mode="after")
    def resolve_input_size(self) -> DetectorConfig:
        if "input_size" not in self.model_fields_set:
            self.input_size = DEFAULT_INPUT_SIZES[self.model]
        return self


class TrackerConfig(Config):
    backend: Literal["bytetrack", "botsort"] = "bytetrack"
    high_confidence: float = Field(0.5, gt=0, le=1)
    low_confidence: float = Field(0.1, gt=0, le=1)
    high_match_iou: float = Field(0.25, gt=0, le=1)
    low_match_iou: float = Field(0.3, gt=0, le=1)
    minimum_confirmed_observations: int = Field(3, ge=1)
    lost_seconds: float = Field(0.8, gt=0)
    appearance_weight: float = Field(0.35, ge=0, le=1)

    @model_validator(mode="after")
    def valid_confidence(self) -> TrackerConfig:
        if self.low_confidence >= self.high_confidence:
            raise ValueError("low_confidence must be below high_confidence")
        return self


class CameraConfig(Config):
    mode: CameraMode = "auto"
    min_matches: int = Field(20, ge=4)
    min_inlier_ratio: float = Field(0.65, gt=0, le=1)
    max_residual_px: float = Field(2.0, gt=0)
    static_motion_px: float = Field(1.0, gt=0)
    max_step_fraction: float = Field(0.12, gt=0, lt=1)
    max_drift_fraction: float = Field(0.3, gt=0, lt=1)
    cut_histogram_distance: float = Field(0.7, gt=0, le=1)
    max_frame_gap_s: float = Field(1.0, gt=0)
    recovery_frames: int = Field(3, ge=1)


class ForecastConfig(Config):
    sample_rate_hz: int = Field(5, ge=1, le=30)
    observation_seconds: float = Field(2.0, gt=0, le=10)
    prediction_seconds: float = Field(2.0, gt=0, le=2)
    min_valid_history_fraction: float = Field(0.8, gt=0, le=1)
    max_observation_gap_seconds: float = Field(0.4, gt=0)
    minimum_confirmed_observations: int = Field(3, ge=1)
    velocity_window_s: float = Field(0.8, gt=0)
    process_noise: float = Field(20, gt=0)
    measurement_noise: float = Field(4, gt=0)
    max_target_gap_s: float = Field(0.25, gt=0)
    moving_threshold_diagonal: float = Field(0.012, gt=0)
    noninferiority_fraction: float = Field(0.05, ge=0)
    hidden_size: int = Field(64, ge=1)
    learning_rate: float = Field(0.001, gt=0)
    batch_size: int = Field(64, ge=1)
    max_epochs: int = Field(100, ge=1)
    patience: int = Field(15, ge=1)
    gradient_clip: float = Field(1.0, gt=0)
    seed: int = Field(42, ge=0)
    device: Device = "cpu"
    nominal_coverage: float = Field(0.9, gt=0, lt=1)
    minimum_calibration_groups: int = Field(5, ge=2)
    minimum_calibration_samples: int = Field(30, ge=1)

    @property
    def past_steps(self) -> int:
        return round(self.observation_seconds * self.sample_rate_hz) + 1

    @property
    def future_steps(self) -> int:
        return round(self.prediction_seconds * self.sample_rate_hz)

    def horizon_steps(self, horizon: float) -> int:
        steps = horizon * self.sample_rate_hz
        if not math.isfinite(steps) or not math.isclose(steps, round(steps), abs_tol=1e-8):
            raise ValueError("horizon must be a multiple of the sample interval")
        if not 1 <= round(steps) <= self.future_steps:
            raise ValueError(f"horizon must be positive and at most {self.prediction_seconds}s")
        return round(steps)

    @model_validator(mode="after")
    def valid_grids(self) -> ForecastConfig:
        self.horizon_steps(self.prediction_seconds)
        steps = self.observation_seconds * self.sample_rate_hz
        if steps < 1 or not math.isclose(steps, round(steps), abs_tol=1e-8):
            raise ValueError("observation_seconds must span whole sample intervals")
        return self


class RenderConfig(Config):
    preset: Literal["compact", "diagnostic"] = "compact"
    visible_confidence: float = Field(0.5, ge=0, le=1)
    trail_seconds: float = Field(3.0, gt=0, le=30)
    uncertainty: bool = True
    audio: bool = False
    box_color: tuple[int, int, int] = (230, 82, 30)
    forecast_color: tuple[int, int, int] = (30, 240, 250)

    @model_validator(mode="after")
    def valid_colors(self) -> RenderConfig:
        if any(not 0 <= channel <= 255 for channel in self.box_color + self.forecast_color):
            raise ValueError("overlay color channels must be in [0, 255]")
        return self


class PipelineConfig(Config):
    detector: DetectorConfig = Field(default_factory=lambda: DetectorConfig.model_validate({}))
    tracker: TrackerConfig = Field(default_factory=lambda: TrackerConfig.model_validate({}))
    forecast: ForecastConfig = Field(default_factory=lambda: ForecastConfig.model_validate({}))
    camera: CameraConfig = Field(default_factory=lambda: CameraConfig.model_validate({}))
    render: RenderConfig = Field(default_factory=lambda: RenderConfig.model_validate({}))

    @model_validator(mode="after")
    def association_thresholds(self) -> PipelineConfig:
        if self.detector.confidence > self.tracker.low_confidence:
            raise ValueError("detector confidence must be at or below tracker low_confidence")
        return self


Configuration = TypeVar("Configuration", bound=Config)


def load_config(
    schema: type[Configuration], path: Path | None, overrides: dict | None = None
) -> Configuration:
    values = {}
    if path is not None:
        values = yaml.safe_load(path.read_text()) or {}
        if not isinstance(values, dict):
            raise ValueError(f"expected a YAML mapping in {path}")
        schema.model_validate(values)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(values.get(key), dict):
            values[key] = {**values[key], **value}
        else:
            values[key] = value
    return schema.model_validate(values)
