from collections import deque
from dataclasses import dataclass

import numpy as np

from octopus.config import ForecastConfig
from octopus.types import Point


@dataclass(frozen=True)
class Observation:
    timestamp: float
    position: Point
    size: Point


@dataclass(frozen=True)
class History:
    timestamps: np.ndarray
    positions: np.ndarray
    sizes: np.ndarray
    valid: np.ndarray
    ages: np.ndarray
    observations: tuple[Observation, ...]


def prune(points: deque[Observation], now: float, config: ForecastConfig) -> None:
    cutoff = now - config.observation_seconds - config.max_observation_gap_seconds
    while points and points[0].timestamp < cutoff - 1e-8:
        points.popleft()


def sample(points: deque[Observation], now: float, config: ForecastConfig) -> History | None:
    if not points or abs(points[-1].timestamp - now) > 1e-7:
        return None
    times = now + (np.arange(config.past_steps) - config.past_steps + 1) / config.sample_rate_hz
    if points[0].timestamp > times[0] + 1e-8:
        return None
    observed = tuple(points)
    stamps = np.array([point.timestamp for point in observed])
    indices = np.searchsorted(stamps, times + 1e-8, side="right") - 1
    ages = np.maximum(0, times - stamps[indices])
    # A previous observation is fresh within one grid interval, subject to the gap limit.
    valid = ages < min(1 / config.sample_rate_hz, config.max_observation_gap_seconds) + 1e-8
    relevant_gaps = np.diff(stamps)[indices[0] :]
    if (
        valid.mean() < config.min_valid_history_fraction
        or ages[0] > config.max_observation_gap_seconds + 1e-8
        or (relevant_gaps > config.max_observation_gap_seconds + 1e-8).any()
    ):
        return None
    return History(
        times,
        np.array([p.position for p in observed])[indices],
        np.array([p.size for p in observed])[indices],
        valid,
        ages,
        observed,
    )
