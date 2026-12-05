from dataclasses import dataclass

import numpy as np

from octopus.config import BaselineName, ForecastConfig
from octopus.tracking.history import History


@dataclass(frozen=True)
class Baseline:
    model_id: BaselineName
    config: ForecastConfig

    def predict(self, history: History, diagonal: float) -> np.ndarray:
        now = history.timestamps[-1]
        steps = np.arange(1, self.config.future_steps + 1)[:, None] / self.config.sample_rate_hz
        if self.model_id == "stationary":
            return np.zeros((self.config.future_steps, 2))
        if self.model_id == "constant_velocity":
            recent = [
                point
                for point in history.observations
                if now - point.timestamp <= self.config.velocity_window_s + 1e-8
            ]
            if len(recent) < 2:
                return np.zeros((self.config.future_steps, 2))
            times = np.array([point.timestamp - now for point in recent])
            positions = np.array([point.position for point in recent])
            times -= times.mean()
            velocity = times @ (positions - positions.mean(axis=0)) / (times @ times)
            return steps * velocity / diagonal
        state = self._kalman(history)
        return (state[:2] - history.positions[-1] + steps * state[2:]) / diagonal

    def _kalman(self, history: History) -> np.ndarray:
        first = history.observations[0]
        state = np.array((*first.position, 0.0, 0.0))
        covariance = np.diag([self.config.measurement_noise] * 2 + [100.0] * 2)
        previous = first.timestamp
        identity = np.eye(2)
        for point in history.observations[1:]:
            dt = point.timestamp - previous
            previous = point.timestamp
            transition = np.eye(4)
            transition[:2, 2:] = dt * identity
            acceleration = np.vstack((identity * dt**2 / 2, identity * dt))
            covariance = (
                transition @ covariance @ transition.T
                + self.config.process_noise * acceleration @ acceleration.T
            )
            state = transition @ state
            gain = np.linalg.solve(
                covariance[:2, :2] + identity * self.config.measurement_noise, covariance[:2, :]
            ).T
            state += gain @ (np.array(point.position) - state[:2])
            covariance -= gain @ covariance[:2, :]
        return state


def features(history: History, diagonal: float) -> np.ndarray:
    result = np.zeros((len(history.timestamps), 11), dtype=np.float32)
    result[:, :2] = (history.positions - history.positions[-1]) / diagonal
    result[:, 6:8] = history.sizes / diagonal
    result[:, 8] = history.valid
    result[:, 9] = history.ages
    result[1:, 10] = np.diff(history.timestamps)
    previous = None
    previous_velocity = None
    observation_times = history.timestamps - history.ages
    for index in np.flatnonzero(history.valid):
        if previous is not None:
            dt = observation_times[index] - observation_times[previous]
            if dt <= 1e-8:
                continue
            velocity = (result[index, :2] - result[previous, :2]) / dt
            result[index, 2:4] = velocity
            if previous_velocity is not None:
                result[index, 4:6] = (velocity - previous_velocity) / dt
            previous_velocity = velocity
        previous = index
    return result
