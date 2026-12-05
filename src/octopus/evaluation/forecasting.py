from collections.abc import Iterable

import numpy as np

from octopus.config import ForecastConfig
from octopus.datasets.trajectories import Cohort, Window
from octopus.forecasting.interface import Forecaster


def errors(model: Forecaster, rows: list[Window], config: ForecastConfig) -> np.ndarray:
    result = np.full((len(rows), config.future_steps), np.nan)
    for i, row in enumerate(rows):
        forecast = np.asarray(model.predict(row.history, row.diagonal))
        if forecast.shape == row.target.shape and np.isfinite(forecast).all():
            result[i, row.mask] = np.linalg.norm(forecast[row.mask] - row.target[row.mask], axis=1)
    return result


def mean(values: Iterable[float]) -> float | None:
    array = np.asarray(list(values), dtype=float)
    finite = array[np.isfinite(array)]
    return float(finite.mean()) if finite.size else None


def forecast_metrics(
    model: Forecaster,
    cohort: Cohort,
    config: ForecastConfig,
    radii: list[float | None] | None = None,
) -> dict:
    rows = cohort.windows
    residuals = errors(model, rows, config)
    diagonal = np.array([r.diagonal for r in rows])[:, None]
    pixels = residuals * diagonal
    groups = sorted({row.group for row in rows})

    def subset(indices: np.ndarray) -> dict:
        return {
            "origins": int(indices.sum()),
            "ade_normalized": mean(residuals[indices].ravel()),
            "ade_pixels": mean(pixels[indices].ravel()),
        }

    report = {
        "model": model.model_id,
        "groups": len(groups),
        "forecast_origins": len(rows),
        "counts": dict(cohort.origins),
        "all": subset(np.ones(len(rows), dtype=bool)),
        "moving": subset(np.array([r.moving is True for r in rows], dtype=bool)),
        "stationary": subset(np.array([r.moving is False for r in rows], dtype=bool)),
        "per_source": {
            source: subset(np.array([r.source == source for r in rows], dtype=bool))
            for source in sorted({r.source for r in rows})
        },
        "horizons": {},
    }
    eligible = cohort.origins["eligible"]
    for i in range(config.future_steps):
        finite = np.isfinite(residuals[:, i])
        target_count = cohort.origins[f"target_{i + 1}"]
        radius = radii[i] if radii else None
        issued = len(rows)
        report["horizons"][f"{(i + 1) / config.sample_rate_hz:g}"] = {
            "eligible_origins": eligible,
            "forecast_origins": issued,
            "forecast_availability_rate": issued / eligible if eligible else None,
            "matched_targets": int(finite.sum()),
            "ground_truth_targets": target_count,
            "missing_target_exclusions": eligible - target_count,
            "matched_ground_truth_coverage": int(finite.sum()) / target_count
            if target_count
            else None,
            "fde_normalized": mean(residuals[:, i]),
            "fde_pixels": mean(pixels[:, i]),
            "ade_normalized": mean(residuals[:, : i + 1].ravel()),
            "ade_pixels": mean(pixels[:, : i + 1].ravel()),
            "empirical_coverage": mean(residuals[finite, i] <= radius)
            if radius is not None
            else None,
            "mean_radius_px": mean(diagonal[finite, 0] * radius) if radius is not None else None,
        }
    return report
