"""Explicit, optional historical short-route heuristic (not a physical law)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RouteRules:
    zero_threshold: float = 10.0
    attenuation_distance: float = 70.0

    def __post_init__(self) -> None:
        if not (
            np.isfinite(self.zero_threshold)
            and np.isfinite(self.attenuation_distance)
            and 0 <= self.zero_threshold < self.attenuation_distance
        ):
            raise ValueError("Route thresholds must be finite and satisfy 0 <= zero < attenuation")

    def apply(self, predictions: np.ndarray, distances: np.ndarray) -> np.ndarray:
        values = np.asarray(predictions, dtype=float)
        distances = np.asarray(distances, dtype=float)
        if values.ndim != 1 or values.shape != distances.shape:
            raise ValueError("Predictions and distances must be aligned one-dimensional arrays")
        if (
            not np.isfinite(values).all()
            or not np.isfinite(distances).all()
            or (distances < 0).any()
        ):
            raise ValueError("Route rule inputs must be finite and distances nonnegative")
        adjusted = np.maximum(values, 0.0)
        adjusted[distances <= self.zero_threshold] = 0.0
        near = (distances > self.zero_threshold) & (distances < self.attenuation_distance)
        adjusted[near] *= distances[near] / self.attenuation_distance
        return adjusted


LEGACY_RULES = RouteRules()


def adjust_near_zero(
    predictions: np.ndarray,
    osrm_distance: np.ndarray,
    zero_threshold: float,
    attenuation_distance: float,
) -> np.ndarray:
    return RouteRules(zero_threshold, attenuation_distance).apply(predictions, osrm_distance)


def legacy_adjust(predictions: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    return LEGACY_RULES.apply(predictions, frame["osrm_distance_meters"].to_numpy())
