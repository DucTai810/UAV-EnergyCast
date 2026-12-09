"""Statistical speed (and power) trajectory baselines; inputs are the observed window only."""
from __future__ import annotations

import numpy as np


def persistence(history: np.ndarray, horizon=60) -> np.ndarray:
    """Constant observed value. For horizontal path length this equals the constant-velocity
    kinematic baseline (holding the velocity vector keeps its norm)."""
    return np.repeat(history[:, -1:], horizon, axis=1).astype(np.float32)


def moving_average(history: np.ndarray, window: int, horizon=60) -> np.ndarray:
    if not 1 <= window <= history.shape[1]:
        raise ValueError("Window outside the observed history")
    return np.repeat(history[:, -window:].mean(axis=1, keepdims=True), horizon, axis=1).astype(np.float32)


def constant_acceleration(history: np.ndarray, slope_window: int, cap: float, horizon=60) -> np.ndarray:
    """v(t) + k * mean slope over the last `slope_window` seconds, clipped to [0, cap].

    cap is a physical upper bound fitted on source training data only.
    """
    if not 1 <= slope_window < history.shape[1] or not np.isfinite(cap) or cap <= 0:
        raise ValueError("Invalid constant-acceleration settings")
    slope = (history[:, -1] - history[:, -1 - slope_window]) / slope_window
    k = np.arange(1, horizon + 1)[None]
    return np.clip(history[:, -1:] + slope[:, None] * k, 0., cap).astype(np.float32)
