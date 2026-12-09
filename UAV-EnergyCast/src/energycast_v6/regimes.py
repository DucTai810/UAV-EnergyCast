"""Causal flight-regime descriptors computed from the observed 30 s window only.

The regimes are operational proxy categories defined from recorded motion; they are NOT
autopilot flight modes (no mode annotations exist in AMOVFLY or M100D). Every quantity uses
inputs at or before the forecast origin t (the last row of the window).

Window channel order is energycast_v5.motion_data.CHANNELS:
("power_w", "hspeed_mps", "haccel_mps2", "vspeed_up_mps", "accel_norm_mps2").
"""
from __future__ import annotations

import numpy as np

from energycast_v5.motion_data import CHANNELS

# Thresholds fixed a priori from physical meaning (configs/v6/V6_protocol.json repeats them);
# they are never tuned on outcomes. 0.5 m/s is the V5 hover definition (EXP52 config).
LOW_SPEED_MPS = 0.5
TREND_MPS_PER_5S = 1.0       # |v(t) - v(t-5)| >= 1 m/s, i.e. a mean |acceleration| >= 0.2 m/s^2
VERTICAL_MPS = 1.0           # mean |vertical speed| over the last 5 s
REGIMES = ("vertical", "low_speed", "accelerating", "decelerating", "steady")

# Continuous regime features (r_t). Speed features keep physical units (m/s), because hover and
# cruise are physically defined; power features are scale-free (relative to the window mean),
# because absolute power differs between airframes (about 225 W versus 456 W median).
FEATURES = ("v_now", "v_mean30", "v_std30", "v_mean5", "dv5", "low_speed_frac30", "vz_abs5",
            "p_cv30", "dp5_rel", "dp30_rel")


def _channel(x, name):
    return x[:, :, CHANNELS.index(name)].astype(np.float64)


def descriptors(x: np.ndarray) -> dict:
    """x: (n, L, 5) raw window in CHANNELS order. Returns named (n,) arrays."""
    if x.ndim != 3 or x.shape[2] != len(CHANNELS) or x.shape[1] < 6:
        raise ValueError("Expected (n, L>=6, 5) windows in CHANNELS order")
    v, p, vz = _channel(x, "hspeed_mps"), _channel(x, "power_w"), _channel(x, "vspeed_up_mps")
    pm = np.maximum(p.mean(axis=1), 1e-6)
    return dict(v_now=v[:, -1], v_mean30=v.mean(axis=1), v_std30=v.std(axis=1), v_mean5=v[:, -5:].mean(axis=1),
                dv5=v[:, -1] - v[:, -6], low_speed_frac30=(v < LOW_SPEED_MPS).mean(axis=1),
                vz_abs5=np.abs(vz[:, -5:]).mean(axis=1), p_cv30=p.std(axis=1) / pm,
                dp5_rel=(p[:, -1] - p[:, -6]) / pm, dp30_rel=(p[:, -1] - p[:, 0]) / pm)


def regime_labels(x: np.ndarray) -> np.ndarray:
    """Deterministic proxy regime per window (priority: vertical, low_speed, accelerating, decelerating, steady)."""
    d = descriptors(x)
    out = np.full(len(x), "steady", dtype=object)
    out[d["dv5"] <= -TREND_MPS_PER_5S] = "decelerating"
    out[d["dv5"] >= TREND_MPS_PER_5S] = "accelerating"
    out[d["v_now"] < LOW_SPEED_MPS] = "low_speed"
    out[d["vz_abs5"] >= VERTICAL_MPS] = "vertical"
    return out.astype(str)


def feature_matrix(x: np.ndarray) -> np.ndarray:
    d = descriptors(x)
    return np.stack([d[k] for k in FEATURES], axis=1).astype(np.float32)


def feature_stats(train_x: np.ndarray) -> dict:
    """Source-train standardisation of r_t (never fitted on validation, calibration or test)."""
    r = feature_matrix(train_x).astype(np.float64)
    return dict(features=list(FEATURES), mean=r.mean(axis=0).tolist(), std=np.maximum(r.std(axis=0), 1e-6).tolist())


def standardised(x: np.ndarray, stats: dict, clip=5.0) -> np.ndarray:
    """z-scored r_t, clipped to +-clip so out-of-support target windows cannot produce unbounded gate inputs."""
    r = (feature_matrix(x) - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32)
    return np.clip(r, -clip, clip).astype(np.float32)
