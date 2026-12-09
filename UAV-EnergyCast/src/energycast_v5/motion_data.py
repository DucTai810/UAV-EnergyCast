"""V5 energy-motion series and task-specific forecast windows.

Inputs are the EXP33 causal 1 Hz grids (each value is the latest raw sample at or
before the grid second, at most 0.6 s old; no interpolation or centred smoothing).
Every derived quantity below uses only the current and earlier grid seconds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .common import PROJECT, RESULTS, sha256

EXP33 = RESULTS / "EXP33_data_feasibility_v1"
LOOKBACK, HORIZON, STRIDE = 30, 60, 5
HORIZONS = (1, 5, 10, 30, 60)
# Matched input channels for V5 models (order fixed; see docs/V5_TARGET_DEFINITIONS.md).
CHANNELS = ("power_w", "hspeed_mps", "haccel_mps2", "vspeed_up_mps", "accel_norm_mps2")
FEATURE_SETS = {"A": ("hspeed_mps",), "B": ("hspeed_mps", "haccel_mps2"),
                "C": ("hspeed_mps", "haccel_mps2", "power_w"),
                "D": ("hspeed_mps", "haccel_mps2", "power_w", "vspeed_up_mps", "accel_norm_mps2")}
# V4 common-3 channels used by the frozen EXP24/EXP19 power models.
COMMON3 = ("power_w", "speed3d_mps", "accel_norm_mps2")


@lru_cache(maxsize=1)
def manifest() -> dict:
    rows = json.loads((EXP33 / "dataset_manifest.json").read_text(encoding="utf-8"))
    return {r["flight_id"]: r for r in rows}


def splits() -> pd.DataFrame:
    """Original V4 flight splits for both datasets (never re-drawn)."""
    a = pd.read_csv(PROJECT / "data/metadata/flight_splits.csv")[["flight_id", "uav_id", "scenario", "split"]]
    a["dataset"] = "AMOVFLY"
    m = pd.read_csv(RESULTS / "EXP24_strong_baselines_v1/MDFA_flight_splits.csv")[["flight_id", "uav_id", "split"]]
    m["scenario"], m["dataset"] = "M100D", "M100D"
    return pd.concat([a, m], ignore_index=True)


def raw_grid(flight_id: str, verify: bool = True) -> dict:
    entry = manifest()[flight_id]
    path = PROJECT / entry["path"]
    if verify and sha256(path) != entry["sha256"]:
        raise ValueError(f"EXP33 grid changed: {path}")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def series(flight_id: str, vz_sign: float = 1.0, verify: bool = True) -> pd.DataFrame:
    """Canonical V5 per-second series for one flight.

    vz_sign converts the stored vertical velocity to up-positive; it is fixed by
    the EXP51 sign test per dataset, never per flight.
    """
    g = raw_grid(flight_id, verify)
    vx, vy, vz = g["vx_mps"], g["vy_mps"], g["vz_mps"]
    hs = np.sqrt(vx ** 2 + vy ** 2)
    ha = np.r_[np.nan, np.diff(hs)]          # backward difference: uses t and t-1 only
    acc = np.sqrt(g["accel_x"] ** 2 + g["accel_y"] ** 2 + g["accel_z"] ** 2)
    out = pd.DataFrame(dict(time_s=g["time_s"], power_w=g["power_w"], hspeed_mps=hs, haccel_mps2=ha,
                            vspeed_up_mps=vz_sign * vz, accel_norm_mps2=acc,
                            speed3d_mps=np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)))
    out.loc[~(out.power_w >= 0), "power_w"] = np.nan
    return out.replace([np.inf, -np.inf], np.nan)


@dataclass
class TaskWindows:
    """Origins t (grid second) with inputs t-L+1..t and targets t+1..t+H."""
    flight_id: np.ndarray
    origin_s: np.ndarray
    x: np.ndarray            # (n, L, len(CHANNELS))
    power: np.ndarray        # (n, H) future power, W
    speed: np.ndarray        # (n, H) future horizontal speed, m/s
    x_common3: np.ndarray    # (n, L, 3) V4 frozen-model inputs


def eligibility(frame: pd.DataFrame, lookback=LOOKBACK, horizon=HORIZON, stride=STRIDE) -> pd.DataFrame:
    """Task-specific eligibility for every candidate origin of one flight."""
    n = len(frame)
    origin = np.arange(lookback - 1, n - horizon, stride)

    def complete(columns, start, stop):
        bad = ~np.isfinite(frame[list(columns)].to_numpy(float)).all(axis=1)
        prefix = np.r_[0, np.cumsum(bad)]
        return (prefix[origin + stop] - prefix[origin + start]) == 0

    common3_in = complete(COMMON3, -lookback + 1, 1)
    power_out = complete(("power_w",), 1, horizon + 1)
    v5_in = complete(CHANNELS, -lookback + 1, 1)
    speed_out = complete(("hspeed_mps",), 1, horizon + 1)
    bad_power = ~np.isfinite(frame.power_w.to_numpy(float))
    prefix_power = np.r_[0, np.cumsum(bad_power)][origin + 1] == 0   # complete power since recording start
    return pd.DataFrame(dict(origin_s=origin,
                             power_task=common3_in & power_out,                       # EXP24 rule
                             speed_task=complete(FEATURE_SETS["B"], -lookback + 1, 1) & speed_out,
                             joint_task=v5_in & common3_in & power_out & speed_out,
                             distance_task=v5_in & common3_in & power_out & speed_out,
                             threshold_task=v5_in & common3_in & power_out & speed_out & prefix_power))


def task_windows(frames: dict, task="joint_task", lookback=LOOKBACK, horizon=HORIZON, stride=STRIDE) -> TaskWindows:
    parts = []
    for flight, frame in frames.items():
        e = eligibility(frame, lookback, horizon, stride)
        t = e.origin_s.to_numpy()[e[task].to_numpy()]
        if not len(t):
            continue
        values = frame[list(CHANNELS)].to_numpy(np.float32)
        common = frame[list(COMMON3)].to_numpy(np.float32)
        p = frame.power_w.to_numpy(np.float32)
        v = frame.hspeed_mps.to_numpy(np.float32)
        idx_in = t[:, None] + np.arange(-lookback + 1, 1)[None]
        idx_out = t[:, None] + np.arange(1, horizon + 1)[None]
        parts.append(TaskWindows(np.full(len(t), flight), t, values[idx_in], p[idx_out], v[idx_out], common[idx_in]))
    if not parts:
        raise ValueError("No eligible windows")
    return TaskWindows(*[np.concatenate([getattr(w, k) for w in parts]) for k in TaskWindows.__dataclass_fields__])


def integrate(trajectory: np.ndarray, per_hour: bool) -> np.ndarray:
    """Right-endpoint cumulative sum on the 1 s grid: Wh if per_hour (power), metres otherwise (speed)."""
    return np.cumsum(trajectory, axis=-1) / (3600.0 if per_hour else 1.0)
