"""Timestamp-based, prefix-invariant preparation of AMOVFLY ready flight logs.

Primary features exclude merged wind (alignment unknown), full-flight summaries,
normalized final duration, SOC, and UAV/scenario identity. Units: seconds, W, V,
A, m, m/s, m/s^2. No filtering on future power or on near-idle target magnitude.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIOS = ("FAFS", "FAVS", "VAFS", "VAVS", "Random")
FEATURES = ("power_w", "voltage_v", "current_a", "speed_mps",
            "vertical_speed_mps", "altitude_m", "acceleration_mps2")
RAW_COLUMNS = ("time", "battery_voltage", "battery_current", "power",
               "v_x", "v_y", "v_z", "gps_z", "la_x", "la_y", "la_z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = pd.read_csv(root / "Flight_info.csv")
    metadata_ids = set(metadata.FlightName.astype(str).str.removesuffix(".csv"))
    groups: dict[str, list[Path]] = {}
    for scenario in SCENARIOS:
        for path in sorted((root / scenario / scenario).glob("*.csv")):
            groups.setdefault(sha256(path), []).append(path)
    canonical, duplicates = [], []
    for digest, paths in groups.items():
        paths.sort(key=lambda p: (p.stem not in metadata_ids, p.stem, str(p)))
        selected = paths[0]
        match = re.match(r"Uav[A-Za-z]+", selected.stem)
        canonical.append(dict(flight_id=selected.stem, scenario=selected.parent.name,
                              uav_id=match.group() if match else "unknown",
                              source_path=selected.relative_to(root).as_posix(),
                              sha256=digest))
        for duplicate in paths[1:]:
            duplicates.append(dict(source_path=duplicate.relative_to(root).as_posix(),
                                   canonical_flight_id=selected.stem, sha256=digest))
    table = pd.DataFrame(canonical).sort_values("flight_id").reset_index(drop=True)
    if table.flight_id.duplicated().any():
        raise ValueError("Flight names collide across distinct content; resolve before splitting")
    return table, pd.DataFrame(duplicates)


def split_flights(table: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Disjoint 60/15/10/15 target split, stratified by UAV and scenario.

    At least one flight per nontraining split in groups of size >= 4. Smaller
    groups remain training-only. Exact counts and assignments are exported.
    """
    result = table.copy()
    result["split"] = "train"
    rng = np.random.default_rng(seed)
    for _, group in result.groupby(["uav_id", "scenario"], sort=True):
        idx = rng.permutation(group.index.to_numpy())
        n = len(idx)
        if n < 4:
            continue
        n_val, n_cal, n_test = max(1, round(n * .15)), max(1, round(n * .1)), max(1, round(n * .15))
        n_train = n - n_val - n_cal - n_test
        for name, indices in zip(("train", "validation", "calibration", "test"),
                                 np.split(idx, [n_train, n_train + n_val, n_train + n_val + n_cal])):
            result.loc[indices, "split"] = name
    validate_split(result)
    return result


def validate_split(table: pd.DataFrame) -> None:
    if table.groupby("flight_id")["split"].nunique().max() != 1:
        raise ValueError("Flight occurs in more than one split")
    if table.groupby("sha256")["split"].nunique().max() != 1:
        raise ValueError("Duplicate content crosses split boundaries")
    if not set(table.split).issubset({"train", "validation", "calibration", "test"}):
        raise ValueError("Unknown split")


def read_ready(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=lambda c: c in RAW_COLUMNS)
    missing = set(RAW_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    return frame.apply(pd.to_numeric, errors="coerce")


def causal_grid(frame: pd.DataFrame, interval_s: float = 1., max_staleness_s: float = .6) -> pd.DataFrame:
    """At each elapsed grid time use only the latest observation at/before it.

    Origin is first observed timestamp. Refuse clock reversals. Invalid values
    stay invalid; there is no interpolation, backfill or stale-value bridging.
    Any finite input prefix produces exactly the same output prefix as a full
    flight. Gaps remain rows with NaN, breaking both histories and targets.
    """
    if interval_s <= 0 or max_staleness_s < 0:
        raise ValueError("Invalid sampling configuration")
    frame = frame.loc[frame.time.notna()].copy()
    if frame.empty:
        return pd.DataFrame(columns=["time_s", "source_time_s", "staleness_s", *FEATURES])
    if (frame.time.diff().dropna() < 0).any():
        raise ValueError("Clock reversal; segment explicitly before resampling")
    frame = frame.drop_duplicates("time", keep="first").reset_index(drop=True)
    source_t = frame.time.to_numpy(float) - float(frame.time.iloc[0])
    grid = np.arange(int(np.floor(source_t[-1] / interval_s)) + 1) * interval_s
    selected = np.searchsorted(source_t, grid, side="right") - 1
    observed = frame.iloc[selected]
    voltage, current = observed.battery_voltage.to_numpy(float), observed.battery_current.to_numpy(float)
    power = voltage * current
    values = np.column_stack((power, voltage, current,
                              np.sqrt((observed[["v_x", "v_y", "v_z"]].to_numpy(float) ** 2).sum(axis=1)),
                              observed.v_z, observed.gps_z,
                              np.sqrt((observed[["la_x", "la_y", "la_z"]].to_numpy(float) ** 2).sum(axis=1))))
    staleness = grid - source_t[selected]
    invalid_electrical = ~np.isfinite(power) | (voltage <= 0) | (current < 0)
    values[invalid_electrical | (staleness > max_staleness_s), :] = np.nan
    values[~np.isfinite(values)] = np.nan
    result = pd.DataFrame(values, columns=FEATURES)
    result.insert(0, "staleness_s", staleness)
    result.insert(0, "source_time_s", source_t[selected])
    result.insert(0, "time_s", grid)
    return result


@dataclass
class Windows:
    x: np.ndarray
    y: np.ndarray
    flight_id: np.ndarray
    origin_s: np.ndarray


def windows(frame: pd.DataFrame, flight_id: str, lookback: int, horizon: int, stride: int = 1) -> Windows:
    if min(lookback, horizon, stride) < 1:
        raise ValueError("Window dimensions must be positive")
    values = frame[list(FEATURES)].to_numpy(dtype=np.float32)
    starts = np.arange(lookback - 1, len(values) - horizon, stride)
    good = np.isfinite(values).all(axis=1)
    bad_prefix = np.r_[0, np.cumsum(~good)]
    if len(starts):
        # Inputs and full target trajectory must be contiguous and observed.
        starts = starts[(bad_prefix[starts + horizon + 1] - bad_prefix[starts - lookback + 1]) == 0]
    x = np.empty((len(starts), lookback, len(FEATURES)), np.float32)
    y = np.empty((len(starts), horizon), np.float32)
    for i, t in enumerate(starts):
        x[i] = values[t - lookback + 1:t + 1]
        y[i] = values[t + 1:t + horizon + 1, 0]
    return Windows(x, y, np.full(len(starts), flight_id), frame.time_s.to_numpy()[starts])


def cumulative_energy(power: np.ndarray, interval_s: float = 1.) -> np.ndarray:
    """Right-endpoint rectangular quadrature on a complete regular trajectory."""
    if interval_s <= 0 or not np.isfinite(power).all():
        raise ValueError("Energy requires finite power and a positive interval")
    return np.cumsum(power, axis=-1) * interval_s / 3600.
