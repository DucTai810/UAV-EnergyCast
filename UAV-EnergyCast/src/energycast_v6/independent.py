"""EXP65 independent-data helpers: schema-safe reading of the KIOS 2024 export (Zenodo 13682870) and unit conversion.

The 2024 export differs from the 2023 export that V5 used (Zenodo 7643456): the header starts with a UTF-8 byte-order
mark, it adds a 'flight_logic_state' column and it repeats the column name 'flight'. Columns are therefore selected by
position (first occurrence of each name), never by pandas' de-duplicated names.

Units: the Zenodo description and the DJI Onboard SDK headers (dji_telemetry.hpp, struct Battery {capacity; voltage;
current; percentage}) do not state battery units. The 2023 export of the same laboratory and platform stores
millivolts and milliamperes (V5 EXP57 Amendment 1). The unit rule used here is fixed in code and tested; the pooled
raw ranges that establish it on the 2024 export are a registered exposure (docs/EXP65_CONFIRMATORY_PROTOCOL.md).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MILLI = 1000.0
SAFE_2024 = ["flight", "seq", "uid", "timestamp", "flight_logic_state", "position_x", "position_y", "position_z", "altitude",
             "wind_speed", "wind_angle", "payload", "IDLE_HOVER", "ASCEND", "TURN", "HMSL", "DESCEND"]
SIGNALS = ["battery_voltage", "battery_current", "velocity_x", "velocity_y", "velocity_z"]
GRID_COLUMNS = ["flight", "seq", "timestamp", "wind_speed", "wind_angle", "battery_voltage", "battery_current", "position_x",
                "position_y", "position_z", "altitude", "orientation_x", "orientation_y", "orientation_z", "orientation_w",
                "velocity_x", "velocity_y", "velocity_z", "linear_acceleration_x", "linear_acceleration_y",
                "linear_acceleration_z", "payload"]


def read_header(path: Path) -> dict:
    raw = Path(path).open("rb").readline()
    bom = raw.startswith(b"\xef\xbb\xbf")
    cols = raw.decode("utf-8-sig").strip().split(";")
    dup = sorted({c for c in cols if cols.count(c) > 1})
    return dict(columns=cols, bom=bom, duplicate_names=dup)


def first_index(columns, names):
    """Positions of the first occurrence of each requested name (KeyError if absent)."""
    out = {}
    for n in names:
        if n not in columns:
            raise KeyError(n)
        out[n] = columns.index(n)
    return out


def read_columns(path: Path, names, columns=None) -> pd.DataFrame:
    """Read the named columns by position (first occurrence), with the header's own names."""
    columns = columns or read_header(path)["columns"]
    idx = first_index(columns, names)
    order = sorted(idx.values())
    df = pd.read_csv(path, sep=";", header=0, usecols=order, encoding="utf-8-sig", low_memory=False)
    df.columns = [columns[i] for i in order]
    return df[list(names)]


def duplicate_flight_agreement(path: Path, columns=None) -> dict:
    """Compare the two 'flight' columns of the 2024 export (identifier fields only)."""
    columns = columns or read_header(path)["columns"]
    pos = [i for i, c in enumerate(columns) if c == "flight"]
    if len(pos) < 2:
        return dict(columns=len(pos), agree=None)
    df = pd.read_csv(path, sep=";", header=0, usecols=pos, encoding="utf-8-sig", low_memory=False)
    a, b = df.iloc[:, 0], df.iloc[:, 1]
    return dict(columns=len(pos), positions=pos, rows=int(len(df)), agree=bool((a.astype(str) == b.astype(str)).all()),
                disagreeing_rows=int((a.astype(str) != b.astype(str)).sum()))


def power_w_from_raw(voltage_mv, current_ma):
    """Electrical power in watts from millivolts and milliamperes of the same raw sample."""
    return (np.asarray(voltage_mv, float) / MILLI) * (np.asarray(current_ma, float) / MILLI)


def cluster_paired_bootstrap(a: pd.Series, b: pd.Series, cluster_of: dict, reps: int, seed: int) -> dict:
    """Paired bootstrap of the macro-flight mean difference a - b, resampling clusters (contiguous recording chains)
    with replacement and keeping every flight of a drawn cluster. a, b: per-flight values indexed by flight id."""
    common = a.index.intersection(b.index)
    a, b = a.loc[common].astype(float), b.loc[common].astype(float)
    cl = pd.Series({f: cluster_of[f] for f in common})
    groups = [np.flatnonzero(cl.to_numpy() == c) for c in sorted(cl.unique())]
    d = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    stats = np.empty(reps)
    for k in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        stats[k] = d[idx].mean()
    lo, hi = np.quantile(stats, [.025, .975])
    return dict(flights=int(len(common)), clusters=len(groups), mean_a=float(a.mean()), mean_b=float(b.mean()),
                mean_diff=float(d.mean()), ratio=float(a.mean() / b.mean()) if b.mean() else float("nan"),
                ci95_low=float(lo), ci95_high=float(hi), p_two_sided=float(min(1.0, 2 * min((stats <= 0).mean(), (stats >= 0).mean()))))


def raw_frames(path: Path, columns=None) -> dict:
    """Per-flight raw frames (sorted by seq) with the column names that the EXP33 causal 1 Hz rule expects;
    battery voltage/current converted to V/A (the EXP33 aliases then give voltage_v/current_a)."""
    columns = columns or read_header(path)["columns"]
    df = read_columns(path, GRID_COLUMNS, columns)
    df["battery_voltage"] = pd.to_numeric(df["battery_voltage"], errors="coerce") / MILLI
    df["battery_current"] = pd.to_numeric(df["battery_current"], errors="coerce") / MILLI
    out = {}
    for f, g in df.groupby("flight", sort=True):
        g = g.sort_values("seq").copy()
        g["time"] = g.timestamp.astype(float) - float(g.timestamp.iloc[0])
        out[int(f)] = g.reset_index(drop=True)
    return out
