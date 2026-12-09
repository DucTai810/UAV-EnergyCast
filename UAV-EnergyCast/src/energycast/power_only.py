"""One measured channel for transfer when electrical/coordinate fields differ."""
import numpy as np
import pandas as pd

from .data import Windows


def resample_power(frame: pd.DataFrame, max_staleness_s=.6) -> pd.DataFrame:
    required = {"time", "power"}
    if not required.issubset(frame.columns):
        raise ValueError("Observed time and power fields are required; no invented voltage/current")
    df = frame[["time", "power"]].apply(pd.to_numeric, errors="coerce")
    df = df.loc[np.isfinite(df.time)].copy()
    if df.empty:
        return pd.DataFrame(columns=["time_s", "power_w"])
    if (df.time.diff().dropna() < 0).any():
        raise ValueError("Clock reversal in a flight; explicit segmentation required")
    df = df.drop_duplicates("time", keep="first")
    t = df.time.to_numpy(float) - df.time.iloc[0]
    grid = np.arange(int(np.floor(t[-1])) + 1, dtype=float)
    index = np.searchsorted(t, grid, side="right") - 1
    power = df.power.to_numpy(float)[index].copy()
    # Negative consumed power is treated as an invalid measurement for this
    # nonnegative pilot domain. Keep exact zero and positive near-idle values.
    power[(grid-t[index] > max_staleness_s) | (power < 0) | ~np.isfinite(power)] = np.nan
    return pd.DataFrame(dict(time_s=grid, power_w=power))


def power_windows(frame: pd.DataFrame, flight_id: str, lookback=30, horizon=60, stride=5) -> Windows:
    if min(lookback, horizon, stride) <= 0:
        raise ValueError("Window dimensions must be positive")
    if len(frame) > 1 and not np.allclose(np.diff(frame.time_s), 1.):
        raise ValueError("Power windows require a consecutive 1 Hz grid")
    power = frame.power_w.to_numpy(np.float32)
    t = np.arange(lookback-1, len(power)-horizon, stride)
    bad = np.r_[0,np.cumsum(~np.isfinite(power))]
    t = t[(bad[t+horizon+1]-bad[t-lookback+1]) == 0]
    x = np.empty((len(t),lookback,1),np.float32)
    y = np.empty((len(t),horizon),np.float32)
    for i,origin in enumerate(t):
        x[i,:,0] = power[origin-lookback+1:origin+1]
        y[i] = power[origin+1:origin+horizon+1]
    return Windows(x,y,np.full(len(t),flight_id),frame.time_s.to_numpy()[t])
