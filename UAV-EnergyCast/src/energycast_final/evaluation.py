"""Final-phase forecast metrics. The flight is the statistical unit; overlapping windows are never treated as
independent observations.

Definitions (used in every final-phase table; they match the V5/V6 definitions in energycast_v5.metrics.macro):
  endpoint error at h      e = y_hat(t+h) - y(t+h)                      (W or m/s)
  cumulative error at h    e = sum_{k<=h} y_hat(t+k) - sum_{k<=h} y(t+k)  (/3600 for power: Wh; speed: m)
  MAE                      mean over flights of the per-flight mean |e| (macro-flight)
  RMSE                     sqrt of the mean over flights of the per-flight mean e^2 (project definition, 'rmse')
  RMSE (flight mean)       mean over flights of the per-flight sqrt(mean e^2) ('rmse_flightmean'; reported only so
                           that the two conventions are never mixed silently)
  bias                     mean over flights of the per-flight mean e (positive = over-forecast)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 10, 30, 60)
PER_HOUR = {"power_w": True, "hspeed_mps": False}
UNITS = {("power_w", "end"): "W", ("power_w", "cum"): "Wh", ("hspeed_mps", "end"): "m/s", ("hspeed_mps", "cum"): "m"}


def cumulative(y: np.ndarray, target: str) -> np.ndarray:
    return np.cumsum(np.asarray(y, np.float64), axis=-1) / (3600.0 if PER_HOUR[target] else 1.0)


def errors(pred, truth, target, h, kind="cum") -> np.ndarray:
    if kind == "cum":
        return cumulative(pred, target)[:, h - 1] - cumulative(truth, target)[:, h - 1]
    return np.asarray(pred, np.float64)[:, h - 1] - np.asarray(truth, np.float64)[:, h - 1]


def per_flight(pred, truth, flights, target, horizons=HORIZONS, mask=None) -> pd.DataFrame:
    """One row per (flight, horizon): origins, endpoint and cumulative |e|, e^2, e, over-forecast share."""
    keep = np.ones(len(flights), bool) if mask is None else np.asarray(mask, bool)
    rows = []
    for h in horizons:
        f = {}
        for kind in ("end", "cum"):
            e = errors(pred, truth, target, h, kind)[keep]
            f.update({f"{kind}_ae": np.abs(e), f"{kind}_se": e ** 2, f"{kind}_e": e})
        f["cum_over"] = (f["cum_e"] > 1e-9).astype(float)
        g = pd.DataFrame(dict(flight_id=np.asarray(flights)[keep], **f)).groupby("flight_id")
        agg = g.mean().assign(origins=g.size(), horizon_s=h).reset_index()
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def summarise(pf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, g in pf.groupby("horizon_s"):
        row = dict(horizon_s=int(h), flights=int(g.flight_id.nunique()), origins=int(g.origins.sum()))
        for kind in ("end", "cum"):
            ae = g[f"{kind}_ae"].to_numpy(float)
            row.update({f"{kind}_mae": float(ae.mean()), f"{kind}_rmse": float(np.sqrt(g[f"{kind}_se"].mean())),
                        f"{kind}_rmse_flightmean": float(np.sqrt(g[f"{kind}_se"]).mean()), f"{kind}_bias": float(g[f"{kind}_e"].mean()),
                        f"{kind}_mae_flight_sd": float(ae.std(ddof=1)) if len(ae) > 1 else 0.0,
                        f"{kind}_mae_flight_median": float(np.median(ae)),
                        f"{kind}_mae_flight_q25": float(np.quantile(ae, .25)), f"{kind}_mae_flight_q75": float(np.quantile(ae, .75))})
        row["cum_over_rate"] = float(g.cum_over.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def flight_mae(pred, truth, flights, target, h=60, kind="cum", mask=None) -> pd.Series:
    keep = np.ones(len(flights), bool) if mask is None else np.asarray(mask, bool)
    e = np.abs(errors(pred, truth, target, h, kind))[keep]
    return pd.Series(e).groupby(np.asarray(flights)[keep]).mean()


def macro_mae(pred, truth, flights, target, h=60, kind="cum", mask=None) -> float:
    return float(flight_mae(pred, truth, flights, target, h, kind, mask).mean())


def mean_over_horizons(pred, truth, flights, target, kind="cum") -> float:
    return float(np.mean([macro_mae(pred, truth, flights, target, h, kind) for h in HORIZONS]))


def paired(a: pd.Series, b: pd.Series, replicates=2000, seed=0, level=.95) -> dict:
    """Mean over shared flights of (a - b), percentile CI from resampling flights, relative to mean(b)."""
    ids = a.index.intersection(b.index)
    d = (a.loc[ids] - b.loc[ids]).to_numpy(float)
    ok = np.isfinite(d)
    d = d[ok]
    if not len(d):
        return dict(n_flights=0, difference=np.nan, ci_low=np.nan, ci_high=np.nan, ci_level=level, relative=np.nan,
                    reference_mean=np.nan, candidate_mean=np.nan, flights_better=0)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(replicates, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    ref = float(b.loc[ids].to_numpy(float)[ok].mean())
    return dict(n_flights=int(len(d)), difference=float(d.mean()), ci_low=float(lo), ci_high=float(hi), ci_level=level,
                relative=float(d.mean() / ref) if ref else np.nan, reference_mean=ref,
                candidate_mean=float(a.loc[ids].to_numpy(float)[ok].mean()), flights_better=int((d < 0).sum()),
                difference_median=float(np.median(d)))
