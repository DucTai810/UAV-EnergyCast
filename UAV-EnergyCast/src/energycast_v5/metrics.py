"""Flight-level metrics and paired flight bootstrap for V5 (flight is the unit)."""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 10, 30, 60)


def trajectory_metrics(pred: np.ndarray, truth: np.ndarray, flights: np.ndarray, per_hour: bool, prefix: str,
                       horizons=HORIZONS) -> pd.DataFrame:
    """Per-origin endpoint and cumulative errors at each horizon, summarised per flight.

    Endpoint: value at t+h (W or m/s). Cumulative: sum over 1..h (Wh or m).
    Returns one row per (flight, horizon) with MAE, squared error mean, signed bias,
    overestimation rate and origin count; macro summaries are built from these rows.
    """
    div = 3600.0 if per_hour else 1.0
    cp, ct = np.cumsum(pred, 1) / div, np.cumsum(truth, 1) / div
    rows = []
    frame = pd.DataFrame(dict(flight_id=flights))
    for h in horizons:
        e_end = pred[:, h - 1] - truth[:, h - 1]
        e_cum = cp[:, h - 1] - ct[:, h - 1]
        frame_h = frame.assign(ae=np.abs(e_end), se=e_end ** 2, be=e_end, ac=np.abs(e_cum), sc=e_cum ** 2, bc=e_cum,
                               over=(e_cum > 1e-9).astype(float))
        g = frame_h.groupby("flight_id")
        agg = g.agg(origins=("ae", "size"), end_mae=("ae", "mean"), end_mse=("se", "mean"), end_bias=("be", "mean"),
                    cum_mae=("ac", "mean"), cum_mse=("sc", "mean"), cum_bias=("bc", "mean"), cum_over=("over", "mean"))
        agg = agg.reset_index().assign(horizon_s=h)
        rows.append(agg)
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns={c: f"{prefix}_{c}" for c in out.columns if c not in ("flight_id", "horizon_s", "origins")})


def macro(flight_rows: pd.DataFrame, keys, metrics) -> pd.DataFrame:
    """Mean over flights of per-flight metrics; RMSE is sqrt of the mean over flights of per-flight MSE."""
    rows = []
    for key, g in flight_rows.groupby(keys):
        base = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        base.update(flights=int(g.flight_id.nunique()), origins=int(g.origins.sum()))
        for m in metrics:
            x = g[m].to_numpy(float)
            if m.endswith("_mse"):
                base[m.replace("_mse", "_rmse")] = float(np.sqrt(np.nanmean(x)))
            else:
                base[m] = float(np.nanmean(x))
                base[m + "_flight_sd"] = float(np.nanstd(x, ddof=1)) if len(x) > 1 else 0.0
                base[m + "_flight_median"] = float(np.nanmedian(x))
                base[m + "_flight_q25"], base[m + "_flight_q75"] = (float(v) for v in np.nanquantile(x, [.25, .75]))
        rows.append(base)
    return pd.DataFrame(rows)


def paired_bootstrap(a: pd.Series, b: pd.Series, replicates=2000, seed=0) -> dict:
    """Mean over shared flights of (a - b) with a percentile 95% CI from resampling flights."""
    ids = a.index.intersection(b.index)
    d = (a.loc[ids] - b.loc[ids]).to_numpy(float)
    d = d[np.isfinite(d)]
    if not len(d):
        return dict(n_flights=0, difference=np.nan, ci95_low=np.nan, ci95_high=np.nan, relative=np.nan)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(replicates, len(d)))].mean(axis=1)
    ref = float(b.loc[ids].mean())
    return dict(n_flights=int(len(d)), difference=float(d.mean()), ci95_low=float(np.quantile(boot, .025)),
                ci95_high=float(np.quantile(boot, .975)), relative=float(d.mean() / ref) if ref else np.nan,
                reference_mean=ref)


def holm(pvalues: dict) -> dict:
    """Holm step-down adjustment; returns adjusted p for each key."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def bootstrap_p(a: pd.Series, b: pd.Series, replicates=2000, seed=0) -> float:
    """Two-sided paired bootstrap p-value for mean(a-b) = 0 (resampling centred differences)."""
    ids = a.index.intersection(b.index)
    d = (a.loc[ids] - b.loc[ids]).to_numpy(float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    centred = d - d.mean()
    boot = centred[rng.integers(0, len(d), size=(replicates, len(d)))].mean(axis=1)
    return float((np.sum(np.abs(boot) >= abs(d.mean())) + 1) / (replicates + 1))
