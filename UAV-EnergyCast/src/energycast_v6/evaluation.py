"""Flight-level forecast metrics for V6 (the flight is the statistical unit; windows are never pooled as
independent observations). Built on the frozen V5 metric functions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from energycast_v5.metrics import paired_bootstrap  # noqa: F401  (re-exported)

HORIZONS = (1, 5, 10, 30, 60)
PER_HOUR = {"power_w": True, "hspeed_mps": False}


def cumulative(y: np.ndarray, target: str) -> np.ndarray:
    return np.cumsum(y, axis=-1) / (3600.0 if PER_HOUR[target] else 1.0)


def origin_errors(pred: np.ndarray, truth: np.ndarray, target: str, h: int, kind="cum") -> np.ndarray:
    """Signed per-origin error at horizon h: cumulative (Wh or m) or endpoint (W or m/s)."""
    if kind == "cum":
        return cumulative(pred, target)[:, h - 1] - cumulative(truth, target)[:, h - 1]
    return pred[:, h - 1] - truth[:, h - 1]


def flight_mean(values: np.ndarray, flights: np.ndarray, mask=None) -> pd.Series:
    """Mean per flight (optionally over a subset of origins)."""
    frame = pd.DataFrame(dict(f=flights, v=values))
    if mask is not None:
        frame = frame[np.asarray(mask, bool)]
    return frame.groupby("f").v.mean()


def flight_mae(pred, truth, flights, target, h=60, kind="cum", mask=None) -> pd.Series:
    return flight_mean(np.abs(origin_errors(pred, truth, target, h, kind)), flights, mask)


def macro_mae(pred, truth, flights, target, h=60, kind="cum", mask=None) -> float:
    return float(flight_mae(pred, truth, flights, target, h, kind, mask).mean())


def endpoint_mae_mean(pred, truth, flights, target) -> float:
    """Mean over the five horizons of the macro-flight endpoint MAE (V5 Gate D2 definition)."""
    return float(np.mean([macro_mae(pred, truth, flights, target, h, "end") for h in HORIZONS]))


def horizon_table(pred, truth, flights, target) -> pd.DataFrame:
    """All-horizon macro-flight metrics: endpoint and cumulative MAE, per-flight RMSE aggregation
    (sqrt of the mean over flights of per-flight MSE), signed bias and overestimation rate."""
    rows = []
    for h in HORIZONS:
        row = dict(horizon_s=h, flights=int(pd.unique(flights).size), origins=int(len(flights)))
        for kind in ("end", "cum"):
            e = origin_errors(pred, truth, target, h, kind)
            f = pd.DataFrame(dict(f=flights, a=np.abs(e), s=e ** 2, b=e, o=(e > 1e-9).astype(float))).groupby("f").mean()
            row.update({f"{kind}_mae": float(f.a.mean()), f"{kind}_rmse": float(np.sqrt(f.s.mean())),
                        f"{kind}_bias": float(f.b.mean()), f"{kind}_over_rate": float(f.o.mean()),
                        f"{kind}_mae_flight_sd": float(f.a.std(ddof=1)) if len(f) > 1 else 0.0})
        rows.append(row)
    return pd.DataFrame(rows)
