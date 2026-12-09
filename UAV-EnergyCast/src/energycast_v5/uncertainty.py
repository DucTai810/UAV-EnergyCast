"""V5 joint energy-distance uncertainty (EXP56): split-conformal fixed-horizon intervals,
simultaneous bands, paired residual range scenarios and the V4/EXP44 range scoring rules.

V4 functions are imported unchanged (energycast.direct_range); the EXP44 `score` and the
A2 `blocked_quantile` rules are reproduced verbatim in vectorised form below.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from energycast.direct_range import finite_sample_quantile

ENERGY_FLOOR_WH = 60.0 / 3600.0      # 1 W over 60 s: V4 power-guard minimum
DISTANCE_FLOOR_M = 10.0              # V4 EXP44 prediction-scaled floor


def conformal_offsets(resid, level):
    """Asymmetric split-conformal: y in [yhat + lo, yhat + hi]; each tail alpha/2 with finite-sample ranks."""
    a = 1.0 - level
    r = np.asarray(resid, float)
    return -finite_sample_quantile(-r, 1 - a / 2), finite_sample_quantile(r, 1 - a / 2)


def band_scale(resid):
    """Per-column normaliser for simultaneous bands: calibration mean absolute residual."""
    return np.maximum(np.mean(np.abs(resid), axis=0), 1e-9)


def band_quantile(resid_blocks, scales, level):
    """Max over all columns of all blocks of |r| / scale; finite-sample conformal quantile."""
    score = np.max(np.column_stack([np.max(np.abs(r) / s, axis=1) for r, s in zip(resid_blocks, scales)]), axis=1)
    return finite_sample_quantile(score, level)


def v4_score(y, p, lo, hi, lower, censored, nominal):
    """EXP44 `score` (scripts/calibrate_direct_range.py), same formulas, on arrays of eligible origins."""
    y, p, lo, hi, lower = (np.asarray(v, float) for v in (y, p, lo, hi, lower))
    event = np.isfinite(y)
    valid = event & np.isfinite(lo) & np.isfinite(hi) & (hi >= lo) & np.isfinite(p)
    n, N, c, alpha = int(valid.sum()), len(y), int(np.asarray(censored, bool).sum()), 1 - nominal
    covered = valid & (lo <= y) & (y <= hi)
    width, truth = hi[valid] - lo[valid], y[valid]
    residual, lb = p[valid] - truth, lower[valid]
    return dict(nominal=nominal, eligible_origins=N, uncensored_origins=int(event.sum()), censored_origins=c,
                abstained_event_intervals=int((event & ~valid).sum()), coverage_denominator=n,
                coverage=float(covered.sum() / n) if n else np.nan,
                mean_width_m=float(width.mean()) if n else np.nan,
                normalized_width=float(width.mean() / max(np.median(truth), 1e-6)) if n else np.nan,
                interval_score=float((width + 2 / alpha * np.maximum(lo[valid] - truth, 0) + 2 / alpha * np.maximum(truth - hi[valid], 0)).mean()) if n else np.nan,
                point_mae_m=float(np.abs(residual).mean()) if n else np.nan,
                optimistic_rate=float((residual > 0).mean()) if n else np.nan,
                lower_optimistic_rate=float((lb > truth).mean()) if n else np.nan,
                positive_lower_fraction=float((lb > 0).mean()) if n else np.nan,
                finite_fraction=float(n / max(1, event.sum())), censoring_rate=c / max(1, N),
                pinball_lower=float(np.mean(pinball(truth, lo[valid], alpha / 2))) if n else np.nan,
                pinball_upper=float(np.mean(pinball(truth, hi[valid], 1 - alpha / 2))) if n else np.nan)


def pinball(y, q, tau):
    d = np.asarray(y, float) - np.asarray(q, float)
    return np.maximum(tau * d, (tau - 1) * d)


def blocked_quantile(scores, flights, coverage):
    """V4 A2 rule (analysis_v4/scripts/A2_direct_calibration.py): flight weight 1/n_f split over its windows."""
    s, f = np.asarray(scores, float), np.asarray(flights)
    keep = np.isfinite(s)
    s, f = s[keep], f[keep]
    ids, inv, per = np.unique(f, return_inverse=True, return_counts=True)
    n_f = len(ids)
    rank = math.ceil((n_f + 1) * coverage)
    if n_f == 0 or rank > n_f:
        return float("inf"), n_f
    w = 1 / (n_f * per[inv])
    o = np.argsort(s, kind="stable")
    cum = np.cumsum(w[o])
    return float(s[o][np.searchsorted(cum, rank / n_f - 1e-12)]), n_f


def blocked_record(point, truth, flights, method, coverage, floor=DISTANCE_FLOOR_M):
    p, y = np.asarray(point, float), np.asarray(truth, float)
    good = np.isfinite(p) & np.isfinite(y) & (p >= 0) & (y >= 0)
    p, y, fl = p[good], y[good], np.asarray(flights)[good]
    scale = np.maximum(p, floor) if method == "prediction_scaled" else np.ones(len(p))
    q2, n_f = blocked_quantile(np.abs(p - y) / scale, fl, coverage)
    q1, _ = blocked_quantile(np.maximum(0, p - y) / scale, fl, coverage)
    return dict(method=method, coverage=coverage, n=n_f, n_windows=int(good.sum()), scale_floor_m=floor,
                two_sided_q=q2, one_sided_q=q1)


def transformed_bounds(e_lo, e_hi, speed, available, horizon=60):
    """Energy interval mapped through T = h A / E and distance = speed x T (V4 transformation)."""
    valid = (e_lo >= horizon / 3600.0) & (e_hi >= e_lo) & np.isfinite(speed)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where(valid, horizon * available * speed / e_hi, np.nan)
        hi = np.where(valid, horizon * available * speed / e_lo, np.nan)
    return lo, hi


def paired_scenario_bounds(e_hat, d_hat, available, r_e, r_d, levels, chunk=512):
    """Range quantiles over calibration (energy ratio, distance ratio) pairs applied to each origin.

    Scenario k: E* = max(E_hat, floor) r_e[k], D* = max(D_hat, floor) r_d[k], range = D* A / E*.
    Finite-sample ranks floor((K+1) a/2) and ceil((K+1)(1 - a/2)); out-of-range ranks give 0 / inf.
    """
    K = len(r_e)
    out = {lv: (np.full(len(e_hat), np.nan), np.full(len(e_hat), np.nan), np.full(len(e_hat), np.nan)) for lv in levels}
    for s in range(0, len(e_hat), chunk):
        sl = slice(s, s + chunk)
        E = np.maximum(e_hat[sl], ENERGY_FLOOR_WH)[:, None] * r_e[None]
        D = np.maximum(d_hat[sl], DISTANCE_FLOOR_M)[:, None] * r_d[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            R = np.sort(np.where(E > 0, D * available[sl, None] / E, np.inf), axis=1)
        for lv in levels:
            a = 1 - lv
            kl, ku, k1 = math.floor((K + 1) * a / 2), math.ceil((K + 1) * (1 - a / 2)), math.floor((K + 1) * a)
            out[lv][0][sl] = R[:, kl - 1] if kl >= 1 else 0.0
            out[lv][1][sl] = R[:, ku - 1] if ku <= K else np.inf
            out[lv][2][sl] = R[:, k1 - 1] if k1 >= 1 else 0.0          # one-sided lower bound at level lv
    return out


def flight_bootstrap_ci(values, flights, replicates=2000, seed=0):
    """Macro-flight mean of a per-origin quantity with a flight-resampling 95% CI."""
    per = pd.Series(np.asarray(values, float)).groupby(np.asarray(flights)).mean().dropna().to_numpy()
    if not len(per):
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    boot = per[rng.integers(0, len(per), size=(replicates, len(per)))].mean(axis=1)
    return float(per.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975)), len(per)
