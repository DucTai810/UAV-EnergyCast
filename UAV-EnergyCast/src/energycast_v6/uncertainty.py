"""V6 range-uncertainty helpers (EXP64): paired residual-trajectory scenarios, conformalized scenario intervals
(CQR-style adjustment on held-out calibration flights) and a censored lower prediction bound.

Finite-sample statements hold only under the stated exchangeability assumptions, for one unit per flight.
"""
from __future__ import annotations

import math

import numpy as np

from energycast_v5.range_tasks import crossing_within


def finite_quantile(scores, level):
    """Finite-sample split-conformal quantile: the ceil((n + 1) level)-th smallest score; inf if infeasible."""
    a = np.asarray(scores, float)
    a = a[np.isfinite(a)]
    rank = int(math.ceil((len(a) + 1) * level))
    return float(np.partition(a, rank - 1)[rank - 1]) if 1 <= rank <= len(a) else float("inf")


def feasible(n, level):
    return bool(math.ceil((n + 1) * level) <= n)


def flight_balanced_sample(flights, k, seed):
    """Indices of at most k windows, sampled without replacement with probability 1 / (windows of the flight),
    so every flight has the same expected weight."""
    flights = np.asarray(flights)
    _, inv, counts = np.unique(flights, return_inverse=True, return_counts=True)
    p = 1.0 / counts[inv]
    p /= p.sum()
    k = min(k, len(flights))
    return np.sort(np.random.default_rng(seed).choice(len(flights), size=k, replace=False, p=p))


def scenario_crossings(p_hat, v_hat, available, res_p, res_v, chunk=256):
    """Task B/C under every paired residual scenario: trajectories max(0, forecast + residual), crossing within 60 s.

    p_hat, v_hat: (n, 60); available: (n,); res_p, res_v: (K, 60). Returns tau (n, K) and distance (n, K)."""
    n, k = len(p_hat), len(res_p)
    tau, dist = np.empty((n, k)), np.empty((n, k))
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        pp = np.maximum(0, p_hat[s:e, None, :60] + res_p[None, :, :60]).reshape(-1, 60)
        vv = np.maximum(0, v_hat[s:e, None, :60] + res_v[None, :, :60]).reshape(-1, 60)
        aa = np.repeat(available[s:e], k)
        t, _, d = crossing_within(pp, vv, aa)
        tau[s:e], dist[s:e] = t.reshape(e - s, k), d.reshape(e - s, k)
    return tau, dist


def scenario_bounds(values, level):
    """Two-sided scenario interval (alpha/2, 1 - alpha/2) and the one-sided alpha lower quantile."""
    a = 1 - level
    return (np.quantile(values, a / 2, axis=1), np.quantile(values, 1 - a / 2, axis=1), np.quantile(values, a, axis=1))


def cqr_two_sided(lo_cal, hi_cal, y_cal, level):
    """CQR adjustment q from held-out calibration units: interval [lo - q, hi + q]."""
    return finite_quantile(np.maximum(lo_cal - y_cal, y_cal - hi_cal), level)


def cqr_lower(lower_cal, y_cal, level):
    """One-sided adjustment q: lower bound lower - q has P(y >= lower - q) >= level under exchangeability."""
    return finite_quantile(lower_cal - y_cal, level)


def censored_lpb_calibrate(point, t, c, event, level, c0=None):
    """Conformalized lower bound under completely independent censoring (Candes, Lei and Ren 2023, type-I setting):
    calibration units with censoring value c >= c0 reveal min(T, c0); score = point - min(T, c0).

    point: predictions; t: event values (nan when censored); c: censoring values (observed for every unit);
    event: bool. Returns dict(q, c0, n_used). Bound for a new unit: min(max(0, point - q), c0)."""
    point, t, c, event = (np.asarray(x) for x in (point, t, c, event))
    c0 = float(np.median(c)) if c0 is None else float(c0)
    use = c >= c0
    tt = np.where(event, t, np.inf)                 # censored with c >= c0 implies T > c >= c0
    y = np.minimum(tt[use], c0)
    return dict(q=finite_quantile(point[use] - y, level), c0=c0, n_used=int(use.sum()))


def censored_lpb_apply(point, record):
    return np.minimum(np.maximum(0.0, np.asarray(point, float) - record["q"]), record["c0"])
