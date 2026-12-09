"""Prequential per-step bias correction from matured forecast errors (EXP73, ladder row C).

Within one flight, forecasts are issued at origins t_0 < t_1 < ... (seconds; gaps allowed). The base forecast
issued at t_j for step h targets y(t_j + h). Its error r_{j,h} = y(t_j + h) - y_hat_base(t_j, h) matures at time
t_j + h: it may be used from the first tick t_i >= t_j + h onwards, never earlier.

Tick order at origin t_i (configs/final/EXP73_online_adaptation.json): ingest observations up to t_i, mature every
(j, h) with t_j + h <= t_i, update, then issue y_hat_base(t_i, h) + b_h(t_i). For a fixed step h the matured errors
arrive in origin order (t_j + h is increasing in j), and the per-step states are independent of each other, so

    b_h(t_i) = EW state after the m_i(h) errors r_{0,h} ... r_{m_i(h)-1,h},  m_i(h) = #{j : t_j + h <= t_i}

with s_m = (1 - alpha) s_{m-1} + alpha * clip(r_m), s_0 = 0. `adapt_flight` computes this exactly and vectorised;
`adapt_flight_reference` replays the ticks one by one with an explicit maturity ledger (used by the tests).
Residuals are always relative to the frozen base forecast, so no correction is applied twice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter


def _ew_states(r: np.ndarray, alpha: float) -> np.ndarray:
    """States after each residual (s_1..s_n) of s_m = (1-a) s_{m-1} + a r_m, s_0 = 0."""
    return lfilter([alpha], [1.0, alpha - 1.0], r) if len(r) else r


def adapt_flight(origins, base, truth, alpha: float, clip) -> tuple[np.ndarray, np.ndarray]:
    """Adapted forecasts (n, H) and the number of matured errors used per (origin, step) for one flight."""
    t = np.asarray(origins, dtype=np.int64)
    if np.any(np.diff(t) <= 0):
        raise ValueError("Origins must be strictly increasing within a flight")
    base = np.asarray(base, np.float64)
    truth = np.asarray(truth, np.float64)
    n, horizon = base.shape
    clip = np.broadcast_to(np.asarray(clip, np.float64), (horizon,))
    bias = np.zeros((n, horizon))
    used = np.zeros((n, horizon), np.int64)
    for h in range(1, horizon + 1):
        r = np.clip(truth[:, h - 1] - base[:, h - 1], -clip[h - 1], clip[h - 1])
        states = _ew_states(r, alpha)
        m = np.searchsorted(t + h, t, side="right")          # errors with t_j + h <= t_i
        used[:, h - 1] = m
        bias[:, h - 1] = np.where(m > 0, states[np.maximum(m - 1, 0)], 0.0)
    return np.maximum(0.0, base + bias), used


def adapt_flight_reference(origins, base, truth, alpha: float, clip):
    """Tick-by-tick replay with an explicit maturity ledger (slow; for tests and audit)."""
    t = [int(v) for v in origins]
    base = np.asarray(base, np.float64)
    truth = np.asarray(truth, np.float64)
    n, horizon = base.shape
    clip = np.broadcast_to(np.asarray(clip, np.float64), (horizon,))
    b = np.zeros(horizon)
    matured = [0] * n          # steps of forecast j already matured
    ledger, out, version = [], np.zeros_like(base), 0
    for i in range(n):
        now = t[i]
        events = []            # (target time, step, origin index)
        for j in range(i):
            top = min(horizon, now - t[j])
            for h in range(matured[j] + 1, top + 1):
                events.append((t[j] + h, h, j))
            matured[j] = max(matured[j], top)
        for target_time, h, j in sorted(events):
            r = float(np.clip(truth[j, h - 1] - base[j, h - 1], -clip[h - 1], clip[h - 1]))
            b[h - 1] = (1 - alpha) * b[h - 1] + alpha * r
            version += 1
            ledger.append(dict(origin_s=t[j], step_s=h, target_time_s=target_time, matured_at_tick_s=now, state_version=version))
        out[i] = np.maximum(0.0, base[i] + b)
    return out, pd.DataFrame(ledger)


def adapt_all(flights, origins, base, truth, alpha: float, clip) -> np.ndarray:
    """Apply adapt_flight independently to every flight (state reset at each flight start)."""
    flights = np.asarray(flights)
    origins = np.asarray(origins)
    out = np.empty(np.shape(base), np.float64)
    for f in pd.unique(flights):
        idx = np.flatnonzero(flights == f)
        idx = idx[np.argsort(origins[idx], kind="stable")]
        out[idx] = adapt_flight(origins[idx], np.asarray(base)[idx], np.asarray(truth)[idx], alpha, clip)[0]
    return out


def first_origin_offset(flights, origins) -> np.ndarray:
    """Seconds since the flight's first issued origin (cold start: < 60 s, no step-60 error has matured)."""
    s = pd.Series(np.asarray(origins)).groupby(np.asarray(flights)).transform("min").to_numpy()
    return np.asarray(origins) - s
