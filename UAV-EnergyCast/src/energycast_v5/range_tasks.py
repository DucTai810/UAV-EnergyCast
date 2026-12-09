"""V5 trajectory-integrated range: observed outcomes and predicted Tasks B-D (EXP55/EXP56).

Observed outcomes use the V4 evaluation-only `budget_crossing` on the recorded future.
Predicted quantities use only the forecast trajectories and the energy spent up to t.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from energycast.operational_range import budget_crossing

from .common import PROJECT, RESULTS
from .experiment_data import frames_for
from .frozen_v4 import exp24_neural_predict, exp24_stored, ma_power, selected_ma_window

P, V = "power_w", "hspeed_mps"
E52 = RESULTS / "EXP52_speed_forecasting"
E53 = RESULTS / "EXP53_joint_energy_motion"
RANGE_CFG = json.loads((PROJECT / "configs/v5/EXP55_56_range_and_uncertainty.json").read_text(encoding="utf-8"))
BUDGETS = tuple(RANGE_CFG["budgets_wh"])
RESERVE = RANGE_CFG["reserve_fraction"]
POWER_GUARD_W = (1.0, 10000.0)        # V4 estimate_range denominator limits


def observed_outcomes(w) -> pd.DataFrame:
    """One row per window: prefix completeness, energy spent, current speed and, per budget,
    the full recorded-future crossing (time, distance, censoring)."""
    frames = frames_for(sorted(set(w.flight_id)))
    rows = []
    for i, (f, o) in enumerate(zip(w.flight_id, w.origin_s)):
        fr = frames[f]
        p, v = fr.power_w.to_numpy(float), fr.hspeed_mps.to_numpy(float)
        ix = int(o)
        if not np.allclose(p[ix + 1:ix + 61], w.power[i], rtol=1e-5, atol=1e-3):
            raise ValueError(f"window/series mismatch {f} {o}")
        bad = ~np.isfinite(p) | (p < 0)
        prefix = not bad[:ix + 1].any()
        spent = float(np.nansum(p[1:ix + 1]) / 3600) if prefix else np.nan      # V4 rule: right-rectangle from t=1
        row = dict(flight_id=f, origin_s=ix, complete_prefix=prefix, spent_wh=spent, current_speed=float(v[ix]),
                   recorded_future_s=len(p) - ix - 1)
        for b in BUDGETS:
            a = b * (1 - RESERVE) - spent if prefix else np.nan
            row[f"available_wh_{b}"] = a
            row[f"exhausted_{b}"] = bool(prefix and a <= 0)
            if prefix and a > 0:
                ev = budget_crossing(p[ix + 1:], v[ix + 1:], a)
                row[f"event_{b}"] = bool(ev["event"])
                row[f"tau_s_{b}"] = ev["time_s"] if ev["event"] else np.nan
                row[f"tau_distance_m_{b}"] = ev["distance_m"] if (ev["event"] and ev["distance_m"] is not None) else np.nan
                row[f"observed_future_s_{b}"] = ev["observed_s"]
            else:
                row[f"event_{b}"], row[f"tau_s_{b}"], row[f"tau_distance_m_{b}"], row[f"observed_future_s_{b}"] = False, np.nan, np.nan, 0
        rows.append(row)
    return pd.DataFrame(rows)


def crossing_within(power: np.ndarray, speed: np.ndarray, available: np.ndarray, horizon=60):
    """Horizon-truncated crossing from per-second trajectories (right rectangles, linear in the last second).

    Returns tau (s, = horizon when no crossing), crossed flag, and distance travelled until tau (m).
    `available` must be > 0.
    """
    power = np.asarray(power, float)[:, :horizon]
    speed = np.asarray(speed, float)[:, :horizon]
    cum = np.cumsum(power, 1) / 3600.0
    hit = cum >= available[:, None]
    crossed = hit.any(1)
    i = np.where(crossed, hit.argmax(1), horizon - 1)
    r = np.arange(len(power))
    before = np.where(i > 0, cum[r, np.maximum(i - 1, 0)], 0.0)
    frac = np.where(crossed, (available - before) * 3600.0 / np.maximum(power[r, i], 1e-12), 1.0)
    frac = np.clip(frac, 0.0, 1.0)
    tau = np.where(crossed, i + frac, float(horizon))
    cs = np.cumsum(speed, 1)
    prior = np.where(i > 0, cs[r, np.maximum(i - 1, 0)], 0.0)
    return tau, crossed, prior + speed[r, i] * frac


def extrapolated_range(e60: np.ndarray, speed_mps: np.ndarray, available: np.ndarray):
    """Task D: T = 60 A / E60, distance = speed x T; abstain outside the V4 power guard."""
    avg_power = 3600.0 * e60 / 60.0
    abstain = ~((avg_power >= POWER_GUARD_W[0]) & (avg_power <= POWER_GUARD_W[1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(abstain, np.nan, 3600.0 * available / avg_power)
    return t, t * speed_mps, abstain


def trajectories(direction: str, split: str, w, gates_cd: dict | None = None, gate_b: dict | None = None):
    """Power and speed trajectory sets of the EXP55 model lists for one split (3-seed ensembles)."""
    gate_b = gate_b or json.loads((E52 / "gate_B.json").read_text(encoding="utf-8"))["directions"]
    gates_cd = gates_cd or json.loads((E53 / "gates_C_D.json").read_text(encoding="utf-8"))["directions"]
    J = gates_cd[direction]["joint_selected"]
    t = np.load(E53 / direction / "truth.npz")
    if not ((t[f"{split}_flight_id"] == w.flight_id).all() and (t[f"{split}_origin_s"] == w.origin_s).all()):
        raise ValueError("EXP53 truth order differs from the window set")

    def job(name, target):
        with np.load(E53 / direction / f"pred_{name}_{split}.npz") as z:
            return z[f"{target}_ensemble"]

    power = {"SelectedMA_power": ma_power(w.x_common3, selected_ma_window(direction)),
             "EXP24_StandardTCN": exp24_neural_predict(direction, w.x_common3)["ensemble"],
             "D_power_only": job("D_power_only", P), "H_power_member": job("H_power_member", P),
             "J_power": job(J, P), "Oracle_power": w.power.astype(np.float32)}
    if split in ("source_test", "target_test"):
        e19 = exp24_stored(direction, split, "EXP19_frozen_reference", w.flight_id, w.origin_s)
        if np.isnan(e19).any():
            raise ValueError("EXP19 stored predictions missing for some V5 origins")
        power["EXP19_frozen"] = e19
    current = w.x[:, -1, 1].astype(np.float32)          # hspeed_mps is channel 1
    speed = {"Observed": np.repeat(current[:, None], 60, axis=1),
             "E_speed_only": job("E_speed_only", V), "H_speed_member": job("H_speed_member", V),
             "J_speed": job(J, V), "Oracle_speed": w.speed.astype(np.float32)}
    with np.load(E52 / direction / f"predictions_{split}.npz") as z:
        if not ((z["flight_id"] == w.flight_id).all() and (z["origin_s"] == w.origin_s).all()):
            raise ValueError("EXP52 prediction order differs from the window set")
        speed["Sstar"] = z[gate_b[direction]["best_simple"]]
        speed["L"] = z[gate_b[direction]["learned_candidate"]]
        speed["Downstream"] = z[gate_b[direction]["downstream_speed_method"]]
    return power, speed, J
