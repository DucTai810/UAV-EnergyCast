"""Deployable V5 inference: power and speed trajectories from the observed 30 s window only.

No future value, outcome or oracle trajectory is accessible here. Models are loaded from
their selection files (EXP52 Gate B, EXP53 Gates C/D) and verified by checkpoint hash.
EXP52 tabular learners (Ridge/XGBoost), whose estimators were not serialised, are refitted
deterministically from the same source-train windows and checked against the stored
EXP52 validation predictions before use.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from .baselines import constant_acceleration, moving_average, persistence
from .common import PROJECT, RESULTS, sha256
from .experiment_data import direction_data, select_channels
from .frozen_v4 import exp19_energy_interval, exp24_neural_predict, ma_power, selected_ma_window
from .models import tabular_predict
from .motion_data import CHANNELS, COMMON3
from .training import fit_tabular, load_neural, predict, source_statistics

P, V = "power_w", "hspeed_mps"
E52, E53 = RESULTS / "EXP52_speed_forecasting", RESULTS / "EXP53_joint_energy_motion"
CK = PROJECT / "checkpoints/v5"
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))


def _load_members(records):
    models = []
    for rec in records:
        path = PROJECT / rec["checkpoint"]
        if sha256(path) != rec["checkpoint_sha256"]:
            raise ValueError(f"checkpoint changed: {path}")
        models.append(load_neural(rec))
    return models


class V5ModelBank:
    """All V5 point forecasters of one direction. predict() takes (n,30,5) V5 inputs and (n,30,3) V4 inputs."""

    def __init__(self, direction: str, include=("SelectedMA_power", "EXP24_StandardTCN", "EXP19_frozen", "D_power_only",
                                               "J", "E_speed_only", "L", "Sstar", "Downstream")):
        self.direction, self.include = direction, set(include)
        gcd = json.loads((E53 / "gates_C_D.json").read_text(encoding="utf-8"))["directions"][direction]
        self.gate_b = json.loads((E52 / "gate_B.json").read_text(encoding="utf-8"))["directions"][direction]
        self.J = gcd["joint_selected"]
        self.ma_power_window = selected_ma_window(direction)
        self.stat = json.loads((E52 / direction / "statistical_selection.json").read_text(encoding="utf-8"))
        fits = pd.read_csv(E53 / direction / "fits.csv")
        self.neural, self.records = {}, {}
        for name, job in (("D_power_only", "D_power_only"), ("E_speed_only", "E_speed_only"), ("J", self.J), ("H_power_member", "H_power_member"),
                          ("H_speed_member", "H_speed_member")):
            if name not in self.include:
                continue
            tags = fits[(fits.job == job) & (fits.role == "member")].tag.tolist()
            recs = [json.loads((CK / f"EXP53_joint_energy_motion/{direction}/{t}.json").read_text(encoding="utf-8")) for t in tags]
            self.neural[name] = _load_members(recs)
            self.records[name] = recs
        self.speed_learned = {}
        for role in ("L", "Downstream", "Sstar"):
            if role in self.include:
                key = {"L": "learned_candidate", "Downstream": "downstream_speed_method", "Sstar": "best_simple"}[role]
                self.speed_learned[role] = self._exp52_model(self.gate_b[key])

    # ---------- EXP52 speed models ----------
    def _exp52_model(self, name):
        stat = {"Persistence", "MA30", "SelectedMA", "ConstantAcceleration"}
        if name in stat:
            return ("statistical", name)
        models = pd.read_csv(E52 / self.direction / "models.csv")
        row = models[models.model == name].iloc[0]
        members = json.loads(row.members)
        fam, fs = row.family, row.feature_set
        chans = tuple(B52["feature_sets"][fs])
        if fam in B52["neural_families"]:
            lr = json.loads(row.option)["learning_rate"]
            recs = [json.loads((CK / f"EXP52_speed_forecasting/{self.direction}/{fam}_{fs}_lr{lr}_seed{m.split('seed')[-1]}.json").read_text(encoding="utf-8"))
                    for m in members]
            self.records[f"EXP52:{name}"] = recs
            return ("neural", chans, _load_members(recs))
        return ("tabular", chans) + self._refit_tabular(fam, fs, chans, json.loads(row.option), members, name)

    def _refit_tabular(self, fam, fs, chans, option, members, name):
        data = direction_data(self.direction, B52["train_window_cap"], B52["window_cap_seed"])
        tr, va = data["train"], data["validation"]
        xtr = select_channels(tr.x, chans)
        stats = source_statistics(xtr, {V: tr.speed}, chans, B52["horizons_s"], B52["floor_minimum"])
        idx = chans.index(V)
        params = dict(option, rounds=B52["xgboost"]["rounds"], learning_rate=B52["xgboost"]["learning_rate"], max_bin=B52["xgboost"]["max_bin"])
        ests = [fit_tabular(fam, params, xtr, tr.speed, stats["floor"], idx, int(m.split("seed")[-1]), B52["tree_threads"])[0] for m in members]
        with np.load(E52 / self.direction / "predictions_validation.npz") as z:
            stored = z[name]
        mine = np.mean([tabular_predict(e, select_channels(va.x, chans), stats["floor"], idx) for e in ests], 0)
        diff = float(np.max(np.abs(mine - stored)))
        if diff > 1e-3:
            raise ValueError(f"refitted {name} differs from stored EXP52 predictions by {diff}")
        return (ests, stats["floor"], idx, diff)

    def _speed(self, spec, x5):
        hist = x5[:, :, CHANNELS.index(V)]
        if spec[0] == "statistical":
            name = spec[1]
            if name == "Persistence":
                return persistence(hist)
            if name == "MA30":
                return moving_average(hist, 30)
            if name == "SelectedMA":
                return moving_average(hist, self.stat["selected_ma_window_s"])
            return constant_acceleration(hist, B52["statistical"]["ConstantAcceleration"]["slope_window_s"], self.stat["constant_acceleration_cap_mps"])
        x = select_channels(x5, spec[1])
        if spec[0] == "neural":
            return np.mean([predict(m, x)[V] for m in spec[2]], 0).astype(np.float32)
        ests, floor, idx = spec[2], spec[3], spec[4]
        return np.mean([tabular_predict(e, x, floor, idx) for e in ests], 0).astype(np.float32)

    # ---------- public ----------
    def predict(self, x5: np.ndarray, x3: np.ndarray, with_exp19_interval=False) -> dict:
        x5 = np.ascontiguousarray(x5, dtype=np.float32)
        x3 = np.ascontiguousarray(x3, dtype=np.float32)
        if x5.ndim != 3 or x5.shape[1:] != (30, len(CHANNELS)) or x3.shape[1:] != (30, len(COMMON3)) or len(x5) != len(x3):
            raise ValueError("Expected (n,30,5) V5 and (n,30,3) V4 windows")
        if not (np.isfinite(x5).all() and np.isfinite(x3).all()) or (x5[:, :, 0] < 0).any():
            raise ValueError("Inputs must be finite with nonnegative power")
        power, speed, extra = {}, {}, {}
        if "SelectedMA_power" in self.include:
            power["SelectedMA_power"] = ma_power(x3, self.ma_power_window)
        if "EXP24_StandardTCN" in self.include:
            power["EXP24_StandardTCN"] = exp24_neural_predict(self.direction, x3)["ensemble"]
        if "EXP19_frozen" in self.include:
            lo, hi, hs, e = exp19_energy_interval(self.direction, x3, 0.9)
            power["EXP19_frozen"] = np.diff(np.c_[np.zeros(len(e)), e * 3600], axis=1).astype(np.float32)
            if with_exp19_interval:
                extra["EXP19_energy_interval_90"] = dict(lower_wh=lo, upper_wh=hi, horizons_s=hs)
        for name, models in self.neural.items():
            outs = [predict(m, x5) for m in models]
            for t in models[0].targets:
                arr = np.mean([o[t] for o in outs], 0).astype(np.float32)
                (power if t == P else speed)[f"{name}_power" if (name == "J" and t == P) else f"{name}_speed" if (name == "J" and t == V) else name] = arr
        speed["Observed"] = persistence(x5[:, :, CHANNELS.index(V)])
        for role, spec in self.speed_learned.items():
            speed[role] = self._speed(spec, x5)
        return dict(power=power, speed=speed, **extra)


def window_at(frame: pd.DataFrame, origin: int):
    """Causal inputs at `origin` (row index) from a canonical series; None if any input is missing.
    Only rows origin-29..origin are read."""
    if origin < 29 or origin >= len(frame):
        return None
    seg = frame.iloc[origin - 29:origin + 1]
    x5 = seg[list(CHANNELS)].to_numpy(np.float32)
    x3 = seg[list(COMMON3)].to_numpy(np.float32)
    if not (np.isfinite(x5).all() and np.isfinite(x3).all()):
        return None
    return x5, x3


def prefix_spent_wh(frame: pd.DataFrame, origin: int):
    """V4 rule: energy spent since recording start (right rectangles from t=1); None if any power gap up to origin."""
    p = frame.power_w.to_numpy(float)[:origin + 1]
    if not np.isfinite(p).all() or (p < 0).any():
        return None
    return float(p[1:].sum() / 3600.0)

