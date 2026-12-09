"""Frozen forecasters of one model direction, loaded once and evaluated in batches (Smart City phase).

Nothing is trained here: every model is an existing frozen checkpoint, loaded with the code that produced it.
The same class serves the causal forecast store (scripts/smart_city/exp77_forecast_store.py), the mission
simulator (through the store) and the Smart City application backend, so the application shows the same numbers
the experiments use.

Inputs are causal 30-s windows ending at the forecast origin t: X5 (n, 30, 5) in energycast_v5.motion_data.CHANNELS
order and X3 (n, 30, 3) in COMMON3 order, both complete and finite (energycast_v5.inference.window_at). Outputs are
per-second trajectories for t+1..t+60: power in W and horizontal ground speed in m/s.

Method names follow the manuscript (Paper_JINT_final):
  Persistence        last recorded power and ground speed held for 60 s (current power with constant speed)
  MovingAverage      source-selected moving averages of power and speed
  Power_CS           frozen earlier-stage power ensemble (V4 EXP19) with the constant observed ground speed
  Independent_TCNs   Power-TCN + Speed-TCN (EXP53 D_power_only + E_speed_only)
  Independent_EM     Power-TCN + source-selected speed model (the historical independent energy-motion method)
  CEM_Net            EXP53 joint model J
  ACEM_Net           the EXP61 source-validation-selected adaptive model
  Residual_TCN       EXP70 RES_local (did not advance; research comparison only)
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from energycast_smartcity.common import PROJECT, RESULTS, sha256

for _p in (PROJECT / "scripts" / "v5", PROJECT / "scripts" / "v6", PROJECT / "scripts" / "final"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
import exp63_adaptive_range as X63  # noqa: E402  (frozen EXP63 reliability features and thresholds)
import exp65_independent as X65  # noqa: E402  (V6 members and folders)
from energycast.benchmark_models import make_benchmark  # noqa: E402
from energycast_final.models import anchor_features  # noqa: E402
from energycast_final.training import load as load_final, predict as predict_final  # noqa: E402
from energycast_v5.baselines import moving_average  # noqa: E402
from energycast_v5.experiment_data import select_channels  # noqa: E402
from energycast_v5.frozen_v4 import exp24_members  # noqa: E402
from energycast_v5.inference import V5ModelBank  # noqa: E402
from energycast_v5.motion_data import CHANNELS, COMMON3  # noqa: E402
from energycast_v6.regimes import REGIMES, regime_labels, standardised  # noqa: E402
from energycast_v6.training import load as load_v6, predict as predict_v6  # noqa: E402

P, V = "power_w", "hspeed_mps"
DIRECTIONS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SOURCE = {"AMOVFLY_to_M100D": "AMOVFLY", "M100D_to_AMOVFLY": "M100D"}
TARGET = {"AMOVFLY_to_M100D": "M100D", "M100D_to_AMOVFLY": "AMOVFLY"}
POWER_KEYS = ("P_MA", "P_EXP19", "P_D", "P_J", "P_ACEM", "P_RES")
SPEED_KEYS = ("V_MA", "V_E", "V_L", "V_J", "V_ACEM", "V_RES")
METHODS = {
    "Persistence": ("P_now", "V_now"),
    "MovingAverage": ("P_MA", "V_MA"),
    "Power_CS": ("P_EXP19", "V_now"),
    "Independent_TCNs": ("P_D", "V_E"),
    "Independent_EM": ("P_D", "V_L"),
    "CEM_Net": ("P_J", "V_J"),
    "ACEM_Net": ("P_ACEM", "V_ACEM"),
    "Residual_TCN": ("P_RES", "V_RES"),
    # EXP79 selection policies (causal per-origin trajectories in checkpoints/smart_city/selection; merged by fleet.load_flight)
    "Reliability_Selected": ("P_SEL", "V_SEL"),
    "Conservative_Envelope": ("P_ENV", "V_ENV"),
}
C70 = json.loads((PROJECT / "configs/final/EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
E70 = RESULTS / "EXP70_residual_forecasting"
CK70 = PROJECT / "checkpoints/final/EXP70_residual_forecasting"
CHUNK = 4096


def trajectory(store: dict, method: str, rows=slice(None)):
    """(power (n,60) W, speed (n,60) m/s) of a method from a dict of stored arrays (constant methods expanded)."""
    pk, vk = METHODS[method]
    pw = store[pk][rows]
    sp = store[vk][rows]
    if pw.ndim == 1:
        pw = np.repeat(pw[:, None], 60, 1)
    if sp.ndim == 1:
        sp = np.repeat(sp[:, None], 60, 1)
    return pw.astype(np.float64), sp.astype(np.float64)


class DirectionForecasters:
    """All frozen forecasters of one model direction (models loaded once, checkpoint hashes verified)."""

    def __init__(self, direction: str):
        if direction not in DIRECTIONS:
            raise ValueError(direction)
        self.direction = direction
        self.bank = V5ModelBank(direction, include=("SelectedMA_power", "EXP19_frozen", "D_power_only", "E_speed_only", "J", "Downstream"))
        self.ma_speed_window = int(self.bank.stat["selected_ma_window_s"])
        self.sel = X63.selected(direction)
        recs = X65.members(direction, self.sel)
        for r in recs:
            if sha256(PROJECT / r["checkpoint"].replace("\\", "/")) != r["checkpoint_sha256"]:
                raise ValueError(f"checkpoint changed: {r['checkpoint']}")
        self.v6_stats = json.loads((RESULTS / X65.FOLDER[self.sel] / direction / "protocol.json").read_text(encoding="utf-8"))["regime_feature_stats"]
        self.v6_models = [load_v6(r) for r in recs]
        self.exp24 = []
        for m in exp24_members(direction):
            path = PROJECT / m["checkpoint"].replace("\\", "/")
            if sha256(path) != m["checkpoint_sha256"]:
                raise ValueError(f"Frozen checkpoint changed: {path}")
            rec = torch.load(path, map_location="cpu", weights_only=True)
            model = make_benchmark(rec["family"], rec["config"], rec["floor"]).eval()
            model.load_state_dict(rec["state_dict"])
            self.exp24.append(model)
        proto = json.loads((E70 / direction / "protocol.json").read_text(encoding="utf-8"))
        self.res_anchor, self.res_floor = proto["anchors"], proto["floor"]
        self.res_full = tuple(C70["inputs"])
        self.res = {}
        for t, short in ((P, "P"), (V, "V")):
            if t == V and int(self.res_anchor[V]) == 30:
                continue                 # EXP70: a 30-s speed anchor is E_speed_only itself (not refitted)
            fits = pd.read_csv(E70 / direction / f"fits_RES_local_{short}.csv")
            members = []
            for _, row in fits[fits.role == "member"].iterrows():
                rec = json.loads((CK70 / direction / f"{row.tag}.json").read_text(encoding="utf-8"))
                if rec["checkpoint_sha256"] != row.checkpoint_sha256:
                    raise ValueError(f"EXP70 record mismatch {row.tag}")
                members.append(load_final(rec))
            self.res[t] = members
        pol = json.loads((RESULTS / "EXP63_adaptive_range" / direction / "policy_frozen.json").read_text(encoding="utf-8"))
        self.flag_thresholds = pol["abstention_thresholds"]
        self.identity = dict(direction=direction, v6_selected=self.sel, v6_members=[r["checkpoint_sha256"] for r in recs],
                             v5=sorted(r["checkpoint_sha256"] for rs in self.bank.records.values() for r in rs),
                             exp24=[m["checkpoint_sha256"] for m in exp24_members(direction)],
                             residual={t: list(fits_hashes(direction, t)) for t in self.res}, J=self.bank.J)

    # ------------------------------------------------------------------ inference
    def _exp24_predict(self, x3):
        vals = []
        with torch.inference_mode():
            for model in self.exp24:
                vals.append(np.concatenate([model(torch.from_numpy(np.ascontiguousarray(x3[i:i + 512], dtype=np.float32)))[0].numpy()
                                            for i in range(0, len(x3), 512)]))
        return np.mean(vals, axis=0).astype(np.float32)

    def _v6_predict(self, x5):
        r = standardised(x5, self.v6_stats)
        xs = select_channels(x5, X65.FULL)
        outs = [predict_v6(m, xs, r if getattr(m, "uses_regime", False) else None) for m in self.v6_models]
        return {t: np.mean([o[t] for o in outs], 0).astype(np.float32) for t in (P, V)}

    def _res_predict(self, x5, target):
        xs = select_channels(x5, self.res_full)
        aux = anchor_features(xs, self.res_full, (target,), self.res_anchor, self.res_floor)
        return np.mean([predict_final(m, xs, aux)[target] for m in self.res[target]], 0).astype(np.float32)

    def _predict_chunk(self, X5, X3):
        pr = self.bank.predict(X5, X3, with_exp19_interval=True)
        v6 = self._v6_predict(X5)
        hist = X5[:, :, CHANNELS.index(V)]
        out = dict(P_now=X5[:, -1, CHANNELS.index(P)].astype(np.float32), V_now=X5[:, -1, CHANNELS.index(V)].astype(np.float32),
                   P_MA=pr["power"]["SelectedMA_power"].astype(np.float32), P_EXP19=pr["power"]["EXP19_frozen"].astype(np.float32),
                   P_D=pr["power"]["D_power_only"].astype(np.float32), P_J=pr["power"]["J_power"].astype(np.float32),
                   P_ACEM=(v6[P] if self.sel in X65.MULTI else pr["power"]["D_power_only"]).astype(np.float32),
                   V_MA=moving_average(hist, self.ma_speed_window).astype(np.float32), V_E=pr["speed"]["E_speed_only"].astype(np.float32),
                   V_L=pr["speed"]["Downstream"].astype(np.float32), V_J=pr["speed"]["J_speed"].astype(np.float32),
                   V_ACEM=v6[V].astype(np.float32))
        out["P_RES"] = self._res_predict(X5, P)
        out["V_RES"] = self._res_predict(X5, V) if V in self.res else out["V_E"]
        iv = pr["EXP19_energy_interval_90"]
        out["EXP19_lower_wh"] = np.asarray(iv["lower_wh"], np.float32)
        out["EXP19_upper_wh"] = np.asarray(iv["upper_wh"], np.float32)
        self.exp19_horizons = list(iv["horizons_s"])
        # frozen EXP63 reliability indicators (expert sets assembled exactly as exp65_independent.experts_for)
        speed = dict(S_V6=out["V_ACEM"], S_E=out["V_E"], S_J=out["V_J"], S_Downstream=out["V_L"], S_MA=out["V_MA"],
                     S_Persistence=np.repeat(out["V_now"][:, None], 60, 1))
        power = dict(P_V6=out["P_ACEM"], P_D=out["P_D"], P_J=out["P_J"], P_EXP24=self._exp24_predict(X3), P_MA=out["P_MA"],
                     P_Constant=np.repeat(out["P_now"][:, None], 60, 1))
        _, _, aux = X63.features(self.direction, SimpleNamespace(x=X5), speed, power)
        thr = self.flag_thresholds
        out["disagreement_speed"] = aux["dis_v"].astype(np.float32)
        out["disagreement_power"] = aux["dis_p"].astype(np.float32)
        out["flag_unsupported_regime"] = aux["clipped"].astype(bool)
        out["flag_disagreement_speed"] = (aux["dis_v"] > thr["disagreement_speed_p95"]).astype(bool)
        out["flag_disagreement_power"] = (aux["dis_p"] > thr["disagreement_power_p95"]).astype(bool)
        out["regime"] = np.array([REGIMES.index(str(x)) for x in regime_labels(X5)], np.int8)
        return out

    def predict(self, X5: np.ndarray, X3: np.ndarray) -> dict:
        X5 = np.ascontiguousarray(X5, dtype=np.float32)
        X3 = np.ascontiguousarray(X3, dtype=np.float32)
        parts = [self._predict_chunk(X5[i:i + CHUNK], X3[i:i + CHUNK]) for i in range(0, len(X5), CHUNK)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def fits_hashes(direction, target):
    short = "P" if target == P else "V"
    fits = pd.read_csv(E70 / direction / f"fits_RES_local_{short}.csv")
    return fits[fits.role == "member"].checkpoint_sha256.tolist()


def flight_windows(frame):
    """Every causally valid origin of a recorded flight and its (X5, X3) windows.

    An origin t is valid if rows t-29..t of the five V5 channels and the three V4 channels are all finite and the
    window power is nonnegative (energycast_v5.inference.window_at plus the model bank's input rule). Only rows up
    to t are read."""
    x5 = frame[list(CHANNELS)].to_numpy(np.float32)
    x3 = frame[list(COMMON3)].to_numpy(np.float32)
    bad = ~(np.isfinite(x5).all(1) & np.isfinite(x3).all(1))
    bad |= ~(np.nan_to_num(x5[:, CHANNELS.index(P)], nan=0.0) >= 0)
    cb = np.r_[0, np.cumsum(bad)]
    t = np.arange(29, len(x5))
    ok = t[(cb[t + 1] - cb[t - 29]) == 0]
    if not len(ok):
        return ok, np.zeros((0, 30, 5), np.float32), np.zeros((0, 30, 3), np.float32)
    idx = ok[:, None] + np.arange(-29, 1)[None, :]
    return ok, x5[idx], x3[idx]
