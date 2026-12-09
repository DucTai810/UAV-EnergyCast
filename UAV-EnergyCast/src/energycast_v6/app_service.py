"""V6 application service (EXP67): the V5 recorded-flight replay service extended with the selected V6
forecaster, the frozen EXP63 range/adaptive policies, proxy flight-regime descriptors, provenance labels and
gate-driven method statuses, plus controlled CPU optimisations.

Two execution modes share every formula:
  optimised=False  the V5 architecture with the V6 models composed from the existing functions
                   (energycast_v5 bank at batch 1 per agent and origin, exp65_independent.v6_predict, which
                   reloads its checkpoints on each call, EXP63 features/policy_trajectories, and V5 _matured,
                   which re-predicts the five matured origins every frame). This is the reference path.
  optimised=True   the same numbers from (i) models loaded once, (ii) one batched inference per update for all
                   agents, the selected recording and its matured origins, (iii) an LRU store of immutable
                   historical forecasts keyed by (direction, flight, origin, model set), reused by the fleet,
                   the detail forecast and the matured errors, and (iv) windows sliced from per-flight arrays.
tests/v6/test_v6_app_equivalence.py checks that both modes give the same outputs (float32 tolerance) and that
no value after the forecast origin is read.

Causality: a frame at origin t uses recorded inputs up to t only; matured errors compare forecasts issued at
t - h with values recorded up to t. Recording length is replay metadata, used only to flag horizon truncation.
Gate files decide method labels and the default; nothing is labelled best and nothing is hard-coded.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch

from energycast.mission_intelligence import default_stations, rank_candidates
from energycast_v5.app_service import HORIZONS, METHODS, V5_ARM, WITHIN, V5Service, clean, gate_summary, v5_arm
from energycast_v5.baselines import moving_average
from energycast_v5.experiment_data import select_channels
from energycast_v5.frozen_v4 import exp24_members
from energycast_v5.inference import V5ModelBank, prefix_spent_wh, window_at
from energycast_v5.motion_data import CHANNELS, COMMON3
from energycast_v6.common import PROJECT, RESULTS, sha256
from energycast_v6.regimes import FEATURES, LOW_SPEED_MPS, TREND_MPS_PER_5S, VERTICAL_MPS, descriptors, regime_labels, standardised
from energycast_v6.training import load as load_v6
from energycast_v6.training import predict as predict_v6

for _p in (PROJECT / "scripts" / "v6", PROJECT / "scripts" / "v5", PROJECT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import exp63_adaptive_range as X63  # noqa: E402  (frozen EXP63 features, apply_policy, policy_trajectories)
import exp65_independent as X65  # noqa: E402  (V6 inference helpers: members, v6_predict, experts_for)

P, V = "power_w", "hspeed_mps"
V6_GATES = (("V6-B", "EXP61_adaptive_energy_motion/gates_B_C_D.json", "V6_B", "EXP61 adaptive sharing benefit"),
            ("V6-C", "EXP61_adaptive_energy_motion/gates_B_C_D.json", "V6_C", "EXP61 energy preservation"),
            ("V6-D", "EXP61_adaptive_energy_motion/gates_B_C_D.json", "V6_D", "EXP62 flight-regime usefulness"),
            ("V6-E", "EXP62_regime_aware_forecasting/gate_E.json", "V6_E", "EXP62 generalisation (exposed cohorts)"),
            ("V6-F", "EXP63_adaptive_range/gate_F.json", "V6_F", "EXP63 conditional range"),
            ("V6-G", "EXP64_joint_uncertainty/gate_G.json", "V6_G", "EXP64 joint range uncertainty"),
            ("V6-H", "EXP65_independent_validation/independent_results.json", "V6_H", "EXP65 independent confirmation (KIOS 2024)"),
            ("V6-I", "EXP66_robust_mission_decisions/gate_I.json", "decision", "EXP66 mission decisions"),
            ("V6-J", "EXP67_runtime_application/gate_JK.json", "V6_J", "EXP67 CPU pipeline"),
            ("V6-K", "EXP67_runtime_application/gate_JK.json", "V6_K", "EXP67 interactive application"))
V5_GATE_NAMES = {"A": "EXP51 motion audit", "B": "EXP52 speed forecasting", "C": "EXP53 joint vs independent", "D": "EXP53 power preserved",
                 "E": "EXP55 trajectory range", "F": "EXP56 joint uncertainty", "G": "EXP57 generalisation", "H": "EXP58 mission decisions",
                 "I": "EXP59 CPU benchmark"}
CONSTANT = "Constant power & speed"
PROVENANCE = ("recorded measurement", "derived measurement", "model forecast", "calibrated estimate", "uncalibrated estimate",
              "simulated input", "simulated outcome", "extrapolated estimate", "experimental method", "unavailable")
FIELD_PROVENANCE = {
    "recorded.power_w": "recorded measurement (electrical power = recorded voltage x current)",
    "recorded.hspeed_mps": "derived measurement (horizontal ground speed from recorded velocity components)",
    "methods.*.power_w / speed_mps / energy_wh_at / distance_m_at": "model forecast issued at the origin (experimental method unless labelled default)",
    "matured": "derived measurement (forecast issued at t - h minus values recorded up to t)",
    "simulated_budget.initial_wh / reserve_wh": "simulated input (declared, not a physical battery capacity)",
    "simulated_budget.spent_recorded_wh": "derived measurement (integrated recorded power since recording start)",
    "simulated_budget.available_after_reserve_wh": "simulated outcome (declared budget - reserve - recorded energy)",
    "methods.*.range.crossing_*": "model forecast conditional on the simulated budget (validated window <= 60 s)",
    "methods.*.range.extrapolated": "extrapolated estimate (constant-regime assumption beyond 60 s, not validated)",
    "regime": "derived measurement (proxy regime from the causal 30-s window; not an autopilot flight mode)",
    "regime.acem_gates": "experimental method (model diagnostic of ACEM gate activations, not a causal explanation)",
    "uncertainty.exp19_interval": "calibrated estimate (frozen V4 EXP19/EXP20 source-calibrated 90% fixed-horizon energy interval; not a range interval)",
    "uncertainty.reliability_flags": "uncalibrated estimate (frozen EXP63 abstention rules: expert disagreement, invalid telemetry, unsupported regime)",
    "fleet.xy_m, stations, missions": "simulated input (schematic synthetic city)",
    "fleet.return_to_home, allocation, charging, reassignment": "simulated outcome (advisory only)",
}


def _read(path):
    p = RESULTS / path
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError):          # a gate file being written concurrently is treated as absent
        return None


def v6_gate_summary():
    out = {}
    for name, path, key, _ in V6_GATES:
        g = _read(path)
        out[name] = (g.get(key) if isinstance(g, dict) else None) or "NOT_EVALUATED"
    return out


def gate_table():
    """Rows for the evidence panel: every V5 and V6 gate with its source file (NOT_EVALUATED when absent)."""
    g5, g6 = gate_summary(), v6_gate_summary()
    rows = [dict(gate=f"V5-{k}", decision=g5.get(k) or "NOT_EVALUATED", experiment=e) for k, e in V5_GATE_NAMES.items()]
    rows += [dict(gate=n, decision=g6[n], experiment=e, file=f"results/{p}") for n, p, _, e in V6_GATES]
    return rows


class Stages:
    """Exclusive (self) and inclusive wall time per named stage; nested stages are subtracted from their parent."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.excl, self.incl, self.calls, self._stack = defaultdict(float), defaultdict(float), defaultdict(int), []

    @contextmanager
    def __call__(self, name):
        t0 = time.perf_counter()
        self._stack.append([name, 0.0])
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            nm, child = self._stack.pop()
            self.excl[nm] += dt - child
            if all(s[0] != nm for s in self._stack):
                self.incl[nm] += dt
            self.calls[nm] += 1
            if self._stack:
                self._stack[-1][1] += dt

    def wrap(self, name, fn):
        def wrapper(*a, **k):
            stage = name(*a, **k) if callable(name) else name
            with self(stage):
                return fn(*a, **k)
        wrapper.__wrapped__ = fn
        return wrapper

    def snapshot_ms(self):
        return dict(exclusive={k: 1000 * v for k, v in self.excl.items()}, inclusive={k: 1000 * v for k, v in self.incl.items()},
                    calls=dict(self.calls))


class ForecastCache:
    """LRU store of immutable per-(direction, flight, origin, model set) forecasts. A forecast issued at an origin depends
    only on the recorded window up to that origin and on frozen models, so it never changes once computed."""

    def __init__(self, max_pairs=2400):
        self.max, self.data = int(max_pairs), OrderedDict()
        self.hits = self.misses = self.evictions = 0

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            self.hits += 1
            return self.data[key]
        self.misses += 1
        return None

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        while len(self.data) > self.max:
            self.data.popitem(last=False)
            self.evictions += 1

    def stats(self):
        return dict(entries=len(self.data), max_entries=self.max, hits=self.hits, misses=self.misses, evictions=self.evictions)


UNAVAILABLE = False          # cached marker: no complete causal window at this origin


class V6Service(V5Service):
    def __init__(self, optimised=True, cache_pairs=2400, torch_threads=None):
        if torch_threads:
            torch.set_num_threads(int(torch_threads))
        super().__init__()
        self.optimised = bool(optimised)
        self.cache = ForecastCache(cache_pairs)
        self.stages = Stages()
        self.lock = threading.RLock()
        self.gates6 = v6_gate_summary()
        self._v6models, self._exp24, self._policy, self._arrays, self._methods, self._modelset = {}, {}, {}, {}, {}, {}
        self._sel, self._prom = {}, {}
        self._hold = None            # request-scoped memo (one public call); never shared across requests
        self.frames_served = 0

    # ------------------------------------------------------------------ gates, methods and labels
    def refresh_gates(self):
        self.gates, self.gates6 = gate_summary(), v6_gate_summary()
        self._methods.clear()
        self._prom.clear()

    def selected(self, dataset):
        d = WITHIN[dataset]
        if d not in self._sel:
            self._sel[d] = X63.selected(d)          # EXP61/62 source-validation selection lock
        return self._sel[d]

    def policy(self, dataset):
        d = WITHIN[dataset]
        if d not in self._policy:
            self._policy[d] = json.loads((RESULTS / "EXP63_adaptive_range" / d / "policy_frozen.json").read_text(encoding="utf-8"))
        return self._policy[d]

    def v6_names(self, dataset):
        pol = self.policy(dataset)
        sel, ad, rm = self.selected(dataset), pol["adaptive_policy"], pol["v6_range_method"]
        cand = f"V6 candidate ({sel})"
        return dict(candidate=cand, adaptive=f"V6 adaptive policy ({ad})",
                    range_method=cand if rm == "A1_global" else f"V6 range method ({rm})", sel=sel, adaptive_key=ad, range_key=rm)

    def methods(self, dataset):
        """V5 display methods (V4 reference, statistical, V5 independent, V5 CEM-Net, V5 arm) plus the constant power/speed
        baseline, the selected V6 forecaster, the V6 range method if it differs from it, and the frozen adaptive policy."""
        if self.optimised and dataset in self._methods:
            return self._methods[dataset]
        out = dict(V5Service.methods(self, dataset))
        n = self.v6_names(dataset)
        out[n["candidate"]] = ("V6:" + n["sel"], "V6:" + n["sel"])
        if n["range_method"] != n["candidate"]:
            out[n["range_method"]] = ("policy:" + n["range_key"], "policy:" + n["range_key"])
        out[n["adaptive"]] = ("policy:" + n["adaptive_key"], "policy:" + n["adaptive_key"])
        out[CONSTANT] = ("P_Constant", "Observed")
        if self.optimised:
            self._methods[dataset] = out
        return out

    def _promoted(self, dataset):
        if dataset not in self._prom:
            g = _read("EXP61_adaptive_energy_motion/gates_B_C_D.json") or {}
            self._prom[dataset] = bool(g.get("directions", {}).get(WITHIN[dataset], {}).get("promoted"))
        return self._prom[dataset]

    def _default_method(self, dataset):
        """V6 acceptance rule: the V6 range method becomes the default only if Gates V6-F (range) and V6-I (mission
        decisions) pass and the selected forecaster is promoted under V6-B in this direction; otherwise the V5 rule
        applies (V5 arm only if V5 Gates E and H pass; otherwise the V4 constant-speed method)."""
        g6 = self.gates6
        if g6.get("V6-F") == "PASS" and g6.get("V6-I") == "PASS" and self._promoted(dataset):
            return self.v6_names(dataset)["range_method"]
        return V5Service._default_method(self, dataset)

    def method_info(self, dataset):
        """Ordered display metadata; statuses come from gate files and are never a ranking."""
        g5, g6, n, pol = self.gates, self.gates6, self.v6_names(dataset), self.policy(dataset)
        default = self._default_method(dataset)
        v6g = ", ".join(f"{k} {g6[k]}" for k in ("V6-B", "V6-C", "V6-D", "V6-F", "V6-G", "V6-H", "V6-I"))
        fam = {CONSTANT: ("Constant-speed baseline", "reference", "last recorded power and ground speed held for 60 s"),
               "V4 constant speed": ("V4 forecasting reference", "reference", "frozen V4 EXP19 power with constant recorded ground speed"),
               "Statistical": ("Moving-average baseline", "reference", "source-selected moving-average power and speed"),
               "Independent neural": ("V5 independent models", "experimental", f"V5 D_power_only + E_speed_only; V5 Gate H {g5.get('H')}"),
               "Joint CEM-Net": ("V5 CEM-Net", "failed candidate" if g5.get("C") == "FAIL" else "experimental",
                                 f"V5 joint model; V5 Gate C {g5.get('C')}, D {g5.get('D')}"),
               V5_ARM: ("V5 method (Gate E arm)", "experimental", f"V5 Gate E {g5.get('E')}, Gate H {g5.get('H')}: not promoted to default"),
               n["candidate"]: ("V6 ACEM-Net candidate" if n["sel"].startswith("ACEM") else "V6 candidate", "experimental",
                                f"selected on source validation; {v6g}" + ("; also the V6 range method (A1_global, adaptive policy not advanced)"
                                                                           if n["range_method"] == n["candidate"] else "")),
               n["adaptive"]: ("Adaptive forecasting policy", "not advanced" if not pol["advances"] else "experimental",
                               f"frozen EXP63 {n['adaptive_key']}; advanced={pol['advances']}; V6-F {g6.get('V6-F')}")}
        if n["range_method"] != n["candidate"]:
            fam[n["range_method"]] = ("V6 range method", "experimental", f"frozen EXP63 {n['range_key']}; V6-F {g6.get('V6-F')}")
        out = []
        for name, (pk, sk) in self.methods(dataset).items():
            family, status, note = fam.get(name, ("other", "experimental", ""))
            out.append(dict(name=name, power_model=pk, speed_model=sk, family=family, status="default" if name == default else status,
                            note=note, provenance="model forecast" if name == default or status == "reference" else "experimental method"))
        return out

    def model_set(self, dataset):
        """Identity of every frozen component behind a cached forecast (part of the cache key)."""
        d = WITHIN[dataset]
        if d not in self._modelset:
            bank = self.bank(dataset)
            ident = dict(v6=[r["checkpoint_sha256"] for r in X65.members(d, self.selected(dataset))],
                         v5=sorted(r["checkpoint_sha256"] for rs in bank.records.values() for r in rs),
                         exp24=[m["checkpoint_sha256"] for m in exp24_members(d)],
                         policy=sha256(RESULTS / "EXP63_adaptive_range" / d / "policy_frozen.json"), J=bank.J)
            self._modelset[d] = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
        return self._modelset[d]

    # ------------------------------------------------------------------ models
    def bank(self, dataset):
        d = WITHIN[dataset]
        if d not in self.banks:
            arm = v5_arm(d)
            extra = ("Downstream",) if arm and arm[1] == "Downstream" else ()
            inc = ("SelectedMA_power", "EXP19_frozen", "D_power_only", "E_speed_only", "J") + extra
            # the reference path lets the V5 bank call exp24_neural_predict (checkpoints read on every call)
            self.banks[d] = V5ModelBank(d, include=inc if self.optimised else inc + ("EXP24_StandardTCN",))
        return self.banks[d]

    def _exp24_models(self, d):
        if d not in self._exp24:
            from energycast.benchmark_models import make_benchmark
            models = []
            for m in exp24_members(d):
                path = PROJECT / m["checkpoint"].replace("\\", "/")
                if sha256(path) != m["checkpoint_sha256"]:
                    raise ValueError(f"Frozen checkpoint changed: {path}")
                rec = torch.load(path, map_location="cpu", weights_only=True)
                model = make_benchmark(rec["family"], rec["config"], rec["floor"]).eval()
                model.load_state_dict(rec["state_dict"])
                models.append(model)
            self._exp24[d] = models
        return self._exp24[d]

    def _exp24_predict(self, d, x3):
        """Same computation as energycast_v5.frozen_v4.exp24_neural_predict(...)['ensemble'] with members loaded once."""
        vals = []
        for model in self._exp24_models(d):
            parts = []
            with torch.inference_mode():
                for i in range(0, len(x3), 512):
                    parts.append(model(torch.from_numpy(np.ascontiguousarray(x3[i:i + 512], dtype=np.float32)))[0].numpy())
            vals.append(np.concatenate(parts))
        return np.mean(vals, axis=0).astype(np.float32)

    def _v6_models(self, d, sel):
        if d not in self._v6models:
            recs = X65.members(d, sel)
            for r in recs:
                if sha256(PROJECT / r["checkpoint"].replace("\\", "/")) != r["checkpoint_sha256"]:
                    raise ValueError(f"checkpoint changed: {r['checkpoint']}")
            stats = json.loads((RESULTS / X65.FOLDER[sel] / d / "protocol.json").read_text(encoding="utf-8"))["regime_feature_stats"]
            self._v6models[d] = ([load_v6(r) for r in recs], stats)
        return self._v6models[d]

    def _v6_predict(self, d, sel, x5):
        """Same computation as exp65_independent.v6_predict(d, sel, x) with members loaded once; also returns the mean
        ACEM gate activations (diagnostic) per window."""
        models, stats = self._v6_models(d, sel)
        r = standardised(x5, stats)
        xs = select_channels(x5, X65.FULL)
        outs = [predict_v6(m, xs, r if getattr(m, "uses_regime", False) else None, with_gates=True) for m in models]
        res = {t: np.mean([o[t] for o in outs], 0).astype(np.float32) for t in outs[0] if t != "_gates"}
        g = [o["_gates"] for o in outs if o.get("_gates") is not None]
        return res, (np.mean(g, 0) if g else None)

    def _gates_reference(self, d, sel, x5):
        """Reference-path gate diagnostic: members read from disk on every call, as exp65_independent.v6_predict does."""
        stats = json.loads((RESULTS / X65.FOLDER[sel] / d / "protocol.json").read_text(encoding="utf-8"))["regime_feature_stats"]
        r = standardised(x5, stats)
        g = []
        for rec in X65.members(d, sel):
            m = load_v6(rec)
            o = predict_v6(m, select_channels(x5, X65.FULL), r if getattr(m, "uses_regime", False) else None, with_gates=True)
            if o.get("_gates") is not None:
                g.append(o["_gates"])
        return np.mean(g, 0) if g else None

    # ------------------------------------------------------------------ causal inputs
    def _flight_arrays(self, dataset, flight):
        if flight not in self._arrays:
            fr = self.frame_of(dataset, flight)
            x5 = fr[list(CHANNELS)].to_numpy(np.float32)
            x3 = fr[list(COMMON3)].to_numpy(np.float32)
            bad = ~(np.isfinite(x5).all(1) & np.isfinite(x3).all(1))
            self._arrays[flight] = (x5, x3, np.r_[0, np.cumsum(bad)])
        return self._arrays[flight]

    def _window(self, dataset, flight, origin):
        """Equals energycast_v5.inference.window_at(frame, origin): rows origin-29..origin, None if any input is missing."""
        if not self.optimised:
            return window_at(self.frame_of(dataset, flight), origin)
        x5, x3, bad = self._flight_arrays(dataset, flight)
        if origin < 29 or origin >= len(x5) or bad[origin + 1] - bad[origin - 29] > 0:
            return None
        return x5[origin - 29:origin + 1], x3[origin - 29:origin + 1]

    # ------------------------------------------------------------------ inference
    def _assemble(self, dataset, X5, X3, pr, v6, gates, ms_each, reused):
        """Per-window output dicts from batched model outputs (shared by both paths, so every derived formula is identical)."""
        d, sel, pol, bank = WITHIN[dataset], self.selected(dataset), self.policy(dataset), self.bank(dataset)
        n = len(X5)
        hist = X5[:, :, CHANNELS.index(V)]
        v_now, p_now = X5[:, -1, CHANNELS.index(V)].astype(np.float32), X5[:, -1, CHANNELS.index(P)].astype(np.float32)
        with self.stages("motion_inference"):
            ma_speed = moving_average(hist, bank.stat["selected_ma_window_s"])
        # expert sets assembled exactly as exp65_independent.experts_for
        speed = dict(S_V6=v6[V], S_E=pr["speed"]["E_speed_only"], S_J=pr["speed"]["J_speed"], S_Downstream=pr["speed"]["Downstream"],
                     S_MA=ma_speed.astype(np.float32), S_Persistence=np.repeat(v_now[:, None], 60, 1))
        power = dict(P_V6=v6[P] if sel in X65.MULTI else pr["power"]["D_power_only"], P_D=pr["power"]["D_power_only"], P_J=pr["power"]["J_power"],
                     P_EXP24=pr["power"]["EXP24_StandardTCN"], P_MA=pr["power"]["SelectedMA_power"], P_Constant=np.repeat(p_now[:, None], 60, 1))
        with self.stages("regime_descriptors"):
            labels = regime_labels(X5)
            desc = descriptors(X5)
        with self.stages("adaptive_policy"):
            feats, _, aux = X63.features(d, SimpleNamespace(x=X5), speed, power)
            z = dict(labels=labels, feats=feats, ex={V: speed, P: power}, aux=aux)
            if self.optimised:
                traj, _ = X63.apply_policy(pol["final_parameters"], np.arange(n), labels, feats, z["ex"])
                thr = pol["abstention_thresholds"]
                flags = dict(invalid_telemetry=aux["valid"] < thr["validity_min"], unsupported_range=aux["clipped"],
                             disagreement_speed=aux["dis_v"] > thr["disagreement_speed_p95"], disagreement_power=aux["dis_p"] > thr["disagreement_power_p95"])
            else:
                _, traj, _, reasons = X63.policy_trajectories(d, z)
                flags = {k: reasons[k].to_numpy() for k in reasons.columns}
        keys = {pol["adaptive_policy"], pol["v6_range_method"]}
        iv = pr.get("EXP19_energy_interval_90")
        out = []
        for i in range(n):
            pw = {k: v[i] for k, v in pr["power"].items()}
            sp = {k: v[i] for k, v in pr["speed"].items()}
            sp["SelectedMA_speed"] = ma_speed[i]
            pw["P_Constant"] = power["P_Constant"][i]
            pw["V6:" + sel], sp["V6:" + sel] = power["P_V6"][i], speed["S_V6"][i]
            for k in keys:
                pw["policy:" + k], sp["policy:" + k] = traj[(k, P)][i], traj[(k, V)][i]
            out.append(dict(power=pw, speed=sp, window=(X5[i], X3[i]), inference_ms=ms_each, reused=reused,
                            regime=dict(label=str(labels[i]), descriptors={k: float(desc[k][i]) for k in FEATURES}, clipped=bool(aux["clipped"][i])),
                            reliability=dict(flags={k: bool(v[i]) for k, v in flags.items()}, disagreement_speed=float(aux["dis_v"][i]),
                                             disagreement_power=float(aux["dis_p"][i]), valid_fraction=float(aux["valid"][i])),
                            exp19_interval=None if iv is None else dict(lower_wh=iv["lower_wh"][i], upper_wh=iv["upper_wh"][i], horizons_s=list(iv["horizons_s"])),
                            acem_gates=None if gates is None else dict(g_power=float(gates[i][0]), g_speed=float(gates[i][1]))))
        return out

    def _infer(self, dataset, X5, X3):
        """Optimised batched inference of every application model for windows X5 (n,30,5) and X3 (n,30,3)."""
        d, sel = WITHIN[dataset], self.selected(dataset)
        t0 = time.perf_counter()
        with self.stages("model_inference"):
            pr = self.bank(dataset).predict(X5, X3, with_exp19_interval=True)
            with self.stages("power_inference"):
                pr["power"]["EXP24_StandardTCN"] = self._exp24_predict(d, X3)
            with self.stages("joint_inference"):
                v6, gates = self._v6_predict(d, sel, X5)
        out = self._assemble(dataset, X5, X3, pr, v6, gates, 1000 * (time.perf_counter() - t0) / len(X5), False)
        return out

    def _reference_predict(self, dataset, flight, origin):
        """Reference path: the existing functions composed at batch 1 (V5 bank incl. EXP24 reloading, exp65 v6_predict reloading)."""
        with self.stages("window_assembly"):
            w = window_at(self.frame_of(dataset, flight), origin)
        if w is None:
            return None
        d, sel = WITHIN[dataset], self.selected(dataset)
        X5, X3 = w[0][None], w[1][None]
        t0 = time.perf_counter()
        with self.stages("model_inference"):
            pr = self.bank(dataset).predict(X5, X3, with_exp19_interval=True)
            with self.stages("joint_inference"):
                v6 = X65.v6_predict(d, sel, X5)
                gates = self._gates_reference(d, sel, X5)
        return self._assemble(dataset, X5, X3, pr, v6, gates, 1000 * (time.perf_counter() - t0), False)[0]

    def prefetch(self, dataset, pairs):
        """Optimised: make every (flight, origin) in pairs available, computing all cache misses in one batch."""
        d, ms = WITHIN[dataset], self.model_set(dataset)
        todo, seen = [], set()
        for f, o in pairs:
            key = (d, f, int(o), ms)
            if key in seen or self.cache.get(key) is not None:
                continue
            seen.add(key)
            with self.stages("window_assembly"):
                w = self._window(dataset, f, int(o))
            if w is None:
                self.cache.put(key, UNAVAILABLE)
            else:
                todo.append((key, w))
        if todo:
            res = self._infer(dataset, np.stack([w[0] for _, w in todo]), np.stack([w[1] for _, w in todo]))
            for (key, _), r in zip(todo, res):
                self.cache.put(key, r)
        return len(todo)

    def _predict(self, dataset, flight, origin):
        key = (WITHIN[dataset], flight, int(origin))
        if self._hold is not None and key in self._hold:
            return self._hold[key]
        if self.optimised:
            self.prefetch(dataset, [(flight, origin)])
            hit = self.cache.data.get(key + (self.model_set(dataset),))
            r = hit if hit is not False else None
            if r is not None:
                r = dict(r, reused=True)
        else:
            r = self._reference_predict(dataset, flight, origin)
        if self._hold is not None:
            self._hold[key] = r
        return r

    @contextmanager
    def _request(self):
        """Request-scoped memo: within one public call each (flight, origin) is predicted at most once (V5 call counts kept)."""
        outer = self._hold is None
        if outer:
            self._hold = {}
        try:
            yield
        finally:
            if outer:
                self._hold = None

    # ------------------------------------------------------------------ public API
    def _matured(self, dataset, flight, origin):
        with self.stages("matured_errors"):
            if self.optimised:
                self.prefetch(dataset, [(flight, origin - h) for h in HORIZONS if origin - h >= 29])
            return V5Service._matured(self, dataset, flight, origin)

    def regime_timeline(self, dataset, flight, origin, span=120):
        """Proxy regime at each past origin of the displayed history, each from its own causal window (rows t-29..t);
        windows with a missing input are 'unavailable'. Vectorised in both modes (new V6 display, not a V5 stage)."""
        x5, _, bad = self._flight_arrays(dataset, flight)
        ts = list(range(max(29, origin - span + 1), min(origin, len(x5) - 1) + 1))
        ok = [t for t in ts if bad[t + 1] - bad[t - 29] == 0]
        got = dict(zip(ok, regime_labels(np.stack([x5[t - 29:t + 1] for t in ok])))) if ok else {}
        segments = []                       # run-length encoded: [first second, last second, label]
        for t in ts:
            lab = str(got[t]) if t in got else "unavailable"
            if segments and segments[-1][2] == lab and segments[-1][1] == t - 1:
                segments[-1][1] = t
            else:
                segments.append([t, t, lab])
        return dict(start_s=ts[0] if ts else None, end_s=ts[-1] if ts else None, segments=segments)

    def forecast(self, dataset, flight, origin, budget=10.0, reserve=0.1):
        with self.lock, self._request():
            with self.stages("forecast_assembly"):
                out = V5Service.forecast(self, dataset, flight, origin, budget, reserve)
                if out.get("status") != "ok":
                    out.update(v6=self._v6_meta(dataset), provenance=FIELD_PROVENANCE)
                    return out
                p = self._predict(dataset, flight, int(origin))
                fr = self.frame_of(dataset, flight)
                info = {m["name"]: m for m in self.method_info(dataset)}
                for name, m in out["methods"].items():
                    m.update(family=info[name]["family"], method_status=info[name]["status"], note=info[name]["note"],
                             provenance=info[name]["provenance"])
                with self.stages("regime_descriptors"):
                    timeline = self.regime_timeline(dataset, flight, int(origin))
                n, pol = self.v6_names(dataset), self.policy(dataset)
                ad = pol["final_parameters"]
                with self.stages("uncertainty"):
                    iv = p["exp19_interval"]
                    unc = dict(exp19_interval=None if iv is None else dict(horizons_s=iv["horizons_s"], lower_wh=iv["lower_wh"], upper_wh=iv["upper_wh"],
                                                                         point_wh=[float(np.sum(p["power"]["EXP19_frozen"][:h]) / 3600) for h in iv["horizons_s"]],
                                                                         nominal=0.9, provenance=FIELD_PROVENANCE["uncertainty.exp19_interval"]),
                               reliability=dict(p["reliability"], thresholds=pol["abstention_thresholds"], provenance=FIELD_PROVENANCE["uncertainty.reliability_flags"]),
                               range_interval=("validated calibrated range interval (V6-G PASS)" if self.gates6.get("V6-G") == "PASS" else
                                               f"no calibrated range interval is shown as validated (V6-G {self.gates6.get('V6-G')}, V5 Gate F {self.gates.get('F')})"),
                               gates={"V5-F": self.gates.get("F"), "V6-G": self.gates6.get("V6-G")})
                dur = len(fr) - 1
                out.update(clean(dict(v6=self._v6_meta(dataset), method_order=list(info),
                           regime=dict(p["regime"], timeline=timeline, acem_gates=p["acem_gates"],
                                       thresholds=dict(low_speed_mps=LOW_SPEED_MPS, trend_mps_per_5s=TREND_MPS_PER_5S, vertical_mps=VERTICAL_MPS),
                                       adaptive_rule={t: ad[t].get("A4_rule") for t in ad}, adaptive_policy=n["adaptive_key"], advanced=pol["advances"],
                                       note="PROXY REGIME derived from the causal 30-s window of recorded motion; not an autopilot flight mode "
                                            "(no flight-mode labels are recorded in AMOVFLY or M100D)"),
                           uncertainty=unc, gates6=self.gates6, issued_at_s=int(origin), reused_forecast=bool(p.get("reused")),
                           horizon=dict(recording_end_s=dur, outcome_observable_to_s=min(dur, int(origin) + 60),
                                        recording_ends_within_horizon=int(origin) + 60 > dur,
                                        note="replay metadata: the recording ends before the 60-s horizon, so later outcomes never mature"
                                             if int(origin) + 60 > dur else "the full 60-s outcome will mature if the replay continues"),
                           provenance=FIELD_PROVENANCE)))
            return out

    def _v6_meta(self, dataset):
        n, pol = self.v6_names(dataset), self.policy(dataset)
        return dict(selected_forecaster=n["sel"], candidate_method=n["candidate"], range_method=n["range_key"], range_method_display=n["range_method"],
                    adaptive_policy=n["adaptive_key"], adaptive_display=n["adaptive"], adaptive_advanced=bool(pol["advances"]),
                    promoted_in_direction=self._promoted(dataset), default_method=self._default_method(dataset),
                    default_rule="V6 range method is the default only if V6-F and V6-I pass and V6-B promotes it in this direction; "
                                 "otherwise the V5 rule (V5 arm only if V5 Gates E and H pass) and else the V4 constant-speed method")

    def _agents(self, dataset, origin, size, budget, reserve, method):
        """Advisory agent records exactly as V5Service.fleet builds them (used for user-created missions)."""
        out = []
        for i, f in enumerate(self.flights[dataset][:int(size)]):
            fr = self.frame_of(dataset, f)
            if origin >= len(fr) - 1:
                continue
            p = self._predict(dataset, f, origin)
            spent = prefix_spent_wh(fr, origin) if p else None
            if p is None or spent is None:
                continue
            pk, sk = self.methods(dataset)[method]
            out.append(dict(id=f"V-{i + 1:02}", flight_id=f, xy_m=self.xy[f], remaining_wh=budget - spent, reserve_wh=budget * reserve,
                            speed_mps=float(p["speed"][sk].mean()), power_w=float(p["power"][pk].mean()), available=True, busy_until_s=0,
                            uav_type="virtual"))
        return out

    def fleet(self, dataset, origin, size=5, budget=10.0, reserve=0.1, method=None, mission=None):
        with self.lock, self._request():
            origin = int(origin)
            if self.optimised:
                self.prefetch(dataset, [(f, origin) for f in self.flights[dataset][:int(size)]])
            with self.stages("fleet_state"):
                out = V5Service.fleet(self, dataset, origin, size, budget, reserve, method)
                sel = self.selected(dataset)
                cand = self.v6_names(dataset)["candidate"]
                states = defaultdict(int)
                for c in out["agents"]:
                    fr = self.frame_of(dataset, c["flight_id"])
                    c["issued_at_s"] = origin
                    if c["status"] != "ok":
                        c["energy_state"] = "completed" if c["status"] == "completed" else "unavailable"
                        states[c["energy_state"]] += 1
                        continue
                    p = self._predict(dataset, c["flight_id"], origin)
                    c["proxy_regime"] = p["regime"]["label"]
                    c["v6_candidate"] = clean(dict(method=cand, status="experimental", distance_60_m=float(np.sum(p["speed"]["V6:" + sel])),
                                                   energy_60_wh=float(np.sum(p["power"]["V6:" + sel]) / 3600)))
                    rth = c.get("return_to_home") or {}
                    warn = []
                    if c["remaining_wh"] is not None and c["remaining_wh"] <= c["reserve_wh"]:
                        warn.append("remaining simulated energy at or below reserve")
                    elif c["remaining_wh"] is not None and c["remaining_wh"] <= 2 * c["reserve_wh"]:
                        warn.append("remaining simulated energy below twice the reserve")
                    if rth.get("advisory") == "INSUFFICIENT_MARGIN":
                        warn.append("Return-to-Home margin below reserve")
                    if not c.get("charging"):
                        warn.append("no feasible charging station")
                    if origin + 60 > len(fr) - 1:
                        warn.append("recording ends within the 60-s horizon")
                    c["warnings"] = warn
                    c["energy_state"] = ("reserve" if c["remaining_wh"] <= c["reserve_wh"] else "warning" if any("margin" in w or "twice" in w for w in warn)
                                         else "nominal")
                    states[c["energy_state"]] += 1
                user = None
                if mission:
                    m = dict(id=str(mission.get("id", "USER-01"))[:24], kind=str(mission.get("kind", "user")),
                             waypoints_xy_m=[[float(x), float(y)] for x, y in mission["waypoints_xy_m"]][:8],
                             service_s=float(mission.get("service_s", 15)), hover_s=float(mission.get("hover_s", 5)), arrival_s=origin,
                             deadline_s=origin + float(mission.get("deadline_s", 300)))
                    if not m["waypoints_xy_m"] or not all(map(math.isfinite, sum(m["waypoints_xy_m"], []))):
                        raise ValueError("Mission waypoints must be finite local XY coordinates")
                    meth = out["method"]
                    agents = self._agents(dataset, origin, size, budget, reserve, meth)
                    with self.stages("mission"):
                        alloc = rank_candidates(agents, m, default_stations(), meth, now_s=origin) if agents else dict(status="NO_FEASIBLE_CANDIDATE", ranked=[])
                    user = clean(dict(mission=m, allocation=alloc))
                out.update(summary=dict(active=sum(1 for c in out["agents"] if c["status"] == "ok"), size=int(size), energy_states=dict(states),
                                        warnings=sum(len(c.get("warnings", [])) for c in out["agents"]),
                                        charging_recommended=sum(1 for c in out["agents"] if c.get("charging"))),
                           user_mission=user, method_info=self.method_info(dataset), v6=self._v6_meta(dataset), gates6=self.gates6,
                           provenance={k: v for k, v in FIELD_PROVENANCE.items() if k.startswith("fleet")})
            return out

    def frame(self, cmd: dict) -> dict:
        """One application update (what the WebSocket handler serves): fleet frame and/or the detail forecast of the
        selected recording at one origin. Optimised mode prefetches every window of the update in one batch."""
        dataset = cmd.get("dataset", "AMOVFLY")
        origin, size = int(cmd.get("origin", 60)), int(cmd.get("size", 5))
        budget, reserve = float(cmd.get("budget", 10)), float(cmd.get("reserve", .1))
        method, flight = cmd.get("method") or None, cmd.get("flight") or None
        parts = cmd.get("parts") or {}
        want_fleet, want_detail = parts.get("fleet", True), parts.get("detail", True) and bool(flight)
        if not 1 <= size <= 20:
            raise ValueError("Fleet size must be 1-20")
        if dataset not in WITHIN:
            raise ValueError("Unknown dataset")
        with self.lock:
            self.stages.reset()
            h0, m0 = self.cache.hits, self.cache.misses
            t0 = time.perf_counter()
            if self.optimised:
                pairs = [(f, origin) for f in self.flights[dataset][:size]] if want_fleet else []
                if want_detail:
                    pairs += [(flight, origin)] + [(flight, origin - h) for h in HORIZONS if origin - h >= 29]
                self.prefetch(dataset, [(f, o) for f, o in pairs if f in self.flights[dataset]])
            fleet = self.fleet(dataset, origin, size, budget, reserve, method, cmd.get("mission")) if want_fleet else None
            detail = self.forecast(dataset, flight, origin, budget, reserve) if want_detail else None
            ms = 1000 * (time.perf_counter() - t0)
            self.frames_served += 1
            st = self.stages.snapshot_ms()
            stats = dict(self.cache.stats(), frame_hits=self.cache.hits - h0, frame_misses=self.cache.misses - m0)
        return dict(status="ok", request_id=cmd.get("request_id"), client_tick=cmd.get("client_tick"), origin_s=origin, size=size,
                    optimised=self.optimised, fleet=fleet, forecast=detail, processing_ms=round(ms, 3), deadline_missed=ms > 1000,
                    stages_ms={k: round(v, 3) for k, v in st["exclusive"].items()}, cache=stats, torch_threads=torch.get_num_threads())
