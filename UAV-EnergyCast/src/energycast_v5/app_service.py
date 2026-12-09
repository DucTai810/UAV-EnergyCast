"""V5 application service: recorded-flight replay with power, speed, energy, distance and range
panels for the V4, statistical, independent and joint methods, plus mission advisories.

Causality: a frame at origin t uses inputs up to t only. Recorded values after t are never
returned. "Matured" errors compare the forecast issued at t - h with values recorded up to t.
Gate files decide which methods are labelled default or experimental; nothing is hard-coded.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from energycast.mission_intelligence import default_stations, rank_candidates, reassign, route_assessment, station_recommendation

from .baselines import moving_average
from .common import RESULTS
from .experiment_data import frames_for
from .inference import V5ModelBank, prefix_spent_wh, window_at
from .motion_data import splits
from .range_tasks import crossing_within, extrapolated_range

HORIZONS = (1, 5, 10, 30, 60)
WITHIN = {"AMOVFLY": "AMOVFLY_to_M100D", "M100D": "M100D_to_AMOVFLY"}
METHODS = {   # display name -> (power key, speed key or "Observed")
    "V4 constant speed": ("EXP19_frozen", "Observed"),
    "Statistical": ("SelectedMA_power", "SelectedMA_speed"),
    "Independent neural": ("D_power_only", "E_speed_only"),
    "Joint CEM-Net": ("J_power", "J_speed"),
}
V5_ARM = "V5 method (Gate E arm)"


def v5_arm(direction):
    """(power key, speed key) of the Gate E V5 arm of a direction (EXP55 gate_E.json), or None before EXP55."""
    g = _read("EXP55_trajectory_range/gate_E.json")
    if g is None:
        return None
    a = g["directions"][direction]["arms"]["GE_v5"]
    return a["power"], a["speed"]


def _read(path):
    p = RESULTS / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def gate_summary():
    files = {"A": "EXP51_motion_audit/gate_A.json", "B": "EXP52_speed_forecasting/gate_B.json", "C/D": "EXP53_joint_energy_motion/gates_C_D.json",
             "E": "EXP55_trajectory_range/gate_E.json", "F": "EXP56_joint_uncertainty/gate_F.json", "G": "EXP57_generalization/gate_G.json",
             "H": "EXP58_mission_decisions/gate_H.json", "I": "EXP59_cpu_application/gate_I.json"}
    out = {}
    for k, f in files.items():
        g = _read(f)
        if g is None:
            out.update({"C": "NOT_EVALUATED", "D": "NOT_EVALUATED"} if k == "C/D" else {k: "NOT_EVALUATED"})
        elif k == "C/D":
            out["C"], out["D"] = g.get("gate_C_overall"), g.get("gate_D_overall")
        else:
            out[k] = g.get("decision") or g.get("overall")
    return out


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    return x


class V5Service:
    def __init__(self):
        tab = splits()
        self.flights = {ds: sorted(tab[(tab.dataset == ds) & (tab.split == "test")].flight_id) for ds in WITHIN}
        self.frames, self.banks = {}, {}
        self.gates = gate_summary()
        rng = np.random.default_rng(2026)
        self.xy = {f: [float(rng.uniform(600, 1100)), float(rng.uniform(600, 1000))] for ds in self.flights for f in self.flights[ds]}

    def bank(self, dataset):
        d = WITHIN[dataset]
        if d not in self.banks:
            arm = v5_arm(d)
            extra = ("Downstream",) if arm and arm[1] == "Downstream" else ()
            self.banks[d] = V5ModelBank(d, include=("SelectedMA_power", "EXP19_frozen", "D_power_only", "E_speed_only", "J") + extra)
        return self.banks[d]

    def methods(self, dataset):
        """The four fixed display methods, plus the Gate E V5 arm when it differs from all of them."""
        out = dict(METHODS)
        arm = v5_arm(WITHIN[dataset])
        if arm and arm not in out.values():
            out[V5_ARM] = arm
        return out

    def v5_display_name(self, dataset):
        arm = v5_arm(WITHIN[dataset])
        if arm is None:
            return None
        return next((k for k, v in self.methods(dataset).items() if v == arm), None)

    def frame_of(self, dataset, flight):
        if flight not in self.flights.get(dataset, []):
            raise ValueError("Unknown held-out test recording")
        if flight not in self.frames:
            self.frames.update(frames_for([flight]))
        return self.frames[flight]

    def catalog(self, dataset):
        if dataset not in self.flights:
            raise ValueError("Unknown dataset")
        return [dict(flight_id=f, duration_s=int(len(self.frame_of(dataset, f)) - 1)) for f in self.flights[dataset]]

    def _predict(self, dataset, flight, origin):
        fr = self.frame_of(dataset, flight)
        w = window_at(fr, origin)
        if w is None:
            return None
        bank = self.bank(dataset)
        t0 = time.perf_counter()
        pr = bank.predict(w[0][None], w[1][None])
        ms = 1000 * (time.perf_counter() - t0)
        speed = dict(pr["speed"])
        speed["SelectedMA_speed"] = moving_average(w[0][None, :, 1], bank.stat["selected_ma_window_s"])
        return dict(power={k: v[0] for k, v in pr["power"].items()}, speed={k: v[0] for k, v in speed.items()}, inference_ms=ms,
                    window=w)

    def forecast(self, dataset, flight, origin, budget=10.0, reserve=0.1):
        if not (0 < budget <= 1000) or not (0 <= reserve < 1):
            raise ValueError("Invalid simulated budget or reserve")
        fr = self.frame_of(dataset, flight)
        origin = int(origin)
        if origin >= len(fr) - 1:
            return dict(status="completed", flight_id=flight, origin_s=origin)
        hist = fr.iloc[max(0, origin - 119):origin + 1]
        out = dict(status="ok", dataset=dataset, flight_id=flight, origin_s=origin, direction=WITHIN[dataset], gates=self.gates,
                   recorded=dict(time_s=hist.index.tolist(), power_w=hist.power_w.tolist(), hspeed_mps=hist.hspeed_mps.tolist()),
                   horizons_s=list(HORIZONS), source_mode="recorded-flight replay (held-out test recording)",
                   labels=dict(recorded="recorded", predicted="model forecast", simulated="simulated budget/geometry", derived="derived from recorded"))
        p = self._predict(dataset, flight, origin)
        if p is None:
            out.update(status="UNAVAILABLE", reason="incomplete 30 s input window")
            return clean(out)
        spent = prefix_spent_wh(fr, origin)
        available = budget * (1 - reserve) - spent if spent is not None else None
        methods = {}
        for name, (pk, sk) in self.methods(dataset).items():
            pw, sp = p["power"][pk], p["speed"][sk]
            e, d = np.cumsum(pw) / 3600, np.cumsum(sp)
            m = dict(power_model=pk, speed_model=sk, power_w=pw, speed_mps=sp, energy_wh_at=[e[h - 1] for h in HORIZONS],
                     distance_m_at=[d[h - 1] for h in HORIZONS], average_power_w=float(pw.mean()), average_speed_mps=float(sp.mean()))
            if available is None:
                m["range"] = dict(status="SENSOR_DATA_UNAVAILABLE", reason="power record incomplete since recording start; spent energy unknown")
            elif available <= 0:
                m["range"] = dict(status="ALREADY_EXHAUSTED", available_wh=available)
            else:
                tau, crossed, dist = crossing_within(pw[None], sp[None], np.array([available]))
                v = float(p["window"][0][-1, 1]) if sk == "Observed" else float(d[-1] / 60)
                t_d, dist_d, abst = extrapolated_range(np.array([e[-1]]), np.array([v]), np.array([available]))
                m["range"] = dict(status="CROSSING_WITHIN_60S" if crossed[0] else "HORIZON_CENSORED", available_wh=available,
                                  crossing_time_s=float(tau[0]) if crossed[0] else None, crossing_distance_m=float(dist[0]) if crossed[0] else None,
                                  distance_to_60s_m=None if crossed[0] else float(dist[0]),
                                  extrapolated=dict(status="ABSTAIN" if abst[0] else "EXTRAPOLATION_NOT_VALIDATED_BEYOND_60S",
                                                    time_s=None if abst[0] else float(t_d[0]), distance_m=None if abst[0] else float(dist_d[0])),
                                  uncertainty=("calibrated interval (Gate F passed)" if self.gates.get("F") == "PASS"
                                               else f"no calibrated range interval (Gate F {self.gates.get('F')})"))
            methods[name] = m
        out.update(methods=methods, inference_ms=p["inference_ms"], simulated_budget=dict(initial_wh=budget, reserve_wh=budget * reserve,
                   spent_recorded_wh=spent, available_after_reserve_wh=available),
                   matured=self._matured(dataset, flight, origin), current=dict(power_w=float(p["window"][0][-1, 0]), hspeed_mps=float(p["window"][0][-1, 1])),
                   default_method=self._default_method(dataset), reachability_note="Path length is not a geographical reachability radius.")
        return clean(out)

    def _matured(self, dataset, flight, origin):
        """Forecasts issued at origin - h whose outcome time origin has been recorded."""
        fr = self.frame_of(dataset, flight)
        rows = []
        for h in HORIZONS:
            t0 = origin - h
            p = self._predict(dataset, flight, t0) if t0 >= 29 else None
            if p is None:
                continue
            rec_p = fr.power_w.to_numpy(float)[t0 + 1:origin + 1]
            rec_v = fr.hspeed_mps.to_numpy(float)[t0 + 1:origin + 1]
            if not (np.isfinite(rec_p).all() and np.isfinite(rec_v).all()):
                continue
            row = dict(horizon_s=h, issued_at_s=t0, recorded_energy_wh=float(rec_p.sum() / 3600), recorded_distance_m=float(rec_v.sum()))
            for name, (pk, sk) in self.methods(dataset).items():
                row[name] = dict(energy_error_wh=float(p["power"][pk][:h].sum() / 3600 - rec_p.sum() / 3600),
                                 distance_error_m=float(p["speed"][sk][:h].sum() - rec_v.sum()))
            rows.append(row)
        return rows

    def _default_method(self, dataset):
        """EXP58 acceptance rule: the V5 arm (Gate E power/speed choice, which already encodes Gates B-D) is the default
        only if Gates E and H pass; otherwise the V4 constant-speed method stays the default."""
        g = self.gates
        if g.get("H") == "PASS" and g.get("E") == "PASS" and self.v5_display_name(dataset):
            return self.v5_display_name(dataset)
        return "V4 constant speed"

    def fleet(self, dataset, origin, size=5, budget=10.0, reserve=0.1, method=None):
        method = method or self._default_method(dataset)      # no method requested: the gate-derived default
        if method not in self.methods(dataset):
            raise ValueError("Unknown method")
        flights = self.flights[dataset][:int(size)]
        stations = default_stations()
        agents, cards = [], []
        for i, f in enumerate(flights):
            fr = self.frame_of(dataset, f)
            if origin >= len(fr) - 1:
                cards.append(dict(agent_id=f"V-{i + 1:02}", flight_id=f, status="completed"))
                continue
            p = self._predict(dataset, f, origin)
            spent = prefix_spent_wh(fr, origin) if p else None
            if p is None or spent is None:
                cards.append(dict(agent_id=f"V-{i + 1:02}", flight_id=f, status="UNAVAILABLE"))
                continue
            pk, sk = self.methods(dataset)[method]
            pw, sp = float(p["power"][pk].mean()), float(p["speed"][sk].mean())
            rem = budget - spent
            a = dict(id=f"V-{i + 1:02}", flight_id=f, xy_m=self.xy[f], remaining_wh=rem, reserve_wh=budget * reserve, speed_mps=sp, power_w=pw,
                     available=True, busy_until_s=0, uav_type="virtual")
            agents.append(a)
            home = min(stations, key=lambda s: float(np.linalg.norm(np.asarray(s["xy_m"]) - self.xy[f])))
            dist = float(np.linalg.norm(np.asarray(home["xy_m"]) - self.xy[f]))
            dur = dist / sp if sp >= .1 else None
            energy = pw * dur / 3600 if dur else None
            margin = rem - energy - budget * reserve if energy is not None else None
            cards.append(dict(agent_id=a["id"], flight_id=f, status="ok", xy_m=self.xy[f], observed_power_w=float(p["window"][0][-1, 0]),
                              observed_speed_mps=float(p["window"][0][-1, 1]), predicted_avg_power_w=pw, predicted_avg_speed_mps=sp,
                              remaining_wh=rem, reserve_wh=budget * reserve,
                              return_to_home=dict(station_id=home["id"], distance_m=dist, duration_s=dur, return_energy_wh=energy, margin_wh=margin,
                                                  extrapolated=bool(dur and dur > 60), advisory="FEASIBLE" if (margin is not None and margin >= 0)
                                                  else "UNAVAILABLE" if margin is None else "INSUFFICIENT_MARGIN",
                                                  uncertainty=f"point forecast (Gate F {self.gates.get('F')})"),
                              charging=station_recommendation(a, stations, "AvailabilityAware").get("recommendation")))
        mission = dict(id="TRAFFIC-01", kind="traffic", waypoints_xy_m=[[850, 800]], service_s=15, hover_s=5, arrival_s=origin, deadline_s=origin + 300)
        alloc = rank_candidates(agents, mission, stations, method, now_s=origin) if agents else dict(status="NO_FEASIBLE_CANDIDATE", ranked=[])
        switch = None
        if agents:   # incumbent = V-01; a switch is only proposed when its own route margin is negative
            inc = agents[0]
            st = min(stations, key=lambda s: float(np.linalg.norm(np.asarray(s["xy_m"]) - inc["xy_m"])))
            inc_margin = route_assessment(inc, mission, st).get("margin_wh")    # None when planning speed < 0.1 m/s (hover)
            reason = "ENERGY_MARGIN" if inc_margin is not None and inc_margin < 0 else "MONITOR"
            switch = reassign(inc["id"], alloc, reason, origin, current_margin_wh=inc_margin)
            switch["incumbent_margin_wh"] = inc_margin
        return clean(dict(dataset=dataset, origin_s=origin, method=method, method_status="default" if method == self._default_method(dataset) else "experimental",
                          gates=self.gates, agents=cards, stations=stations, mission=mission, allocation=alloc, reassignment=switch,
                          advisory_only=True, simulation=True, certified_safe=False))
