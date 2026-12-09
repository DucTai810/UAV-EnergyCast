"""Smart City UAV Intelligence Platform: application service (directive sections 11 and 12).

Every value the web application shows is computed here from the modules the experiments use:
  * episodes   EXP78 protocol (energycast_smartcity.protocol.generate_episode) on held-out test recordings
  * simulator  the corrected event-driven FleetSimulator (EXP77), stepped one simulated second per update
  * forecasts  the causal forecast store: forecasts issued by the frozen, hash-verified models at every origin from the
               30-s window ending at that origin (EXP77 store check). Live re-inference with the same models is
               available per UAV (DirectionForecasters) and compared with the store.
  * decisions  the policies benchmarked in EXP82 (the same constructors and risk factors); the application default
               is the policy chosen by the frozen EXP82 rule
  * budget     the shared local energy-budget distance function (EXP80)
Ground truth is shown only once it is observable (rows <= the replay pointer). Nothing here controls an aircraft;
positions are schematic coordinates of a synthetic city, energy values are declared simulated allowances.
"""
from __future__ import annotations

import itertools
import json
import math
import threading
import time
from collections import deque

import numpy as np

from energycast.mission_intelligence import route_assessment
from energycast_smartcity.common import CONFIGS, PROJECT, RESULTS, git_state
from energycast_smartcity.episodes import build_sim, stations_from
from energycast_smartcity.fleet import load_flight
from energycast_smartcity.forecasters import COMMON3, CHANNELS, METHODS, REGIMES, SOURCE, TARGET, trajectory
from energycast_smartcity.local_budget import local_budget_distance
from energycast_smartcity.policies import StandardPolicy, mission_dict, nearest_station
from energycast_smartcity.protocol import constants, design, generate_episode
from energycast_smartcity.risk_policy import EXPLAIN, MonitorAbort, RiskAwarePolicy
from energycast_smartcity.simulator import Request

HORIZONS = (1, 5, 10, 30, 60)
KAPPA_PATH = RESULTS / "EXP81_risk_aware_mission_allocation/kappa_lock.json"
EXP82 = RESULTS / "EXP82_mission_completion_risk"
EXP83 = RESULTS / "EXP83_charging_and_reassignment"
VERSION = "smart-city-1.0.0"

# policy name -> forecast method; identical to scripts/smart_city/exp82_benchmark.py (asserted by tests/smart_city/test_app_service.py)
STANDARD = {"Random": "Persistence", "Nearest": "Persistence", "HighestBattery": "Persistence", "CurrentPower_ConstantSpeed": "Persistence",
            "MovingAverage": "MovingAverage", "Power_CS": "Power_CS", "Independent_EM": "Independent_EM", "Independent_TCNs": "Independent_TCNs",
            "CEM_Net": "CEM_Net", "ACEM_Net": "ACEM_Net", "Reliability_Selected": "Reliability_Selected",
            "Conservative_Envelope": "Conservative_Envelope", "Residual_TCN": "Residual_TCN"}
RISK = {"RiskAware_Selected": ("Reliability_Selected", {}), "RiskAware_MA": ("MovingAverage", {}), "RiskAware_ACEM": ("ACEM_Net", {}),
        "RiskAware_Selected_validated_only": ("Reliability_Selected", dict(validated_only=True)),
        "RiskAware_Selected_abstain": ("Reliability_Selected", dict(abstain_on_flags=True)),
        "PowerCS_Upper90": ("Power_CS", dict(variant="upper90"))}
LABEL = {
    "Persistence": "Persistence", "MovingAverage": "Moving Average", "Power_CS": "Power-CS", "Independent_TCNs": "Independent TCNs",
    "Independent_EM": "Independent energy-motion", "CEM_Net": "CEM-Net", "ACEM_Net": "ACEM-Net", "Residual_TCN": "Residual TCN",
    "Reliability_Selected": "Reliability-selected", "Conservative_Envelope": "Conservative envelope",
    "Random": "Random (control)", "Nearest": "Nearest (control)", "HighestBattery": "Highest allowance (control)",
    "CurrentPower_ConstantSpeed": "Current power, constant speed", "RiskAware_Selected": "Risk-aware (reliability-selected)",
    "RiskAware_MA": "Risk-aware (Moving Average)", "RiskAware_ACEM": "Risk-aware (ACEM-Net)",
    "RiskAware_Selected_validated_only": "Risk-aware, validated horizon only", "RiskAware_Selected_abstain": "Risk-aware, abstains on flags",
    "PowerCS_Upper90": "Power-CS 90% upper bound",
}
LAB_METHODS = ("MovingAverage", "Power_CS", "Independent_EM", "Independent_TCNs", "CEM_Net", "ACEM_Net", "Reliability_Selected", "Residual_TCN",
               "Persistence")
FORECAST_KEYS = ("P_MA", "P_EXP19", "P_D", "P_J", "P_ACEM", "P_RES", "V_MA", "V_E", "V_L", "V_J", "V_ACEM", "V_RES", "EXP19_lower_wh", "EXP19_upper_wh")


def _f(x, nd=4):
    """JSON-safe float (None for NaN/inf/None)."""
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _arr(a, nd=4):
    return [_f(v, nd) for v in np.asarray(a, float).ravel()]


def _read_json(p):
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except ValueError:
        return None


class RecordingPolicy:
    """Delegates every call to the wrapped policy and keeps its last decision per request for display (no behaviour change)."""

    def __init__(self, inner):
        self.inner = inner
        self.decisions = {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def decide(self, sim, r, cands):
        dec = self.inner.decide(sim, r, cands)
        self.decisions[r.id] = dict(t=sim.t, outcome=dec["outcome"], uid=dec.get("uid"), reason_code=dec.get("reason_code"),
                                    explanation=dec.get("explanation") or EXPLAIN.get(dec["outcome"], dec["outcome"]))
        return dec

    def needs_recharge(self, sim, u, at_station=False):
        return self.inner.needs_recharge(sim, u, at_station)


class _UAVView:
    """Read-only UAV proxy with an overridden reserve (mission planning never mutates the session)."""

    def __init__(self, u, reserve):
        self._u, self.reserve = u, float(reserve)

    def __getattr__(self, name):
        return getattr(self._u, name)


class _DeclaredSpeed:
    def __init__(self, fv, v):
        self.fv, self.v = fv, float(v)

    def means(self, u, method):
        f = self.fv.means(u, method)
        return None if f is None else (f[0], self.v)

    def at(self, u, method):
        f = self.fv.at(u, method)
        return None if f is None else (f[0], np.full(60, self.v))

    def field(self, u, name):
        return self.fv.field(u, name)


class _SimView:
    def __init__(self, sim, fv):
        self._sim, self.fv = sim, fv

    def __getattr__(self, name):
        return getattr(self._sim, name)


class SmartCityService:
    """Shared, read-only resources (protocol, recordings, forecast stores, frozen models) and the live sessions."""

    def __init__(self):
        self.c, self.d = constants(), design()
        from energycast_v5.motion_data import splits
        tab = splits()
        self.pools = {ds: sorted(tab[(tab.dataset == ds) & (tab.split == "test")].flight_id) for ds in ("AMOVFLY", "M100D")}
        self.kappa = _read_json(KAPPA_PATH)
        self.adv = _read_json(EXP82 / "advancement.json")
        self.dec83 = _read_json(EXP83 / "exp83_decision.json")
        self.default_policy = (self.adv or {}).get("application_default", "MovingAverage")
        self.reassignment = "monitor_abort" if (self.dec83 or {}).get("automatic_reassignment_enabled") else "none"
        self.frames, self.records = {}, {}
        self._last_valid = {}
        self._fc, self._fc_lock = {}, threading.Lock()
        self.sessions = {}
        self._ids = itertools.count(1)
        self.git = git_state()

    # ------------------------------------------------------------------ resources
    def _frames(self, flights):
        miss = [f for f in flights if f not in self.frames]
        if miss:
            from energycast_v5.experiment_data import frames_for
            self.frames.update(frames_for(miss))
        return self.frames

    def records_for(self, direction, flights):
        recs = self.records.setdefault(direction, {})
        miss = [f for f in flights if f not in recs]
        if miss:
            fr = self._frames(miss)
            for f in miss:
                recs[f] = load_flight(direction, f, fr[f])
                ok = recs[f].store_row >= 0
                self._last_valid[(direction, f)] = np.maximum.accumulate(np.where(ok, np.arange(len(ok)), -1))
        return recs

    def last_valid(self, direction, flight, k):
        lv = self._last_valid[(direction, flight)]
        return int(lv[k]) if 0 <= k < len(lv) else -1

    def forecasters(self, direction):
        with self._fc_lock:
            if direction not in self._fc:
                from energycast_smartcity.forecasters import DirectionForecasters
                self._fc[direction] = DirectionForecasters(direction)
            return self._fc[direction]

    def episode(self, stratum, fleet_size, seed):
        st = self.d["strata"][stratum]
        return generate_episode(stratum, int(fleet_size), int(seed), self.pools[st["fleet_dataset"]], self.c, self.d)

    def make_policy(self, name, direction, q="0.9"):
        if name in STANDARD:
            return StandardPolicy(name, method=STANDARD[name])
        base, opts = RISK[name]
        k = self.kappa
        if opts.get("variant") == "upper90":
            return RiskAwarePolicy(name, base, {"validated": 1.0, "extrapolated": 1.0}, k["t_norm_s"][direction], **opts)
        kap = {c: k["kappa"][direction][base][c][q] for c in ("validated", "extrapolated")}
        return RiskAwarePolicy(name, base, kap, k["t_norm_s"][direction], **opts)

    def policy_status(self):
        """Status of every policy from the stored EXP82 evaluation (never asserted without a result file)."""
        out = {}
        cand = (self.adv or {}).get("candidates", {})
        for p in list(STANDARD) + list(RISK):
            if p == self.default_policy:
                s = "APPLICATION_DEFAULT"
            elif p in cand:
                s = "EVALUATED_" + cand[p]["decision"]
            elif p in ("Random", "Nearest", "HighestBattery"):
                s = "CONTROL"
            else:
                s = "RESEARCH_COMPARISON"
            out[p] = dict(label=LABEL.get(p, p), status=s, method=STANDARD.get(p) or RISK[p][0], kind="risk_aware" if p in RISK else "standard")
        return out

    # ------------------------------------------------------------------ sessions
    def create_session(self, stratum="AMOVFLY_within", fleet_size=10, seed=2101, beta=0.6, policy=None, gap_mode="strict", reassignment=None):
        s = Session(self, stratum, fleet_size, seed, beta, policy or self.default_policy, gap_mode, reassignment or self.reassignment)
        sid = f"S{next(self._ids):03d}"
        s.id = sid
        self.sessions[sid] = s
        while len(self.sessions) > 6:                       # bounded memory: drop the oldest session
            self.sessions.pop(next(iter(self.sessions)))
        return s

    def scenarios(self):
        d = self.d
        return dict(strata={k: dict(direction=v["direction"], fleet_dataset=v["fleet_dataset"]) for k, v in d["strata"].items()},
                    fleet_sizes=d["fleet_sizes"], seeds=d["seeds"], beta=d["allowance"]["beta"],
                    default=dict(stratum="AMOVFLY_within", fleet_size=10, seed=2101, beta=0.6, policy=self.default_policy,
                                 reassignment=self.reassignment),
                    policies=self.policy_status(), labels=LABEL,
                    allowance_wh={ds: v["allowance_wh"] for ds, v in self.c["datasets"].items()})


class Session:
    """One live episode: a deterministic simulator stepped one simulated second at a time."""

    def __init__(self, svc, stratum, fleet_size, seed, beta, policy, gap_mode, reassignment):
        self.svc = svc
        self.spec = dict(stratum=stratum, fleet_size=int(fleet_size), seed=int(seed), beta=float(beta), policy=policy, gap_mode=gap_mode,
                         reassignment=reassignment)
        self.ep = svc.episode(stratum, fleet_size, seed)
        self.direction = self.ep["direction"]
        self.ds = self.ep["fleet_dataset"]
        self.lock = threading.RLock()
        self.user_requests = 0
        self._build()

    def _build(self):
        ep, svc, d = self.ep, self.svc, self.direction
        self.recs = svc.records_for(d, ep["flights"])
        k = svc.c["datasets"][self.ds]
        self.v_ref = float(k["v_ref_mps"])
        self.cfg = dict(allowance_wh=float(k["allowance_wh"][str(self.spec["beta"])]), reserve_fraction=0.1, ledger_origin="activation",
                        gap_mode=self.spec["gap_mode"], max_wait_s=60, reevaluate_s=10, monitor_s=5, rewarm_s=30, recharge_rule="forecast",
                        min_useful_s=60, reassignment=self.spec["reassignment"], power_multiplier=1.0, t_cap=20000, route_speed_mps=None)
        self.policy_inner = svc.make_policy(self.spec["policy"], d)
        self.policy = RecordingPolicy(self.policy_inner)
        rp = None
        if self.spec["reassignment"] == "monitor_abort":
            rp = MonitorAbort(self.policy_inner.method, getattr(self.policy_inner, "kappa", None) if isinstance(self.policy_inner, RiskAwarePolicy) else None)
        self.sim = build_sim(d, ep["flights"], {}, ep["positions"], [Request(**r) for r in ep["requests"]], self.policy, self.cfg,
                             stations_from(ep["stations"]), reassign_policy=rp, records=self.recs, launch=ep["launch"])
        self.trails = {uid: deque(maxlen=120) for uid in self.sim.order}
        pts = [s[1] for s in ep["stations"]] + list(ep["positions"].values()) + [w for r in ep["requests"] for w in r["waypoints"]]
        xs, ys = [float(q[0]) for q in pts], [float(q[1]) for q in pts]
        pad = 0.08 * max(max(xs) - min(xs), max(ys) - min(ys), 200.0)
        self.extent = [round(min(xs) - pad, 1), round(min(ys) - pad, 1), round(max(xs) + pad, 1), round(max(ys) + pad, 1)]
        self.ev_i = 0
        self.recent = deque(maxlen=40)
        self.charge = {}
        self.perf = deque(maxlen=900)
        self.user_requests = 0

    # ------------------------------------------------------------------ time
    def step(self, n=1):
        with self.lock:
            t0 = time.perf_counter()
            for _ in range(int(n)):
                if self.sim.finished():
                    break
                self.sim.step()
                for uid in self.sim.order:
                    self.trails[uid].append(self.sim.uavs[uid].xy)
            self._ingest_events()
            return 1000 * (time.perf_counter() - t0)

    def seek(self, t):
        with self.lock:
            t = int(t)
            if t < self.sim.t:
                self._build()
            while self.sim.t < t and not self.sim.finished():
                self.sim.step()
                for uid in self.sim.order:
                    self.trails[uid].append(self.sim.uavs[uid].xy)
            self._ingest_events()

    def _ingest_events(self):
        ev = self.sim.events
        for t, kind, p in ev[self.ev_i:]:
            if kind == "charge_start":
                self.charge[p["uid"]] = dict(start=t, until=p["until"], station=p["station"])
            if kind in ("assign", "mission_end", "charge_start", "charge_end", "charge_queue", "reassignment_requeue", "request_expired",
                        "terminal", "reserve_breach"):
                self.recent.append(dict(t=t, kind=kind, **{a: (_f(b) if isinstance(b, float) else b) for a, b in p.items()}))
        self.ev_i = len(ev)

    # ------------------------------------------------------------------ fleet frame
    def _forecast_state(self, u):
        if not (0 <= u.k < u.L):
            return None
        o = self.svc.last_valid(self.direction, u.flight_id, u.k)
        if o < 0:
            return dict(origin_k=None, age_s=None, fresh=False)
        rec = self.recs[u.flight_id]
        row = int(rec.store_row[o])
        st = rec.store
        p, v = trajectory(st, self.policy_inner.method, rows=[row])
        out = dict(origin_k=o, age_s=int(u.k - o), fresh=bool(o == u.k), issued_t=int(self.sim.t - (u.k - o)),
                   method=self.policy_inner.method, mean_power_w=_f(p.mean(), 2), mean_speed_mps=_f(v.mean(), 3))
        if "regime" in st:
            out["regime"] = REGIMES[int(st["regime"][row])] if 0 <= int(st["regime"][row]) < len(REGIMES) else None
        for fl in ("flag_unsupported_regime", "flag_disagreement_power", "flag_disagreement_speed"):
            if fl in st:
                out[fl] = bool(st[fl][row])
        return out

    def frame(self):
        with self.lock:
            sim, t = self.sim, self.sim.t
            uavs, alerts = [], []
            counts = dict(total=len(sim.order), available=0, busy=0, charging=0, insufficient_energy=0, offline=0, warm_up=0, telemetry=0)
            for uid in sim.order:
                u = sim.uavs[uid]
                rem = u.remaining
                fc = self._forecast_state(u)
                a = []
                if u.terminal is not None:
                    a.append(("OFFLINE_" + u.terminal.upper(), "info"))
                elif t < u.launch_s:
                    a.append(("NOT_LAUNCHED", "info"))
                if u.state == "INSUFFICIENT_HISTORY" and u.terminal is None:
                    a.append(("WARM_UP", "info"))
                if u.state == "TELEMETRY_UNAVAILABLE" and u.terminal is None:
                    a.append(("TELEMETRY_UNAVAILABLE", "warning"))
                low = rem is not None and u.terminal is None and rem < u.reserve
                if low:
                    a.append(("BELOW_RESERVE", "critical"))
                if fc and fc.get("age_s") and u.terminal is None:
                    a.append(("STALE_FORECAST", "warning"))
                if fc and fc.get("flag_unsupported_regime") and u.terminal is None:
                    a.append(("UNSUPPORTED_REGIME", "warning"))
                if u.rth is not None:
                    a.append(("RETURNING_" + str(u.rth.get("reason", "RECHARGE")), "warning" if str(u.rth.get("reason", "")).startswith("ABORT") else "info"))
                needs = None
                if u.state == "AVAILABLE" and u.terminal is None and rem is not None:
                    needs = self.policy_inner.needs_recharge(sim, u)
                    if needs:
                        a.append(("RECHARGE_ADVISED", "warning"))
                if u.terminal is None:
                    if u.state == "AVAILABLE":
                        counts["available"] += 1
                    elif u.state == "CHARGING":
                        counts["charging"] += 1
                    elif u.state in ("RESERVED", "EN_ROUTE", "EXECUTING_MISSION", "RETURNING", "COMPLETED"):
                        counts["busy"] += 1
                    elif u.state == "INSUFFICIENT_HISTORY":
                        counts["warm_up"] += 1
                    elif u.state == "TELEMETRY_UNAVAILABLE":
                        counts["telemetry"] += 1
                    elif u.state == "OFFLINE":
                        counts["offline"] += 1
                    if low or needs:
                        counts["insufficient_energy"] += 1
                else:
                    counts["offline"] += 1
                m = u.mission
                mis = None
                if m is not None:
                    st = sim.stations[m.station_id]
                    mis = dict(id=m.request.id, kind=m.request.kind, leg=m.leg, progress_m=_f(m.progress, 1), go_m=_f(m.go_len, 1),
                               back_m=_f(m.back_len, 1), waypoints=[[_f(x, 1) for x in w] for w in m.request.waypoints], start_xy=_arr(m.start_xy, 1),
                               station_id=m.station_id, station_xy=_arr(st.xy, 1), assigned_s=m.assigned_s, service_left=m.service_left,
                               planned_total_s=_f((m.planned or {}).get("total_duration_s"), 1), planned_margin_wh=_f((m.planned or {}).get("margin_wh"), 3))
                rth = None
                if u.rth is not None:
                    st = sim.stations[u.rth["station_id"]]
                    rth = dict(station_id=st.id, station_xy=_arr(st.xy, 1), progress_m=_f(u.rth["progress"], 1), length_m=_f(u.rth["length"], 1),
                               reason=u.rth.get("reason"))
                ch = None
                if u.state == "CHARGING" and u.terminal is None:
                    c = self.charge.get(uid)
                    if u.charge_end is None:
                        ch = dict(station_id=u.station_id, queued=True, progress=0.0)
                    elif c:
                        dur = max(1, c["until"] - c["start"])
                        ch = dict(station_id=u.station_id, queued=False, progress=_f(min(1.0, (t - c["start"]) / dur), 3), until_s=c["until"])
                uavs.append(dict(uid=uid, flight_id=u.flight_id, state=u.state, terminal=u.terminal, xy=_arr(u.xy, 1), k=int(u.k), rows=int(u.L),
                                 launch_s=u.launch_s, remaining_wh=_f(rem, 3), allowance_wh=_f(u.allowance, 3), reserve_wh=_f(u.reserve, 3),
                                 cycle=u.cycle, mission=mis, rth=rth, charging=ch, forecast=fc, alerts=[x[0] for x in a],
                                 advisory=None if not needs else dict(station_id=needs["station_id"], predicted_return_wh=_f(needs["predicted_return_wh"], 3),
                                                                      threshold_wh=_f(needs["threshold_wh"], 3))))
                for code, sev in a:
                    if sev != "info":
                        alerts.append(dict(uid=uid, code=code, severity=sev))
            done = sim.done_requests
            outcomes = {}
            for r in done:
                outcomes[r.outcome] = outcomes.get(r.outcome, 0) + 1
            mout = {}
            for m in sim.missions:
                mout[m.outcome] = mout.get(m.outcome, 0) + 1
            viol = sum(1 for m in sim.missions if m.outcome == "INTERRUPTED" or (m.outcome == "COMPLETED" and m.remaining_at_end_wh is not None
                                                                                  and m.remaining_at_end_wh < m.reserve_wh))
            within = sum(1 for m in sim.missions if m.outcome == "COMPLETED" and m.remaining_at_end_wh is not None and m.remaining_at_end_wh >= m.reserve_wh)
            pend = [dict(id=r.id, kind=r.kind, priority=r.priority, waypoints=[[_f(x, 1) for x in w] for w in r.waypoints], arrival_s=r.arrival_s,
                         waiting_s=t - r.arrival_s, attempts=r.attempts, last_reason=r.last_reason, max_wait_s=r.max_wait_s) for r in sim.pending]
            recent_dec = []
            for r in done[-14:][::-1]:
                d = self.policy.decisions.get(r.id, {})
                recent_dec.append(dict(id=r.id, kind=r.kind, arrival_s=r.arrival_s, outcome=r.outcome, uid=d.get("uid"),
                                       reason_code=d.get("reason_code"), explanation=d.get("explanation"), attempts=r.attempts))
            stations = [dict(id=s.id, xy=_arr(s.xy, 1), capacity=s.capacity, charge_s=s.charge_s, slots=list(s.slots), queue=list(s.queue))
                        for s in sim.stations.values()]
            return dict(t=t, session=self.id, spec=self.spec, direction=self.direction, fleet_dataset=self.ds, finished=sim.finished(),
                        counts=dict(counts, active_missions=len(sim.active), completed_missions=mout.get("COMPLETED", 0), warnings=len(alerts)),
                        uavs=uavs, stations=stations, pending=pend, recent_decisions=recent_dec, alerts=alerts[:40],
                        totals=dict(requests_arrived=sim.next_req,
                                    requests_total=len(sim.requests), decided=len(done), outcomes=outcomes, missions=mout,
                                    completed_within_reserve=within, reserve_violations=viol, user_requests=self.user_requests),
                        events=list(self.recent)[-16:][::-1], trails={uid: [_arr(p, 1) for p in list(tr)[::4]] for uid, tr in self.trails.items()},
                        policy=dict(name=self.spec["policy"], label=LABEL.get(self.spec["policy"], self.spec["policy"]), method=self.policy_inner.method,
                                    status=self.svc.policy_status().get(self.spec["policy"], {}).get("status")),
                        version=VERSION, extent=self.extent)

    # ------------------------------------------------------------------ forecasting lab
    def _uav(self, uid):
        if uid not in self.sim.uavs:
            raise KeyError(uid)
        return self.sim.uavs[uid]

    def forecast_detail(self, uid, methods=LAB_METHODS, origin_k=None, history_s=60):
        with self.lock:
            u = self._uav(uid)
            rec = self.recs[u.flight_id]
            k_now = int(u.k)
            if k_now < 0:
                return dict(uid=uid, available=False, reason="recording not started (staggered launch)", t=self.sim.t)
            o = self.svc.last_valid(self.direction, u.flight_id, k_now) if origin_k is None else int(origin_k)
            if o < 0 or o > k_now or rec.store_row[o] < 0:
                return dict(uid=uid, available=False, reason="no complete causal 30-s window at or before the replay pointer", t=self.sim.t, k=k_now)
            row = int(rec.store_row[o])
            st = rec.store
            h0 = max(0, o - history_s + 1)
            hist_p = rec.power[h0:o + 1]
            hist_v = rec.speed[h0:o + 1]
            mat_end = min(k_now, o + 60, len(rec.power) - 1)
            truth_p = rec.power[o + 1:mat_end + 1]
            truth_v = rec.speed[o + 1:mat_end + 1]
            out_m = {}
            for m in methods:
                if m not in METHODS:
                    continue
                try:
                    p, v = trajectory(st, m, rows=[row])
                except KeyError:
                    continue
                p, v = p[0], v[0]
                ce, cd = np.cumsum(p) / 3600.0, np.cumsum(v)
                hv = {str(h): dict(power_w=_f(p[h - 1], 2), speed_mps=_f(v[h - 1], 3), energy_wh=_f(ce[h - 1], 4), distance_m=_f(cd[h - 1], 2))
                      for h in HORIZONS}
                err = {}
                n_mat = len(truth_p)
                for h in HORIZONS:
                    if h <= n_mat and np.isfinite(truth_p[:h]).all() and np.isfinite(truth_v[:h]).all():
                        err[str(h)] = dict(power_w=_f(abs(p[h - 1] - truth_p[h - 1]), 2), speed_mps=_f(abs(v[h - 1] - truth_v[h - 1]), 3),
                                           energy_wh=_f(abs(ce[h - 1] - truth_p[:h].sum() / 3600.0), 4),
                                           distance_m=_f(abs(cd[h - 1] - truth_v[:h].sum()), 2))
                out_m[m] = dict(label=LABEL.get(m, m), power_w=_arr(p, 2), speed_mps=_arr(v, 3), energy_wh=_arr(ce, 5), distance_m=_arr(cd, 2),
                                horizons=hv, matured_abs_error=err)
            tp = np.where(np.isfinite(truth_p), truth_p, np.nan)
            tv = np.where(np.isfinite(truth_v), truth_v, np.nan)
            intervals = None
            if "EXP19_lower_wh" in st:
                intervals = dict(method="Power_CS", label="Power-CS 90% energy interval (source-calibrated)", horizons_s=list(HORIZONS),
                                 lower_wh=_arr(st["EXP19_lower_wh"][row], 4), upper_wh=_arr(st["EXP19_upper_wh"][row], 4))
            flags = {fl: bool(st[fl][row]) for fl in ("flag_unsupported_regime", "flag_disagreement_power", "flag_disagreement_speed") if fl in st}
            regime = REGIMES[int(st["regime"][row])] if "regime" in st and 0 <= int(st["regime"][row]) < len(REGIMES) else None
            return dict(uid=uid, available=True, t=self.sim.t, flight_id=u.flight_id, fleet_dataset=self.ds, direction=self.direction,
                        model_source=SOURCE[self.direction], within_domain=SOURCE[self.direction] == self.ds,
                        origin_k=o, replay_k=k_now, forecast_age_s=k_now - o, latest_observation_k=k_now,
                        history=dict(start_k=h0, power_w=_arr(hist_p, 2), speed_mps=_arr(hist_v, 3)),
                        matured=dict(rows=len(tp), power_w=_arr(tp, 2), speed_mps=_arr(tv, 3),
                                     energy_wh=_arr(np.cumsum(np.nan_to_num(tp)) / 3600.0, 5) if len(tp) and np.isfinite(tp).all() else [],
                                     distance_m=_arr(np.cumsum(np.nan_to_num(tv)), 2) if len(tv) and np.isfinite(tv).all() else []),
                        methods=out_m, intervals=intervals, flags=flags, regime=regime, horizons_s=list(HORIZONS), validated_horizon_s=60,
                        application_method=self.policy_inner.method,
                        applicability=dict(model_direction=self.direction, trained_on=SOURCE[self.direction], target_dataset=TARGET[self.direction],
                                           this_fleet=self.ds, cohort="held-out test recordings of the fleet dataset (exposed in earlier stages)"),
                        source="recorded replay (" + self.ds + " test split); forecasts from the causal forecast store")

    def live_check(self, uid, origin_k=None):
        """Re-run every frozen model on the recorded 30-s window at the origin and compare with the stored forecast."""
        with self.lock:
            u = self._uav(uid)
            o = self.svc.last_valid(self.direction, u.flight_id, int(u.k)) if origin_k is None else int(origin_k)
            rec = self.recs[u.flight_id]
            if o < 0 or rec.store_row[o] < 0:
                return dict(uid=uid, available=False)
            row = int(rec.store_row[o])
            fr = self.svc.frames[u.flight_id]
        fc = self.svc.forecasters(self.direction)
        x5 = fr[list(CHANNELS)].to_numpy(np.float32)[o - 29:o + 1][None]
        x3 = fr[list(COMMON3)].to_numpy(np.float32)[o - 29:o + 1][None]
        t0 = time.perf_counter()
        out = fc.predict(x5, x3)
        ms = 1000 * (time.perf_counter() - t0)
        diffs = {}
        for k in FORECAST_KEYS:
            if k in out and k in rec.store:
                diffs[k] = float(np.max(np.abs(np.asarray(out[k][0], float) - np.asarray(rec.store[k][row], float))))
        return dict(uid=uid, available=True, origin_k=o, inference_ms=_f(ms, 2), max_abs_difference=_f(max(diffs.values()), 8) if diffs else None,
                    per_output=diffs, tolerance=1e-3, matches=bool(diffs and max(diffs.values()) <= 1e-3),
                    note="all frozen models of the direction re-run on the recorded 30-s window ending at the origin (CPU)")

    # ------------------------------------------------------------------ energy & range
    def budget(self, uid, allowance_wh=None, methods=("MovingAverage", "Power_CS", "Independent_EM", "CEM_Net", "ACEM_Net", "Reliability_Selected")):
        with self.lock:
            u = self._uav(uid)
            rec = self.recs[u.flight_id]
            if u.k < 0:
                return dict(uid=uid, available=False, reason="recording not started")
            o = self.svc.last_valid(self.direction, u.flight_id, int(u.k))
            if o < 0:
                return dict(uid=uid, available=False, reason="no complete causal window")
            row = int(rec.store_row[o])
            st = rec.store
            rem = u.remaining
            default_a = None if rem is None else max(rem - u.reserve, 0.0)
            a = float(allowance_wh) if allowance_wh is not None else default_a
            res = dict(uid=uid, available=True, t=self.sim.t, origin_k=o, forecast_age_s=int(u.k - o), remaining_wh=_f(rem, 3), reserve_wh=_f(u.reserve, 3),
                       allowance_wh=_f(u.allowance, 3), budget_wh=_f(a, 4), default_budget_wh=_f(default_a, 4), validated_horizon_s=60, methods={})
            if a is None or a <= 0:
                res.update(available=False, reason="no simulated energy above the reserve" if a is not None else "ledger undefined (telemetry gap)")
                return res
            for m in methods:
                p, v = trajectory(st, m, rows=[row])
                lb = local_budget_distance(p[0], v[0], a)
                res["methods"][m] = dict(label=LABEL.get(m, m), tau_s=_f(lb["tau_s"], 2), crossed=bool(lb["crossed"]), truncated=bool(lb["truncated"]),
                                         distance_m=_f(lb["distance_m"], 1), mean_power_w=_f(p[0].mean(), 2), mean_speed_mps=_f(v[0].mean(), 3),
                                         power_w=_arr(p[0], 2), speed_mps=_arr(v[0], 3), cum_energy_wh=_arr(lb["cum_energy_wh"], 5),
                                         cum_distance_m=_arr(lb["cum_distance_m"], 2),
                                         extrapolated_tau_s=None if lb["crossed"] else _f(a / max(p[0].mean(), 1e-9) * 3600.0, 1))
            if "EXP19_upper_wh" in st:
                lo, up = np.asarray(st["EXP19_lower_wh"][row], float), np.asarray(st["EXP19_upper_wh"][row], float)
                h = np.r_[0.0, np.asarray(HORIZONS, float)]

                def cross(curve):
                    c = np.r_[0.0, curve]
                    if c[-1] < a:
                        return None
                    i = int(np.argmax(c >= a))
                    return float(h[i - 1] + (a - c[i - 1]) / (c[i] - c[i - 1]) * (h[i] - h[i - 1])) if c[i] > c[i - 1] else float(h[i])
                res["interval"] = dict(label="Power-CS 90% energy interval (source-calibrated; energy only)", horizons_s=list(HORIZONS),
                                       lower_wh=_arr(lo, 4), upper_wh=_arr(up, 4), tau_earliest_s=_f(cross(up), 2), tau_latest_s=_f(cross(lo), 2))
            res["empirical_error"] = budget_error_reference()
            return res

    # ------------------------------------------------------------------ mission intelligence
    def plan(self, spec, commit=False):
        """Candidate table and decision for a user-defined synthetic mission at the current second (read-only unless commit)."""
        with self.lock:
            sim = self.sim
            wp = [[float(x), float(y)] for x, y in spec["waypoints"]]
            if not wp:
                raise ValueError("at least one waypoint")
            service = float(spec.get("service_s", 30))
            if not (0 <= service <= 900):
                raise ValueError("service duration must be within 0-900 s")
            reserve_fraction = float(spec.get("reserve_fraction", self.cfg["reserve_fraction"]))
            if not (0.0 <= reserve_fraction <= 0.5):
                raise ValueError("reserve fraction must be within 0-0.5")
            route = spec.get("route", "recorded")
            self.user_requests += 1 if commit else 0
            rid = f"U-{self.user_requests:03d}" if commit else "U-PREVIEW"
            r = Request(id=rid, kind=spec.get("kind", "infrastructure_inspection"), route_class="user", arrival_s=sim.t, priority=int(spec.get("priority", 2)),
                        waypoints=wp, service_s=int(round(service)), max_wait_s=int(spec.get("max_wait_s", 60)))
            fv = _DeclaredSpeed(sim.fv, self.v_ref) if route == "declared" else sim.fv
            view = _SimView(sim, fv)
            all_u = [sim.uavs[uid] for uid in sim.order]
            cands = [_UAVView(u, reserve_fraction * u.allowance) for u in all_u if u.state == "AVAILABLE" and u.terminal is None]
            pol = self.svc.make_policy(self.spec["policy"], self.direction)
            dec = pol.decide(view, r, cands)
            table = []
            risk_rows = {a["uid"]: a for a in dec.get("candidates", [])} if isinstance(pol, RiskAwarePolicy) else {}
            md = mission_dict(view, r)
            for u in all_u:
                row = dict(uid=u.uid, flight_id=u.flight_id, state=u.state, terminal=u.terminal, remaining_wh=_f(u.remaining, 3),
                           reserve_wh=_f(reserve_fraction * u.allowance, 3), method=pol.method, method_label=LABEL.get(pol.method, pol.method))
                fc = self._forecast_state(u)
                row["forecast"] = fc
                if not (u.state == "AVAILABLE" and u.terminal is None):
                    row.update(available=False, outcome="UNAVAILABLE", reason=f"state {u.state}" + (f" ({u.terminal})" if u.terminal else ""))
                    table.append(row)
                    continue
                uv = _UAVView(u, reserve_fraction * u.allowance)
                row["available"] = True
                if isinstance(pol, RiskAwarePolicy):
                    a = risk_rows.get(u.uid, {})
                    row.update(station_id=a.get("station_id"), e_outbound_wh=_f(a.get("e_outbound_wh"), 3), e_service_wh=_f(a.get("e_service_wh"), 3),
                               e_return_wh=_f(a.get("e_return_wh"), 3), point_energy_wh=_f(a.get("point_energy_wh"), 3), risk_factor=_f(a.get("risk_factor"), 3),
                               required_wh=_f(a.get("required_wh"), 3), margin_wh=_f(a.get("margin_wh"), 3), total_s=_f(a.get("total_duration_s"), 1),
                               response_s=_f(a.get("response_s"), 1), extrapolated=a.get("extrapolated"), local_budget_distance_m=_f(a.get("local_budget_distance_m"), 1),
                               code=a.get("code"), power_w=_f(a.get("power_w"), 2), speed_mps=_f(a.get("speed_mps"), 3))
                else:
                    f = fv.means(uv, pol.method)
                    if f is None:
                        row.update(code="NO_FORECAST")
                    else:
                        agent = dict(id=u.uid, flight_id=u.flight_id, xy_m=[float(u.xy[0]), float(u.xy[1])], remaining_wh=u.remaining,
                                     reserve_wh=uv.reserve, speed_mps=f[1], power_w=f[0], available=True, busy_until_s=0, uav_type="virtual")
                        routes = [route_assessment(agent, md, s.as_engine()) for s in sim.stations.values()]
                        routes = [x for x in routes if x["status"] != "UNAVAILABLE"]
                        feas = [x for x in routes if x["status"] == "FEASIBLE"]
                        ch = min(feas or routes, key=lambda x: (x["total_duration_s"], x["required_energy_wh"], x["station_id"])) if routes else None
                        if ch is None:
                            row.update(code="NO_ROUTE")
                        else:
                            row.update(station_id=ch["station_id"], e_outbound_wh=_f(ch["travel_energy_wh"], 3), e_service_wh=_f(ch["mission_energy_wh"], 3),
                                       e_return_wh=_f(ch["return_energy_wh"], 3), point_energy_wh=_f(ch["required_energy_wh"], 3), risk_factor=1.0,
                                       required_wh=_f(ch["required_with_reserve_wh"], 3), margin_wh=_f(ch["margin_wh"], 3), total_s=_f(ch["total_duration_s"], 1),
                                       response_s=_f(ch["response_s"], 1), extrapolated=bool(ch["extrapolated"]), power_w=_f(f[0], 2), speed_mps=_f(f[1], 3),
                                       code="FEASIBLE" if ch["status"] == "FEASIBLE" else ("INSUFFICIENT_ENERGY" if ch["status"] == "INSUFFICIENT_BUDGET" else ch["status"]))
                            traj = fv.at(uv, pol.method)
                            al = (u.remaining or 0) - uv.reserve
                            if traj is not None and al > 0 and not ch["extrapolated"]:
                                lb = local_budget_distance(traj[0], traj[1], al)
                                row["local_budget_distance_m"] = _f(lb["distance_m"], 1)
                row["outcome"] = "RECOMMENDED" if dec["outcome"] == "ASSIGN" and dec.get("uid") == u.uid else row.get("code")
                row["reason"] = reason_text(row)
                table.append(row)
            result = dict(t=sim.t, request=dict(id=rid, name=spec.get("name") or rid, kind=r.kind, priority=r.priority, waypoints=wp, service_s=r.service_s,
                                                 reserve_fraction=reserve_fraction, route=route, max_wait_s=r.max_wait_s),
                          policy=dict(name=self.spec["policy"], label=LABEL.get(self.spec["policy"]), method=pol.method,
                                      kappa=getattr(pol, "kappa", None), status=self.svc.policy_status()[self.spec["policy"]]["status"]),
                          decision=dict(outcome=dec["outcome"], uid=dec.get("uid"), station_id=dec.get("station_id"), reason_code=dec.get("reason_code"),
                                        explanation=dec.get("explanation") or EXPLAIN.get(dec["outcome"], dec["outcome"]),
                                        decision_ms=_f(dec.get("decision_ms"), 3)),
                          candidates=table, available_candidates=len(cands),
                          note="advisory decision support on a synthetic mission; not a guarantee of safe completion")
            if commit:
                sim.pending.append(r)
                result["committed"] = True
            return result

    # ------------------------------------------------------------------ charging & return-to-home
    def charging(self):
        with self.lock:
            sim = self.sim
            fr = self.frame()
            rows = []
            for u in (sim.uavs[x] for x in sim.order):
                if u.terminal is not None:
                    continue
                st = nearest_station(sim, u.xy)
                d = float(np.hypot(st.xy[0] - u.xy[0], st.xy[1] - u.xy[1]))
                f = sim.fv.means(u, self.policy_inner.method) if 0 <= u.k < u.L else None
                k = float(self.policy_inner.kappa.get("validated", 1.0)) if isinstance(self.policy_inner, RiskAwarePolicy) else 1.0
                ret = None if f is None else (0.0 if d <= 1e-9 else k * f[0] * d / max(f[1], 0.1) / 3600.0)
                rem = u.remaining
                rows.append(dict(uid=u.uid, state=u.state, remaining_wh=_f(rem, 3), reserve_wh=_f(u.reserve, 3), nearest_station=st.id,
                                 distance_m=_f(d, 1), predicted_return_wh=_f(ret, 3),
                                 margin_after_return_wh=_f(None if rem is None or ret is None else rem - ret - u.reserve, 3),
                                 needs_recharge=bool(u.state == "AVAILABLE" and rem is not None and self.policy_inner.needs_recharge(sim, u))))
            adv = [dict(t=a["t"], uid=a["uid"], kind=a["kind"], station_id=a["station_id"], remaining_wh=_f(a["remaining_wh"], 3),
                        predicted_return_wh=_f(a["predicted_return_wh"], 3), reserve_wh=_f(a["reserve_wh"], 3), distance_m=_f(a["distance_m"], 1))
                   for a in sim.advisories[-30:][::-1]]
            inter = [dict(request=m.request.id, uid=m.uid, outcome=m.outcome, assigned_s=m.assigned_s, ended_s=m.completion_s,
                          remaining_at_end_wh=_f(m.remaining_at_end_wh, 3), abort=None if not m.abort else {a: (_f(b, 3) if isinstance(b, float) else b) for a, b in m.abort.items()})
                     for m in sim.missions if m.outcome in ("INTERRUPTED", "ABORTED_REASSIGNED", "CENSORED_RECORDING_END", "CENSORED_TELEMETRY_GAP")][-30:][::-1]
            sessions = sum(1 for e in self.recent if e["kind"] == "charge_start")
            return dict(t=sim.t, stations=fr["stations"], uavs=rows, advisories=adv, interrupted_or_reassigned=inter,
                        charging=[dict(uid=x["uid"], **x["charging"]) for x in fr["uavs"] if x["charging"]],
                        counts=dict(charge_sessions=sum(1 for e in sim.events if e[1] == "charge_start"), queued=sum(len(s.queue) for s in sim.stations.values()),
                                    advisories=len(sim.advisories), recent_charge_starts=sessions),
                        assumptions=dict(queue="FIFO per station; capacity = ceil(fleet size / 6) slots",
                                         duration="charge_s x (1 - remaining / allowance), station charge_s from the frozen mission protocol",
                                         restore="the UAV leaves with exactly the declared allowance (never more)",
                                         rewarm_s=self.cfg["rewarm_s"], recharge_rule="idle UAV sent to the nearest station when remaining - return energy - reserve < "
                                         "energy of 60 s at the issued mean power" + (" (x kappa)" if isinstance(self.policy_inner, RiskAwarePolicy) else ""),
                                         reassignment=self.spec["reassignment"]))


def reason_text(row):
    code = row.get("code")
    if row.get("outcome") == "RECOMMENDED":
        m = row.get("margin_wh")
        return (f"lowest ranking score among feasible UAVs; margin {'n/a' if m is None else f'{m:.2f}'} Wh after reserve"
                + (" (plan extends beyond the validated 60-s horizon)" if row.get("extrapolated") else ""))
    return {"FEASIBLE": "feasible, ranked lower (longer response or smaller margin)",
            "INSUFFICIENT_ENERGY": "required energy plus reserve exceeds the remaining simulated allowance",
            "LOCAL_BUDGET_CRITICAL": "local energy-budget distance shorter than the route path length",
            "NO_FORECAST": "no complete 30-s telemetry window at the replay pointer",
            "RELIABILITY_FLAG": "forecast reliability flags raised (abstaining variant)",
            "MOTION_FORECAST_TOO_LOW": "forecast ground speed below 0.1 m/s: travel time cannot be planned",
            "EXTRAPOLATION_REQUIRED": "plan exceeds the validated 60-s horizon (validated-only variant)",
            "DEADLINE_INFEASIBLE": "deadline cannot be met", "NO_ROUTE": "no station route"}.get(code, str(code))


_BUDGET_REF = None


def budget_error_reference():
    """Stored source-calibration threshold-distance errors (EXP79) shown as the empirical uncertainty reference."""
    global _BUDGET_REF
    if _BUDGET_REF is None:
        import pandas as pd
        p = RESULTS / "EXP79_reliability_aware_selection/summary_by_role.csv"
        out = []
        if p.exists():
            t = pd.read_csv(p)
            t = t[t.role == "source_calibration"] if "role" in t else t
            names = {"A": "MovingAverage", "B": "ACEM_Net", "C": "Reliability_Selected", "D": "Conservative_Envelope"}
            t = t[t.method.isin(list(names))].assign(method=lambda x: x.method.map(names))
            keep = ["direction", "method", "flights", "thr_mae_m", "thr_optimistic_m", "d60_mae_m", "e60_mae_wh"]
            out = json.loads(t[keep].to_json(orient="records"))
        _BUDGET_REF = dict(source="source-calibration flights of the reliability-selection study (threshold-distance error, m)", rows=out)
    return _BUDGET_REF
