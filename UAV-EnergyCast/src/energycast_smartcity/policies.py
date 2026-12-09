"""Allocation policies for the corrected simulator that reuse the historical decision logic.

StandardPolicy wraps the V4/V5 engine energycast.mission_intelligence.rank_candidates unchanged: a candidate is
feasible if remaining - (mean power x planned duration) - reserve >= 0 (reserve deducted once) and the deadline
holds; feasible candidates are ranked by response time + 0.1 x total duration. Controls (Random, Nearest,
HighestBattery) skip the feasibility gate, as in EXP58. Inputs are one forecast source: the 60-s mean power and
60-s mean ground speed issued at the UAV's current replay pointer (as in EXP58/EXP66).

The same recharge rule serves every policy with that policy's own power input: an idle UAV is sent to the nearest
station to charge when its remaining allowance above the reserve is less than the energy of min_useful_s seconds
at the issued mean power (declared operational constant).
"""
from __future__ import annotations

import math
import time

import numpy as np

from energycast.mission_intelligence import rank_candidates

CONTROLS = ("Random", "Nearest", "HighestBattery")
# historical policy label -> forecast method (energycast_smartcity.forecasters.METHODS)
HISTORICAL = {"Random": "Persistence", "Nearest": "Persistence", "HighestBattery": "Persistence",
              "CurrentPower_ConstantSpeed": "Persistence", "MovingAverage": "MovingAverage", "Power_CS": "Power_CS",
              "Independent_TCNs": "Independent_TCNs", "Independent_EM": "Independent_EM", "CEM_Net": "CEM_Net",
              "ACEM_Net": "ACEM_Net", "Residual_TCN": "Residual_TCN"}


def mission_dict(sim, r):
    return dict(id=r.id, kind=r.kind, arrival_s=sim.t, priority=r.priority, waypoints_xy_m=[list(map(float, w)) for w in r.waypoints],
                service_s=float(r.service_s), hover_s=0.0, deadline_s=float("inf") if r.deadline_s is None else float(r.deadline_s),
                return_station_id=None, eligible_type="virtual")


def nearest_station(sim, xy):
    return min(sim.stations.values(), key=lambda s: (float(np.hypot(s.xy[0] - xy[0], s.xy[1] - xy[1])), s.id))


def unassigned_outcome(sim, cands):
    if cands:
        return "NO_FEASIBLE_CANDIDATE"
    waiting = any(u.terminal is None and u.state in ("TELEMETRY_UNAVAILABLE", "INSUFFICIENT_HISTORY") for u in sim.uavs.values())
    return "INSUFFICIENT_TELEMETRY" if waiting else "NO_AVAILABLE_UAV"


class StandardPolicy:
    kind = "standard"

    def __init__(self, name, method=None, seed=0, min_useful_s=60.0):
        self.name = name
        self.method = method or HISTORICAL[name]
        self.engine_policy = name        # the engine skips its feasibility gate only for the three control names
        self.seed = int(seed)
        self.min_useful_s = float(min_useful_s)

    def inputs(self, sim, u):
        return sim.fv.means(u, self.method)

    def decide(self, sim, r, cands):
        t0 = time.perf_counter()
        agents, missing = [], 0
        for u in cands:
            f = self.inputs(sim, u)
            if f is None:
                missing += 1
                continue
            agents.append(dict(id=u.uid, flight_id=u.flight_id, xy_m=[float(u.xy[0]), float(u.xy[1])], remaining_wh=u.remaining,
                               reserve_wh=u.reserve, speed_mps=f[1], power_w=f[0], available=True, busy_until_s=0, uav_type="virtual"))
        if not agents:
            out = unassigned_outcome(sim, cands) if not missing else "INSUFFICIENT_TELEMETRY"
            return dict(outcome=out, reason_code=out, decision_ms=1000 * (time.perf_counter() - t0))
        seed = self.seed + sum(ord(c) for c in r.id) + r.attempts
        rank = rank_candidates(agents, mission_dict(sim, r), [s.as_engine() for s in sim.stations.values()], self.engine_policy, seed, sim.t)
        ch = rank["recommendation"]
        ms = 1000 * (time.perf_counter() - t0)
        if ch is None:
            return dict(outcome="NO_FEASIBLE_CANDIDATE", reason_code="ENGINE_NO_FEASIBLE_ROUTE", decision_ms=ms,
                        explanation="no available UAV had a feasible route under its issued forecast")
        planned = dict(response_s=ch["response_s"], total_duration_s=ch["total_duration_s"], required_energy_wh=ch["required_energy_wh"],
                       margin_wh=ch["margin_wh"], extrapolated=bool(ch["extrapolated"]), planning_speed_mps=ch["ground_speed_mps"],
                       status=ch["status"])
        return dict(outcome="ASSIGN", uid=ch["agent_id"], station_id=ch["station_id"], planned=planned, decision_ms=ms,
                    reason_code="FEASIBLE_FASTEST" if ch["status"] == "FEASIBLE" else "CONTROL_" + ch["status"],
                    explanation=ch["reason"])

    def needs_recharge(self, sim, u, at_station=False):
        if u.remaining is None:
            return None
        f = self.inputs(sim, u)
        if f is None:
            return None
        st = nearest_station(sim, u.xy)
        d = float(np.hypot(st.xy[0] - u.xy[0], st.xy[1] - u.xy[1]))
        p, v = f
        ret = 0.0 if d <= 1e-9 else (p * d / max(v, 0.1) / 3600.0)
        need = p * self.min_useful_s / 3600.0
        if u.remaining - ret - u.reserve < need:
            return dict(kind="RECHARGE", station_id=st.id, predicted_return_wh=ret, threshold_wh=need)
        return None


def ceil_capacity(n_uavs, per):
    return max(1, int(math.ceil(n_uavs / per)))
