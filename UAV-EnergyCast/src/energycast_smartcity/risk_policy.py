"""Reliability-Aware Energy-Constrained UAV Mission Management (directive section 9; EXP81).

A descriptive name for the evaluated advisory module; it does not claim algorithmic novelty.

Per candidate UAV (screening, section 9.2), with a machine-readable reason code:
  NO_FORECAST                 no causal forecast at the UAV's pointer (incomplete window)        -> INSUFFICIENT_TELEMETRY
  RELIABILITY_FLAG            frozen EXP63 flags raised and the variant abstains on flags        -> ABSTAIN
  MOTION_FORECAST_TOO_LOW     planning speed < 0.1 m/s: travel time cannot be planned            -> NO_FEASIBLE_CANDIDATE
  EXTRAPOLATION_REQUIRED      planned duration > 60 s and the variant is validated-horizon only  -> EXTRAPOLATION_REQUIRED
  INSUFFICIENT_ENERGY         remaining - E_required < 0                                        -> NO_FEASIBLE_CANDIDATE / DEFER
  LOCAL_BUDGET_CRITICAL       (planned <= 60 s) the local energy-budget threshold distance with allowance
                              A = remaining - reserve is reached before the route path length     -> NO_FEASIBLE_CANDIDATE / DEFER
  FEASIBLE                    candidate kept for ranking
Energy (section 9.1): E_required = kappa x (E_outbound + E_service + E_return) + E_reserve, with mean issued power and
ground speed; kappa is the development-calibrated risk factor (one-sided q-quantile of true/planned mission energy
on source-validation mission probes; separate for plans <= 60 s and > 60 s); the reserve enters once. In the
"upper90" variant the frozen EXP19 90 % energy upper bound replaces kappa x point energy (<= 60 s; beyond 60 s its
60-s mean upper power is extrapolated). Margin = remaining - E_required.
Ranking (section 9.3, fixed before evaluation): score = (response + 0.1 x total duration) / T_norm - 0.25 x
min(margin / E_required, 1), T_norm = development median planned total duration; lowest score wins.
Outcomes (section 9.4): ASSIGN, DEFER (no feasible candidate now but a committed UAV is planned to be back before the
request expires), NO_FEASIBLE_CANDIDATE, ABSTAIN, INSUFFICIENT_TELEMETRY, EXTRAPOLATION_REQUIRED, NO_AVAILABLE_UAV;
RECHARGE / RETURN_TO_HOME are fleet advisories (needs_recharge). Advisory only; no physical safety claim.
"""
from __future__ import annotations

import time

import numpy as np

from energycast_smartcity.local_budget import local_budget_distance
from energycast_smartcity.policies import nearest_station

EXPLAIN = {
    "ASSIGN": "UAV {uid} via {station}: risk-adjusted margin {margin:.2f} Wh after reserve",
    "DEFER": "no UAV is feasible now; a committed UAV is planned to return before the request expires",
    "NO_FEASIBLE_CANDIDATE": "no available UAV has a non-negative risk-adjusted energy margin",
    "ABSTAIN": "forecast reliability flags were raised for every otherwise usable UAV",
    "INSUFFICIENT_TELEMETRY": "no available UAV has a complete 30-s telemetry window",
    "EXTRAPOLATION_REQUIRED": "every plan exceeds the validated 60-s horizon and this variant does not extrapolate",
    "NO_AVAILABLE_UAV": "no UAV is available",
}


class RiskAwarePolicy:
    kind = "risk_aware"

    def __init__(self, name, method, kappa, t_norm, variant="point", abstain_on_flags=False, validated_only=False, min_useful_s=60.0,
                 exp19_horizons=(1, 5, 10, 30, 60)):
        self.name, self.method, self.kappa, self.t_norm = name, method, dict(kappa), float(t_norm)
        self.variant, self.abstain_on_flags, self.validated_only = variant, bool(abstain_on_flags), bool(validated_only)
        self.min_useful_s = float(min_useful_s)
        self.h = np.asarray(exp19_horizons, float)
        self.candidate_log = []

    # ------------------------------------------------------------------ energy model
    def _upper_energy(self, sim, u, duration_s):
        up = sim.fv.field(u, "EXP19_upper_wh")
        if up is None:
            return None
        up = np.asarray(up, float)
        if duration_s <= 60:
            return float(np.interp(duration_s, np.r_[0.0, self.h], np.r_[0.0, up]))
        return float(up[-1] * duration_s / 60.0)

    def assess(self, sim, u, r, station):
        f = sim.fv.means(u, self.method)
        if f is None:
            return dict(uid=u.uid, code="NO_FORECAST")
        p, v = f
        if self.abstain_on_flags:
            flags = [sim.fv.field(u, k) for k in ("flag_unsupported_regime", "flag_disagreement_power", "flag_disagreement_speed")]
            if any(bool(x) for x in flags if x is not None):
                return dict(uid=u.uid, code="RELIABILITY_FLAG")
        if v < 0.1 or p < 1:
            return dict(uid=u.uid, code="MOTION_FORECAST_TOO_LOW", power_w=p, speed_mps=v)
        wp = np.asarray(r.waypoints, float)
        go = float(np.hypot(*(wp[0] - np.asarray(u.xy)))) + float(np.linalg.norm(np.diff(wp, axis=0), axis=1).sum())
        back = float(np.hypot(*(np.asarray(station.xy) - wp[-1])))
        t_out, t_back, t_srv = go / v, back / v, float(r.service_s)
        total = t_out + t_srv + t_back
        e_out, e_srv, e_back = p * t_out / 3600.0, p * t_srv / 3600.0, p * t_back / 3600.0
        point = e_out + e_srv + e_back
        validated = total <= 60.0
        if self.validated_only and not validated:
            return dict(uid=u.uid, code="EXTRAPOLATION_REQUIRED", total_s=total)
        if self.variant == "upper90":
            e_risk = self._upper_energy(sim, u, total)
            if e_risk is None:
                return dict(uid=u.uid, code="NO_FORECAST")
            k = e_risk / point if point > 0 else 1.0
        else:
            k = float(self.kappa["validated" if validated else "extrapolated"])
            e_risk = k * point
        required = e_risk + u.reserve
        margin = u.remaining - required
        out = dict(uid=u.uid, station_id=station.id, power_w=p, speed_mps=v, go_m=go, back_m=back, response_s=t_out, total_duration_s=total,
                   e_outbound_wh=e_out, e_service_wh=e_srv, e_return_wh=e_back, point_energy_wh=point, risk_factor=k, risk_energy_wh=e_risk,
                   reserve_wh=u.reserve, required_wh=required, margin_wh=margin, extrapolated=not validated)
        if margin < 0:
            out["code"] = "INSUFFICIENT_ENERGY"
            return out
        if validated:
            traj = sim.fv.at(u, self.method)
            allowance = u.remaining - u.reserve
            if traj is not None and allowance > 0:
                lb = local_budget_distance(traj[0] * k, traj[1], allowance)
                out["local_budget_distance_m"] = float(lb["distance_m"])
                out["local_budget_crossed"] = bool(lb["crossed"])
                if lb["crossed"] and lb["distance_m"] < go + back:
                    out["code"] = "LOCAL_BUDGET_CRITICAL"
                    return out
        out["code"] = "FEASIBLE"
        out["score"] = (t_out + 0.1 * total) / self.t_norm - 0.25 * min(margin / required, 1.0)
        return out

    # ------------------------------------------------------------------ decisions
    def decide(self, sim, r, cands):
        t0 = time.perf_counter()
        rows = []
        for u in cands:
            best = None
            for st in sim.stations.values():
                a = self.assess(sim, u, r, st)
                if best is None or (a["code"] == "FEASIBLE" and (best["code"] != "FEASIBLE" or a["score"] < best["score"])):
                    best = a
                if a["code"] in ("NO_FORECAST", "RELIABILITY_FLAG", "MOTION_FORECAST_TOO_LOW"):
                    break                      # station-independent screening result
            rows.append(best)
        feas = [a for a in rows if a["code"] == "FEASIBLE"]
        ms = 1000 * (time.perf_counter() - t0)
        codes = sorted({a["code"] for a in rows})
        self.candidate_log.append(dict(t=sim.t, request=r.id, codes={c: sum(a["code"] == c for a in rows) for c in codes}))
        if feas:
            ch = min(feas, key=lambda a: (a["score"], a["uid"]))
            planned = dict(response_s=ch["response_s"], total_duration_s=ch["total_duration_s"], required_energy_wh=ch["point_energy_wh"],
                           margin_wh=ch["margin_wh"], risk_margin_wh=ch["margin_wh"], risk_factor=ch["risk_factor"], extrapolated=ch["extrapolated"],
                           status="FEASIBLE", reason_code="FEASIBLE_RISK_MARGIN", e_outbound_wh=ch["e_outbound_wh"],
                           e_service_wh=ch["e_service_wh"], e_return_wh=ch["e_return_wh"], local_budget_distance_m=ch.get("local_budget_distance_m"))
            return dict(outcome="ASSIGN", uid=ch["uid"], station_id=ch["station_id"], planned=planned, decision_ms=ms,
                        reason_code="FEASIBLE_RISK_MARGIN" + ("_EXTRAPOLATED" if ch["extrapolated"] else ""),
                        explanation=EXPLAIN["ASSIGN"].format(uid=ch["uid"], station=ch["station_id"], margin=ch["margin_wh"]), candidates=rows)
        outcome = self._no_assignment(sim, r, rows)
        return dict(outcome=outcome, reason_code=outcome if not rows else "+".join(codes), explanation=EXPLAIN[outcome], decision_ms=ms,
                    candidates=rows)

    def _no_assignment(self, sim, r, rows):
        codes = {a["code"] for a in rows}
        if rows and codes <= {"NO_FORECAST"}:
            return "INSUFFICIENT_TELEMETRY"
        if rows and codes <= {"NO_FORECAST", "EXTRAPOLATION_REQUIRED"} and "EXTRAPOLATION_REQUIRED" in codes:
            return "EXTRAPOLATION_REQUIRED"
        if rows and codes <= {"NO_FORECAST", "RELIABILITY_FLAG", "EXTRAPOLATION_REQUIRED"} and "RELIABILITY_FLAG" in codes:
            return "ABSTAIN"
        # DEFER: a committed UAV's planned return (issued plan, not the realised replay) falls before the request expires
        expires = r.arrival_s + r.max_wait_s
        for m in sim.active.values():
            plan_end = m.assigned_s + (m.planned or {}).get("total_duration_s", np.inf)
            if plan_end <= expires:
                return "DEFER"
        if not rows:
            waiting = any(u.terminal is None and u.state in ("TELEMETRY_UNAVAILABLE", "INSUFFICIENT_HISTORY") for u in sim.uavs.values())
            return "INSUFFICIENT_TELEMETRY" if waiting else "NO_AVAILABLE_UAV"
        return "NO_FEASIBLE_CANDIDATE"

    def needs_recharge(self, sim, u, at_station=False):
        if u.remaining is None:
            return None
        f = sim.fv.means(u, self.method)
        if f is None:
            return None
        st = nearest_station(sim, u.xy)
        d = float(np.hypot(st.xy[0] - u.xy[0], st.xy[1] - u.xy[1]))
        p, v = f
        k = float(self.kappa.get("validated", 1.0)) if self.variant != "upper90" else 1.0
        ret = 0.0 if d <= 1e-9 else k * p * d / max(v, 0.1) / 3600.0
        need = k * p * self.min_useful_s / 3600.0
        if u.remaining - ret - u.reserve < need:
            return dict(kind="RECHARGE", station_id=st.id, predicted_return_wh=ret, threshold_wh=need)
        return None


class MonitorAbort:
    """Controlled interruption policy (directive 5.3): while EN_ROUTE (before service starts), every monitor interval,
    the issuing policy re-plans the rest of the mission with the forecast at the current pointer; if the risk-adjusted
    margin of (remaining outbound + service + return) is negative, the mission is aborted, the UAV returns to the
    nearest station and the request is re-queued once (priority + 1). Never used on EXECUTING or RETURNING UAVs."""

    def __init__(self, method, kappa=None):
        self.method, self.kappa = method, dict(kappa or {"validated": 1.0, "extrapolated": 1.0})

    def check(self, sim, u, m):
        if m.request.requeued_from is not None or m.leg != "go":
            return None
        f = sim.fv.means(u, self.method)
        if f is None or f[1] < 0.1:
            return None
        p, v = f
        wp = np.asarray(m.request.waypoints, float)
        rest = max(m.go_len - m.progress, 0.0)
        st = sim.stations[m.station_id]
        back = float(np.hypot(*(np.asarray(st.xy) - wp[-1])))
        total = rest / v + m.request.service_s + back / v
        k = self.kappa["validated" if total <= 60 else "extrapolated"]
        need = k * p * total / 3600.0 + u.reserve
        margin = u.remaining - need
        if margin >= 0:
            return None
        home = nearest_station(sim, u.xy)
        return dict(station_id=home.id, reason="ENERGY_MARGIN", margin_wh=margin)
