"""Episode construction and per-episode records for the corrected simulator (EXP77, EXP78, EXP82, EXP83)."""
from __future__ import annotations

import numpy as np

from energycast_smartcity.fleet import ForecastView, load_flight
from energycast_smartcity.simulator import FleetSimulator, Request, Station, UAV

DEFAULT_STATIONS = (("S-CENTRAL", (570.0, 600.0), 2, 120.0), ("S-EAST", (1250.0, 950.0), 1, 180.0), ("S-NORTH", (450.0, 1100.0), 1, 150.0))


def stations_from(spec, capacity=None):
    return [Station(i, tuple(map(float, xy)), int(capacity if capacity is not None else c), float(ch)) for i, xy, c, ch in spec]


def build_sim(direction, flights, frames, positions, requests, policy, cfg, stations, reassign_policy=None, records=None, launch=None):
    records = records if records is not None else {}
    launch = launch or {}
    uavs = []
    for j, f in enumerate(flights):
        if f not in records:
            records[f] = load_flight(direction, f, frames[f])
        rec = records[f]
        uavs.append(UAV(f"V-{j + 1:02}", f, rec.power, rec.speed, rec.valid_origin, rec.store_row, positions[f], cfg, launch.get(f, 0)))
    view = ForecastView({f: records[f] for f in flights})
    return FleetSimulator(uavs, stations, [Request(**r.__dict__) if isinstance(r, Request) else Request(**r) for r in requests],
                          policy, cfg, view, reassign_policy)


def request_rows(sim, meta):
    out = []
    by_id = {}
    for m in sim.missions:
        by_id.setdefault(m.request.id, []).append(m)
    for r in sorted(sim.done_requests, key=lambda x: (x.arrival_s, x.id)):
        first = r.decisions[0] if r.decisions else {}
        ms = by_id.get(r.id, [])
        m = ms[-1] if ms else None
        out.append(dict(meta, request_id=r.id, requeued_from=r.requeued_from, mission_type=r.kind, route_class=r.route_class, arrival_s=r.arrival_s,
                        priority=r.priority, attempts=r.attempts, final_outcome=r.outcome, deferred=r.attempts > 1,
                        first_outcome=first.get("outcome"), first_reason=first.get("reason"), available_at_first=first.get("n_available", 0),
                        telemetry_waiting_at_first=first.get("n_telemetry", 0), assigned=r.outcome == "ASSIGN",
                        wait_s=(m.assigned_s - r.arrival_s) if m is not None else np.nan))
    return out


def mission_rows(sim, meta):
    out = []
    for m in sim.missions:
        u = sim.uavs[m.uid]
        pl = m.planned or {}
        ev = m.outcome in ("COMPLETED", "INTERRUPTED")
        viol = (m.outcome == "INTERRUPTED") or (m.outcome == "COMPLETED" and m.remaining_at_end_wh is not None and m.remaining_at_end_wh < m.reserve_wh)
        out.append(dict(meta, request_id=m.request.id, mission_type=m.request.kind, route_class=m.request.route_class, uid=m.uid,
                        flight_id=u.flight_id, station_id=m.station_id, arrival_s=m.request.arrival_s, assigned_s=m.assigned_s,
                        go_m=m.go_len, back_m=m.back_len, service_s=m.request.service_s,
                        planned_response_s=pl.get("response_s"), planned_duration_s=pl.get("total_duration_s"),
                        planned_energy_wh=pl.get("required_energy_wh"), planned_margin_wh=pl.get("margin_wh"),
                        planned_extrapolated=pl.get("extrapolated"), planned_status=pl.get("status"), decision_reason=pl.get("reason_code"),
                        risk_margin_wh=pl.get("risk_margin_wh"), outcome=m.outcome, truth_evaluable=ev,
                        completion_s=m.completion_s, true_duration_s=(m.completion_s - m.assigned_s) if m.completion_s is not None else np.nan,
                        true_response_s=(m.arrival_site_s - m.request.arrival_s) if m.arrival_site_s is not None else np.nan,
                        remaining_at_assign_wh=getattr(m, "remaining_at_assign_wh", None), remaining_at_end_wh=m.remaining_at_end_wh,
                        reserve_wh=m.reserve_wh, consumed_wh=m.consumed_wh,
                        completed_within_reserve=bool(m.outcome == "COMPLETED" and not viol), reserve_violation=bool(ev and viol),
                        interrupted=m.outcome == "INTERRUPTED", aborted=m.outcome == "ABORTED_REASSIGNED",
                        abort_reason=(m.abort or {}).get("reason")))
    return out


def audit_row(sim, meta):
    rec = sim.ledger_reconciliation()
    diffs = [c["abs_difference_wh"] for c in rec if c["abs_difference_wh"] is not None]
    unauthorised = sum(1 for _, _, state, active, has in sim.assign_audit if state != "AVAILABLE" or active or has)
    # re-assignment of a flight while its previous realised route was still running (the historical overlap measure)
    still_running = 0
    by_uav = {}
    for m in sorted(sim.missions, key=lambda x: x.assigned_s):
        prev = by_uav.get(m.uid)
        if prev is not None and (prev.completion_s is None or m.assigned_s < prev.completion_s):
            still_running += 1
        by_uav[m.uid] = m
    st = [h for u in sim.uavs.values() for h in u.history]
    return dict(meta, assignments=len(sim.assign_audit), unauthorised_assignments=unauthorised, reassigned_while_running=still_running,
                ledger_cycles=len(rec), ledger_max_abs_difference_wh=max(diffs) if diffs else 0.0,
                duplicate_rows=sum(c["duplicate_rows"] for c in rec), imputed_rows=sum(c["imputed_rows"] for c in rec),
                transitions=len(st), recharge_advisories=len(sim.advisories),
                charge_sessions=sum(1 for e in sim.events if e[1] == "charge_start"),
                reserve_breaches=sum(1 for e in sim.events if e[1] == "reserve_breach"),
                idle_exhaustions=sum(1 for e in sim.events if e[1] == "terminal" and e[2]["reason"] == "allowance_exhausted" and e[2]["state"] == "OFFLINE"),
                terminal_ledger_undefined=sum(1 for u in sim.uavs.values() if u.terminal == "ledger_undefined"),
                terminal_speed_gap=sum(1 for u in sim.uavs.values() if u.terminal == "speed_gap"),
                decision_ms_p50=float(np.nanmedian(sim.decision_ms)) if sim.decision_ms else np.nan,
                decision_ms_p95=float(np.nanquantile(sim.decision_ms, .95)) if sim.decision_ms else np.nan,
                sim_seconds=sim.t, digest=sim.digest())


def replay_mission(power, speed, k, go_m, service_s, back_m, mult=1.0, gap_mode="strict", route_speed=None):
    """Evaluation-only replay of one mission from row k (recorded-trajectory continuation, same rules as the
    simulator: per-second right rectangles, travel by recorded path length, service hovering, locf5 option).
    Returns dict(evaluable, duration_s, energy_wh, reason)."""
    n = len(power)
    e, t, prog, leg, srv = 0.0, 0, 0.0, "go", int(service_s)
    lp, lv, gp, gv = None, None, 0, 0
    if go_m <= 0:
        leg = "service"
    while True:
        k += 1
        t += 1
        if k >= n:
            return dict(evaluable=False, duration_s=None, energy_wh=None, reason="recording_end")
        p = power[k]
        if np.isfinite(p) and p >= 0:
            lp, gp = float(p), 0
        else:
            gp += 1
            if not (gap_mode == "locf5" and gp <= 5 and lp is not None):
                return dict(evaluable=False, duration_s=None, energy_wh=None, reason="power_gap")
            p = lp
        e += mult * p / 3600.0
        if leg == "service":
            srv -= 1
            if srv <= 0:
                leg, prog = "back", 0.0
                if back_m <= 0:
                    return dict(evaluable=True, duration_s=t, energy_wh=e, reason="completed")
            continue
        if route_speed:
            step = float(route_speed)
        else:
            v = speed[k]
            if np.isfinite(v) and v >= 0:
                lv, gv, step = float(v), 0, float(v)
            else:
                gv += 1
                if not (gap_mode == "locf5" and gv <= 5 and lv is not None):
                    return dict(evaluable=False, duration_s=None, energy_wh=None, reason="speed_gap")
                step = lv
        prog += step
        if leg == "go" and prog >= go_m:
            leg, srv, prog = "service", int(service_s), 0.0
        elif leg == "back" and prog >= back_m:
            return dict(evaluable=True, duration_s=t, energy_wh=e, reason="completed")


def false_rejection(sim, r, records, mult=1.0, gap_mode="strict", route_speed=None):
    """True if some UAV available at the request's first evaluation would have completed it with the reserve intact
    (best station = nearest to the last waypoint); None if every such counterfactual is censored; False otherwise."""
    if not r.cf:
        return None
    wp = np.asarray(r.waypoints, float)
    st = min(sim.stations.values(), key=lambda s: (float(np.hypot(*(np.asarray(s.xy) - wp[-1]))), s.id))
    back = float(np.hypot(*(np.asarray(st.xy) - wp[-1])))
    any_eval = False
    for uid, flight, k, xy, remaining, reserve in r.cf:
        go = float(np.hypot(*(wp[0] - np.asarray(xy)))) + float(np.linalg.norm(np.diff(wp, axis=0), axis=1).sum())
        rec = records[flight]
        out = replay_mission(rec.power, rec.speed, k, go, r.service_s, back, mult, gap_mode, route_speed)
        if out["evaluable"]:
            any_eval = True
            if remaining - out["energy_wh"] >= reserve:
                return True
    return False if any_eval else None
