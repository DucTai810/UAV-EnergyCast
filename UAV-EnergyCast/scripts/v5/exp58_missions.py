"""EXP58 motion-aware mission decisions (matched trace-driven simulation), Gate H.

Reuses the V4 mission engine unchanged. Truth durations come from a declared route-response
assumption and the recorded trace, never from a forecasting model. Writes results/EXP58_mission_decisions/.
"""
import copy
import json
import math
import time
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast.mission_intelligence import default_stations, rank_candidates, reassign, route_assessment, station_recommendation
from energycast_v5.baselines import moving_average
from energycast_v5.common import PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json
from energycast_v5.experiment_data import frames_for
from energycast_v5.inference import V5ModelBank, prefix_spent_wh, window_at
from energycast_v5.motion_data import splits

CFG_PATH = PROJECT / "configs/v5/EXP58_mission_decisions.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
OUT = RESULTS / "EXP58_mission_decisions"
MAPPINGS = {"primary_V4_matched": {"AMOVFLY": "M100D_to_AMOVFLY", "M100D": "AMOVFLY_to_M100D"},
            "secondary_within_domain": {"AMOVFLY": "AMOVFLY_to_M100D", "M100D": "M100D_to_AMOVFLY"}}
ROUTES = {"R_continuation": None, "R_declared_5": 5.0, "R_declared_3": 3.0, "R_declared_8": 8.0}
CONTROLS = ("Random", "Nearest", "HighestBattery")
BS = CFG["bootstrap"]


# ---------------- truth (simulator only; never seen by policies) ----------------
def recorded_cost(power, origin, duration):
    """V4 EXP45 rule (scripts/evaluate_final_missions_v2.py): fractional-bin recorded energy; censor on gap."""
    if duration is None or duration < 0:
        return None
    full = int(np.floor(duration))
    part = duration - full
    n = full + (part > 1e-9)
    p = np.asarray(power[origin + 1:origin + 1 + n], float)
    if len(p) < n or not np.isfinite(p).all() or (p < 0).any():
        return None
    return float((p[:full].sum() + (p[-1] * part if part > 1e-9 else 0)) / 3600)


def path_time(cs, s, start, length):
    """Earliest time tau >= start with path(tau) - path(start) >= length on the recorded trace; None if not reached."""
    k0 = int(math.floor(start))
    if k0 >= len(s):
        return None
    base = cs[k0] + s[k0] * (start - k0)
    target = base + length
    if length <= 0:
        return start
    k = int(np.searchsorted(cs, target, side="left")) - 1          # cs[k] < target <= cs[k+1]
    k = max(k, k0)
    if k >= len(s) or cs[k + 1] < target:
        return None
    t = k + (target - cs[k]) / s[k]
    return max(t, start)


class Truth:
    def __init__(self, frame, origin):
        v = frame.hspeed_mps.to_numpy(float)[origin + 1:]
        bad = np.flatnonzero(~np.isfinite(v) | (v < 0))
        self.s = v[:bad[0]] if len(bad) else v
        self.cs = np.r_[0.0, np.cumsum(self.s)]
        self.power, self.origin = frame.power_w.to_numpy(float), origin

    def duration(self, route, d_go, stay, d_back):
        if ROUTES[route] is not None:
            return (d_go + d_back) / ROUTES[route] + stay
        t1 = path_time(self.cs, self.s, 0.0, d_go)
        if t1 is None:
            return None
        t2 = t1 + stay
        t3 = path_time(self.cs, self.s, t2, d_back)
        return t3

    def cost(self, duration, multiplier):
        c = recorded_cost(self.power, self.origin, duration)
        return None if c is None else c * multiplier


# ---------------- states and policy inputs ----------------
def build_states(dataset, mapping, banks, frames, flights):
    direction = MAPPINGS[mapping][dataset]
    bank = banks.setdefault(direction, V5ModelBank(direction))
    keys, x5s, x3s, spent = [], [], [], []
    for f in flights:
        fr = frames[f]
        for r in range(CFG["requests_per_episode"]):
            t = CFG["base_origin_s"] + r * CFG["arrival_interval_s"]
            win = window_at(fr, t)
            sp = prefix_spent_wh(fr, t) if win is not None else None
            if win is None or sp is None:
                continue
            x5, x3 = win
            if x5[-1, 0] < 1 or x5[-10:, 0].mean() < 1:
                continue
            keys.append((f, t))
            x5s.append(x5)
            x3s.append(x3)
            spent.append(sp)
    x5, x3 = np.stack(x5s), np.stack(x3s)
    t0 = time.perf_counter()
    pr = bank.predict(x5, x3)
    infer_ms = 1000 * (time.perf_counter() - t0) / len(x5)
    observed = x5[:, -1, 1].astype(float)
    current = x5[:, -1, 0].astype(float)
    ma_speed = moving_average(x5[:, :, 1], bank.stat["selected_ma_window_s"]).mean(1)
    avg = {k: v.mean(1).astype(float) for k, v in pr["power"].items()}
    spd = {k: v.mean(1).astype(float) for k, v in pr["speed"].items()}
    ge = json.loads((RESULTS / "EXP55_trajectory_range/gate_E.json").read_text(encoding="utf-8"))["directions"][direction]["arms"]["GE_v5"]
    v5p = {"J_power": "J_power", "D_power_only": "D_power_only"}[ge["power"]]
    v5s = {"J_speed": "J_speed", "Downstream": "Downstream"}[ge["speed"]]
    pol = {"Random": (current, observed), "Nearest": (current, observed), "HighestBattery": (current, observed),
           "CurrentPower_ConstantSpeed": (current, observed), "MovingAverage": (avg["SelectedMA_power"], ma_speed),
           "V4_frozen": (avg["EXP19_frozen"], observed), "Independent": (avg["D_power_only"], spd["E_speed_only"]),
           "Joint_CEM_Net": (avg["J_power"], spd["J_speed"]), "V5_method": (avg[v5p], spd[v5s])}
    states = {}
    for i, k in enumerate(keys):
        states[k] = dict(spent_wh=spent[i], observed_speed=observed[i],
                         policy={p: (float(a[i]), float(b[i])) for p, (a, b) in pol.items()})
    return states, dict(direction=direction, states=len(keys), inference_ms_per_window=infer_ms, v5_arm=ge)


def build_missions(seed):
    """V4 EXP45 build_missions, unchanged."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(CFG["requests_per_episode"]):
        kind = CFG["mission_types"][i % len(CFG["mission_types"])]
        xy = [float(rng.uniform(600, 1100)), float(rng.uniform(600, 1000))]
        out.append(dict(id=f"M-{i:02}", kind=kind, arrival_s=CFG["base_origin_s"] + i * 30, priority=3 if kind in ["emergency", "medical"] else 1,
                        waypoints_xy_m=[xy], service_s=15 if kind == "traffic" else 30 if kind == "bridge" else 10, hover_s=5,
                        deadline_s=CFG["base_origin_s"] + i * 30 + 300, return_station_id=None, eligible_type="virtual"))
    return out


def legs(mission, xy, station):
    wp = np.asarray(mission["waypoints_xy_m"], float)
    go = float(np.linalg.norm(wp[0] - np.asarray(xy))) + float(np.linalg.norm(np.diff(wp, axis=0), axis=1).sum())
    back = float(np.linalg.norm(np.asarray(station["xy_m"]) - wp[-1]))
    return go, mission.get("service_s", 0) + mission.get("hover_s", 0), back


def simulate(route, mapping, dataset, seed, flights, geometry, states, frames, budget, mult, policies, rows, rth, chg, sw):
    missions = build_missions(seed)
    episode = f"{route}:{mapping}:{dataset}:{seed}:{len(flights)}:{budget}:{mult}"
    declared = ROUTES[route]
    reserve = budget * CFG["reserve_fraction"]
    truths, last_switch = {}, {}

    def truth(f, t):
        if (f, t) not in truths:
            truths[(f, t)] = Truth(frames[f], t)
        return truths[(f, t)]

    for policy in policies:
        busy = {f: 0.0 for f in flights}
        pos = copy.deepcopy(geometry)
        for idx, m in enumerate(missions):
            t = m["arrival_s"]
            agents = []
            for j, f in enumerate(flights):
                st = states.get((f, t))
                if st is None:
                    continue
                pw, sp = st["policy"][policy]
                agents.append(dict(id=f"V-{j + 1:02}", flight_id=f, xy_m=pos[f], remaining_wh=budget - st["spent_wh"] * mult,
                                   reserve_wh=reserve, speed_mps=declared if declared else sp, power_w=pw, available=True,
                                   busy_until_s=busy[f], uav_type="virtual"))
            t0 = time.perf_counter()
            rank = rank_candidates(agents, m, default_stations(), policy, seed + idx, t)
            ms = 1000 * (time.perf_counter() - t0)
            ch = rank["recommendation"]
            rec = dict(episode=episode, route=route, mapping=mapping, dataset=dataset, seed=seed, fleet_size=len(flights), initial_budget_wh=budget,
                       scenario_multiplier=mult, policy=policy, mission_id=m["id"], mission_type=m["kind"], origin_s=t, available_agents=len(agents),
                       assigned=ch is not None, decision_ms=ms, truth_evaluable=False, completed=False, reserve_violation=False, interruption=False,
                       false_rejection=False, planned_response_s=np.nan, true_response_s=np.nan, true_duration_s=np.nan, planned_duration_s=np.nan,
                       true_energy_wh=np.nan, planned_energy_wh=np.nan, remaining_after_wh=np.nan, station_id=None, flight_id=None, deadline_met_true=None)
            if ch:
                ag = next(a for a in agents if a["id"] == ch["agent_id"])
                f = ag["flight_id"]
                st = next(s for s in default_stations() if s["id"] == ch["station_id"])
                go, stay, back = legs(m, ag["xy_m"], st)
                tr = truth(f, t)
                dur = tr.duration(route, go, stay, back)
                cost = tr.cost(dur, mult) if dur is not None else None
                t_resp = (go / declared) if declared else path_time(tr.cs, tr.s, 0.0, go)
                rec.update(flight_id=f, station_id=ch["station_id"], planned_response_s=ch["response_s"], planned_duration_s=ch["total_duration_s"],
                           planned_energy_wh=ch["required_energy_wh"], true_response_s=t_resp if t_resp is not None else np.nan,
                           true_duration_s=dur if dur is not None else np.nan, truth_evaluable=cost is not None)
                if cost is not None:
                    left = ag["remaining_wh"] - cost
                    rec.update(true_energy_wh=cost, remaining_after_wh=left, reserve_violation=left - reserve < 0, completed=left - reserve >= 0,
                               interruption=left < 0, deadline_met_true=bool(t + dur <= m["deadline_s"]))
                busy[f] = t + ch["total_duration_s"]
                pos[f] = st["xy_m"]
            elif agents:
                for ag in agents:                     # false rejection: some available agent had a truly feasible route
                    if ag["busy_until_s"] > t:
                        continue
                    for st in default_stations():
                        go, stay, back = legs(m, ag["xy_m"], st)
                        tr = truth(ag["flight_id"], t)
                        dur = tr.duration(route, go, stay, back)
                        cost = tr.cost(dur, mult) if dur is not None else None
                        if cost is not None and ag["remaining_wh"] - cost - reserve >= 0 and t + dur <= m["deadline_s"]:
                            rec["false_rejection"] = True
                            break
                    if rec["false_rejection"]:
                        break
            rows.append(rec)
        # ---- Return-to-Home and charging advisories on the same snapshots (no assignment feedback) ----
        if policy in CONTROLS:
            continue
        for idx, m in enumerate(missions):
            t = m["arrival_s"]
            stations = default_stations()
            stations[idx % 3]["available"] = idx % 4 != 0           # V4 EXP46 availability pattern
            for j, f in enumerate(flights):
                st = states.get((f, t))
                if st is None:
                    continue
                pw, sp = st["policy"][policy]
                spd = declared if declared else sp
                rem = budget - st["spent_wh"] * mult
                home = min(stations, key=lambda s: float(np.linalg.norm(np.asarray(s["xy_m"]) - geometry[f])))
                dist = float(np.linalg.norm(np.asarray(home["xy_m"]) - geometry[f]))
                tr = truth(f, t)
                ok_speed = spd >= .1
                pdur = dist / spd if ok_speed else np.nan
                pen = pw * pdur / 3600 if ok_speed else np.nan
                tdur = tr.duration(route, 0.0, 0.0, dist)
                tcost = tr.cost(tdur, mult) if tdur is not None else None
                rth.append(dict(episode=episode, route=route, mapping=mapping, dataset=dataset, policy=policy, mission_index=idx, flight_id=f,
                                distance_m=dist, planned_duration_s=pdur, planned_energy_wh=pen, reserve_wh=reserve,
                                planned_margin_wh=rem - pen - reserve if ok_speed else np.nan, predicted_feasible=bool(ok_speed and rem - pen - reserve >= 0),
                                unavailable=not ok_speed, extrapolated=bool(ok_speed and pdur > 60), truth_evaluable=tcost is not None,
                                truly_feasible=(rem - tcost - reserve >= 0) if tcost is not None else None,
                                uncertainty_status="point forecast; no calibrated range interval" if policy != "Uncertainty_aware" else "calibrated"))
                if j == idx % max(1, len(flights)):
                    agent = dict(id=f"V-{j + 1:02}", xy_m=geometry[f], remaining_wh=rem, reserve_wh=reserve, speed_mps=spd, power_w=pw, uav_type="virtual")
                    rec = station_recommendation(agent, stations, "AvailabilityAware")
                    c = rec["recommendation"]
                    cdur = tr.duration(route, 0.0, 0.0, c["distance_m"]) if c else None
                    ccost = tr.cost(cdur, mult) if cdur is not None else None
                    chg.append(dict(episode=episode, route=route, mapping=mapping, dataset=dataset, policy=policy, mission_index=idx, flight_id=f,
                                    recommended=c is not None, station_id=c["station_id"] if c else None, waiting_s=c["waiting_s"] if c else np.nan,
                                    truth_evaluable=ccost is not None, reserve_violation=(rem - ccost - reserve < 0) if ccost is not None else None,
                                    reserve_after_wh=rem - ccost if ccost is not None else np.nan))
                    others = [dict(id=f"V-{k + 1:02}", flight_id=g, xy_m=geometry[g], remaining_wh=budget - states[(g, t)]["spent_wh"] * mult,
                                   reserve_wh=reserve, speed_mps=declared if declared else states[(g, t)]["policy"][policy][1],
                                   power_w=states[(g, t)]["policy"][policy][0], available=True, uav_type="virtual")
                              for k, g in enumerate(flights) if g != f and (g, t) in states]
                    ranking = rank_candidates(others, m, stations, policy, seed, t)
                    reason = ["ENERGY_MARGIN", "RANGE_DECREASE", "UNCERTAINTY", "UNAVAILABLE", "PRIORITY", "STATION_CLOSED"][idx % 6]
                    cur = route_assessment(agent, m, stations[0])
                    r = reassign(agent["id"], ranking, reason, t, last_switch.get(policy, -1000), "Hysteresis", cur.get("margin_wh"))
                    switched = r["status"] == "ADVISORY_REASSIGNMENT"
                    if switched:
                        last_switch[policy] = t
                    ok = None
                    if switched:
                        c2 = r["mission"]
                        new = next(a for a in others if a["id"] == c2["agent_id"])
                        st2 = next(s for s in stations if s["id"] == c2["station_id"])
                        go, stay, back = legs(m, new["xy_m"], st2)
                        tr2 = truth(new["flight_id"], t)
                        d2 = tr2.duration(route, go, stay + 10, back)
                        c2cost = tr2.cost(d2, mult) if d2 is not None else None
                        ok = (new["remaining_wh"] - c2cost - reserve >= 0) if c2cost is not None else None
                    sw.append(dict(episode=episode, route=route, mapping=mapping, dataset=dataset, policy=policy, mission_id=m["id"], origin_s=t,
                                   reason=reason, switched=switched, status=r["status"], successful=ok, truth_evaluable=ok is not None,
                                   handoff_delay_s=10 if switched else 0))


def episode_metrics(f, keys):
    rows = []
    for k, g in f.groupby(keys):
        a = g.assigned.astype(bool)
        ev = g.truth_evaluable.astype(bool) & a
        n = len(g)
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), requests=n, assigned=int(a.sum()), assignment_rate=a.mean(),
                         evaluable_assignments=int(ev.sum()), evaluable_assignment_rate=float(ev.sum() / n),
                         censored_assignments=int((a & ~g.truth_evaluable.astype(bool)).sum()),
                         completion_rate_all=float(g.completed.astype(bool).sum() / n),
                         reserve_violation_rate_evaluable=float(g.loc[ev, "reserve_violation"].astype(bool).mean()) if ev.any() else np.nan,
                         reserve_violations_all=float(g.reserve_violation.astype(bool).sum() / n),
                         false_rejection_rate=float(g.false_rejection.astype(bool).sum() / n), unassigned=int((~a).sum()),
                         interruption_rate_evaluable=float(g.loc[ev, "interruption"].astype(bool).mean()) if ev.any() else np.nan,
                         planned_response_s=g.loc[a, "planned_response_s"].mean(), true_response_s=g.loc[a, "true_response_s"].mean(),
                         remaining_after_wh=g.loc[ev & g.completed.astype(bool), "remaining_after_wh"].mean(),
                         decision_p95_ms=g.decision_ms.quantile(.95)))
    return pd.DataFrame(rows)


def paired(ep, policy, ref, metric, seed):
    a = ep[ep.policy == policy].set_index("episode")[metric]
    b = ep[ep.policy == ref].set_index("episode")[metric]
    d = (a - b).dropna().to_numpy()
    if not len(d):
        return dict(episodes=0, mean_difference=np.nan, ci95_low=np.nan, ci95_high=np.nan)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (BS["replicates"], len(d)))].mean(1)
    return dict(episodes=int(len(d)), mean_difference=float(d.mean()), ci95_low=float(np.quantile(boot, .025)), ci95_high=float(np.quantile(boot, .975)))


def main():
    torch.set_num_threads(3)
    log = RunLog("EXP58-missions", Path(__file__))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        gate_f = json.loads((RESULTS / "EXP56_joint_uncertainty/gate_F.json").read_text(encoding="utf-8"))
        policies = list(CONTROLS) + ["CurrentPower_ConstantSpeed", "MovingAverage", "V4_frozen", "Independent", "Joint_CEM_Net", "V5_method"]
        if gate_f["decision"] == "PASS":
            raise NotImplementedError("Gate F passed: the uncertainty-aware policy must be added before EXP58 runs")
        write_json(OUT / "protocol.json", dict(created_utc=utc_now(), config=CFG, config_sha256=sha256(CFG_PATH), environment=environment(),
                                                engine_sha256=sha256(PROJECT / "src/energycast/mission_intelligence.py"), policies=policies,
                                                uncertainty_aware="simulated" if gate_f["decision"] == "PASS" else f"NOT_APPLICABLE (Gate F {gate_f['decision']})",
                                                busy_rule="V4 rule: an assigned agent is busy until arrival + planned duration",
                                                previously_exposed_cohorts=True, models_trained=0))
        tab = splits()
        banks, rows, rth, chg, sw, manifests, stinfo = {}, [], [], [], [], [], []
        for dataset in CFG["datasets"]:
            pool = sorted(tab[(tab.dataset == dataset) & (tab.split == "test")].flight_id)
            frames = frames_for(pool)
            for mapping in MAPPINGS:
                states, info = build_states(dataset, mapping, banks, frames, pool)
                stinfo.append(dict(dataset=dataset, mapping=mapping, **{k: v for k, v in info.items() if k != "v5_arm"}, v5_arm=json.dumps(info["v5_arm"])))
                for seed in CFG["seeds"]:
                    rng = np.random.default_rng(seed)
                    order = list(rng.permutation(pool))
                    geometry = {f: [float(rng.uniform(600, 1100)), float(rng.uniform(600, 1000))] for f in pool}
                    manifests.append(dict(dataset=dataset, mapping=mapping, seed=seed, order=order[:max(CFG["fleet_sizes"])], missions=build_missions(seed)))
                    for size in CFG["fleet_sizes"]:
                        for budget in CFG["initial_budgets_wh"]:
                            for mult in CFG["scenario_multipliers"]:
                                for route in ROUTES:
                                    if mapping != "primary_V4_matched" and route != "R_continuation":
                                        continue
                                    simulate(route, mapping, dataset, seed, order[:size], geometry, states, frames, budget, mult, policies,
                                             rows, rth, chg, sw)
                print(dataset, mapping, "done", len(rows), flush=True)
        f = pd.DataFrame(rows)
        f.to_csv(OUT / "mission_decisions.csv.gz", index=False)
        pd.DataFrame(stinfo).to_csv(OUT / "state_inventory.csv", index=False)
        write_json(OUT / "matched_policy_manifest.json", dict(policies=policies, episodes=manifests))
        ep = episode_metrics(f, ["episode", "route", "mapping", "dataset", "fleet_size", "initial_budget_wh", "scenario_multiplier", "policy"])
        ep.to_csv(OUT / "episode_metrics.csv", index=False)
        episode_metrics(f, ["route", "mapping", "dataset", "fleet_size", "policy"]).to_csv(OUT / "fleet_policy_summary.csv", index=False)
        prim = f[f.mission_type.isin(CFG["primary_mission_types"])]
        epp = episode_metrics(prim, ["episode", "route", "mapping", "dataset", "fleet_size", "initial_budget_wh", "scenario_multiplier", "policy"])
        epp.to_csv(OUT / "episode_metrics_primary_missions.csv", index=False)
        episode_metrics(prim, ["route", "mapping", "policy"]).to_csv(OUT / "primary_mission_summary.csv", index=False)
        rdf, cdf, sdf = pd.DataFrame(rth), pd.DataFrame(chg), pd.DataFrame(sw)
        rdf.to_csv(OUT / "return_to_home.csv.gz", index=False)
        cdf.to_csv(OUT / "charging_recommendations.csv", index=False)
        sdf.to_csv(OUT / "reassignment_events.csv", index=False)
        ev = rdf[rdf.truth_evaluable]
        rdf.groupby(["route", "mapping", "policy"]).agg(
            states=("predicted_feasible", "size"), evaluable=("truth_evaluable", "sum"), unavailable=("unavailable", "mean"),
            extrapolated=("extrapolated", "mean")).join(ev.assign(fs=ev.predicted_feasible & ~ev.truly_feasible.astype(bool),
                                                                 fa=~ev.predicted_feasible & ev.truly_feasible.astype(bool)).groupby(["route", "mapping", "policy"]).agg(
            false_safe_rate=("fs", "mean"), false_alarm_rate=("fa", "mean"))).reset_index().to_csv(OUT / "return_to_home_summary.csv", index=False)
        cdf.groupby(["route", "mapping", "policy"]).agg(requests=("recommended", "size"), recommended=("recommended", "sum"),
                                                        evaluable=("truth_evaluable", "sum"), violations=("reserve_violation", lambda s: int(s.fillna(False).astype(bool).sum())),
                                                        mean_wait_s=("waiting_s", "mean")).reset_index().to_csv(OUT / "charging_summary.csv", index=False)
        sdf.groupby(["route", "mapping", "policy"]).agg(events=("switched", "size"), switches=("switched", "sum"), evaluable=("truth_evaluable", "sum"),
                                                        successful=("successful", lambda s: int(s.fillna(False).astype(bool).sum())),
                                                        handoff_delay_s=("handoff_delay_s", "sum")).reset_index().to_csv(OUT / "reassignment_summary.csv", index=False)
        f[f.assigned].groupby(["route", "mapping", "policy", "station_id"]).size().rename("assignments").reset_index().to_csv(OUT / "station_utilization.csv", index=False)
        comps = []
        metrics = ["assignment_rate", "completion_rate_all", "reserve_violation_rate_evaluable", "reserve_violations_all", "false_rejection_rate", "interruption_rate_evaluable"]
        for (route, mapping), g in epp.groupby(["route", "mapping"]):
            for pol in ("V5_method", "Joint_CEM_Net", "Independent", "MovingAverage"):
                for ref in ("V4_frozen", "CurrentPower_ConstantSpeed"):
                    for k, mt in enumerate(metrics):
                        comps.append(dict(route=route, mapping=mapping, scope="primary_missions", policy=pol, reference=ref, metric=mt,
                                          **paired(g, pol, ref, mt, BS["seed"] + k)))
        cdf2 = pd.DataFrame(comps)
        cdf2.to_csv(OUT / "paired_episode_bootstrap.csv", index=False)
        gate = dict(evaluated_utc=utc_now(), rule=CFG["gate_H"], references={})
        g = cdf2[(cdf2.route == "R_continuation") & (cdf2.mapping == "primary_V4_matched") & (cdf2.policy == "V5_method")]
        for ref in ("V4_frozen", "CurrentPower_ConstantSpeed"):
            v = g[(g.reference == ref) & (g.metric == "reserve_violation_rate_evaluable")].iloc[0]
            c = g[(g.reference == ref) & (g.metric == "completion_rate_all")].iloc[0]
            ok = bool(v.ci95_high < 0 and c.mean_difference >= -0.02)
            gate["references"][ref] = dict(violation_difference=v.mean_difference, violation_ci95=[v.ci95_low, v.ci95_high],
                                           completion_difference=c.mean_difference, completion_ci95=[c.ci95_low, c.ci95_high], passes=ok)
        n = sum(x["passes"] for x in gate["references"].values())
        gate["decision"] = "PASS" if n == 2 else "PARTIAL" if n == 1 else "FAIL"
        write_json(OUT / "gate_H.json", gate)
        write_json(OUT / "verification.json", dict(completed_utc=utc_now(), decision_rows=len(f), rth_rows=len(rdf), oracle_inputs_used=False,
                                                    truth_depends_on_forecasts=False, physical_energy_savings_validated=False,
                                                    physical_safety_validated=False, gate_H=gate["decision"]))
        log.close("completed", "results/EXP58_mission_decisions/", note=f"Gate H {gate['decision']}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
