"""EXP66 robust mission decisions (configs/v6/EXP66_mission_decisions.json), Gate V6-I.

Re-runs the frozen EXP58 trace-driven simulation (scripts/v5/exp58_missions.py, imported, not edited) with the V6
policies added (H_EXP58), checks that the V5 policies reproduce the stored EXP58 decisions row by row, and runs the
frozen S_local scenario. Truth comes from the recorded traces and the declared route-response rule, never from a model.

    python exp66_missions.py run
Writes results/EXP66_robust_mission_decisions/.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.experiment_data import frames_for
from energycast_v5.inference import V5ModelBank, window_at
from energycast_v5.motion_data import splits
from energycast_v6.common import CONFIGS, PROJECT, RESULTS, RunLog, environment, git_state, sha256, utc_now, write_json
from energycast_v6.regimes import regime_labels

import exp58_missions as X58  # noqa: E402  (frozen V5 simulator)
import exp63_adaptive_range as M63  # noqa: E402
import exp65_independent as M65  # noqa: E402  (experts_for, v6_predict)

CFG_PATH = CONFIGS / "EXP66_mission_decisions.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
OUT = RESULTS / "EXP66_robust_mission_decisions"
P, V = "power_w", "hspeed_mps"
V5_POLICIES = list(X58.CONTROLS) + ["CurrentPower_ConstantSpeed", "MovingAverage", "V4_frozen", "Independent", "Joint_CEM_Net", "V5_method"]
BS = CFG["bootstrap"]
LOCAL = (450.0, 750.0)


def gate_g():
    p = RESULTS / "EXP64_joint_uncertainty" / "gate_G.json"
    return json.loads(p.read_text(encoding="utf-8")).get("decision", "MISSING") if p.exists() else "MISSING"


def build_states_v6(dataset, mapping, banks, frames, pool, info_rows):
    states, info = X58.build_states(dataset, mapping, banks, frames, pool)
    d = info["direction"]
    bank = banks[d]
    keys = list(states)
    wins = [window_at(frames[f], t) for f, t in keys]
    x5 = np.stack([w[0] for w in wins]).astype(np.float32)
    x3 = np.stack([w[1] for w in wins]).astype(np.float32)
    w = types.SimpleNamespace(x=x5, x_common3=x3)
    sel = M63.selected(d)
    speed, power = M65.experts_for(d, w, bank, sel)
    f, names, aux = M63.features(d, w, speed, power)
    z = dict(speed=speed, power=power, labels=regime_labels(x5), ex={V: speed, P: power}, truth=None, feats=f, names=names, aux=aux)
    pol, traj, _, reasons = M63.policy_trajectories(d, z)
    rm = pol["v6_range_method"]
    add = {"V6_forecasting": (power["P_V6"].mean(1), speed["S_V6"].mean(1)),
           "V6_adaptive": (traj[(rm, P)][:, :60].mean(1), traj[(rm, V)][:, :60].mean(1))}
    for i, k in enumerate(keys):
        for name, (a, b) in add.items():
            states[k]["policy"][name] = (float(a[i]), float(b[i]))
    info_rows.append(dict(dataset=dataset, mapping=mapping, direction=d, states=len(keys), selected_V6_forecaster=sel, v6_range_method=rm,
                          adaptive_coincides_with_forecasting=rm == "A1_global",
                          abstention_flag_share=float(reasons.any(axis=1).mean()), inference_ms_per_window_v5=info["inference_ms_per_window"]))
    return states


def local_missions(seed):
    """X58.build_missions with the S_local geometry (same generator calls and order)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(X58.CFG["requests_per_episode"]):
        kind = X58.CFG["mission_types"][i % len(X58.CFG["mission_types"])]
        xy = [float(rng.uniform(*LOCAL)), float(rng.uniform(*LOCAL))]
        out.append(dict(id=f"M-{i:02}", kind=kind, arrival_s=X58.CFG["base_origin_s"] + i * 30, priority=3 if kind in ["emergency", "medical"] else 1,
                        waypoints_xy_m=[xy], service_s=15 if kind == "traffic" else 30 if kind == "bridge" else 10, hover_s=5,
                        deadline_s=X58.CFG["base_origin_s"] + i * 30 + 300, return_station_id=None, eligible_type="virtual"))
    return out


def run_scenario(name, policies, states_by, frames_by, rows, rth, chg, sw, manifests):
    original = X58.build_missions
    if name == "S_local":
        X58.build_missions = local_missions
        lo, hi = LOCAL, LOCAL
        budgets = CFG["new_scenario"]["changes"]["initial_budgets_wh"]
    else:
        lo, hi = (600, 1100), (600, 1000)
        budgets = X58.CFG["initial_budgets_wh"]
    try:
        tab = splits()
        for dataset in X58.CFG["datasets"]:
            pool = sorted(tab[(tab.dataset == dataset) & (tab.split == "test")].flight_id)
            for mapping in X58.MAPPINGS:
                states = states_by[(dataset, mapping)]
                for seed in X58.CFG["seeds"]:
                    rng = np.random.default_rng(seed)
                    order = list(rng.permutation(pool))
                    geometry = {f: [float(rng.uniform(*lo)), float(rng.uniform(*hi))] for f in pool}
                    manifests.append(dict(scenario=name, dataset=dataset, mapping=mapping, seed=seed, order=order[:max(X58.CFG["fleet_sizes"])],
                                          missions=X58.build_missions(seed)))
                    for size in X58.CFG["fleet_sizes"]:
                        for budget in budgets:
                            for mult in X58.CFG["scenario_multipliers"]:
                                for route in X58.ROUTES:
                                    if mapping != "primary_V4_matched" and route != "R_continuation":
                                        continue
                                    n0 = (len(rows), len(rth), len(chg), len(sw))
                                    X58.simulate(route, mapping, dataset, seed, order[:size], geometry, states, frames_by[dataset], budget, mult,
                                                 policies, rows, rth, chg, sw)
                                    for lst, k0 in zip((rows, rth, chg, sw), n0):
                                        for r in lst[k0:]:
                                            r["scenario"] = name
                print(name, dataset, mapping, len(rows), flush=True)
    finally:
        X58.build_missions = original


def paired_cluster(ep, policy, ref, metric, seed):
    a = ep[ep.policy == policy].set_index("episode")
    b = ep[ep.policy == ref].set_index("episode")
    d = (a[metric] - b[metric]).dropna()
    if not len(d):
        return dict(clusters=0, ci95_low=np.nan, ci95_high=np.nan)
    cl = a.loc[d.index, "cluster"]
    groups = [d[cl == c].to_numpy() for c in sorted(cl.unique())]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(BS["replicates"]):
        pick = rng.integers(0, len(groups), len(groups))
        boot.append(np.concatenate([groups[i] for i in pick]).mean())
    return dict(clusters=len(groups), cluster_ci95_low=float(np.quantile(boot, .025)), cluster_ci95_high=float(np.quantile(boot, .975)))


def run():
    if (OUT / "gate_I.json").exists():
        raise SystemExit("EXP66 already evaluated")
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    log = RunLog("EXP66-missions", Path(__file__))
    try:
        g = gate_g()
        policies = V5_POLICIES + ["V6_forecasting", "V6_adaptive"]
        if g == "PASS":
            raise NotImplementedError("Gate V6-G passed: add the V6_uncertainty policy (configs/v6/EXP66) before running EXP66")
        write_json(OUT / "protocol.json", dict(created_utc=utc_now(), config=CFG, config_sha256=sha256(CFG_PATH), git=git_state(),
                                                parent_config_sha256=sha256(X58.CFG_PATH), simulator_sha256=sha256(PROJECT / "scripts/v5/exp58_missions.py"),
                                                engine_sha256=sha256(PROJECT / "src/energycast/mission_intelligence.py"), policies=policies,
                                                v6_uncertainty=f"NOT_APPLICABLE (Gate V6-G {g})", environment=environment(),
                                                lock_sha256=sha256(RESULTS / "EXP61_adaptive_energy_motion/selection_lock_validation.json"),
                                                policy_sha256={d: sha256(RESULTS / "EXP63_adaptive_range" / d / "policy_frozen.json") for d in M63.DIRS}))
        tab = splits()
        banks, states_by, frames_by, info_rows = {}, {}, {}, []
        for dataset in X58.CFG["datasets"]:
            pool = sorted(tab[(tab.dataset == dataset) & (tab.split == "test")].flight_id)
            frames_by[dataset] = frames_for(pool)
            for mapping in X58.MAPPINGS:
                states_by[(dataset, mapping)] = build_states_v6(dataset, mapping, banks, frames_by[dataset], pool, info_rows)
        pd.DataFrame(info_rows).to_csv(OUT / "state_inventory.csv", index=False)
        rows, rth, chg, sw, manifests = [], [], [], [], []
        for scen in ("H_EXP58", "S_local"):
            run_scenario(scen, policies, states_by, frames_by, rows, rth, chg, sw, manifests)
        f = pd.DataFrame(rows)
        f.to_csv(OUT / "mission_decisions.csv.gz", index=False)
        write_json(OUT / "scenario_manifest.json", dict(policies=policies, episodes=manifests))
        # reproduction of the stored EXP58 decisions by the V5 policies
        old = pd.read_csv(RESULTS / "EXP58_mission_decisions/mission_decisions.csv.gz")
        new = f[(f.scenario == "H_EXP58") & f.policy.isin(V5_POLICIES)]
        key = ["episode", "policy", "mission_id"]
        cols = ["assigned", "truth_evaluable", "completed", "reserve_violation", "false_rejection", "flight_id", "station_id"]
        m = old[key + cols].merge(new[key + cols], on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
        mism = {c: int((m[f"{c}_old"].astype(str) != m[f"{c}_new"].astype(str)).sum()) for c in cols}
        repro = dict(rows_old=len(old), rows_new=len(new), unmatched=int((m["_merge"] != "both").sum()), mismatches=mism,
                     reproduced=bool((m["_merge"] == "both").all() and not any(mism.values())))
        write_json(OUT / "exp58_reproduction_check.json", repro)
        f["cluster"] = f.dataset + ":" + f.seed.astype(str)
        keys = ["scenario", "episode", "route", "mapping", "dataset", "fleet_size", "initial_budget_wh", "scenario_multiplier", "policy"]
        prim = f[f.mission_type.isin(X58.CFG["primary_mission_types"])]
        epp = X58.episode_metrics(prim, keys)
        epp["cluster"] = epp.dataset + ":" + epp.episode.str.split(":").str[3]
        epp.to_csv(OUT / "episode_metrics_primary_missions.csv", index=False)
        X58.episode_metrics(f, keys).to_csv(OUT / "episode_metrics.csv", index=False)
        summ = X58.episode_metrics(prim, ["scenario", "route", "mapping", "policy"])
        # denominator audit: no agent / rejected / assigned / evaluable / censored
        den = prim.assign(no_agent=prim.available_agents == 0, rejected=(~prim.assigned.astype(bool)) & (prim.available_agents > 0),
                          censored=prim.assigned.astype(bool) & ~prim.truth_evaluable.astype(bool)).groupby(
            ["scenario", "route", "mapping", "policy", "initial_budget_wh"]).agg(
            requests=("assigned", "size"), no_available_agent=("no_agent", "sum"), rejected=("rejected", "sum"), assigned=("assigned", "sum"),
            truth_evaluable=("truth_evaluable", "sum"), censored=("censored", "sum"), completed=("completed", "sum"),
            reserve_violations=("reserve_violation", "sum")).reset_index()
        den.to_csv(OUT / "denominator_audit.csv", index=False)
        summ.to_csv(OUT / "primary_mission_summary.csv", index=False)
        rdf, cdf, sdf = pd.DataFrame(rth), pd.DataFrame(chg), pd.DataFrame(sw)
        rdf.to_csv(OUT / "return_to_home.csv.gz", index=False)
        cdf.to_csv(OUT / "charging_recommendations.csv", index=False)
        sdf.to_csv(OUT / "reassignment_events.csv", index=False)
        ev = rdf[rdf.truth_evaluable]
        rdf.groupby(["scenario", "route", "mapping", "policy"]).agg(states=("predicted_feasible", "size"), evaluable=("truth_evaluable", "sum")).join(
            ev.assign(fs=ev.predicted_feasible & ~ev.truly_feasible.astype(bool), fa=~ev.predicted_feasible & ev.truly_feasible.astype(bool)).groupby(
                ["scenario", "route", "mapping", "policy"]).agg(false_safe_rate=("fs", "mean"), false_alarm_rate=("fa", "mean"))).reset_index().to_csv(
            OUT / "return_to_home_summary.csv", index=False)
        cdf.groupby(["scenario", "route", "mapping", "policy"]).agg(requests=("recommended", "size"), recommended=("recommended", "sum"),
                                                                    evaluable=("truth_evaluable", "sum"),
                                                                    violations=("reserve_violation", lambda s: int(s.fillna(False).astype(bool).sum()))).reset_index().to_csv(
            OUT / "charging_summary.csv", index=False)
        sdf.groupby(["scenario", "route", "mapping", "policy"]).agg(events=("switched", "size"), switches=("switched", "sum"),
                                                                    successful=("successful", lambda s: int(s.fillna(False).astype(bool).sum())),
                                                                    evaluable=("truth_evaluable", "sum")).reset_index().to_csv(OUT / "reassignment_summary.csv", index=False)
        X58.BS = dict(BS)                                     # EXP58 paired() reads its module-level BS
        metrics = ["assignment_rate", "completion_rate_all", "reserve_violation_rate_evaluable", "reserve_violations_all", "interruption_rate_evaluable"]
        comps = []
        for (scen, route, mapping), gg in epp.groupby(["scenario", "route", "mapping"]):
            for pol in ("V6_adaptive", "V6_forecasting", "V5_method", "MovingAverage"):
                for ref in ("V4_frozen", "MovingAverage", "V5_method", "CurrentPower_ConstantSpeed"):
                    if pol == ref:
                        continue
                    for k, mt in enumerate(metrics):
                        r = X58.paired(gg, pol, ref, mt, BS["seed"] + k)
                        r.update(paired_cluster(gg, pol, ref, mt, BS["cluster_seed"] + k))
                        comps.append(dict(scenario=scen, route=route, mapping=mapping, policy=pol, reference=ref, metric=mt, **r))
        cdf2 = pd.DataFrame(comps)
        cdf2.to_csv(OUT / "paired_episode_bootstrap.csv", index=False)
        rule = CFG["gate_V6_I"]
        gate = dict(evaluated_utc=utc_now(), rule=rule, candidate="V6_adaptive", references={}, exp58_reproduced=repro["reproduced"])
        sel = cdf2[(cdf2.scenario == "H_EXP58") & (cdf2.route == "R_continuation") & (cdf2.mapping == "primary_V4_matched") & (cdf2.policy == "V6_adaptive")]
        for ref in rule["references"]:
            v = sel[(sel.reference == ref) & (sel.metric == "reserve_violation_rate_evaluable")].iloc[0]
            c = sel[(sel.reference == ref) & (sel.metric == "completion_rate_all")].iloc[0]
            ok = bool(v.ci95_high < 0 and c.mean_difference >= -0.02)
            gate["references"][ref] = dict(violation_difference=v.mean_difference, violation_ci95=[v.ci95_low, v.ci95_high],
                                           violation_cluster_ci95=[v.cluster_ci95_low, v.cluster_ci95_high], completion_difference=c.mean_difference,
                                           completion_ci95=[c.ci95_low, c.ci95_high], passes=ok)
        n = sum(x["passes"] for x in gate["references"].values())
        gate["decision"] = "PASS" if n == 2 else "PARTIAL" if n == 1 else "FAIL"
        write_json(OUT / "gate_I.json", gate)
        write_json(OUT / "verification.json", dict(completed_utc=utc_now(), decision_rows=len(f), oracle_inputs_used=False,
                                                    truth_depends_on_forecasts=False, physical_energy_savings_validated=False,
                                                    physical_safety_validated=False, gate_V6_I=gate["decision"], exp58_reproduction=repro))
        log.close("completed", "results/EXP66_robust_mission_decisions/", note=f"Gate V6-I {gate['decision']}; EXP58 reproduced {repro['reproduced']}")
        print(json.dumps(gate, indent=1, default=str))
    except BaseException as e:
        log.close("failed", note=repr(e))
        raise


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
