"""EXP75 mission-denominator audit of the EXP66 trace-driven mission simulation (final phase).

Recomputes from the stored EXP66 per-request decision records:
  1. a reason-coded flow of every request, for every policy, fleet (dataset / model direction) and scope;
  2. pooled and macro-episode reserve-violation estimators, violations per request, assignment and completion rates;
  3. the Gate V6-I paired difference (V6_adaptive - reference), recomputed with the frozen EXP58/EXP66 estimator
     functions (imported, not copied), checked against the stored bootstrap and gate files, and reconciled with
     the pooled rates;
  4. record-level checks of the reserve accounting (reserve deducted once; forecasts never summed as consumption).
Nothing is re-simulated: no policy, forecast or ranking is re-run. With traces enabled (default) the recorded test
flights are read only to document the no-agent causes and why truth is observable for one fleet only, using the
declared EXP58 availability rule and the frozen truth functions on the stored decisions; every reconstruction is
checked against the records and its mismatches are reported.

Inputs (read only): results/EXP66_robust_mission_decisions/{mission_decisions.csv.gz, episode_metrics_primary_missions.csv,
paired_episode_bootstrap.csv, gate_I.json, state_inventory.csv, scenario_manifest.json}.
Outputs: results/EXP75_mission_audit/{reason_coded_flow.csv, violation_estimators.csv, paired_difference_reconciliation.json}.

Usage (from UAV-EnergyCast, with PYTHONIOENCODING=utf-8):
    .venv-final-clean/Scripts/python.exe scripts/final/fp_mission_denominators.py [--no-traces] [--suffix S | --out DIR]
--out writes to another folder and skips the run log (for testing); --suffix follows result_dir (a rerun keeps the old folder).
"""
import argparse
import json
import sys
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import PROJECT, RESULTS, RunLog, result_dir, sha256, utc_now, write_json

import exp58_missions as X58  # noqa: E402  frozen V5 simulator: CFG, MAPPINGS, CONTROLS, episode_metrics, paired, Truth, legs, path_time
import exp66_missions as X66  # noqa: E402  frozen EXP66 driver: CFG, BS, paired_cluster, V5_POLICIES

SRC = RESULTS / "EXP66_robust_mission_decisions"
FILES = dict(decisions=SRC / "mission_decisions.csv.gz", episode_metrics=SRC / "episode_metrics_primary_missions.csv",
             bootstrap=SRC / "paired_episode_bootstrap.csv", gate=SRC / "gate_I.json", states=SRC / "state_inventory.csv",
             manifest=SRC / "scenario_manifest.json")
PRIMARY_TYPES = list(X58.CFG["primary_mission_types"])
RESERVE_FRACTION = X58.CFG["reserve_fraction"]
GATE_SCOPE = ("H_EXP58", "R_continuation", "primary_V4_matched")
SCOPE = ["scenario", "route", "mapping"]
# exp66_missions.run(): episode keys, metric order (the bootstrap seed is BS seed + metric index) and compared pairs
KEYS = ["scenario", "episode", "route", "mapping", "dataset", "fleet_size", "initial_budget_wh", "scenario_multiplier", "policy"]
METRICS = ["assignment_rate", "completion_rate_all", "reserve_violation_rate_evaluable", "reserve_violations_all", "interruption_rate_evaluable"]
RUN_POLICIES = ("V6_adaptive", "V6_forecasting", "V5_method", "MovingAverage")
RUN_REFERENCES = ("V4_frozen", "MovingAverage", "V5_method", "CurrentPower_ConstantSpeed")
VIOL = "reserve_violation_rate_evaluable"
# exp66_missions.run_scenario(): agent start-position ranges of H_EXP58 (S_local uses X66.LOCAL)
H_GEOMETRY = ((600, 1100), (600, 1000))
# Values reported in the manuscript/docs: leads to be matched to policies, never used in any computation
REPORTED_LEADS = {"MovingAverage (MA)": 0.057, "constant-speed policy": 0.273, "independent policy (approx.)": 0.42,
                  "adaptive policy": 0.256}
COMPLETION_DEFINITION = ("completed / all requests; completed = assigned AND truth-evaluable AND remaining - true cost - reserve >= 0 "
                         "(the true deadline is not required; censored assignments are never completed)")
CAUSE_ORDER = ("recording_ended", "window_incomplete", "power_prefix_gap", "power_below_1W")
INVALID_TELEMETRY = {"window_incomplete", "power_prefix_gap", "power_below_1W"}


def py(x):
    """Native JSON types (numpy scalars, NaN -> None)."""
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [py(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def where(path: Path, snippet: str) -> str:
    """'file:line' of the first source line containing snippet, else NOT FOUND."""
    try:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if snippet in line:
                return f"{path.relative_to(PROJECT).as_posix()}:{i}"
    except OSError:
        pass
    return f"NOT FOUND ({snippet!r} in {path.name})"


def direction_of(mapping, dataset):
    return X58.MAPPINGS[mapping][dataset] if dataset in X58.MAPPINGS.get(mapping, {}) else "ALL"


# ---------------------------------------------------------------- records
def load_primary():
    f = pd.read_csv(FILES["decisions"])
    for c in ("assigned", "truth_evaluable", "completed", "reserve_violation", "interruption", "false_rejection"):
        f[c] = f[c].astype(bool)
    prim = f[f.mission_type.isin(PRIMARY_TYPES)].copy()
    return f, prim


def flags(p):
    ev = p.assigned & p.truth_evaluable
    cens = p.assigned & ~p.truth_evaluable
    dl = p.deadline_met_true.astype(str)
    out = pd.DataFrame(dict(
        requests=True,
        no_available_uav=p.available_agents == 0,
        policy_rejection=~p.assigned & (p.available_agents > 0),
        assigned=p.assigned,
        censored=cens,
        censored_path_not_reached=cens & p.true_duration_s.isna(),
        censored_power_gap=cens & p.true_duration_s.notna(),
        truth_evaluable=ev,
        violation=ev & p.reserve_violation,
        non_violation=ev & ~p.reserve_violation,
        completed=p.completed,
        interruption=ev & p.interruption,
        false_rejection=~p.assigned & (p.available_agents > 0) & p.false_rejection,
        deadline_missed_completed=ev & ~p.reserve_violation & (dl == "False"),
        plan_over_60s=p.assigned & (p.planned_duration_s > 60),
        violation_outside_evaluable=p.reserve_violation & ~ev,
        evaluable_unassigned=p.truth_evaluable & ~p.assigned,
    ), index=p.index)
    part = out.no_available_uav | out.policy_rejection | out.censored | out.truth_evaluable
    out["other_unmapped"] = ~part
    for t in sorted(p.origin_s.unique()):
        for k in ("no_available_uav", "policy_rejection", "assigned", "truth_evaluable"):
            out[f"{k}@t={t}"] = out[k] & (p.origin_s == t)
    return out


# ---------------------------------------------------------------- traces (read-only evidence)
def load_traces():
    from energycast_v5.experiment_data import frames_for
    from energycast_v5.motion_data import splits
    tab = splits()
    pools, frames = {}, {}
    for ds in X58.CFG["datasets"]:
        pools[ds] = sorted(tab[(tab.dataset == ds) & (tab.split == "test")].flight_id)
        frames.update(frames_for(pools[ds]))
    return pools, frames


def agent_state(frame, t):
    """EXP58 availability rule (exp58_missions.build_states), with its first failing check named."""
    from energycast_v5.inference import prefix_spent_wh, window_at
    if t >= len(frame):
        return "recording_ended"
    win = window_at(frame, t)
    if win is None:
        return "window_incomplete"
    if prefix_spent_wh(frame, t) is None:
        return "power_prefix_gap"
    x5 = win[0]
    if x5[-1, 0] < 1 or x5[-10:, 0].mean() < 1:
        return "power_below_1W"
    return "available"


def trace_evidence(f, prim, pools, frames):
    from energycast_v5.inference import CHANNELS, COMMON3
    times = [X58.CFG["base_origin_s"] + r * X58.CFG["arrival_interval_s"] for r in range(X58.CFG["requests_per_episode"])]
    state = {(fl, t): agent_state(frames[fl], t) for ds in pools for fl in pools[ds] for t in times}
    inv = pd.read_csv(FILES["states"])
    avail_states = {ds: sum(state[(fl, t)] == "available" for fl in pools[ds] for t in times) for ds in pools}
    inv_check = {f"{r.dataset}/{r.mapping}": dict(state_inventory=int(r.states), recomputed=int(avail_states[r.dataset]),
                                                   match=int(r.states) == int(avail_states[r.dataset])) for r in inv.itertuples()}
    manifest = json.loads(FILES["manifest"].read_text(encoding="utf-8"))
    order = {(e["scenario"], e["dataset"], e["mapping"], e["seed"]): e["order"] for e in manifest["episodes"]}
    missions = {(e["scenario"], e["dataset"], e["mapping"], e["seed"]): {m["id"]: m for m in e["missions"]} for e in manifest["episodes"]}

    # request-level no-agent cause, and the available-agent count re-derived from the manifest fleets
    req = prim[["scenario", "dataset", "mapping", "seed", "fleet_size", "origin_s", "available_agents"]].drop_duplicates()
    causes, mism = {}, 0
    for r in req.itertuples(index=False):
        fleet = order[(r.scenario, r.dataset, r.mapping, r.seed)][:r.fleet_size]
        st = [state[(fl, r.origin_s)] for fl in fleet]
        n_av = sum(s == "available" for s in st)
        mism += int(n_av != r.available_agents)
        if r.available_agents == 0:
            kinds = sorted(set(st), key=(CAUSE_ORDER + ("available",)).index)
            causes[(r.scenario, r.dataset, r.mapping, r.seed, r.fleet_size, r.origin_s)] = (
                f"every_agent_{kinds[0]}" if len(kinds) == 1 else "mixed:" + "+".join(kinds))
    key = list(zip(prim.scenario, prim.dataset, prim.mapping, prim.seed, prim.fleet_size, prim.origin_s))
    cause = pd.Series([causes.get(k) for k in key], index=prim.index)

    # per-dataset recording facts
    rec = {}
    for ds, pool in pools.items():
        L = np.array([len(frames[fl]) for fl in pool])
        gap0 = [fl for fl in pool if not np.isfinite(frames[fl].power_w.to_numpy(float)[:3]).all()]
        ever = [fl for fl in pool if any(state[(fl, t)] == "available" for t in times)]
        by_t = {int(t): int(sum(state[(fl, t)] == "available" for fl in pool)) for t in times}
        cause_t = {int(t): pd.Series([state[(fl, t)] for fl in pool]).value_counts().to_dict() for t in sorted(set(prim.origin_s))}
        path59 = [X58.Truth(frames[fl], 59).cs[-1] for fl in pool if state[(fl, 59)] == "available"]
        t0 = X58.CFG["base_origin_s"]
        nonfinite_t0 = {c: int(sum(not np.isfinite(frames[fl][c].to_numpy(float)[t0 - 29:t0 + 1]).all() for fl in pool))
                        for c in list(CHANNELS) + [c for c in COMMON3 if c not in CHANNELS]}
        rec[ds] = dict(test_flights=len(pool), recording_length_s=dict(min=int(L.min()), median=float(np.median(L)), max=int(L.max())),
                       flights_shorter_than_t329=int((L <= 329).sum()),
                       flights_with_power_gap_in_first_3_s=len(gap0), flights_ever_available=len(ever),
                       available_flights_by_request_time=by_t, agent_state_counts_at_primary_request_times=cause_t,
                       flights_with_nonfinite_input_channel_in_window_at_first_request=nonfinite_t0,
                       nonfinite_at_row0={c: int(sum(not np.isfinite(frames[fl][c].to_numpy(float)[0]) for fl in pool)) for c in nonfinite_t0},
                       recorded_horizontal_path_after_t59_m_available_flights=dict(
                           n=len(path59), min=float(np.min(path59)) if path59 else None,
                           median=float(np.median(path59)) if path59 else None, max=float(np.max(path59)) if path59 else None))

    # truth re-check of the stored gate-scope decisions (geometry from the frozen generator; no re-simulation)
    from energycast.mission_intelligence import default_stations
    stations = {s["id"]: s for s in default_stations()}
    sc, route, mapping = GATE_SCOPE
    g = f[(f.scenario == sc) & (f.route == route) & (f.mapping == mapping)].copy()
    g["_idx"] = g.mission_id.str[2:].astype(int)
    geo, order_ok = {}, True
    for ds, pool in pools.items():
        for seed in X58.CFG["seeds"]:
            rng = np.random.default_rng(seed)
            o = list(rng.permutation(pool))
            geo[(ds, seed)] = {fl: [float(rng.uniform(*H_GEOMETRY[0])), float(rng.uniform(*H_GEOMETRY[1]))] for fl in pool}
            order_ok &= [str(x) for x in o[:len(order[(sc, ds, mapping, seed)])]] == order[(sc, ds, mapping, seed)]
    truths, rows = {}, []
    for (ep, pol), gg in g.sort_values("_idx").groupby(["episode", "policy"], sort=False):
        r0 = gg.iloc[0]
        pos = {k: list(v) for k, v in geo[(r0.dataset, int(r0.seed))].items()}
        ms = missions[(sc, r0.dataset, mapping, int(r0.seed))]
        for r in gg[gg.assigned].itertuples(index=False):
            fl, t, st = r.flight_id, int(r.origin_s), stations[r.station_id]
            go, stay, back = X58.legs(ms[r.mission_id], pos[fl], st)
            if (fl, t) not in truths:
                truths[(fl, t)] = X58.Truth(frames[fl], t)
            tr = truths[(fl, t)]
            dur = tr.duration(route, go, stay, back)
            resp = X58.path_time(tr.cs, tr.s, 0.0, go)
            rows.append(dict(episode=ep, policy=pol, dataset=r.dataset, mission_type=r.mission_type, origin_s=t, flight_id=fl,
                             truth_evaluable=r.truth_evaluable, go_m=go, stay_s=stay, back_m=back, recorded_path_after_origin_m=float(tr.cs[-1]),
                             recorded_span_after_origin_s=len(tr.s), dur_re=np.nan if dur is None else dur, resp_re=np.nan if resp is None else resp,
                             dur_stored=r.true_duration_s, resp_stored=r.true_response_s))
            pos[fl] = list(st["xy_m"])
    t = pd.DataFrame(rows)

    def same(a, b):
        return ((a - b).abs() <= 1e-6) | (a.isna() & b.isna())
    recheck = dict(scope="/".join(GATE_SCOPE) + " (all mission types, all policies, assigned rows)", assigned_rows=len(t),
                   generator_order_matches_manifest=bool(order_ok),
                   true_duration_mismatches=int((~same(t.dur_re, t.dur_stored)).sum()),
                   true_response_mismatches=int((~same(t.resp_re, t.resp_stored)).sum()))
    pt = t[t.mission_type.isin(PRIMARY_TYPES)]
    by = []
    for (pol, ds, ev), q in pd.concat([pt.assign(policy="ALL_POLICIES"), pt]).groupby(["policy", "dataset", "truth_evaluable"]):
        need = q.go_m + q.back_m
        by.append(dict(policy=pol, dataset=ds, model_direction=direction_of(GATE_SCOPE[2], ds), truth_evaluable=bool(ev), assignments=len(q),
                       median_go_plus_back_m=float(need.median()), median_recorded_path_after_origin_m=float(q.recorded_path_after_origin_m.median()),
                       median_recorded_span_after_origin_s=float(q.recorded_span_after_origin_s.median()),
                       recorded_path_shorter_than_go_plus_back=int((q.recorded_path_after_origin_m < need).sum()),
                       go_leg_not_reached=int(q.resp_re.isna().sum()),
                       recorded_path_after_origin_m_range=[float(q.recorded_path_after_origin_m.min()), float(q.recorded_path_after_origin_m.max())]))
    return dict(state_inventory_check=inv_check, available_agents_mismatches=int(mism), recordings=rec, truth_recheck=recheck,
                route_vs_recording_primary_gate_scope=by), cause


# ---------------------------------------------------------------- tables
def flow_table(prim, fl, cause):
    groups = []
    for (sc, rt, mp, pol), idx in prim.groupby(SCOPE + ["policy"]).groups.items():
        groups.append(((sc, rt, mp, pol, "ALL"), idx))
        sub = prim.loc[idx]
        for ds, idx2 in sub.groupby("dataset").groups.items():
            groups.append(((sc, rt, mp, pol, ds), idx2))
    times = sorted(prim.origin_s.unique())
    rows, legend = [], {}
    for (sc, rt, mp, pol, ds), idx in groups:
        x = fl.loc[idx]
        n = int(len(x))
        eps = prim.loc[idx, "episode"]
        evep = prim.loc[idx][x.truth_evaluable].episode.nunique()
        base = dict(scenario=sc, route=rt, mapping=mp, gate_scope=(sc, rt, mp) == GATE_SCOPE, policy=pol,
                    fleet=ds, model_direction=direction_of(mp, ds) if ds != "ALL" else "ALL")

        def add(step, reason, count, role, source="records", note="", unit="requests", denom=n):
            rows.append(dict(base, step=step, reason=reason, role=role, unit=unit, count=count,
                             share_of_requests=(count / denom if (count is not None and denom) else None), source=source))
            generic = reason.split("@")[0] + ("@t" if "@" in reason else "")
            legend.setdefault(generic, dict(step=step.split(".t")[0], role=role, unit=unit, source=source, note=note))
        add("0", "total_requests", n, "total")
        add("1", "no_available_uav", int(x.no_available_uav.sum()), "partition", note="available_agents == 0 (no agent with a valid V4/V5 input state at t)")
        for t in times:
            add(f"1.t{t}", f"no_available_uav@t={t}s", int(x[f"no_available_uav@t={t}"].sum()), "sub-split of 1")
        if cause is not None:
            c = cause.loc[idx].dropna()
            for k, v in c.value_counts().items():
                kind = k.replace("every_agent_", "")
                tel = "invalid telemetry" if kind in INVALID_TELEMETRY else "not telemetry"
                add("1.c", f"no_available_uav|{k}", int(v), "sub-split of 1", source="recordings+manifest",
                    note=f"first failing availability check of every fleet agent ({tel})")
        add("2", "policy_rejection", int(x.policy_rejection.sum()), "partition",
            note="unassigned with >=1 available agent: NO_FEASIBLE_CANDIDATE (busy, unavailable route, insufficient budget/reserve or deadline); sub-cause not recorded")
        add("2.a", "policy_rejection|false_rejection", int(x.false_rejection.sum()), "annotation of 2",
            note="an available non-busy agent had a truly feasible route (reserve and deadline) under the same route assumption")
        for t in times:
            add(f"2.t{t}", f"policy_rejection@t={t}s", int(x[f"policy_rejection@t={t}"].sum()), "sub-split of 2")
        add("3", "abstention", None, "not recorded", source="not_recorded",
            note="no abstention path in the simulator; EXP63 abstention flags are computed in build_states_v6 but not used; engine refusals are in 2")
        inv = None
        if cause is not None:
            inv = int(cause.loc[idx].dropna().map(lambda k: k.startswith("every_agent_") and k[12:] in INVALID_TELEMETRY).sum())
        add("4", "invalid_telemetry", inv, "subset of 1" if inv is not None else "not recorded",
            source="recordings+manifest" if inv is not None else "not_recorded",
            note="no request-level code; agents failing the input-quality rule (incomplete/non-finite 30-s window, power-prefix gap, power < 1 W) are removed before ranking, so such requests are inside 1; counted here when every fleet agent failed such a check (mixed causes: see 1.c)")
        add("5", "out_of_support_route", None, "not recorded", source="not_recorded", note="never an exclusion; see 5.a")
        add("5.a", "assigned_plan_longer_than_60s", int(x.plan_over_60s.sum()), "annotation of 6",
            note="planned duration > 60 s: the plan extrapolates the 60-s mean forecasts (kept, not excluded)")
        add("6", "assigned", int(x.assigned.sum()), "aggregate")
        for t in times:
            add(f"6.t{t}", f"assigned@t={t}s", int(x[f"assigned@t={t}"].sum()), "sub-split of 6")
        add("7", "censored", int(x.censored.sum()), "aggregate", note="assigned, truth not observable")
        add("7.a", "censored|path_not_reached", int(x.censored_path_not_reached.sum()), "partition",
            note="true_duration_s missing: the recorded horizontal path after t ends (recording end or speed gap) before go + stay + back")
        add("7.b", "censored|power_gap", int(x.censored_power_gap.sum()), "partition",
            note="true duration found but the recorded power over it is missing/negative")
        add("8", "truth_evaluable", int(x.truth_evaluable.sum()), "aggregate")
        for t in times:
            add(f"8.t{t}", f"truth_evaluable@t={t}s", int(x[f"truth_evaluable@t={t}"].sum()), "sub-split of 8")
        add("9", "reserve_violation", int(x.violation.sum()), "partition", note="remaining - true cost - reserve < 0")
        add("9.a", "reserve_violation|interruption", int(x.interruption.sum()), "annotation of 9", note="remaining - true cost < 0")
        add("10", "no_violation_completed", int(x.non_violation.sum()), "partition", note="equals 'completed'")
        add("10.a", "completed|true_deadline_missed", int(x.deadline_missed_completed.sum()), "annotation of 10",
            note="completed although t + true duration > deadline (deadline not part of completion)")
        add("11", "other_unmapped", int(x.other_unmapped.sum()), "partition", note="rows outside 1/2/7/8 (expected 0)")
        add("11.a", "check|violation_outside_evaluable", int(x.violation_outside_evaluable.sum()), "check", note="expected 0")
        add("11.b", "check|evaluable_but_unassigned", int(x.evaluable_unassigned.sum()), "check", note="expected 0")
        add("11.c", "check|completed_minus_no_violation", int(x.completed.sum() - x.non_violation.sum()), "check", note="expected 0")
        ne = int(eps.nunique())
        add("12", "episodes", ne, "total", unit="episodes", denom=ne)
        add("12.a", "episodes_without_evaluable_assignment", ne - int(evep), "excluded from macro/paired violation estimators", unit="episodes",
            denom=ne, note="per-episode violation rate undefined (NaN) and dropped")
    out = pd.DataFrame(rows)
    out["count"] = out["count"].astype("Int64")
    parts = out[out.role == "partition"].groupby(SCOPE + ["policy", "fleet"])["count"].sum()
    tot = out[out.reason == "total_requests"].set_index(SCOPE + ["policy", "fleet"])["count"]
    legend["@t"] = dict(note="suffix @t=<s>: the same count restricted to requests arriving at origin t (mission index = (t - 29) / 30)")
    legend["sources"] = dict(records="mission_decisions.csv.gz", **{"recordings+manifest": "recorded test flights + scenario_manifest fleets, "
                             "EXP58 availability rule (first failing check: recording_ended, window_incomplete, power_prefix_gap, power_below_1W)",
                             "not_recorded": "no such code in the EXP66 records"})
    return out, int((parts != tot.loc[parts.index]).sum()), legend


def estimator_table(fl, prim, epp):
    rows = []
    for (sc, rt, mp, pol), idx in prim.groupby(SCOPE + ["policy"]).groups.items():
        sets = [("ALL", idx)] + list(prim.loc[idx].groupby("dataset").groups.items())
        for ds, ix in sets:
            x = fl.loc[ix]
            e = epp[(epp.scenario == sc) & (epp.route == rt) & (epp.mapping == mp) & (epp.policy == pol)]
            if ds != "ALL":
                e = e[e.dataset == ds]
            n, a, ev, v, c = len(x), int(x.assigned.sum()), int(x.truth_evaluable.sum()), int(x.violation.sum()), int(x.completed.sum())
            rows.append(dict(scenario=sc, route=rt, mapping=mp, gate_scope=(sc, rt, mp) == GATE_SCOPE, policy=pol, fleet=ds,
                             model_direction=direction_of(mp, ds) if ds != "ALL" else "ALL", requests=n, episodes=len(e),
                             no_available_uav=int(x.no_available_uav.sum()), policy_rejection=int(x.policy_rejection.sum()), assigned=a,
                             assignment_rate=a / n, censored=int(x.censored.sum()), evaluable=ev, evaluable_per_request=ev / n, violations=v,
                             pooled_rate=v / ev if ev else np.nan, episodes_with_evaluable=int(e[VIOL].notna().sum()),
                             macro_episode_rate=float(e[VIOL].mean()) if e[VIOL].notna().any() else np.nan,
                             violations_per_request=v / n, macro_violations_per_request=float(e.reserve_violations_all.mean()),
                             interruptions=int(x.interruption.sum()), completed=c, completion_definition=COMPLETION_DEFINITION,
                             completion_rate_all=c / n, completion_rate_assigned=c / a if a else np.nan,
                             completion_rate_evaluable=c / ev if ev else np.nan, macro_completion_rate_all=float(e.completion_rate_all.mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- paired difference
def recompute_bootstrap(epp, stored):
    sc, rt, mp = GATE_SCOPE
    g = epp[(epp.scenario == sc) & (epp.route == rt) & (epp.mapping == mp)]
    X58.BS = dict(X66.BS)                     # as exp66_missions.run(): EXP58 paired() reads its module-level BS
    out = []
    for pol in RUN_POLICIES:
        for ref in RUN_REFERENCES:
            if pol == ref:
                continue
            for k, mt in enumerate(METRICS):
                r = X58.paired(g, pol, ref, mt, X66.BS["seed"] + k)
                r.update(X66.paired_cluster(g, pol, ref, mt, X66.BS["cluster_seed"] + k))
                out.append(dict(scenario=sc, route=rt, mapping=mp, policy=pol, reference=ref, metric=mt, **r))
    new = pd.DataFrame(out)
    key = SCOPE + ["policy", "reference", "metric"]
    m = new.merge(stored, on=key, suffixes=("", "_stored"), how="left", indicator=True)
    cols = ["episodes", "mean_difference", "ci95_low", "ci95_high", "clusters", "cluster_ci95_low", "cluster_ci95_high"]
    diff = {c: float(np.nanmax(np.abs(m[c].astype(float) - m[f"{c}_stored"].astype(float)))) for c in cols}
    return new, dict(rows_recomputed=len(new), rows_matched=int((m["_merge"] == "both").sum()), max_abs_difference=diff,
                     identical=bool((m["_merge"] == "both").all() and max(diff.values()) <= 1e-12))


def reconcile(epp, fl, prim, boot, cand, ref):
    sc, rt, mp = GATE_SCOPE
    g = epp[(epp.scenario == sc) & (epp.route == rt) & (epp.mapping == mp)]
    a = g[g.policy == cand].set_index("episode")
    b = g[g.policy == ref].set_index("episode")
    for e in (a, b):
        e["viol_n"] = (e.reserve_violations_all * e.requests).round().astype(int)
    d = (a[VIOL] - b[VIOL]).dropna()
    pairs = d.index
    k = METRICS.index(VIOL)
    rec = boot[(boot.policy == cand) & (boot.reference == ref) & (boot.metric == VIOL)].iloc[0]
    sel = (prim.scenario == sc) & (prim.route == rt) & (prim.mapping == mp)

    def pooled(pol):
        x = fl[sel & (prim.policy == pol)]
        return int(x.violation.sum()), int(x.truth_evaluable.sum())
    (vc, ec), (vr, er) = pooled(cand), pooled(ref)
    a_only = a.index[a[VIOL].notna() & b[VIOL].reindex(a.index).isna()]
    b_only = b.index[b[VIOL].notna() & a[VIOL].reindex(b.index).isna()]

    def block(e, idx):
        return dict(episodes=len(idx), evaluable=int(e.loc[idx, "evaluable_assignments"].sum()), violations=int(e.loc[idx, "viol_n"].sum()))
    pa, pb = block(a, pairs), block(b, pairs)
    steps = [
        dict(step="A pooled over each policy's own evaluable assignments (manuscript rates)", candidate=vc / ec, reference=vr / er,
             candidate_counts=f"{vc}/{ec}", reference_counts=f"{vr}/{er}", difference=vc / ec - vr / er),
        dict(step="B macro over each policy's own episodes with >=1 evaluable assignment", candidate=float(a[VIOL].mean()),
             reference=float(b[VIOL].mean()), candidate_episodes=int(a[VIOL].notna().sum()), reference_episodes=int(b[VIOL].notna().sum()),
             difference=float(a[VIOL].mean() - b[VIOL].mean())),
        dict(step="C pooled over the paired episodes only", candidate=pa["violations"] / pa["evaluable"], reference=pb["violations"] / pb["evaluable"],
             candidate_counts=f"{pa['violations']}/{pa['evaluable']}", reference_counts=f"{pb['violations']}/{pb['evaluable']}",
             difference=pa["violations"] / pa["evaluable"] - pb["violations"] / pb["evaluable"]),
        dict(step="D macro over the paired episodes = mean paired episode difference (the gate statistic)", candidate=float(a.loc[pairs, VIOL].mean()),
             reference=float(b.loc[pairs, VIOL].mean()), candidate_sum_of_episode_rates=float(a.loc[pairs, VIOL].sum()),
             reference_sum_of_episode_rates=float(b.loc[pairs, VIOL].sum()), episodes=len(pairs), difference=float(d.mean())),
    ]
    return dict(
        candidate=cand, reference=ref, metric=VIOL,
        paired_recomputed=dict(episodes=int(rec.episodes), mean_difference=rec.mean_difference, ci95=[rec.ci95_low, rec.ci95_high],
                               bootstrap_seed=X66.BS["seed"] + k, clusters=int(rec.clusters), cluster_ci95=[rec.cluster_ci95_low, rec.cluster_ci95_high],
                               cluster_seed=X66.BS["cluster_seed"] + k),
        per_episode_difference_counts={f"{v:+g}": int(c) for v, c in d.value_counts().sort_index().items()},
        excluded_from_pairing=dict(candidate_only=block(a, a_only), reference_only=block(b, b_only),
                                   neither=int(len(a) - len(pairs) - len(a_only) - len(b_only))),
        paired_episodes=dict(candidate=pa, reference=pb,
                             episodes_with_2plus_evaluable_candidate=int((a.loc[pairs, "evaluable_assignments"] >= 2).sum()),
                             episodes_with_2plus_evaluable_reference=int((b.loc[pairs, "evaluable_assignments"] >= 2).sum())),
        estimator_ladder=steps,
        sign_flip=bool(np.sign(steps[0]["difference"]) != np.sign(steps[3]["difference"])),
    )


# ---------------------------------------------------------------- reserve accounting
def reserve_checks(f):
    ev = f[f.assigned & f.truth_evaluable].copy()
    reserve = ev.initial_budget_wh * RESERVE_FRACTION
    rem = ev.remaining_after_wh + ev.true_energy_wh                  # = budget - recorded prefix x multiplier at assignment
    planner = ev[~ev.policy.isin(X58.CONTROLS)]
    rp = (planner.remaining_after_wh + planner.true_energy_wh)
    res_p = planner.initial_budget_wh * RESERVE_FRACTION
    margin = rp - planner.planned_energy_wh - res_p
    a = f[f.assigned & (f.planned_duration_s > 0)]
    implied = a.planned_energy_wh * 3600 / a.planned_duration_s
    grp = implied.groupby([a.dataset, a.mapping, a.policy, a.flight_id, a.origin_s])
    spread = (grp.max() - grp.min()) / grp.mean().abs()
    remg = rem.groupby([ev.dataset, ev.flight_id, ev.origin_s, ev.initial_budget_wh, ev.scenario_multiplier])
    sc, rt, mp = GATE_SCOPE
    g = f[(f.scenario == sc) & (f.route == rt) & (f.mapping == mp) & f.assigned].sort_values(["episode", "policy", "origin_s"])
    re = dict(controls=dict(reassignments=0, previous_true_route_still_running=0, previous_censored=0),
              planners=dict(reassignments=0, previous_true_route_still_running=0, previous_censored=0))
    for (ep, pol, fl), q in g.groupby(["episode", "policy", "flight_id"]):
        kind = "controls" if pol in X58.CONTROLS else "planners"
        t, td = q.origin_s.to_numpy(), q.true_duration_s.to_numpy()
        for i in range(1, len(q)):
            re[kind]["reassignments"] += 1
            if np.isnan(td[i - 1]):
                re[kind]["previous_censored"] += 1
            elif t[i] < t[i - 1] + td[i - 1]:
                re[kind]["previous_true_route_still_running"] += 1
    s58, s66 = PROJECT / "scripts/v5/exp58_missions.py", PROJECT / "scripts/v6/exp66_missions.py"
    eng = PROJECT / "src/energycast/mission_intelligence.py"
    return dict(
        code=dict(
            reserve_definition=where(s58, 'reserve = budget * CFG["reserve_fraction"]'),
            remaining_from_recorded_prefix=where(s58, 'remaining_wh=budget - st["spent_wh"] * mult'),
            prefix_rule="energycast_v5.inference.prefix_spent_wh: recorded power since recording start (right rectangles from t=1)",
            planning_energy=where(eng, "energy=p*total/3600"),
            planning_margin_single_reserve=where(eng, "margin=agent['remaining_wh']-energy-reserve"),
            truth_left=where(s58, 'left = ag["remaining_wh"] - cost'),
            truth_violation_single_reserve=where(s58, "reserve_violation=left - reserve < 0"),
            busy_rule_planned_duration=where(s58, 'busy[f] = t + ch["total_duration_s"]'),
            v6_forecasting_power=where(s66, 'power["P_V6"].mean(1)'),
            v6_adaptive_power=where(s66, "traj[(rm, P)][:, :60].mean(1)"),
            finding=("The reserve (10% of the declared initial budget) is subtracted once: in planning (margin = remaining - P*T/3600 - reserve) "
                     "and in truth (violation iff remaining - true cost - reserve < 0). Remaining energy at each request is the declared budget minus "
                     "the recorded prefix energy of the replayed flight (x multiplier); it is never decremented by forecasts or by earlier simulated "
                     "missions. Planned energy is one 60-s mean power (a single forecast issued at t) times the planned duration; rolling or "
                     "overlapping forecasts are never summed as consumption. Caveat: the busy rule uses the planned duration, so an agent can be "
                     "re-assigned while its previous true route is still running; each decision is then scored independently on the same recorded trace.")),
        records=dict(
            evaluable_rows=len(ev),
            violation_mismatch_single_reserve=int(((ev.remaining_after_wh - reserve < 0) != ev.reserve_violation).sum()),
            violation_mismatch_if_reserve_doubled=int(((ev.remaining_after_wh - 2 * reserve < 0) != ev.reserve_violation).sum()),
            completed_mismatch=int((ev.completed != ~ev.reserve_violation).sum()),
            interruption_mismatch=int(((ev.remaining_after_wh < 0) != ev.interruption).sum()),
            planner_evaluable_assignments=len(planner),
            planner_negative_margin_single_reserve=int((margin < -1e-9).sum()),
            planner_margin_between_0_and_one_reserve=int(((margin >= -1e-9) & (margin < res_p)).sum()),
            note_planner_margin="assignments with 0 <= remaining - planned energy - reserve < reserve would have been refused under a double reserve",
            implied_planning_power_groups=int(len(spread)), implied_planning_power_max_relative_spread=float(spread.max()),
            note_implied_power="planned_energy*3600/planned_duration per (dataset, mapping, policy, flight, origin) across all episodes, routes and scenarios: "
                               "constant, so planned energy = one mean power x duration (no accumulation of overlapping forecasts)",
            remaining_at_assignment_groups=int(remg.ngroups),
            remaining_at_assignment_max_range_wh=float((remg.max() - remg.min()).max()),
            note_remaining="remaining at assignment (remaining_after + true energy) per (dataset, flight, origin, budget, multiplier) is identical "
                           "across policies and assignment histories: earlier simulated missions are not deducted",
            gate_scope_reassignments_same_flight=re))


# ---------------------------------------------------------------- findings (text built from computed values only)
def findings(est, flow, recon, traces, cand):
    out = []
    gs = est[est.gate_scope & (est.fleet == "ALL")].set_index("policy")
    fq = flow[flow.gate_scope & (flow.policy == cand)]

    def c(fleet, reason):
        v = fq[(fq.fleet == fleet) & (fq.reason == reason)]["count"]
        return int(v.iloc[0]) if len(v) and pd.notna(v.iloc[0]) else 0
    out.append(f"{cand} (gate scope): {c('ALL', 'total_requests')} requests -> {c('ALL', 'no_available_uav')} no available UAV "
               f"(AMOVFLY {c('AMOVFLY', 'no_available_uav')}, M100D {c('M100D', 'no_available_uav')}) -> {c('ALL', 'policy_rejection')} policy "
               f"rejections -> {c('ALL', 'assigned')} assigned -> {c('ALL', 'censored')} censored (M100D {c('M100D', 'censored')}; path not reached "
               f"{c('ALL', 'censored|path_not_reached')}) -> {c('ALL', 'truth_evaluable')} truth-evaluable (AMOVFLY {c('AMOVFLY', 'truth_evaluable')}) "
               f"-> {c('ALL', 'reserve_violation')} violations, {c('ALL', 'no_violation_completed')} completed; other {c('ALL', 'other_unmapped')}.")
    rates = "; ".join(f"{p} {int(r.violations)}/{int(r.evaluable)} = {r.pooled_rate:.4f}" for p, r in gs.iterrows()
                      if p in ("MovingAverage", "V4_frozen", "CurrentPower_ConstantSpeed", "Independent", "V5_method", cand))
    out.append(f"Pooled violation rates over evaluable assignments: {rates}.")
    for r in recon:
        a, d = r["estimator_ladder"][0], r["estimator_ladder"][3]
        p = r["paired_recomputed"]
        out.append(f"{cand} - {r['reference']}: difference of pooled rates {a['difference']:+.4f} ({a['candidate_counts']} vs {a['reference_counts']}); "
                   f"gate statistic = mean of {p['episodes']} paired per-episode rate differences {d['difference']:+.4f} "
                   f"(d_e counts {r['per_episode_difference_counts']}), 95% CI [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], cluster CI over "
                   f"{p['clusters']} clusters [{p['cluster_ci95'][0]:+.4f}, {p['cluster_ci95'][1]:+.4f}]; excluded episodes: candidate-only "
                   f"{r['excluded_from_pairing']['candidate_only']}, reference-only {r['excluded_from_pairing']['reference_only']}; "
                   f"sign differs from the pooled difference: {r['sign_flip']}.")
    if traces.get("status") == "computed":
        rec = traces["recordings"]
        for ds, x in rec.items():
            out.append(f"{ds} test recordings: {x['test_flights']} flights, length {x['recording_length_s']['min']}-{x['recording_length_s']['max']} s "
                       f"(median {x['recording_length_s']['median']:.0f}); power gap in the first 3 s: {x['flights_with_power_gap_in_first_3_s']}; "
                       f"available by request time {x['available_flights_by_request_time']}; non-finite input channel at row 0: "
                       f"{ {k: v for k, v in x['nonfinite_at_row0'].items() if v} }.")
        for b in traces["route_vs_recording_primary_gate_scope"]:
            if b["policy"] == "ALL_POLICIES":
                out.append(f"Gate-scope primary assignments, {b['dataset']} fleet ({b['model_direction']} models), truth_evaluable={b['truth_evaluable']}: "
                           f"n={b['assignments']}, median go+back {b['median_go_plus_back_m']:.0f} m vs median recorded path after origin "
                           f"{b['median_recorded_path_after_origin_m']:.0f} m over {b['median_recorded_span_after_origin_s']:.0f} s; recorded path shorter "
                           f"than go+back in {b['recorded_path_shorter_than_go_plus_back']}.")
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="write here instead of results/EXP75_mission_audit (no run log)")
    ap.add_argument("--suffix", default="", help="result_dir suffix for a rerun")
    ap.add_argument("--no-traces", action="store_true", help="skip the read-only recording evidence")
    args = ap.parse_args()
    out = args.out if args.out else result_dir("EXP75", args.suffix)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "reason_coded_flow.csv").exists():
        raise SystemExit(f"{out} already holds an audit; use --suffix for a rerun")
    log = None if args.out else RunLog("EXP75-mission-denominators", Path(__file__), note="EXP66 denominator and estimator audit")
    try:
        missing = [k for k, p in FILES.items() if not p.exists()]
        if "decisions" in missing:
            raise SystemExit(f"NOT FOUND: {FILES['decisions']}")
        f, prim = load_primary()
        fl = flags(prim)
        cause, traces = None, dict(status="skipped (--no-traces)")
        if not args.no_traces:
            try:
                pools, frames = load_traces()
                traces, cause = trace_evidence(f, prim, pools, frames)
                traces["status"] = "computed"
            except Exception as error:  # evidence only; the record-based outputs do not depend on it
                traces = dict(status=f"NOT AVAILABLE: {error!r}")

        flow, partition_errors, legend = flow_table(prim, fl, cause)
        flow.to_csv(out / "reason_coded_flow.csv", index=False)

        prim["cluster"] = prim.dataset + ":" + prim.seed.astype(str)
        epp = X58.episode_metrics(prim, KEYS)                          # exactly as exp66_missions.run()
        epp["cluster"] = epp.dataset + ":" + epp.episode.str.split(":").str[3]
        ep_check = "NOT FOUND"
        if FILES["episode_metrics"].exists():
            st = pd.read_csv(FILES["episode_metrics"])
            mm = epp.merge(st, on=KEYS, suffixes=("", "_stored"))
            num = [c for c in METRICS + ["requests", "assigned", "evaluable_assignments", "censored_assignments"]]
            ep_check = dict(rows_recomputed=len(epp), rows_stored=len(st), rows_matched=len(mm),
                            max_abs_difference={c: float(np.nanmax(np.abs(mm[c].astype(float) - mm[f"{c}_stored"].astype(float)))) for c in num},
                            nan_pattern_identical=bool(all((mm[c].isna() == mm[f"{c}_stored"].isna()).all() for c in num)))
        est = estimator_table(fl, prim, epp)
        est.to_csv(out / "violation_estimators.csv", index=False)

        stored = pd.read_csv(FILES["bootstrap"]) if FILES["bootstrap"].exists() else pd.DataFrame(columns=SCOPE + ["policy", "reference", "metric"])
        boot, boot_check = recompute_bootstrap(epp, stored)
        gate = json.loads(FILES["gate"].read_text(encoding="utf-8")) if FILES["gate"].exists() else None
        cand = gate["candidate"] if gate else "V6_adaptive"
        recon = [reconcile(epp, fl, prim, boot, cand, ref) for ref in RUN_REFERENCES]
        gate_check = "NOT FOUND"
        if gate:
            gate_check = {}
            for ref, v in gate["references"].items():
                r = boot[(boot.policy == cand) & (boot.reference == ref) & (boot.metric == VIOL)].iloc[0]
                gate_check[ref] = dict(stored=v["violation_difference"], recomputed=r.mean_difference,
                                       match=abs(v["violation_difference"] - r.mean_difference) <= 1e-12,
                                       stored_ci95=v["violation_ci95"], recomputed_ci95=[r.ci95_low, r.ci95_high],
                                       stored_cluster_ci95=v.get("violation_cluster_ci95"), recomputed_cluster_ci95=[r.cluster_ci95_low, r.cluster_ci95_high],
                                       clusters_used=int(r.clusters))

        gs = est[est.gate_scope & (est.fleet == "ALL")].set_index("policy")
        leads = {lab: dict(reported=val, policies_matching_pooled_rate=[p for p in gs.index if round(gs.loc[p, "pooled_rate"], 2 if lab.endswith("(approx.)") else 3) == val],
                           pooled_rates={p: f"{int(gs.loc[p, 'violations'])}/{int(gs.loc[p, 'evaluable'])} = {gs.loc[p, 'pooled_rate']:.4f}"
                                         for p in gs.index if abs(gs.loc[p, "pooled_rate"] - val) < 0.03})
                 for lab, val in REPORTED_LEADS.items()}
        ident = None
        if cand == "V6_adaptive" and "V6_forecasting" in set(f.policy):
            x = f[f.policy == "V6_adaptive"].drop(columns=["policy", "decision_ms"]).reset_index(drop=True)
            y = f[f.policy == "V6_forecasting"].drop(columns=["policy", "decision_ms"]).reset_index(drop=True)
            ident = bool(((x == y) | (x.isna() & y.isna())).all().all())

        gsc = (prim.scenario == GATE_SCOPE[0]) & (prim.route == GATE_SCOPE[1]) & (prim.mapping == GATE_SCOPE[2])
        dirs = {}
        for pol, q in prim[gsc].groupby("policy"):
            dirs[pol] = {ds: dict(model_direction=direction_of(GATE_SCOPE[2], ds), assigned=int(fl.loc[qq.index, "assigned"].sum()),
                                  evaluable=int(fl.loc[qq.index, "truth_evaluable"].sum()), censored=int(fl.loc[qq.index, "censored"].sum()),
                                  censored_path_not_reached=int(fl.loc[qq.index, "censored_path_not_reached"].sum()),
                                  no_available_uav=int(fl.loc[qq.index, "no_available_uav"].sum()))
                         for ds, qq in q.groupby("dataset")}
        ctrl = prim[gsc & prim.policy.isin(X58.CONTROLS) & fl.truth_evaluable]
        ctrl_rem = (ctrl.remaining_after_wh + ctrl.true_energy_wh).groupby([ctrl.dataset, ctrl.origin_s, ctrl.initial_budget_wh]).describe()[["count", "min", "50%", "max"]]
        plan_asg = prim[gsc & ~prim.policy.isin(X58.CONTROLS) & prim.assigned].groupby(["dataset", "origin_s", "initial_budget_wh"]).size()

        result = dict(
            created_utc=utc_now(), experiment="EXP75_mission_audit", source_experiment="EXP66_robust_mission_decisions",
            inputs={k: dict(path=p.relative_to(PROJECT).as_posix(), sha256=sha256(p) if p.exists() else "NOT FOUND") for k, p in FILES.items()},
            gate_scope=dict(scenario=GATE_SCOPE[0], route=GATE_SCOPE[1], mapping=GATE_SCOPE[2], mission_types=PRIMARY_TYPES,
                            requests_per_policy=int(gsc.sum() / prim[gsc].policy.nunique())),
            reported_leads_matched=leads,
            policy_labels=dict(
                V4_frozen="EXP19 frozen point power + observed v(t) held constant (V4 range assumption); the manuscript's 'V4' reference",
                CurrentPower_ConstantSpeed="current observed power + observed v(t) held constant",
                Independent="EXP53 D_power_only power + EXP53 E_speed_only speed",
                V5_method="Gate E V5 arm: D_power_only power + Downstream speed (configs/v5/EXP58, results/EXP55 gate_E)",
                V6_adaptive="EXP63 frozen range method A1_global = the selected V6 forecaster (identical to V6_forecasting)"),
            v6_adaptive_identical_to_v6_forecasting=ident,
            estimator_definition=dict(
                pooled_rate="sum of violations / sum of truth-evaluable assignments over all episodes of the scope (each assignment weighs 1)",
                macro_episode_rate="mean over episodes with >=1 truth-evaluable assignment of (episode violations / episode evaluable assignments); "
                                   "exp58_missions.episode_metrics column reserve_violation_rate_evaluable",
                paired_difference=("exp58_missions.paired: for each matched episode (scenario x route x mapping x dataset x seed x fleet x budget x "
                                   "multiplier) d_e = rate_e(candidate) - rate_e(reference); episodes where either rate is undefined are dropped; "
                                   "statistic = unweighted mean of d_e. Sign: candidate minus reference, > 0 means the candidate violated the reserve "
                                   f"MORE often. 95% CI: 2.5/97.5 percentiles of {X66.BS['replicates']} means of d_e resampled with replacement "
                                   f"(unit: paired episode), numpy default_rng({X66.BS['seed']} + metric index {METRICS.index(VIOL)} = "
                                   f"{X66.BS['seed'] + METRICS.index(VIOL)}). Sensitivity: exp66_missions.paired_cluster resamples dataset:seed "
                                   f"clusters, default_rng({X66.BS['cluster_seed']} + {METRICS.index(VIOL)} = "
                                   f"{X66.BS['cluster_seed'] + METRICS.index(VIOL)}); only clusters with >=1 paired episode exist."),
                not_a_difference_of_pooled_percentages=True),
            verification=dict(episode_metrics_vs_stored=ep_check, bootstrap_vs_stored=boot_check, gate_I_vs_recomputed=gate_check,
                              flow_partition_errors=partition_errors,
                              missing_inputs=missing or None),
            reason_legend=legend,
            reconciliation=recon,
            direction_explanation=dict(
                mapping=X58.MAPPINGS[GATE_SCOPE[2]],
                by_policy_and_fleet=dirs,
                control_policy_remaining_budget_at_assignment_wh={f"{i[0]}/t={i[1]}/{i[2]}Wh": py(r.to_dict()) for i, r in ctrl_rem.iterrows()},
                planner_assignments_by_fleet_time_budget={f"{i[0]}/t={i[1]}/{i[2]}Wh": int(v) for i, v in plan_asg.items()},
                recordings_and_truth_recheck=traces),
            reserve_accounting=reserve_checks(f),
            unmapped_or_not_recorded_codes=[
                "policy rejection sub-cause (busy / route UNAVAILABLE: planning speed < 0.1 m/s or power < 1 W / INSUFFICIENT_BUDGET / DEADLINE_INFEASIBLE): "
                "rank_candidates status and route statuses are not stored",
                "abstention: no abstention path in the simulator (EXP63 abstention flags are not applied to decisions)",
                "invalid telemetry: no request-level code; reconstructed from the recordings and the manifest fleets as a cause of 'no available UAV'",
                "out-of-support route: not an exclusion; only the >60 s extrapolation of assigned plans is derivable (planned_duration_s > 60)"],
        )
        result["findings"] = findings(est, flow, recon, traces, cand)
        kc = boot[(boot.policy == cand) & (boot.metric == "completion_rate_all")].clusters
        kv = boot[(boot.policy == cand) & (boot.metric == VIOL)].clusters
        result["findings"].append(f"Cluster bootstrap (dataset:seed) for {cand}: violation-rate comparisons used {sorted(set(kv.astype(int)))} clusters "
                                  f"(only fleets with evaluable episodes contribute); completion-rate comparisons used {sorted(set(kc.astype(int)))}.")
        write_json(out / "paired_difference_reconciliation.json", py(result))
        summary(est, recon, result, flow)
        if log:
            log.close("completed", out.relative_to(PROJECT).as_posix(), note=f"partition errors {partition_errors}; bootstrap identical {boot_check['identical']}")
    except BaseException as error:
        if log:
            log.close("failed", note=repr(error))
        raise


def summary(est, recon, result, flow):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    g = flow[flow.gate_scope & flow.reason.isin(["total_requests", "no_available_uav", "policy_rejection", "censored", "truth_evaluable",
                                                 "reserve_violation", "no_violation_completed", "other_unmapped", "assigned"])]
    g = g.assign(count=g["count"].astype(float))
    t = g.pivot_table(index=["policy", "fleet"], columns="reason", values="count", aggfunc="sum").reindex(
        columns=["total_requests", "no_available_uav", "policy_rejection", "assigned", "censored", "truth_evaluable", "reserve_violation",
                 "no_violation_completed", "other_unmapped"])
    print("== Reason-coded flow, gate scope", "/".join(GATE_SCOPE), "(primary mission types)")
    print(t.astype("Int64").to_string())
    e = est[est.gate_scope & (est.fleet == "ALL")].set_index("policy")[
        ["requests", "assigned", "evaluable", "violations", "pooled_rate", "episodes_with_evaluable", "macro_episode_rate",
         "violations_per_request", "assignment_rate", "completion_rate_all"]]
    print("\n== Violation estimators, gate scope (all fleets)")
    print(e.round(4).to_string())
    print("\n== Reported leads -> policies")
    for k, v in result["reported_leads_matched"].items():
        print(f"  {k} {v['reported']}: {v['policies_matching_pooled_rate']}")
    print("\n== Paired difference reconciliation (candidate - reference)")
    for r in recon:
        p = r["paired_recomputed"]
        print(f"  {r['candidate']} - {r['reference']}: paired mean {p['mean_difference']:+.4f} over {p['episodes']} episodes, CI "
              f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], cluster CI [{p['cluster_ci95'][0]:+.4f}, {p['cluster_ci95'][1]:+.4f}] "
              f"({p['clusters']} clusters); d_e counts {r['per_episode_difference_counts']}; sign flip vs pooled: {r['sign_flip']}")
        for s in r["estimator_ladder"]:
            print(f"      {s['step'][:60]:<60} cand {s['candidate']:.4f}  ref {s['reference']:.4f}  diff {s['difference']:+.4f}")
        x = r["excluded_from_pairing"]
        print(f"      excluded: candidate-only {x['candidate_only']}, reference-only {x['reference_only']}")
    v = result["verification"]
    print("\n== Verification: bootstrap identical", v["bootstrap_vs_stored"]["identical"], "| flow partition errors", v["flow_partition_errors"],
          "| episode metrics", (v["episode_metrics_vs_stored"] if isinstance(v["episode_metrics_vs_stored"], str)
                                else max(v["episode_metrics_vs_stored"]["max_abs_difference"].values())))
    tr = result["direction_explanation"]["recordings_and_truth_recheck"]
    if tr.get("status") == "computed":
        print("   traces: available-agent mismatches", tr["available_agents_mismatches"], "| truth recheck", tr["truth_recheck"])
        print("   state inventory check:", tr["state_inventory_check"])
        for ds, r in tr["recordings"].items():
            print(f"   {ds}: {r['test_flights']} flights, length {r['recording_length_s']}, power gap first 3 s {r['flights_with_power_gap_in_first_3_s']}, "
                  f"ever available {r['flights_ever_available']}, available by t {r['available_flights_by_request_time']}")
        for b in tr["route_vs_recording_primary_gate_scope"]:
            if b["policy"] in ("ALL_POLICIES", "V6_adaptive"):
                print("  ", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in b.items()})
    else:
        print("   traces:", tr.get("status"))
    print("\n== Findings")
    for line in result["findings"]:
        print("  -", line)
    ra = result["reserve_accounting"]["records"]
    print("\n== Reserve accounting:", {k: v for k, v in ra.items() if not k.startswith("note")})


if __name__ == "__main__":
    sys.exit(main())
