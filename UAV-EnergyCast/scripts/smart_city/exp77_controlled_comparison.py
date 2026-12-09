"""EXP77 controlled comparison: original simulator versus corrected simulator, same historical schedule and policies.

Original: the stored EXP66 rows of scenario H_EXP58 (the frozen EXP58 simulator, re-run and reproduced row by row in
EXP66), route R_continuation. Corrected: energycast_smartcity.simulator on the same episodes (dataset, model
mapping, seed, fleet order, initial positions, the 12 EXP58 requests at 29 + 30 i s with their geometry, service,
priority and 300-s deadline, budgets, multipliers, reserve 10 %, stations S-CENTRAL/S-EAST/S-NORTH) with the same
policy inputs (60-s mean power and speed issued at the request time, now read from the causal store) and the same
V4 engine. To isolate the simulator, the corrected runs keep the V4 prefix ledger (energy since recording start),
evaluate each request once (no deferral), and disable charging and reassignment. What changes: a UAV is released
only when its replay shows the mission completed; positions move along the route instead of jumping to the
station; missions are censored on recording end or telemetry gaps. gap_mode strict is primary; locf5 is a
separate sensitivity. Nothing here is tuned; no outcome of the corrected runs selects anything.

Usage: exp77_controlled_comparison.py
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import _scpath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_smartcity.common import RESULTS, RunLog, environment, git_state, rel, result_dir, sha256, utc_now, write_json
from energycast_smartcity.episodes import DEFAULT_STATIONS, audit_row, build_sim, mission_rows, request_rows, stations_from
from energycast_smartcity.policies import StandardPolicy
from energycast_smartcity.simulator import Request

OUT = result_dir("EXP77")
HIST = {"Random": "Random", "Nearest": "Nearest", "HighestBattery": "HighestBattery", "CurrentPower_ConstantSpeed": "CurrentPower_ConstantSpeed",
        "MovingAverage": "MovingAverage", "V4_frozen": "Power_CS", "Independent": "Independent_TCNs", "Joint_CEM_Net": "CEM_Net",
        "V5_method": "Independent_EM", "V6_forecasting": "ACEM_Net"}
PRIMARY_TYPES = ("traffic", "bridge")
_FRAMES = {}


def episodes():
    import exp58_missions as X58
    from energycast_v5.motion_data import splits
    tab = splits()
    out = []
    for dataset in X58.CFG["datasets"]:
        pool = sorted(tab[(tab.dataset == dataset) & (tab.split == "test")].flight_id)
        for mapping in X58.MAPPINGS:
            direction = X58.MAPPINGS[mapping][dataset]
            for seed in X58.CFG["seeds"]:
                rng = np.random.default_rng(seed)
                order = [str(x) for x in rng.permutation(pool)]
                geometry = {f: (float(rng.uniform(600, 1100)), float(rng.uniform(600, 1000))) for f in pool}
                missions = X58.build_missions(seed)
                reqs = [dict(id=m["id"], kind=m["kind"], route_class="EXP58", arrival_s=int(m["arrival_s"]), priority=int(m["priority"]),
                             waypoints=[list(map(float, w)) for w in m["waypoints_xy_m"]], service_s=int(m["service_s"] + m["hover_s"]),
                             max_wait_s=0, deadline_s=float(m["deadline_s"])) for m in missions]
                for size in X58.CFG["fleet_sizes"]:
                    for budget in X58.CFG["initial_budgets_wh"]:
                        for mult in X58.CFG["scenario_multipliers"]:
                            ep = f"R_continuation:{mapping}:{dataset}:{seed}:{size}:{budget}:{mult}"
                            out.append(dict(episode=ep, dataset=dataset, mapping=mapping, direction=direction, seed=seed, fleet_size=size,
                                            budget=budget, multiplier=mult, flights=order[:size], positions={f: geometry[f] for f in order[:size]},
                                            requests=reqs))
    return out


def run_episode(args):
    ep, gap_mode = args
    from energycast_v5.experiment_data import frames_for
    missing = [f for f in ep["flights"] if f not in _FRAMES]
    if missing:
        _FRAMES.update(frames_for(missing))
    cfg = dict(allowance_wh=float(ep["budget"]), reserve_fraction=0.1, ledger_origin="recording_start", gap_mode=gap_mode, max_wait_s=0,
               reevaluate_s=10, monitor_s=5, rewarm_s=30, recharge_rule="none", min_useful_s=60, reassignment="none",
               power_multiplier=float(ep["multiplier"]), dispatch_delay_s=1, t_cap=20000)
    reqs, miss, aud = [], [], []
    records = {}
    for old, new in HIST.items():
        meta = dict(simulator=f"corrected_{gap_mode}", episode=ep["episode"], dataset=ep["dataset"], mapping=ep["mapping"], direction=ep["direction"],
                    seed=ep["seed"], fleet_size=ep["fleet_size"], initial_budget_wh=ep["budget"], scenario_multiplier=ep["multiplier"],
                    policy=new, historical_policy=old)
        sim = build_sim(ep["direction"], ep["flights"], _FRAMES, ep["positions"], [Request(**r) for r in ep["requests"]],
                        StandardPolicy(new, seed=ep["seed"]), cfg, stations_from(DEFAULT_STATIONS), records=records)
        sim.run()
        reqs += request_rows(sim, meta)
        miss += mission_rows(sim, meta)
        aud.append(audit_row(sim, meta))
    return reqs, miss, aud


def original_rows():
    f = pd.read_csv(RESULTS / "EXP66_robust_mission_decisions/mission_decisions.csv.gz")
    f = f[(f.scenario == "H_EXP58") & (f.route == "R_continuation") & f.policy.isin(list(HIST))].copy()
    f["policy_new"] = f.policy.map(HIST)
    return f


def summarise(reqs, miss, aud, orig):
    keys = ["simulator", "dataset", "mapping", "policy"]
    rows = []
    for scope, typ in (("all_types", None), ("primary_types", PRIMARY_TYPES)):
        r = reqs if typ is None else reqs[reqs.mission_type.isin(typ)]
        m = miss if typ is None else miss[miss.mission_type.isin(typ)]
        for k, g in r.groupby(keys):
            mm = m.set_index(keys).loc[[k]] if k in m.set_index(keys).index else m.iloc[:0]
            ev = mm[mm.truth_evaluable]
            rows.append(dict(zip(keys, k), scope=scope, requests=len(g), available_at_arrival=int((g.available_at_first > 0).sum()),
                             assigned=int(g.assigned.sum()), truth_evaluable=len(ev), censored=int((~mm.truth_evaluable).sum()),
                             completed_within_reserve=int(mm.completed_within_reserve.sum()), reserve_violations=int(ev.reserve_violation.sum()),
                             interruptions=int(ev.interrupted.sum()),
                             violation_rate_evaluable=float(ev.reserve_violation.mean()) if len(ev) else np.nan,
                             completion_rate_all_requests=float(mm.completed_within_reserve.sum() / len(g)),
                             assignment_rate=float(g.assigned.mean())))
        o = orig if typ is None else orig[orig.mission_type.isin(typ)]
        for (ds, mp, pol), g in o.groupby(["dataset", "mapping", "policy_new"]):
            a = g[g.assigned]
            ev = a[a.truth_evaluable]
            rows.append(dict(simulator="original_EXP58", dataset=ds, mapping=mp, policy=pol, scope=scope, requests=len(g),
                             available_at_arrival=int((g.available_agents > 0).sum()), assigned=len(a), truth_evaluable=len(ev),
                             censored=int((~a.truth_evaluable).sum()), completed_within_reserve=int(g.completed.sum()),
                             reserve_violations=int(ev.reserve_violation.sum()), interruptions=int(ev.interruption.sum()),
                             violation_rate_evaluable=float(ev.reserve_violation.mean()) if len(ev) else np.nan,
                             completion_rate_all_requests=float(g.completed.sum() / len(g)), assignment_rate=float(g.assigned.mean())))
    s = pd.DataFrame(rows)
    au = aud.groupby(["simulator", "dataset", "mapping", "policy"]).agg(
        unauthorised_assignments=("unauthorised_assignments", "sum"), reassigned_while_running=("reassigned_while_running", "sum"),
        ledger_max_abs_difference_wh=("ledger_max_abs_difference_wh", "max"), duplicate_rows=("duplicate_rows", "sum"),
        imputed_rows=("imputed_rows", "sum")).reset_index()
    return s.merge(au, on=["simulator", "dataset", "mapping", "policy"], how="left")


def main():
    log = RunLog("EXP77-controlled-comparison", Path(__file__))
    try:
        t0 = time.perf_counter()
        eps = episodes()
        jobs = [(e, g) for g in ("strict", "locf5") for e in eps]
        reqs, miss, aud = [], [], []
        with Pool(10) as pool:
            for i, (r, m, a) in enumerate(pool.imap(run_episode, jobs, chunksize=4)):
                reqs += r
                miss += m
                aud += a
                if i % 100 == 0:
                    print(i, len(jobs), round(time.perf_counter() - t0), flush=True)
        R, M, A = pd.DataFrame(reqs), pd.DataFrame(miss), pd.DataFrame(aud)
        R.to_csv(OUT / "controlled_requests.csv.gz", index=False)
        M.to_csv(OUT / "controlled_missions.csv.gz", index=False)
        A.to_csv(OUT / "controlled_audit.csv.gz", index=False)
        orig = original_rows()
        S = summarise(R, M, A, orig)
        S.to_csv(OUT / "controlled_comparison_summary.csv", index=False)
        hist = json.loads((RESULTS / "EXP75_mission_audit/paired_difference_reconciliation.json").read_text(encoding="utf-8"))
        write_json(OUT / "controlled_comparison_record.json", dict(
            created_utc=utc_now(), episodes=len(eps), runs=len(A), policies=HIST, gap_modes=["strict (primary)", "locf5 (sensitivity)"],
            original_source="results/EXP66_robust_mission_decisions/mission_decisions.csv.gz (scenario H_EXP58, route R_continuation)",
            original_sha256=sha256(RESULTS / "EXP66_robust_mission_decisions/mission_decisions.csv.gz"),
            historical_overlap_finding=hist.get("code", {}).get("gate_scope_reassignments_same_flight") or
            hist.get("records", {}).get("gate_scope_reassignments_same_flight"),
            corrected_unauthorised_assignments=int(A.unauthorised_assignments.sum()),
            corrected_reassigned_while_running=int(A.reassigned_while_running.sum()),
            corrected_ledger_max_abs_difference_wh=float(A.ledger_max_abs_difference_wh.max()),
            corrected_duplicate_rows=int(A.duplicate_rows.sum()), environment=environment(), git=git_state(),
            seconds=time.perf_counter() - t0))
        log.close("completed", rel(OUT), note=f"{len(A)} runs; unauthorised {int(A.unauthorised_assignments.sum())}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
