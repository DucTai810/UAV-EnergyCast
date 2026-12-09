"""EXP82 mission benchmark and EXP83 charging/reassignment runs on the EXP78 protocol (raw outputs only).

    exp82_benchmark.py exp82    main benchmark (strict), risk curves, locf5 and R_declared_nominal sensitivities
    exp82_benchmark.py exp83    reassignment (monitor_abort) and no-charging variants
Raw per-request, per-mission, per-advisory and per-run audit tables go to results/EXP82_mission_completion_risk/raw_<suite>/
(analysis: scripts/smart_city/exp82_analyse.py). Protocols: configs/smart_city/EXP78_*.json, EXP82_benchmark_protocol.json,
EXP83_charging_reassignment.json; risk factors: results/EXP81_risk_aware_mission_allocation/kappa_lock.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import _scpath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_smartcity.common import CONFIGS, RESULTS, RunLog, environment, git_state, rel, result_dir, sha256, utc_now, write_json
from energycast_smartcity.episodes import audit_row, build_sim, false_rejection, mission_rows, request_rows
from energycast_smartcity.fleet import ForecastView
from energycast_smartcity.policies import StandardPolicy
from energycast_smartcity.protocol import constants, design, generate_episode
from energycast_smartcity.risk_policy import MonitorAbort, RiskAwarePolicy
from energycast_smartcity.simulator import Request

OUT = result_dir("EXP82")
KAPPA_PATH = RESULTS / "EXP81_risk_aware_mission_allocation/kappa_lock.json"
STANDARD = {"Random": "Persistence", "Nearest": "Persistence", "HighestBattery": "Persistence", "CurrentPower_ConstantSpeed": "Persistence",
            "MovingAverage": "MovingAverage", "Power_CS": "Power_CS", "Independent_EM": "Independent_EM", "Independent_TCNs": "Independent_TCNs",
            "CEM_Net": "CEM_Net", "ACEM_Net": "ACEM_Net", "Reliability_Selected": "Reliability_Selected",
            "Conservative_Envelope": "Conservative_Envelope", "Residual_TCN": "Residual_TCN"}
RISK = {"RiskAware_Selected": ("Reliability_Selected", {}), "RiskAware_MA": ("MovingAverage", {}), "RiskAware_ACEM": ("ACEM_Net", {}),
        "RiskAware_Selected_validated_only": ("Reliability_Selected", dict(validated_only=True)),
        "RiskAware_Selected_abstain": ("Reliability_Selected", dict(abstain_on_flags=True)),
        "PowerCS_Upper90": ("Power_CS", dict(variant="upper90"))}
MAIN = list(STANDARD) + list(RISK)
CURVE_Q = (0.5, 0.7, 0.8, 0.95, 0.99)          # q = 0.9 is the main run
SENS = ["Random", "Nearest", "HighestBattery", "CurrentPower_ConstantSpeed", "MovingAverage", "Power_CS", "Independent_EM", "CEM_Net",
        "ACEM_Net", "Reliability_Selected", "RiskAware_Selected", "RiskAware_MA"]
EXP83_POL = ["MovingAverage", "Power_CS", "ACEM_Net", "Reliability_Selected", "RiskAware_Selected", "RiskAware_MA"]
_CACHE = dict(direction=None, records={}, frames={})


class DeclaredSpeedView(ForecastView):
    """R_declared_nominal: planners use the declared speed v_ref with their own issued power."""

    def __init__(self, base, v):
        self.records, self._means, self.v, self.base = base.records, base._means, float(v), base

    def means(self, u, method):
        f = self.base.means(u, method)
        return None if f is None else (f[0], self.v)

    def at(self, u, method):
        f = self.base.at(u, method)
        return None if f is None else (f[0], np.full(60, self.v))


def make_policy(name, direction, kappa, q="0.9"):
    k = json.loads(KAPPA_PATH.read_text(encoding="utf-8")) if kappa is None else kappa
    if name in STANDARD:
        return StandardPolicy(name, method=STANDARD[name])
    base, opts = RISK[name]
    if opts.get("variant") == "upper90":
        return RiskAwarePolicy(name, base, {"validated": 1.0, "extrapolated": 1.0}, k["t_norm_s"][direction], **opts)
    kap = {c: k["kappa"][direction][base][c][q] for c in ("validated", "extrapolated")}
    return RiskAwarePolicy(name, base, kap, k["t_norm_s"][direction], **opts)


def run_job(job):
    ep, beta, name, q, gap, route, reassign, recharge, suite = job
    from energycast_v5.experiment_data import frames_for
    d = ep["direction"]
    if _CACHE["direction"] != d:
        _CACHE.update(direction=d, records={})
    miss = [f for f in ep["flights"] if f not in _CACHE["frames"]]
    if miss:
        _CACHE["frames"].update(frames_for(miss))
    c = constants()
    ds = ep["fleet_dataset"]
    v_ref = c["datasets"][ds]["v_ref_mps"]
    kappa = json.loads(KAPPA_PATH.read_text(encoding="utf-8"))
    pol = make_policy(name, d, kappa, q)
    cfg = dict(allowance_wh=float(c["datasets"][ds]["allowance_wh"][str(beta)]), reserve_fraction=0.1, ledger_origin="activation", gap_mode=gap,
               max_wait_s=60, reevaluate_s=10, monitor_s=5, rewarm_s=30, recharge_rule=recharge, min_useful_s=60, reassignment=reassign,
               power_multiplier=1.0, t_cap=20000, route_speed_mps=v_ref if route == "R_declared_nominal" else None)
    from energycast_smartcity.episodes import stations_from
    rp = None
    if reassign == "monitor_abort":
        rp = MonitorAbort(pol.method, getattr(pol, "kappa", None) if isinstance(pol, RiskAwarePolicy) else None)
    sim = build_sim(d, ep["flights"], _CACHE["frames"], ep["positions"], [Request(**r) for r in ep["requests"]], pol, cfg,
                    stations_from(ep["stations"]), reassign_policy=rp, records=_CACHE["records"], launch=ep["launch"])
    if route == "R_declared_nominal":
        sim.fv = DeclaredSpeedView(sim.fv, v_ref)
    t0 = time.perf_counter()
    sim.run()
    wall = time.perf_counter() - t0
    variant = name if q == "0.9" else f"{name}@q{q}"
    meta = dict(suite=suite, stratum=ep["stratum"], fleet_dataset=ds, direction=d, fleet_size=ep["fleet_size"], seed=ep["seed"], beta=beta,
                policy=variant, base_policy=name, q=float(q), gap_mode=gap, route=route, reassignment=reassign, recharge=recharge,
                episode=f"{ep['stratum']}:{ep['fleet_size']}:{ep['seed']}:{beta}")
    rq = request_rows(sim, meta)
    fr = {r.id: false_rejection(sim, r, _CACHE["records"], 1.0, gap, cfg["route_speed_mps"]) for r in sim.done_requests if r.outcome != "ASSIGN"}
    for row in rq:
        row["false_rejection"] = fr.get(row["request_id"])
    ms = mission_rows(sim, meta)
    # unnecessary aborts: replay the aborted mission from its assignment (evaluation only)
    from energycast_smartcity.episodes import replay_mission
    for row, m in zip(ms, sim.missions):
        if m.outcome == "ABORTED_REASSIGNED":
            rec = _CACHE["records"][sim.uavs[m.uid].flight_id]
            out = replay_mission(rec.power, rec.speed, m.k_at_assign, m.go_len, m.request.service_s, m.back_len, 1.0, gap, cfg["route_speed_mps"])
            row["abort_counterfactual_completed_within_reserve"] = (m.remaining_at_assign_wh - out["energy_wh"] >= m.reserve_wh) if out["evaluable"] else None
            row.update({f"abort_{k}": v for k, v in (m.abort or {}).items() if k in ("progress_m", "consumed_wh", "remaining_wh", "predicted_margin_wh")})
    adv = []
    for a in sim.advisories:
        rec = _CACHE["records"][a["flight_id"]]
        nxt = rec.power[a["k"] + 1:a["k"] + 121]
        e120 = float(nxt.sum() / 3600.0) if len(nxt) == 120 and np.isfinite(nxt).all() else None
        adv.append(dict(meta, t=a["t"], uid=a["uid"], kind=a["kind"], remaining_wh=a["remaining_wh"], reserve_wh=a["reserve_wh"],
                        predicted_return_wh=a["predicted_return_wh"], distance_m=a["distance_m"],
                        early=None if e120 is None or a["remaining_wh"] is None else bool(a["remaining_wh"] - e120 >= a["reserve_wh"])))
    au = audit_row(sim, meta)
    au.update(wall_s=wall, warm_up_uav_seconds=sum(1 for _, st in sim.timeline for s in st if s == "INSUFFICIENT_HISTORY"),
              charge_queue_events=sum(1 for e in sim.events if e[1] == "charge_queue"),
              requeued=sum(1 for e in sim.events if e[1] == "reassignment_requeue"),
              reserve_breaches_in_mission=sum(1 for e in sim.events if e[1] == "reserve_breach" and e[2]["in_mission"]),
              reserve_breaches_returning=sum(1 for e in sim.events if e[1] == "reserve_breach" and not e[2]["in_mission"] and e[2]["rth"]),
              reserve_breaches_idle=sum(1 for e in sim.events if e[1] == "reserve_breach" and not e[2]["in_mission"] and not e[2]["rth"]),
              risk_candidate_codes=json.dumps(_codes(pol)) if isinstance(pol, RiskAwarePolicy) else None)
    return rq, ms, adv, [au]


def _codes(pol):
    tot = {}
    for e in pol.candidate_log:
        for c, n in e["codes"].items():
            tot[c] = tot.get(c, 0) + n
    return tot


def episodes():
    d, c = design(), constants()
    from energycast_v5.motion_data import splits
    tab = splits()
    pools = {ds: sorted(tab[(tab.dataset == ds) & (tab.split == "test")].flight_id) for ds in ("AMOVFLY", "M100D")}
    out = []
    for stratum, st in d["strata"].items():
        for n in d["fleet_sizes"]:
            for seed in d["seeds"]:
                out.append(generate_episode(stratum, n, seed, pools[st["fleet_dataset"]], c, d))
    return out, d


def jobs_for(suite, eps, dsg):
    betas = dsg["allowance"]["beta"]
    J = []
    for ep in eps:
        for beta in betas:
            if suite == "exp82":
                for name in MAIN:
                    J.append((ep, beta, name, "0.9", "strict", "R_continuation", "none", "forecast", suite))
                for name in ("RiskAware_Selected", "RiskAware_MA"):
                    for q in CURVE_Q:
                        J.append((ep, beta, name, str(q), "strict", "R_continuation", "none", "forecast", suite))
                for name in SENS:
                    J.append((ep, beta, name, "0.9", "locf5", "R_continuation", "none", "forecast", suite))
                    J.append((ep, beta, name, "0.9", "strict", "R_declared_nominal", "none", "forecast", suite))
            else:
                for name in EXP83_POL:
                    J.append((ep, beta, name, "0.9", "strict", "R_continuation", "monitor_abort", "forecast", suite))
                    J.append((ep, beta, name, "0.9", "strict", "R_continuation", "none", "none", suite))
    J.sort(key=lambda j: (j[0]["direction"], j[0]["stratum"]))
    return J


def main(suite):
    log = RunLog(f"EXP82-benchmark-{suite}", Path(__file__))
    try:
        raw = OUT / f"raw_{suite}"
        raw.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        eps, dsg = episodes()
        J = jobs_for(suite, eps, dsg)
        R, M, A, U = [], [], [], []
        with Pool(8) as pool:
            for i, (r, m, a, u) in enumerate(pool.imap(run_job, J, chunksize=12)):
                R += r
                M += m
                A += a
                U += u
                if i % 500 == 0:
                    print(i, len(J), round(time.perf_counter() - t0), flush=True)
        pd.DataFrame(R).to_csv(raw / "requests.csv.gz", index=False)
        pd.DataFrame(M).to_csv(raw / "missions.csv.gz", index=False)
        pd.DataFrame(A).to_csv(raw / "advisories.csv.gz", index=False)
        pd.DataFrame(U).to_csv(raw / "runs.csv.gz", index=False)
        write_json(raw / "record.json", dict(created_utc=utc_now(), suite=suite, runs=len(J), episodes=len(eps),
                                             protocol_sha256={p.name: sha256(p) for p in (CONFIGS / "EXP78_mission_protocol.json", CONFIGS / "EXP78_protocol_constants.json",
                                                                                          CONFIGS / "EXP82_benchmark_protocol.json", CONFIGS / "EXP83_charging_reassignment.json")},
                                             kappa_lock_sha256=sha256(KAPPA_PATH), environment=environment(), git=git_state(),
                                             seconds=time.perf_counter() - t0))
        log.close("completed", rel(raw), note=f"{len(J)} runs")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
