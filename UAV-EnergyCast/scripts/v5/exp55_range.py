"""EXP55 trajectory-integrated range (Tasks A-E) and Gate E.

Task A on all joint-task origins; Tasks B-D on threshold-task origins (complete power since
recording start). Gate E is decided on source validation and written before calibration and
test splits are scored. Task E (physical endurance) is NOT_APPLICABLE.
Writes results/EXP55_trajectory_range/.
"""
import json
import time
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.common import PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json
from energycast_v5.experiment_data import direction_data
from energycast_v5.metrics import bootstrap_p, holm, macro, paired_bootstrap, trajectory_metrics
from energycast_v5.range_tasks import (BUDGETS, RANGE_CFG, crossing_within, extrapolated_range, observed_outcomes,
                                       trajectories)

CFG_PATH = PROJECT / "configs/v5/EXP55_56_range_and_uncertainty.json"
BUDGET = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = RESULTS / "EXP55_trajectory_range"
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "calibration", "source_test", "target_test")
PRIMARY_B = RANGE_CFG["primary_budget_wh"]
BS = RANGE_CFG["uncertainty_EXP56"]["bootstrap"]
GATE_E = RANGE_CFG["gate_E"]


def combos(gate_dir):
    """The 11.8 comparison list (item 7 belongs to EXP56) plus the two Gate E arms."""
    out = {}
    for item in RANGE_CFG["comparisons_11_8"]:
        cid = item[0].split(" ")[0]
        if cid == "7":
            continue
        out[cid] = dict(label=item[0], power=item[1], speed=item[2])
    c_ok = gate_dir["gate_C"] == "PASS"
    d_ok = gate_dir["gate_D"] == "PASS"
    pw = "J_power" if (c_ok and d_ok) else "D_power_only"
    sp = "J_speed" if c_ok else "Downstream"
    out["GE_v5"] = dict(label=f"Gate E V5 method ({pw} + {sp})", power=pw, speed=sp)
    out["GE_ref"] = dict(label=f"Gate E reference ({pw} + Observed)", power=pw, speed="Observed")
    return out


def origin_rows(direction, split, obs, power, speed, cmb, runtime):
    """Per-origin Task B, C and D predictions and outcomes for every combination and budget."""
    rows = []
    e60 = {k: v[:, :60].sum(1) / 3600.0 for k, v in power.items()}
    d60 = {k: v[:, :60].sum(1) for k, v in speed.items()}
    current = obs.current_speed.to_numpy()
    true_p, true_v = power["Oracle_power"], speed["Oracle_speed"]
    for b in BUDGETS:
        m = (obs.complete_prefix & ~obs[f"exhausted_{b}"]).to_numpy()
        if not m.any():
            continue
        a = obs[f"available_wh_{b}"].to_numpy()[m]
        tau_o, cr_o, dist_o = crossing_within(true_p[m], true_v[m], a)
        base = pd.DataFrame(dict(direction=direction, split=split, budget_wh=b, flight_id=obs.flight_id.to_numpy()[m],
                                 origin_s=obs.origin_s.to_numpy()[m], available_wh=a, tau60_obs=tau_o, crossed60_obs=cr_o,
                                 dist_tau60_obs=dist_o, event_full=obs[f"event_{b}"].to_numpy()[m],
                                 tau_full_obs=obs[f"tau_s_{b}"].to_numpy()[m], dist_full_obs=obs[f"tau_distance_m_{b}"].to_numpy()[m]))
        for cid, c in cmb.items():
            if c["power"] not in power or c["speed"] not in speed:
                continue
            t0 = time.perf_counter()
            tau_h, cr_h, dist_h = crossing_within(power[c["power"]][m], speed[c["speed"]][m], a)
            sp = current[m] if c["speed"] == "Observed" else d60[c["speed"]][m] / 60.0
            t_d, dist_d, abst = extrapolated_range(e60[c["power"]][m], sp, a)
            runtime.append(dict(direction=direction, split=split, budget_wh=b, combo=cid, origins=int(m.sum()),
                                microseconds_per_origin=1e6 * (time.perf_counter() - t0) / m.sum()))
            rows.append(base.assign(combo=cid, power_model=c["power"], speed_model=c["speed"], tau60_hat=tau_h,
                                    crossed60_hat=cr_h, dist_tau60_hat=dist_h, time_D_hat=t_d, dist_D_hat=dist_d, abstain_D=abst))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def flight_table(o):
    """Per-flight errors for Task B (time), Task C (distance to tau60) and Task D (extrapolated range)."""
    parts = []
    keys = ["direction", "split", "budget_wh", "combo", "power_model", "speed_model", "flight_id"]
    for task, pred, obs, mask in (("B_time_s", "tau60_hat", "tau60_obs", None),
                                  ("C_distance_m", "dist_tau60_hat", "dist_tau60_obs", None),
                                  ("D_range_m", "dist_D_hat", "dist_full_obs", "D")):
        x = o if mask is None else o[o.event_full & np.isfinite(o.dist_full_obs) & ~o.abstain_D]
        e = x[pred] - x[obs]
        g = x.assign(ae=e.abs(), se=e ** 2, e=e, over=(e > 0).astype(float), under=(e < 0).astype(float),
                     opt=e.clip(lower=0)).groupby(keys)
        f = g.agg(origins=("ae", "size"), mae=("ae", "mean"), mse=("se", "mean"), bias=("e", "mean"), over_rate=("over", "mean"),
                  under_rate=("under", "mean"), optimistic_mean=("opt", "mean"), observed_mean=(obs, "mean")).reset_index()
        parts.append(f.assign(task=task))
    det = o.assign(tp=(o.crossed60_hat & o.crossed60_obs).astype(int), fn=(~o.crossed60_hat & o.crossed60_obs).astype(int),
                   fp=(o.crossed60_hat & ~o.crossed60_obs).astype(int), tn=(~o.crossed60_hat & ~o.crossed60_obs).astype(int),
                   correct=(o.crossed60_hat == o.crossed60_obs).astype(float))
    f = det.groupby(keys).agg(origins=("tp", "size"), tp=("tp", "sum"), fn=("fn", "sum"), fp=("fp", "sum"), tn=("tn", "sum"),
                              accuracy=("correct", "mean")).reset_index()
    parts.append(f.assign(task="B_detection"))
    abst = o.groupby(keys).agg(origins=("abstain_D", "size"), abstention_rate=("abstain_D", "mean"),
                               horizon_censored_pred_rate=("crossed60_hat", lambda s: float((~s).mean()))).reset_index()
    parts.append(abst.assign(task="D_abstention"))
    return pd.concat(parts, ignore_index=True)


def macro_table(ft):
    keys = ["direction", "split", "budget_wh", "task", "combo", "power_model", "speed_model"]
    rows = []
    for k, g in ft.groupby(keys):
        r = dict(zip(keys, k), flights=int(g.flight_id.nunique()), origins=int(g.origins.sum()))
        if k[3] == "B_detection":
            tp, fn, fp, tn = (int(g[c].sum()) for c in ("tp", "fn", "fp", "tn"))
            r.update(tp=tp, fn=fn, fp=fp, tn=tn, sensitivity=tp / (tp + fn) if tp + fn else np.nan,
                     specificity=tn / (tn + fp) if tn + fp else np.nan, accuracy_pooled=(tp + tn) / max(tp + fn + fp + tn, 1),
                     accuracy_macro_flight=float(g.accuracy.mean()))
        elif k[3] == "D_abstention":
            r.update(abstention_rate_macro=float(g.abstention_rate.mean()),
                     horizon_censored_pred_rate_macro=float(g.horizon_censored_pred_rate.mean()))
        else:
            r.update(mae=float(g.mae.mean()), mae_flight_sd=float(g.mae.std(ddof=1)) if len(g) > 1 else 0.0,
                     mae_flight_median=float(g.mae.median()), rmse=float(np.sqrt(g.mse.mean())), bias=float(g.bias.mean()),
                     over_rate=float(g.over_rate.mean()), under_rate=float(g.under_rate.mean()),
                     optimistic_mean=float(g.optimistic_mean.mean()), observed_mean=float(g.observed_mean.mean()))
        rows.append(r)
    return pd.DataFrame(rows)


def series(ft, combo, task, budget):
    g = ft[(ft.combo == combo) & (ft.task == task) & (ft.budget_wh == budget)]
    return g.set_index("flight_id").mae


def censoring(direction, split, obs):
    rows = []
    for b in BUDGETS:
        pre = obs.complete_prefix
        ok = pre & ~obs[f"exhausted_{b}"]
        x = obs[ok]
        rows.append(dict(direction=direction, split=split, budget_wh=b, joint_windows=len(obs), joint_flights=obs.flight_id.nunique(),
                         threshold_windows=int(pre.sum()), threshold_flights=int(obs[pre].flight_id.nunique()),
                         already_exhausted=int(obs[f"exhausted_{b}"].sum()), scorable_B_C=int(ok.sum()),
                         scorable_B_C_flights=int(x.flight_id.nunique()),
                         crossing_within_60s_observed=int((x[f"tau_s_{b}"] <= 60).sum()),
                         task_D_event_observed=int(x[f"event_{b}"].sum()),
                         task_D_right_censored=int((~x[f"event_{b}"]).sum()),
                         task_D_distance_missing=int((x[f"event_{b}"] & ~np.isfinite(x[f"tau_distance_m_{b}"])).sum()),
                         task_D_scorable_flights=int(x[x[f"event_{b}"] & np.isfinite(x[f"tau_distance_m_{b}"])].flight_id.nunique())))
    return rows


def task_a(direction, split, w, power, speed):
    rows = []
    for name, arr in power.items():
        rows.append(trajectory_metrics(arr, w.power, w.flight_id, True, "m").assign(target="energy", model=name))
    for name, arr in speed.items():
        rows.append(trajectory_metrics(arr, w.speed, w.flight_id, False, "m").assign(target="distance", model=name))
    ft = pd.concat(rows, ignore_index=True)
    return macro(ft, ["target", "model", "horizon_s"], ["m_cum_mae", "m_cum_mse", "m_cum_bias", "m_cum_over"]).assign(
        direction=direction, split=split)


def main():
    torch.set_num_threads(3)
    log = RunLog("EXP55-range", Path(__file__))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        gates_cd = json.loads((RESULTS / "EXP53_joint_energy_motion/gates_C_D.json").read_text(encoding="utf-8"))
        gate_b = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))
        write_json(OUT / "protocol.json", dict(
            created_utc=utc_now(), config=RANGE_CFG, config_sha256=sha256(CFG_PATH), environment=environment(),
            inputs={p: sha256(RESULTS / p) for p in ("EXP53_joint_energy_motion/gates_C_D.json", "EXP52_speed_forecasting/gate_B.json")},
            gate_E_arm_rule="power = J_power if Gates C and D pass for the direction, else D_power_only; speed = J_speed if Gate C "
                            "passes for the direction, else the EXP52 Gate B downstream speed method; reference = same power + Observed speed",
            task_E="NOT_APPLICABLE: no calibrated battery capacity, state of charge or depletion records"))
        data = {d: direction_data(d, BUDGET["train_window_cap"], BUDGET["window_cap_seed"]) for d in DIRS}
        cmb = {d: combos(gates_cd["directions"][d]) for d in DIRS}
        all_origin, all_cens, all_a, runtime = [], [], [], []

        def run_split(d, split):
            w = data[d][split]
            obs = observed_outcomes(w)
            obs.assign(direction=d, split=split).to_csv(OUT / f"observed_outcomes_{d}_{split}.csv.gz", index=False)
            power, speed, _ = trajectories(d, split, w, gates_cd["directions"], gate_b["directions"])
            all_cens.extend(censoring(d, split, obs))
            all_a.append(task_a(d, split, w, power, speed))
            o = origin_rows(d, split, obs, power, speed, cmb[d], runtime)
            all_origin.append(o)
            return o

        # ---------------- Gate E on source validation ----------------
        gate = dict(evaluated_utc=utc_now(), rule=GATE_E, directions={})
        for d in DIRS:
            o = run_split(d, "validation")
            ft = flight_table(o)
            n_fl = int(o[(o.budget_wh == PRIMARY_B) & (o.combo == "GE_v5")].flight_id.nunique()) if len(o) else 0
            entry = dict(arms={k: cmb[d][k] for k in ("GE_v5", "GE_ref")}, eligible_validation_flights=n_fl)
            if n_fl < 5:
                entry.update(decision="NOT_EVALUABLE", reason=f"{n_fl} source-validation flights eligible at {PRIMARY_B} Wh (< 5); "
                                                              "test results for this direction are exploratory only")
            else:
                res = {}
                for task in ("C_distance_m", "D_range_m"):
                    a, b = series(ft, "GE_v5", task, PRIMARY_B), series(ft, "GE_ref", task, PRIMARY_B)
                    r = paired_bootstrap(a, b, BS["replicates"], BS["seed"])
                    res[task] = dict(v5_mae=float(a.mean()), reference_mae=float(b.mean()), **r)
                imp = {t: (res[t]["relative"] <= -0.10 and res[t]["ci95_high"] < 0) for t in res}
                worse_ok = {t: res[t]["relative"] <= 0.05 for t in res}
                ok = (imp["C_distance_m"] and worse_ok["D_range_m"]) or (imp["D_range_m"] and worse_ok["C_distance_m"])
                entry.update(endpoints=res, improved=imp, other_not_worse_than_5pct=worse_ok, decision="PASS" if ok else "FAIL")
            gate["directions"][d] = entry
        ev = [x["decision"] for x in gate["directions"].values() if x["decision"] != "NOT_EVALUABLE"]
        gate["not_evaluable"] = [d for d, x in gate["directions"].items() if x["decision"] == "NOT_EVALUABLE"]
        gate["overall"] = ("NOT_EVALUABLE" if not ev else "PASS" if all(x == "PASS" for x in ev)
                           else "FAIL" if all(x == "FAIL" for x in ev) else "PARTIAL")
        write_json(OUT / "gate_E.json", gate)
        print(json.dumps({d: x["decision"] for d, x in gate["directions"].items()}), gate["overall"], flush=True)

        # ---------------- calibration and test splits (gate on disk) ----------------
        for d in DIRS:
            for split in ("calibration", "source_test", "target_test"):
                run_split(d, split)
        o = pd.concat(all_origin, ignore_index=True)
        o.to_csv(OUT / "per_origin_tasks_B_C_D.csv.gz", index=False)
        ft = flight_table(o)
        ft.to_csv(OUT / "flight_metrics.csv.gz", index=False)
        mt = macro_table(ft)
        mt.to_csv(OUT / "metrics_macro_flight.csv", index=False)
        pd.DataFrame(all_cens).to_csv(OUT / "censoring_counts.csv", index=False)
        pd.concat(all_a, ignore_index=True).to_csv(OUT / "task_A_fixed_horizon.csv", index=False)
        pd.DataFrame(runtime).to_csv(OUT / "runtime.csv", index=False)

        paired = []
        for (d, split), g in ft.groupby(["direction", "split"]):
            rows = []
            for b in BUDGETS:
                for task in ("C_distance_m", "D_range_m", "B_time_s"):
                    refs = [("GE_ref", "gate_E", "GE_v5")] + [("2", "vs_statistical_constant_speed", c) for c in cmb[d] if c not in ("2", "GE_v5", "GE_ref")]
                    if (g.combo == "1").any():
                        refs += [("1", "vs_V4", c) for c in cmb[d] if c not in ("1", "GE_v5", "GE_ref")]
                    for ref, fam, c in refs:
                        a, bb = series(g, c, task, b), series(g, ref, task, b)
                        if not len(a) or not len(bb):
                            continue
                        r = paired_bootstrap(a, bb, BS["replicates"], BS["seed"] + 3)
                        primary = fam == "gate_E" and b == PRIMARY_B and task != "B_time_s"
                        rows.append(dict(direction=d, split=split, budget_wh=b, task=task, family="primary" if primary else fam,
                                         combo=c, reference=ref, p_bootstrap=bootstrap_p(a, bb, BS["replicates"], BS["seed"] + 4), **r))
            adj = holm({i: r["p_bootstrap"] for i, r in enumerate(rows) if r["family"] == "primary" and np.isfinite(r["p_bootstrap"])})
            for i, r in enumerate(rows):
                r["holm_p_primary_family"] = adj.get(i, np.nan)
            paired += rows
        pd.DataFrame(paired).to_csv(OUT / "paired_flight_bootstrap.csv", index=False)
        write_json(OUT / "verification.json", dict(
            completed_utc=utc_now(), gate_E_written_before_test_scoring=True,
            gate_E_file_mtime_utc=pd.Timestamp((OUT / "gate_E.json").stat().st_mtime, unit="s", tz="UTC").isoformat(),
            crossing_check="crossing_within reproduces energycast.operational_range.budget_crossing on every 60 s window (tests/v5)",
            combos={d: cmb[d] for d in DIRS}))
        log.close("completed", "results/EXP55_trajectory_range/", note=f"Gate E {gate['overall']}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
