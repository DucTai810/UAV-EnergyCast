"""EXP74 local energy-budget distance, uncertainty and decision analysis (configs/final/EXP74_local_budget_range.json).

Order: (1) budgets_lock.json from source-train data; (2) count-only feasibility audit (recorded outcomes, no model
score); (3) source-validation metrics and gate FINAL-C written before (4) other splits, uncertainty and decisions.
The crossing convention is energycast_v5.range_tasks.crossing_within (right rectangles, linear within the crossing
second), applied identically to forecasts and recorded futures.

Usage: exp74_local_budget.py
"""
import json
import math
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import CONFIGS, PROJECT, RESULTS, RunLog, freeze, result_dir, sha256, utc_now, write_json
from energycast_final.evaluation import paired
from energycast_v5.experiment_data import direction_data
from energycast_v5.frozen_v4 import selected_ma_window
from energycast_v5.range_tasks import crossing_within

CFG = json.loads((CONFIGS / "EXP74_local_budget_range.json").read_text(encoding="utf-8"))
C70 = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = result_dir("EXP74")
P, V = "power_w", "hspeed_mps"
DIRECTIONS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "calibration", "source_test", "target_test")
QS = (0.25, 0.5, 0.75)
BOOT = CFG["bootstrap"]
UQ_METHODS = ("MA", "D_plus_L", "Independent_TCNs", "RES_local")


def load_trajectories(d, data):
    """{method: {split: (power (n,60), speed (n,60))}} for every method of the protocol."""
    ma = {P: selected_ma_window(d), V: json.loads((RESULTS / "EXP52_speed_forecasting" / d / "statistical_selection.json").read_text(encoding="utf-8"))["selected_ma_window_s"]}
    gate52 = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"][d]

    def npz(folder, name, key, s):
        z = np.load(folder / f"pred_{name}_{s}.npz")
        # EXP53 prediction files carry no index; their order is that of the same folder's truth.npz (pre-run fix
        # 2026-12-05, identical to exp70_evaluate.py; no EXP74 metric had been computed)
        idx = z if "flight_id" in z.files else {k: np.load(folder / "truth.npz")[f"{s}_{k}"] for k in ("flight_id", "origin_s")}
        assert (idx["flight_id"] == data[s].flight_id).all() and (idx["origin_s"] == data[s].origin_s).all(), (name, s)
        return z[key].astype(np.float64)

    e53, e61, e70 = (RESULTS / x / d for x in ("EXP53_joint_energy_motion", "EXP61_adaptive_energy_motion", "EXP70_residual_forecasting"))
    out = {}
    for s in SPLITS:
        x = data[s].x.astype(np.float64)
        rep = lambda v: np.repeat(v[:, None], 60, 1)
        const_p, const_v = rep(x[:, -1, 0]), rep(x[:, -1, 1])
        ma_p, ma_v = rep(x[:, -ma[P]:, 0].mean(1)), rep(x[:, -ma[V]:, 1].mean(1))
        z52 = np.load(RESULTS / "EXP52_speed_forecasting" / d / f"predictions_{s}.npz")
        assert (z52["flight_id"] == data[s].flight_id).all()
        dp, ev = npz(e53, "D_power_only", "power_w_ensemble", s), npz(e53, "E_speed_only", "hspeed_mps_ensemble", s)
        lv = z52[gate52["learned_candidate"]].astype(np.float64)
        rp = npz(e70, "RES_local_P", "power_w_ensemble", s)
        rv = ev if C70["anchors_source_selected"][V][d] == 30 else npz(e70, "RES_local_V", "hspeed_mps_ensemble", s)
        tp, tv = data[s].power.astype(np.float64), data[s].speed.astype(np.float64)
        m = {"Constant": (const_p, const_v), "MA": (ma_p, ma_v), "Power_CS": (dp, const_v), "Independent_TCNs": (dp, ev),
             "D_plus_L": (dp, lv), "ACEM_Net": (npz(e61, "ACEM_G", "power_w_ensemble", s), npz(e61, "ACEM_G", "hspeed_mps_ensemble", s)),
             "RES_local": (rp, rv), "D_power_MA_speed": (dp, ma_v), "MA_power_E_speed": (ma_p, ev),
             "Oracle_power_E_speed": (tp, ev), "D_power_oracle_speed": (dp, tv)}
        gate_r = RESULTS / "EXP70_residual_forecasting" / "gate_R.json"
        if gate_r.exists():
            g = json.loads(gate_r.read_text(encoding="utf-8"))["directions"][d]["targets"]
            sel_p = g[P]["selected_candidate"]
            sel_v = g[V]["selected_candidate"]
            if sel_p or sel_v:
                pick = lambda c, t, default: default if not c else npz(e70, f"{c}_{'P' if t == P else 'V'}", f"{t}_ensemble", s)
                m["EXP70_selected"] = (pick(sel_p, P, dp), pick(sel_v, V, lv))
        out_truth = (tp, tv)
        out[s] = (m, out_truth)
    return out


def outcome(power, speed, budget):
    tau, crossed, dist = crossing_within(power, speed, np.full(len(power), float(budget)))
    return tau, crossed, dist


def per_flight_metrics(e, flights):
    frame = pd.DataFrame(dict(f=flights, ae=np.abs(e), se=e ** 2, b=e, over=(e > 1e-9).astype(float), pos=np.maximum(e, 0)))
    g = frame.groupby("f").mean()
    return g


def metrics(pred, truth, flights, crossed_true, crossed_pred, tau_e):
    e = pred - truth
    g = per_flight_metrics(e, flights)
    tp = int((crossed_pred & crossed_true).sum())
    fn = int((~crossed_pred & crossed_true).sum())
    tn = int((~crossed_pred & ~crossed_true).sum())
    fp = int((crossed_pred & ~crossed_true).sum())
    return dict(flights=int(len(g)), origins=int(len(e)), mae=float(g.ae.mean()), rmse=float(np.sqrt(g.se.mean())), bias=float(g.b.mean()),
                over_probability=float(g.over.mean()), mean_optimistic_error=float(g.pos.mean()),
                optimistic_p90_over_flights=float(np.quantile(g.pos, .9)),
                tau60_mae=float(pd.Series(np.abs(tau_e)).groupby(flights).mean().mean()),
                detection_accuracy=(tp + tn) / max(1, len(e)), sensitivity=tp / (tp + fn) if tp + fn else np.nan,
                specificity=tn / (tn + fp) if tn + fp else np.nan)


def conformal_q(scores, level):
    n = len(scores)
    k = math.ceil((n + 1) * level)
    return (float(np.sort(scores)[k - 1]) if k <= n else np.inf), n, k


def one_anchor(flights, seed):
    rng = np.random.default_rng(seed)
    idx = pd.Series(np.arange(len(flights))).groupby(np.asarray(flights)).apply(lambda s: s.to_numpy()[rng.integers(len(s))])
    return np.sort(idx.to_numpy())


def main():
    log = RunLog("EXP74-local-budget", Path(__file__))
    try:
        cache = {d: direction_data(d, B52["train_window_cap"], B52["window_cap_seed"]) for d in DIRECTIONS}
        # ---- (1) budgets from source-train recorded 60-s energy
        budgets = {}
        for d in DIRECTIONS:
            e60 = cache[d]["train"].power.astype(np.float64).sum(1) / 3600
            med = float(np.median(e60))
            budgets[d] = dict(median_source_train_E60_wh=med, source_relative={str(q): q * med for q in QS},
                              historical={str(b): float(b) for b in CFG["budgets"]["historical_Wh"]}, primary=f"q=0.5 -> {0.5 * med:.4f} Wh")
        freeze(OUT / "budgets_lock.json", dict(config_sha256=sha256(CONFIGS / "EXP74_local_budget_range.json"), budgets=budgets))
        grid = {d: [(f"q{q}", budgets[d]["source_relative"][str(q)]) for q in QS] + [(f"{b}Wh", float(b)) for b in CFG["budgets"]["historical_Wh"]]
                for d in DIRECTIONS}
        # ---- (2) count-only feasibility audit (recorded futures only)
        feas = []
        for d in DIRECTIONS:
            for s in SPLITS:
                w = cache[d][s]
                for name, b in grid[d]:
                    _, crossed, _ = outcome(w.power, w.speed, b)
                    feas.append(dict(direction=d, split=s, budget=name, budget_wh=b, flights=int(pd.unique(w.flight_id).size), origins=int(len(w.x)),
                                     recorded_crossings_within_60s=int(crossed.sum()), recorded_no_crossing=int((~crossed).sum()),
                                     flights_with_any_crossing=int(pd.unique(w.flight_id[crossed]).size)))
        hist = pd.read_csv(RESULTS / "EXP55_trajectory_range/censoring_counts.csv")
        pd.DataFrame(feas).to_csv(OUT / "feasibility_counts.csv", index=False)
        hist.to_csv(OUT / "historical_threshold_task_counts_EXP55.csv", index=False)
        # ---- (3)+(4) methods
        traj = {d: load_trajectories(d, cache[d]) for d in DIRECTIONS}
        rows, pairs = [], []
        primary = {d: grid[d][1] for d in DIRECTIONS}       # q0.5
        stash = {}
        for phase_splits in (("validation",), ("calibration", "source_test", "target_test")):
            for d in DIRECTIONS:
                for s in phase_splits:
                    methods, (tp, tv) = traj[d][s]
                    f = cache[d][s].flight_id
                    for name, b in grid[d]:
                        tau_t, cr_t, dist_t = outcome(tp, tv, b)
                        fm = {}
                        for mname, (pp, pv) in methods.items():
                            tau_p, cr_p, dist_p = outcome(pp, pv, b)
                            stash[(d, s, name, mname)] = dist_p
                            for subset, mask in (("all_origins", np.ones(len(f), bool)), ("recorded_crossing", cr_t)):
                                if mask.sum() == 0:
                                    continue
                                r = metrics(dist_p[mask], dist_t[mask], f[mask], cr_t[mask], cr_p[mask], (tau_p - tau_t)[mask])
                                rows.append(dict(direction=d, split=s, budget=name, budget_wh=b, subset=subset, method=mname, **r))
                            fm[mname] = pd.Series(np.abs(dist_p - dist_t)).groupby(f).mean()
                        stash[(d, s, name, "_truth")] = dist_t
                        if name == primary[d][0]:
                            for a, ref in [(m, "MA") for m in methods if m != "MA"] + [(m, "Power_CS") for m in ("D_plus_L", "RES_local", "Independent_TCNs", "ACEM_Net")] + \
                                          [("RES_local", "D_plus_L"), ("ACEM_Net", "D_plus_L")] + ([("EXP70_selected", "D_plus_L")] if "EXP70_selected" in methods else []):
                                pairs.append(dict(direction=d, split=s, budget=name, candidate=a, reference=ref,
                                                  **paired(fm[a], fm[ref], BOOT["replicates"], BOOT["seed"])))
            if phase_splits == ("validation",):
                vr = pd.DataFrame(rows)
                gate = dict(created_utc=utc_now(), evaluated_on="source validation, primary budget q=0.5, all origins", directions={})
                cands = ["D_plus_L", "RES_local"] + (["EXP70_selected"] if any("EXP70_selected" in traj[d]["validation"][0] for d in DIRECTIONS) else [])
                for d in DIRECTIONS:
                    sub = vr[(vr.direction == d) & (vr.budget == "q0.5") & (vr.subset == "all_origins")].set_index("method")
                    res = {}
                    for c in cands:
                        if c not in sub.index:
                            continue
                        pr = next(p for p in pairs if p["direction"] == d and p["split"] == "validation" and p["candidate"] == c and p["reference"] == "MA")
                        ok = pr["candidate_mean"] <= .95 * pr["reference_mean"] and pr["ci_high"] < 0 and \
                            sub.loc[c, "mean_optimistic_error"] <= 1.05 * sub.loc["MA", "mean_optimistic_error"]
                        res[c] = dict(vs_MA=pr, optimistic_candidate=float(sub.loc[c, "mean_optimistic_error"]),
                                      optimistic_MA=float(sub.loc["MA", "mean_optimistic_error"]), passes=bool(ok))
                    gate["directions"][d] = dict(candidates=res, passing=[c for c, v in res.items() if v["passes"]])
                n_dir = sum(bool(v["passing"]) for v in gate["directions"].values())
                gate["decision"] = "PASS" if n_dir == 2 else "PARTIAL" if n_dir == 1 else "FAIL"
                write_json(OUT / "gate_C.json", gate)
                print("gate FINAL-C:", gate["decision"], {d: v["passing"] for d, v in gate["directions"].items()}, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "local_budget_metrics.csv", index=False)
        pd.DataFrame(pairs).to_csv(OUT / "paired_primary_budget.csv", index=False)
        # ---- uncertainty at the primary budget
        uq_rows, sens_rows, alldep_rows, dec_rows = [], [], [], []
        for d in DIRECTIONS:
            name = primary[d][0]
            fc = cache[d]["calibration"].flight_id
            truth_c = stash[(d, "calibration", name, "_truth")]
            train = cache[d]["train"]
            _, _, dtrain = outcome(train.power, train.speed, primary[d][1])
            d_req = {f"p{int(q * 100)}": float(np.quantile(dtrain, q)) for q in (.25, .5, .75)}
            for m in UQ_METHODS:
                pred_c = stash[(d, "calibration", name, m)]

                def scores(idx):
                    e = pred_c[idx] - truth_c[idx]
                    return dict(absolute=np.abs(e), scaled=np.abs(e) / np.maximum(pred_c[idx], 1.0), lower_bound=e)

                def intervals(kind, q, pred):
                    if kind == "absolute":
                        return np.maximum(pred - q, 0), pred + q
                    if kind == "scaled":
                        return np.maximum(pred - q * np.maximum(pred, 1.0), 0), pred + q * np.maximum(pred, 1.0)
                    return np.maximum(pred - q, 0), np.full(len(pred), np.inf)

                for seed_block, seeds in (("primary", [0]), ("sensitivity", list(range(200)))):
                    for seed in seeds:
                        cal_idx = one_anchor(fc, seed)
                        sc = scores(cal_idx)
                        for s in ("validation", "source_test", "target_test"):
                            fe = cache[d][s].flight_id
                            pred_e, truth_e = stash[(d, s, name, m)], stash[(d, s, name, "_truth")]
                            ev_idx = one_anchor(fe, 10_000 + seed)
                            for kind in ("absolute", "scaled", "lower_bound"):
                                for level in CFG["uncertainty"]["levels"]:
                                    q, n, k = conformal_q(sc[kind], level)
                                    lo, hi = intervals(kind, q, pred_e)
                                    cover = (truth_e >= lo) & (truth_e <= hi)
                                    if seed_block == "primary":
                                        a = 1 - level
                                        width = hi - lo
                                        iscore = width + (2 / a) * np.maximum(lo - truth_e, 0) + (2 / a) * np.maximum(truth_e - hi, 0)
                                        uq_rows.append(dict(direction=d, split=s, method=m, kind=kind, level=level, n_calibration_flights=n,
                                                            order_statistic=k, available=bool(np.isfinite(q)), q=q,
                                                            coverage_one_anchor=float(cover[ev_idx].mean()), evaluation_flights=int(len(ev_idx)),
                                                            mean_width_one_anchor=float(width[ev_idx].mean()) if kind != "lower_bound" else np.nan,
                                                            normalised_width=float(width[ev_idx].mean() / max(truth_e[ev_idx].mean(), 1e-9)) if kind != "lower_bound" else np.nan,
                                                            interval_score=float(iscore[ev_idx].mean()) if kind != "lower_bound" and np.isfinite(q) else np.nan,
                                                            lower_bound_violation=float((truth_e[ev_idx] < lo[ev_idx]).mean()),
                                                            coverage_all_origins_dependent=float(cover.mean()), all_origins=int(len(cover))))
                                    else:
                                        sens_rows.append(dict(direction=d, split=s, method=m, kind=kind, level=level, seed=seed,
                                                              coverage=float(cover[ev_idx].mean())))
                            if seed_block == "primary":   # decisions with the 90% one-sided lower bound
                                q, _, _ = conformal_q(sc["lower_bound"], .9)
                                lower = np.maximum(pred_e - q, 0)
                                for rname, rq in d_req.items():
                                    for rule, est in (("point", pred_e), ("lower_bound_90", lower)):
                                        acc = est >= rq
                                        ok = truth_e >= rq
                                        dec_rows.append(dict(direction=d, split=s, method=m, request=rname, d_req_m=rq, rule=rule, origins=int(len(acc)),
                                                             acceptance_rate=float(acc.mean()), false_feasibility_per_request=float((acc & ~ok).mean()),
                                                             false_feasibility_per_accepted=float((acc & ~ok).sum() / max(1, acc.sum())),
                                                             false_rejection_per_request=float((~acc & ok).mean())))
        pd.DataFrame(uq_rows).to_csv(OUT / "uncertainty_primary.csv", index=False)
        sens = pd.DataFrame(sens_rows)
        sens.to_csv(OUT / "anchor_sensitivity_raw.csv.gz", index=False)
        sens.groupby(["direction", "split", "method", "kind", "level"]).coverage.describe(percentiles=[.05, .5, .95]).reset_index().to_csv(
            OUT / "anchor_sensitivity_summary.csv", index=False)
        pd.DataFrame(dec_rows).to_csv(OUT / "decision_analysis.csv", index=False)
        write_json(OUT / "record.json", dict(created_utc=utc_now(), exposure="all test cohorts exposed; results other than source validation are exploratory",
                                             crossing_convention="energycast_v5.range_tasks.crossing_within", primary_budget={d: primary[d] for d in DIRECTIONS}))
        log.close("completed", "results/EXP74_local_budget_range/", note=f"FINAL-C {gate['decision']}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
