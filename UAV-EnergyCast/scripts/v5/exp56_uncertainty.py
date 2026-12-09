"""EXP56 joint energy-distance uncertainty and range calibration; Gate F.

Calibration uses source calibration flights only. Gate F is decided on source validation and
written before source-test and target-test intervals are scored.
Writes results/EXP56_joint_uncertainty/.
"""
import json
import time
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from energycast.direct_range import calibration_record, range_bounds
from energycast_v5.common import PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json
from energycast_v5.experiment_data import direction_data
from energycast_v5.frozen_v4 import exp19_energy_interval
from energycast_v5.range_tasks import BUDGETS, RANGE_CFG, extrapolated_range, observed_outcomes, trajectories
from energycast_v5.uncertainty import (DISTANCE_FLOOR_M, ENERGY_FLOOR_WH, band_quantile, band_scale, blocked_record,
                                       conformal_offsets, flight_bootstrap_ci, paired_scenario_bounds, pinball,
                                       transformed_bounds, v4_score)

CFG_PATH = PROJECT / "configs/v5/EXP55_56_range_and_uncertainty.json"
UCFG = RANGE_CFG["uncertainty_EXP56"]
BUDGET = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = RESULTS / "EXP56_joint_uncertainty"
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
EVAL_SPLITS = ("validation", "source_test", "target_test")
LEVELS = tuple(UCFG["levels"])
HS = np.asarray(BUDGET["horizons_s"])
PRIMARY_B = RANGE_CFG["primary_budget_wh"]
BS = UCFG["bootstrap"]
V4_CRIT = json.loads((PROJECT / "configs/final_range_calibration_v1.json").read_text(encoding="utf-8"))["advancement"]
MIN_GATE_FLIGHTS = 5


def split_bundle(d, split, w, arm, gates_cd, gate_b):
    power, speed, _ = trajectories(d, split, w, gates_cd, gate_b)
    pw, sp = power[arm["power"]], speed[arm["speed"]]
    e_hat, e_true = np.cumsum(pw, 1)[:, HS - 1] / 3600, np.cumsum(w.power, 1)[:, HS - 1] / 3600
    d_hat, d_true = np.cumsum(sp, 1)[:, HS - 1], np.cumsum(w.speed, 1)[:, HS - 1]
    obs = observed_outcomes(w)
    e19 = {lv: exp19_energy_interval(d, w.x_common3, lv) for lv in (0.8, 0.9)}
    return dict(w=w, flight_id=w.flight_id, e_hat=e_hat, e_true=e_true, d_hat=d_hat, d_true=d_true, obs=obs,
                e19={lv: (v[0][:, -1], v[1][:, -1]) for lv, v in e19.items()}, current=obs.current_speed.to_numpy())


def fixed_calibrators(cal):
    re, rd = cal["e_true"] - cal["e_hat"], cal["d_true"] - cal["d_hat"]
    se, sd = band_scale(re), band_scale(rd)
    out = dict(n_windows=int(len(re)), n_flights=int(len(set(cal["flight_id"]))), scale_energy=se.tolist(), scale_distance=sd.tolist(),
               marginal={}, simultaneous={}, joint_band={})
    for lv in LEVELS:
        out["marginal"][str(lv)] = dict(energy=[conformal_offsets(re[:, j], lv) for j in range(len(HS))],
                                        distance=[conformal_offsets(rd[:, j], lv) for j in range(len(HS))])
        out["simultaneous"][str(lv)] = dict(energy=band_quantile([re], [se], lv), distance=band_quantile([rd], [sd], lv))
        out["joint_band"][str(lv)] = band_quantile([re, rd], [se, sd], lv)
    return out


def fixed_intervals(b, cal, lv, method):
    """(lo, hi) arrays (n, 5) for energy and distance, lower bounds clipped at 0."""
    key = str(lv)
    if method == "marginal_conformal":
        oe, od = np.asarray(cal["marginal"][key]["energy"]), np.asarray(cal["marginal"][key]["distance"])
        E = (b["e_hat"] + oe[:, 0], b["e_hat"] + oe[:, 1])
        D = (b["d_hat"] + od[:, 0], b["d_hat"] + od[:, 1])
    else:
        qe = cal["simultaneous"][key]["energy"] if method == "simultaneous_band" else cal["joint_band"][key]
        qd = cal["simultaneous"][key]["distance"] if method == "simultaneous_band" else cal["joint_band"][key]
        se, sd = np.asarray(cal["scale_energy"]), np.asarray(cal["scale_distance"])
        E = (b["e_hat"] - qe * se, b["e_hat"] + qe * se)
        D = (b["d_hat"] - qd * sd, b["d_hat"] + qd * sd)
    return (np.maximum(E[0], 0), E[1]), (np.maximum(D[0], 0), D[1])


def fixed_metrics(d, split, b, cal):
    rows = []
    for method in ("marginal_conformal", "simultaneous_band", "joint_band_exploratory"):
        for lv in LEVELS:
            (elo, ehi), (dlo, dhi) = fixed_intervals(b, cal, lv, method)
            ine = (elo <= b["e_true"]) & (b["e_true"] <= ehi)
            ind = (dlo <= b["d_true"]) & (b["d_true"] <= dhi)
            for target, lo, hi, y, inside in (("energy_wh", elo, ehi, b["e_true"], ine), ("distance_m", dlo, dhi, b["d_true"], ind)):
                for j, h in enumerate(HS):
                    cov, cl, ch, nf = flight_bootstrap_ci(inside[:, j], b["flight_id"], BS["replicates"], BS["seed"])
                    width = hi[:, j] - lo[:, j]
                    a = 1 - lv
                    rows.append(dict(direction=d, split=split, method=method, level=lv, target=target, horizon_s=int(h),
                                     flights=nf, origins=len(y), coverage_macro=cov, coverage_ci95_low=cl, coverage_ci95_high=ch,
                                     coverage_pooled=float(inside[:, j].mean()), width_mean=float(width.mean()),
                                     width_over_mean_observed=float(width.mean() / max(y[:, j].mean(), 1e-9)),
                                     interval_score=float(np.mean(width + 2 / a * np.maximum(lo[:, j] - y[:, j], 0)
                                                                  + 2 / a * np.maximum(y[:, j] - hi[:, j], 0))),
                                     pinball_lower=float(pinball(y[:, j], lo[:, j], a / 2).mean()),
                                     pinball_upper=float(pinball(y[:, j], hi[:, j], 1 - a / 2).mean()),
                                     optimistic_lower_rate_macro=float(pd.Series(y[:, j] < lo[:, j]).groupby(b["flight_id"]).mean().mean())))
            both60 = ine[:, -1] & ind[:, -1]
            all_h = ine.all(1) & ind.all(1)
            jc, jl, jh, nf = flight_bootstrap_ci(both60, b["flight_id"], BS["replicates"], BS["seed"])
            rows.append(dict(direction=d, split=split, method=method, level=lv, target="joint_energy_and_distance", horizon_s=60,
                             flights=nf, origins=len(both60), coverage_macro=jc, coverage_ci95_low=jl, coverage_ci95_high=jh,
                             coverage_pooled=float(both60.mean()),
                             product_of_marginal_pooled=float(ine[:, -1].mean() * ind[:, -1].mean())))
            ac, al, ah, nf = flight_bootstrap_ci(all_h, b["flight_id"], BS["replicates"], BS["seed"])
            rows.append(dict(direction=d, split=split, method=method, level=lv, target="joint_all_horizons_both_targets", horizon_s=0,
                             flights=nf, origins=len(all_h), coverage_macro=ac, coverage_ci95_low=al, coverage_ci95_high=ah,
                             coverage_pooled=float(all_h.mean())))
    return rows


def dependence(d, split, b):
    re, rd = b["e_true"][:, -1] - b["e_hat"][:, -1], b["d_true"][:, -1] - b["d_hat"][:, -1]
    pr, pp = pearsonr(re, rd)
    sr, sp = spearmanr(re, rd)
    fm = pd.DataFrame(dict(re=re, rd=rd, f=b["flight_id"])).groupby("f").mean()
    rng = np.random.default_rng(BS["seed"])
    ids = np.unique(b["flight_id"])
    groups = {f: np.flatnonzero(b["flight_id"] == f) for f in ids}
    boot = []
    for _ in range(BS["replicates"]):
        idx = np.concatenate([groups[f] for f in rng.choice(ids, len(ids))])
        boot.append(spearmanr(re[idx], rd[idx])[0])
    return dict(direction=d, split=split, origins=len(re), flights=len(ids), pearson_r=float(pr), pearson_p=float(pp),
                spearman_rho=float(sr), spearman_p=float(sp), spearman_flight_ci95_low=float(np.nanquantile(boot, .025)),
                spearman_flight_ci95_high=float(np.nanquantile(boot, .975)),
                flight_mean_pearson_r=float(fm.re.corr(fm.rd)) if len(fm) > 2 else np.nan)


def range_frame(b, budget):
    o = b["obs"]
    m = (o.complete_prefix & ~o[f"exhausted_{budget}"]).to_numpy()
    a = o[f"available_wh_{budget}"].to_numpy()[m]
    ev = o[f"event_{budget}"].to_numpy()[m]
    y = np.where(ev, o[f"tau_distance_m_{budget}"].to_numpy()[m], np.nan)
    fl = o.flight_id.to_numpy()[m]
    first = ~pd.Series(fl).duplicated().to_numpy()            # earliest eligible origin per flight (windows are time-ordered)
    t_hat, point, abst = extrapolated_range(b["e_hat"][m, -1], b["d_hat"][m, -1] / 60.0, a)
    return dict(mask=m, available=a, y=y, censored=~ev, flight_id=fl, origin_s=o.origin_s.to_numpy()[m], anchor=first,
                point=point, e_hat=b["e_hat"][m, -1], d_hat=b["d_hat"][m, -1], v=b["current"][m],
                e19={lv: (v[0][m], v[1][m]) for lv, v in b["e19"].items()})


def range_calibrators(cal_b, fixed_cal):
    """Direct one-anchor and all-window blocked records per budget/level; paired ratios from calibration windows."""
    rec = {}
    for budget in BUDGETS:
        r = range_frame(cal_b, budget)
        anc = r["anchor"]
        for lv in LEVELS:
            for method in ("absolute", "prediction_scaled"):
                rec[(budget, lv, f"direct_one_anchor_{method}")] = calibration_record(r["point"][anc], r["y"][anc], method, lv, DISTANCE_FLOOR_M)
                rec[(budget, lv, f"direct_all_windows_blocked_{method}")] = blocked_record(r["point"], r["y"], r["flight_id"], method, lv)
    ratios = dict(r_e=cal_b["e_true"][:, -1] / np.maximum(cal_b["e_hat"][:, -1], ENERGY_FLOOR_WH),
                  r_d=cal_b["d_true"][:, -1] / np.maximum(cal_b["d_hat"][:, -1], DISTANCE_FLOOR_M))
    return rec, ratios


def range_methods(r, budget, lv, rec, ratios, fixed_cal, scen):
    """All interval methods for one budget/level: name -> (lo, hi, one-sided lower, point)."""
    oe = np.asarray(fixed_cal["marginal"][str(lv)]["energy"])[-1]
    e_lo, e_hi = np.maximum(r["e_hat"] + oe[0], 0), r["e_hat"] + oe[1]
    pt_v4 = extrapolated_range(r["e_hat"], r["v"], r["available"])[1]
    out = {}
    if lv in r["e19"]:
        lo, hi = transformed_bounds(r["e19"][lv][0], r["e19"][lv][1], r["v"], r["available"])
        out["V4_EXP19_transformed_observed_speed"] = (lo, hi, lo, pt_v4)
    lo, hi = transformed_bounds(e_lo, e_hi, r["v"], r["available"])
    out["transformed_energy_observed_speed"] = (lo, hi, lo, pt_v4)
    lo, hi = transformed_bounds(e_lo, e_hi, r["d_hat"] / 60.0, r["available"])
    out["transformed_energy_predicted_speed"] = (lo, hi, lo, r["point"])
    lo, hi, low1 = scen[lv]
    abst = ~np.isfinite(r["point"])
    out["paired_residual_scenarios"] = (np.where(abst, np.nan, lo), np.where(abst, np.nan, hi), np.where(abst, np.nan, low1), r["point"])
    for name in ("direct_one_anchor_absolute", "direct_one_anchor_prediction_scaled",
                 "direct_all_windows_blocked_absolute", "direct_all_windows_blocked_prediction_scaled"):
        lo, hi, lower = range_bounds(r["point"], rec[(budget, lv, name)])
        out[name] = (lo, hi, lower, r["point"])
    return out


V5_RANGE_METHODS = ("transformed_energy_predicted_speed", "paired_residual_scenarios",
                    "direct_one_anchor_absolute", "direct_one_anchor_prediction_scaled")


def range_metrics(d, split, b, rec, ratios, fixed_cal, runtime, keep_origins):
    rows = []
    for budget in BUDGETS:
        r = range_frame(b, budget)
        if not r["mask"].any():
            continue
        t0 = time.perf_counter()
        scen = paired_scenario_bounds(r["e_hat"], r["d_hat"], r["available"], ratios["r_e"], ratios["r_d"], LEVELS)
        runtime.append(dict(direction=d, split=split, budget_wh=budget, method="paired_residual_scenarios",
                            microseconds_per_origin=1e6 * (time.perf_counter() - t0) / len(r["point"]), calibration_pairs=len(ratios["r_e"])))
        for lv in LEVELS:
            methods = range_methods(r, budget, lv, rec, ratios, fixed_cal, scen)
            for name, (lo, hi, lower, pt) in methods.items():
                for unit in ("anchor", "all_origins"):
                    s = r["anchor"] if unit == "anchor" else np.ones(len(pt), bool)
                    sc = v4_score(r["y"][s], pt[s], lo[s], hi[s], lower[s], r["censored"][s], lv)
                    valid = np.isfinite(r["y"][s]) & np.isfinite(lo[s]) & np.isfinite(hi[s]) & (hi[s] >= lo[s])
                    cov, cl, ch, nf = flight_bootstrap_ci(np.where(valid, (lo[s] <= r["y"][s]) & (r["y"][s] <= hi[s]), np.nan),
                                                          r["flight_id"][s], BS["replicates"], BS["seed"])
                    rows.append(dict(direction=d, split=split, budget_wh=budget, level=lv, method=name, unit=unit,
                                     calibration_n=rec.get((budget, lv, name), {}).get("n", np.nan),
                                     flights=int(len(set(r["flight_id"][s]))), coverage_macro_flight=cov,
                                     coverage_macro_ci95_low=cl, coverage_macro_ci95_high=ch, **sc))
                if keep_origins is not None and budget == PRIMARY_B and lv == 0.9:
                    keep_origins.append(pd.DataFrame(dict(direction=d, split=split, budget_wh=budget, level=lv, method=name,
                                                          flight_id=r["flight_id"], origin_s=r["origin_s"], anchor=r["anchor"],
                                                          observed_m=r["y"], censored=r["censored"], point_m=pt, lower_m=lo,
                                                          upper_m=hi, one_sided_lower_m=lower)))
    return rows


def main():
    torch.set_num_threads(3)
    log = RunLog("EXP56-uncertainty", Path(__file__))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        gates_cd = json.loads((RESULTS / "EXP53_joint_energy_motion/gates_C_D.json").read_text(encoding="utf-8"))["directions"]
        gate_b = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"]
        gate_e = json.loads((RESULTS / "EXP55_trajectory_range/gate_E.json").read_text(encoding="utf-8"))
        arms = {d: gate_e["directions"][d]["arms"]["GE_v5"] for d in DIRS}
        write_json(OUT / "protocol.json", dict(
            created_utc=utc_now(), config=UCFG, config_sha256=sha256(CFG_PATH), environment=environment(), point_models=arms,
            v4_advancement_criteria=V4_CRIT, floors=dict(energy_wh=ENERGY_FLOOR_WH, distance_m=DISTANCE_FLOOR_M),
            interpretations=dict(
                gate_F_unit="six V4 criteria evaluated, unchanged, on the V4 unit (earliest eligible anchor per validation flight, 90%, 10 Wh); "
                            "transformed reference = frozen V4 EXP19 energy interval with observed speed",
                gate_F_range_pass="a direction passes the range criteria if at least one pre-listed V5 range method "
                                  f"{list(V5_RANGE_METHODS)} meets all six; the method with the lowest 90% interval score among passing ones is selected (V4 rule)",
                gate_F_min_flights=f"range criteria not evaluable with fewer than {MIN_GATE_FLIGHTS} scored validation anchors; counted as not passing",
                gate_F_fixed_horizon="marginal conformal 90% 60 s distance interval; the criterion must hold in both directions for the 'fixed-horizon passes' clause",
                joint_band_exploratory="max over both targets and all horizons of normalised residuals; added after the config lock and before any EXP56 result; not used by Gate F"),
            delayed_feedback=UCFG["delayed_feedback"]))
        data = {d: direction_data(d, BUDGET["train_window_cap"], BUDGET["window_cap_seed"]) for d in DIRS}
        bundles, cals, rcals, fixed_rows, dep_rows, range_rows, runtime, origins = {}, {}, {}, [], [], [], [], []
        cal_json = {}
        for d in DIRS:
            for split in ("calibration", "validation"):
                bundles[(d, split)] = split_bundle(d, split, data[d][split], arms[d], gates_cd, gate_b)
            cals[d] = fixed_calibrators(bundles[(d, "calibration")])
            rcals[d] = range_calibrators(bundles[(d, "calibration")], cals[d])
            cal_json[d] = dict(fixed=cals[d], range_records=[dict(budget_wh=k[0], level=k[1], range_method=k[2], **v) for k, v in rcals[d][0].items()],
                               paired_pairs=int(len(rcals[d][1]["r_e"])))
            dep_rows += [dependence(d, s, bundles[(d, s)]) for s in ("calibration", "validation")]
            fixed_rows += fixed_metrics(d, "validation", bundles[(d, "validation")], cals[d])
            range_rows += range_metrics(d, "validation", bundles[(d, "validation")], *rcals[d], cals[d], runtime, origins)
        write_json(OUT / "calibrators.json", cal_json)

        # ---------------- Gate F on source validation ----------------
        fx, rg = pd.DataFrame(fixed_rows), pd.DataFrame(range_rows)
        gate = dict(evaluated_utc=utc_now(), rule=UCFG["gate_F"], directions={})
        for d in DIRS:
            v = rg[(rg.direction == d) & (rg.budget_wh == PRIMARY_B) & (rg.level == 0.9) & (rg.unit == "anchor")]
            base = v[v.method == "V4_EXP19_transformed_observed_speed"].iloc[0]
            cands = []
            for mth in V5_RANGE_METHODS:
                row = v[v.method == mth].iloc[0]
                crit = dict(coverage=row.coverage >= V4_CRIT["min_validation_coverage_90"],
                            improvement=(row.coverage - base.coverage) >= V4_CRIT["min_improvement_over_transformed"],
                            width=row.normalized_width <= V4_CRIT["max_width_over_validation_median_truth"],
                            availability=row.finite_fraction >= V4_CRIT["min_finite_fraction"],
                            lower_optimistic=row.lower_optimistic_rate <= V4_CRIT["max_lower_bound_optimistic_rate"],
                            lower_useful=row.positive_lower_fraction >= V4_CRIT["min_positive_lower_fraction"])
                crit = {k: bool(x) for k, x in crit.items()}
                cands.append(dict(method=mth, criteria=crit, passes=all(crit.values()), coverage=row.coverage, scored=int(row.coverage_denominator),
                                  normalized_width=row.normalized_width, interval_score=row.interval_score,
                                  lower_optimistic_rate=row.lower_optimistic_rate, positive_lower_fraction=row.positive_lower_fraction,
                                  finite_fraction=row.finite_fraction))
            scored = int(base.uncensored_origins)
            evaluable = scored >= MIN_GATE_FLIGHTS
            passing = [c for c in cands if c["passes"]] if evaluable else []
            f60 = fx[(fx.direction == d) & (fx.method == "marginal_conformal") & (fx.level == 0.9) & (fx.target == "distance_m") & (fx.horizon_s == 60)].iloc[0]
            fixed_ok = bool(0.85 <= f60.coverage_macro <= 0.95 and f60.width_over_mean_observed <= 1.0 and f60.optimistic_lower_rate_macro <= 0.10)
            gate["directions"][d] = dict(validation_anchors_scored=scored, range_evaluable=evaluable, baseline_coverage=base.coverage,
                                         candidates=cands, range_pass=bool(passing),
                                         selected=min(passing, key=lambda c: c["interval_score"])["method"] if passing else None,
                                         fixed_horizon=dict(coverage_macro=f60.coverage_macro, width_over_mean_observed=f60.width_over_mean_observed,
                                                            optimistic_lower_rate=f60.optimistic_lower_rate_macro, passes=fixed_ok))
        rp = [x["range_pass"] for x in gate["directions"].values()]
        fp = [x["fixed_horizon"]["passes"] for x in gate["directions"].values()]
        gate["decision"] = "PASS" if all(rp) else "PARTIAL" if (any(rp) or all(fp)) else "FAIL"
        gate["application_rule"] = "methods failing Gate F stay experimental and are not shown as calibrated in the application"
        write_json(OUT / "gate_F.json", gate)
        print(gate["decision"], {d: (x["range_pass"], x["selected"], x["fixed_horizon"]["passes"]) for d, x in gate["directions"].items()}, flush=True)

        # ---------------- source and target test (gate on disk) ----------------
        for d in DIRS:
            for split in ("source_test", "target_test"):
                b = split_bundle(d, split, data[d][split], arms[d], gates_cd, gate_b)
                fixed_rows += fixed_metrics(d, split, b, cals[d])
                range_rows += range_metrics(d, split, b, *rcals[d], cals[d], runtime, origins)
        pd.DataFrame(fixed_rows).to_csv(OUT / "fixed_horizon_interval_metrics.csv", index=False)
        pd.DataFrame(range_rows).to_csv(OUT / "range_interval_metrics.csv", index=False)
        pd.DataFrame(dep_rows).to_csv(OUT / "energy_distance_dependence.csv", index=False)
        pd.DataFrame(runtime).to_csv(OUT / "runtime.csv", index=False)
        pd.concat(origins, ignore_index=True).to_csv(OUT / "per_origin_range_intervals_10Wh_90.csv.gz", index=False)
        write_json(OUT / "verification.json", dict(
            completed_utc=utc_now(), gate_F_written_before_test_scoring=True,
            gate_F_file_mtime_utc=pd.Timestamp((OUT / "gate_F.json").stat().st_mtime, unit="s", tz="UTC").isoformat(),
            calibration_split_only=True, target_labels_used=False))
        log.close("completed", "results/EXP56_joint_uncertainty/", note=f"Gate F {gate['decision']}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
