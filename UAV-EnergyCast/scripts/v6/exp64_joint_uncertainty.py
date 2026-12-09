"""EXP64 joint energy-motion and censoring-aware range uncertainty (configs/v6/EXP64_joint_uncertainty.json).

Stages:
  gate   calibration (source calibration flights only) and source-validation evaluation; Gate V6-G (write-once)
  score  exposed source and target tests with the same calibrators (recomputed deterministically and checked)

Usage: exp64_joint_uncertainty.py gate|score
"""
import json
import sys
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import exp56_uncertainty as X56  # noqa: E402  (V5 fixed-horizon and Task D helpers, imported unchanged)
import exp63_adaptive_range as M63  # noqa: E402
from energycast.direct_range import calibration_record, range_bounds
from energycast_v5.experiment_data import direction_data, frames_for
from energycast_v5.frozen_v4 import exp19_energy_interval
from energycast_v5.range_tasks import BUDGETS, crossing_within, observed_outcomes
from energycast_v5.uncertainty import band_scale, conformal_offsets, flight_bootstrap_ci, pinball
from energycast_v6.common import CONFIGS, PROJECT, RESULTS, RunLog, environment, git_state, sha256, utc_now, write_json
from energycast_v6.uncertainty import (censored_lpb_apply, censored_lpb_calibrate, cqr_lower, cqr_two_sided, feasible,
                                       finite_quantile, flight_balanced_sample, scenario_bounds, scenario_crossings)

CFG_PATH = CONFIGS / "EXP64_joint_uncertainty.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
GATES = json.loads((CONFIGS / "V6_gates.json").read_text(encoding="utf-8"))
B52 = M63.B52
OUT = RESULTS / "EXP64_joint_uncertainty"
DIRS = M63.DIRS
P, V = M63.P, M63.V
HS = np.array([1, 5, 10, 30, 60])
LEVELS = tuple(CFG["levels"])
BS = CFG["bootstrap"]
PRIMARY_B, PRIMARY_L = 10, 0.9
K_SCEN = 256
TWO = ("M1_V4_transformed_observed_speed", "M2_V5_transformed_predicted_speed", "M3_direct_one_anchor_absolute",
       "M4_direct_one_anchor_scaled", "M5_joint_residual_scenarios", "M6_conformalized_joint_scenarios")
ONE = ("L1_direct_one_sided", "L2_conformalized_scenario_lower")
REQUIRED_M = (100, 200, 400)


# ------------------------------------------------------------------ data
def censoring_distance(w):
    """Recorded path length from the origin to the first power gap or recording end (observed for every window)."""
    frames = frames_for(sorted(set(w.flight_id)))
    out = np.empty(len(w.flight_id))
    for i, (f, o) in enumerate(zip(w.flight_id, w.origin_s)):
        p, v = frames[f].power_w.to_numpy(float), frames[f].hspeed_mps.to_numpy(float)
        fut = p[int(o) + 1:]
        bad = ~np.isfinite(fut) | (fut < 0)
        n = int(bad.argmax()) if bad.any() else len(fut)
        out[i] = np.nansum(v[int(o) + 1:int(o) + 1 + n])
    return out


def bundle(d, split, data):
    w, z = M63.load_direction(d, split, data)
    pol, traj, _, _ = M63.policy_trajectories(d, z)
    rm = pol["v6_range_method"]
    ph, vh = traj[(rm, P)][:, :60].astype(float), traj[(rm, V)][:, :60].astype(float)
    pt, vt = w.power[:, :60].astype(float), w.speed[:, :60].astype(float)
    obs = observed_outcomes(w)
    e19 = {lv: exp19_energy_interval(d, w.x_common3, lv) for lv in (0.8, 0.9)}
    return dict(w=w, flight_id=w.flight_id, origin_s=w.origin_s, p_hat=ph, v_hat=vh, p_true=pt, v_true=vt,
                e_hat=np.cumsum(ph, 1)[:, HS - 1] / 3600, e_true=np.cumsum(pt, 1)[:, HS - 1] / 3600,
                d_hat=np.cumsum(vh, 1)[:, HS - 1], d_true=np.cumsum(vt, 1)[:, HS - 1], obs=obs,
                current=obs.current_speed.to_numpy(), labels=z["labels"], method=rm, policy_sha256=sha256(M63.OUT / d / "policy_frozen.json"),
                e19={lv: (v[0][:, -1], v[1][:, -1]) for lv, v in e19.items()}, cens_dist=censoring_distance(w))


def task_c_frame(b, budget):
    o = b["obs"]
    m = (o.complete_prefix & ~o[f"exhausted_{budget}"]).to_numpy()
    a = o[f"available_wh_{budget}"].to_numpy()[m]
    tau_o, cr_o, y = crossing_within(b["p_true"][m], b["v_true"][m], a)
    tau_h, cr_h, pt = crossing_within(b["p_hat"][m], b["v_hat"][m], a)
    fl = b["flight_id"][m]
    return dict(mask=m, a=a, y=y, tau_obs=tau_o, crossed_obs=cr_o, point=pt, tau_hat=tau_h, flight_id=fl,
                anchor=~pd.Series(fl).duplicated().to_numpy(), origin_s=b["origin_s"][m], p_hat=b["p_hat"][m], v_hat=b["v_hat"][m],
                current=b["current"][m], labels=b["labels"][m])


# ------------------------------------------------------------------ calibration
def calibrate(cal):
    """Every calibrator from the source calibration bundle (deterministic)."""
    fl_all = cal["flight_id"]
    res_p, res_v = cal["p_true"] - cal["p_hat"], cal["v_true"] - cal["v_hat"]
    uniq = np.array(sorted(pd.unique(fl_all)))
    perm = np.random.default_rng(BS["seed"]).permutation(len(uniq))
    lib_flights = set(uniq[perm[:len(uniq) // 2]].tolist())
    conf_flights = set(uniq[perm[len(uniq) // 2:]].tolist())
    lib5 = flight_balanced_sample(fl_all, K_SCEN, BS["seed"])
    in_lib = np.flatnonzero(np.isin(fl_all, list(lib_flights)))
    lib6 = in_lib[flight_balanced_sample(fl_all[in_lib], K_SCEN, BS["seed"] + 1)]
    out = dict(calibration_flights=int(len(uniq)), calibration_windows=int(len(fl_all)), library_flights=sorted(lib_flights),
               conformal_flights=sorted(conf_flights), scenario_windows_M5=lib5.tolist(), scenario_windows_M6=lib6.tolist(),
               res=dict(p5=res_p[lib5], v5=res_v[lib5], p6=res_p[lib6], v6=res_v[lib6]),
               energy_offsets={lv: conformal_offsets(cal["e_true"][:, -1] - cal["e_hat"][:, -1], lv) for lv in LEVELS}, budgets={})
    for budget in BUDGETS:
        r = task_c_frame(cal, budget)
        anc = r["anchor"]
        conf = anc & np.isin(r["flight_id"], list(conf_flights))
        t6, d6 = scenario_crossings(r["p_hat"][conf], r["v_hat"][conf], r["a"][conf], out["res"]["p6"], out["res"]["v6"])
        entry = dict(anchors=int(anc.sum()), conformal_half_anchors=int(conf.sum()),
                     anchor_regimes={k: int(v) for k, v in pd.Series(r["labels"][anc]).value_counts().items()}, levels={})
        for lv in LEVELS:
            lo6, hi6, low6 = scenario_bounds(d6, lv)
            tlo6, thi6, _ = scenario_bounds(t6, lv)
            e = dict(feasible_anchor=feasible(int(anc.sum()), lv), feasible_conformal_half=feasible(int(conf.sum()), lv),
                     M3=calibration_record(r["point"][anc], r["y"][anc], "absolute", lv),
                     M4=calibration_record(r["point"][anc], r["y"][anc], "prediction_scaled", lv),
                     M6_q=cqr_two_sided(lo6, hi6, r["y"][conf], lv), L2_q=cqr_lower(low6, r["y"][conf], lv),
                     B_direct_q=finite_quantile(np.abs(r["tau_hat"][anc] - r["tau_obs"][anc]), lv),
                     B_M6_q=cqr_two_sided(tlo6, thi6, r["tau_obs"][conf], lv))
            entry["levels"][lv] = e
        out["budgets"][budget] = entry
    return out


def public(calib):
    """JSON-able calibrator summary (residual arrays replaced by their SHA-256)."""
    import hashlib
    c = {k: v for k, v in calib.items() if k != "res"}
    c["residual_library_sha256"] = {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in calib["res"].items()}
    c["energy_offsets"] = {str(k): list(v) for k, v in calib["energy_offsets"].items()}
    c["budgets"] = {str(b): dict(e, levels={str(lv): x for lv, x in e["levels"].items()}) for b, e in calib["budgets"].items()}
    return c


# ------------------------------------------------------------------ Task C intervals
def task_c_intervals(r, calib, budget):
    """name -> level -> (lo, hi, lower) on every eligible origin of frame r."""
    a, ph, vh, pt = r["a"], r["p_hat"], r["v_hat"], r["point"]
    t5, d5 = scenario_crossings(ph, vh, a, calib["res"]["p5"], calib["res"]["v5"])
    t6, d6 = scenario_crossings(ph, vh, a, calib["res"]["p6"], calib["res"]["v6"])
    e60 = ph.sum(1) / 3600
    obs_speed = np.repeat(r["current"][:, None], 60, 1)
    out = {k: {} for k in TWO + ONE}
    for lv in LEVELS:
        c = calib["budgets"][budget]["levels"][lv]
        lo_off, hi_off = calib["energy_offsets"][lv]
        k_lo = np.maximum(e60 + lo_off, 1e-9) / np.maximum(e60, 1e-9)
        k_hi = np.maximum(e60 + hi_off, 1e-9) / np.maximum(e60, 1e-9)
        for name, sp in (("M1_V4_transformed_observed_speed", obs_speed), ("M2_V5_transformed_predicted_speed", vh)):
            hi = crossing_within(ph * k_lo[:, None], sp, a)[2]
            lo = crossing_within(ph * k_hi[:, None], sp, a)[2]
            out[name][lv] = (lo, hi, lo)
        for name, key in (("M3_direct_one_anchor_absolute", "M3"), ("M4_direct_one_anchor_scaled", "M4")):
            lo, hi, lower = range_bounds(pt, c[key]) if c["feasible_anchor"] else (np.full_like(pt, np.nan),) * 3
            out[name][lv] = (lo, hi, lower)
        lo5, hi5, _ = scenario_bounds(d5, lv)
        out["M5_joint_residual_scenarios"][lv] = (lo5, hi5, lo5)
        lo6, hi6, low6 = scenario_bounds(d6, lv)
        q = c["M6_q"]
        out["M6_conformalized_joint_scenarios"][lv] = ((np.maximum(0, lo6 - q), hi6 + q, np.maximum(0, lo6 - q)) if np.isfinite(q)
                                                        else (np.full_like(pt, np.nan),) * 3)
        l1 = range_bounds(pt, c["M3"])[2] if c["feasible_anchor"] else np.full_like(pt, np.nan)
        out["L1_direct_one_sided"][lv] = (l1, np.full_like(pt, np.inf), l1)
        q2 = c["L2_q"]
        l2 = np.maximum(0, low6 - q2) if np.isfinite(q2) else np.full_like(pt, np.nan)
        out["L2_conformalized_scenario_lower"][lv] = (l2, np.full_like(pt, np.inf), l2)
    return out, t5, t6


def interval_rows(d, split, budget, r, ints):
    rows = []
    y = r["y"]
    for name, by_level in ints.items():
        for lv, (lo, hi, lower) in by_level.items():
            for unit in ("anchor", "all_origins"):
                s = r["anchor"] if unit == "anchor" else np.ones(len(y), bool)
                yy, l, h, lb, fl = y[s], lo[s], hi[s], lower[s], r["flight_id"][s]
                n = len(yy)
                two = name in TWO
                fin = np.isfinite(l) & (np.isfinite(h) if two else True)
                inside = np.where(fin, (l <= yy) & (yy <= h), np.nan) if two else np.where(np.isfinite(lb), yy >= lb, np.nan)
                cov, cl, ch, nf = flight_bootstrap_ci(inside, fl, BS["replicates"], BS["seed"])
                a = 1 - lv
                row = dict(direction=d, split=split, budget_wh=budget, level=lv, method=name, unit=unit, origins=n, flights=int(len(set(fl))),
                           coverage_macro_flight=cov, coverage_ci95_low=cl, coverage_ci95_high=ch,
                           coverage_pooled=float(np.nanmean(inside)) if np.isfinite(inside).any() else np.nan,
                           availability=float(fin.mean()) if n else np.nan, observed_median=float(np.median(yy)) if n else np.nan)
                if two and fin.any():
                    wdt = h[fin] - l[fin]
                    yv = yy[fin]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        nw = np.where(yv > 0, wdt / yv, np.inf)
                    row.update(width_mean=float(wdt.mean()), width_median=float(np.median(wdt)), normalised_width_median=float(np.median(nw)),
                               interval_score=float(np.mean(wdt + 2 / a * np.maximum(l[fin] - yv, 0) + 2 / a * np.maximum(yv - h[fin], 0))),
                               pinball_lower=float(pinball(yv, l[fin], a / 2).mean()), pinball_upper=float(pinball(yv, h[fin], 1 - a / 2).mean()))
                okb = np.isfinite(lb)
                if okb.any():
                    yv, lv_ = yy[okb], lb[okb]
                    under = yv >= lv_
                    row.update(lower_violation_rate=float(np.mean(lv_ > yv)), positive_lower_availability=float(np.mean(np.isfinite(lb) & (lb > 0))),
                               lower_mean=float(lv_.mean()), lower_median=float(np.median(lv_)),
                               underestimation_severity_mean=float(np.mean(yv[under] - lv_[under])) if under.any() else np.nan,
                               abstention=float(1 - okb.mean()))
                    if unit == "anchor" and not two:
                        for req in REQUIRED_M:
                            acc = lv_ >= req
                            row[f"accept_rate_{req}m"] = float(acc.mean())
                            row[f"violations_among_accepted_{req}m"] = float(np.mean(yv[acc] < req)) if acc.any() else np.nan
                rows.append(row)
    return rows


def task_b_rows(d, split, budget, r, calib, t5, t6):
    rows = []
    anc = r["anchor"]
    y = r["tau_obs"][anc]
    for lv in LEVELS:
        c = calib["budgets"][budget]["levels"][lv]
        q = c["B_direct_q"]
        lo6, hi6, _ = scenario_bounds(t6[anc], lv)
        lo5, hi5, _ = scenario_bounds(t5[anc], lv)
        cands = {"B_direct_one_anchor": (np.maximum(0, r["tau_hat"][anc] - q), np.minimum(60, r["tau_hat"][anc] + q)),
                 "B_joint_residual_scenarios": (lo5, hi5),
                 "B_conformalized_joint_scenarios": (np.maximum(0, lo6 - c["B_M6_q"]), np.minimum(60, hi6 + c["B_M6_q"]))}
        for name, (lo, hi) in cands.items():
            fin = np.isfinite(lo) & np.isfinite(hi)
            rows.append(dict(direction=d, split=split, budget_wh=budget, level=lv, method=name, anchors=int(anc.sum()),
                             coverage=float(np.mean((lo <= y) & (y <= hi) & fin)) if len(y) else np.nan,
                             availability=float(fin.mean()) if len(y) else np.nan,
                             width_mean_s=float(np.mean((hi - lo)[fin])) if fin.any() else np.nan))
    return rows


# ------------------------------------------------------------------ fixed horizon, dependence, Task D, censoring
def fixed_rows(d, split, b, calb):
    rows = X56.fixed_metrics(d, split, b, X56.fixed_calibrators(calb))
    for target, key_hat, key_true in (("endpoint_power_w", "p_hat", "p_true"), ("endpoint_speed_mps", "v_hat", "v_true")):
        for lv in LEVELS:
            for j, h in enumerate(HS):
                off = conformal_offsets(calb[key_true][:, h - 1] - calb[key_hat][:, h - 1], lv)
                yv = b[key_true][:, h - 1]
                lo, hi = np.maximum(b[key_hat][:, h - 1] + off[0], 0), b[key_hat][:, h - 1] + off[1]
                inside = (lo <= yv) & (yv <= hi)
                cov, cl, ch, nf = flight_bootstrap_ci(inside, b["flight_id"], BS["replicates"], BS["seed"])
                rows.append(dict(direction=d, split=split, method="marginal_conformal", level=lv, target=target, horizon_s=int(h), flights=nf,
                                 origins=len(yv), coverage_macro=cov, coverage_ci95_low=cl, coverage_ci95_high=ch,
                                 coverage_pooled=float(inside.mean()), width_mean=float((hi - lo).mean()),
                                 width_over_mean_observed=float((hi - lo).mean() / max(yv.mean(), 1e-9))))
    # flight-level joint energy-distance region at 60 s (one anchor = first window per flight)
    se, sd = band_scale(calb["e_true"] - calb["e_hat"])[-1], band_scale(calb["d_true"] - calb["d_hat"])[-1]
    first_c = ~pd.Series(calb["flight_id"]).duplicated().to_numpy()
    sc = np.maximum(np.abs(calb["e_true"][first_c, -1] - calb["e_hat"][first_c, -1]) / se,
                    np.abs(calb["d_true"][first_c, -1] - calb["d_hat"][first_c, -1]) / sd)
    first_b = ~pd.Series(b["flight_id"]).duplicated().to_numpy()
    for lv in LEVELS:
        q = finite_quantile(sc, lv)
        inside = (np.abs(b["e_true"][:, -1] - b["e_hat"][:, -1]) <= q * se) & (np.abs(b["d_true"][:, -1] - b["d_hat"][:, -1]) <= q * sd)
        for unit, s in (("anchor", first_b), ("all_origins", np.ones(len(inside), bool))):
            cov, cl, ch, nf = flight_bootstrap_ci(inside[s], b["flight_id"][s], BS["replicates"], BS["seed"])
            rows.append(dict(direction=d, split=split, method=f"flight_level_joint_region_{unit}", level=lv, target="joint_energy_and_distance",
                             horizon_s=60, flights=nf, origins=int(s.sum()), coverage_macro=cov, coverage_ci95_low=cl, coverage_ci95_high=ch,
                             coverage_pooled=float(inside[s].mean()), calibration_units=int(first_c.sum()), feasible=feasible(int(first_c.sum()), lv),
                             width_mean=float(2 * q * sd) if np.isfinite(q) else np.inf,
                             width_over_mean_observed=float(2 * q * sd / max(b["d_true"][:, -1].mean(), 1e-9)) if np.isfinite(q) else np.inf))
    return rows


def dependence_rows(d, split, b):
    row = X56.dependence(d, split, b)
    for j, h in enumerate(HS):
        row[f"spearman_cum_residuals_h{h}"] = float(spearmanr(b["e_true"][:, j] - b["e_hat"][:, j], b["d_true"][:, j] - b["d_hat"][:, j])[0])
    rp, rv = (b["p_true"] - b["p_hat"]).ravel(), (b["v_true"] - b["v_hat"]).ravel()
    row["spearman_per_second_power_speed_residuals"] = float(spearmanr(rp, rv)[0])
    return row


def task_d_censoring(d, split, b, calb, budget=PRIMARY_B):
    """Censoring-aware lower bound for Task D (analysis) versus the restricted uncensored evaluation."""
    rows = []
    rc, rv = X56.range_frame(calb, budget), X56.range_frame(b, budget)
    cc, cv = calb["cens_dist"][rc["mask"]], b["cens_dist"][rv["mask"]]
    ac, av = rc["anchor"], rv["anchor"]
    ok_c = np.isfinite(rc["point"][ac])
    for lv in LEVELS:
        rec = censored_lpb_calibrate(rc["point"][ac][ok_c], rc["y"][ac][ok_c], cc[ac][ok_c], ~rc["censored"][ac][ok_c], lv)
        ev = ~rc["censored"][ac] & ok_c
        q_r = finite_quantile(np.maximum(0, rc["point"][ac][ev] - rc["y"][ac][ev]), lv)
        for name, lower in (("censoring_aware_LPB", censored_lpb_apply(rv["point"][av], rec)),
                            ("restricted_uncensored_one_sided", np.maximum(0, rv["point"][av] - q_r))):
            y, cen, c_d = rv["y"][av], rv["censored"][av], cv[av]
            fin = np.isfinite(lower)
            ev_v = ~cen & fin
            viol = ev_v & (lower > y)
            safe_cens = cen & fin & (c_d >= lower)
            undet = cen & fin & (c_d < lower)
            rows.append(dict(direction=d, split=split, budget_wh=budget, level=lv, method=name, anchors=int(av.sum()),
                             censored_anchors=int(cen.sum()), calibration_anchors=int(ac.sum()), calibration_used=rec["n_used"] if name.startswith("cens") else int(ev.sum()),
                             c0_m=rec["c0"] if name.startswith("cens") else np.nan, q_m=rec["q"] if name.startswith("cens") else q_r,
                             violation_rate_uncensored=float(viol.sum() / max(ev_v.sum(), 1)), censored_not_violated=int(safe_cens.sum()),
                             censored_undetermined=int(undet.sum()), positive_lower_availability=float(np.mean(fin & (lower > 0))),
                             lower_median=float(np.median(lower[fin])) if fin.any() else np.nan,
                             assumption="completely independent censoring (not justified; analysis only)" if name.startswith("cens") else
                             "uncensored calibration anchors only (conditional on the event being recorded)"))
    return rows


def unit_sensitivity(d, calb, val, budget=PRIMARY_B, lv=PRIMARY_L, draws=200):
    rc, rv = task_c_frame(calb, budget), task_c_frame(val, budget)
    rng = np.random.default_rng(BS["seed"])
    groups = pd.Series(np.arange(len(rc["flight_id"]))).groupby(rc["flight_id"]).apply(list)
    yv, pv = rv["y"][rv["anchor"]], rv["point"][rv["anchor"]]
    rows = []
    for k in range(draws):
        pick = np.array([rng.choice(g) for g in groups])
        q = finite_quantile(np.abs(rc["point"][pick] - rc["y"][pick]), lv)
        rows.append(dict(direction=d, draw=k, q_m=q, validation_anchor_coverage=float(np.mean(np.abs(pv - yv) <= q)),
                         width_m=2 * q))
    return rows


# ------------------------------------------------------------------ stages
def gate_decision(rows, d, calib):
    rule = GATES["V6_G_joint_uncertainty"]
    v = pd.DataFrame(rows)
    v = v[(v.direction == d) & (v.split == "validation") & (v.budget_wh == PRIMARY_B) & (v.level == PRIMARY_L) & (v.unit == "anchor")]
    e = calib["budgets"][PRIMARY_B]
    scored = int(v.origins.max()) if len(v) else 0
    evaluable = bool(e["levels"][PRIMARY_L]["feasible_anchor"] and scored >= 5)
    two, one = [], []
    for m in CFG["gate_V6_G"]["two_sided_candidates"]:
        x = v[v.method == m].iloc[0]
        crit = dict(coverage=bool(0.85 <= x.coverage_pooled <= 0.95), width=bool(x.get("normalised_width_median", np.inf) <= 1.0),
                    availability=bool(x.availability >= 0.8))
        two.append(dict(method=m, criteria=crit, passes=all(crit.values()), coverage=x.coverage_pooled, normalised_width_median=x.get("normalised_width_median"),
                        availability=x.availability, interval_score=x.get("interval_score")))
    for m in CFG["gate_V6_G"]["one_sided_candidates"]:
        x = v[v.method == m].iloc[0]
        crit = dict(violation=bool(x.lower_violation_rate <= 0.15), positive_availability=bool(x.positive_lower_availability >= 0.8),
                    informative=bool(x.lower_median >= 0.5 * x.observed_median), abstention=bool(x.abstention <= 0.2))
        one.append(dict(method=m, criteria=crit, passes=all(crit.values()), violation_rate=x.lower_violation_rate,
                        positive_lower_availability=x.positive_lower_availability, lower_median=x.lower_median,
                        observed_median=x.observed_median, abstention=x.abstention))
    two_ok = [c for c in two if c["passes"]] if evaluable else []
    one_ok = [c for c in one if c["passes"]] if evaluable else []
    return dict(evaluable=evaluable, validation_anchors=scored, calibration_anchors=e["anchors"],
                conformal_half_anchors=e["conformal_half_anchors"], two_sided=two, one_sided=one, two_sided_pass=bool(two_ok),
                one_sided_pass=bool(one_ok), selected_two_sided=min(two_ok, key=lambda c: c["interval_score"])["method"] if two_ok else None,
                selected_one_sided=max(one_ok, key=lambda c: c["lower_median"])["method"] if one_ok else None, rule=rule)


def run(stage):
    log = RunLog(f"EXP64-{stage}", Path(__file__), note="calibration: source calibration flights only")
    try:
        torch.set_num_threads(3)
        OUT.mkdir(exist_ok=True)
        if stage == "gate" and (OUT / "gate_G.json").exists():
            raise SystemExit("gate_G.json exists; never overwritten")
        if stage == "score" and not (OUT / "gate_G.json").exists():
            raise SystemExit("run the gate stage first")
        splits = ("validation",) if stage == "gate" else ("source_test", "target_test")
        rows, brows, frows, deps, drows, sens, manifest, origins = [], [], [], [], [], [], {}, []
        for d in DIRS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            calb = bundle(d, "calibration", data)
            calib = calibrate(calb)
            manifest[d] = dict(public(calib), point_method=calb["method"], policy_sha256=calb["policy_sha256"])
            if stage == "score":
                stored = json.loads((OUT / "calibrators.json").read_text(encoding="utf-8"))[d]
                assert stored["residual_library_sha256"] == manifest[d]["residual_library_sha256"], "calibrators changed"
            if stage == "gate":
                deps.append(dependence_rows(d, "calibration", calb))
            for split in splits:
                b = bundle(d, split, data)
                deps.append(dependence_rows(d, split, b))
                frows += fixed_rows(d, split, b, calb)
                drows += task_d_censoring(d, split, b, calb)
                for budget in BUDGETS:
                    r = task_c_frame(b, budget)
                    if not r["mask"].any():
                        continue
                    ints, t5, t6 = task_c_intervals(r, calib, budget)
                    rows += interval_rows(d, split, budget, r, ints)
                    brows += task_b_rows(d, split, budget, r, calib, t5, t6)
                    if budget == PRIMARY_B:
                        origins.append(pd.DataFrame(dict(direction=d, split=split, flight_id=r["flight_id"], origin_s=r["origin_s"], anchor=r["anchor"],
                                                         observed_m=r["y"], point_m=r["point"],
                                                         **{f"{m}_lo": ints[m][PRIMARY_L][0] for m in TWO},
                                                         **{f"{m}_hi": ints[m][PRIMARY_L][1] for m in TWO},
                                                         **{f"{m}_lower": ints[m][PRIMARY_L][2] for m in ONE})))
                # V5 Task D controls with the V6 point forecast
                rec, ratios = X56.range_calibrators(calb, X56.fixed_calibrators(calb))
                for row in X56.range_metrics(d, split, b, rec, ratios, X56.fixed_calibrators(calb), [], None):
                    drows.append(dict(row, family="V5_task_D_controls_with_V6_point"))
                if split == "validation":
                    sens += unit_sensitivity(d, calb, b)
        sfx = "validation" if stage == "gate" else "tests"
        pd.DataFrame(rows).to_csv(OUT / f"task_C_interval_metrics_{sfx}.csv", index=False)
        pd.DataFrame(brows).to_csv(OUT / f"task_B_interval_metrics_{sfx}.csv", index=False)
        pd.DataFrame(frows).to_csv(OUT / f"fixed_horizon_interval_metrics_{sfx}.csv", index=False)
        pd.DataFrame(deps).to_csv(OUT / f"residual_dependence_{sfx}.csv", index=False)
        pd.DataFrame(drows).to_csv(OUT / f"task_D_and_censoring_{sfx}.csv", index=False)
        pd.concat(origins, ignore_index=True).to_csv(OUT / f"per_origin_task_C_10Wh_90_{sfx}.csv.gz", index=False)
        if stage == "gate":
            pd.DataFrame(sens).to_csv(OUT / "calibration_unit_sensitivity.csv", index=False)
            write_json(OUT / "calibrators.json", manifest)
            g = dict(created_utc=utc_now(), git=git_state(), config_sha256=sha256(CFG_PATH), calibrators_sha256=sha256(OUT / "calibrators.json"),
                     directions={})
            for d in DIRS:
                calib_d = json.loads((OUT / "calibrators.json").read_text(encoding="utf-8"))[d]
                cb = {int(k): dict(v, levels={float(l): x for l, x in v["levels"].items()}) for k, v in calib_d["budgets"].items()}
                g["directions"][d] = gate_decision(rows, d, dict(budgets=cb))
                g["directions"][d]["regime_calibration"] = ("pooled: fewer than 9 calibration anchor flights in at least one regime "
                                                            f"({cb[PRIMARY_B]['anchor_regimes']})")
            ev = [x for x in g["directions"].values() if x["evaluable"]]
            if not ev:
                g["V6_G"] = "NOT_APPLICABLE"
            elif len(ev) == 2 and all(x["two_sided_pass"] for x in ev):
                g["V6_G"] = "PASS"
            elif any(x["one_sided_pass"] or x["two_sided_pass"] for x in ev):
                g["V6_G"] = "PARTIAL"
            else:
                g["V6_G"] = "FAIL"
            g["not_evaluable"] = [d for d, x in g["directions"].items() if not x["evaluable"]]
            write_json(OUT / "gate_G.json", g)
            print(g["V6_G"], {d: (x["evaluable"], x["two_sided_pass"], x["one_sided_pass"]) for d, x in g["directions"].items()}, flush=True)
        else:
            write_json(OUT / "score_verification.json", dict(completed_utc=utc_now(), gate_G_sha256=sha256(OUT / "gate_G.json"),
                                                            calibrators_checked=True, environment=environment(),
                                                            exposure="source and target tests are exposed; exploratory"))
        log.close("completed", "results/EXP64_joint_uncertainty/")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    run(sys.argv[1])
