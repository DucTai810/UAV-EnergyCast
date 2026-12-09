"""EXP57 evaluation: within-domain, LOUO, LOSO (seen/unseen UAV), cross-dataset, independent
(only if eligible), Gate G, domain-shift associations and the exposure registry.
Writes results/EXP57_generalization/.
"""
import json
import warnings
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, kruskal, spearmanr

from energycast_v5.common import PROJECT, RESULTS, RunLog, utc_now, write_json
from energycast_v5.experiment_data import frames_for
from energycast_v5.metrics import macro, paired_bootstrap, trajectory_metrics

CFG = json.loads((PROJECT / "configs/v5/EXP57_generalization.json").read_text(encoding="utf-8"))
OUT = RESULTS / "EXP57_generalization"
E53 = RESULTS / "EXP53_joint_energy_motion"
BS = CFG["bootstrap"]
FOLDS = ("LOUO_UavG", "LOUO_UavR", "LOUO_UavY", "LOSO_FAFS", "LOSO_FAVS", "LOSO_VAFS", "LOSO_VAVS", "LOSO_Random")
P, V = "power_w", "hspeed_mps"
METRICS = ["m_end_mae", "m_end_mse", "m_cum_mae", "m_cum_mse", "m_cum_bias"]


def fold_flights(fold):
    out = OUT / "folds" / fold
    rows = []
    with np.load(out / "predictions_test.npz") as z:
        truth = {P: z["truth_power"], V: z["truth_speed"]}
        for k in z.files:
            if "__" not in k:
                continue
            model, key = k.split("__")
            target = P if key.startswith(P) else V
            ft = trajectory_metrics(z[k], truth[target], z["flight_id"], target == P, "m")
            rows.append(ft.assign(model=model, target=target, member=key[len(target) + 1:]))
    return pd.concat(rows, ignore_index=True).assign(fold=fold)


def s60(ft, model, target, member="ensemble"):
    g = ft[(ft.model == model) & (ft.target == target) & (ft.member == member) & (ft.horizon_s == 60)]
    return g.set_index("flight_id").m_cum_mae


def seen_unseen(fold):
    split_file = json.loads((OUT / "folds" / fold / "fold_info.json").read_text(encoding="utf-8"))["split_file"]
    t = pd.read_csv(PROJECT / split_file)
    seen = set(t[t.split == "train"].uav_id)
    return {f: ("seen_uav" if u in seen else "unseen_uav") for f, u in zip(t.flight_id, t.uav_id) if True}, t


def power_variability(flights):
    fr = frames_for(flights)
    return {f: float(np.nanstd(np.diff(x.power_w.to_numpy(float)))) for f, x in fr.items()}


def main():
    log = RunLog("EXP57-evaluate", Path(__file__))
    try:
        # ---------------- folds ----------------
        fts = [fold_flights(f) for f in FOLDS]
        ft = pd.concat(fts, ignore_index=True)
        ft.to_csv(OUT / "fold_flight_metrics.csv.gz", index=False)
        summ = macro(ft, ["fold", "model", "target", "member", "horizon_s"], METRICS)
        summ.to_csv(OUT / "fold_metrics_macro_flight.csv", index=False)
        comps = [("J", "D_power_only", P), ("J", "E_speed_only", V), ("J", "Persistence", V), ("L", "Persistence", V),
                 ("D_power_only", "SelectedMA_power", P), ("E_speed_only", "Persistence", V)]
        paired = []
        for fold, g in ft.groupby("fold"):
            groups, _ = seen_unseen(fold)
            for a, b, t in comps:
                sa, sb = s60(g, a, t), s60(g, b, t)
                if not len(sa) or not len(sb):
                    continue
                for subset in ("all", "seen_uav", "unseen_uav"):
                    keep = sa.index if subset == "all" else [f for f in sa.index if groups.get(f) == subset]
                    if not len(keep):
                        continue
                    r = paired_bootstrap(sa.loc[keep], sb.loc[keep], BS["replicates"], BS["seed"])
                    paired.append(dict(fold=fold, subset=subset, model=a, reference=b, target=t,
                                       metric="energy_mae_wh_60s" if t == P else "distance_mae_m_60s",
                                       model_mean=float(sa.loc[keep].mean()), **r))
        pdf = pd.DataFrame(paired)
        pdf.to_csv(OUT / "fold_paired_flight_bootstrap.csv", index=False)
        allp = pdf[pdf.subset == "all"]
        jd = allp[(allp.model == "J") & (allp.reference == "E_speed_only")]
        je = allp[(allp.model == "J") & (allp.reference == "D_power_only")]
        g1_dist = int((jd.difference < 0).sum())
        g1_energy = int(((je.model_mean / je.reference_mean) <= 1.05).sum())
        g1 = bool(g1_dist >= 6 and g1_energy >= 6)

        # ---------------- cross-dataset (EXP53 outputs, descriptive) and within-domain ----------------
        m53 = pd.read_csv(E53 / "metrics_macro_flight.csv")
        gcd = json.loads((E53 / "gates_C_D.json").read_text(encoding="utf-8"))
        cross, within = {}, []
        for d, x in gcd["directions"].items():
            J = x["joint_selected"]
            for split in ("source_test", "target_test"):
                q = m53[(m53.direction == d) & (m53.split == split) & (m53.member == "ensemble") & (m53.horizon_s == 60)]
                val = lambda m, t: float(q[(q.model == m) & (q.target == t)].m_cum_mae.iloc[0])
                pend = lambda m: float(m53[(m53.direction == d) & (m53.split == split) & (m53.member == "ensemble") & (m53.model == m)
                                           & (m53.target == P)].m_end_mae.mean())
                row = dict(direction=d, split=split, J=J, J_distance=val(J, V), E_distance=val("E_speed_only", V),
                           H_distance=val("H_speed_member", V), J_energy=val(J, P), D_energy=val("D_power_only", P),
                           persistence_distance=val("EXP52_Persistence", V),
                           C1_descriptive=val(J, V) <= .95 * min(val("E_speed_only", V), val("H_speed_member", V)),
                           D1_descriptive=val(J, P) <= 1.05 * val("D_power_only", P),
                           D2_descriptive=pend(J) <= 1.05 * pend("D_power_only"))
                if split == "target_test":
                    cross[d] = row
                else:
                    within.append(row)
        pd.DataFrame(within + list(cross.values())).to_csv(OUT / "within_and_cross_dataset_summary.csv", index=False)
        # one ratio row per fold and per cross-dataset direction (Figure 17); ratios of 60-s macro-flight MAE, < 1 favours J
        jei = je.set_index("fold")
        fs = [dict(fold=r.fold, kind="LOUO" if r.fold.startswith("LOUO") else "LOSO", flights=int(r.n_flights),
                   J_over_E_distance=1 + float(r.relative), J_minus_E_distance_ci95_high=float(r.ci95_high),
                   J_over_D_energy=1 + float(jei.loc[r.fold, "relative"]) if r.fold in jei.index else np.nan)
              for r in jd.itertuples()]
        fs += [dict(fold=f"cross: {d}", kind="cross-dataset (exposed, descriptive)", J_over_E_distance=r["J_distance"] / r["E_distance"],
                    J_over_D_energy=r["J_energy"] / r["D_energy"]) for d, r in cross.items()]
        pd.DataFrame(fs).to_csv(OUT / "fold_summary.csv", index=False)
        g2 = {d: bool(r["C1_descriptive"] and r["D1_descriptive"] and r["D2_descriptive"]) for d, r in cross.items()}
        ind_path = OUT / "independent" / "independent_results.json"       # written by exp57_independent.py evaluate
        ind = json.loads(ind_path.read_text(encoding="utf-8")) if ind_path.exists() else None
        g3 = bool(ind and ind.get("status") == "EVALUATED" and ind["G3"]["holds"])
        decision = ("PASS" if (g1 and all(g2.values()) and g3) else
                    "PARTIAL" if (g1 or any(g2.values())) else "FAIL")
        gate = dict(evaluated_utc=utc_now(), rule=CFG["gate_G"], G1=dict(passes=g1, folds=len(jd), folds_J_distance_better_than_E=g1_dist,
                    folds_J_energy_within_105pct_of_D=g1_energy), G2=dict(per_direction=g2, rows=cross, note="exposed cohorts; descriptive only"),
                    G3=dict(passes=g3, independent=ind or "no eligible independent motion-and-energy dataset evaluated"),
                    decision=decision, independent_confirmation_claimed=g3)
        write_json(OUT / "gate_G.json", gate)

        # ---------------- domain-shift associations (flight level) ----------------
        stats = pd.read_csv(RESULTS / "EXP51_motion_audit/flight_motion_statistics.csv").set_index("flight_id")
        per = []
        for d, x in gcd["directions"].items():
            f = pd.read_csv(E53 / d / "flight_metrics_target_test.csv.gz")
            f = f[(f.member == "ensemble") & (f.horizon_s == 60)]
            for m, t in ((x["joint_selected"], P), (x["joint_selected"], V), ("D_power_only", P), ("E_speed_only", V), ("EXP52_Persistence", V)):
                g = f[(f.model == m) & (f.target == t)]
                per.append(pd.DataFrame(dict(cohort=f"{d}:target_test", flight_id=g.flight_id,
                                             model="J" if m == x["joint_selected"] else m.replace("EXP52_", ""), target=t, mae60=g.m_cum_mae)))
        for fold in FOLDS:
            g = ft[(ft.fold == fold) & (ft.member == "ensemble") & (ft.horizon_s == 60)]
            for m, t in (("J", P), ("J", V), ("D_power_only", P), ("E_speed_only", V), ("Persistence", V)):
                q = g[(g.model == m) & (g.target == t)]
                per.append(pd.DataFrame(dict(cohort=fold, flight_id=q.flight_id, model=m, target=t, mae60=q.m_cum_mae)))
        per = pd.concat(per, ignore_index=True)
        flights = sorted(set(per.flight_id))
        pv = power_variability(flights)
        cov = pd.DataFrame(dict(flight_id=flights)).set_index("flight_id")
        cov["mean_power_w"] = stats.loc[flights, "power_mean_w"]
        cov["mean_hspeed_mps"] = stats.loc[flights, "hspeed_mean"]
        cov["median_abs_haccel_mps2"] = stats.loc[flights, "haccel_abs_median"]
        cov["hover_run_fraction"] = stats.loc[flights, "hover_run_fraction"]
        cov["power_variability_w"] = pd.Series(pv)
        cov["duration_s"] = stats.loc[flights, "seconds"]
        cov["native_sampling_hz"] = stats.loc[flights, "native_median_hz"]
        cov["hspeed_missing_fraction"] = stats.loc[flights, "hspeed_missing_fraction"]
        cov["dataset"] = stats.loc[flights, "dataset"]
        cov["uav_identity"] = [fl.split("_")[0] if ds == "AMOVFLY" else "M100" for fl, ds in zip(flights, cov.dataset)]
        per = per.join(cov, on="flight_id")
        per.to_csv(OUT / "domain_shift_flight_table.csv.gz", index=False)
        rng = np.random.default_rng(BS["seed"])
        rows = []
        numeric = ["mean_power_w", "mean_hspeed_mps", "median_abs_haccel_mps2", "hover_run_fraction", "power_variability_w",
                   "duration_s", "native_sampling_hz", "hspeed_missing_fraction"]
        for (cohort, model, target), g in per.groupby(["cohort", "model", "target"]):
            for c in numeric:
                x, y = g[c].to_numpy(float), g.mae60.to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 8 or np.nanstd(x[ok]) == 0:
                    continue
                rho = spearmanr(x[ok], y[ok])[0]
                idx = np.flatnonzero(ok)
                with warnings.catch_warnings():      # a resample with a constant covariate has no rank correlation: counted below
                    warnings.simplefilter("ignore", ConstantInputWarning)
                    boot = np.array([spearmanr(x[b], y[b])[0] for b in (rng.choice(idx, len(idx)) for _ in range(500))])
                rows.append(dict(cohort=cohort, model=model, target=target, covariate=c, flights=int(ok.sum()), spearman_rho=float(rho),
                                 ci95_low=float(np.nanquantile(boot, .025)), ci95_high=float(np.nanquantile(boot, .975)),
                                 bootstrap_replicates=500, bootstrap_defined_replicates=int(np.isfinite(boot).sum())))
            groups = [q.mae60.to_numpy(float) for _, q in g.groupby("uav_identity") if len(q) >= 3]
            if len(groups) >= 2:
                h, p = kruskal(*groups)
                rows.append(dict(cohort=cohort, model=model, target=target, covariate="uav_identity (Kruskal-Wallis)", flights=len(g),
                                 kruskal_h=float(h), kruskal_p=float(p)))
        pd.DataFrame(rows).to_csv(OUT / "domain_shift_associations.csv", index=False)

        # ---------------- exposure registry ----------------
        reg = [
            dict(cohort="AMOVFLY original train/validation/calibration", flights=None, first_scored_by="EXP02_06_pilot_v1 / EXP09_11_12_common3_bidir_v1", status="exposed (development)"),
            dict(cohort="AMOVFLY original test (41 flights)", flights=41, first_scored_by="EXP09_11_12_common3_bidir_v1", status="exposed"),
            dict(cohort="M100D (MDFA) all splits incl. test (27 flights)", flights=179, first_scored_by="EXP09_power_only_MDFA_v1 / EXP09_11_12_common3_bidir_v1", status="exposed"),
            dict(cohort="AMOVFLY LOUO folds UavG/UavR/UavY", flights=271, first_scored_by="EXP08_louo_v1 (V2-era LOUO)", status="exposed"),
            dict(cohort="AMOVFLY LOSO folds FAFS/FAVS/VAFS/VAVS/Random", flights=271, first_scored_by="EXP22_loso_fitting_v1", status="exposed"),
            dict(cohort="IDF-DS fixed-wing: 5 predetermined original logs", flights=5, first_scored_by="EXP47_independent_validation", status="exposed (power/energy only)"),
            dict(cohort="EXP41 bounded archive subset", flights=None, first_scored_by="EXP41_independent_validation_v1", status="exposed"),
            dict(cohort="KIOS DJI Matrice 300 (Zenodo 10.5281/zenodo.7643456), 7 flights", flights=7,
                 first_scored_by="EXP57_generalization (independent, frozen protocol)" if ind else "none",
                 status=(f"exposed by V5 EXP57 under frozen protocol {ind.get('protocol_sha256', '')[:12]}; {ind.get('status')}" if ind
                         else "eligible, untouched (protocol not yet evaluated)")),
        ]
        am_path = OUT / "independent" / "amendment_1" / "independent_results.json"
        if am_path.exists():                     # the exploratory amendment computed model errors on KIOS: record that exposure too
            am = json.loads(am_path.read_text(encoding="utf-8"))
            reg.append(dict(cohort="KIOS DJI Matrice 300, post-freeze Amendment 1 (mV/mA to V/A)", flights=int(am.get("flights_with_origins", 7)),
                            first_scored_by="EXP57_generalization (Amendment 1, exploratory)",
                            status=f"exposed: model errors computed under {am.get('status_label')} (amendment {am.get('amendment_sha256', '')[:12]}); "
                                   "not a confirmatory test"))
        for r in reg:
            for folder in str(r["first_scored_by"]).split(" / "):
                name = folder.split(" ")[0]
                if name.startswith("EXP") and not (RESULTS / name).exists():
                    raise FileNotFoundError(f"exposure registry references a missing folder: {name}")
        pd.DataFrame(reg).to_csv(OUT / "exposure_registry.csv", index=False)
        write_json(OUT / "verification.json", dict(completed_utc=utc_now(), folds=list(FOLDS), gate_G=decision,
                                                   independent_confirmation_claimed=g3))
        log.close("completed", "results/EXP57_generalization/", note=f"Gate G {decision}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
