"""EXP62 step 1: domain-shift diagnostics from stored data and V5 predictions (Master Prompt V6 section 9).

No model is trained. Flight-level statistics come from the EXP33 causal 1 Hz grids (same series as V5).
Error decompositions use the stored V5 predictions (EXP52 learned speed candidate L and statistical methods,
EXP53 E_speed_only and the selected joint model J). Target-test cohorts were scored in V5 and are exposed:
their decomposition here is diagnostic and, because it informs the V6 intervention design, any later V6
target-test result is exploratory. The flight is the statistical unit throughout.

Writes results/EXP62_regime_aware_forecasting/diagnostics/.
"""
import json
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats as sps

from energycast_v5.experiment_data import direction_data, frames_for
from energycast_v5.motion_data import splits
from energycast_v6.common import PROJECT, RESULTS, RunLog, environment, git_state, utc_now, write_json
from energycast_v6.evaluation import flight_mean, origin_errors, paired_bootstrap
from energycast_v6.regimes import LOW_SPEED_MPS, REGIMES, regime_labels

OUT = RESULTS / "EXP62_regime_aware_forecasting" / "diagnostics"
E52, E53 = RESULTS / "EXP52_speed_forecasting", RESULTS / "EXP53_joint_energy_motion"
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
COHORTS = ("validation", "source_test", "target_test")
V = "hspeed_mps"
SEED = 6201


def acf(x, lag):
    x = x[np.isfinite(x)]
    if len(x) <= lag + 2 or np.std(x) == 0:
        return np.nan
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])


def flight_statistics():
    tab = splits()
    e51 = pd.read_csv(RESULTS / "EXP51_motion_audit/flight_motion_statistics.csv")
    rows = []
    frames = frames_for(tab.flight_id.tolist())
    for _, r in tab.iterrows():
        f = frames[r.flight_id]
        v, p, vz, ha = f.hspeed_mps.to_numpy(), f.power_w.to_numpy(), f.vspeed_up_mps.to_numpy(), f.haccel_mps2.to_numpy()
        low = v < LOW_SPEED_MPS
        valid = np.isfinite(v)
        trans = np.diff(low[valid].astype(int))
        minutes = max(valid.sum() / 60.0, 1e-9)
        rows.append(dict(flight_id=r.flight_id, dataset=r.dataset, uav_id=r.uav_id, scenario=r.scenario, split=r.split,
                         power_std_w=float(np.nanstd(p)), power_cv=float(np.nanstd(p) / max(np.nanmean(p), 1e-9)),
                         hspeed_std=float(np.nanstd(v)), vspeed_abs_mean=float(np.nanmean(np.abs(vz))),
                         vspeed_abs_p95=float(np.nanquantile(np.abs(vz), .95)),
                         vertical_fraction=float(np.nanmean(np.abs(vz) >= 1.0)),
                         haccel_abs_mean=float(np.nanmean(np.abs(ha))),
                         hover_to_motion_per_min=float((trans == -1).sum() / minutes),
                         motion_to_hover_per_min=float((trans == 1).sum() / minutes),
                         speed_acf_lag1=acf(v, 1), speed_acf_lag10=acf(v, 10), speed_acf_lag30=acf(v, 30),
                         power_acf_lag10=acf(p, 10)))
    out = pd.DataFrame(rows).merge(e51.drop(columns=["dataset", "split"]), on="flight_id", how="left")
    out["joint_origin_fraction"] = out.joint_task_origins / np.maximum((out.seconds - 90) / 5.0, 1)
    return out


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return np.nan
    gt = (a[:, None] > b[None]).mean()
    lt = (a[:, None] < b[None]).mean()
    return float(gt - lt)


def dataset_comparison(fs):
    cols = ["seconds", "native_median_hz", "power_missing_fraction", "hspeed_missing_fraction", "power_mean_w", "power_std_w",
            "power_cv", "hspeed_mean", "hspeed_std", "hspeed_p95", "haccel_abs_median", "haccel_abs_mean", "vspeed_abs_mean",
            "vspeed_abs_p95", "vertical_fraction", "hover_run_fraction", "near_zero_0p5_fraction", "hover_to_motion_per_min",
            "motion_to_hover_per_min", "speed_acf_lag1", "speed_acf_lag10", "speed_acf_lag30", "power_acf_lag10",
            "joint_task_origins", "joint_origin_fraction", "max_staleness_s"]
    rows = []
    a, m = fs[fs.dataset == "AMOVFLY"], fs[fs.dataset == "M100D"]
    for c in cols:
        x, y = a[c].dropna(), m[c].dropna()
        u = sps.mannwhitneyu(x, y) if len(x) and len(y) else None
        rows.append(dict(statistic=c, AMOVFLY_flights=len(x), AMOVFLY_median=x.median(), AMOVFLY_q25=x.quantile(.25),
                         AMOVFLY_q75=x.quantile(.75), M100D_flights=len(y), M100D_median=y.median(), M100D_q25=y.quantile(.25),
                         M100D_q75=y.quantile(.75), cliffs_delta_AMOVFLY_vs_M100D=cliffs_delta(x, y),
                         mannwhitney_p=float(u.pvalue) if u is not None else np.nan))
    return pd.DataFrame(rows)


def cohort_predictions(direction, cohort, gate_b):
    """Truth, regimes and stored speed predictions for one cohort (origin order checked)."""
    with np.load(E52 / direction / f"predictions_{cohort}.npz") as z:
        e52 = {k: z[k] for k in z.files}
    t = np.load(E53 / direction / "truth.npz")
    assert (t[f"{cohort}_flight_id"] == e52["flight_id"]).all() and (t[f"{cohort}_origin_s"] == e52["origin_s"]).all()
    preds = {"Persistence": e52["Persistence"], "SelectedMA": e52["SelectedMA"], "L_EXP52": e52[gate_b["learned_candidate"]]}
    for job, name in (("E_speed_only", "E_V5"), ("G_joint_integrated", "J_V5")):
        with np.load(E53 / direction / f"pred_{job}_{cohort}.npz") as z:
            preds[name] = z[f"{V}_ensemble"]
    return e52["flight_id"], e52["truth_speed"], preds


def regime_error_rows(direction, cohort, flights, truth, preds, labels):
    rows, comps = [], []
    for reg in ("all",) + REGIMES:
        m = np.ones(len(labels), bool) if reg == "all" else labels == reg
        nf = int(pd.unique(flights[m]).size)
        base = dict(direction=direction, cohort=cohort, regime=reg, origins=int(m.sum()), origin_share=float(m.mean()), flights=nf,
                    sufficient=bool(nf >= 5))
        per = {}
        for name, p in preds.items():
            e = origin_errors(p, truth, V, 60)
            fa, fb = flight_mean(np.abs(e), flights, m), flight_mean(e, flights, m)
            fo = flight_mean((e > 1e-9).astype(float), flights, m)
            per[name] = fa
            base.update({f"{name}_mae": float(fa.mean()) if nf else np.nan, f"{name}_bias": float(fb.mean()) if nf else np.nan,
                         f"{name}_over_rate": float(fo.mean()) if nf else np.nan,
                         f"{name}_origin_bias_sum_m": float(e[m].sum())})
        rows.append(base)
        if nf >= 5:
            for a, b in (("L_EXP52", "Persistence"), ("L_EXP52", "SelectedMA"), ("E_V5", "Persistence"), ("J_V5", "E_V5")):
                comps.append(dict(direction=direction, cohort=cohort, regime=reg, comparison=f"{a} - {b}",
                                  **paired_bootstrap(per[a], per[b], 2000, SEED)))
    return rows, comps


def floor_rows(direction, data):
    """How often the V5 speed scale is set by the source floor (window std below it), per cohort."""
    tr = data["train"]
    std = tr.x[:, :, 1].reshape(-1).astype(np.float64).std()
    floor = max(B52["floor_minimum"][V], .1 * std)
    rows = []
    for cohort in COHORTS:
        x = data[cohort].x[:, :, 1]
        w_std = x.std(axis=1)
        rows.append(dict(direction=direction, cohort=cohort, source_speed_floor_mps=floor,
                         share_windows_floor_bound=float((w_std < floor).mean()),
                         median_window_speed_std=float(np.median(w_std)), median_current_speed=float(np.median(x[:, -1]))))
    return rows


def associations(direction, flights, truth, preds, fs):
    """Per target-test flight: ratio of L to Persistence 60 s distance MAE versus flight covariates (Spearman, bootstrap CI)."""
    fl = flight_mean(np.abs(origin_errors(preds["L_EXP52"], truth, V, 60)), flights)
    fp = flight_mean(np.abs(origin_errors(preds["Persistence"], truth, V, 60)), flights)
    fb = flight_mean(origin_errors(preds["L_EXP52"], truth, V, 60), flights)
    frame = pd.DataFrame(dict(ratio=fl / fp, bias=fb)).join(fs.set_index("flight_id"))
    rows = []
    rng = np.random.default_rng(SEED)
    for outcome in ("ratio", "bias"):
        for cov in ("hover_run_fraction", "vertical_fraction", "hspeed_mean", "hspeed_std", "power_mean_w", "seconds",
                    "hover_to_motion_per_min", "speed_acf_lag10"):
            d = frame[[outcome, cov]].dropna()
            if len(d) < 5:
                continue
            rho = sps.spearmanr(d[outcome], d[cov]).statistic
            boot = []
            for _ in range(1000):
                s = d.iloc[rng.integers(0, len(d), len(d))]
                if s[cov].nunique() > 1 and s[outcome].nunique() > 1:
                    boot.append(sps.spearmanr(s[outcome], s[cov]).statistic)
            rows.append(dict(direction=direction, cohort="target_test (exposed)", outcome=outcome, covariate=cov, flights=len(d),
                             spearman_rho=float(rho), ci95_low=float(np.nanquantile(boot, .025)),
                             ci95_high=float(np.nanquantile(boot, .975))))
    return rows


def main():
    log = RunLog("EXP62-domain-shift-diagnostics", Path(__file__))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        fs = flight_statistics()
        fs.to_csv(OUT / "flight_statistics.csv.gz", index=False)
        dataset_comparison(fs).to_csv(OUT / "dataset_comparison.csv", index=False)
        gate_b = json.loads((E52 / "gate_B.json").read_text(encoding="utf-8"))["directions"]
        reg_dist, err_rows, comps, floors, assoc = [], [], [], [], []
        for d in DIRS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            src, tgt = d.split("_to_")
            for split in ("train", "validation", "calibration", "source_test", "target_test"):
                labels = regime_labels(data[split].x)
                fl = data[split].flight_id
                ds = tgt if split == "target_test" else src
                for reg in REGIMES:
                    m = labels == reg
                    reg_dist.append(dict(direction=d, dataset=ds, split=split if split != "train" else "train(capped 12,000)",
                                         regime=reg, origins=int(m.sum()), origin_share=float(m.mean()),
                                         flights_with_regime=int(pd.unique(fl[m]).size), flights=int(pd.unique(fl).size)))
            for cohort in COHORTS:
                flights, truth, preds = cohort_predictions(d, cohort, gate_b[d])
                labels = regime_labels(data[cohort].x)
                assert len(labels) == len(flights) and (data[cohort].flight_id == flights).all()
                r, c = regime_error_rows(d, cohort, flights, truth, preds, labels)
                err_rows += r
                comps += c
                if cohort == "target_test":
                    assoc += associations(d, flights, truth, preds, fs)
            floors += floor_rows(d, data)
        # regime distribution per dataset is identical in both directions for the same split; keep one copy per dataset/split
        rd = pd.DataFrame(reg_dist)
        rd.to_csv(OUT / "regime_distribution.csv", index=False)
        pd.DataFrame(err_rows).to_csv(OUT / "regime_errors.csv", index=False)
        pd.DataFrame(comps).to_csv(OUT / "regime_paired_comparisons.csv", index=False)
        pd.DataFrame(floors).to_csv(OUT / "speed_floor_audit.csv", index=False)
        pd.DataFrame(assoc).to_csv(OUT / "flight_associations.csv", index=False)
        write_json(OUT / "provenance.json", dict(created_utc=utc_now(), git=git_state(), environment=environment(),
                                                 exposure="target_test and source_test cohorts were scored in V5; decompositions here are diagnostic",
                                                 regime_thresholds=dict(low_speed_mps=LOW_SPEED_MPS, trend_mps_per_5s=1.0, vertical_mps=1.0),
                                                 bootstrap=dict(replicates=2000, seed=SEED)))
        log.close("completed", "results/EXP62_regime_aware_forecasting/diagnostics/", note=f"{len(fs)} flights")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
