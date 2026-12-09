"""R1 revision, Phase 3 (WP3.2 item 2): the kinematic power model of configs/r1/R1_baselines.json, version 3, approved by
Hoang Duc Tai on 2026-12-08.

    .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_20_kinematic_power.py

Model. Ordinary least squares of per-second power on eight fixed features of the same second,
    phi = [1, v, v^2, v^3, a_h, max(w, 0), max(-w, 0), |a|]
(v horizontal speed, a_h horizontal acceleration, w vertical speed up, |a| acceleration norm), fitted on every second of the
training flights with all five channels finite. No feature is chosen on any result; no regularisation.

Forecast from origin t (the last second of the 30-s window), 60 s ahead:
    absolute         P_hat(t+h) = beta . phi(t+h)
    window-anchored  P_hat(t+h) = mean_window(P) + beta . phi(t+h) - mean_window(beta . phi)
clipped at 0 W. Future features: v_hat from the driving source, a_h(t+1) = v_hat(t+1) - v(t) and then the first difference of
v_hat (amendment 2), w and |a| held at their current value in every variant. Driving sources: (a) constant speed, (b) the
stored Speed-TCN 3-seed ensemble, (c) the recorded future speed (oracle; tabulated, never paired).

Form (amendment 1): the one with the lower 60-s cumulative-energy MAE (macro-flight) on source validation with source (a),
separately for each training dataset; on a tie, the absolute form. Folds: coefficients refitted per fold, form of the
AMOVFLY direction, not chosen again.

Every reference value is read from a stored prediction file and its 60-s macro MAE is checked against the stored table
before any comparison (results/final_phase/all_horizon_results.csv; results/EXP57_generalization/fold_metrics_macro_flight.csv).
Comparisons: mean paired per-flight difference of the 60-s cumulative-energy MAE, flight bootstrap (2,000 replicates, seed
1801), descriptive, outside the Holm families. Helpers imported, not changed: scripts/final/fp_all_horizons.py (models_for,
boot_ci) and scripts/v5/exp57_fit.py (fold_data, FOLDS).

Writes results/R1_baselines/kinematic/: fits.csv, coefficients.csv, selection.csv, metrics_all_horizons.csv, paired_60s.csv,
fold_metrics_all_horizons.csv, folds_60s.csv, decision_rule.csv, checks.csv, summary.json; predictions (not results) to
checkpoints/r1/baselines/kinematic/.
"""
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
for _p in (PROJECT / "src", PROJECT / "scripts" / "v5", PROJECT / "scripts" / "v6", PROJECT / "scripts" / "final"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp57_fit as F57  # noqa: E402  (fold windows and fold list; imported, not changed)
import fp_all_horizons as FP  # noqa: E402  (reference trajectories and bootstrap CI; imported, not changed)
from energycast_final.common import RESULTS, utc_now  # noqa: E402
from energycast_final.evaluation import HORIZONS, flight_mae, macro_mae, paired, per_flight, summarise  # noqa: E402
from energycast_v5.experiment_data import direction_data, frames_for  # noqa: E402
from energycast_v5.motion_data import CHANNELS, splits  # noqa: E402

CFG = json.loads((PROJECT / "configs/r1/R1_baselines.json").read_text(encoding="utf-8"))
assert CFG["version"] == 3 and CFG["approval"]["approved_by"] and CFG["approval"]["approved_on"], "protocol not approved"
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = RESULTS / "R1_baselines" / "kinematic"
CK = PROJECT / "checkpoints" / "r1" / "baselines" / "kinematic"
ALLH = RESULTS / "final_phase" / "all_horizon_results.csv"
R57 = RESULTS / "EXP57_generalization"
P, V = "power_w", "hspeed_mps"
DIRECTIONS = {"AMOVFLY_to_M100D": "AMOVFLY", "M100D_to_AMOVFLY": "M100D"}
REPORTED = ("source_test", "target_test")
FEATURES = ["intercept", "v", "v2", "v3", "a_h", "w_up", "w_down", "accel_norm"]
FORMS = ("absolute", "window_anchored")
SOURCES = {"a_constant_speed": "Kinematic power model, constant speed",
           "b_speed_tcn": "Kinematic power model, Speed-TCN speed",
           "c_recorded_speed_oracle": "Kinematic power model, recorded speed (oracle)"}
PAIRED_SOURCES = ("a_constant_speed", "b_speed_tcn")
MA, PTCN, STCN = "Source-selected MA", "Power-TCN", "Speed-TCN"
DIRECT = "Direct TCN (global standardisation)"
BOOT_REPS, BOOT_SEED = 2000, 1801
DUP_MAIN = "UavR_P0A30VarS8_1"      # AMOVFLY test flight whose telemetry the training flight UavR_P0A30VarS8_8 repeats
DUP_FOLD_DROP = "UavR_P0A30VarS8_8"  # second copy in the UavR and FAVS fold tests (the copy kept is in Flight_info.csv)
DUP_FOLDS = ("LOUO_UavR", "LOSO_FAVS")
RTOL = 1e-9
RTOL_FOLD = 1e-6  # the EXP57 fold table was computed in single precision (as in scripts/r1/r1_18)
CHECKS = []


def check(what, value, stored, rtol=RTOL):
    ok = bool(np.isclose(value, stored, rtol=rtol, atol=1e-12))
    CHECKS.append(dict(check=what, recomputed=float(value), stored=float(stored), rtol=rtol, equal=ok))
    assert ok, (what, value, stored)


def phi(v, a, w, acc):
    v, a, w, acc = (np.asarray(z, np.float64) for z in (v, a, w, acc))
    return np.stack([np.ones_like(v), v, v ** 2, v ** 3, a, np.maximum(w, 0.0), np.maximum(-w, 0.0), acc], axis=-1)


def fit(flights, fit_id):
    t0, c0 = time.perf_counter(), time.process_time()
    frames = frames_for(sorted(flights))
    rows = []
    for frame in frames.values():
        m = frame[list(CHANNELS)].to_numpy(np.float64)
        rows.append(m[np.isfinite(m).all(axis=1)])
    m = np.concatenate(rows)
    a = phi(m[:, 1], m[:, 2], m[:, 3], m[:, 4])
    y = m[:, 0]
    beta = np.linalg.lstsq(a, y, rcond=None)[0]
    r2 = 1.0 - float(((y - a @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    info = dict(fit_id=fit_id, flights=len(frames), rows=int(len(y)), train_r2=r2, wall_s=time.perf_counter() - t0,
                cpu_s=time.process_time() - c0)
    return beta, info


def forecast(beta, x, v_hat, form):
    """60-s power trajectory; w and |a| held at their current value, a_h from the current speed (amendment 2)."""
    x = np.asarray(x, np.float64)
    v_hat = np.asarray(v_hat, np.float64)
    v0, w0, acc0 = x[:, -1, 1], x[:, -1, 3], x[:, -1, 4]
    a_hat = np.diff(np.concatenate([v0[:, None], v_hat], axis=1), axis=1)
    n, h = v_hat.shape
    future = phi(v_hat, a_hat, np.repeat(w0[:, None], h, 1), np.repeat(acc0[:, None], h, 1)) @ beta
    if form == "absolute":
        p = future
    else:
        window = phi(x[:, :, 1], x[:, :, 2], x[:, :, 3], x[:, :, 4]) @ beta
        p = x[:, :, 0].mean(axis=1)[:, None] + future - window.mean(axis=1)[:, None]
    return np.clip(p, 0.0, None)


def constant(x):
    return np.repeat(np.asarray(x, np.float64)[:, -1, 1][:, None], 60, axis=1)


def metric_rows(pred, w_power, flights, keys):
    pf = per_flight(pred, w_power, flights, P)
    out = []
    for r in summarise(pf).to_dict("records"):
        g = pf[pf.horizon_s == r["horizon_s"]].set_index("flight_id")
        lo, hi = FP.boot_ci(g.cum_ae)
        elo, ehi = FP.boot_ci(g.end_ae)
        out.append(dict(**keys, **r, cum_mae_ci95_low=lo, cum_mae_ci95_high=hi, end_mae_ci95_low=elo, end_mae_ci95_high=ehi))
    return out


def pair_rows(cand, refs, keys, drop=None):
    out = []
    for ref_name, ref in refs.items():
        a, b = cand, ref
        if drop is not None:
            assert drop in a.index and drop in b.index, drop
            a, b = a.drop(drop), b.drop(drop)
        st = paired(a, b, BOOT_REPS, BOOT_SEED)
        out.append(dict(**keys, reference=ref_name, flights_dropped=drop or "", **st,
                        mae_ratio=st["candidate_mean"] / st["reference_mean"]))
    return out


def main_split(allh):
    gate_b_all = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"]
    tab = splits()
    fits, coefs, sel, metrics, pairs, rule = [], [], [], [], [], []
    forms = {}
    for d, src in DIRECTIONS.items():
        data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
        beta, info = fit(tab[(tab.dataset == src) & (tab.split == "train")].flight_id.tolist(), d)
        fits.append(dict(**info, scope="main", direction=d))
        coefs += [dict(fit_id=d, feature=k, beta=float(b)) for k, b in zip(FEATURES, beta)]
        w = data["validation"]
        score = {f: macro_mae(forecast(beta, w.x, constant(w.x), f), w.power, w.flight_id, P, 60, "cum") for f in FORMS}
        chosen = "absolute" if score["absolute"] <= score["window_anchored"] else "window_anchored"
        forms[d] = chosen
        sel += [dict(direction=d, split="validation", source="a_constant_speed", form=f, cum_mae_60s_wh=score[f],
                     chosen=(f == chosen)) for f in FORMS]
        for s in REPORTED:
            w = data[s]
            refs_all, _, _, _ = FP.models_for(d, s, w, gate_b_all[d])
            y, f = w.power.astype(np.float64), w.flight_id
            stored = allh[(allh.direction == d) & (allh.split == s) & (allh.horizon_s == 60)]
            for t, name in ((P, MA), (P, PTCN), (V, STCN)):
                truth = y if t == P else w.speed.astype(np.float64)
                val = macro_mae(np.asarray(refs_all[t][name], np.float64), truth, f, t, 60, "cum")
                check(f"{d} {s} {t} {name} 60-s cum MAE", val, stored[(stored.target == t) & (stored.model == name)].cum_mae.iloc[0])
            drive = {"a_constant_speed": constant(w.x), "b_speed_tcn": np.asarray(refs_all[V][STCN], np.float64),
                     "c_recorded_speed_oracle": w.speed.astype(np.float64)}
            refs = {MA: flight_mae(np.asarray(refs_all[P][MA], np.float64), y, f, P, 60, "cum"),
                    PTCN: flight_mae(np.asarray(refs_all[P][PTCN], np.float64), y, f, P, 60, "cum")}
            CK.mkdir(parents=True, exist_ok=True)
            preds = {}
            for src_name, v_hat in drive.items():
                pred = forecast(beta, w.x, v_hat, chosen)
                assert np.isfinite(pred).all()
                preds[src_name] = pred.astype(np.float32)
                keys = dict(direction=d, split=s, target=P, model=SOURCES[src_name], source=src_name, form=chosen)
                metrics += metric_rows(pred, y, f, keys)
                if src_name in PAIRED_SOURCES:
                    cand = flight_mae(pred, y, f, P, 60, "cum")
                    pk = dict(direction=d, split=s, horizon_s=60, kind="cum", candidate=SOURCES[src_name], source=src_name, form=chosen)
                    pairs += pair_rows(cand, refs, pk)
                    if d == "AMOVFLY_to_M100D" and s == "source_test":
                        pairs += pair_rows(cand, refs, pk, drop=DUP_MAIN)
                    table = stored[(stored.target == P) & ~stored.model.isin(["Oracle"])].set_index("model").cum_mae
                    main_models = FP.MAIN_SPEC["power_models"] + [DIRECT]
                    rule.append(dict(direction=d, split=s, candidate=SOURCES[src_name], cum_mae_60s=float(cand.mean()),
                                     lowest_main_table_model=table.loc[main_models].idxmin(),
                                     lowest_main_table_mae=float(table.loc[main_models].min()),
                                     lower_than_every_main_table_model=bool(cand.mean() < table.loc[main_models].min()),
                                     lowest_any_stored_model=table.idxmin(), lowest_any_stored_mae=float(table.min()),
                                     lower_than_every_stored_model=bool(cand.mean() < table.min())))
            np.savez_compressed(CK / f"pred_{d}_{s}.npz", flight_id=f, origin_s=w.origin_s, **preds)
            print(d, s, "done", flush=True)
    return forms, fits, coefs, sel, metrics, pairs, rule


def folds(form):
    stored = pd.read_csv(R57 / "fold_metrics_macro_flight.csv")
    stored = stored[(stored.member == "ensemble") & (stored.horizon_s == 60)]
    fits, coefs, metrics, pairs = [], [], [], []
    for fold in F57.FOLDS:
        fd, table = F57.fold_data(fold)
        beta, info = fit(table[table.split == "train"].flight_id.tolist(), fold)
        fits.append(dict(**info, scope="fold", direction="AMOVFLY fold", fold=fold))
        coefs += [dict(fit_id=fold, feature=k, beta=float(b)) for k, b in zip(FEATURES, beta)]
        w = fd["test"]
        with np.load(R57 / "folds" / fold / "predictions_test.npz", allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        assert (z["flight_id"] == w.flight_id).all() and (z["origin_s"] == w.origin_s).all(), fold
        assert np.allclose(z["truth_power"], w.power) and np.allclose(z["truth_speed"], w.speed), fold
        assert np.array_equal(z["Persistence__hspeed_mps_ensemble"], constant(w.x).astype(np.float32)), fold
        y, f = w.power.astype(np.float64), w.flight_id
        refs_pred = {MA: z["SelectedMA_power__power_w_ensemble"], PTCN: z["D_power_only__power_w_ensemble"]}
        for name, internal in ((MA, "SelectedMA_power"), (PTCN, "D_power_only")):
            val = macro_mae(np.asarray(refs_pred[name], np.float64), y, f, P, 60, "cum")
            check(f"{fold} {name} 60-s cum MAE", val,
                  stored[(stored.fold == fold) & (stored.model == internal) & (stored.target == P)].m_cum_mae.iloc[0],
                  rtol=RTOL_FOLD)
        refs = {k: flight_mae(np.asarray(v, np.float64), y, f, P, 60, "cum") for k, v in refs_pred.items()}
        drive = {"a_constant_speed": constant(w.x), "b_speed_tcn": np.asarray(z["E_speed_only__hspeed_mps_ensemble"], np.float64),
                 "c_recorded_speed_oracle": w.speed.astype(np.float64)}
        preds = {}
        for src_name, v_hat in drive.items():
            pred = forecast(beta, w.x, v_hat, form)
            preds[src_name] = pred.astype(np.float32)
            metrics += metric_rows(pred, y, f, dict(fold=fold, split="test", target=P, model=SOURCES[src_name], source=src_name,
                                                    form=form))
            if src_name in PAIRED_SOURCES:
                cand = flight_mae(pred, y, f, P, 60, "cum")
                pk = dict(fold=fold, split="test", horizon_s=60, kind="cum", candidate=SOURCES[src_name], source=src_name, form=form)
                pairs += pair_rows(cand, refs, pk)
                if fold in DUP_FOLDS:
                    pairs += pair_rows(cand, refs, pk, drop=DUP_FOLD_DROP)
        np.savez_compressed(CK / f"pred_fold_{fold}_test.npz", flight_id=f, origin_s=w.origin_s, **preds)
        print(fold, "done", flush=True)
    return fits, coefs, metrics, pairs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allh = pd.read_csv(ALLH)
    forms, fits, coefs, sel, metrics, pairs, rule = main_split(allh)
    ffits, fcoefs, fmetrics, fpairs = folds(forms["AMOVFLY_to_M100D"])
    pd.DataFrame(fits + ffits).to_csv(OUT / "fits.csv", index=False)
    pd.DataFrame(coefs + fcoefs).to_csv(OUT / "coefficients.csv", index=False)
    pd.DataFrame(sel).to_csv(OUT / "selection.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "metrics_all_horizons.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "paired_60s.csv", index=False)
    pd.DataFrame(fmetrics).to_csv(OUT / "fold_metrics_all_horizons.csv", index=False)
    pd.DataFrame(fpairs).to_csv(OUT / "folds_60s.csv", index=False)
    pd.DataFrame(rule).to_csv(OUT / "decision_rule.csv", index=False)
    pd.DataFrame(CHECKS).to_csv(OUT / "checks.csv", index=False)
    pr, fp_, ru = pd.DataFrame(pairs), pd.DataFrame(fpairs), pd.DataFrame(rule)
    full = pr[pr.flights_dropped == ""]
    summary = dict(
        status="DESCRIPTIVE (protocol configs/r1/R1_baselines.json version 3; exploratory: every test cohort was scored before)",
        created_utc=utc_now(), approved_by=CFG["approval"]["approved_by"], approved_on=CFG["approval"]["approved_on"],
        forms=forms, fold_form=forms["AMOVFLY_to_M100D"], checks=len(CHECKS), all_checks_equal=all(c["equal"] for c in CHECKS),
        fits=len(fits) + len(ffits), total_fit_wall_s=float(sum(r["wall_s"] for r in fits + ffits)),
        decision_rule_triggered=bool(ru.lower_than_every_main_table_model[ru.split == "source_test"].any()),
        comparisons_main=int(len(full)), ci_below_zero_main=int((full.ci_high < 0).sum()), ci_above_zero_main=int((full.ci_low > 0).sum()),
        folds_ci_below_zero=int((fp_[fp_.flights_dropped == ""].ci_high < 0).sum()),
        folds_ci_above_zero=int((fp_[fp_.flights_dropped == ""].ci_low > 0).sum()),
        folds_comparisons=int((fp_.flights_dropped == "").sum()),
        bootstrap=dict(replicates=BOOT_REPS, seed=BOOT_SEED, unit="flight", ci_of_tables="fp_all_horizons.boot_ci (1,000, seed 7601)"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
