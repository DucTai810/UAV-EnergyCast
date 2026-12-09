"""EXP70 evaluation (configs/final/EXP70_residual_forecasting.json).

Order of operations (enforced in code):
  1. Source validation only: metrics of every model, gate FINAL-R inputs and decision, learning-rate selections.
     Written to results/EXP70_residual_forecasting/source_selection_lock.json and gate_R.json before step 2.
  2. Calibration, source-test and target-test metrics (both test cohorts are exposed: exploratory), paired
     flight-bootstrap comparisons, seed-level results, correction magnitude and diagnostic strata.

Usage: exp70_evaluate.py            (both directions; fails if a fit is missing)
"""
import json
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import CONFIGS, PROJECT, RESULTS, RunLog, result_dir, sha256, utc_now, write_json
from energycast_final.evaluation import (HORIZONS, macro_mae, mean_over_horizons, flight_mae, paired, per_flight, summarise)
from energycast_v5.experiment_data import direction_data
from energycast_v5.frozen_v4 import selected_ma_window
from energycast_v6.regimes import regime_labels

CFG = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = result_dir("EXP70")
P, V = "power_w", "hspeed_mps"
DIRECTIONS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "calibration", "source_test", "target_test")
SHORT = {P: "P", V: "V"}
HIST = {P: "D_power_only", V: "E_speed_only"}
BOOT = CFG["bootstrap"]


def statistical(x, idx, window):
    last = x[:, -1, idx]
    return {"Persistence": np.repeat(last[:, None], 60, 1), "MA30": np.repeat(x[:, :, idx].mean(1)[:, None], 60, 1),
            "SelectedMA": np.repeat(x[:, -window:, idx].mean(1)[:, None], 60, 1)}


def load_models(direction, data, truth):
    """{target: {model: {split: {"ensemble": arr, "seed42": arr, ...}}}} for every model in the comparison."""
    e52 = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"][direction]
    ma = {P: selected_ma_window(direction),
          V: json.loads((RESULTS / "EXP52_speed_forecasting" / direction / "statistical_selection.json").read_text(encoding="utf-8"))["selected_ma_window_s"]}
    out = {P: {}, V: {}}
    for s in SPLITS:
        x = data[s].x
        for t, idx in ((P, 0), (V, 1)):
            for name, arr in statistical(x, idx, ma[t]).items():
                out[t].setdefault(name, {})[s] = {"ensemble": arr.astype(np.float32)}
        z52 = np.load(RESULTS / "EXP52_speed_forecasting" / direction / f"predictions_{s}.npz")
        assert (z52["flight_id"] == data[s].flight_id).all() and (z52["origin_s"] == data[s].origin_s).all()
        for name in ("Persistence", "MA30", "SelectedMA"):   # recomputed statistical speed must equal EXP52's
            assert np.allclose(z52[name], out[V][name][s]["ensemble"], atol=1e-4), (direction, s, name)
        fam = e52["learned_candidate"].removesuffix("_ensemble")
        out[V].setdefault("L", {})[s] = {"ensemble": z52[e52["learned_candidate"]],
                                         **{f"seed{k}": z52[f"{fam}_seed{k}"] for k in (42, 43, 44) if f"{fam}_seed{k}" in z52}}

    def npz_model(t, name, folder, file_name):
        for s in SPLITS:
            z = np.load(folder / f"pred_{file_name}_{s}.npz")
            # EXP53 prediction files carry no index; their order is that of the same folder's truth.npz (fix 2026-12-05: the
            # first run stopped here with a KeyError before any metric, lock or gate was computed)
            idx = z if "flight_id" in z.files else {k: np.load(folder / "truth.npz")[f"{s}_{k}"] for k in ("flight_id", "origin_s")}
            assert (idx["flight_id"] == data[s].flight_id).all() and (idx["origin_s"] == data[s].origin_s).all(), (name, s)
            out[t].setdefault(name, {})[s] = {k.removeprefix(f"{t}_"): z[k] for k in z.files if k.startswith(t + "_")}

    e53 = RESULTS / "EXP53_joint_energy_motion" / direction
    npz_model(P, "D_power_only", e53, "D_power_only")
    npz_model(V, "E_speed_only", e53, "E_speed_only")
    e61 = RESULTS / "EXP61_adaptive_energy_motion" / direction
    for t in (P, V):
        npz_model(t, "ACEM_G", e61, "ACEM_G")
    e70 = OUT / direction
    for t in (P, V):
        for job in ("RES_local", "RES_fixed", "DIRECT_global", "RES_local_pw"):
            name = f"{job}_{SHORT[t]}"
            if job == "RES_local" and t == V and CFG["anchors_source_selected"][V][direction] == 30:
                out[t]["RES_local"] = out[t]["E_speed_only"]    # identical model (config not_refitted; REPRO_E)
                continue
            npz_model(t, {"RES_local_pw": "RES_local_pointwise"}.get(job, job), e70, name)
        npz_model(t, "RIDGE_residual", e70, "RIDGE_residual")
    return out, ma


def truth_of(data):
    return {s: {P: data[s].power, V: data[s].speed} for s in SPLITS}


def gate_direction(direction, models, truth, flights):
    s = "validation"
    res = dict(direction=direction, targets={})
    advanced = []
    for t in (P, V):
        y, f = truth[s][t], flights[s]
        m = {k: v[s]["ensemble"] for k, v in models[t].items()}
        fm = {k: flight_mae(p, y, f, t) for k, p in m.items()}
        hist = HIST[t]
        r1 = paired(fm[hist], fm["DIRECT_global"], BOOT["replicates"], BOOT["seed"])
        r1_ok = r1["candidate_mean"] <= .95 * r1["reference_mean"] and r1["ci_high"] < 0
        cands = {}
        for c in ("RES_local", "RES_fixed"):
            if c == "RES_local" and t == V and CFG["anchors_source_selected"][V][direction] == 30:
                cands[c] = dict(applicable=False, reason="identical to the historical E_speed_only (anchor MA30)")
                continue
            vs_hist = paired(fm[c], fm[hist], BOOT["replicates"], BOOT["seed"], level=.975)
            vs_ma = paired(fm[c], fm["SelectedMA"], BOOT["replicates"], BOOT["seed"], level=.975)
            h5c, h5h = mean_over_horizons(m[c], y, f, t), mean_over_horizons(m[hist], y, f, t)
            ok = (vs_hist["candidate_mean"] <= .95 * vs_hist["reference_mean"] and vs_hist["ci_high"] < 0 and
                  vs_ma["candidate_mean"] <= .95 * vs_ma["reference_mean"] and vs_ma["ci_high"] < 0 and h5c <= 1.02 * h5h)
            r3 = None
            if t == P:
                ec = np.mean([macro_mae(m[c], y, f, t, h, "end") for h in HORIZONS])
                ed = np.mean([macro_mae(m[hist], y, f, t, h, "end") for h in HORIZONS])
                r3 = dict(endpoint_power_mae_mean_candidate=ec, endpoint_power_mae_mean_D=ed, ratio=ec / ed, holds=bool(ec <= 1.05 * ed))
                ok = ok and r3["holds"]
            cands[c] = dict(applicable=True, vs_historical=vs_hist, vs_selected_ma=vs_ma, five_horizon_cum_mae=h5c,
                            five_horizon_cum_mae_historical=h5h, R3=r3, advances=bool(ok))
        adv = [c for c, v in cands.items() if v.get("advances")]
        chosen = min(adv, key=lambda c: cands[c]["vs_historical"]["candidate_mean"]) if adv else None
        if chosen:
            advanced.append(t)
        loss = paired(fm["RES_local"], fm["RES_local_pointwise"], BOOT["replicates"], BOOT["seed"])
        res["targets"][t] = dict(
            R1_window_anchoring=dict(historical=hist, comparison=r1, supported=bool(r1_ok)),
            R2_candidates=cands, selected_candidate=chosen,
            integrated_loss=dict(comparison=loss, credited=bool(loss["candidate_mean"] <= .95 * loss["reference_mean"] and loss["ci_high"] < 0)),
            ridge_vs_res_local=paired(fm["RIDGE_residual"], fm["RES_local"], BOOT["replicates"], BOOT["seed"]),
            validation_60s_cum_mae={k: float(v.mean()) for k, v in fm.items()})
    res["advanced_targets"] = advanced
    return res


def lr_selections(direction):
    rows = {}
    for f in sorted((OUT / direction).glob("fits_*.csv")):
        t = pd.read_csv(f)
        if "lr" in t:
            rows[f.stem.removeprefix("fits_")] = dict(selected_lr=float(t[t.role == "member"].lr.iloc[0]),
                                                      tuning=t[t.role == "tuning"][["lr", "score"]].to_dict("records"),
                                                      members=t[t.role == "member"][["seed", "score", "selected_update", "stop_reason",
                                                                                     "training_seconds", "checkpoint_sha256"]].to_dict("records"),
                                                      parameters=int(t.parameters.iloc[0]))
        else:
            rows[f.stem.removeprefix("fits_")] = t.to_dict("records")
    return rows


def main():
    log = RunLog("EXP70-evaluate", Path(__file__))
    try:
        cache = {}
        for d in DIRECTIONS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            models, ma = load_models(d, data, None)
            cache[d] = (data, models, ma)
        # ---- step 1: source validation only -> lock and gate
        gate = dict(created_utc=utc_now(), config_sha256=sha256(CONFIGS / "EXP70_residual_forecasting.json"), directions={})
        lock = dict(created_utc=utc_now(), rule="source validation only; no calibration or test metric was computed before this file",
                    target_information_used=False, directions={})
        for d in DIRECTIONS:
            data, models, ma = cache[d]
            truth = truth_of(data)
            flights = {s: data[s].flight_id for s in SPLITS}
            gate["directions"][d] = gate_direction(d, models, truth, flights)
            lock["directions"][d] = dict(anchors=ma, fits=lr_selections(d))
        n_dir = sum(bool(v["advanced_targets"]) for v in gate["directions"].values())
        gate["decision"] = "PASS" if n_dir == 2 else "PARTIAL" if n_dir == 1 else "FAIL"
        both = [d for d, v in gate["directions"].items() if set(v["advanced_targets"]) == {P, V}]
        gate["conditional_follow_ups"] = dict(
            shared_or_adaptive_residual="RUN in " + ", ".join(both) if both else "NOT RUN: no direction advanced both targets",
            shrinkage="eligible" if n_dir else "NOT RUN: no residual candidate advanced")
        write_json(OUT / "source_selection_lock.json", lock)
        write_json(OUT / "gate_R.json", gate)
        print("gate FINAL-R:", gate["decision"], {d: v["advanced_targets"] for d, v in gate["directions"].items()}, flush=True)
        # ---- step 2: all splits
        metric_rows, seed_rows, pair_rows, corr_rows, strata_rows = [], [], [], [], []
        pairs = [("RES_local", "HIST"), ("RES_fixed", "HIST"), ("RES_local", "SelectedMA"), ("RES_fixed", "SelectedMA"),
                 ("HIST", "SelectedMA"), ("HIST", "DIRECT_global"), ("RES_local", "DIRECT_global"), ("RES_local", "RES_local_pointwise"),
                 ("RES_local", "RIDGE_residual"), ("RES_local", "ACEM_G"), ("HIST", "Persistence"), ("RES_fixed", "RES_local")]
        for d in DIRECTIONS:
            data, models, ma = cache[d]
            truth = truth_of(data)
            # diagnostic strata cut points from source-train windows only
            tr = data["train"]
            cuts = {}
            for t, idx, yt in ((P, 0, tr.power), (V, 1, tr.speed)):
                base = np.repeat(tr.x[:, -ma[t]:, idx].mean(1)[:, None], 60, 1)
                err = np.abs(np.cumsum(base, 1)[:, -1] - np.cumsum(yt, 1)[:, -1])
                cuts[t] = np.quantile(err, [1 / 3, 2 / 3])
            for s in SPLITS:
                f = data[s].flight_id
                regimes = regime_labels(data[s].x)
                for t in (P, V):
                    y = truth[s][t]
                    for name, arrs in models[t].items():
                        summ = summarise(per_flight(arrs[s]["ensemble"], y, f, t))
                        metric_rows += [dict(direction=d, split=s, target=t, model=name, **r) for r in summ.to_dict("records")]
                        for key, arr in arrs[s].items():
                            if key.startswith("seed"):
                                seed_rows.append(dict(direction=d, split=s, target=t, model=name, seed=int(key[4:]),
                                                      cum_mae_60=macro_mae(arr, y, f, t, 60), end_mae_mean5=float(np.mean(
                                                          [macro_mae(arr, y, f, t, h, "end") for h in HORIZONS])),
                                                      cum_mae_mean5=mean_over_horizons(arr, y, f, t)))
                        if "anchor" in arrs[s]:
                            dev = np.abs(arrs[s]["ensemble"] - arrs[s]["anchor"])
                            corr_rows.append(dict(direction=d, split=s, target=t, model=name, mean_abs_correction_h1=float(dev[:, 0].mean()),
                                                  mean_abs_correction_h60=float(dev[:, 59].mean()), mean_abs_correction_all=float(dev.mean())))
                    hist_mean = np.repeat(data[s].x[:, :, 0 if t == P else 1].mean(1)[:, None], 60, 1)
                    dev = np.abs(models[t][HIST[t]][s]["ensemble"] - hist_mean)
                    corr_rows.append(dict(direction=d, split=s, target=t, model=HIST[t] + " (anchor = 30-s mean)", mean_abs_correction_h1=float(dev[:, 0].mean()),
                                          mean_abs_correction_h60=float(dev[:, 59].mean()), mean_abs_correction_all=float(dev.mean())))
                    fm = {k: flight_mae(v[s]["ensemble"], y, f, t) for k, v in models[t].items()}
                    fm["HIST"] = fm[HIST[t]]
                    for a, b in pairs:
                        r = paired(fm[a], fm[b], BOOT["replicates"], BOOT["seed"])
                        pair_rows.append(dict(direction=d, split=s, target=t, horizon_s=60, kind="cum", candidate=a.replace("HIST", HIST[t]),
                                              reference=b.replace("HIST", HIST[t]), **r))
                    # strata: realised 60-s error of the selected MA (cut points from source train) and proxy regimes
                    base = models[t]["SelectedMA"][s]["ensemble"]
                    err = np.abs(np.cumsum(base, 1)[:, -1] - np.cumsum(y, 1)[:, -1])
                    tercile = np.digitize(err, cuts[t])
                    for label, mask in [(f"MA-error tercile {k + 1}", tercile == k) for k in range(3)] + \
                                       [(f"regime {r}", regimes == r) for r in np.unique(regimes)]:
                        if mask.sum() == 0:
                            continue
                        row = dict(direction=d, split=s, target=t, stratum=label, origins=int(mask.sum()), flights=int(pd.unique(f[mask]).size))
                        for name in ("SelectedMA", HIST[t], "RES_local", "RES_fixed", "DIRECT_global"):
                            row[name] = macro_mae(models[t][name][s]["ensemble"], y, f, t, 60, mask=mask)
                        strata_rows.append(row)
        pd.DataFrame(metric_rows).to_csv(OUT / "metrics_all_horizons.csv", index=False)
        pd.DataFrame(seed_rows).to_csv(OUT / "seed_metrics.csv", index=False)
        pd.DataFrame(pair_rows).to_csv(OUT / "paired_comparisons_60s.csv", index=False)
        pd.DataFrame(corr_rows).to_csv(OUT / "correction_magnitude.csv", index=False)
        pd.DataFrame(strata_rows).to_csv(OUT / "strata_diagnostics.csv", index=False)
        write_json(OUT / "evaluation_record.json", dict(created_utc=utc_now(), exposure="source_test and target_test cohorts were scored in V3-V6; "
                                                       "their EXP70 results are exploratory and cannot change gate FINAL-R",
                                                       rmse_definition="sqrt of the mean over flights of per-flight MSE (rmse); "
                                                       "rmse_flightmean = mean over flights of per-flight RMSE"))
        log.close("completed", "results/EXP70_residual_forecasting/{source_selection_lock,gate_R,evaluation_record}.json; *.csv",
                  note=f"FINAL-R {gate['decision']}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
