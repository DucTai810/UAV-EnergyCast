"""EXP73 prequential online adaptation (configs/final/EXP73_online_adaptation.json).

Order: (1) clip limits and alpha selection on source validation only -> alpha_selection_lock.json;
       (2) gate on source calibration flights; (3) exploratory source_test and target_test.
Frozen base predictions are read from EXP52/EXP53/EXP61/EXP70 result files; nothing is refitted.

Usage: exp73_online.py
"""
import json
import time
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import CONFIGS, PROJECT, RESULTS, RunLog, freeze, result_dir, sha256, utc_now, write_json
from energycast_final.evaluation import HORIZONS, flight_mae, macro_mae, paired, per_flight, summarise
from energycast_final.online import adapt_all, adapt_flight, adapt_flight_reference, first_origin_offset
from energycast_v5.experiment_data import direction_data
from energycast_v5.frozen_v4 import selected_ma_window

CFG = json.loads((CONFIGS / "EXP73_online_adaptation.json").read_text(encoding="utf-8"))
C70 = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = result_dir("EXP73")
P, V = "power_w", "hspeed_mps"
DIRECTIONS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "calibration", "source_test", "target_test")
ALPHAS = (0.05, 0.15, 0.4)
BOOT = CFG["bootstrap"]
NEURAL = ("Historical_TCNs", "RES_local", "ACEM_G")


def bases(direction, data):
    ma = {P: selected_ma_window(direction),
          V: json.loads((RESULTS / "EXP52_speed_forecasting" / direction / "statistical_selection.json").read_text(encoding="utf-8"))["selected_ma_window_s"]}
    out = {P: {}, V: {}}

    def npz(folder, name, t):
        res = {}
        for s in SPLITS:
            z = np.load(folder / f"pred_{name}_{s}.npz")
            # EXP53 prediction files carry no index; their order is that of the same folder's truth.npz (pre-run fix
            # 2026-12-05, identical to exp70_evaluate.py; no EXP73 metric had been computed)
            idx = z if "flight_id" in z.files else {k: np.load(folder / "truth.npz")[f"{s}_{k}"] for k in ("flight_id", "origin_s")}
            assert (idx["flight_id"] == data[s].flight_id).all() and (idx["origin_s"] == data[s].origin_s).all(), (name, s)
            res[s] = z[f"{t}_ensemble"].astype(np.float64)
        return res

    for t, idx in ((P, 0), (V, 1)):
        out[t]["SelectedMA"] = {s: np.repeat(data[s].x[:, -ma[t]:, idx].mean(1)[:, None], 60, 1).astype(np.float64) for s in SPLITS}
        out[t]["Historical_TCNs"] = npz(RESULTS / "EXP53_joint_energy_motion" / direction, "D_power_only" if t == P else "E_speed_only", t)
        if t == V and C70["anchors_source_selected"][V][direction] == 30:
            out[t]["RES_local"] = out[t]["Historical_TCNs"]
        else:
            out[t]["RES_local"] = npz(RESULTS / "EXP70_residual_forecasting" / direction, "RES_local_P" if t == P else "RES_local_V", t)
        out[t]["ACEM_G"] = npz(RESULTS / "EXP61_adaptive_energy_motion" / direction, "ACEM_G", t)
    return out


def main():
    log = RunLog("EXP73-online", Path(__file__))
    try:
        cache = {d: direction_data(d, B52["train_window_cap"], B52["window_cap_seed"]) for d in DIRECTIONS}
        models = {d: bases(d, cache[d]) for d in DIRECTIONS}
        truth = {d: {s: {P: cache[d][s].power.astype(np.float64), V: cache[d][s].speed.astype(np.float64)} for s in SPLITS} for d in DIRECTIONS}
        # ---- (1) source validation: clip limits and alpha selection
        lock, sel_rows = dict(created_utc=utc_now(), config_sha256=sha256(CONFIGS / "EXP73_online_adaptation.json"),
                              rule=CFG["selection"], directions={}), []
        for d in DIRECTIONS:
            w = cache[d]["validation"]
            lock["directions"][d] = {}
            for t in (P, V):
                y = truth[d]["validation"][t]
                for b, arrs in models[d][t].items():
                    clip = 3 * (y - arrs["validation"]).std(axis=0)
                    scores = {}
                    for a in ALPHAS:
                        ad = adapt_all(w.flight_id, w.origin_s, arrs["validation"], y, a, clip)
                        scores[a] = macro_mae(ad, y, w.flight_id, t, 60)
                        sel_rows.append(dict(direction=d, target=t, base=b, alpha=a, validation_cum_mae_60=scores[a]))
                    frozen = macro_mae(arrs["validation"], y, w.flight_id, t, 60)
                    best = min(ALPHAS, key=lambda a: (scores[a], a))
                    lock["directions"][d][f"{t}|{b}"] = dict(alpha=best, clip=[float(c) for c in clip], frozen_validation_cum_mae_60=frozen,
                                                             adapted_validation_cum_mae_60=scores[best],
                                                             relative=scores[best] / frozen - 1)
        potential = [k for d in DIRECTIONS for k, v in lock["directions"][d].items() if v["relative"] <= -.05 and not k.endswith("SelectedMA")]
        lock["ladder_D_E"] = ("eligible: C improved a neural base by >= 5% on source validation (" + "; ".join(potential) + ")") if potential \
            else "NOT RUN: C did not improve any neural base by >= 5% on source validation"
        freeze(OUT / "alpha_selection_lock.json", lock)
        pd.DataFrame(sel_rows).to_csv(OUT / "alpha_selection_scores.csv", index=False)
        print("ladder D/E:", lock["ladder_D_E"], flush=True)
        # ---- (2)+(3) calibration gate and exploratory splits
        metric_rows, pair_rows, phase_rows, count_rows = [], [], [], []
        gate = dict(created_utc=utc_now(), split="calibration", directions={})
        for d in DIRECTIONS:
            gate["directions"][d] = {}
            for s in SPLITS:
                w = cache[d][s]
                f = w.flight_id
                offset = first_origin_offset(f, w.origin_s)
                cold = offset < 60
                for t in (P, V):
                    y = truth[d][s][t]
                    adapted = {}
                    for b, arrs in models[d][t].items():
                        cfg = lock["directions"][d][f"{t}|{b}"]
                        adapted[b] = adapt_all(f, w.origin_s, arrs[s], y, cfg["alpha"], np.asarray(cfg["clip"]))
                        for variant, arr in (("frozen", arrs[s]), ("adapted", adapted[b])):
                            for r in summarise(per_flight(arr, y, f, t)).to_dict("records"):
                                metric_rows.append(dict(direction=d, split=s, target=t, base=b, variant=variant, alpha=cfg["alpha"], **r))
                            for phase, mask in (("cold_start", cold), ("post_warm_up", ~cold)):
                                if mask.any():
                                    phase_rows.append(dict(direction=d, split=s, target=t, base=b, variant=variant, phase=phase,
                                                           origins=int(mask.sum()), flights=int(pd.unique(f[mask]).size),
                                                           cum_mae_60=macro_mae(arr, y, f, t, 60, mask=mask),
                                                           cum_mae_10=macro_mae(arr, y, f, t, 10, mask=mask)))
                        fa, ff = flight_mae(adapted[b], y, f, t), flight_mae(arrs[s], y, f, t)
                        pair_rows.append(dict(direction=d, split=s, target=t, comparison=f"{b}+C vs {b}", **paired(fa, ff, BOOT["replicates"], BOOT["seed"])))
                        if b != "SelectedMA":
                            fm = flight_mae(adapted["SelectedMA"] if "SelectedMA" in adapted else adapt_all(
                                f, w.origin_s, models[d][t]["SelectedMA"][s], y, lock["directions"][d][f"{t}|SelectedMA"]["alpha"],
                                np.asarray(lock["directions"][d][f"{t}|SelectedMA"]["clip"])), y, f, t)
                            pair_rows.append(dict(direction=d, split=s, target=t, comparison=f"{b}+C vs SelectedMA+C",
                                                  **paired(fa, fm, BOOT["replicates"], BOOT["seed"])))
                        if s == "calibration" and b in NEURAL:
                            imp = paired(fa, ff, BOOT["replicates"], BOOT["seed"])
                            stab = {}
                            for phase, mask in (("cold_start", cold), ("post_warm_up", ~cold)):
                                if mask.any():
                                    a_, f_ = macro_mae(adapted[b], y, f, t, 60, mask=mask), macro_mae(arrs[s], y, f, t, 60, mask=mask)
                                    stab[phase] = dict(adapted=a_, frozen=f_, ratio=a_ / f_, holds=bool(a_ <= 1.02 * f_))
                            gate["directions"][d][f"{t}|{b}"] = dict(improvement=imp, improves=bool(imp["candidate_mean"] <= .95 * imp["reference_mean"]
                                                                                                and imp["ci_high"] < 0), stability=stab,
                                                                    stable=all(v["holds"] for v in stab.values()))
                    # matured-update counts and clipping share (per flight, this split)
                    for b, arrs in models[d][t].items():
                        cfg = lock["directions"][d][f"{t}|{b}"]
                        clipped = np.abs(y - arrs[s]) > np.asarray(cfg["clip"])[None]
                        count_rows.append(dict(direction=d, split=s, target=t, base=b, flights=int(pd.unique(f).size), origins=int(len(f)),
                                               share_residuals_clipped=float(clipped.mean()),
                                               mean_origins_per_flight=float(pd.Series(f).value_counts().mean())))
        # latency: reference tick replay (pure Python upper bound) and vectorised flight replay
        rng = np.random.default_rng(0)
        t_grid = 29 + 5 * np.arange(120)
        base_, truth_ = rng.normal(200, 20, (120, 60)), rng.normal(210, 20, (120, 60))
        t0 = time.perf_counter()
        adapt_flight_reference(t_grid, base_, truth_, .15, 50.)
        ref_ms = (time.perf_counter() - t0) * 1e3 / len(t_grid)
        t0 = time.perf_counter()
        for _ in range(20):
            adapt_flight(t_grid, base_, truth_, .15, 50.)
        vec_ms = (time.perf_counter() - t0) * 1e3 / (20 * len(t_grid))
        latency = dict(per_update_ms_reference_python=ref_ms, per_update_ms_vectorised_amortised=vec_ms,
                       note="one update = one UAV forecast origin (mature up to 60 steps, update, correct the 60-step trajectory) for one target")
        latency_ok = ref_ms < 1.0
        for d, res in gate["directions"].items():
            ok_targets = [k for k, v in res.items() if v["improves"] and v["stable"] and latency_ok]
            res["_passing"] = ok_targets
        n_dir = sum(bool(v["_passing"]) for v in gate["directions"].values())
        gate.update(latency=latency, latency_ok=latency_ok, causality_tests="tests/final/test_online.py (run before this script; see EXP73 record)",
                    decision="PASS" if n_dir == 2 else "PARTIAL" if n_dir == 1 else "FAIL",
                    scope="prequential regime with matured within-flight feedback only")
        write_json(OUT / "gate_O.json", gate)
        pd.DataFrame(metric_rows).to_csv(OUT / "metrics_all_horizons.csv", index=False)
        pd.DataFrame(pair_rows).to_csv(OUT / "paired_comparisons_60s.csv", index=False)
        pd.DataFrame(phase_rows).to_csv(OUT / "phase_metrics.csv", index=False)
        pd.DataFrame(count_rows).to_csv(OUT / "update_counts.csv", index=False)
        print("gate FINAL-O:", gate["decision"], {d: v["_passing"] for d, v in gate["directions"].items()}, latency, flush=True)
        log.close("completed", "results/EXP73_online_adaptation/", note=f"FINAL-O {gate['decision']}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
