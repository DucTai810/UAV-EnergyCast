"""EXP72 evaluation (configs/final/EXP72_multi_domain.json).

Order of operations (enforced in code):
  1. Source validation of each dataset (AMOVFLY 41 flights, M100D 27 flights): gate FINAL-M -> gate_M.json,
     written before step 2.
  2. Exploratory: calibration and test flights of each dataset (exposed cohorts), per-UAV breakdown on AMOVFLY
     test flights, all horizons.

Single-domain references are the EXP70 models of the matching source direction on the same flights and origins:
AMOVFLY flights <- AMOVFLY_to_M100D models; M100D flights <- M100D_to_AMOVFLY models (where RES_local was not
refitted for speed, the identical E_speed_only predictions are used, as in EXP70).

Operationalisation of the frozen decision rule, written before any EXP72 score: a pooled configuration
(POOL_RES_local or POOL_RES_local_balanced, each against the single-domain RES_local) "benefits" a dataset if, on
that dataset's validation flights, one target has 60-s cumulative MAE <= 0.95 x the reference with the paired 95%
CI upper bound < 0, and the other target's 60-s cumulative MAE is <= 1.05 x its reference. PASS if one and the same
configuration benefits both datasets, PARTIAL if a configuration benefits one dataset, FAIL otherwise.

Usage: exp72_evaluate.py
"""
import json
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import CONFIGS, PROJECT, RESULTS, RunLog, result_dir, sha256, utc_now, write_json
from energycast_final.data import pooled_data
from energycast_final.evaluation import HORIZONS, flight_mae, paired, per_flight, summarise
from energycast_v5.frozen_v4 import selected_ma_window

CFG = json.loads((CONFIGS / "EXP72_multi_domain.json").read_text(encoding="utf-8"))
C70 = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = result_dir("EXP72")
P, V = "power_w", "hspeed_mps"
SHORT = {P: "P", V: "V"}
DIR_OF = {"AMOVFLY": "AMOVFLY_to_M100D", "M100D": "M100D_to_AMOVFLY"}
SPLIT70 = {"validation": "validation", "calibration": "calibration", "test": "source_test"}
POOLED = ("POOL_RES_local", "POOL_DIRECT_global", "POOL_RES_local_balanced")
BOOT = CFG["bootstrap"]


def npz(path, t, fid, org):
    z = np.load(path)
    # EXP53 prediction files carry no index; their order is that of the same folder's truth.npz (pre-run fix
    # 2026-12-05, identical to exp70_evaluate.py; no EXP72 metric had been computed)
    if "flight_id" in z.files:
        idx = z
    else:
        s = next(x for x in ("validation", "calibration", "source_test", "target_test") if path.stem.endswith("_" + x))
        tr = np.load(path.parent / "truth.npz")
        idx = {k: tr[f"{s}_{k}"] for k in ("flight_id", "origin_s")}
    assert (idx["flight_id"] == fid).all() and (idx["origin_s"] == org).all(), path
    return z[f"{t}_ensemble"].astype(np.float64)


def models_for(ds, s, w, t, lock):
    d = DIR_OF[ds]
    fid, org = w.flight_id, w.origin_s
    out = {name: npz(OUT / f"pred_{name}_{SHORT[t]}_{ds}_{s}.npz", t, fid, org) for name in POOLED}
    e70 = RESULTS / "EXP70_residual_forecasting" / d
    s70 = SPLIT70[s]
    if t == V and C70["anchors_source_selected"][V][d] == 30:
        out["SINGLE_RES_local"] = npz(RESULTS / "EXP53_joint_energy_motion" / d / f"pred_E_speed_only_{s70}.npz", t, fid, org)
    else:
        out["SINGLE_RES_local"] = npz(e70 / f"pred_RES_local_{SHORT[t]}_{s70}.npz", t, fid, org)
    out["SINGLE_DIRECT_global"] = npz(e70 / f"pred_DIRECT_global_{SHORT[t]}_{s70}.npz", t, fid, org)
    idx = 0 if t == P else 1
    single_ma = selected_ma_window(d) if t == P else json.loads(
        (RESULTS / "EXP52_speed_forecasting" / d / "statistical_selection.json").read_text(encoding="utf-8"))["selected_ma_window_s"]
    for label, k in (("SINGLE_SelectedMA", single_ma), ("POOL_SelectedMA", lock["selected_windows_s"][t])):
        out[label] = np.repeat(w.x[:, -k:, idx].mean(1)[:, None], 60, 1).astype(np.float64)
    return out


def main():
    log = RunLog("EXP72-evaluate", Path(__file__))
    try:
        lock = json.loads((OUT / "anchor_selection_lock.json").read_text(encoding="utf-8"))
        data = pooled_data(B52["train_window_cap"], B52["window_cap_seed"])
        held = data["held_out"]
        # ---- step 1: gate FINAL-M on each dataset's validation flights
        gate = dict(created_utc=utc_now(), config_sha256=sha256(CONFIGS / "EXP72_multi_domain.json"), rule=CFG["gate_FINAL_M"],
                    datasets={})
        for ds in ("AMOVFLY", "M100D"):
            w = held[ds]["validation"]
            res = dict(flights=int(pd.unique(w.flight_id).size), origins=int(len(w.flight_id)), targets={}, configurations={})
            fm = {}
            for t in (P, V):
                y = w.power if t == P else w.speed
                m = models_for(ds, "validation", w, t, lock)
                fm[t] = {k: flight_mae(v, y, w.flight_id, t) for k, v in m.items()}
                res["targets"][t] = dict(
                    cum_mae_60={k: float(v.mean()) for k, v in fm[t].items()},
                    data_benefit_RES_local=paired(fm[t]["POOL_RES_local"], fm[t]["SINGLE_RES_local"], BOOT["replicates"], BOOT["seed"]),
                    data_benefit_RES_local_balanced=paired(fm[t]["POOL_RES_local_balanced"], fm[t]["SINGLE_RES_local"], BOOT["replicates"], BOOT["seed"]),
                    architecture_under_pooling=paired(fm[t]["POOL_RES_local"], fm[t]["POOL_DIRECT_global"], BOOT["replicates"], BOOT["seed"]),
                    data_effect_direct_architecture=paired(fm[t]["POOL_DIRECT_global"], fm[t]["SINGLE_DIRECT_global"], BOOT["replicates"], BOOT["seed"]),
                    balanced_vs_uniform=paired(fm[t]["POOL_RES_local_balanced"], fm[t]["POOL_RES_local"], BOOT["replicates"], BOOT["seed"]))
            for cfg in ("POOL_RES_local", "POOL_RES_local_balanced"):
                key = "data_benefit_RES_local" if cfg == "POOL_RES_local" else "data_benefit_RES_local_balanced"
                ben = {t: res["targets"][t][key] for t in (P, V)}
                better = [t for t in (P, V) if ben[t]["candidate_mean"] <= .95 * ben[t]["reference_mean"] and ben[t]["ci_high"] < 0]
                ok = [t for t in better if ben[[u for u in (P, V) if u != t][0]]["candidate_mean"] <= 1.05 * ben[[u for u in (P, V) if u != t][0]]["reference_mean"]]
                res["configurations"][cfg] = dict(targets_improved=better, benefits=bool(ok), ratios={t: ben[t]["candidate_mean"] / ben[t]["reference_mean"] for t in (P, V)})
            gate["datasets"][ds] = res
        both = [c for c in ("POOL_RES_local", "POOL_RES_local_balanced") if all(gate["datasets"][ds]["configurations"][c]["benefits"] for ds in gate["datasets"])]
        one_ = [c for c in ("POOL_RES_local", "POOL_RES_local_balanced") if any(gate["datasets"][ds]["configurations"][c]["benefits"] for ds in gate["datasets"])]
        gate["decision"] = "PASS" if both else "PARTIAL" if one_ else "FAIL"
        gate["scope"] = CFG["not_a_transfer_test"]
        write_json(OUT / "gate_M.json", gate)
        print("gate FINAL-M:", gate["decision"], {ds: {c: v["benefits"] for c, v in r["configurations"].items()} for ds, r in gate["datasets"].items()}, flush=True)
        # ---- step 2: exploratory splits and per-UAV breakdown
        metric_rows, pair_rows, uav_rows = [], [], []
        comps = [("POOL_RES_local", "SINGLE_RES_local"), ("POOL_RES_local_balanced", "SINGLE_RES_local"), ("POOL_DIRECT_global", "SINGLE_DIRECT_global"),
                 ("POOL_RES_local", "POOL_DIRECT_global"), ("POOL_RES_local_balanced", "POOL_RES_local"), ("POOL_RES_local", "SINGLE_SelectedMA"),
                 ("SINGLE_RES_local", "SINGLE_SelectedMA")]
        for ds in ("AMOVFLY", "M100D"):
            for s in ("validation", "calibration", "test"):
                w = held[ds][s]
                for t in (P, V):
                    y = w.power if t == P else w.speed
                    m = models_for(ds, s, w, t, lock)
                    for name, arr in m.items():
                        for row in summarise(per_flight(arr, y, w.flight_id, t)).to_dict("records"):
                            metric_rows.append(dict(dataset=ds, split=s, target=t, model=name, **row))
                    fm = {k: flight_mae(v, y, w.flight_id, t) for k, v in m.items()}
                    for a, b in comps:
                        pair_rows.append(dict(dataset=ds, split=s, target=t, horizon_s=60, candidate=a, reference=b,
                                              **paired(fm[a], fm[b], BOOT["replicates"], BOOT["seed"])))
                    if ds == "AMOVFLY" and s == "test":
                        uav = pd.Series(w.flight_id).str.split("_").str[0].to_numpy()
                        for u in np.unique(uav):
                            mask = uav == u
                            row = dict(dataset=ds, split=s, target=t, uav=u, flights=int(pd.unique(w.flight_id[mask]).size), origins=int(mask.sum()))
                            for name, arr in m.items():
                                row[name] = float(flight_mae(arr, y, w.flight_id, t, mask=mask).mean())
                            uav_rows.append(row)
        pd.DataFrame(metric_rows).to_csv(OUT / "metrics_all_horizons.csv", index=False)
        pd.DataFrame(pair_rows).to_csv(OUT / "paired_comparisons_60s.csv", index=False)
        pd.DataFrame(uav_rows).to_csv(OUT / "per_uav_amovfly_test.csv", index=False)
        fits = {f.stem: pd.read_csv(f).to_dict("records") for f in sorted(OUT.glob("fits_*.csv"))}
        write_json(OUT / "evaluation_record.json", dict(created_utc=utc_now(), horizons_s=list(HORIZONS), fits=fits,
                                                       exposure="test flights of both datasets were scored in V3-V6: exploratory only",
                                                       scope=CFG["not_a_transfer_test"]))
        log.close("completed", "results/EXP72_multi_domain/{gate_M,evaluation_record}.json; *.csv", note=f"FINAL-M {gate['decision']}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
