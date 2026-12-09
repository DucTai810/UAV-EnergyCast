"""EXP71 evaluation (configs/final/EXP71_temporal_context.json).

Order of operations (enforced in code):
  1. Source validation, primary comparison set (origins eligible for L = 90): gate FINAL-T and the multiscale
     trigger -> results/EXP71_temporal_context/gate_T.json, written before step 2.
  2. Exploratory: calibration, source test and target test on the primary set; every length on its own natural
     origins (full availability) with the origins and flights a longer history excludes; the depth check
     (5-level L = 30 vs the EXP70 4-level RES_local on the 30-s origins, descriptive).

Operationalisation of the frozen multiscale trigger ("a shorter history is best at h <= 10 s and a longer one at
h = 60 s, each by >= 5%"), written here before any EXP71 score: on source validation (primary set) let Ls be the
length with the lowest 10-s cumulative MAE and Ll the length with the lowest 60-s cumulative MAE; the trigger fires
if Ls < Ll, MAE_10(Ls) <= 0.95 MAE_10(Ll) and MAE_60(Ll) <= 0.95 MAE_60(Ls), for some direction and target.

Usage: exp71_evaluate.py
"""
import json
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import CONFIGS, PROJECT, RESULTS, RunLog, result_dir, sha256, utc_now, write_json
from energycast_final.data import direction_data_lookback
from energycast_final.evaluation import HORIZONS, flight_mae, macro_mae, paired, per_flight, summarise

CFG = json.loads((CONFIGS / "EXP71_temporal_context.json").read_text(encoding="utf-8"))
C70 = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = result_dir("EXP71")
P, V = "power_w", "hspeed_mps"
SHORT = {P: "P", V: "V"}
DIRECTIONS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "calibration", "source_test", "target_test")
LENGTHS = tuple(CFG["history_lengths_s"])
BOOT = CFG["bootstrap"]


def keys(fid, org):
    return pd.MultiIndex.from_arrays([np.asarray(fid).astype(str), np.asarray(org).astype(np.int64)])


def load(direction, L, t, s):
    z = np.load(OUT / direction / f"pred_T{L}_{SHORT[t]}_{s}.npz")
    return dict(flight_id=z["flight_id"], origin_s=z["origin_s"], truth=z["truth"].astype(np.float64),
                pred={k.removeprefix(f"{t}_"): z[k].astype(np.float64) for k in z.files if k.startswith(t + "_")})


def restrict(rec, index):
    """Rows of rec at the (flight, origin) keys of index, in that order."""
    pos = pd.Series(np.arange(len(rec["flight_id"])), index=keys(rec["flight_id"], rec["origin_s"]))
    missing = index.difference(pos.index)
    assert not len(missing), f"{len(missing)} primary origins missing"
    take = pos.loc[index].to_numpy()
    return dict(flight_id=rec["flight_id"][take], origin_s=rec["origin_s"][take], truth=rec["truth"][take],
                pred={k: v[take] for k, v in rec["pred"].items()})


def exp70_res_local(direction, t, s):
    if t == V and C70["anchors_source_selected"][V][direction] == 30:
        z, key = np.load(RESULTS / "EXP53_joint_energy_motion" / direction / f"pred_E_speed_only_{s}.npz"), f"{V}_ensemble"
        name = "E_speed_only (= RES_local)"
    else:
        z, key = np.load(RESULTS / "EXP70_residual_forecasting" / direction / f"pred_RES_local_{SHORT[t]}_{s}.npz"), f"{t}_ensemble"
        name = "EXP70 RES_local"
    # EXP53 prediction files carry no index; their order is that of the same folder's truth.npz (pre-run fix
    # 2026-12-05, identical to exp70_evaluate.py; no EXP71 metric had been computed)
    if "flight_id" in z.files:
        fid, org = z["flight_id"], z["origin_s"]
    else:
        tr = np.load(RESULTS / "EXP53_joint_energy_motion" / direction / "truth.npz")
        fid, org = tr[f"{s}_flight_id"], tr[f"{s}_origin_s"]
    return name, fid, org, z[key].astype(np.float64)


def main():
    log = RunLog("EXP71-evaluate", Path(__file__))
    try:
        recs = {(d, L, t, s): load(d, L, t, s) for d in DIRECTIONS for L in LENGTHS for t in (P, V) for s in SPLITS}
        primary = {}
        for d in DIRECTIONS:
            for s in SPLITS:
                idx = keys(recs[(d, 90, P, s)]["flight_id"], recs[(d, 90, P, s)]["origin_s"])
                for L in LENGTHS:
                    other = keys(recs[(d, L, P, s)]["flight_id"], recs[(d, L, P, s)]["origin_s"])
                    assert idx.isin(other).all(), (d, L, s, "L = 90 origins are not a subset")
                primary[(d, s)] = idx
        # ---- step 1: gate FINAL-T on source validation, primary set
        gate = dict(created_utc=utc_now(), config_sha256=sha256(CONFIGS / "EXP71_temporal_context.json"),
                    rule=CFG["gate_FINAL_T"], directions={}, multiscale={})
        for d in DIRECTIONS:
            s = "validation"
            gate["directions"][d] = {}
            for t in (P, V):
                r = {L: restrict(recs[(d, L, t, s)], primary[(d, s)]) for L in LENGTHS}
                y, f = r[30]["truth"], r[30]["flight_id"]
                for L in LENGTHS:
                    assert np.array_equal(r[L]["truth"], y)
                fm = {L: flight_mae(r[L]["pred"]["ensemble"], y, f, t) for L in LENGTHS}
                comps = {}
                for L in (60, 90):
                    c = paired(fm[L], fm[30], BOOT["replicates"], BOOT["seed"], level=.975)
                    comps[f"L{L}_vs_L30"] = dict(c, benefit=bool(c["candidate_mean"] <= .95 * c["reference_mean"] and c["ci_high"] < 0))
                mae10 = {L: macro_mae(r[L]["pred"]["ensemble"], y, f, t, 10) for L in LENGTHS}
                mae60 = {L: float(fm[L].mean()) for L in LENGTHS}
                ls, ll = min(LENGTHS, key=lambda L: mae10[L]), min(LENGTHS, key=lambda L: mae60[L])
                trig = bool(ls < ll and mae10[ls] <= .95 * mae10[ll] and mae60[ll] <= .95 * mae60[ls])
                gate["directions"][d][t] = dict(origins=int(len(y)), flights=int(pd.unique(f).size), cum_mae_60=mae60, cum_mae_10=mae10,
                                                comparisons=comps, longer_history_benefit=any(v["benefit"] for v in comps.values()))
                gate["multiscale"][f"{d}|{t}"] = dict(best_at_10s=ls, best_at_60s=ll, fires=trig)
            gate["directions"][d]["benefit"] = any(gate["directions"][d][t]["longer_history_benefit"] for t in (P, V))
        n = sum(gate["directions"][d]["benefit"] for d in DIRECTIONS)
        gate["decision"] = "PASS" if n == 2 else "PARTIAL" if n == 1 else "FAIL"
        fired = [k for k, v in gate["multiscale"].items() if v["fires"]]
        gate["multiscale_follow_up"] = ("TRIGGERED for " + ", ".join(fired)) if fired else \
            "NOT RUN: no direction and target had a shorter history best at 10 s and a longer one best at 60 s by >= 5% each"
        write_json(OUT / "gate_T.json", gate)
        print("gate FINAL-T:", gate["decision"], gate["multiscale_follow_up"], flush=True)
        # ---- step 2: exploratory splits, full availability, depth check
        metric_rows, seed_rows, pair_rows, avail_rows, depth_rows = [], [], [], [], []
        for d in DIRECTIONS:
            for s in SPLITS:
                for t in (P, V):
                    r = {L: restrict(recs[(d, L, t, s)], primary[(d, s)]) for L in LENGTHS}
                    y, f = r[30]["truth"], r[30]["flight_id"]
                    fm = {}
                    for L in LENGTHS:
                        for row in summarise(per_flight(r[L]["pred"]["ensemble"], y, f, t)).to_dict("records"):
                            metric_rows.append(dict(direction=d, split=s, target=t, lookback_s=L, origin_set="primary (L=90 eligible)", **row))
                        fm[L] = flight_mae(r[L]["pred"]["ensemble"], y, f, t)
                        for k, arr in r[L]["pred"].items():
                            if k.startswith("seed"):
                                seed_rows.append(dict(direction=d, split=s, target=t, lookback_s=L, origin_set="primary (L=90 eligible)",
                                                      seed=int(k[4:]), cum_mae_60=macro_mae(arr, y, f, t, 60), cum_mae_10=macro_mae(arr, y, f, t, 10)))
                    for L in (10, 60, 90):
                        pair_rows.append(dict(direction=d, split=s, target=t, horizon_s=60, candidate=f"L{L}", reference="L30",
                                              **paired(fm[L], fm[30], BOOT["replicates"], BOOT["seed"])))
                    # full availability: each length on its natural origins
                    n30 = recs[(d, 30, t, s)]
                    for L in LENGTHS:
                        rec = recs[(d, L, t, s)]
                        avail_rows.append(dict(direction=d, split=s, target=t, lookback_s=L, origins=int(len(rec["flight_id"])),
                                               flights=int(pd.unique(rec["flight_id"]).size),
                                               origins_excluded_vs_L30=int(len(n30["flight_id"]) - len(rec["flight_id"])),
                                               flights_excluded_vs_L30=int(pd.unique(n30["flight_id"]).size - pd.unique(rec["flight_id"]).size),
                                               cum_mae_60_natural=macro_mae(rec["pred"]["ensemble"], rec["truth"], rec["flight_id"], t, 60),
                                               cum_mae_10_natural=macro_mae(rec["pred"]["ensemble"], rec["truth"], rec["flight_id"], t, 10)))
                    # depth check (descriptive): 5-level L30 vs EXP70 RES_local on the 30-s origins
                    name, fid, org, pred70 = exp70_res_local(d, t, s)
                    assert (fid == n30["flight_id"]).all() and (org == n30["origin_s"]).all()
                    a, b = flight_mae(n30["pred"]["ensemble"], n30["truth"], fid, t), flight_mae(pred70, n30["truth"], fid, t)
                    depth_rows.append(dict(direction=d, split=s, target=t, candidate="L30 (5 levels)", reference=name, horizon_s=60,
                                           **paired(a, b, BOOT["replicates"], BOOT["seed"])))
        pd.DataFrame(metric_rows).to_csv(OUT / "metrics_all_horizons.csv", index=False)
        pd.DataFrame(seed_rows).to_csv(OUT / "seed_metrics.csv", index=False)
        pd.DataFrame(pair_rows).to_csv(OUT / "paired_comparisons_60s.csv", index=False)
        pd.DataFrame(avail_rows).to_csv(OUT / "availability_natural_origins.csv", index=False)
        pd.DataFrame(depth_rows).to_csv(OUT / "depth_check.csv", index=False)
        write_json(OUT / "evaluation_record.json", dict(created_utc=utc_now(), horizons_s=list(HORIZONS),
                                                       exposure="source_test and target_test cohorts were scored in V3-V6: exploratory only"))
        log.close("completed", "results/EXP71_temporal_context/{gate_T,evaluation_record}.json; *.csv", note=f"FINAL-T {gate['decision']}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
