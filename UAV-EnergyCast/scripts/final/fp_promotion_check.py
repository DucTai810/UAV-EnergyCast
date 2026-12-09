"""Selection of directive section 8 after a final-phase criterion passed: candidate configurations, the frozen power
tolerance (final register FG03) and the moving-average check (configs/final/final_gate_rules.json, "selection").

Operationalisation, written and committed after gate_T.json (FINAL-T: PASS) and before any number below was computed.
Source validation only, on the primary comparison set of the history-length study (origins eligible for 90 s of history):
  1. Candidate configuration, per training direction and target: the longer history (60 or 90 s) whose FINAL-T benefit
     held; if both held, the one with the lower source-validation 60-s cumulative MAE (the tie rule of FINAL-R R2).
     A target without a benefiting length has no candidate.
  2. Power tolerance (FG03, frozen with the residual protocol), power candidates only: the mean over the five horizons
     (1, 5, 10, 30, 60 s) of the cumulative-energy MAE <= 1.02 x that of the historical Power-TCN (D_power_only), and the
     mean over the five horizons of the endpoint power MAE <= 1.05 x that of the historical Power-TCN, on the same
     origins. FG03 is an energy-accuracy gate, so a speed candidate has no power tolerance; its five-horizon ratio to the
     historical Speed-TCN is reported for information.
  3. Promotion: a candidate is promoted if it has no power tolerance or holds it. The moving average is retained where it
     is better: if the source-selected moving average has a 60-s cumulative MAE no larger than the promoted
     configuration's on the same origins, the moving average stays the recommended forecaster for that target.
  4. Scope of a promotion: the configuration becomes the recommended research forecaster for that training direction and
     target at origins with at least its history length; earlier origins keep the 30-s default. The prototype's default
     is not changed in this phase: it serves the earlier-gate default for both datasets, and integrating a per-direction
     history-length variant would require changing the application and repeating the paced and browser benchmarks, which
     the frozen compute register does not include. Model-only latency of every history length is measured in EXP76.
Pooled training (added and committed before gate_M.json existed): applied only if FINAL-M is PASS (a PARTIAL promotes
nothing, as for every final-phase study).
  5. Candidate: the pooled configuration that benefited both datasets; if both did, the one with the lower mean of its
     four 60-s cumulative MAE ratios (two datasets x two targets) to the single-dataset residual TCN.
  6. Power tolerance on each dataset's validation flights, against the historical Power-TCN trained on that dataset, with
     the thresholds of item 2; the moving-average check of item 3 against that dataset's source-selected moving average.
  7. If the history-length and pooled studies both promote a configuration for the same dataset and target, neither
     replaces the other: they were never compared on common origins and training data, so both are reported as
     promoted alternatives and no combined model is formed.

Usage:  fp_promotion_check.py
Output: results/final_phase/promotion_check.json
"""
import json
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import RESULTS, RunLog, sha256, utc_now, write_json
from energycast_final.evaluation import HORIZONS, macro_mae, mean_over_horizons
from energycast_v5.experiment_data import direction_data
import exp70_evaluate as X70
import exp71_evaluate as X71

OUT = RESULTS / "final_phase" / "promotion_check.json"
P, V = "power_w", "hspeed_mps"
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
HIST = {P: "D_power_only", V: "E_speed_only"}


def pooled_rows():
    gp = RESULTS / "EXP72_multi_domain" / "gate_M.json"
    if not gp.exists():
        return [dict(study="pooled training", candidate=None, note="gate_M.json not written yet")]
    g = json.loads(gp.read_text(encoding="utf-8"))
    if g["decision"] != "PASS":
        return [dict(study="pooled training", candidate=None, note=f"FINAL-M {g['decision']}: nothing promoted")]
    both = [c for c in ("POOL_RES_local", "POOL_RES_local_balanced") if all(g["datasets"][ds]["configurations"][c]["benefits"] for ds in g["datasets"])]
    cfg = min(both, key=lambda c: np.mean([g["datasets"][ds]["configurations"][c]["ratios"][t] for ds in g["datasets"] for t in (P, V)]))
    rows = []
    for ds, d in (("AMOVFLY", "AMOVFLY_to_M100D"), ("M100D", "M100D_to_AMOVFLY")):
        data = direction_data(d, X70.B52["train_window_cap"], X70.B52["window_cap_seed"])
        models, _ = X70.load_models(d, data, None)
        s = "validation"
        for t in (P, V):
            z = np.load(RESULTS / "EXP72_multi_domain" / f"pred_{cfg}_{X71.SHORT[t]}_{ds}_{s}.npz")
            assert (z["flight_id"] == data[s].flight_id).all() and (z["origin_s"] == data[s].origin_s).all(), (cfg, ds, t)
            y = (data[s].power if t == P else data[s].speed).astype(np.float64)
            f = data[s].flight_id
            cand = z[f"{t}_ensemble"].astype(np.float64)
            hist = models[t][HIST[t]][s]["ensemble"].astype(np.float64)
            ma = models[t]["SelectedMA"][s]["ensemble"].astype(np.float64)
            five_c, five_h = mean_over_horizons(cand, y, f, t), mean_over_horizons(hist, y, f, t)
            row = dict(study="pooled training", direction=d, dataset=ds, target=t, candidate=cfg, flights=int(pd.unique(f).size), origins=int(len(f)),
                       five_horizon_cum_mae=five_c, five_horizon_cum_mae_historical=five_h, five_horizon_ratio=five_c / five_h,
                       cum_mae_60=macro_mae(cand, y, f, t, 60), cum_mae_60_historical=macro_mae(hist, y, f, t, 60),
                       cum_mae_60_selected_ma=macro_mae(ma, y, f, t, 60))
            if t == P:
                ec = float(np.mean([macro_mae(cand, y, f, t, h, "end") for h in HORIZONS]))
                eh = float(np.mean([macro_mae(hist, y, f, t, h, "end") for h in HORIZONS]))
                row.update(endpoint_power_mae_mean=ec, endpoint_power_mae_mean_historical=eh, endpoint_ratio=ec / eh,
                           tolerance_applies=True, tolerance_holds=bool(five_c <= 1.02 * five_h and ec <= 1.05 * eh))
            else:
                row.update(tolerance_applies=False, tolerance_holds=None)
            row["promoted"] = bool(row["tolerance_holds"] is not False)
            row["moving_average_retained"] = bool(row["promoted"] and row["cum_mae_60_selected_ma"] <= row["cum_mae_60"])
            rows.append(row)
    return rows


def main():
    log = RunLog("FP-promotion-check", Path(__file__))
    try:
        gate_p = RESULTS / "EXP71_temporal_context" / "gate_T.json"
        gate = json.loads(gate_p.read_text(encoding="utf-8"))
        rows = []
        for d in DIRS:
            data = direction_data(d, X70.B52["train_window_cap"], X70.B52["window_cap_seed"])
            models, _ = X70.load_models(d, data, None)
            s = "validation"
            ref_index = X71.keys(data[s].flight_id, data[s].origin_s)
            primary = X71.keys(X71.load(d, 90, P, s)["flight_id"], X71.load(d, 90, P, s)["origin_s"])
            pos = pd.Series(np.arange(len(ref_index)), index=ref_index).loc[primary].to_numpy()
            for t in (P, V):
                g = gate["directions"][d][t]
                ok = [int(k[1:3]) for k, v in g["comparisons"].items() if v["benefit"]]
                if not ok:
                    rows.append(dict(direction=d, target=t, candidate=None, note="no longer history met the FINAL-T benefit"))
                    continue
                L = min(ok, key=lambda x: g["cum_mae_60"][str(x)])
                rec = X71.restrict(X71.load(d, L, t, s), primary)
                y = rec["truth"]
                f = rec["flight_id"]
                truth = (data[s].power if t == P else data[s].speed)[pos].astype(np.float64)
                assert np.allclose(y, truth, atol=1e-3), (d, t, "EXP71 truth differs from the EXP70 truth on the primary set")
                cand = rec["pred"]["ensemble"]
                hist = models[t][HIST[t]][s]["ensemble"][pos].astype(np.float64)
                ma = models[t]["SelectedMA"][s]["ensemble"][pos].astype(np.float64)
                five_c, five_h = mean_over_horizons(cand, y, f, t), mean_over_horizons(hist, y, f, t)
                row = dict(direction=d, target=t, candidate=f"history {L} s", lookback_s=L, flights=int(pd.unique(f).size), origins=int(len(f)),
                           five_horizon_cum_mae=five_c, five_horizon_cum_mae_historical=five_h, five_horizon_ratio=five_c / five_h,
                           cum_mae_60=macro_mae(cand, y, f, t, 60), cum_mae_60_historical=macro_mae(hist, y, f, t, 60),
                           cum_mae_60_selected_ma=macro_mae(ma, y, f, t, 60))
                if t == P:
                    ec = float(np.mean([macro_mae(cand, y, f, t, h, "end") for h in HORIZONS]))
                    eh = float(np.mean([macro_mae(hist, y, f, t, h, "end") for h in HORIZONS]))
                    row.update(endpoint_power_mae_mean=ec, endpoint_power_mae_mean_historical=eh, endpoint_ratio=ec / eh,
                               tolerance_applies=True, tolerance_holds=bool(five_c <= 1.02 * five_h and ec <= 1.05 * eh))
                else:
                    row.update(tolerance_applies=False, tolerance_holds=None)
                row["promoted"] = bool(row["tolerance_holds"] is not False)
                row["moving_average_retained"] = bool(row["promoted"] and row["cum_mae_60_selected_ma"] <= row["cum_mae_60"])
                rows.append(row)
        for r in rows:
            r["study"] = "history length"
        rows += pooled_rows()
        cands = [r for r in rows if r.get("candidate")]
        tol = [r for r in cands if r["tolerance_applies"]]
        fg03 = "NOT_APPLICABLE" if not tol else ("PASS" if all(r["tolerance_holds"] for r in tol) else "FAIL")
        write_json(OUT, dict(created_utc=utc_now(), gate=dict(path="results/EXP71_temporal_context/gate_T.json", sha256=sha256(gate_p),
                                                               decision=gate["decision"]),
                             rule=__doc__.split("Usage:")[0].strip(), split="validation", origin_set="primary (eligible for 90 s of history)",
                             configurations=rows, fg03_power_tolerance=fg03,
                             promoted=[f"{r['study']}|{r['direction']}|{r['target']}|{r['candidate']}" for r in cands if r["promoted"]],
                             application_default_changed=False))
        print(pd.DataFrame(rows).to_string(), "\nFG03 power tolerance:", fg03, flush=True)
        log.close("completed", "results/final_phase/promotion_check.json", note=f"FG03 {fg03}")
    except Exception as error:
        log.close("failed", note=repr(error)[:300])
        raise


if __name__ == "__main__":
    main()
