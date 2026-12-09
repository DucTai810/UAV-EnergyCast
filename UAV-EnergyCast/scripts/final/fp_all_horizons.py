"""Complete multi-horizon forecasting matrix (directive section 14) from stored predictions; nothing is refitted.

Writes results/final_phase/:
  main_table_spec.json            frozen BEFORE any metric is computed by this script: cohort and models of the
                                  main-text all-horizon table (source test of both directions, the within-source
                                  held-out cohort; the target-test cohorts are exposed and go to the supplement)
  all_horizon_results.csv         one row per direction x split x target x model x horizon (1/5/10/30/60 s):
                                  endpoint and cumulative MAE / RMSE / RMSE(flight mean) / bias / flight sd,
                                  median and quartiles, normalised cumulative MAE, flight-bootstrap 95% CI of the
                                  macro MAE, flights, origins, seeds
  all_horizon_paired_vs_ma.csv    flight-level paired differences against the source-selected moving average at
                                  every horizon (endpoint and cumulative), matched origins
  all_horizon_seed_results.csv    the same macro metrics per seed where seeds are stored
  model_registry_all_horizons.json  display name <-> internal name <-> prediction file

Definitions: energycast_final.evaluation (macro-flight MAE; RMSE = sqrt of the mean over flights of per-flight MSE).
The earlier-stage constant-speed power ensemble (Power-CS) has stored predictions on the test splits only.

Usage: fp_all_horizons.py
"""
import json
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import CONFIGS, PROJECT, RESULTS, RunLog, freeze, utc_now, write_json
from energycast_final.evaluation import HORIZONS, cumulative, flight_mae, paired, per_flight, summarise
from energycast_v5.experiment_data import direction_data
from energycast_v5.range_tasks import trajectories

C70 = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
OUT = RESULTS / "final_phase"
P, V = "power_w", "hspeed_mps"
DIRECTIONS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "calibration", "source_test", "target_test")
E53, E61, E70 = RESULTS / "EXP53_joint_energy_motion", RESULTS / "EXP61_adaptive_energy_motion", RESULTS / "EXP70_residual_forecasting"
BOOT_SEED, BOOT_REPS = 7601, 1000

# display name, internal name, source (for the registry); order = table order
NEURAL = [  # (display, internal, folder, file stem, targets)
    ("Power-TCN", "D_power_only", E53, "D_power_only", (P,)),
    ("Speed-TCN", "E_speed_only", E53, "E_speed_only", (V,)),
    ("CEM-Pointwise", "F_joint_pointwise", E53, "F_joint_pointwise", (P, V)),
    ("CEM-Net (CEM-Integrated)", "G_joint_integrated", E53, "G_joint_integrated", (P, V)),
    ("Parameter-Matched Independent Models", "H_power_member/H_speed_member", E53, None, (P, V)),
    ("CEM-NoEnergyLoss", "G_no_energy_loss", E53, "G_no_energy_loss", (P, V)),
    ("CEM-NoDistanceLoss", "G_no_distance_loss", E53, "G_no_distance_loss", (P, V)),
    ("Capacity-Matched CEM", "G_capacity_matched", E53, "G_capacity_matched", (P, V)),
    ("Power-TCN-NoMotion", "D_without_motion_input", E53, "D_without_motion_input", (P,)),
    ("Speed-TCN-NoPower", "E_without_power_input", E53, "E_without_power_input", (V,)),
    ("ACEM-Net", "ACEM_G", E61, "ACEM_G", (P, V)),
    ("ACEM-NoRegime", "ACEM_noR", E61, "ACEM_noR", (P, V)),
    ("Fixed-Fusion", "Fixed_fusion", E61, "Fixed_fusion", (P, V)),
    ("Partial-Sharing", "Partial_sharing", E61, "Partial_sharing", (P, V)),
    ("Residual TCN (selected MA anchor, local scale)", "RES_local", E70, "RES_local_{s}", (P, V)),
    ("Residual TCN (selected MA anchor, fixed scale)", "RES_fixed", E70, "RES_fixed_{s}", (P, V)),
    ("Direct TCN (global standardisation)", "DIRECT_global", E70, "DIRECT_global_{s}", (P, V)),
    ("Residual TCN, pointwise loss", "RES_local_pointwise", E70, "RES_local_pw_{s}", (P, V)),
    ("Ridge residual", "RIDGE_residual", E70, "RIDGE_residual", (P, V)),
]
MAIN_SPEC = dict(
    cohort="source_test (both directions): flights held out from the source dataset's training, validation and calibration splits",
    why="fixed in advance; the target-test cohorts were scored in earlier stages and are reported in the supplement",
    power_models=["Persistence", "Source-selected MA", "Power-CS ensemble", "Power-TCN", "CEM-Net (CEM-Integrated)", "ACEM-Net",
                  "Residual TCN (selected MA anchor, local scale)"],
    speed_models=["Persistence", "Source-selected MA", "Source-Selected Speed Model", "Speed-TCN", "CEM-Net (CEM-Integrated)", "ACEM-Net",
                  "Residual TCN (selected MA anchor, local scale)"],
    metric="macro-flight MAE of endpoint power (W) and cumulative energy (Wh); endpoint speed (m/s) and cumulative path length (m); "
           "RMSE in the supplement",
    horizons_s=list(HORIZONS))


def models_for(direction, s, w, gate_b):
    power, speed, J = trajectories(direction, s, w)
    out = {P: {}, V: {}}
    seeds = {P: {}, V: {}}
    reg = []
    x = w.x
    out[P]["Persistence"] = np.repeat(x[:, -1, 0][:, None], 60, 1)
    out[V]["Persistence"] = np.repeat(x[:, -1, 1][:, None], 60, 1)
    out[P]["Source-selected MA"] = power["SelectedMA_power"]
    with np.load(RESULTS / "EXP52_speed_forecasting" / direction / f"predictions_{s}.npz") as z:
        out[V]["Source-selected MA"] = z["SelectedMA"]
        out[V]["MA30"] = z["MA30"]
        fam = gate_b["learned_candidate"].removesuffix("_ensemble")
        out[V]["Source-Selected Speed Model"] = z[gate_b["learned_candidate"]]
        seeds[V]["Source-Selected Speed Model"] = {k: z[f"{fam}_seed{k}"] for k in (42, 43, 44) if f"{fam}_seed{k}" in z}
    out[P]["MA30"] = np.repeat(x[:, :, 0].mean(1)[:, None], 60, 1)
    out[P]["Earlier-stage TCN (3 channels)"] = power["EXP24_StandardTCN"]
    if "EXP19_frozen" in power:
        out[P]["Power-CS ensemble"] = power["EXP19_frozen"]
    for disp, internal, folder, stem, targets in NEURAL:
        for t in targets:
            short = "P" if t == P else "V"
            if internal == "RES_local" and t == V and C70["anchors_source_selected"][V][direction] == 30:
                file = E53 / direction / f"pred_E_speed_only_{s}.npz"
            elif stem is None:
                file = E53 / direction / f"pred_{'H_power_member' if t == P else 'H_speed_member'}_{s}.npz"
            else:
                file = folder / direction / f"pred_{stem.format(s=short)}_{s}.npz"
            with np.load(file) as z:
                if "flight_id" in z.files:
                    assert (z["flight_id"] == w.flight_id).all() and (z["origin_s"] == w.origin_s).all(), file
                out[t][disp] = z[f"{t}_ensemble"]
                seeds[t][disp] = {int(k.split("seed")[1]): z[k] for k in z.files if k.startswith(f"{t}_seed")}
            reg.append(dict(display=disp, internal=internal, target=t, file=file.relative_to(PROJECT).as_posix(),
                            note="identical to Speed-TCN (anchor MA30; not refitted)" if file.name.startswith("pred_E_speed_only") and internal == "RES_local" else ""))
    return out, seeds, reg, J


def boot_ci(series, reps=BOOT_REPS, seed=BOOT_SEED):
    v = series.to_numpy(float)
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (reps, len(v)))].mean(1)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def main():
    log = RunLog("FP-all-horizons", Path(__file__))
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        freeze(OUT / "main_table_spec.json", MAIN_SPEC)
        rows, prow, srow, registry = [], [], [], {}
        for d in DIRECTIONS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            gate_b = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"][d]
            for s in SPLITS:
                w = data[s]
                f = w.flight_id
                models, seeds, reg, J = models_for(d, s, w, gate_b)
                registry[d] = reg
                for t in (P, V):
                    y = (w.power if t == P else w.speed).astype(np.float64)
                    ycum = cumulative(y, t)
                    ma = models[t]["Source-selected MA"]
                    for name, pred in models[t].items():
                        pred = np.asarray(pred, np.float64)
                        ok = np.isfinite(pred).all(1)
                        pf = per_flight(pred, y, f, t, mask=ok)
                        summ = summarise(pf)
                        for r in summ.to_dict("records"):
                            h = r["horizon_s"]
                            g = pf[pf.horizon_s == h].set_index("flight_id")
                            lo, hi = boot_ci(g.cum_ae)
                            elo, ehi = boot_ci(g.end_ae)
                            norm = float(pd.Series(np.abs(ycum[ok, h - 1])).groupby(f[ok]).mean().mean())
                            rows.append(dict(direction=d, split=s, target=t, model=name, seeds=len(seeds[t].get(name, {})) or (3 if name in (
                                "Power-CS ensemble", "Earlier-stage TCN (3 channels)") else 0), origins_all=int(len(f)), **r,
                                cum_mae_ci95_low=lo, cum_mae_ci95_high=hi, end_mae_ci95_low=elo, end_mae_ci95_high=ehi,
                                cum_mae_normalised=r["cum_mae"] / norm if norm else np.nan))
                            for kind in ("cum", "end"):
                                a = flight_mae(pred, y, f, t, h, kind, mask=ok)
                                b = flight_mae(ma, y, f, t, h, kind, mask=ok)
                                if name != "Source-selected MA":
                                    prow.append(dict(direction=d, split=s, target=t, model=name, reference="Source-selected MA", horizon_s=h, kind=kind,
                                                     **paired(a, b, BOOT_REPS, BOOT_SEED)))
                        for k, arr in seeds[t].get(name, {}).items():
                            for h in HORIZONS:
                                srow.append(dict(direction=d, split=s, target=t, model=name, seed=k, horizon_s=h,
                                                 end_mae=float(flight_mae(arr, y, f, t, h, "end").mean()),
                                                 cum_mae=float(flight_mae(arr, y, f, t, h, "cum").mean())))
                print(d, s, "done", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "all_horizon_results.csv", index=False)
        pd.DataFrame(prow).to_csv(OUT / "all_horizon_paired_vs_ma.csv", index=False)
        pd.DataFrame(srow).to_csv(OUT / "all_horizon_seed_results.csv", index=False)
        write_json(OUT / "model_registry_all_horizons.json", dict(created_utc=utc_now(), models=registry,
                                                                  statistical=["Persistence", "Source-selected MA", "MA30"],
                                                                  bootstrap=dict(replicates=BOOT_REPS, seed=BOOT_SEED, unit="flight")))
        log.close("completed", "results/final_phase/all_horizon_*.csv")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
