"""EXP80 local energy-budget integration check (directive section 8; acceptance T04).

1. Definitions: reads the EXP74 protocol and budget lock and records the exact definitions (budget = q x median
   source-train recorded 60-s energy, crossing convention, truncation at 60 s).
2. Reproduction: recomputes the stored EXP74 local_budget_metrics rows (every direction, split, budget, subset and
   method that EXP74 stored) with the shared function energycast_smartcity.local_budget.local_budget_distance,
   feeding it the same stored trajectories (scripts/final/exp74_local_budget.py load_trajectories and metrics,
   imported unchanged); every metric must agree to 1e-9.
3. Origin-level sample: for sampled stored origins, the shared function on the causal forecast store equals the
   function on the EXP53 stored ensemble predictions (store check of EXP77) at the same origins.
Writes results/EXP80_local_budget_integration/.
"""
import json
from pathlib import Path

import _scpath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_smartcity.common import CONFIGS, PROJECT, RESULTS, STORE, RunLog, rel, result_dir, sha256, utc_now, write_json
from energycast_smartcity.forecasters import DIRECTIONS, trajectory
from energycast_smartcity.local_budget import local_budget_distance

OUT = result_dir("EXP80")
E74 = RESULTS / "EXP74_local_budget_range"
METRICS = ("mae", "rmse", "bias", "over_probability", "mean_optimistic_error", "tau60_mae", "detection_accuracy", "sensitivity", "specificity")


def main():
    log = RunLog("EXP80-local-budget-check", Path(__file__))
    try:
        import exp74_local_budget as X74
        from energycast_v5.experiment_data import direction_data
        OUT.mkdir(parents=True, exist_ok=True)
        lock = json.loads((E74 / "budgets_lock.json").read_text(encoding="utf-8"))
        stored = pd.read_csv(E74 / "local_budget_metrics.csv")
        rows, worst = [], 0.0
        for d in DIRECTIONS:
            data = direction_data(d, X74.B52["train_window_cap"], X74.B52["window_cap_seed"])
            traj = X74.load_trajectories(d, data)
            b = lock["budgets"][d]
            grid = [(f"q{q}", b["source_relative"][str(q)]) for q in X74.QS] + [(f"{k}Wh", float(v)) for k, v in b["historical"].items()]
            for s in X74.SPLITS:
                methods, (tp, tv) = traj[s]
                f = data[s].flight_id
                for name, budget in grid:
                    t = local_budget_distance(tp, tv, budget)
                    for mname, (pp, pv) in methods.items():
                        pr = local_budget_distance(pp, pv, budget)
                        for subset, mask in (("all_origins", np.ones(len(f), bool)), ("recorded_crossing", t["crossed"])):
                            if mask.sum() == 0:
                                continue
                            mine = X74.metrics(pr["distance_m"][mask], t["distance_m"][mask], f[mask], t["crossed"][mask], pr["crossed"][mask],
                                               (pr["tau_s"] - t["tau_s"])[mask])
                            ref = stored[(stored.direction == d) & (stored.split == s) & (stored.budget == name) & (stored.subset == subset)
                                         & (stored.method == mname)]
                            if not len(ref):
                                continue
                            ref = ref.iloc[0]
                            diff = max(abs(float(mine[k]) - float(ref[k])) for k in METRICS
                                       if pd.notna(ref[k]) and np.isfinite(mine[k]))
                            worst = max(worst, diff)
                            rows.append(dict(direction=d, split=s, budget=name, subset=subset, method=mname, stored_mae=float(ref["mae"]),
                                             reproduced_mae=float(mine["mae"]), max_abs_metric_difference=diff))
        R = pd.DataFrame(rows)
        R.to_csv(OUT / "exp74_reproduction.csv", index=False)
        # 3. origin-level: store forecasts vs EXP53 stored predictions through the shared function
        samp = []
        for d in DIRECTIONS:
            budget = lock["budgets"][d]["source_relative"]["0.5"]
            e53 = RESULTS / "EXP53_joint_energy_motion" / d
            truth = np.load(e53 / "truth.npz")
            zd = np.load(e53 / "pred_D_power_only_validation.npz")["power_w_ensemble"]
            ze = np.load(e53 / "pred_E_speed_only_validation.npz")["hspeed_mps_ensemble"]
            fl, og = truth["validation_flight_id"], truth["validation_origin_s"]
            rng = np.random.default_rng(8001)
            for i in rng.choice(len(fl), 200, replace=False):
                z = np.load(STORE / "forecast_store" / d / f"{fl[i]}.npz")
                st = {k: z[k] for k in z.files}
                j = int(np.flatnonzero(st["origin_s"] == og[i])[0])
                pp, pv = trajectory(st, "Independent_TCNs", rows=[j])
                a = local_budget_distance(pp[0], pv[0], budget)
                b = local_budget_distance(zd[i], ze[i], budget)
                samp.append(dict(direction=d, flight_id=fl[i], origin_s=int(og[i]), store_distance_m=float(a["distance_m"]),
                                 stored_prediction_distance_m=float(b["distance_m"]), abs_difference_m=abs(float(a["distance_m"]) - float(b["distance_m"]))))
        S = pd.DataFrame(samp)
        S.to_csv(OUT / "origin_sample_store_vs_exp53.csv", index=False)
        cfg74 = json.loads((CONFIGS.parent / "final" / "EXP74_local_budget_range.json").read_text(encoding="utf-8"))
        write_json(OUT / "record.json", dict(
            created_utc=utc_now(), shared_function="src/energycast_smartcity/local_budget.py::local_budget_distance",
            shared_function_sha256=sha256(PROJECT / "src/energycast_smartcity/local_budget.py"),
            exp74_definitions=dict(budget_rule="A = q x median source-train recorded E(60) per direction, q in {0.25, 0.5, 0.75}; primary q = 0.5; "
                                               "historical 5/10/20 Wh secondary", budgets_wh=lock["budgets"],
                                   crossing="energycast_v5.range_tasks.crossing_within: right rectangles, linear within the crossing second; "
                                            "no crossing within 60 s -> tau = 60 and the 60-s path length (truncated)",
                                   exp74_config_keys=sorted(cfg74)),
            reproduced_rows=len(R), worst_metric_difference=worst, reproduces=bool(worst <= 1e-9),
            origin_sample=len(S), origin_sample_max_abs_difference_m=float(S.abs_difference_m.max()),
            users=["scripts/smart_city/exp79_selection.py (metrics)", "src/energycast_smartcity/risk_policy.py (mission screening)",
                   "web/smart_city/backend (Energy & Range Intelligence API)"],
            separation=dict(local_allowance="allowance above reserve at the origin, declared per call", reserve="deducted once, before the call",
                            battery_capacity="not modelled", state_of_charge="not measured in the datasets")))
        log.close("completed", rel(OUT), note=f"{len(R)} rows reproduced; worst {worst:.2e}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
