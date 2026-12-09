"""R1 revision, Phase 2, WP2.4: one named oracle for the distance tasks.

The article now quotes three oracles (recorded future speed with forecast power): CEM-Net power in the threshold-distance text
(EXP55 combination 8b: 2.1 and 12.0 m at 10 Wh, source test), ACEM-Net power in Fig. 5 (EXP63: 1.98 and 11.14 m), and Power-TCN
power in the local-allowance figure (EXP74) and in Fig. B. This script puts all three power models on the same footing for the
threshold-distance task: it recomputes the two stored oracles with the stored range functions (scripts/v5/exp55_range.py,
imported, never edited; energycast_v5.range_tasks) from stored forecasts and recorded truth, checks that they equal the stored
values, and adds Power-TCN power with recorded speed (post hoc). No model is fitted.

Writes results/R1_threshold_oracle/: macro.csv (Task C distance MAE and the other stored metrics, every budget and split),
checks.csv, summary.json. Run from the repository:
    .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_14_threshold_oracle.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "v5"))
import _v5path  # noqa: E402,F401
import exp55_range as X55  # noqa: E402  (stored range-table helpers; imported, never edited)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energycast_v5.common import RESULTS, sha256, utc_now  # noqa: E402
from energycast_v5.experiment_data import direction_data  # noqa: E402
from energycast_v5.range_tasks import observed_outcomes  # noqa: E402

OUT = RESULTS / "R1_threshold_oracle"
E53, R61 = RESULTS / "EXP53_joint_energy_motion", RESULTS / "EXP61_adaptive_energy_motion"
S55 = RESULTS / "EXP55_trajectory_range" / "metrics_macro_flight.csv"
S63 = RESULTS / "EXP63_adaptive_range" / "range_metrics_macro_flight.csv"
LOCK61 = R61 / "selection_lock_validation.json"
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "source_test", "target_test")
P, V = "power_w", "hspeed_mps"
CMB = {  # combination -> (power, speed, where it is stored)
    "CEM-Net power, recorded speed": ("J_power", "Oracle_speed", "EXP55 combination 8b"),
    "ACEM-Net power, recorded speed": ("V6_power", "Oracle_speed", "EXP63 combination V6_power_oracle_speed"),
    "Power-TCN power, recorded speed": ("D_power_only", "Oracle_speed", "post hoc (computed here)"),
    "Recorded power and speed": ("Oracle_power", "Oracle_speed", "EXP55 combination 8c (error 0 by definition)"),
}


def trajectories(d, split, w):
    truth = np.load(E53 / d / "truth.npz")
    assert (truth[f"{split}_flight_id"] == w.flight_id).all() and (truth[f"{split}_origin_s"] == w.origin_s).all()

    def e53(job, target):
        with np.load(E53 / d / f"pred_{job}_{split}.npz") as z:
            return z[f"{target}_ensemble"].astype(np.float32)
    sel = json.loads(LOCK61.read_text(encoding="utf-8"))["directions"][d]["selected_V6_forecaster"]
    with np.load(R61 / d / f"pred_{sel}_{split}.npz") as z:
        assert (z["flight_id"] == w.flight_id).all() and (z["origin_s"] == w.origin_s).all()
        v6 = z[f"{P}_ensemble"].astype(np.float32)
    power = {"Oracle_power": w.power.astype(np.float32), "D_power_only": e53("D_power_only", P),
             "J_power": e53("G_joint_integrated", P), "V6_power": v6}
    speed = {"Oracle_speed": w.speed.astype(np.float32)}
    return power, speed, sel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts, sels = [], {}
    for d in DIRS:
        data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
        for split in SPLITS:
            w = data[split]
            power, speed, sels[d] = trajectories(d, split, w)
            cmb = {k: dict(label=k, power=p, speed=s) for k, (p, s, _) in CMB.items()}
            o = X55.origin_rows(d, split, observed_outcomes(w), power, speed, cmb, [])
            parts.append(o)
    o = pd.concat(parts, ignore_index=True)
    macro = X55.macro_table(X55.flight_table(o))
    macro["provenance"] = macro.combo.map({k: v[2] for k, v in CMB.items()})
    macro.to_csv(OUT / "macro.csv", index=False)

    c = macro[macro.task == "C_distance_m"].set_index(["direction", "split", "budget_wh", "combo"]).mae
    s55 = pd.read_csv(S55)
    s55 = s55[s55.task == "C_distance_m"].set_index(["direction", "split", "budget_wh", "combo"]).mae
    s63 = pd.read_csv(S63)
    s63 = s63[s63.task == "C_distance_m"].set_index(["direction", "split", "budget_wh", "combo"]).mae
    checks = []
    for (d, split, b, combo), v in c.items():
        if combo == "CEM-Net power, recorded speed" and (d, split, b, "8b") in s55.index:
            checks.append(dict(direction=d, split=split, budget_wh=b, combo=combo, stored_in="EXP55 8b", stored=s55[(d, split, b, "8b")], recomputed=v))
        if combo == "ACEM-Net power, recorded speed" and (d, split, b, "V6_power_oracle_speed") in s63.index:
            checks.append(dict(direction=d, split=split, budget_wh=b, combo=combo, stored_in="EXP63 V6_power_oracle_speed",
                               stored=s63[(d, split, b, "V6_power_oracle_speed")], recomputed=v))
        if combo == "Recorded power and speed":
            checks.append(dict(direction=d, split=split, budget_wh=b, combo=combo, stored_in="definition", stored=0.0, recomputed=v))
    chk = pd.DataFrame(checks)
    chk["equal"] = np.isclose(chk.stored, chk.recomputed, rtol=1e-9, atol=1e-9)
    chk.to_csv(OUT / "checks.csv", index=False)
    assert chk.equal.all(), chk[~chk.equal]
    at10 = c.xs(10, level="budget_wh").xs("source_test", level="split").unstack("combo")
    summary = dict(created_utc=utc_now(), selected_adaptive_model=sels, checks=int(len(chk)), all_equal=bool(chk.equal.all()),
                   source_test_10wh_task_c_mae_m={d: {k: float(v) for k, v in at10.loc[d].items()} for d in DIRS},
                   inputs={p.relative_to(PROJECT.parent).as_posix(): sha256(p) for p in (S55, S63, LOCK61)})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
