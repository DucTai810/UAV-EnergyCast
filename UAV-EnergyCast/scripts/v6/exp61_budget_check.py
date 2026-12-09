"""EXP61 diagnostic: is the V5 joint-versus-independent distance gap an artefact of the 1,600-update budget?

Most V5 speed and joint fits stopped at the update cap with the best validation check in the last two checks
(failure_mechanism/convergence.csv). This bounded check refits E_speed_only and the V5-selected G_joint_integrated
structure with seed 42 and learning rate 1e-3 (the V5 choice for both, in both directions) under a doubled cap of
3,200 updates; every other setting is the V5 recipe. Only source validation and source calibration are scored.
It is a diagnostic: none of these fits is a V6 candidate or control. Usage: exp61_budget_check.py <direction>
"""
import json
import sys
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.training import fit_neural, load_neural, predict, source_statistics
from energycast_v6.common import CHECKPOINTS, PROJECT, RESULTS, RunLog, write_json
from energycast_v6.evaluation import macro_mae

B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
C53 = json.loads((PROJECT / "configs/v5/EXP53_54_joint_energy_motion.json").read_text(encoding="utf-8"))
E53 = RESULTS / "EXP53_joint_energy_motion"
OUT = RESULTS / "EXP61_adaptive_energy_motion" / "budget_check"
P, V = "power_w", "hspeed_mps"
FULL = tuple(C53["matched_inputs"])
CAP = 3200


def main(direction):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    log = RunLog(f"EXP61-budget-check-{direction}", Path(__file__))
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        ck = CHECKPOINTS / "EXP61_adaptive_energy_motion/budget_check" / direction
        cfg = dict(B52, max_optimizer_updates=CAP)
        data = direction_data(direction, B52["train_window_cap"], B52["window_cap_seed"])
        tr, va = data["train"], data["validation"]
        xtr, xva = select_channels(tr.x, FULL), select_channels(va.x, FULL)
        fits = pd.read_csv(E53 / direction / "fits.csv")
        g = fits[(fits.job == "G_joint_integrated") & (fits.role == "member") & (fits.seed == 42)].iloc[0]
        gw = json.loads(g.weights)
        jobs = {"E_speed_only": ((V,), {V: 1}, {V: 1}, {V: 1.0}),
                "G_joint_integrated": ((P, V), {P: gw.get("P", 0), V: gw.get("v", 0)}, {P: gw.get("E", 0), V: gw.get("D", 0)},
                                       {P: .5, V: .5})}
        rows = []
        for job, (targets, pw, iw, sel) in jobs.items():
            ytr = {P: tr.power, V: tr.speed}
            stats = source_statistics(xtr, {t: ytr[t] for t in targets}, FULL, B52["horizons_s"], B52["floor_minimum"])
            rec = fit_neural(f"{job}_lr0.001_seed42_u{CAP}", ck, "StandardTCN", FULL, targets, stats,
                             dict(x=xtr, y={t: ytr[t] for t in targets}, flight_id=tr.flight_id),
                             dict(x=xva, y={t: {P: va.power, V: va.speed}[t] for t in targets}, flight_id=va.flight_id),
                             cfg, 42, 1e-3, pw, iw, sel, width=24)
            model = load_neural(rec)
            for split in ("validation", "calibration"):
                w = data[split]
                pred = predict(model, select_channels(w.x, FULL))
                with np.load(E53 / direction / f"pred_{job}_{split}.npz") as z:
                    v5 = {t: z[f"{t}_seed42"] for t in targets}
                for t in targets:
                    y = w.speed if t == V else w.power
                    rows.append(dict(direction=direction, job=job, split=split, target=t,
                                     metric="distance_mae_60s_m" if t == V else "energy_mae_60s_wh",
                                     v5_1600_updates=macro_mae(v5[t], y, w.flight_id, t),
                                     v6_3200_updates=macro_mae(pred[t], y, w.flight_id, t),
                                     selected_update=rec["selected_update"], completed_updates=rec["completed_updates"],
                                     stop_reason=rec["stop_reason"], training_seconds=rec["training_seconds"],
                                     checkpoint_sha256=rec["checkpoint_sha256"]))
        pd.DataFrame(rows).to_csv(OUT / f"budget_check_{direction}.csv", index=False)
        write_json(OUT / f"budget_check_{direction}.json", dict(cap=CAP, seed=42, learning_rate=1e-3, G_weights=gw,
                                                                purpose=__doc__.strip().splitlines()[0]))
        log.close("completed", f"results/EXP61_adaptive_energy_motion/budget_check/budget_check_{direction}.csv")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
