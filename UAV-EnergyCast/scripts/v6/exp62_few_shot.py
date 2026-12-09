"""EXP62 protocol F (exploratory, separately labelled): few-shot target-domain adaptation of the V5 speed model.

For a direction S_to_T: each of the three V5 EXP53 E_speed_only members (trained on S) is fine-tuned on the
target-domain calibration flights of T, with early stopping on the target-domain validation flights of T
(configs/v6/EXP62_regime_aware.json protocols.F). Reference: the same architecture trained from scratch on the
same target calibration flights with the V5 recipe. Every model is scored on the target test of T, which is an
exposed cohort. Nothing here is zero-shot or source-only. Usage: exp62_few_shot.py <direction>
"""
import json
import sys
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.training import source_statistics
from energycast_v6.common import CHECKPOINTS, CONFIGS, PROJECT, RESULTS, RunLog, sha256, write_json
from energycast_v6.evaluation import flight_mae, paired_bootstrap
from energycast_v6.training import fit, load, predict

C62 = json.loads((CONFIGS / "EXP62_regime_aware.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
E52, E53 = RESULTS / "EXP52_speed_forecasting", RESULTS / "EXP53_joint_energy_motion"
CK53 = PROJECT / "checkpoints/v5/EXP53_joint_energy_motion"
OUT = RESULTS / "EXP62_regime_aware_forecasting" / "few_shot"
V = "hspeed_mps"
FULL = ("power_w", "hspeed_mps", "haccel_mps2", "vspeed_up_mps", "accel_norm_mps2")
OTHER = {"AMOVFLY_to_M100D": "M100D_to_AMOVFLY", "M100D_to_AMOVFLY": "AMOVFLY_to_M100D"}
FT = dict(B52, max_optimizer_updates=400, minimum_optimizer_updates=40, validate_every_updates=40,
          early_stopping_patience_checks=4)
SEED = 6211


def main(direction):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    log = RunLog(f"EXP62-few-shot-{direction}", Path(__file__))
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        ck = CHECKPOINTS / "EXP62_regime_aware_forecasting/few_shot" / direction
        src = direction_data(direction, B52["train_window_cap"], B52["window_cap_seed"])
        tgt = direction_data(OTHER[direction], B52["train_window_cap"], B52["window_cap_seed"])   # target domain as 'source' splits
        adapt, early, test = tgt["calibration"], tgt["validation"], src["target_test"]
        assert set(adapt.flight_id).isdisjoint(test.flight_id) and set(early.flight_id).isdisjoint(test.flight_id)
        xa, xe, xt = (select_channels(w.x, FULL) for w in (adapt, early, test))
        tr_dict = dict(x=xa, y={V: adapt.speed}, flight_id=adapt.flight_id)
        ev_dict = dict(x=xe, y={V: early.speed}, flight_id=early.flight_id)
        opts = dict(kind="V5Forecaster", channels=list(FULL), targets=[V], width=24)
        src_stats = source_statistics(select_channels(src["train"].x, FULL), {V: src["train"].speed}, FULL, B52["horizons_s"],
                                      B52["floor_minimum"])
        fits = pd.read_csv(E53 / direction / "fits.csv")
        members = fits[(fits.job == "E_speed_only") & (fits.role == "member")]
        preds, rows = {}, []
        for _, m in members.iterrows():
            rec5 = json.loads((CK53 / direction / f"{m.tag}.json").read_text(encoding="utf-8"))
            blob = torch.load(PROJECT / rec5["checkpoint"], weights_only=False)
            assert np.allclose(blob["floor"], src_stats["floor"]), "source statistics do not reproduce the V5 floor"
            seed = int(m.seed)
            rec = fit(f"E_finetune_seed{seed}", ck, opts, src_stats, tr_dict, ev_dict, FT, seed, 3e-4, {V: 1}, {V: 1}, {V: 1.0},
                      init_state=blob["state_dict"], init_note=f"{rec5['checkpoint']} sha256 {rec5['checkpoint_sha256']}")
            preds[f"finetuned_seed{seed}"] = predict(load(rec), xt)[V]
            with np.load(E53 / direction / f"pred_E_speed_only_target_test.npz") as z:
                preds[f"zero_shot_seed{seed}"] = z[f"{V}_seed{seed}"]
            rows.append(dict(model="finetuned", seed=seed, selected_update=rec["selected_update"], completed_updates=rec["completed_updates"],
                             stop_reason=rec["stop_reason"], score=rec["source_validation_score"], checkpoint_sha256=rec["checkpoint_sha256"]))
        # reference: same architecture from scratch on the same target calibration flights (V5 recipe)
        tgt_stats = source_statistics(xa, {V: adapt.speed}, FULL, B52["horizons_s"], B52["floor_minimum"])
        tuned = [fit(f"E_scratch_lr{lr}_seed42", ck, opts, tgt_stats, tr_dict, ev_dict, B52, 42, lr, {V: 1}, {V: 1}, {V: 1.0})
                 for lr in B52["learning_rates"]]
        best = min(tuned, key=lambda r: r["source_validation_score"])
        lr = best["options"]["learning_rate"]
        scratch = [best] + [fit(f"E_scratch_lr{lr}_seed{s}", ck, opts, tgt_stats, tr_dict, ev_dict, B52, s, lr, {V: 1}, {V: 1}, {V: 1.0})
                            for s in (43, 44)]
        for rec in scratch:
            preds[f"scratch_seed{rec['options']['seed']}"] = predict(load(rec), xt)[V]
            rows.append(dict(model="scratch_on_target_calibration", seed=rec["options"]["seed"], selected_update=rec["selected_update"],
                             completed_updates=rec["completed_updates"], stop_reason=rec["stop_reason"],
                             score=rec["source_validation_score"], checkpoint_sha256=rec["checkpoint_sha256"]))
        for kind in ("finetuned", "zero_shot", "scratch"):
            preds[f"{kind}_ensemble"] = np.mean([v for k, v in preds.items() if k.startswith(kind + "_seed")], 0).astype(np.float32)
        with np.load(E52 / direction / "predictions_target_test.npz") as z:
            assert (z["flight_id"] == test.flight_id).all() and (z["origin_s"] == test.origin_s).all()
            preds["Persistence"], preds["SelectedMA_source"] = z["Persistence"], z["SelectedMA"]
        np.savez_compressed(OUT / f"pred_target_test_{direction}.npz", flight_id=test.flight_id, origin_s=test.origin_s, **preds)
        fm = {k: flight_mae(v, test.speed, test.flight_id, V) for k, v in preds.items()}
        summary = [dict(direction=direction, cohort="target_test (exposed)", model=k, distance_mae_60s_m=float(v.mean()),
                        flights=int(len(v))) for k, v in fm.items()]
        comps = [dict(direction=direction, comparison=f"{a} - {b}", **paired_bootstrap(fm[a], fm[b], 2000, SEED))
                 for a, b in (("finetuned_ensemble", "zero_shot_ensemble"), ("finetuned_ensemble", "scratch_ensemble"),
                              ("finetuned_ensemble", "SelectedMA_source"), ("finetuned_ensemble", "Persistence"),
                              ("zero_shot_ensemble", "Persistence"))]
        pd.DataFrame(summary).to_csv(OUT / f"summary_{direction}.csv", index=False)
        pd.DataFrame(comps).to_csv(OUT / f"paired_{direction}.csv", index=False)
        pd.DataFrame(rows).to_csv(OUT / f"fits_{direction}.csv", index=False)
        write_json(OUT / f"protocol_{direction}.json", dict(label="few-shot target adaptation (exploratory; not zero-shot)",
                   adaptation_flights=sorted(set(adapt.flight_id)), early_stopping_flights=sorted(set(early.flight_id)),
                   test_cohort="target test (exposed)", fine_tune_budget={k: FT[k] for k in ("max_optimizer_updates", "validate_every_updates",
                   "early_stopping_patience_checks", "minimum_optimizer_updates")}, fine_tune_lr=3e-4,
                   config_sha256=sha256(CONFIGS / "EXP62_regime_aware.json")))
        log.close("completed", f"results/EXP62_regime_aware_forecasting/few_shot/ ({direction})")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
