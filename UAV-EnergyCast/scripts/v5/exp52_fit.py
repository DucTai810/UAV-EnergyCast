"""EXP52 fitting stage for one direction (resumable). Usage: exp52_fit.py <direction>

Fits on source train, selects on source validation, and stores predictions for every
split. It never computes target-test metrics; exp52_evaluate.py does that after Gate B.
"""
import json
import sys
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.baselines import constant_acceleration, moving_average, persistence
from energycast_v5.common import PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json
from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.models import tabular_predict
from energycast_v5.training import (fit_neural, fit_tabular, latency_ms, load_neural, predict, selection_score,
                                    source_statistics)

CFG_PATH = PROJECT / "configs/v5/EXP52_speed_forecasting.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
ROOT = RESULTS / "EXP52_speed_forecasting"
SPEED = "hspeed_mps"
EVAL_SPLITS = ("validation", "calibration", "source_test", "target_test")


def main(direction):
    torch.set_num_threads(CFG["torch_threads"])
    torch.use_deterministic_algorithms(True)
    log = RunLog(f"EXP52-fit-{direction}", Path(__file__))
    out = ROOT / direction
    ckpt_dir = PROJECT / "checkpoints/v5/EXP52_speed_forecasting" / direction
    out.mkdir(parents=True, exist_ok=True)
    try:
        if not (ROOT / "protocol.json").exists():
            write_json(ROOT / "protocol.json", dict(created_utc=utc_now(), config=CFG, config_sha256=sha256(CFG_PATH),
                                                    environment=environment()))
        data = direction_data(direction, CFG["train_window_cap"], CFG["window_cap_seed"])
        tr, va = data["train"], data["validation"]
        write_json(out / "window_counts.json", {k: dict(origins=int(len(w.origin_s)), flights=int(len(np.unique(w.flight_id))))
                                                for k, w in data.items()})
        pd.DataFrame(dict(flight_id=tr.flight_id, origin_s=tr.origin_s)).to_csv(out / "training_window_ids.csv", index=False)
        sp = 1  # index of hspeed in CHANNELS
        preds = {s: {} for s in EVAL_SPLITS}
        models = []

        def hist(w):
            return w.x[:, :, sp]

        # --- statistical baselines (no target information) ---
        cap = float(np.quantile(tr.speed, .999))
        ma_scores = {}
        for win in CFG["statistical"]["SelectedMA"]["windows_s"]:
            p = moving_average(hist(va), win)
            ma_scores[win] = float(pd.DataFrame(dict(e=np.abs(p.sum(1) - va.speed.sum(1)), f=va.flight_id)).groupby("f").e.mean().mean())
        sel_win = min(ma_scores, key=ma_scores.get)
        write_json(out / "statistical_selection.json", dict(ma_window_scores_m=ma_scores, selected_ma_window_s=sel_win,
                                                             constant_acceleration_cap_mps=cap))
        for s in EVAL_SPLITS:
            w = data[s]
            preds[s]["Persistence"] = persistence(hist(w))
            preds[s]["MA30"] = moving_average(hist(w), 30)
            preds[s]["SelectedMA"] = moving_average(hist(w), sel_win)
            preds[s]["ConstantAcceleration"] = constant_acceleration(hist(w), CFG["statistical"]["ConstantAcceleration"]["slope_window_s"], cap)
        for name in ("Persistence", "MA30", "SelectedMA", "ConstantAcceleration"):
            models.append(dict(model=name, family=name, feature_set="speed history", kind="statistical", seed=None,
                               parameters=0, latency=latency_ms(lambda x: persistence(x[:, :, sp]), va.x)))

        # --- learned models ---
        horizons = CFG["horizons_s"]
        tuned = []
        for fs, chans in CFG["feature_sets"].items():
            xtr, xva = select_channels(tr.x, chans), select_channels(va.x, chans)
            stats = source_statistics(xtr, {SPEED: tr.speed}, chans, horizons, CFG["floor_minimum"])
            idx = chans.index(SPEED)
            for fam, grid in CFG["tabular_families"].items():
                for g in grid:
                    params = dict(g, rounds=CFG["xgboost"]["rounds"], learning_rate=CFG["xgboost"]["learning_rate"],
                                  max_bin=CFG["xgboost"]["max_bin"])
                    est, secs = fit_tabular(fam, params, xtr, tr.speed, stats["floor"], idx, CFG["tuning_seed"], CFG["tree_threads"])
                    vp = tabular_predict(est, xva, stats["floor"], idx)
                    score = selection_score({SPEED: vp}, {SPEED: va.speed}, va.flight_id, stats["cum_scale"], {SPEED: 1.0}, horizons)
                    tuned.append(dict(family=fam, feature_set=fs, option=json.dumps(g), seed=CFG["tuning_seed"], score=score,
                                      seconds=secs, est=est, stats=stats, chans=chans, idx=idx, kind="tabular"))
            for fam in CFG["neural_families"]:
                for lr in CFG["learning_rates"]:
                    rec = fit_neural(f"{fam}_{fs}_lr{lr}_seed{CFG['tuning_seed']}", ckpt_dir, fam, chans, (SPEED,), stats,
                                     dict(x=xtr, y={SPEED: tr.speed}, flight_id=tr.flight_id),
                                     dict(x=xva, y={SPEED: va.speed}, flight_id=va.flight_id), CFG, CFG["tuning_seed"], lr,
                                     {SPEED: 1.0}, {SPEED: 1.0}, {SPEED: 1.0})
                    tuned.append(dict(family=fam, feature_set=fs, option=json.dumps(dict(learning_rate=lr)), seed=CFG["tuning_seed"],
                                      score=rec["source_validation_score"], seconds=rec["training_seconds"], rec=rec, stats=stats,
                                      chans=chans, idx=idx, kind="neural"))
                    print(f"{direction} {fam} {fs} lr={lr}: {rec['source_validation_score']:.4f} ({rec['training_seconds']:.0f}s)", flush=True)
        tdf = pd.DataFrame([{k: v for k, v in t.items() if k not in ("est", "rec", "stats", "chans", "idx")} for t in tuned])
        tdf.to_csv(out / "tuning_seed42.csv", index=False)

        def emit(name, fn, t, seed, params, fs):
            for s in EVAL_SPLITS:
                preds[s][name] = fn(select_channels(data[s].x, t["chans"]))
            models.append(dict(model=name, family=t["family"], feature_set=fs, kind=t["kind"], seed=seed, parameters=params,
                               option=t["option"], latency=latency_ms(fn, select_channels(va.x, t["chans"]))))

        selections = {}
        for fam in list(CFG["tabular_families"]) + CFG["neural_families"]:
            rows = [t for t in tuned if t["family"] == fam]
            best_per_set = {}
            for fs in CFG["feature_sets"]:
                cand = [t for t in rows if t["feature_set"] == fs]
                best_per_set[fs] = min(cand, key=lambda t: t["score"])
            for fs, t in best_per_set.items():   # seed-42 tuned model of every feature set
                if t["kind"] == "tabular":
                    est, st, ix = t["est"], t["stats"], t["idx"]
                    params = int(np.size(getattr(est, "coef_", []))) if fam == "Ridge" else None
                    emit(f"{fam}_{fs}_seed42", lambda x, e=est, s=st, i=ix: tabular_predict(e, x, s["floor"], i), t, 42, params, fs)
                else:
                    m = load_neural(t["rec"])
                    emit(f"{fam}_{fs}_seed42", lambda x, m=m: predict(m, x)[SPEED], t, 42, t["rec"]["parameters"], fs)
            chosen = min(best_per_set.values(), key=lambda t: t["score"])
            fs = chosen["feature_set"]
            selections[fam] = dict(feature_set=fs, option=chosen["option"], score=chosen["score"],
                                   set_scores={k: v["score"] for k, v in best_per_set.items()})
            members = [f"{fam}_{fs}_seed42"]
            if fam != "Ridge":    # Ridge is deterministic: one member
                for seed in CFG["training_seeds"][1:]:
                    if chosen["kind"] == "tabular":
                        params = dict(json.loads(chosen["option"]), rounds=CFG["xgboost"]["rounds"],
                                      learning_rate=CFG["xgboost"]["learning_rate"], max_bin=CFG["xgboost"]["max_bin"])
                        est, _ = fit_tabular(fam, params, select_channels(tr.x, chosen["chans"]), tr.speed, chosen["stats"]["floor"],
                                             chosen["idx"], seed, CFG["tree_threads"])
                        emit(f"{fam}_{fs}_seed{seed}", lambda x, e=est, s=chosen["stats"], i=chosen["idx"]: tabular_predict(e, x, s["floor"], i),
                             chosen, seed, None, fs)
                    else:
                        lr = json.loads(chosen["option"])["learning_rate"]
                        rec = fit_neural(f"{fam}_{fs}_lr{lr}_seed{seed}", ckpt_dir, fam, chosen["chans"], (SPEED,), chosen["stats"],
                                         dict(x=select_channels(tr.x, chosen["chans"]), y={SPEED: tr.speed}, flight_id=tr.flight_id),
                                         dict(x=select_channels(va.x, chosen["chans"]), y={SPEED: va.speed}, flight_id=va.flight_id),
                                         CFG, seed, lr, {SPEED: 1.0}, {SPEED: 1.0}, {SPEED: 1.0})
                        m = load_neural(rec)
                        emit(f"{fam}_{fs}_seed{seed}", lambda x, m=m: predict(m, x)[SPEED], chosen, seed, rec["parameters"], fs)
                    members.append(f"{fam}_{fs}_seed{seed}")
            for s in EVAL_SPLITS:
                preds[s][f"{fam}_{fs}_ensemble"] = np.mean([preds[s][m] for m in members], axis=0).astype(np.float32)
            models.append(dict(model=f"{fam}_{fs}_ensemble", family=fam, feature_set=fs, kind="ensemble", seed="+".join(m.split("seed")[-1] for m in members),
                               parameters=None, option=chosen["option"], members=members))
        write_json(out / "source_selection_lock.json", dict(created_utc=utc_now(), selections=selections,
                   rule=CFG["feature_set_selection"], target_information_used=False))
        for s in EVAL_SPLITS:
            w = data[s]
            np.savez_compressed(out / f"predictions_{s}.npz", flight_id=w.flight_id, origin_s=w.origin_s, truth_speed=w.speed,
                                truth_power=w.power, current_speed=w.x[:, -1, sp], **preds[s])
        pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in m.items()} for m in models]).to_csv(out / "models.csv", index=False)
        write_json(out / "fit_completed.json", dict(completed_utc=utc_now(), n_models=len(models)))
        log.close("completed", f"results/EXP52_speed_forecasting/{direction}/", note=f"{len(models)} model variants")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
