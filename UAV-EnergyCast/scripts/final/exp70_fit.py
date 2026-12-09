"""EXP70 residual forecasting study: fit the frozen candidates of configs/final/EXP70_residual_forecasting.json for one
direction. Resumable (each fit is keyed by its tag; an existing fit with different options stops the run).

Usage: exp70_fit.py <direction> <job> [job ...]
Jobs: RES_local_P RES_local_V RES_fixed_P RES_fixed_V DIRECT_global_P DIRECT_global_V RES_local_pw_P RES_local_pw_V
      REPRO_E (AMOVFLY_to_M100D only: one seed-42 fit that must reproduce EXP53 E_speed_only) RIDGE

Source train fits, source validation selects the learning rate. Predictions of every split are stored, but no
metric of calibration, source-test or target-test data is computed here (scripts/final/exp70_evaluate.py writes the
source-selection lock before it scores anything else).
"""
import json
import sys
import time
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_final.common import CHECKPOINTS, CONFIGS, PROJECT, RESULTS, RunLog, environment, freeze, result_dir, sha256, utc_now, write_json
from energycast_final.models import anchor_features
from energycast_final.training import fit, load, predict, selection_score
from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.frozen_v4 import selected_ma_window
from energycast_v5.models import window_normalise
from energycast_v5.training import source_statistics

CFG = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
E53 = RESULTS / "EXP53_joint_energy_motion"
P, V = "power_w", "hspeed_mps"
FULL = tuple(CFG["inputs"])
SPLITS = ("validation", "calibration", "source_test", "target_test")
NEURAL = {
    "RES_local_P": (P, "local", 1), "RES_local_V": (V, "local", 1),
    "RES_fixed_P": (P, "fixed", 1), "RES_fixed_V": (V, "fixed", 1),
    "DIRECT_global_P": (P, "global", 1), "DIRECT_global_V": (V, "global", 1),
    "RES_local_pw_P": (P, "local", 0), "RES_local_pw_V": (V, "local", 0),
}
SHORT = {P: "P", V: "V"}


def ma_windows(direction):
    speed = json.loads((RESULTS / "EXP52_speed_forecasting" / direction / "statistical_selection.json").read_text(encoding="utf-8"))
    w = {P: selected_ma_window(direction), V: int(speed["selected_ma_window_s"])}
    expected = {t: CFG["anchors_source_selected"][t][direction] for t in (P, V)}
    assert w == expected, (w, expected)   # the frozen config must agree with the historical locks
    return w


def target_arrays(w):
    return {P: w.power, V: w.speed}


def options(target, mode, stats, ytr, anchor_tr):
    opts = dict(kind="Anchored", channels=list(FULL), targets=[target], width=24, scale_mode=mode)
    if mode == "fixed":
        opts["fixed_scale"] = {target: float(np.std(ytr - anchor_tr[:, None]))}
    if mode == "global":
        opts["global_stats"] = dict(channel_mean=[float(v) for v in stats["channel_mean"]],
                                    channel_std=[float(v) for v in stats["channel_std"]],
                                    target_mean={target: float(ytr.mean())}, target_std={target: float(ytr.std())})
    return opts


def store(out, name, data, preds):
    for s in SPLITS:
        np.savez_compressed(out / f"pred_{name}_{s}.npz", flight_id=data[s].flight_id, origin_s=data[s].origin_s, **preds[s])


def neural_job(name, direction, data, stats_all, aux, out, ck):
    target, mode, iw = NEURAL[name]
    tr = data["train"]
    ytr = target_arrays(tr)[target]
    stats = stats_all[target]
    opts = options(target, mode, stats, ytr, aux["train"][:, 0])
    train = dict(x=select_channels(tr.x, FULL), y={target: ytr}, flight_id=tr.flight_id, r=aux["train"])
    va = data["validation"]
    val = dict(x=select_channels(va.x, FULL), y={target: target_arrays(va)[target]}, flight_id=va.flight_id, r=aux["validation"])
    pw, iwd, sel = {target: 1}, {target: iw}, {target: 1.0}
    tuned = []
    for lr in B52["learning_rates"]:
        rec = fit(f"{name}_lr{lr}_seed42", ck, opts, stats, train, val, B52, 42, lr, pw, iwd, sel)
        tuned.append(rec)
        print(f"{direction} {rec['tag']}: {rec['source_validation_score']:.4f} ({rec['training_seconds']:.0f}s)", flush=True)
    best = min(tuned, key=lambda r: r["source_validation_score"])
    lr = best["options"]["learning_rate"]
    members = [best] + [fit(f"{name}_lr{lr}_seed{s}", ck, opts, stats, train, val, B52, s, lr, pw, iwd, sel) for s in (43, 44)]
    preds = {s: {} for s in SPLITS}
    for rec in members:
        model = load(rec)
        for s in SPLITS:
            preds[s][f"{target}_seed{rec['options']['seed']}"] = predict(model, select_channels(data[s].x, FULL), aux[s])[target]
    for s in SPLITS:
        preds[s][f"{target}_ensemble"] = np.mean([preds[s][f"{target}_seed{m['options']['seed']}"] for m in members], 0).astype(np.float32)
        preds[s][f"{target}_anchor"] = np.repeat(aux[s][:, :1], 60, axis=1).astype(np.float32)
    store(out, name, data, preds)
    rows = [dict(job=name, role=role, tag=r["tag"], lr=r["options"]["learning_rate"], seed=r["options"]["seed"],
                 score=r["source_validation_score"], parameters=r["parameters"], selected_update=r["selected_update"],
                 completed_updates=r["completed_updates"], stop_reason=r["stop_reason"], training_seconds=r["training_seconds"],
                 checkpoint_sha256=r["checkpoint_sha256"]) for role, group in (("tuning", tuned), ("member", members)) for r in group]
    pd.DataFrame(rows).to_csv(out / f"fits_{name}.csv", index=False)


def repro_job(direction, data, stats_all, aux, out, ck):
    """One seed-42 RES_local speed fit at E's selected rate; compare with the EXP53 E_speed_only seed-42 checkpoint."""
    assert direction == "AMOVFLY_to_M100D" and CFG["anchors_source_selected"][V][direction] == 30
    old = json.loads((PROJECT / "checkpoints/v5/EXP53_joint_energy_motion" / direction / "E_speed_only_w0_lr0.001_seed42.json").read_text(encoding="utf-8"))
    tr, va = data["train"], data["validation"]
    stats = stats_all[V]
    opts = options(V, "local", stats, tr.speed, aux["train"][:, 0])
    train = dict(x=select_channels(tr.x, FULL), y={V: tr.speed}, flight_id=tr.flight_id, r=aux["train"])
    val = dict(x=select_channels(va.x, FULL), y={V: va.speed}, flight_id=va.flight_id, r=aux["validation"])
    rec = fit("REPRO_E_lr0.001_seed42", ck, opts, stats, train, val, B52, 42, 0.001, {V: 1}, {V: 1}, {V: 1.0})
    new_sd = torch.load(PROJECT / rec["checkpoint"], weights_only=False)["state_dict"]
    old_sd = torch.load(PROJECT / old["checkpoint"], weights_only=False)["state_dict"]
    same_keys = list(new_sd) == list(old_sd)
    max_diff = max(float((new_sd[k].float() - old_sd[k].float()).abs().max()) for k in old_sd) if same_keys else None
    write_json(out / "repro_E_check.json", dict(created_utc=utc_now(), new=rec, historical=dict(tag=old["tag"], checkpoint=old["checkpoint"],
               checkpoint_sha256=old["checkpoint_sha256"], score=old["source_validation_score"], selected_update=old["selected_update"]),
               same_parameter_names=same_keys, max_abs_weight_difference=max_diff,
               same_selected_update=rec["selected_update"] == old["selected_update"],
               score_difference=rec["source_validation_score"] - old["source_validation_score"]))
    print(f"REPRO_E: max |w diff| = {max_diff}, scores {rec['source_validation_score']:.6f} vs {old['source_validation_score']:.6f}", flush=True)


def ridge_job(direction, data, stats_all, aux_all, out):
    from sklearn.linear_model import Ridge
    feats = {s: window_normalise(select_channels(data[s].x, FULL), stats_all[P]["floor"])[0] for s in ("train",) + SPLITS}
    rows, preds = [], {s: {} for s in SPLITS}
    for target in (P, V):
        aux = aux_all[target]
        ytr = target_arrays(data["train"])[target]
        b, sc = aux["train"][:, :1], aux["train"][:, 1:2]
        z = (ytr - b) / sc
        va = data["validation"]
        scored = []
        for alpha in (10.0, 1000.0):
            t0 = time.perf_counter()
            est = Ridge(alpha=alpha).fit(feats["train"], z)
            pv = np.maximum(0., aux["validation"][:, :1] + aux["validation"][:, 1:2] * est.predict(feats["validation"])).astype(np.float32)
            score = selection_score({target: pv}, {target: target_arrays(va)[target]}, va.flight_id, stats_all[target]["cum_scale"],
                                    {target: 1.0}, B52["horizons_s"])
            scored.append((score, alpha, est, time.perf_counter() - t0))
            rows.append(dict(job="RIDGE_residual", target=target, alpha=alpha, score=score, fit_seconds=scored[-1][3]))
        score, alpha, est, _ = min(scored, key=lambda r: r[0])
        rows.append(dict(job="RIDGE_residual", target=target, alpha=alpha, score=score, fit_seconds=None, selected=True))
        for s in SPLITS:
            preds[s][f"{target}_ensemble"] = np.maximum(0., aux[s][:, :1] + aux[s][:, 1:2] * est.predict(feats[s])).astype(np.float32)
    store(out, "RIDGE_residual", data, preds)
    pd.DataFrame(rows).to_csv(out / "fits_RIDGE_residual.csv", index=False)


def main(direction, jobs):
    torch.set_num_threads(CFG["torch"]["threads_per_process"])
    torch.use_deterministic_algorithms(True)
    log = RunLog(f"EXP70-fit-{direction}-{'+'.join(jobs)}", Path(__file__))
    try:
        data = direction_data(direction, B52["train_window_cap"], B52["window_cap_seed"])
        t53 = np.load(E53 / direction / "truth.npz")
        for s in SPLITS:
            assert (data[s].flight_id == t53[f"{s}_flight_id"]).all() and (data[s].origin_s == t53[f"{s}_origin_s"]).all(), \
                "EXP70 windows differ from the EXP53 origins"
        windows = ma_windows(direction)
        tr = data["train"]
        xtr = select_channels(tr.x, FULL)
        stats_all = {t: source_statistics(xtr, {t: target_arrays(tr)[t]}, FULL, B52["horizons_s"], B52["floor_minimum"]) for t in (P, V)}
        assert stats_all[P]["floor"] == stats_all[V]["floor"]
        floor = stats_all[P]["floor"]
        aux_all = {t: {s: anchor_features(select_channels(data[s].x, FULL), FULL, (t,), windows, floor) for s in ("train",) + SPLITS}
                   for t in (P, V)}
        out = result_dir("EXP70") / direction
        out.mkdir(parents=True, exist_ok=True)
        ck = CHECKPOINTS / "EXP70_residual_forecasting" / direction
        cfg_path = CONFIGS / "EXP70_residual_forecasting.json"
        freeze(out / "protocol.json", dict(config_sha256=sha256(cfg_path), anchors=windows, floor=floor,
                                           fixed_scales={t: float(np.std(target_arrays(tr)[t] - aux_all[t]["train"][:, :1]))
                                                         for t in (P, V)}))
        write_json(out / f"environment_{'+'.join(jobs)}.json", dict(created_utc=utc_now(), environment=environment()))
        for job in jobs:
            if job in NEURAL:
                if job == "RES_local_V" and windows[V] == 30:
                    print(f"{direction} {job}: anchor MA30 = E_speed_only; not refitted (see REPRO_E)", flush=True)
                    continue
                neural_job(job, direction, data, stats_all, aux_all[NEURAL[job][0]], out, ck)
            elif job == "REPRO_E":
                repro_job(direction, data, stats_all, aux_all[V], out, ck)
            elif job == "RIDGE":
                ridge_job(direction, data, stats_all, aux_all, out)
            else:
                raise ValueError(job)
        log.close("completed", f"results/EXP70_residual_forecasting/{direction}/", note="+".join(jobs))
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
