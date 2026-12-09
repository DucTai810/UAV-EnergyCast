"""EXP71 temporal context (configs/final/EXP71_temporal_context.json): fit the 5-level anchored model with history
length L for one direction and target(s). Resumable.

Usage: exp71_fit.py <direction> <L> [P] [V]
Learning rate: the EXP70 RES_local rate of the same direction and target (E_speed_only's where RES_local was not refitted).
Anchor and scale come from the last 30 s for every L; loss scales and floors from the 30-s source-train set.
"""
import json
import sys
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_final.common import CHECKPOINTS, CONFIGS, PROJECT, RESULTS, RunLog, freeze, result_dir, sha256
from energycast_final.data import direction_data_lookback
from energycast_final.models import anchor_features
from energycast_final.training import fit, load, predict
from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.training import source_statistics

CFG = json.loads((CONFIGS / "EXP71_temporal_context.json").read_text(encoding="utf-8"))
C70 = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
P, V = "power_w", "hspeed_mps"
FULL = tuple(C70["inputs"])
SPLITS = ("validation", "calibration", "source_test", "target_test")
SHORT = {"P": P, "V": V}
DIL = [1, 2, 4, 8, 16]


def exp70_lr(direction, target):
    short = "P" if target == P else "V"
    f = RESULTS / "EXP70_residual_forecasting" / direction / f"fits_RES_local_{short}.csv"
    if f.exists():
        t = pd.read_csv(f)
        return float(t[t.role == "member"].lr.iloc[0]), f.relative_to(PROJECT).as_posix()
    assert target == V and C70["anchors_source_selected"][V][direction] == 30
    t = pd.read_csv(RESULTS / "EXP53_joint_energy_motion" / direction / "fits.csv")
    return float(t[(t.job == "E_speed_only") & (t.role == "member")].lr.iloc[0]), "results/EXP53_joint_energy_motion/<direction>/fits.csv (E_speed_only)"


def inputs(w, L):
    x = select_channels(w.x, FULL)
    return np.ascontiguousarray(x[:, -L:]) if L < x.shape[1] else x


def main(direction, L, short_targets):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    log = RunLog(f"EXP71-fit-{direction}-L{L}-{'+'.join(short_targets)}", Path(__file__))
    try:
        assert L in CFG["history_lengths_s"]
        base30 = direction_data(direction, B52["train_window_cap"], B52["window_cap_seed"])
        data = base30 if L <= 30 else direction_data_lookback(direction, L, B52["train_window_cap"], B52["window_cap_seed"])
        xtr30 = select_channels(base30["train"].x, FULL)
        anchors = {t: C70["anchors_source_selected"][t][direction] for t in (P, V)}
        out = result_dir("EXP71") / direction
        out.mkdir(parents=True, exist_ok=True)
        ck = CHECKPOINTS / "EXP71_temporal_context" / direction
        for st in short_targets:
            t = SHORT[st]
            stats = source_statistics(xtr30, {t: base30["train"].power if t == P else base30["train"].speed}, FULL,
                                      B52["horizons_s"], B52["floor_minimum"])
            floor = stats["floor"]
            aux = {s: anchor_features(select_channels(data[s].x, FULL)[:, -30:], FULL, (t,), anchors, floor) for s in ("train",) + SPLITS}
            lr, lr_source = exp70_lr(direction, t)
            freeze(out / f"protocol_L{L}_{st}.json", dict(config_sha256=sha256(CONFIGS / "EXP71_temporal_context.json"), lookback=L,
                                                          target=t, learning_rate=lr, learning_rate_source=lr_source, anchors=anchors,
                                                          dilations=DIL, train_windows=int(len(data["train"].x)),
                                                          train_flights=int(pd.unique(data["train"].flight_id).size)))
            opts = dict(kind="Anchored", channels=list(FULL), targets=[t], width=24, scale_mode="local", lookback=L, dilations=DIL)
            ytr = data["train"].power if t == P else data["train"].speed
            train = dict(x=inputs(data["train"], L), y={t: ytr}, flight_id=data["train"].flight_id, r=aux["train"])
            va = data["validation"]
            val = dict(x=inputs(va, L), y={t: va.power if t == P else va.speed}, flight_id=va.flight_id, r=aux["validation"])
            members = []
            for seed in (42, 43, 44):
                rec = fit(f"T{L}_{st}_lr{lr}_seed{seed}", ck, opts, stats, train, val, B52, seed, lr, {t: 1}, {t: 1}, {t: 1.0})
                members.append(rec)
                print(f"{direction} L{L} {st} seed{seed}: {rec['source_validation_score']:.4f} ({rec['training_seconds']:.0f}s)", flush=True)
            preds = {s: {} for s in SPLITS}
            for rec in members:
                model = load(rec)
                for s in SPLITS:
                    preds[s][f"{t}_seed{rec['options']['seed']}"] = predict(model, inputs(data[s], L), aux[s])[t]
            for s in SPLITS:
                preds[s][f"{t}_ensemble"] = np.mean([preds[s][f"{t}_seed{k}"] for k in (42, 43, 44)], 0).astype(np.float32)
                np.savez_compressed(out / f"pred_T{L}_{st}_{s}.npz", flight_id=data[s].flight_id, origin_s=data[s].origin_s,
                                    truth=(data[s].power if t == P else data[s].speed), **preds[s])
            pd.DataFrame([dict(L=L, target=t, tag=r["tag"], seed=r["options"]["seed"], lr=lr, score=r["source_validation_score"],
                               parameters=r["parameters"], selected_update=r["selected_update"], completed_updates=r["completed_updates"],
                               stop_reason=r["stop_reason"], training_seconds=r["training_seconds"], training_windows=r["training_windows"],
                               checkpoint_sha256=r["checkpoint_sha256"]) for r in members]).to_csv(out / f"fits_T{L}_{st}.csv", index=False)
        log.close("completed", f"results/EXP71_temporal_context/{direction}/", note=f"L{L} {short_targets}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:] or ["P", "V"])
