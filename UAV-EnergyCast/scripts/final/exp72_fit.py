"""EXP72 multi-domain training (configs/final/EXP72_multi_domain.json). Resumable.

Usage: exp72_fit.py <configuration> <P|V> [...]     configuration in POOL_RES_local, POOL_DIRECT_global, POOL_RES_local_balanced
       exp72_fit.py anchors                         (writes the pooled-validation anchor selection lock only)
"""
import json
import sys
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_final.common import CHECKPOINTS, CONFIGS, PROJECT, RunLog, freeze, result_dir, sha256, utc_now
from energycast_final.data import pooled_data
from energycast_final.evaluation import cumulative
from energycast_final.models import anchor_features
from energycast_final.training import fit, load, predict
from energycast_v5.experiment_data import select_channels
from energycast_v5.training import source_statistics

CFG = json.loads((CONFIGS / "EXP72_multi_domain.json").read_text(encoding="utf-8"))
C70 = json.loads((CONFIGS / "EXP70_residual_forecasting.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
P, V = "power_w", "hspeed_mps"
FULL = tuple(C70["inputs"])
SHORT = {"P": P, "V": V}
OUT = result_dir("EXP72")
CK = CHECKPOINTS / "EXP72_multi_domain"
CONFIGURATIONS = {"POOL_RES_local": ("local", False), "POOL_DIRECT_global": ("global", False), "POOL_RES_local_balanced": ("local", True)}


def truth(w, t):
    return w.power if t == P else w.speed


def anchor_selection(data, stats):
    """Pooled-validation choice of one MA window per target among {5, 10, 20, 30} (A3 rule for power, EXP52 rule for speed)."""
    va = data["validation"]
    rows, chosen = [], {}
    for t, idx in ((P, 0), (V, 1)):
        y = truth(va, t)
        scores = {}
        for k in (5, 10, 20, 30):
            pred = np.repeat(va.x[:, -k:, idx].mean(1)[:, None], 60, 1)
            err = np.abs(cumulative(pred, t) - cumulative(y, t))
            if t == P:
                hidx = np.asarray(B52["horizons_s"]) - 1
                std = err[:, hidx] / np.asarray(stats[t]["cum_scale"][t])
                score = float(pd.DataFrame(std).groupby(va.flight_id).mean().mean(axis=0).mean())
            else:
                score = float(pd.Series(err[:, 59]).groupby(va.flight_id).mean().mean())
            scores[k] = score
            rows.append(dict(target=t, window_s=k, score=score))
        chosen[t] = min(scores, key=lambda k: (scores[k], f"MA{k}"))
    return chosen, rows


def main(args):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    log = RunLog("EXP72-fit-" + "-".join(args), Path(__file__))
    try:
        data = pooled_data(B52["train_window_cap"], B52["window_cap_seed"])
        tr = data["train"]
        xtr = select_channels(tr.x, FULL)
        stats = {t: source_statistics(xtr, {t: truth(tr, t)}, FULL, B52["horizons_s"], B52["floor_minimum"]) for t in (P, V)}
        chosen, rows = anchor_selection(data, stats)
        lock = freeze(OUT / "anchor_selection_lock.json", dict(config_sha256=sha256(CONFIGS / "EXP72_multi_domain.json"),
                                                               rule=CFG["normalisation_and_anchors"], scores=rows,
                                                               selected_windows_s={t: int(k) for t, k in chosen.items()},
                                                               train_windows={d: int((data["domain_train"] == d).sum()) for d in ("AMOVFLY", "M100D")},
                                                               validation_flights={d: int(pd.unique(data["validation"].flight_id[data["domain_validation"] == d]).size)
                                                                                   for d in ("AMOVFLY", "M100D")}))
        print("anchors", chosen, lock, flush=True)
        if args == ["anchors"]:
            log.close("completed", "results/EXP72_multi_domain/anchor_selection_lock.json")
            return
        name, targets = args[0], args[1:]
        mode, balanced = CONFIGURATIONS[name]
        floor = stats[P]["floor"]
        held = data["held_out"]
        for st in targets:
            t = SHORT[st]
            aux_tr = anchor_features(xtr, FULL, (t,), chosen, floor)
            aux_va = anchor_features(select_channels(data["validation"].x, FULL), FULL, (t,), chosen, floor)
            opts = dict(kind="Anchored", channels=list(FULL), targets=[t], width=24, scale_mode=mode)
            ytr = truth(tr, t)
            if mode == "global":
                opts["global_stats"] = dict(channel_mean=[float(v) for v in stats[t]["channel_mean"]], channel_std=[float(v) for v in stats[t]["channel_std"]],
                                            target_mean={t: float(ytr.mean())}, target_std={t: float(ytr.std())})
            sw = None
            if balanced:
                dom = data["domain_train"]
                sw = np.where(dom == "AMOVFLY", .5 / (dom == "AMOVFLY").sum(), .5 / (dom == "M100D").sum())
            train = dict(x=xtr, y={t: ytr}, flight_id=tr.flight_id, r=aux_tr)
            val = dict(x=select_channels(data["validation"].x, FULL), y={t: truth(data["validation"], t)},
                       flight_id=data["validation"].flight_id, r=aux_va)
            tuned = [fit(f"{name}_{st}_lr{lr}_seed42", CK, opts, stats[t], train, val, B52, 42, lr, {t: 1}, {t: 1}, {t: 1.0}, sample_weights=sw)
                     for lr in B52["learning_rates"]]
            best = min(tuned, key=lambda r: r["source_validation_score"])
            lr = best["options"]["learning_rate"]
            members = [best] + [fit(f"{name}_{st}_lr{lr}_seed{s}", CK, opts, stats[t], train, val, B52, s, lr, {t: 1}, {t: 1}, {t: 1.0},
                                    sample_weights=sw) for s in (43, 44)]
            for r in tuned + members[1:]:
                print(f"{r['tag']}: {r['source_validation_score']:.4f} ({r['training_seconds']:.0f}s)", flush=True)
            for ds, sets in held.items():
                for s, w in sets.items():
                    x = select_channels(w.x, FULL)
                    aux = anchor_features(x, FULL, (t,), chosen, floor)
                    pr = {f"{t}_seed{r['options']['seed']}": predict(load(r), x, aux)[t] for r in members}
                    pr[f"{t}_ensemble"] = np.mean(list(pr.values()), 0).astype(np.float32)
                    np.savez_compressed(OUT / f"pred_{name}_{st}_{ds}_{s}.npz", flight_id=w.flight_id, origin_s=w.origin_s, **pr)
            pd.DataFrame([dict(job=name, target=t, role=role, tag=r["tag"], lr=r["options"]["learning_rate"], seed=r["options"]["seed"],
                               score=r["source_validation_score"], parameters=r["parameters"], selected_update=r["selected_update"],
                               completed_updates=r["completed_updates"], stop_reason=r["stop_reason"], training_seconds=r["training_seconds"],
                               checkpoint_sha256=r["checkpoint_sha256"]) for role, g in (("tuning", tuned), ("member", members)) for r in g]
                         ).to_csv(OUT / f"fits_{name}_{st}.csv", index=False)
        log.close("completed", "results/EXP72_multi_domain/", note=" ".join(args))
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
