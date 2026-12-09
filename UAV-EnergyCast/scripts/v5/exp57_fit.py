"""EXP57 fold fitting (LOUO / LOSO on AMOVFLY), resumable. Usage: exp57_fit.py <fold> [<fold> ...]

Each fold trains on its own source train, selects the learning rate on its own source
validation, and stores predictions for validation, calibration and the held-out test flights.
Structures (J weights, L family/feature set) come from the AMOVFLY_to_M100D source selection.
"""
import json
import sys
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.baselines import moving_average, persistence
from energycast_v5.common import PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json
from energycast_v5.experiment_data import select_channels, windows_for
from energycast_v5.models import tabular_predict
from energycast_v5.motion_data import TaskWindows
from energycast_v5.training import fit_neural, fit_tabular, load_neural, predict, selection_score, source_statistics

CFG_PATH = PROJECT / "configs/v5/EXP57_generalization.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
C53 = json.loads((PROJECT / "configs/v5/EXP53_54_joint_energy_motion.json").read_text(encoding="utf-8"))
OUT = RESULTS / "EXP57_generalization"
CK = PROJECT / "checkpoints/v5/EXP57_generalization"
P, V = "power_w", "hspeed_mps"
FULL = tuple(C53["matched_inputs"])
SPLITS = ("validation", "calibration", "test")
FOLDS = {**{f"LOUO_{u}": PROJECT / f"data/metadata/EXP08_louo_v1/{u}_splits.csv" for u in ("UavG", "UavR", "UavY")},
         **{f"LOSO_{s}": RESULTS / f"EXP08_loso_v1/{s}_flight_splits.csv" for s in ("FAFS", "FAVS", "VAFS", "VAVS", "Random")}}
MAIN = "AMOVFLY_to_M100D"


def fold_data(fold):
    table = pd.read_csv(FOLDS[fold])
    out = {}
    for split in ("train",) + SPLITS:
        flights = table[table.split == split].flight_id.tolist()
        w = windows_for(flights, f"{fold}_{split}")
        if split == "train" and len(w.x) > B52["train_window_cap"]:
            keep = np.sort(np.random.default_rng(B52["window_cap_seed"]).choice(len(w.x), B52["train_window_cap"], replace=False))
            w = TaskWindows(*[getattr(w, k)[keep] for k in TaskWindows.__dataclass_fields__])
        out[split] = w
    return out, table


def structures():
    """Fixed structures from the AMOVFLY_to_M100D source selection (EXP52 Gate B, EXP53 Gates C/D files)."""
    gcd = json.loads((RESULTS / "EXP53_joint_energy_motion/gates_C_D.json").read_text(encoding="utf-8"))["directions"][MAIN]
    fits = pd.read_csv(RESULTS / f"EXP53_joint_energy_motion/{MAIN}/fits.csv")
    J = gcd["joint_selected"]
    jw = json.loads(fits[(fits.job == J) & (fits.role == "member")].weights.iloc[0])
    gb = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"][MAIN]
    lock = json.loads((RESULTS / f"EXP52_speed_forecasting/{MAIN}/source_selection_lock.json").read_text(encoding="utf-8"))["selections"]
    lname = gb["learned_candidate"]
    fam = lname.split("_")[0]
    return dict(J=J, J_weights=jw, L_name=lname, L_family=fam, L_feature_set=lock[fam]["feature_set"],
                L_option=json.loads(lock[fam]["option"]))


def lam(d):
    return ({P: d.get("P", 0), V: d.get("v", 0)}, {P: d.get("E", 0), V: d.get("D", 0)})


def fit_job(fold, name, targets, inputs, weights, sel, data, ck, family="StandardTCN"):
    tr, va = data["train"], data["validation"]
    xtr, xva = select_channels(tr.x, inputs), select_channels(va.x, inputs)
    ytr = {P: tr.power, V: tr.speed}
    stats = source_statistics(xtr, {t: ytr[t] for t in targets}, inputs, B52["horizons_s"], B52["floor_minimum"])
    train = dict(x=xtr, y={t: ytr[t] for t in targets}, flight_id=tr.flight_id)
    val = dict(x=xva, y={t: {P: va.power, V: va.speed}[t] for t in targets}, flight_id=va.flight_id)
    pw, iw = lam(weights)
    tuned = [fit_neural(f"{name}_lr{lr}_seed42", ck, family, inputs, targets, stats, train, val, B52, 42, lr, pw, iw, sel,
                        width=24 if family == "StandardTCN" else None) for lr in B52["learning_rates"]]
    best = min(tuned, key=lambda r: r["source_validation_score"])
    lr = best["options"]["learning_rate"]
    members = [best] + [fit_neural(f"{name}_lr{lr}_seed{s}", ck, family, inputs, targets, stats, train, val, B52, s, lr, pw, iw, sel,
                                   width=24 if family == "StandardTCN" else None) for s in C53["seeds"][1:]]
    preds = {s: {} for s in SPLITS}
    for rec in members:
        m = load_neural(rec)
        for s in SPLITS:
            p = predict(m, select_channels(data[s].x, inputs))
            for t in targets:
                preds[s][f"{t}_seed{rec['options']['seed']}"] = p[t]
    for s in SPLITS:
        for t in targets:
            preds[s][f"{t}_ensemble"] = np.mean([preds[s][f"{t}_seed{r['options']['seed']}"] for r in members], 0).astype(np.float32)
    rows = [dict(fold=fold, job=name, role="tuning", lr=r["options"]["learning_rate"], seed=42, score=r["source_validation_score"],
                 parameters=r["parameters"], training_seconds=r["training_seconds"], checkpoint_sha256=r["checkpoint_sha256"]) for r in tuned]
    rows += [dict(fold=fold, job=name, role="member", lr=lr, seed=r["options"]["seed"], score=r["source_validation_score"],
                  parameters=r["parameters"], training_seconds=r["training_seconds"], checkpoint_sha256=r["checkpoint_sha256"]) for r in members]
    return preds, rows


def fit_L_tabular(fold, st, data):
    fam, fs = st["L_family"], st["L_feature_set"]
    chans = B52["feature_sets"][fs]
    tr, va = data["train"], data["validation"]
    xtr, xva = select_channels(tr.x, chans), select_channels(va.x, chans)
    stats = source_statistics(xtr, {V: tr.speed}, chans, B52["horizons_s"], B52["floor_minimum"])
    idx = chans.index(V)
    cands = []
    for g in B52["tabular_families"][fam]:
        params = dict(g, rounds=B52["xgboost"]["rounds"], learning_rate=B52["xgboost"]["learning_rate"], max_bin=B52["xgboost"]["max_bin"])
        est, _ = fit_tabular(fam, params, xtr, tr.speed, stats["floor"], idx, 42, B52["tree_threads"])
        sc = selection_score({V: tabular_predict(est, xva, stats["floor"], idx)}, {V: va.speed}, va.flight_id, stats["cum_scale"], {V: 1.0}, B52["horizons_s"])
        cands.append((sc, params, est))
    sc, params, est = min(cands, key=lambda c: c[0])
    ests = [est] + ([] if fam == "Ridge" else [fit_tabular(fam, params, xtr, tr.speed, stats["floor"], idx, s, B52["tree_threads"])[0] for s in (43, 44)])
    preds = {s: {} for s in SPLITS}
    for k, e in enumerate(ests):
        for s in SPLITS:
            preds[s][f"{V}_seed{42 + k}"] = tabular_predict(e, select_channels(data[s].x, chans), stats["floor"], idx)
    for s in SPLITS:
        preds[s][f"{V}_ensemble"] = np.mean([v for k, v in preds[s].items() if "_seed" in k], 0).astype(np.float32)
    return preds, [dict(fold=fold, job="L", role="selected", option=json.dumps(params), score=sc)]


def main(fold):
    torch.set_num_threads(CFG["torch_threads"])
    torch.use_deterministic_algorithms(True)
    log = RunLog(f"EXP57-fit-{fold}", Path(__file__))
    out, ck = OUT / "folds" / fold, CK / fold
    out.mkdir(parents=True, exist_ok=True)
    try:
        if not (OUT / "protocol.json").exists():
            write_json(OUT / "protocol.json", dict(created_utc=utc_now(), config=CFG, config_sha256=sha256(CFG_PATH), environment=environment()))
        st = structures()
        data, table = fold_data(fold)
        write_json(out / "fold_info.json", dict(fold=fold, split_file=str(FOLDS[fold].relative_to(PROJECT)), split_file_sha256=sha256(FOLDS[fold]),
                                                structures=st, counts={k: dict(origins=int(len(w.origin_s)), flights=int(len(set(w.flight_id))))
                                                                       for k, w in data.items()}))
        preds = {s: {} for s in SPLITS}
        rows = []
        # statistical baselines: windows chosen on fold validation
        va = data["validation"]
        ma_p = {k: float(pd.Series(np.abs(moving_average(va.x[:, :, 0], k).sum(1) - va.power.sum(1)) / 3600).groupby(va.flight_id).mean().mean())
                for k in (5, 10, 20, 30)}
        ma_v = {k: float(pd.Series(np.abs(moving_average(va.x[:, :, 1], k).sum(1) - va.speed.sum(1))).groupby(va.flight_id).mean().mean())
                for k in B52["statistical"]["SelectedMA"]["windows_s"]}
        wp, wv = min(ma_p, key=ma_p.get), min(ma_v, key=ma_v.get)
        rows.append(dict(fold=fold, job="statistical", role="selected", option=json.dumps(dict(power_ma=wp, speed_ma=wv))))
        for s in SPLITS:
            w = data[s]
            preds[s]["SelectedMA_power|power_w_ensemble"] = moving_average(w.x[:, :, 0], wp)
            preds[s]["Persistence|hspeed_mps_ensemble"] = persistence(w.x[:, :, 1])
            preds[s]["SelectedMA_speed|hspeed_mps_ensemble"] = moving_average(w.x[:, :, 1], wv)
        jobs = [("D_power_only", (P,), FULL, dict(P=1, E=1), {P: 1.0}, "StandardTCN"),
                ("E_speed_only", (V,), FULL, dict(v=1, D=1), {V: 1.0}, "StandardTCN"),
                ("J", (P, V), FULL, st["J_weights"], {P: .5, V: .5}, "StandardTCN")]
        if st["L_family"] in B52["neural_families"]:
            jobs.append(("L", (V,), tuple(B52["feature_sets"][st["L_feature_set"]]), dict(v=1, D=1), {V: 1.0}, st["L_family"]))
        for name, targets, inputs, weights, sel, fam in jobs:
            p, r = fit_job(fold, name, targets, inputs, weights, sel, data, ck, fam)
            for s in SPLITS:
                preds[s].update({f"{name}|{k}": v for k, v in p[s].items()})
            rows += r
            print(fold, name, "done", flush=True)
        if st["L_family"] in B52["tabular_families"]:
            p, r = fit_L_tabular(fold, st, data)
            for s in SPLITS:
                preds[s].update({f"L|{k}": v for k, v in p[s].items()})
            rows += r
        for s in SPLITS:
            w = data[s]
            np.savez_compressed(out / f"predictions_{s}.npz", flight_id=w.flight_id, origin_s=w.origin_s, truth_power=w.power,
                                truth_speed=w.speed, **{k.replace("|", "__"): v for k, v in preds[s].items()})
        pd.DataFrame(rows).to_csv(out / "fits.csv", index=False)
        log.close("completed", f"results/EXP57_generalization/folds/{fold}/", note=f"{len(rows)} records")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    for f in sys.argv[1:]:
        main(f)
