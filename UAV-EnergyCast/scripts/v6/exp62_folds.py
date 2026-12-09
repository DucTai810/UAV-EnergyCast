"""EXP62 protocols B (LOUO) and C (LOSO): refit the fold candidate fixed in the EXP61/62 selection lock on every
AMOVFLY fold, then compare with the V5 EXP57 fold models (Gate V6-E). Resumable.

Usage: exp62_folds.py fit <fold> [<fold> ...]      (folds as in V5 EXP57: LOUO_UavG ... LOSO_Random)
       exp62_folds.py evaluate                       (after all folds; also reads the main-direction target-test rows)

The candidate is not reselected per fold (V5 EXP57 rule). Each fold trains on its own train flights, selects the
learning rate on its own validation flights and uses the fold-train regime statistics. Fold-test flights were scored
in V5 EXP57 (exposed): the comparison is exploratory.
"""
import json
import sys
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.experiment_data import select_channels
from energycast_v5.training import source_statistics
from energycast_v6.common import CHECKPOINTS, CONFIGS, PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json
from energycast_v6.evaluation import flight_mae, horizon_table, paired_bootstrap
from energycast_v6.regimes import feature_stats, regime_labels, standardised
from energycast_v6.training import fit, load, predict, regime_balanced_weights

sys.path.insert(0, str(PROJECT / "scripts/v5"))
import exp57_fit as E57  # noqa: E402  (imported, never modified: fold files and fold windows)
import exp61_62_fit as F  # noqa: E402

C62 = json.loads((CONFIGS / "EXP62_regime_aware.json").read_text(encoding="utf-8"))
PROT = json.loads((CONFIGS / "V6_protocol.json").read_text(encoding="utf-8"))
B52 = F.B52
R62 = RESULTS / "EXP62_regime_aware_forecasting"
OUT = R62 / "folds"
CK = CHECKPOINTS / "EXP62_regime_aware_forecasting" / "folds"
LOCK = RESULTS / "EXP61_adaptive_energy_motion" / "selection_lock_validation.json"
P, V = F.P, F.V
SPLITS = ("validation", "calibration", "test")
THRESH = 1 - PROT["improvement_threshold"]["value"]


def candidate():
    return json.loads(LOCK.read_text(encoding="utf-8"))["fold_candidate"]["candidate"]


def fit_fold(fold):
    torch.set_num_threads(C62["torch_threads"])
    torch.use_deterministic_algorithms(True)
    name = candidate()
    log = RunLog(f"EXP62-folds-fit-{fold}", Path(__file__), note=name)
    try:
        job = F.job_table()[0][name]
        out, ck = OUT / fold, CK / fold
        out.mkdir(parents=True, exist_ok=True)
        data, table = E57.fold_data(fold)
        tr, va = data["train"], data["validation"]
        rstats = feature_stats(tr.x)
        r = {s: standardised(data[s].x, rstats) for s in ("train",) + SPLITS}
        xtr = select_channels(tr.x, F.FULL)
        targets = tuple(job["targets"])
        ytr = {P: tr.power, V: tr.speed}
        stats = source_statistics(xtr, {t: ytr[t] for t in targets}, F.FULL, B52["horizons_s"], B52["floor_minimum"])
        train = dict(x=xtr, y={t: ytr[t] for t in targets}, flight_id=tr.flight_id, r=r["train"] if job["regime"] else None)
        val = dict(x=select_channels(va.x, F.FULL), y={t: {P: va.power, V: va.speed}[t] for t in targets}, flight_id=va.flight_id,
                   r=r["validation"] if job["regime"] else None)
        sw = regime_balanced_weights(regime_labels(tr.x), .5) if job["balanced"] else None
        opts = F.options_of(job)
        write_json(out / "fold_info.json", dict(created_utc=utc_now(), fold=fold, candidate=name, lock_sha256=sha256(LOCK),
                                                split_file=str(E57.FOLDS[fold].relative_to(PROJECT)), split_file_sha256=sha256(E57.FOLDS[fold]),
                                                options=opts, regime_feature_stats=rstats, environment=environment(),
                                                counts={k: dict(origins=int(len(w.origin_s)), flights=int(len(set(w.flight_id))))
                                                        for k, w in data.items()}))
        tuned = [fit(f"{name}_lr{lr}_seed42", ck, opts, stats, train, val, B52, 42, lr, job["pw"], job["iw"], job["sel"], sample_weights=sw)
                 for lr in B52["learning_rates"]]
        best = min(tuned, key=lambda x: x["source_validation_score"])
        lr = best["options"]["learning_rate"]
        members = [best] + [fit(f"{name}_lr{lr}_seed{s}", ck, opts, stats, train, val, B52, s, lr, job["pw"], job["iw"], job["sel"],
                                sample_weights=sw) for s in (43, 44)]
        preds = {s: {} for s in SPLITS}
        for rec in members:
            m = load(rec)
            for s in SPLITS:
                p = predict(m, select_channels(data[s].x, F.FULL), r[s] if job["regime"] else None)
                for t in targets:
                    preds[s][f"{t}_seed{rec['options']['seed']}"] = p[t]
        for s in SPLITS:
            for t in targets:
                preds[s][f"{t}_ensemble"] = np.mean([preds[s][f"{t}_seed{x['options']['seed']}"] for x in members], 0).astype(np.float32)
            np.savez_compressed(out / f"pred_{name}_{s}.npz", flight_id=data[s].flight_id, origin_s=data[s].origin_s, **preds[s])
        rows = [dict(fold=fold, job=name, role=role, tag=x["tag"], lr=x["options"]["learning_rate"], seed=x["options"]["seed"],
                     score=x["source_validation_score"], parameters=x["parameters"], selected_update=x["selected_update"],
                     training_seconds=x["training_seconds"], checkpoint_sha256=x["checkpoint_sha256"])
                for role, xs in (("tuning", tuned), ("member", members)) for x in xs]
        pd.DataFrame(rows).to_csv(out / "fits.csv", index=False)
        print(fold, name, "done", flush=True)
        log.close("completed", f"results/EXP62_regime_aware_forecasting/folds/{fold}/")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


def evaluate():
    name = candidate()
    log = RunLog("EXP62-folds-evaluate", Path(__file__), note=name)
    try:
        bs = C62["bootstrap"]
        rows, hz = [], []
        for k, fold in enumerate(E57.FOLDS):
            v5 = np.load(RESULTS / "EXP57_generalization/folds" / fold / "predictions_test.npz")
            with np.load(OUT / fold / f"pred_{name}_test.npz") as z:
                assert (z["flight_id"] == v5["flight_id"]).all() and (z["origin_s"] == v5["origin_s"]).all(), "fold windows differ from V5 EXP57"
                mine = {key: z[key] for key in z.files}
            fl = v5["flight_id"]
            refs = {"E_speed_only": v5["E_speed_only__hspeed_mps_ensemble"], "SelectedMA_speed": v5["SelectedMA_speed__hspeed_mps_ensemble"],
                    "Persistence": v5["Persistence__hspeed_mps_ensemble"]}
            if "J__hspeed_mps_ensemble" in v5.files:
                refs["V5_J"] = v5["J__hspeed_mps_ensemble"]
            a = flight_mae(mine[f"{V}_ensemble"], v5["truth_speed"], fl, V)
            for j, (ref, arr) in enumerate(refs.items()):
                b = flight_mae(arr, v5["truth_speed"], fl, V)
                r = paired_bootstrap(a, b, bs["replicates"], bs["seed"] + 100 + 10 * k + j)
                rows.append(dict(fold=fold, protocol=fold.split("_")[0], model=name, reference=ref, target=V, metric="distance_mae_m_60s",
                                 model_mean=float(a.mean()), ratio=float(a.mean() / b.mean()), lower=bool(a.mean() < b.mean()),
                                 higher_ci_excludes_zero=bool(r["ci95_low"] > 0), meaningful_improvement=bool(a.mean() / b.mean() <= THRESH and r["ci95_high"] < 0), **r))
            if f"{P}_ensemble" in mine:
                a = flight_mae(mine[f"{P}_ensemble"], v5["truth_power"], fl, P)
                for j, ref in enumerate(("D_power_only", "SelectedMA_power")):
                    b = flight_mae(v5[f"{ref}__power_w_ensemble"], v5["truth_power"], fl, P)
                    r = paired_bootstrap(a, b, bs["replicates"], bs["seed"] + 500 + 10 * k + j)
                    rows.append(dict(fold=fold, protocol=fold.split("_")[0], model=name, reference=ref, target=P, metric="energy_mae_wh_60s",
                                     model_mean=float(a.mean()), ratio=float(a.mean() / b.mean()), lower=bool(a.mean() < b.mean()),
                                     higher_ci_excludes_zero=bool(r["ci95_low"] > 0), meaningful_improvement=bool(a.mean() / b.mean() <= THRESH and r["ci95_high"] < 0), **r))
            for key in mine:
                if key.endswith("_ensemble"):
                    t = P if key.startswith(P) else V
                    hz.append(horizon_table(mine[key], v5["truth_power"] if t == P else v5["truth_speed"], fl, t).assign(fold=fold, model=name, target=t))
            for ref in ("E_speed_only", "D_power_only"):
                t = V if ref.startswith("E") else P
                hz.append(horizon_table(v5[f"{ref}__{t}_ensemble"], v5["truth_power"] if t == P else v5["truth_speed"], fl, t).assign(fold=fold, model=f"V5_{ref}", target=t))
        res = pd.DataFrame(rows)
        res.to_csv(OUT / "fold_comparisons.csv", index=False)
        pd.concat(hz, ignore_index=True).to_csv(OUT / "fold_metrics_all_horizons.csv", index=False)
        e = res[(res.reference == "E_speed_only") & (res.target == V)]
        louo, loso = e[e.protocol == "LOUO"], e[e.protocol == "LOSO"]
        E1 = bool(louo.lower.sum() >= 2 and not louo.higher_ci_excludes_zero.any())
        E2 = bool(loso.lower.sum() >= 3 and not loso.higher_ci_excludes_zero.any())
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        e3 = {}
        for d in ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY"):
            # the fold candidate's structure in each direction (not the per-direction selection)
            pf = pd.read_csv((RESULTS / ("EXP62_regime_aware_forecasting" if name.startswith("R") else "EXP61_adaptive_energy_motion")) / "paired_flight_bootstrap.csv")
            label = {"ACEM_G": "ACEM_vs_independent_speed", "R1_regime_conditioned": "R1_vs_speed_only", "R2_regime_balanced": "R2_vs_speed_only",
                     "ACEM_noR": "ACEM_noR_vs_independent_speed", "Fixed_fusion": "Fixed_vs_independent_speed",
                     "Partial_sharing": "Partial_vs_independent_speed"}[name]
            row = pf[(pf.direction == d) & (pf.split == "target_test") & (pf.comparison == label)].iloc[0]
            e3[d] = dict(ratio=float(row.ratio), difference=float(row.difference), ci95_low=float(row.ci95_low), ci95_high=float(row.ci95_high),
                         meaningful=bool(row.meaningful_improvement))
        E3 = all(x["meaningful"] for x in e3.values())
        anyE3 = any(x["meaningful"] for x in e3.values())
        gate = dict(created_utc=utc_now(), candidate=name, lock_sha256=sha256(LOCK),
                    E1_LOUO=dict(pass_=E1, lower_folds=int(louo.lower.sum()), folds=int(len(louo)), higher_with_ci=louo[louo.higher_ci_excludes_zero].fold.tolist()),
                    E2_LOSO=dict(pass_=E2, lower_folds=int(loso.lower.sum()), folds=int(len(loso)), higher_with_ci=loso[loso.higher_ci_excludes_zero].fold.tolist()),
                    E3_cross_dataset=dict(pass_=E3, directions=e3),
                    V6_E="PASS" if (E1 and E2 and E3) else "PARTIAL" if (E1 or E2 or anyE3) else "FAIL",
                    label="exposed cohorts (fold-test flights scored in V5 EXP57; main target tests scored in V3-V5); scope limited to "
                          "AMOVFLY UAVs and scenarios and the two datasets; never independent confirmation",
                    selected_per_direction={d: x["selected_V6_forecaster"] for d, x in lock["directions"].items()})
        write_json(R62 / "gate_E.json", gate)
        print(json.dumps({k: gate[k] for k in ("candidate", "V6_E")}), gate["E1_LOUO"], gate["E2_LOSO"], flush=True)
        log.close("completed", "results/EXP62_regime_aware_forecasting/folds/fold_comparisons.csv; gate_E.json")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        for f in sys.argv[2:]:
            fit_fold(f)
    else:
        evaluate()
