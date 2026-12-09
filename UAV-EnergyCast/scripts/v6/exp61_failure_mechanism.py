"""EXP61 step 1: why did the fully shared V5 CEM-Net not improve distance? (Master Prompt V6 section 7)

Uses stored V5 artifacts only (EXP53/EXP54 predictions, fit records, training logs, checkpoints); no model is
trained here. Source validation chose every V5 model and is the primary cohort; source calibration is a second
source cohort never used for V5 model choice. Exposed test cohorts are not read.

Writes results/EXP61_adaptive_energy_motion/failure_mechanism/.
"""
import json
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.training import load_neural, source_statistics
from energycast_v6.common import CHECKPOINTS, PROJECT, RESULTS, RunLog, environment, git_state, utc_now, write_json
from energycast_v6.evaluation import (HORIZONS, endpoint_mae_mean, flight_mae, macro_mae, origin_errors,
                                      paired_bootstrap)
from energycast_v6.regimes import REGIMES, regime_labels

OUT = RESULTS / "EXP61_adaptive_energy_motion" / "failure_mechanism"
E53 = RESULTS / "EXP53_joint_energy_motion"
CK53 = PROJECT / "checkpoints/v5/EXP53_joint_energy_motion"
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
C53 = json.loads((PROJECT / "configs/v5/EXP53_54_joint_energy_motion.json").read_text(encoding="utf-8"))
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "calibration")
P, V = "power_w", "hspeed_mps"
FULL = tuple(C53["matched_inputs"])
JOBS = ("D_power_only", "E_speed_only", "F_joint_pointwise", "G_joint_integrated", "H_power_member", "H_speed_member",
        "G_no_energy_loss", "G_no_distance_loss", "G_capacity_matched", "E_without_power_input", "D_without_motion_input")
JOINT = ("F_joint_pointwise", "G_joint_integrated", "G_no_energy_loss", "G_no_distance_loss", "G_capacity_matched")
SEED = 6101


def load(direction, split):
    t = np.load(E53 / direction / "truth.npz")
    truth = dict(flight=t[f"{split}_flight_id"], origin=t[f"{split}_origin_s"], power=t[f"{split}_power"], speed=t[f"{split}_speed"])
    preds = {}
    for job in JOBS:
        with np.load(E53 / direction / f"pred_{job}_{split}.npz") as z:
            preds[job] = {k: z[k] for k in z.files}
    return truth, preds


def seed_rows(direction, split, truth, preds):
    rows = []
    for job, p in preds.items():
        for member in ("seed42", "seed43", "seed44", "ensemble"):
            row = dict(direction=direction, split=split, job=job, member=member,
                       flights=int(pd.unique(truth["flight"]).size), origins=int(len(truth["flight"])))
            if f"{V}_{member}" in p:
                row["distance_mae_60s_m"] = macro_mae(p[f"{V}_{member}"], truth["speed"], truth["flight"], V)
                row["speed_endpoint_mae_mean_mps"] = endpoint_mae_mean(p[f"{V}_{member}"], truth["speed"], truth["flight"], V)
            if f"{P}_{member}" in p:
                row["energy_mae_60s_wh"] = macro_mae(p[f"{P}_{member}"], truth["power"], truth["flight"], P)
                row["power_endpoint_mae_mean_w"] = endpoint_mae_mean(p[f"{P}_{member}"], truth["power"], truth["flight"], P)
            rows.append(row)
    return rows


def paired(direction, split, truth, preds, a, b, target, h=60, mask=None, label=None):
    key = f"{target}_ensemble"
    y = truth["speed"] if target == V else truth["power"]
    fa = flight_mae(preds[a][key], y, truth["flight"], target, h, mask=mask)
    fb = flight_mae(preds[b][key], y, truth["flight"], target, h, mask=mask)
    res = paired_bootstrap(fa, fb, 2000, SEED)
    return dict(direction=direction, split=split, comparison=label or f"{a} - {b}", target=target, horizon_s=h,
                model=a, reference=b, model_mae=float(fa.mean()), reference_mae=float(fb.mean()), **res)


def gradient_rows(direction, fits):
    rows = []
    for _, r in fits[fits.job.isin(JOINT)].iterrows():
        log = pd.read_csv(CK53 / direction / f"{r.tag}_training.csv")
        k = len(log)
        rows.append(dict(direction=direction, job=r.job, tag=r.tag, role=r.role, checks=k,
                         cos_mean=log.grad_cosine.mean(), cos_first5=log.grad_cosine.head(5).mean(),
                         cos_last5=log.grad_cosine.tail(5).mean(), cos_min=log.grad_cosine.min(),
                         fraction_negative=float((log.grad_cosine < 0).mean()),
                         norm_ratio_median=log.grad_norm_ratio.median(), norm_ratio_first5=log.grad_norm_ratio.head(5).median(),
                         norm_ratio_last5=log.grad_norm_ratio.tail(5).median(),
                         cos_at_selected=float(log.loc[log["update"] == r.selected_update, "grad_cosine"].iloc[0])))
    return rows


def convergence_rows(direction, fits):
    rows = []
    last_checks = B52["max_optimizer_updates"] - B52["validate_every_updates"]
    for job, g in fits[fits.role == "member"].groupby("job"):
        recs = [json.loads((CK53 / direction / f"{t}.json").read_text(encoding="utf-8")) for t in g.tag]
        rows.append(dict(direction=direction, job=job, members=len(g), selected_update_mean=g.selected_update.mean(),
                         selected_in_last_two_checks=int((g.selected_update >= last_checks).sum()),
                         completed_full_budget=int((g.completed_updates >= B52["max_optimizer_updates"]).sum()),
                         stop_reasons=";".join(sorted({r["stop_reason"] for r in recs})),
                         training_seconds_mean=g.training_seconds.mean(), parameters=int(g.parameters.iloc[0])))
    return rows


def task_losses(model, x, y, stats, horizons):
    """Unweighted normalised task losses (the four terms of the V5 objective), model in eval mode."""
    hidx = torch.as_tensor(np.asarray(horizons) - 1)
    with torch.no_grad():
        out = model(torch.from_numpy(x))
    res = {}
    for t, short in ((P, "P"), (V, "v")):
        if t not in out:
            continue
        yt = torch.from_numpy(y[t])
        div = 3600.0 if t == P else 1.0
        res[f"L_{short}"] = float(((out[t] - yt) / stats["point_scale"][t]).square().mean())
        cs = torch.tensor(stats["cum_scale"][t], dtype=torch.float32)
        res[f"L_{'E' if t == P else 'D'}"] = float((((out[t].cumsum(-1) - yt.cumsum(-1))[:, hidx] / div) / cs).square().mean())
    return res


def loss_scale_rows(direction, data, fits):
    tr, va = data["train"], data["validation"]
    xtr, xva = select_channels(tr.x, FULL), select_channels(va.x, FULL)
    stats = source_statistics(xtr, {P: tr.power, V: tr.speed}, FULL, B52["horizons_s"], B52["floor_minimum"])
    probe = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(42 + 1000))[:512].numpy()
    rows = [dict(direction=direction, kind="scales", point_scale_power_w=stats["point_scale"][P],
                 point_scale_speed_mps=stats["point_scale"][V],
                 **{f"cum_scale_energy_wh_h{h}": s for h, s in zip(HORIZONS, stats["cum_scale"][P])},
                 **{f"cum_scale_distance_m_h{h}": s for h, s in zip(HORIZONS, stats["cum_scale"][V])},
                 floor_power_w=stats["floor"][0], floor_speed_mps=stats["floor"][1])]
    for _, r in fits[(fits.role == "member") & fits.job.isin(("D_power_only", "E_speed_only", "G_joint_integrated",
                                                               "F_joint_pointwise", "G_capacity_matched"))].iterrows():
        rec = json.loads((CK53 / direction / f"{r.tag}.json").read_text(encoding="utf-8"))
        model = load_neural(rec)
        for cohort, x, y in (("train_probe512", xtr[probe], {P: tr.power[probe], V: tr.speed[probe]}),
                             ("validation", xva, {P: va.power, V: va.speed})):
            rows.append(dict(direction=direction, kind="task_loss", job=r.job, tag=r.tag, cohort=cohort,
                             **task_losses(model, x, y, stats, B52["horizons_s"])))
    return rows


def regime_rows(direction, split, data, truth, preds):
    labels = regime_labels(data[split].x)
    assert len(labels) == len(truth["flight"])
    out, comps = [], []
    for reg in REGIMES:
        m = labels == reg
        n_f = int(pd.unique(truth["flight"][m]).size)
        row = dict(direction=direction, split=split, regime=reg, origins=int(m.sum()), origin_share=float(m.mean()), flights=n_f)
        for job in ("E_speed_only", "G_joint_integrated", "H_speed_member", "G_capacity_matched"):
            e = np.abs(origin_errors(preds[job][f"{V}_ensemble"], truth["speed"], V, 60))
            row[f"{job}_distance_mae_60s_m"] = float(flight_mae(preds[job][f"{V}_ensemble"], truth["speed"], truth["flight"], V,
                                                                 mask=m).mean()) if m.any() else np.nan
            row[f"{job}_origin_mean_abs_m"] = float(e[m].mean()) if m.any() else np.nan
        e_p = np.abs(origin_errors(np.repeat(data[split].x[:, -1:, 1], 60, axis=1), truth["speed"], V, 60))
        row["persistence_origin_mean_abs_m"] = float(e_p[m].mean()) if m.any() else np.nan
        out.append(row)
        if n_f >= 5:
            comps.append(paired(direction, split, truth, preds, "G_joint_integrated", "E_speed_only", V, mask=m,
                                label=f"J - E | regime={reg}"))
    return out, comps, labels


def main():
    torch.set_num_threads(3)
    log = RunLog("EXP61-failure-mechanism", Path(__file__))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        seeds, comps, grads, conv, scales, regimes, regime_share = [], [], [], [], [], [], []
        for d in DIRS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            fits = pd.read_csv(E53 / d / "fits.csv")
            for extra in ("fits_D_without_motion_input.csv", "fits_E_without_power_input.csv"):
                if (E53 / d / extra).exists():
                    fits = pd.concat([fits, pd.read_csv(E53 / d / extra)]).drop_duplicates(["tag", "role"])
            for split in SPLITS:
                truth, preds = load(d, split)
                w = data[split]
                assert (w.flight_id == truth["flight"]).all() and (w.origin_s == truth["origin"]).all(), "window order changed"
                seeds += seed_rows(d, split, truth, preds)
                for a, b, t, lab in (("G_joint_integrated", "E_speed_only", V, "J - E (shared vs matched independent)"),
                                     ("G_joint_integrated", "H_speed_member", V, "J - H (shared vs parameter-matched independent)"),
                                     ("G_capacity_matched", "E_speed_only", V, "G_capacity - E (wider shared vs independent)"),
                                     ("G_capacity_matched", "G_joint_integrated", V, "G_capacity - G24 (capacity effect, shared)"),
                                     ("E_speed_only", "H_speed_member", V, "E - H (capacity effect, independent)"),
                                     ("G_joint_integrated", "F_joint_pointwise", V, "G - F (integrated losses)"),
                                     ("G_no_energy_loss", "G_joint_integrated", V, "G_noE - G (energy loss removed)"),
                                     ("G_no_distance_loss", "G_joint_integrated", V, "G_noD - G (distance loss removed)"),
                                     ("E_without_power_input", "E_speed_only", V, "E_noP - E (power input removed from speed model)"),
                                     ("G_joint_integrated", "D_power_only", P, "J - D (energy, shared vs independent)"),
                                     ("D_without_motion_input", "D_power_only", P, "D_noMotion - D (motion inputs removed from power model)")):
                    comps.append(paired(d, split, truth, preds, a, b, t, label=lab))
                r_rows, r_comps, labels = regime_rows(d, split, data, truth, preds)
                regimes += r_rows
                comps += r_comps
            tr_labels = regime_labels(data["train"].x)
            for reg in REGIMES:
                regime_share.append(dict(direction=d, split="train(capped)", regime=reg, share=float((tr_labels == reg).mean())))
            grads += gradient_rows(d, fits)
            conv += convergence_rows(d, fits)
            scales += loss_scale_rows(d, data, fits)
        pd.DataFrame(seeds).to_csv(OUT / "seed_table.csv", index=False)
        pd.DataFrame(comps).to_csv(OUT / "paired_comparisons.csv", index=False)
        pd.DataFrame(grads).to_csv(OUT / "gradient_trajectories.csv", index=False)
        pd.DataFrame(conv).to_csv(OUT / "convergence.csv", index=False)
        pd.DataFrame(scales).to_csv(OUT / "loss_scales.csv", index=False)
        pd.DataFrame(regimes).to_csv(OUT / "regime_errors.csv", index=False)
        pd.DataFrame(regime_share).to_csv(OUT / "train_regime_shares.csv", index=False)
        cap = pd.read_csv(RESULTS / "EXP54_multi_task_ablation/capacity_matching.csv")
        write_json(OUT / "provenance.json", dict(created_utc=utc_now(), git=git_state(), environment=environment(),
                                                 inputs=["results/EXP53_joint_energy_motion/*/pred_*_{validation,calibration}.npz",
                                                         "results/EXP53_joint_energy_motion/*/fits*.csv",
                                                         "checkpoints/v5/EXP53_joint_energy_motion/*/*_training.csv",
                                                         "results/EXP54_multi_task_ablation/capacity_matching.csv"],
                                                 capacity=cap.to_dict(orient="records"), cohorts=list(SPLITS),
                                                 exposed_cohorts_read=False, bootstrap=dict(replicates=2000, seed=SEED)))
        log.close("completed", "results/EXP61_adaptive_energy_motion/failure_mechanism/", note=f"{len(comps)} paired comparisons")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
