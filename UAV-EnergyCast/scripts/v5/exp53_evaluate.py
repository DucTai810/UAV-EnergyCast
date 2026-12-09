"""EXP53/EXP54 evaluation. Gates C and D are decided on source validation and written to disk
before calibration and test predictions are scored; then test metrics, ablations, seeds,
task-gradient interaction and the EXP52 reproduction check.

Writes results/EXP53_joint_energy_motion/ and results/EXP54_multi_task_ablation/.
"""
import json
import re
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.common import PROJECT, RESULTS, RunLog, utc_now, write_json
from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.frozen_v4 import exp24_neural_predict, ma_power, selected_ma_window
from energycast_v5.metrics import bootstrap_p, holm, macro, paired_bootstrap, trajectory_metrics
from energycast_v5.training import selection_score, source_statistics

CFG = json.loads((PROJECT / "configs/v5/EXP53_54_joint_energy_motion.json").read_text(encoding="utf-8"))
BUDGET = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
ROOT = RESULTS / "EXP53_joint_energy_motion"
ABL = RESULTS / "EXP54_multi_task_ablation"
E52 = RESULTS / "EXP52_speed_forecasting"
CK = PROJECT / "checkpoints/v5"
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
P, V = "power_w", "hspeed_mps"
FULL = tuple(CFG["matched_inputs"])
BS = CFG["bootstrap"]
JOBS = ("D_power_only", "E_speed_only", "F_joint_pointwise", "G_joint_integrated", "H_power_member", "H_speed_member",
        "G_no_energy_loss", "G_no_distance_loss", "G_capacity_matched", "E_without_power_input", "D_without_motion_input")
METRICS = ["m_end_mae", "m_end_mse", "m_end_bias", "m_cum_mae", "m_cum_mse", "m_cum_bias", "m_cum_over"]


def load_split(d, split, data, gate_b):
    """Truth and every trajectory for one split, keyed (model, target, member)."""
    t = np.load(ROOT / d / "truth.npz")
    truth = {k: t[f"{split}_{k}"] for k in ("flight_id", "origin_s", "power", "speed", "current_speed")}
    w = data[split]
    assert (w.flight_id == truth["flight_id"]).all() and (w.origin_s == truth["origin_s"]).all(), "window order changed"
    pred = {}
    for job in JOBS:
        with np.load(ROOT / d / f"pred_{job}_{split}.npz") as z:
            for k in z.files:
                target = P if k.startswith(P + "_") else V
                pred[(job, target, k[len(target) + 1:])] = z[k]
    with np.load(E52 / d / f"predictions_{split}.npz") as z:
        assert (z["flight_id"] == truth["flight_id"]).all() and (z["origin_s"] == truth["origin_s"]).all(), "EXP52/EXP53 origin mismatch"
        for role in ("learned_candidate", "best_simple", "downstream_speed_method"):
            pred[(f"EXP52_{role}", V, "ensemble")] = z[gate_b[d][role]]
        pred[("EXP52_Persistence", V, "ensemble")] = z["Persistence"]
    c24 = exp24_neural_predict(d, w.x_common3)          # control C power (frozen EXP24, inference only)
    for k, v in c24.items():
        pred[("C_EXP24_StandardTCN", P, k)] = v
    pred[("B_SelectedMA_power", P, "ensemble")] = ma_power(w.x_common3, selected_ma_window(d))
    return truth, pred


def flight_metrics(truth, pred):
    rows = []
    for (model, target, member), arr in pred.items():
        ft = trajectory_metrics(arr, truth["power"] if target == P else truth["speed"], truth["flight_id"],
                                per_hour=(target == P), prefix="m")
        rows.append(ft.assign(model=model, target=target, member=member))
    return pd.concat(rows, ignore_index=True)


def summary(ft):
    return macro(ft, ["model", "target", "member", "horizon_s"], METRICS)


def per_flight60(ft, model, target, member="ensemble"):
    g = ft[(ft.model == model) & (ft.target == target) & (ft.member == member) & (ft.horizon_s == 60)]
    return g.set_index("flight_id").m_cum_mae


def value(sm, model, target, horizon=60, metric="m_cum_mae", member="ensemble"):
    g = sm[(sm.model == model) & (sm.target == target) & (sm.member == member) & (sm.horizon_s == horizon)]
    return float(g[metric].iloc[0])


def power_endpoint_mean(sm, model):
    g = sm[(sm.model == model) & (sm.target == P) & (sm.member == "ensemble")]
    return float(g.m_end_mae.mean())


def decide(decisions):
    return "PASS" if all(x == "PASS" for x in decisions) else "FAIL" if all(x == "FAIL" for x in decisions) else "PARTIAL"


def main():
    torch.set_num_threads(CFG["torch_threads"])
    log = RunLog("EXP53-evaluate", Path(__file__))
    ABL.mkdir(exist_ok=True)
    try:
        gate_b = json.loads((E52 / "gate_B.json").read_text(encoding="utf-8"))["directions"]
        data = {d: direction_data(d, BUDGET["train_window_cap"], BUDGET["window_cap_seed"]) for d in DIRS}
        gates = dict(evaluated_utc=utc_now(), split="source validation (3-seed ensembles)",
                     C=CFG["gate_C_joint_learning_benefit"], D=CFG["gate_D_energy_preservation"],
                     integrated_loss_rule=CFG["integrated_loss_claim"], directions={})
        flights, summaries = {}, []
        # ---------------- source validation: J selection, Gates C and D ----------------
        for d in DIRS:
            truth, pred = load_split(d, "validation", data[d], gate_b)
            ft = flight_metrics(truth, pred)
            sm = summary(ft)
            flights[(d, "validation")] = ft
            summaries.append(sm.assign(direction=d, split="validation"))
            tr = data[d]["train"]
            cum = source_statistics(select_channels(tr.x, FULL), {P: tr.power, V: tr.speed}, FULL,
                                    BUDGET["horizons_s"], BUDGET["floor_minimum"])["cum_scale"]
            score = {m: selection_score({P: pred[(m, P, "ensemble")], V: pred[(m, V, "ensemble")]}, {P: truth["power"], V: truth["speed"]},
                                        truth["flight_id"], cum, {P: .5, V: .5}, BUDGET["horizons_s"])
                     for m in ("F_joint_pointwise", "G_joint_integrated")}
            J = min(score, key=score.get)
            refs = {m: value(sm, m, V) for m in ("E_speed_only", "H_speed_member")}
            ref = min(refs, key=refs.get)
            b = paired_bootstrap(per_flight60(ft, J, V), per_flight60(ft, ref, V), BS["replicates"], BS["seed"])
            c1 = bool(value(sm, J, V) <= .95 * refs[ref] and b["ci95_high"] < 0)
            d1 = bool(value(sm, J, P) <= 1.05 * value(sm, "D_power_only", P))
            d2 = bool(power_endpoint_mean(sm, J) <= 1.05 * power_endpoint_mean(sm, "D_power_only"))
            gf = paired_bootstrap(per_flight60(ft, "G_joint_integrated", V), per_flight60(ft, "F_joint_pointwise", V),
                                  BS["replicates"], BS["seed"] + 1)
            integ = bool(value(sm, "G_joint_integrated", V) <= .95 * value(sm, "F_joint_pointwise", V) and gf["ci95_high"] < 0
                         and value(sm, "G_joint_integrated", P) <= 1.05 * value(sm, "F_joint_pointwise", P))
            gates["directions"][d] = dict(
                joint_selected=J, joint_selection_scores=score, validation_flights=int(ft.flight_id.nunique()),
                distance_mae_60s_m={m: value(sm, m, V) for m in ("F_joint_pointwise", "G_joint_integrated", "E_speed_only", "H_speed_member",
                                                                  "EXP52_learned_candidate", "EXP52_best_simple", "EXP52_Persistence")},
                energy_mae_60s_wh={m: value(sm, m, P) for m in ("F_joint_pointwise", "G_joint_integrated", "D_power_only", "H_power_member",
                                                                 "C_EXP24_StandardTCN", "B_SelectedMA_power")},
                power_endpoint_mae_mean_w={m: power_endpoint_mean(sm, m) for m in ("F_joint_pointwise", "G_joint_integrated", "D_power_only")},
                C1=c1, C1_reference=ref, C1_ratio=value(sm, J, V) / refs[ref], C1_bootstrap=b,
                D1=d1, D1_ratio=value(sm, J, P) / value(sm, "D_power_only", P),
                D2=d2, D2_ratio=power_endpoint_mean(sm, J) / power_endpoint_mean(sm, "D_power_only"),
                gate_C="PASS" if (c1 and d1 and d2) else "FAIL", gate_D="PASS" if (d1 and d2) else "FAIL",
                integrated_loss_claim=integ, G_minus_F_distance_bootstrap=gf)
        gates["gate_C_overall"] = decide([x["gate_C"] for x in gates["directions"].values()])
        gates["gate_D_overall"] = decide([x["gate_D"] for x in gates["directions"].values()])
        write_json(ROOT / "gates_C_D.json", gates)
        print(json.dumps({d: (x["joint_selected"], x["gate_C"], x["gate_D"], x["integrated_loss_claim"]) for d, x in gates["directions"].items()}, indent=1), flush=True)

        # ---------------- calibration and test scoring (gates already on disk) ----------------
        for d in DIRS:
            for split in ("calibration", "source_test", "target_test"):
                truth, pred = load_split(d, split, data[d], gate_b)
                ft = flight_metrics(truth, pred)
                flights[(d, split)] = ft
                summaries.append(summary(ft).assign(direction=d, split=split))
        for (d, split), ft in flights.items():
            ft.assign(direction=d, split=split).to_csv(ROOT / d / f"flight_metrics_{split}.csv.gz", index=False)
        summ = pd.concat(summaries, ignore_index=True)
        summ.to_csv(ROOT / "metrics_macro_flight.csv", index=False)
        summ[summ.member.str.startswith("seed")].to_csv(ROOT / "seed_results.csv", index=False)

        paired = []
        for (d, split), ft in flights.items():
            if split == "calibration":
                continue
            J = gates["directions"][d]["joint_selected"]
            comps = [("primary", J, "E_speed_only", V, "joint_vs_speed_only"),
                     ("primary", J, "H_speed_member", V, "joint_vs_param_matched_speed"),
                     ("primary", J, "D_power_only", P, "joint_vs_power_only"),
                     ("primary", J, "H_power_member", P, "joint_vs_param_matched_power"),
                     ("secondary", J, "EXP52_learned_candidate", V, "joint_vs_EXP52_learned"),
                     ("secondary", J, "EXP52_best_simple", V, "joint_vs_EXP52_best_simple"),
                     ("secondary", J, "EXP52_Persistence", V, "joint_vs_constant_speed"),
                     ("secondary", J, "C_EXP24_StandardTCN", P, "joint_vs_EXP24_TCN"),
                     ("secondary", J, "B_SelectedMA_power", P, "joint_vs_selected_MA_power"),
                     ("secondary", "D_power_only", "C_EXP24_StandardTCN", P, "power_only_vs_EXP24_TCN"),
                     ("ablation", "G_joint_integrated", "F_joint_pointwise", V, "integrated_vs_pointwise_distance"),
                     ("ablation", "G_joint_integrated", "F_joint_pointwise", P, "integrated_vs_pointwise_energy"),
                     ("ablation", "G_no_energy_loss", "G_joint_integrated", P, "remove_energy_loss_energy"),
                     ("ablation", "G_no_energy_loss", "G_joint_integrated", V, "remove_energy_loss_distance"),
                     ("ablation", "G_no_distance_loss", "G_joint_integrated", V, "remove_distance_loss_distance"),
                     ("ablation", "G_no_distance_loss", "G_joint_integrated", P, "remove_distance_loss_energy"),
                     ("ablation", "G_capacity_matched", "G_joint_integrated", V, "capacity_matched_vs_width24_distance"),
                     ("ablation", "G_capacity_matched", "G_joint_integrated", P, "capacity_matched_vs_width24_energy"),
                     ("ablation", "G_capacity_matched", "E_speed_only", V, "capacity_matched_joint_vs_speed_only"),
                     ("ablation", "G_capacity_matched", "D_power_only", P, "capacity_matched_joint_vs_power_only"),
                     ("ablation", "E_without_power_input", "E_speed_only", V, "remove_power_from_speed_inputs"),
                     ("ablation", "D_without_motion_input", "D_power_only", P, "remove_motion_from_power_inputs")]
            rows = []
            for k, (family, a, b, t, label) in enumerate(comps):
                sa, sb = per_flight60(ft, a, t), per_flight60(ft, b, t)
                r = paired_bootstrap(sa, sb, BS["replicates"], BS["seed"] + 10 + k)
                rows.append(dict(direction=d, split=split, family=family, comparison=label, model=a, reference=b, target=t,
                                 metric="energy_mae_wh_60s" if t == P else "distance_mae_m_60s",
                                 model_mean=float(sa.mean()), reference_mean_all=float(sb.mean()),
                                 p_bootstrap=bootstrap_p(sa, sb, BS["replicates"], BS["seed"] + 100 + k), **r))
            adj = holm({i: r["p_bootstrap"] for i, r in enumerate(rows) if r["family"] == "primary"})
            for i, r in enumerate(rows):
                r["holm_p_primary_family"] = adj.get(i, np.nan)
            paired += rows
        pdf = pd.DataFrame(paired)
        pdf.to_csv(ROOT / "paired_flight_bootstrap.csv", index=False)
        pdf[pdf.family == "ablation"].to_csv(ABL / "ablation_paired.csv", index=False)
        abl = summ[(summ.member == "ensemble") & (summ.horizon_s == 60) & summ.model.isin(JOBS)]
        abl.pivot_table(index=["direction", "split", "model"], columns="target", values="m_cum_mae").reset_index().rename(
            columns={P: "energy_mae_wh_60s", V: "distance_mae_m_60s"}).to_csv(ABL / "ablation_table_60s.csv", index=False)

        # ---------------- fits, capacity, seed spread, task-gradient interaction ----------------
        fits, grads, caps = [], [], []
        for d in DIRS:
            fits += [pd.read_csv(f).assign(direction=d) for f in sorted((ROOT / d).glob("fits*.csv"))]
            caps.append(dict(direction=d, **json.loads((ROOT / d / "capacity_matching.json").read_text(encoding="utf-8"))))
            for f in sorted((CK / "EXP53_joint_energy_motion" / d).glob("*_training.csv")):
                t = pd.read_csv(f)
                if "grad_cosine" not in t:
                    continue
                sel = t.loc[t.source_validation_score.idxmin()]
                grads.append(dict(direction=d, tag=f.stem.removesuffix("_training"), job=re.sub(r"_w\d+_lr.*$", "", f.stem), checks=len(t),
                                  grad_cosine_mean=float(t.grad_cosine.mean()), grad_cosine_median=float(t.grad_cosine.median()),
                                  grad_cosine_min=float(t.grad_cosine.min()), fraction_checks_negative=float((t.grad_cosine < 0).mean()),
                                  grad_cosine_at_selected_update=float(sel.grad_cosine), selected_update=int(sel["update"]),
                                  norm_ratio_power_over_speed_median=float(t.grad_norm_ratio.median())))
        fdf = pd.concat(fits, ignore_index=True).drop_duplicates(["direction", "tag", "role"])
        fdf.to_csv(ROOT / "fits_all.csv", index=False)
        pd.DataFrame(caps).to_csv(ABL / "capacity_matching.csv", index=False)
        pd.DataFrame(grads).to_csv(ABL / "task_gradient_interaction.csv", index=False)
        mem = fdf[fdf.role == "member"].groupby(["direction", "job"]).agg(
            seeds=("seed", "nunique"), score_mean=("score", "mean"), score_sd=("score", "std"), score_min=("score", "min"),
            score_max=("score", "max"), parameters=("parameters", "first"), width=("width", "first"),
            training_seconds_mean=("training_seconds", "mean"), latency_p95_ms_max=("latency_p95_ms", "max")).reset_index()
        mem.to_csv(ROOT / "member_stability.csv", index=False)

        # ---------------- reproduction: EXP53 E_speed_only seed 42 = EXP52 StandardTCN set D seed 42 ----------------
        repro = []
        for d in DIRS:
            for lr in BUDGET["learning_rates"]:
                a = json.loads((CK / f"EXP53_joint_energy_motion/{d}/E_speed_only_w0_lr{lr}_seed42.json").read_text(encoding="utf-8"))
                bpath = CK / f"EXP52_speed_forecasting/{d}/StandardTCN_D_lr{lr}_seed42.json"
                if not bpath.exists():
                    repro.append(dict(direction=d, lr=lr, status="EXP52 StandardTCN set D fit not found"))
                    continue
                b = json.loads(bpath.read_text(encoding="utf-8"))
                sa = torch.load(PROJECT / a["checkpoint"], weights_only=False)["state_dict"]
                sb = torch.load(PROJECT / b["checkpoint"], weights_only=False)["state_dict"]
                diff = max(float((sa[k] - sb[k]).abs().max()) for k in sa) if sa.keys() == sb.keys() else float("nan")
                repro.append(dict(direction=d, lr=lr, exp53_score=a["source_validation_score"], exp52_score=b["source_validation_score"],
                                  exp53_selected_update=a["selected_update"], exp52_selected_update=b["selected_update"],
                                  max_abs_weight_difference=diff, identical_weights=bool(diff == 0.0),
                                  options_differ=[k for k in a["options"] if a["options"][k] != b["options"].get(k)]))
        pd.DataFrame(repro).to_csv(ROOT / "reproduction_check_E_vs_EXP52.csv", index=False)
        write_json(ROOT / "verification.json", dict(
            completed_utc=utc_now(), gates_written_before_test_scoring=True,
            gates_file_mtime_utc=pd.Timestamp((ROOT / "gates_C_D.json").stat().st_mtime, unit="s", tz="UTC").isoformat(),
            exp24_checkpoints_hash_verified=True, reproduction=repro,
            flights=[dict(direction=d, split=s, flights=int(f.flight_id.nunique()),
                          origins=int(f[(f.model == "D_power_only") & (f.member == "ensemble") & (f.horizon_s == 60)].origins.sum()))
                     for (d, s), f in flights.items()]))
        log.close("completed", "results/EXP53_joint_energy_motion/; results/EXP54_multi_task_ablation/",
                  note=f"Gate C {gates['gate_C_overall']}, Gate D {gates['gate_D_overall']}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
