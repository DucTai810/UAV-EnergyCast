"""EXP61/EXP62 evaluation in three stages, run in this order:

  lock     source validation only: per-direction selection lock, gate inputs V6-B1..B4, V6-C, V6-D, the selected V6
           forecaster and the fold candidate. Written once; never overwritten.
  latency  batch-1 CPU latency of every member and 3-member ensemble, one session on an otherwise idle machine
           (no training running); completes V6-B (B5) and writes gates_B_C_D.json. Written once.
  score    calibration, source-test and target-test scoring of every candidate and control (requires the gate file);
           all-horizon metrics, regime-wise errors, paired flight bootstrap, transfer degradation, gate activations.
           Test cohorts are exposed: every test comparison is exploratory.

Usage: exp61_62_evaluate.py lock|latency|score
"""
import json
import sys
import time
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.frozen_v4 import ma_power, selected_ma_window
from energycast_v5.metrics import bootstrap_p, holm
from energycast_v5.training import load_neural
from energycast_v6.common import CHECKPOINTS, CONFIGS, PROJECT, RESULTS, RunLog, environment, git_state, sha256, utc_now, write_json
from energycast_v6.evaluation import HORIZONS, endpoint_mae_mean, flight_mae, horizon_table, paired_bootstrap
from energycast_v6.regimes import REGIMES, regime_labels, standardised
from energycast_v6.training import load

C61 = json.loads((CONFIGS / "EXP61_acem_net.json").read_text(encoding="utf-8"))
C62 = json.loads((CONFIGS / "EXP62_regime_aware.json").read_text(encoding="utf-8"))
PROT = json.loads((CONFIGS / "V6_protocol.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
E53, E52 = RESULTS / "EXP53_joint_energy_motion", RESULTS / "EXP52_speed_forecasting"
R61, R62 = RESULTS / "EXP61_adaptive_energy_motion", RESULTS / "EXP62_regime_aware_forecasting"
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
P, V = "power_w", "hspeed_mps"
FULL = tuple(C61["inputs"])
SPLITS = ("validation", "calibration", "source_test", "target_test")
MULTI = ("ACEM_G", "ACEM_noR", "Fixed_fusion", "Partial_sharing")
SPEED_ONLY = ("R1_regime_conditioned", "R2_regime_balanced")
CANDIDATES = MULTI + SPEED_ONLY
REGIME_JOBS = ("ACEM_G", "R1_regime_conditioned")
V5_JOBS = {"D_power_only": (P,), "E_speed_only": (V,), "G_joint_integrated": (P, V), "H_power_member": (P,),
           "H_speed_member": (V,), "G_capacity_matched": (P, V)}
EXP52_KEYS = {"EXP52_SelectedMA": "SelectedMA", "EXP52_Persistence": "Persistence", "EXP52_MA30": "MA30"}
THRESH = 1 - PROT["improvement_threshold"]["value"]           # 0.95
TOL = 1 + PROT["degradation_tolerance"]["value"]              # 1.05 (V6-C)
BS61, BS62 = C61["bootstrap"], C62["bootstrap"]
LOCK61, LOCK62 = R61 / "selection_lock_validation.json", R62 / "selection_lock_validation.json"
GATES = R61 / "gates_B_C_D.json"
LAT = R61 / "latency_cpu_batch1.csv"
MIN_GROUP_FLIGHTS = 5


def folder(job):
    return R62 if job in SPEED_ONLY else R61


def load_split(d, split, data):
    """Truth and every trajectory for one split, keyed (model, target, member)."""
    t = np.load(E53 / d / "truth.npz")
    truth = {k: t[f"{split}_{k}"] for k in ("flight_id", "origin_s", "power", "speed")}
    w = data[split]
    assert (w.flight_id == truth["flight_id"]).all() and (w.origin_s == truth["origin_s"]).all(), "window order changed"
    pred, gates = {}, {}
    for job in CANDIDATES:
        with np.load(folder(job) / d / f"pred_{job}_{split}.npz") as z:
            assert (z["flight_id"] == truth["flight_id"]).all() and (z["origin_s"] == truth["origin_s"]).all()
            for k in z.files:
                if k.startswith("gates_"):
                    gates[(job, k[len("gates_"):])] = z[k]
                elif k.startswith(P + "_") or k.startswith(V + "_"):
                    target = P if k.startswith(P + "_") else V
                    pred[(job, target, k[len(target) + 1:])] = z[k]
    for job, targets in V5_JOBS.items():
        with np.load(E53 / d / f"pred_{job}_{split}.npz") as z:
            for k in z.files:
                target = P if k.startswith(P + "_") else V
                if target in targets:
                    pred[(job, target, k[len(target) + 1:])] = z[k]
    with np.load(E52 / d / f"predictions_{split}.npz") as z:
        assert (z["flight_id"] == truth["flight_id"]).all() and (z["origin_s"] == truth["origin_s"]).all()
        for name, key in EXP52_KEYS.items():
            pred[(name, V, "ensemble")] = z[key]
    pred[("V4_SelectedMA_power", P, "ensemble")] = ma_power(w.x_common3, selected_ma_window(d))
    return truth, pred, gates


def truth_of(truth, target):
    return truth["power"] if target == P else truth["speed"]


def mae60(truth, pred, model, target, member="ensemble", mask=None):
    return flight_mae(pred[(model, target, member)], truth_of(truth, target), truth["flight_id"], target, 60, "cum", mask)


def members(pred, model, target):
    return sorted(k[2] for k in pred if k[0] == model and k[1] == target and k[2].startswith("seed"))


def boot(a, b, seed):
    r = paired_bootstrap(a, b, BS61["replicates"], seed)
    r["ratio"] = float(a.mean() / b.mean())
    return r


def meaningful(r):
    return bool(r["ratio"] <= THRESH and r["ci95_high"] < 0)


def regime_table(truth, pred, labels, model, target=V, member="ensemble"):
    """Macro-flight 60 s cumulative MAE per proxy regime (origins of the regime within each flight)."""
    rows = []
    for g in REGIMES:
        mask = labels == g
        f = mae60(truth, pred, model, target, member, mask) if mask.any() else pd.Series(dtype=float)
        rows.append(dict(model=model, target=target, member=member, regime=g, flights=int(f.size), origins=int(mask.sum()),
                         mae_60s=float(f.mean()) if f.size else np.nan, sufficient=bool(f.size >= MIN_GROUP_FLIGHTS)))
    return pd.DataFrame(rows)


def worst_group(rt):
    ok = rt[rt.sufficient]
    i = ok.mae_60s.idxmax()
    return dict(regime=ok.regime[i], mae_60s=float(ok.mae_60s[i]), macro_regime_mean=float(ok.mae_60s.mean()),
                regimes_with_5_flights=ok.regime.tolist())


# ------------------------------------------------------------------ stage 1: lock
def stage_lock():
    if LOCK61.exists() or LOCK62.exists():
        raise SystemExit("selection lock already written; it is never overwritten")
    log = RunLog("EXP61_62-evaluate-lock", Path(__file__))
    try:
        out61 = dict(created_utc=utc_now(), split="source validation only (3-seed ensembles)", git=git_state(),
                     configs={k: sha256(CONFIGS / k) for k in ("V6_protocol.json", "V6_gates.json", "EXP61_acem_net.json", "EXP62_regime_aware.json")},
                     thresholds=dict(meaningful_ratio=THRESH, energy_tolerance_ratio=TOL, min_group_flights=MIN_GROUP_FLIGHTS),
                     note="No calibration or test prediction was scored before this file was written.", directions={})
        out62 = dict(out61, directions={})
        sel_rows = []
        for d in DIRS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            truth, pred, _ = load_split(d, "validation", data)
            labels = regime_labels(data["validation"].x)
            dist = {m: float(mae60(truth, pred, m, V).mean()) for m in CANDIDATES + ("E_speed_only", "G_joint_integrated", "H_speed_member",
                                                                                     "G_capacity_matched", "EXP52_SelectedMA", "EXP52_Persistence")}
            energy = {m: float(mae60(truth, pred, m, P).mean()) for m in MULTI + ("D_power_only", "G_joint_integrated", "H_power_member",
                                                                                   "G_capacity_matched", "V4_SelectedMA_power")}
            endpoint = {m: endpoint_mae_mean(pred[(m, P, "ensemble")], truth["power"], truth["flight_id"], P)
                        for m in MULTI + ("D_power_only", "G_joint_integrated")}
            C = {m: dict(C1_ratio=energy[m] / energy["D_power_only"], C2_ratio=endpoint[m] / endpoint["D_power_only"]) for m in MULTI}
            for m in MULTI:
                C[m].update(C1=bool(C[m]["C1_ratio"] <= TOL), C2=bool(C[m]["C2_ratio"] <= TOL))
                C[m]["pass"] = bool(C[m]["C1"] and C[m]["C2"])
            a = mae60(truth, pred, "ACEM_G", V)
            b1 = boot(a, mae60(truth, pred, "E_speed_only", V), BS61["seed"])
            b2f = boot(a, mae60(truth, pred, "Fixed_fusion", V), BS61["seed"] + 1)
            b2p = boot(a, mae60(truth, pred, "Partial_sharing", V), BS61["seed"] + 2)
            seeds_a = {s: float(mae60(truth, pred, "ACEM_G", V, s).mean()) for s in members(pred, "ACEM_G", V)}
            seeds_e = {s: float(mae60(truth, pred, "E_speed_only", V, s).mean()) for s in members(pred, "E_speed_only", V)}
            e_mean = float(np.mean(list(seeds_e.values())))
            B = dict(B1=meaningful(b1), B1_bootstrap=b1, B2=bool(b2f["ci95_high"] < 0 and b2p["ci95_high"] < 0),
                     B2_vs_Fixed_fusion=b2f, B2_vs_Partial_sharing=b2p, B3=C["ACEM_G"]["pass"],
                     B4=bool(sum(v < e_mean for v in seeds_a.values()) >= 2), B4_seed_mae=seeds_a, B4_E_seed_mae=seeds_e,
                     B4_E_seed_mean=e_mean, B5="pending latency stage")
            d1 = boot(mae60(truth, pred, "R1_regime_conditioned", V), mae60(truth, pred, "E_speed_only", V), BS62["seed"])
            d2 = boot(a, mae60(truth, pred, "ACEM_noR", V), BS62["seed"] + 1)
            D = dict(R1_vs_E=d1, R1_vs_E_success=meaningful(d1), R1_vs_E_weak=bool(d1["ci95_high"] < 0),
                     ACEM_G_vs_ACEM_noR=d2, ACEM_G_vs_ACEM_noR_success=bool(meaningful(d2) and C["ACEM_G"]["pass"]),
                     ACEM_G_vs_ACEM_noR_weak=bool(d2["ci95_high"] < 0 and C["ACEM_G"]["pass"]))
            rt = pd.concat([regime_table(truth, pred, labels, m) for m in CANDIDATES + ("E_speed_only", "G_joint_integrated")], ignore_index=True)
            rt.assign(direction=d, split="validation").to_csv(R62 / d / "regime_errors_validation.csv", index=False)
            wg = {m: worst_group(rt[rt.model == m]) for m in ("R2_regime_balanced", "E_speed_only", "R1_regime_conditioned")}
            D["R2_secondary"] = dict(worst_group_R2=wg["R2_regime_balanced"], worst_group_E=wg["E_speed_only"],
                                     worst_group_ratio=wg["R2_regime_balanced"]["mae_60s"] / wg["E_speed_only"]["mae_60s"],
                                     macro_ratio=dist["R2_regime_balanced"] / dist["E_speed_only"],
                                     criterion_met=bool(wg["R2_regime_balanced"]["mae_60s"] < wg["E_speed_only"]["mae_60s"]
                                                        and dist["R2_regime_balanced"] / dist["E_speed_only"] <= TOL))
            eligible = [m for m in CANDIDATES if m in SPEED_ONLY or C[m]["pass"]]
            selected = min(eligible, key=lambda m: dist[m])
            for m in CANDIDATES:
                sel_rows.append(dict(direction=d, candidate=m, distance_mae_60s_m=dist[m], energy_mae_60s_wh=energy.get(m, np.nan),
                                     C_pass=C[m]["pass"] if m in MULTI else np.nan, eligible=m in eligible, selected=m == selected))
            common = dict(validation_flights=int(pd.unique(truth["flight_id"]).size), distance_mae_60s_m=dist,
                          energy_mae_60s_wh=energy, power_endpoint_mae_mean_w=endpoint)
            out61["directions"][d] = dict(common, gate_C_inputs=C, gate_B_inputs=B, selected_V6_forecaster=selected,
                                          eligible_candidates=eligible)
            out62["directions"][d] = dict(common, gate_D_inputs=D, selected_V6_forecaster=selected,
                                          worst_group=wg)
        fold = out61["directions"]["AMOVFLY_to_M100D"]["selected_V6_forecaster"]
        out61["fold_candidate"] = out62["fold_candidate"] = dict(candidate=fold, rule=C62["fold_candidate"])
        write_json(LOCK61, out61)
        write_json(LOCK62, out62)
        pd.DataFrame(sel_rows).to_csv(R61 / "selection_table_validation.csv", index=False)
        print(json.dumps({d: dict(selected=x["selected_V6_forecaster"], dist={k: round(v, 2) for k, v in x["distance_mae_60s_m"].items()},
                                  B={k: v for k, v in x["gate_B_inputs"].items() if k in ("B1", "B2", "B3", "B4")},
                                  C={m: x["gate_C_inputs"][m]["pass"] for m in MULTI})
                          for d, x in out61["directions"].items()}, indent=1), flush=True)
        print("fold candidate:", fold)
        log.close("completed", f"{LOCK61.relative_to(PROJECT)}; {LOCK62.relative_to(PROJECT)}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


# ------------------------------------------------------------------ stage 2: latency
def member_records(d):
    recs = {}
    fa = pd.read_csv(E53 / "fits_all.csv")
    for job in ("D_power_only", "E_speed_only", "G_joint_integrated"):
        tags = fa[(fa.direction == d) & (fa.job == job) & (fa.role == "member")].tag.tolist()
        recs[job] = ("v5", [json.loads((PROJECT / "checkpoints/v5/EXP53_joint_energy_motion" / d / f"{t}.json").read_text(encoding="utf-8"))
                            for t in tags])
    for job in CANDIDATES:
        f = pd.read_csv(folder(job) / d / f"fits_{job}.csv")
        tags = f[f.role == "member"].tag.tolist()
        recs[job] = ("v6", [json.loads((CHECKPOINTS / folder(job).name / d / f"{t}.json").read_text(encoding="utf-8")) for t in tags])
    return recs


def timed(fn, n_windows, samples=100, warmup=10):
    idx = np.random.default_rng(0).integers(0, n_windows, samples + warmup)
    times = []
    for k, i in enumerate(idx):
        t0 = time.perf_counter()
        fn(int(i))
        if k >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return dict(p50_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)), max_ms=float(np.max(times)))


def stage_latency():
    if not (LOCK61.exists() and LOCK62.exists()):
        raise SystemExit("run the lock stage first")
    if GATES.exists():
        raise SystemExit("gate file already written; it is never overwritten")
    log = RunLog("EXP61_62-evaluate-latency", Path(__file__), note="idle machine, no training running")
    try:
        torch.use_deterministic_algorithms(True)
        rows = []
        for d in DIRS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            xraw = data["validation"].x
            x = select_channels(xraw, FULL)
            rstats = json.loads((R61 / d / "protocol.json").read_text(encoding="utf-8"))["regime_feature_stats"]
            recs = member_records(d)
            for threads in (C61["torch_threads"], 1):
                torch.set_num_threads(threads)
                for job, (gen, rs) in recs.items():
                    models = [load_neural(r) if gen == "v5" else load(r) for r in rs]
                    regime = job in REGIME_JOBS

                    def one(model, i, rr=None):
                        with torch.no_grad():
                            xb = torch.from_numpy(x[i:i + 1])
                            return model(xb, torch.from_numpy(rr)) if regime else model(xb)

                    for m, r in zip(models, rs):
                        res = timed(lambda i, m=m: one(m, i, standardised(xraw[i:i + 1], rstats) if regime else None), len(x))
                        rows.append(dict(direction=d, threads=threads, model=job, unit="member", tag=r["tag"], **res))

                    def ens(i):
                        rr = standardised(xraw[i:i + 1], rstats) if regime else None
                        return [one(m, i, rr) for m in models]

                    rows.append(dict(direction=d, threads=threads, model=job, unit="ensemble3", tag=f"{job}_3members", **timed(ens, len(x))))
        lat = pd.DataFrame(rows)
        lat.to_csv(LAT, index=False)
        lock = json.loads(LOCK61.read_text(encoding="utf-8"))
        g = dict(created_utc=utc_now(), lock_file=str(LOCK61.relative_to(PROJECT)), lock_sha256=sha256(LOCK61),
                 latency_file=str(LAT.relative_to(PROJECT)), environment=environment(),
                 B5_rule="3-member ensemble batch-1 p95 at the configured torch threads (" + str(C61["torch_threads"]) + "); "
                         "ACEM_G p95 <= 2 x (D_power_only p95 + E_speed_only p95), all measured in this session",
                 directions={})
        for d, x in lock["directions"].items():
            L = lat[(lat.direction == d) & (lat.threads == C61["torch_threads"]) & (lat.unit == "ensemble3")].set_index("model").p95_ms
            B = dict(x["gate_B_inputs"])
            B.update(B5=bool(L["ACEM_G"] <= 2 * (L["D_power_only"] + L["E_speed_only"])),
                     B5_p95_ms=dict(ACEM_G=float(L["ACEM_G"]), D_power_only=float(L["D_power_only"]), E_speed_only=float(L["E_speed_only"])))
            full = all(B[k] for k in ("B1", "B2", "B3", "B4", "B5"))
            core = all(B[k] for k in ("B1", "B3", "B4", "B5"))
            C = x["gate_C_inputs"]["ACEM_G"]
            D = json.loads(LOCK62.read_text(encoding="utf-8"))["directions"][d]["gate_D_inputs"]
            g["directions"][d] = dict(B=B, B_full=full, B_core=core, promoted=core, C=C, D=D,
                                      D_success=bool(D["R1_vs_E_success"] or D["ACEM_G_vs_ACEM_noR_success"]),
                                      D_weak=bool(D["R1_vs_E_weak"] or D["ACEM_G_vs_ACEM_noR_weak"]))
        dirs = g["directions"].values()
        g["V6_B"] = "PASS" if all(v["B_full"] for v in dirs) else "PARTIAL" if any(v["B_core"] for v in dirs) else "FAIL"
        g["V6_C"] = "PASS" if all(v["C"]["pass"] for v in dirs) else "PARTIAL" if any(v["C"]["pass"] for v in dirs) else "FAIL"
        g["V6_D"] = ("PASS" if all(v["D_success"] for v in dirs) else
                     "PARTIAL" if any(v["D_success"] for v in dirs) or all(v["D_weak"] for v in dirs) else "FAIL")
        g["note"] = "Decided on source validation before any calibration or test scoring of the V6 candidates."
        write_json(GATES, g)
        print(json.dumps({k: g[k] for k in ("V6_B", "V6_C", "V6_D")}), flush=True)
        log.close("completed", f"{LAT.relative_to(PROJECT)}; {GATES.relative_to(PROJECT)}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


# ------------------------------------------------------------------ stage 3: score
COMPARISONS = [  # (family, model, reference, target, label)
    ("primary", "ACEM_G", "E_speed_only", V, "ACEM_vs_independent_speed"),
    ("primary", "ACEM_G", "D_power_only", P, "ACEM_vs_independent_power"),
    ("primary", "R1_regime_conditioned", "E_speed_only", V, "R1_vs_speed_only"),
    ("primary", "ACEM_G", "ACEM_noR", V, "ACEM_regime_vs_no_regime"),
    ("secondary", "ACEM_G", "Fixed_fusion", V, "ACEM_vs_fixed_fusion"),
    ("secondary", "ACEM_G", "Partial_sharing", V, "ACEM_vs_partial_sharing"),
    ("secondary", "ACEM_G", "G_joint_integrated", V, "ACEM_vs_V5_CEM_Net_distance"),
    ("secondary", "ACEM_G", "G_joint_integrated", P, "ACEM_vs_V5_CEM_Net_energy"),
    ("secondary", "ACEM_G", "H_speed_member", V, "ACEM_vs_param_matched_speed"),
    ("secondary", "ACEM_G", "G_capacity_matched", V, "ACEM_vs_capacity_matched_shared"),
    ("secondary", "ACEM_noR", "E_speed_only", V, "ACEM_noR_vs_independent_speed"),
    ("secondary", "Fixed_fusion", "E_speed_only", V, "Fixed_vs_independent_speed"),
    ("secondary", "Partial_sharing", "E_speed_only", V, "Partial_vs_independent_speed"),
    ("secondary", "R2_regime_balanced", "E_speed_only", V, "R2_vs_speed_only"),
    ("secondary", "ACEM_G", "EXP52_SelectedMA", V, "ACEM_vs_SelectedMA_speed"),
    ("secondary", "R1_regime_conditioned", "EXP52_SelectedMA", V, "R1_vs_SelectedMA_speed"),
    ("secondary", "E_speed_only", "EXP52_SelectedMA", V, "E_vs_SelectedMA_speed"),
    ("secondary", "ACEM_G", "EXP52_Persistence", V, "ACEM_vs_constant_speed"),
    ("secondary", "ACEM_G", "V4_SelectedMA_power", P, "ACEM_vs_SelectedMA_power"),
    ("secondary", "D_power_only", "V4_SelectedMA_power", P, "D_vs_SelectedMA_power"),
]


def stage_score():
    if not GATES.exists():
        raise SystemExit("gates_B_C_D.json must exist before calibration or test scoring")
    log = RunLog("EXP61_62-evaluate-score", Path(__file__), note="exposed test cohorts; exploratory")
    try:
        lock = json.loads(LOCK61.read_text(encoding="utf-8"))
        hz, regimes, paired, gate_rows, transfer = [], [], [], [], []
        for d in DIRS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            sel = lock["directions"][d]["selected_V6_forecaster"]
            per_split = {}
            for split in SPLITS:
                truth, pred, gates = load_split(d, split, data)
                labels = regime_labels(data[split].x)
                for (model, target, member), arr in pred.items():
                    hz.append(horizon_table(arr, truth_of(truth, target), truth["flight_id"], target).assign(
                        direction=d, split=split, model=model, target=target, member=member))
                speed_models = [m for m in {k[0] for k in pred if k[1] == V}]
                for m in sorted(speed_models):
                    regimes.append(regime_table(truth, pred, labels, m).assign(direction=d, split=split))
                for job in ("ACEM_G", "ACEM_noR"):
                    gm = np.mean([v for (j, s), v in gates.items() if j == job], axis=0)
                    for g in REGIMES + ("all",):
                        mask = np.ones(len(labels), bool) if g == "all" else labels == g
                        if mask.any():
                            gate_rows.append(dict(direction=d, split=split, model=job, regime=g, origins=int(mask.sum()),
                                                  gate_P_mean=float(gm[mask, 0].mean()), gate_v_mean=float(gm[mask, 1].mean())))
                per_split[split] = (truth, pred)
                if split == "validation":
                    continue
                comps = COMPARISONS + [("secondary", sel, "E_speed_only", V, "selected_vs_speed_only"),
                                       ("secondary", sel, "EXP52_SelectedMA", V, "selected_vs_SelectedMA_speed")]
                rows = []
                for k, (fam, a, b, t, label) in enumerate(comps):
                    sa, sb = mae60(truth, pred, a, t), mae60(truth, pred, b, t)
                    r = paired_bootstrap(sa, sb, BS61["replicates"], BS61["seed"] + 20 + k)
                    rows.append(dict(direction=d, split=split, family=fam, comparison=label, model=a, reference=b, target=t,
                                     metric="energy_mae_wh_60s" if t == P else "distance_mae_m_60s", model_mean=float(sa.mean()),
                                     ratio=float(sa.mean() / sb.mean()), p_bootstrap=bootstrap_p(sa, sb, BS61["replicates"], BS61["seed"] + 200 + k),
                                     meaningful_improvement=bool(sa.mean() / sb.mean() <= THRESH and r["ci95_high"] < 0), **r))
                adj = holm({i: r["p_bootstrap"] for i, r in enumerate(rows) if r["family"] == "primary"})
                for i, r in enumerate(rows):
                    r["holm_p_primary_family"] = adj.get(i, np.nan)
                paired += rows
            for (model, target) in sorted({(k[0], k[1]) for k in per_split["source_test"][1]}):
                a = float(mae60(*per_split["target_test"], model, target).mean())
                b = float(mae60(*per_split["source_test"], model, target).mean())
                transfer.append(dict(direction=d, model=model, target=target, source_test_mae_60s=b, target_test_mae_60s=a,
                                     relative_transfer_degradation=a / b - 1))
        hz = pd.concat(hz, ignore_index=True)
        reg = pd.concat(regimes, ignore_index=True)
        pdf, gdf, tdf = pd.DataFrame(paired), pd.DataFrame(gate_rows), pd.DataFrame(transfer)
        controls = set(V5_JOBS) | set(EXP52_KEYS) | {"V4_SelectedMA_power"}
        for root, own in ((R61, set(MULTI)), (R62, set(SPEED_ONLY))):
            keep = own | controls
            hz[hz.model.isin(keep)].to_csv(root / "metrics_all_horizons.csv.gz", index=False)
            reg[reg.model.isin(keep)].to_csv(root / "regime_errors_all_splits.csv", index=False)
            pdf[pdf.model.isin(own) | pdf.comparison.str.startswith("selected")].to_csv(root / "paired_flight_bootstrap.csv", index=False)
            tdf[tdf.model.isin(keep)].to_csv(root / "transfer_degradation.csv", index=False)
        gdf.to_csv(R61 / "gate_activations_by_regime.csv", index=False)
        write_json(R61 / "score_verification.json", dict(
            completed_utc=utc_now(), gates_file=str(GATES.relative_to(PROJECT)), gates_sha256=sha256(GATES),
            gates_written_before_scoring=True, lock_sha256=sha256(LOCK61), exposure="calibration is the second development cohort; "
            "source and target tests are exposed (scored in V3-V5); every test comparison is exploratory"))
        log.close("completed", "metrics_all_horizons, regime_errors_all_splits, paired_flight_bootstrap, transfer_degradation, gate activations")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    {"lock": stage_lock, "latency": stage_latency, "score": stage_score}[sys.argv[1]]()
