"""EXP63 adaptive forecasting policy and conditional range (configs/v6/EXP63_adaptive_range.json).

Stages, in order:
  policy   source validation only: expert set, causal reliability features, 5-fold flight-grouped cross-fitting of
           A3-A5, out-of-fold decision metrics, advancement, refit on all validation flights, frozen policy (write-once).
  gate     range Tasks B-D on source-validation threshold-task flights; Gate V6-F (write-once, before any other split).
  score    calibration (second development cohort) and exposed tests: Task A all horizons, Tasks B-D, signed-error
           distributions, optimistic errors, abstention, censoring audit, supplementary origin-declared-energy protocol.

Usage: exp63_adaptive_range.py policy|gate|score
"""
import json
import sys
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

import exp55_range as X55  # noqa: E402  (V5 range-table helpers, imported unchanged)
from energycast_v5.experiment_data import direction_data
from energycast_v5.frozen_v4 import exp24_neural_predict, exp24_stored, ma_power, selected_ma_window
from energycast_v5.metrics import bootstrap_p, holm
from energycast_v5.range_tasks import BUDGETS, crossing_within, observed_outcomes
from energycast_v6.common import CONFIGS, PROJECT, RESULTS, RunLog, environment, git_state, sha256, utc_now, write_json
from energycast_v6.evaluation import flight_mae, horizon_table, paired_bootstrap
from energycast_v6.regimes import FEATURES, REGIMES, regime_labels, standardised

CFG_PATH = CONFIGS / "EXP63_adaptive_range.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
PROT = json.loads((CONFIGS / "V6_protocol.json").read_text(encoding="utf-8"))
GATES = json.loads((CONFIGS / "V6_gates.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
E53, E52 = RESULTS / "EXP53_joint_energy_motion", RESULTS / "EXP52_speed_forecasting"
R61, R62 = RESULTS / "EXP61_adaptive_energy_motion", RESULTS / "EXP62_regime_aware_forecasting"
OUT = RESULTS / "EXP63_adaptive_range"
LOCK61 = R61 / "selection_lock_validation.json"
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
SPLITS = ("validation", "calibration", "source_test", "target_test")
P, V = "power_w", "hspeed_mps"
MULTI = ("ACEM_G", "ACEM_noR", "Fixed_fusion", "Partial_sharing")
THRESH = 1 - PROT["improvement_threshold"]["value"]
TOL = 1 + PROT["degradation_tolerance"]["value"]
BS = CFG["bootstrap"]
PRIMARY_B = 10
SPEED_EXPERTS = ("S_V6", "S_E", "S_J", "S_Downstream", "S_MA", "S_Persistence")
POWER_EXPERTS = ("P_V6", "P_D", "P_J", "P_EXP24", "P_MA", "P_Constant")
GRID = np.round(np.arange(0, 1.01, .1), 2)
POLICIES = ("A1_global", "A2_statistical", "A3_fixed_mixture", "A4_regime_rule", "A5_learned_gate")
MIN_FLIGHTS = 5
SCALE = {V: 1.0, P: 1 / 3600.0}          # cumulative distance (m) and energy (Wh)
FLOOR = {V: 10.0, P: 0.1}


def lock():
    return json.loads(LOCK61.read_text(encoding="utf-8"))


def selected(d):
    return lock()["directions"][d]["selected_V6_forecaster"]


def experts(d, split, w):
    """Frozen expert trajectories (3-seed ensembles) for one split."""
    sel = selected(d)
    t = np.load(E53 / d / "truth.npz")
    assert (t[f"{split}_flight_id"] == w.flight_id).all() and (t[f"{split}_origin_s"] == w.origin_s).all()

    def e53(job, target):
        with np.load(E53 / d / f"pred_{job}_{split}.npz") as z:
            return z[f"{target}_ensemble"].astype(np.float32)

    with np.load((R61 if sel in MULTI else R62) / d / f"pred_{sel}_{split}.npz") as z:
        assert (z["flight_id"] == w.flight_id).all() and (z["origin_s"] == w.origin_s).all()
        s_v6 = z[f"{V}_ensemble"].astype(np.float32)
        p_v6 = z[f"{P}_ensemble"].astype(np.float32) if sel in MULTI else e53("D_power_only", P)
    gb = json.loads((E52 / "gate_B.json").read_text(encoding="utf-8"))["directions"][d]
    with np.load(E52 / d / f"predictions_{split}.npz") as z:
        assert (z["flight_id"] == w.flight_id).all() and (z["origin_s"] == w.origin_s).all()
        down, sma = z[gb["downstream_speed_method"]].astype(np.float32), z["SelectedMA"].astype(np.float32)
    v_now, p_now = w.x[:, -1, 1].astype(np.float32), w.x[:, -1, 0].astype(np.float32)
    speed = dict(S_V6=s_v6, S_E=e53("E_speed_only", V), S_J=e53("G_joint_integrated", V), S_Downstream=down, S_MA=sma,
                 S_Persistence=np.repeat(v_now[:, None], 60, 1))
    power = dict(P_V6=p_v6, P_D=e53("D_power_only", P), P_J=e53("G_joint_integrated", P),
                 P_EXP24=exp24_neural_predict(d, w.x_common3)["ensemble"].astype(np.float32),
                 P_MA=ma_power(w.x_common3, selected_ma_window(d)), P_Constant=np.repeat(p_now[:, None], 60, 1))
    return speed, power


def gate_experts(power_multi):
    """Four experts of the learned gate: global, V5 independent (V5 CEM-Net if the global power is D), statistical, persistence."""
    return dict(speed=("S_V6", "S_E", "S_MA", "S_Persistence"),
                power=("P_V6", "P_J" if not power_multi else "P_D", "P_MA", "P_Constant"))


def cum60(arr, target):
    return arr[:, :60].sum(1) * SCALE[target]


def features(d, w, speed, power):
    stats = json.loads((R61 / d / "protocol.json").read_text(encoding="utf-8"))["regime_feature_stats"]
    r = standardised(w.x, stats)
    cs = np.stack([cum60(speed[k], V) for k in SPEED_EXPERTS], 1)
    cp = np.stack([cum60(power[k], P) for k in POWER_EXPERTS], 1)
    dis_v = cs.std(1) / (cum60(speed["S_V6"], V) + FLOOR[V])
    dis_p = cp.std(1) / (cum60(power["P_V6"], P) + FLOOR[P])
    win = w.x[:, :, :2]
    valid = (np.isfinite(win) & (win >= 0)).mean((1, 2))
    f = np.column_stack([r, dis_v, dis_p, np.log1p(cum60(speed["S_V6"], V)), np.log1p(cum60(power["P_V6"], P))]).astype(np.float64)
    names = list(FEATURES) + ["disagreement_speed", "disagreement_power", "log_ref_distance", "log_ref_energy"]
    return f, names, dict(r=r, dis_v=dis_v, dis_p=dis_p, valid=valid, clipped=(np.abs(r) >= 5.0 - 1e-6).any(1))


def macro(abs_err, flights):
    return float(pd.Series(abs_err).groupby(flights).mean().mean())


# ------------------------------------------------------------------ selector fitting
def fit_policy(train_idx, flights, labels, feats, ex, truth, gex):
    """Fit A3-A5 for both targets on the origins in train_idx; returns a JSON-able parameter dict."""
    par = {}
    for target, names, glob, stat in ((V, SPEED_EXPERTS, "S_V6", "S_MA"), (P, POWER_EXPERTS, "P_V6", "P_MA")):
        y = cum60(truth[target], target)[train_idx]
        fl = flights[train_idx]
        errs = {k: np.abs(cum60(ex[target][k], target)[train_idx] - y) for k in names}
        g, s = cum60(ex[target][glob], target)[train_idx], cum60(ex[target][stat], target)[train_idx]
        scores = {float(wt): macro(np.abs(wt * g + (1 - wt) * s - y), fl) for wt in GRID}
        a3 = min(scores, key=lambda k: (scores[k], -k))
        rule = {}
        for reg in REGIMES:
            m = labels[train_idx] == reg
            if pd.unique(fl[m]).size < MIN_FLIGHTS:
                rule[reg] = glob
                continue
            sc = {k: macro(errs[k][m], fl[m]) for k in names}
            rule[reg] = min(sc, key=sc.get)
        four = gex["speed" if target == V else "power"]
        lab = np.argmin(np.stack([errs[k] for k in four], 1), 1)
        mu, sd = feats[train_idx].mean(0), np.maximum(feats[train_idx].std(0), 1e-9)
        clf = LogisticRegression(C=1.0, max_iter=2000)
        clf.fit((feats[train_idx] - mu) / sd, lab)
        par[target] = dict(A3_weight_global=a3, A3_scores=scores, A4_rule=rule, A5_experts=list(four), A5_classes=clf.classes_.tolist(),
                           A5_coef=clf.coef_.tolist(), A5_intercept=clf.intercept_.tolist(), A5_mu=mu.tolist(), A5_sd=sd.tolist(),
                           A5_label_shares={four[k]: float((lab == k).mean()) for k in range(len(four))})
    return par


def apply_policy(par, idx, labels, feats, ex):
    """Trajectories of A1-A5 for both targets on origins idx, plus A5 gate probabilities."""
    out, probs = {}, {}
    for target, glob, stat in ((V, "S_V6", "S_MA"), (P, "P_V6", "P_MA")):
        q = par[target]
        e = {k: v[idx] for k, v in ex[target].items()}
        out[("A1_global", target)] = e[glob]
        out[("A2_statistical", target)] = e[stat]
        out[("A3_fixed_mixture", target)] = (q["A3_weight_global"] * e[glob] + (1 - q["A3_weight_global"]) * e[stat]).astype(np.float32)
        a4 = e[glob].copy()
        for reg, k in q["A4_rule"].items():
            m = labels[idx] == reg
            a4[m] = e[k][m]
        out[("A4_regime_rule", target)] = a4
        z = (feats[idx] - np.array(q["A5_mu"])) / np.array(q["A5_sd"])
        logits = z @ np.array(q["A5_coef"]).T + np.array(q["A5_intercept"])
        if logits.shape[1] == 1:                      # binary case in scikit-learn
            logits = np.column_stack([np.zeros(len(z)), logits[:, 0]])
        pr = np.exp(logits - logits.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        full = np.zeros((len(idx), len(q["A5_experts"])))
        full[:, q["A5_classes"]] = pr
        out[("A5_learned_gate", target)] = np.einsum("nk,knh->nh", full, np.stack([e[k] for k in q["A5_experts"]])).astype(np.float32)
        probs[target] = full
    return out, probs


def boot(a, b, seed):
    r = paired_bootstrap(a, b, BS["replicates"], seed)
    r["ratio"] = float(a.mean() / b.mean())
    return r


def load_direction(d, split, data):
    w = data[split]
    speed, power = experts(d, split, w)
    f, names, aux = features(d, w, speed, power)
    return w, dict(speed=speed, power=power, feats=f, names=names, aux=aux, labels=regime_labels(w.x),
                   ex={V: speed, P: power}, truth={V: w.speed, P: w.power})


# ------------------------------------------------------------------ stage: policy
def stage_policy():
    if any((OUT / d / "policy_frozen.json").exists() for d in DIRS):
        raise SystemExit("frozen policy exists; never overwritten")
    log = RunLog("EXP63-policy", Path(__file__))
    try:
        for d in DIRS:
            out = OUT / d
            out.mkdir(parents=True, exist_ok=True)
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            w, z = load_direction(d, "validation", data)
            fl = w.flight_id
            uniq = np.array(sorted(pd.unique(fl)))
            perm = np.random.default_rng(BS["seed"]).permutation(len(uniq))
            fold_of = {f: int(k % 5) for k, f in zip(range(len(uniq)), uniq[perm])}
            folds = np.array([fold_of[f] for f in fl])
            gex = gate_experts(selected(d) in MULTI)
            oof = {(p, t): np.zeros_like(z["truth"][t][:, :60]) for p in POLICIES for t in (V, P)}
            oof_probs = {t: np.zeros((len(fl), 4)) for t in (V, P)}
            manifest = []
            for k in range(5):
                tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
                par = fit_policy(tr, fl, z["labels"], z["feats"], z["ex"], z["truth"], gex)
                traj, probs = apply_policy(par, te, z["labels"], z["feats"], z["ex"])
                for key, arr in traj.items():
                    oof[key][te] = arr[:, :60]
                for t in (V, P):
                    oof_probs[t][te] = probs[t]
                manifest.append(dict(direction=d, fold=k, train_flights=int(pd.unique(fl[tr]).size), train_origins=int(len(tr)),
                                     heldout_flights=int(pd.unique(fl[te]).size), heldout_origins=int(len(te)),
                                     A3_weight_speed=par[V]["A3_weight_global"], A3_weight_power=par[P]["A3_weight_global"],
                                     A4_rule_speed=json.dumps(par[V]["A4_rule"]), A4_rule_power=json.dumps(par[P]["A4_rule"])))
            pd.DataFrame(manifest).to_csv(out / "selector_training_manifest.csv", index=False)
            np.savez_compressed(out / "oof_predictions_validation.npz", flight_id=fl, origin_s=w.origin_s, fold=folds,
                                **{f"{p}__{t}": v.astype(np.float32) for (p, t), v in oof.items()},
                                **{f"A5_probs__{t}": v.astype(np.float32) for t, v in oof_probs.items()})
            # decision metrics (out-of-fold)
            res = {}
            for p in POLICIES:
                res[p] = {t: flight_mae(oof[(p, t)], z["truth"][t][:, :60], fl, t) for t in (V, P)}
            table = pd.DataFrame([dict(direction=d, policy=p, distance_mae_60s_m=float(res[p][V].mean()), energy_mae_60s_wh=float(res[p][P].mean()))
                                  for p in POLICIES])
            adaptive = min(("A3_fixed_mixture", "A4_regime_rule", "A5_learned_gate"), key=lambda p: res[p][V].mean())
            b = boot(res[adaptive][V], res["A1_global"][V], BS["seed"])
            e_ratio = float(res[adaptive][P].mean() / res["A1_global"][P].mean())
            advances = bool(b["ratio"] <= THRESH and b["ci95_high"] < 0 and e_ratio <= TOL)
            comps = {p: boot(res[p][V], res["A1_global"][V], BS["seed"] + 1 + i) for i, p in enumerate(POLICIES[1:])}
            # final policy on all validation flights, abstention thresholds
            final = fit_policy(np.arange(len(fl)), fl, z["labels"], z["feats"], z["ex"], z["truth"], gex)
            thr = dict(disagreement_speed_p95=float(np.quantile(z["aux"]["dis_v"], .95)),
                       disagreement_power_p95=float(np.quantile(z["aux"]["dis_p"], .95)), regime_clip=5.0, validity_min=1.0)
            pol = dict(created_utc=utc_now(), direction=d, config_sha256=sha256(CFG_PATH), lock_sha256=sha256(LOCK61), git=git_state(),
                       selected_V6_forecaster=selected(d), experts=dict(speed=SPEED_EXPERTS, power=POWER_EXPERTS), gate_experts=gex,
                       feature_names=z["names"], selector_training_flights=int(len(uniq)), selector_training_origins=int(len(fl)),
                       oof_metrics=table.to_dict("records"), adaptive_policy=adaptive, adaptive_vs_A1_distance=b,
                       adaptive_vs_A1_energy_ratio=e_ratio, advances=advances,
                       v6_range_method=adaptive if advances else "A1_global", policy_vs_A1_distance=comps,
                       abstention_thresholds=thr, final_parameters=final,
                       note="Decided on out-of-fold source-validation predictions; frozen before calibration, test or range scoring.")
            write_json(out / "policy_frozen.json", pol)
            (out / "policy_frozen.sha256").write_text(sha256(out / "policy_frozen.json") + "\n", encoding="utf-8")
            table.to_csv(out / "oof_policy_metrics_validation.csv", index=False)
            print(d, table.round(3).to_string(index=False), "\nadaptive", adaptive, "advances", advances, round(b["ratio"], 4),
                  round(b["ci95_high"], 3), flush=True)
        log.close("completed", "results/EXP63_adaptive_range/<direction>/policy_frozen.json")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


# ------------------------------------------------------------------ range helpers
def policy_trajectories(d, z):
    pol = json.loads((OUT / d / "policy_frozen.json").read_text(encoding="utf-8"))
    idx = np.arange(len(z["labels"]))
    traj, probs = apply_policy(pol["final_parameters"], idx, z["labels"], z["feats"], z["ex"])
    thr = pol["abstention_thresholds"]
    aux = z["aux"]
    reasons = pd.DataFrame(dict(invalid_telemetry=aux["valid"] < thr["validity_min"], unsupported_range=aux["clipped"],
                                disagreement_speed=aux["dis_v"] > thr["disagreement_speed_p95"],
                                disagreement_power=aux["dis_p"] > thr["disagreement_power_p95"]))
    return pol, traj, probs, reasons


def range_sets(d, split, w, z, pol, traj):
    power = {"Oracle_power": w.power.astype(np.float32), "SelectedMA_power": z["power"]["P_MA"], "D_power_only": z["power"]["P_D"],
             "J_power": z["power"]["P_J"], "V6_power": z["power"]["P_V6"]}
    speed = {"Oracle_speed": w.speed.astype(np.float32), "Observed": z["speed"]["S_Persistence"], "Downstream": z["speed"]["S_Downstream"],
             "E_speed_only": z["speed"]["S_E"], "J_speed": z["speed"]["S_J"], "SelectedMA_speed": z["speed"]["S_MA"], "V6_speed": z["speed"]["S_V6"]}
    ad = pol["adaptive_policy"]
    power["Adaptive_power"], speed["Adaptive_speed"] = traj[(ad, P)], traj[(ad, V)]
    rm = pol["v6_range_method"]
    power["V6range_power"], speed["V6range_speed"] = traj[(rm, P)], traj[(rm, V)]
    if split in ("source_test", "target_test"):
        e19 = exp24_stored(d, split, "EXP19_frozen_reference", w.flight_id, w.origin_s)
        if not np.isnan(e19).any():
            power["EXP19_frozen"] = e19
    cmb = {"V4": ("EXP19_frozen", "Observed"), "V4_statistical": ("SelectedMA_power", "Observed"),
           "V5_method": ("D_power_only", "Downstream"), "V5_independent": ("D_power_only", "E_speed_only"),
           "V5_CEM_Net": ("J_power", "J_speed"), "SelectedMA_energy_motion": ("SelectedMA_power", "SelectedMA_speed"),
           "V6_selected": ("V6_power", "V6_speed"), "V6_adaptive": ("Adaptive_power", "Adaptive_speed"),
           "V6_range_method": ("V6range_power", "V6range_speed"),
           "V6_speed_with_V5_power": ("D_power_only", "V6_speed"), "V6_power_with_V5_speed": ("V6_power", "Downstream"),
           "oracle_power_observed_speed": ("Oracle_power", "Observed"), "V6_power_oracle_speed": ("V6_power", "Oracle_speed"),
           "oracle_both": ("Oracle_power", "Oracle_speed")}
    return power, speed, {k: dict(label=k, power=p, speed=s) for k, (p, s) in cmb.items()}


def tail_table(o):
    """Signed-error distribution and upper-tail optimistic error of Task C, per flight then macro."""
    o = o.assign(e=o.dist_tau60_hat - o.dist_tau60_obs)
    keys = ["direction", "split", "budget_wh", "combo"]
    f = o.groupby(keys + ["flight_id"]).e.agg(q50="median", q90=lambda s: s.quantile(.9), q95=lambda s: s.quantile(.95),
                                               over_mag=lambda s: s[s > 0].mean() if (s > 0).any() else 0.0).reset_index()
    return f.groupby(keys).agg(flights=("flight_id", "nunique"), signed_median_macro=("q50", "mean"), q90_macro=("q90", "mean"),
                               q95_macro=("q95", "mean"), overestimation_magnitude_macro=("over_mag", "mean")).reset_index()


def evaluable_flights(o):
    return int(o[(o.budget_wh == PRIMARY_B) & (o.combo == "V5_method")].flight_id.nunique()) if len(o) else 0


# ------------------------------------------------------------------ stage: gate
def stage_gate():
    if (OUT / "gate_F.json").exists():
        raise SystemExit("gate_F.json exists; never overwritten")
    log = RunLog("EXP63-gate", Path(__file__))
    try:
        rule = GATES["V6_F_conditional_range"]
        g = dict(created_utc=utc_now(), rule=rule, split="source validation threshold-task flights", directions={})
        for d in DIRS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            w, z = load_direction(d, "validation", data)
            pol, traj, _, _ = policy_trajectories(d, z)
            power, speed, cmb = range_sets(d, "validation", w, z, pol, traj)
            obs = observed_outcomes(w)
            o = X55.origin_rows(d, "validation", obs, power, speed, cmb, [])
            o.to_csv(OUT / d / "per_origin_tasks_B_C_D_validation.csv.gz", index=False)
            ft = X55.flight_table(o)
            n = evaluable_flights(o)
            entry = dict(v6_range_method=pol["v6_range_method"], eligible_validation_flights=n)
            if n < MIN_FLIGHTS:
                entry.update(decision="NOT_EVALUABLE", reason=f"{n} eligible source-validation flights at {PRIMARY_B} Wh (< {MIN_FLIGHTS})")
            else:
                c = ft[(ft.task == "C_distance_m") & (ft.budget_wh == PRIMARY_B)]
                a = c[c.combo == "V6_range_method"].set_index("flight_id")
                b = c[c.combo == "V5_method"].set_index("flight_id")
                r = boot(a.mae, b.mae, BS["seed"] + 50)
                over = float(a.over_rate.mean() - b.over_rate.mean())
                opt = float(a.optimistic_mean.mean() - b.optimistic_mean.mean())
                ok = bool(r["ratio"] <= THRESH and r["ci95_high"] < 0 and over <= .05 and opt <= 0)
                entry.update(task_C_v6_mae=float(a.mae.mean()), task_C_v5_mae=float(b.mae.mean()), bootstrap=r,
                             overestimation_rate_difference=over, optimistic_mean_difference_m=opt,
                             criteria=dict(mae=bool(r["ratio"] <= THRESH and r["ci95_high"] < 0), over=bool(over <= .05), optimistic=bool(opt <= 0)),
                             decision="PASS" if ok else "FAIL")
            g["directions"][d] = entry
        ev = {d: x["decision"] for d, x in g["directions"].items() if x["decision"] != "NOT_EVALUABLE"}
        if not ev:
            g["V6_F"] = "NOT_APPLICABLE"
        elif len(ev) == 2:
            g["V6_F"] = "PASS" if all(v == "PASS" for v in ev.values()) else "PARTIAL" if any(v == "PASS" for v in ev.values()) else "FAIL"
        else:
            g["V6_F"] = "PARTIAL" if all(v == "PASS" for v in ev.values()) else "FAIL"
        write_json(OUT / "gate_F.json", g)
        print(json.dumps({d: (x["decision"], x["eligible_validation_flights"]) for d, x in g["directions"].items()}), g["V6_F"], flush=True)
        log.close("completed", "results/EXP63_adaptive_range/gate_F.json", note=g["V6_F"])
    except Exception as error:
        log.close("error", note=repr(error))
        raise


# ------------------------------------------------------------------ stage: score
def declared_energy(d, split, w, power, speed, cmb):
    rows = []
    true_p, true_v = w.power.astype(float), w.speed.astype(float)
    for a_wh in CFG["supplementary_protocol_origin_declared_energy"]["A_wh"]:
        a = np.full(len(w.flight_id), float(a_wh))
        tau_o, cr_o, dist_o = crossing_within(true_p, true_v, a)
        for cid, c in cmb.items():
            if c["power"] not in power or c["speed"] not in speed:
                continue
            tau_h, cr_h, dist_h = crossing_within(power[c["power"]], speed[c["speed"]], a)
            e = dist_h - dist_o
            f = pd.DataFrame(dict(f=w.flight_id, ae=np.abs(e), e=e, over=(e > 0).astype(float), opt=np.clip(e, 0, None),
                                  det=(cr_h == cr_o).astype(float), te=np.abs(tau_h - tau_o))).groupby("f").mean()
            rows.append(dict(direction=d, split=split, declared_wh=a_wh, combo=cid, flights=int(len(f)), origins=int(len(e)),
                             crossing_observed_rate=float(cr_o.mean()), task_C_mae=float(f.ae.mean()), bias=float(f.e.mean()),
                             over_rate=float(f.over.mean()), optimistic_mean=float(f.opt.mean()), detection_accuracy=float(f.det.mean()),
                             task_B_mae_s=float(f.te.mean()), per_flight_mae=f.ae))
    return rows


def stage_score():
    if not (OUT / "gate_F.json").exists():
        raise SystemExit("gate_F.json must exist before other splits are scored")
    log = RunLog("EXP63-score", Path(__file__), note="calibration = second development cohort; tests exposed (exploratory)")
    try:
        torch.set_num_threads(CFG["torch_threads"])
        origin_all, cens, task_a, abst, decl, probs_rows = [], [], [], [], [], []
        for d in DIRS:
            data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
            for split in SPLITS:
                w, z = load_direction(d, split, data)
                pol, traj, probs, reasons = policy_trajectories(d, z)
                power, speed, cmb = range_sets(d, split, w, z, pol, traj)
                obs = observed_outcomes(w)
                if split == "validation":
                    o = pd.read_csv(OUT / d / "per_origin_tasks_B_C_D_validation.csv.gz")
                else:
                    o = X55.origin_rows(d, split, obs, power, speed, cmb, [])
                origin_all.append(o)
                cens.extend(X55.censoring(d, split, obs))
                # Task A: every expert and policy, all horizons
                for name, arr in list(z["speed"].items()) + [(f"{p}", traj[(p, V)]) for p in POLICIES]:
                    task_a.append(horizon_table(arr, w.speed, w.flight_id, V).assign(direction=d, split=split, model=name, target=V))
                for name, arr in list(z["power"].items()) + [(f"{p}", traj[(p, P)]) for p in POLICIES]:
                    task_a.append(horizon_table(arr, w.power, w.flight_id, P).assign(direction=d, split=split, model=name, target=P))
                # A6 abstention (adaptive policy with abstention; abstentions stay in the denominator)
                ab = reasons.any(axis=1).to_numpy()
                ad = pol["adaptive_policy"]
                for t, stat in ((V, "S_MA"), (P, "P_MA")):
                    err = np.abs(traj[(ad, t)][:, :60].sum(1) - z["truth"][t][:, :60].sum(1)) * SCALE[t]
                    fb = np.abs(z["ex"][t][stat][:, :60].sum(1) - z["truth"][t][:, :60].sum(1)) * SCALE[t]
                    fr = pd.DataFrame(dict(f=w.flight_id, ab=ab, err=np.where(ab, np.nan, err), comp=np.where(ab, fb, err)))
                    g = fr.groupby("f")
                    abst.append(dict(direction=d, split=split, target=t, policy=f"A6_abstention({ad})", origins=int(len(ab)),
                                     flights=int(fr.f.nunique()), abstention_rate_origins=float(ab.mean()),
                                     abstention_rate_macro_flight=float(g.ab.mean().mean()),
                                     mae_60s_answered_macro=float(g.err.mean().dropna().mean()),
                                     flights_with_answers=int(g.err.count().gt(0).sum()),
                                     mae_60s_composite_statistical_fallback=float(g.comp.mean().mean()),
                                     **{f"reason_{k}": float(reasons[k].mean()) for k in reasons}))
                for t in (V, P):
                    gex = pol["gate_experts"]["speed" if t == V else "power"]
                    for k, name in enumerate(gex):
                        probs_rows.append(dict(direction=d, split=split, target=t, expert=name, mean_gate_probability=float(probs[t][:, k].mean())))
                decl.extend(declared_energy(d, split, w, power, speed, cmb))
        o = pd.concat(origin_all, ignore_index=True)
        o.to_csv(OUT / "per_origin_tasks_B_C_D.csv.gz", index=False)
        ft = X55.flight_table(o)
        ft.to_csv(OUT / "flight_metrics_tasks_B_C_D.csv.gz", index=False)
        X55.macro_table(ft).to_csv(OUT / "range_metrics_macro_flight.csv", index=False)
        tail_table(o).to_csv(OUT / "task_C_signed_error_and_optimistic_tail.csv", index=False)
        pd.DataFrame(cens).to_csv(OUT / "censoring_counts.csv", index=False)
        pd.concat(task_a, ignore_index=True).to_csv(OUT / "task_A_all_horizons.csv.gz", index=False)
        pd.DataFrame(abst).to_csv(OUT / "abstention_A6.csv", index=False)
        pd.DataFrame(probs_rows).to_csv(OUT / "learned_gate_mean_probabilities.csv", index=False)
        dec = pd.DataFrame([{k: v for k, v in r.items() if k != "per_flight_mae"} for r in decl])
        dec.to_csv(OUT / "supplementary_declared_energy_task_C.csv", index=False)
        # paired comparisons: Task C / D / B against the V5 method, per split and budget
        paired = []
        for (d, split), g in ft.groupby(["direction", "split"]):
            rows = []
            for b in BUDGETS:
                for task in ("C_distance_m", "D_range_m", "B_time_s"):
                    for k, c in enumerate(("V6_range_method", "V6_selected", "V6_adaptive", "V5_independent", "V5_CEM_Net", "SelectedMA_energy_motion",
                                           "V4_statistical", "V4", "V6_speed_with_V5_power", "V6_power_with_V5_speed")):
                        a, ref = X55.series(g, c, task, b), X55.series(g, "V5_method", task, b)
                        if not len(a) or not len(ref):
                            continue
                        r = paired_bootstrap(a, ref, BS["replicates"], BS["seed"] + 100 + k)
                        primary = task == "C_distance_m" and b == PRIMARY_B and c == "V6_range_method"
                        rows.append(dict(direction=d, split=split, budget_wh=b, task=task, combo=c, reference="V5_method",
                                         family="primary" if primary else "secondary", ratio=float(a.mean() / ref.mean()) if ref.mean() else np.nan,
                                         p_bootstrap=bootstrap_p(a, ref, BS["replicates"], BS["seed"] + 300 + k), **r))
            adj = holm({i: r["p_bootstrap"] for i, r in enumerate(rows) if r["family"] == "primary" and np.isfinite(r["p_bootstrap"])})
            for i, r in enumerate(rows):
                r["holm_p_primary_family"] = adj.get(i, np.nan)
            paired += rows
        pd.DataFrame(paired).to_csv(OUT / "range_paired_flight_bootstrap.csv", index=False)
        # supplementary protocol paired comparison (V6 range method vs V5 method), separately reported
        sup = []
        for (d, split, a_wh), _ in dec.groupby(["direction", "split", "declared_wh"]):
            pick = {r["combo"]: r["per_flight_mae"] for r in decl if (r["direction"], r["split"], r["declared_wh"]) == (d, split, a_wh)}
            for k, c in enumerate(("V6_range_method", "V6_selected", "SelectedMA_energy_motion", "V5_CEM_Net")):
                r = paired_bootstrap(pick[c], pick["V5_method"], BS["replicates"], BS["seed"] + 500 + k)
                sup.append(dict(direction=d, split=split, declared_wh=a_wh, combo=c, reference="V5_method",
                                ratio=float(pick[c].mean() / pick["V5_method"].mean()), **r))
        pd.DataFrame(sup).to_csv(OUT / "supplementary_declared_energy_paired.csv", index=False)
        write_json(OUT / "score_verification.json", dict(
            completed_utc=utc_now(), gate_F_sha256=sha256(OUT / "gate_F.json"),
            policy_sha256={d: sha256(OUT / d / "policy_frozen.json") for d in DIRS}, environment=environment(),
            exposure="calibration flights are untouched by experts and selectors (second development cohort); source and target tests "
                     "are exposed; every test comparison is exploratory"))
        log.close("completed", "results/EXP63_adaptive_range/")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    {"policy": stage_policy, "gate": stage_gate, "score": stage_score}[sys.argv[1]]()
