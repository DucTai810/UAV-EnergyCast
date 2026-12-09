"""EXP65 confirmatory evaluation on the untouched KIOS 2024 flights (Zenodo 13682870).

    python exp65_independent.py freeze     # after the EXP61/62 lock and the EXP63 frozen policies; reads no KIOS outcome
    python exp65_independent.py evaluate   # once; refuses unless the frozen protocol and every hash it lists are unchanged

The freeze stage checks the V6 inference path without KIOS data: the selected V6 forecaster is reloaded from its
checkpoints and must reproduce its stored source-validation predictions (max abs difference <= 1e-3).

Writes results/EXP65_independent_validation/ (protocol_frozen.json, then independent_results.json and tables).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.baselines import moving_average
from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.motion_data import CHANNELS
from energycast_v5.range_tasks import crossing_within
from energycast_v6.common import CHECKPOINTS, CONFIGS, PROJECT, RESULTS, RunLog, environment, git_state, sha256, utc_now, write_json
from energycast_v6.independent import cluster_paired_bootstrap, raw_frames
from energycast_v6.regimes import regime_labels, standardised
from energycast_v6.training import load, predict

sys.path.insert(0, str(PROJECT / "scripts"))
from audit_range_feasibility import causal_derived  # noqa: E402

import exp57_independent as K5  # noqa: E402  (frozen V5 KIOS helpers: motion_audit, series_of; imported, not edited)
import exp63_adaptive_range as M63  # noqa: E402

OUT = RESULTS / "EXP65_independent_validation"
SCHEMA = OUT / "schema"
PROTO = OUT / "protocol_frozen.json"
CSV = PROJECT / "data/raw/independent/KIOS_M300_zenodo13682870/kios_2024_onboard_multimodal.csv"
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
P, V = "power_w", "hspeed_mps"
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
C61 = json.loads((CONFIGS / "EXP61_acem_net.json").read_text(encoding="utf-8"))
FULL = tuple(C61["inputs"])
MULTI = ("ACEM_G", "ACEM_noR", "Fixed_fusion", "Partial_sharing")
FOLDER = {m: "EXP61_adaptive_energy_motion" for m in MULTI}
FOLDER.update(R1_regime_conditioned="EXP62_regime_aware_forecasting", R2_regime_balanced="EXP62_regime_aware_forecasting")
INCLUDE = ("SelectedMA_power", "EXP24_StandardTCN", "D_power_only", "J", "E_speed_only", "Downstream")
BOOT = dict(replicates=2000, seed=6511)
DECLARED_WH = (1.0, 2.0, 4.0)
CODE = ["scripts/v6/exp65_independent.py", "scripts/v6/exp65_schema_audit.py", "src/energycast_v6/independent.py",
        "src/energycast_v6/training.py", "src/energycast_v6/models.py", "src/energycast_v6/regimes.py", "scripts/v6/exp63_adaptive_range.py",
        "scripts/v5/exp57_independent.py", "scripts/audit_range_feasibility.py", "scripts/v5/exp51_motion_audit.py",
        "src/energycast_v5/inference.py", "src/energycast_v5/motion_data.py", "src/energycast_v5/range_tasks.py",
        "src/energycast_v5/baselines.py", "src/energycast_v5/frozen_v4.py"]
RULES = dict(
    dataset="KIOS 'Drone onboard multi-modal sensor dataset for complex outdoor scenarios' (Zenodo 13682870, CC-BY-4.0), DJI Matrice 300 RTK, "
            "Cyprus, July-August 2024; only the flights listed as eligible by the schema audit (clean 10 Hz sampling, no overlap with the "
            "KIOS 2023 flights scored by V5, no geographic overlap with AMOVFLY or M100D)",
    exposure="before this freeze: identifier/timestamp/position/wind/payload/label fields (schema stage), and, as a registered exposure, the "
             "pooled raw voltage/current percentiles, pooled median power under the mV/mA rule and pooled motion-consistency statistics of the "
             "eligible flights (unit stage). No per-flight power, energy or distance, and no model prediction or error, was computed on KIOS 2024.",
    units="battery_voltage / 1000 = V, battery_current / 1000 = A (registered unit audit), velocity in m/s, timestamps integer Unix seconds",
    grid="EXP33 causal 1 Hz rule (latest raw sample at or before each grid second, staleness 0.6 s), rows ordered by seq; the first raw row "
         "of each second is that second's sample; power_w = V x A of the same raw sample",
    motion_channels="V5 series rule (exp57_independent.series_of): hspeed = hypot(vx, vy), haccel = backward difference, vspeed_up from the "
                    "EXP51 vertical-sign rule, accel_norm, speed3d; negative power set missing",
    unit_check="if the median gridded power lies outside [50, 5000] W the run is NOT_EVALUABLE",
    motion_audit="EXP51 Gate A thresholds; if it fails, distance and range endpoints are NOT_EVALUABLE and only energy is reported",
    windows="EXP51 joint_task origins: lookback 30 s, horizon 60 s, stride 5 s, complete inputs and outcomes",
    models="per source direction: the selected V6 forecaster of the EXP61/62 source-validation lock (3 members; power from the same model if it "
           "is multi-task, else V5 D_power_only), the frozen EXP63 policy (V6 range method), and the frozen V5 models J (G_joint_integrated), "
           "D_power_only, E_speed_only, Downstream, EXP24 StandardTCN, SelectedMA power and speed, Persistence. No refit, no recalibration, "
           "no threshold change on KIOS.",
    primary_endpoint="V6-H holds only if, for BOTH source directions: (i) V6 selected 60-s cumulative distance MAE <= 0.95 x E_speed_only with the "
                     "chain-cluster paired bootstrap 95% CI upper bound of (V6 - E) < 0; and (ii) V6 60-s cumulative energy MAE <= 1.05 x "
                     "D_power_only. Macro over flights (each flight weighted equally).",
    secondary=["60-s distance: V6 versus J, Downstream, SelectedMA speed, Persistence; 60-s energy: V6 versus D, J, EXP24, SelectedMA power",
               "horizon tables at 1, 5, 10, 30, 60 s for every model; endpoint power and speed MAE",
               "declared-energy range (EXP63 supplementary protocol, A in {1, 2, 4} Wh at every origin, no prefix, no reserve): Task C distance "
               "MAE, bias, overestimation rate, optimistic error for V6_range_method, V6_selected, V5_method, V5_independent, V5_CEM_Net, "
               "SelectedMA_energy_motion, V4_statistical; V6_range_method versus V5_method by chain bootstrap",
               "flight-level paired bootstrap as a sensitivity analysis"],
    statistics="paired bootstrap that resamples contiguous recording chains (schema follow-up: flights whose start is within 2 s of the previous "
               "eligible flight's end), 2,000 replicates, seed 6511; Holm adjustment over the two primary distance tests; flight-level bootstrap "
               "reported as sensitivity",
    exclusions=["flights with no eligible origin are excluded and counted", "no outlier removal", "no other exclusion"],
    interpretation="V6-H PASS if the primary endpoint holds in both directions; PARTIAL if in one; FAIL otherwise. With 11 flights in 6 chains "
                   "the evidence is limited and is reported as such; KIOS 2024 is never pooled with exposed cohorts; a FAIL is reported.",
)


def _canonical(d):
    return json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)


def members(d, sel):
    fits = pd.read_csv(RESULTS / FOLDER[sel] / d / f"fits_{sel}.csv")
    recs = []
    for tag in fits[fits.role == "member"].tag:
        recs.append(json.loads((CHECKPOINTS / FOLDER[sel] / d / f"{tag}.json").read_text(encoding="utf-8")))
    return recs


def v6_predict(d, sel, x):
    stats = json.loads((RESULTS / FOLDER[sel] / d / "protocol.json").read_text(encoding="utf-8"))["regime_feature_stats"]
    r = standardised(x, stats)
    outs = []
    for rec in members(d, sel):
        m = load(rec)
        outs.append(predict(m, select_channels(x, FULL), r if getattr(m, "uses_regime", False) else None))
    return {t: np.mean([o[t] for o in outs], 0).astype(np.float32) for t in outs[0]}


def inference_check(d, sel):
    data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
    mine = v6_predict(d, sel, data["validation"].x)
    with np.load(RESULTS / FOLDER[sel] / d / f"pred_{sel}_validation.npz") as z:
        return {t: float(np.max(np.abs(mine[t] - z[f"{t}_ensemble"]))) for t in mine}


def hashes_now():
    return dict(data_sha256=sha256(CSV), code={c: sha256(PROJECT / c) for c in CODE},
                schema={f.name: sha256(f) for f in sorted(SCHEMA.glob("*.json"))},
                locks={k: sha256(RESULTS / k) for k in ("EXP61_adaptive_energy_motion/selection_lock_validation.json",
                                                        "EXP62_regime_aware_forecasting/selection_lock_validation.json")},
                policies={d: sha256(RESULTS / "EXP63_adaptive_range" / d / "policy_frozen.json") for d in DIRS})


def freeze():
    from energycast_v5.inference import V5ModelBank
    if PROTO.exists():
        raise SystemExit("protocol already frozen; never overwritten")
    log = RunLog("EXP65-freeze", Path(__file__))
    try:
        torch.set_num_threads(3)
        sch = json.loads((SCHEMA / "kios2024_schema_audit.json").read_text(encoding="utf-8"))
        unit = json.loads((SCHEMA / "kios2024_unit_audit_correction.json").read_text(encoding="utf-8"))
        fol = json.loads((SCHEMA / "kios2024_schema_followup.json").read_text(encoding="utf-8"))
        if sch["decision"] != "SCHEMA_ELIGIBLE_PENDING_UNITS" or unit["decision"] != "UNITS_VERIFIED":
            raise SystemExit("KIOS 2024 not eligible")
        models = {}
        for d in DIRS:
            sel = M63.selected(d)
            pol = json.loads((RESULTS / "EXP63_adaptive_range" / d / "policy_frozen.json").read_text(encoding="utf-8"))
            bank = V5ModelBank(d, include=INCLUDE)
            v5 = [dict(model=n, tag=r["tag"], checkpoint=r["checkpoint"], checkpoint_sha256=r["checkpoint_sha256"])
                  for n, recs in bank.records.items() for r in recs]
            models[d] = dict(selected_V6_forecaster=sel, multi_task=sel in MULTI,
                             v6_members=[dict(tag=r["tag"], checkpoint=r["checkpoint"], checkpoint_sha256=r["checkpoint_sha256"]) for r in members(d, sel)],
                             inference_check_max_abs_diff=inference_check(d, sel), v6_range_method=pol["v6_range_method"],
                             adaptive_advanced=pol["advances"], v5_checkpoints=v5, V5_J=bank.J,
                             downstream_speed_method=bank.gate_b["downstream_speed_method"],
                             selected_ma_speed_window_s=bank.stat["selected_ma_window_s"], selected_ma_power_window_s=bank.ma_power_window)
            if max(models[d]["inference_check_max_abs_diff"].values()) > 1e-3:
                raise SystemExit(f"V6 inference path does not reproduce stored predictions for {d}")
        chains = fol["adjacency_chains"]
        body = dict(created_utc=utc_now(), rules=RULES, eligible_flights=sch["eligible_flights"], chains=chains,
                    declared_energy_wh=list(DECLARED_WH), bootstrap=BOOT, models=models, hashes=hashes_now(), git=git_state(),
                    environment=environment(), outcome_values_read_before_freeze="registered pooled unit statistics only (schema/kios2024_unit_audit.json)")
        body["protocol_sha256"] = hashlib.sha256(_canonical({k: v for k, v in body.items() if k != "protocol_sha256"}).encode()).hexdigest()
        write_json(PROTO, body)
        log.close("completed", "results/EXP65_independent_validation/protocol_frozen.json", note=body["protocol_sha256"])
        print("frozen", body["protocol_sha256"], json.dumps({d: dict(sel=m["selected_V6_forecaster"], rm=m["v6_range_method"],
                                                                    chk=m["inference_check_max_abs_diff"]) for d, m in models.items()}))
    except BaseException as e:
        log.close("failed", note=repr(e))
        raise


def verify():
    body = json.loads(PROTO.read_text(encoding="utf-8"))
    h = hashlib.sha256(_canonical({k: v for k, v in body.items() if k != "protocol_sha256"}).encode()).hexdigest()
    if h != body["protocol_sha256"]:
        raise SystemExit("protocol edited after freezing")
    now = hashes_now()
    if now != body["hashes"]:
        raise SystemExit(f"frozen inputs changed: {[k for k in now if now[k] != body['hashes'].get(k)]}")
    for d, m in body["models"].items():
        for c in m["v6_members"] + m["v5_checkpoints"]:
            if sha256(PROJECT / c["checkpoint"].replace("\\", "/")) != c["checkpoint_sha256"]:
                raise SystemExit(f"checkpoint changed: {c['checkpoint']}")
    return body


def frames_of(eligible):
    raw = raw_frames(CSV)
    gr = {}
    for f in eligible:
        dd = causal_derived(raw[f])
        if dd is None:
            continue
        dd["power_w"] = dd["voltage_v"] * dd["current_a"]
        gr[f"KIOS2024_{f}"] = dd
    return gr


def experts_for(d, w, bank, sel):
    pr = bank.predict(w.x, w.x_common3)
    v6 = v6_predict(d, sel, w.x)
    hist = w.x[:, :, CHANNELS.index(V)]
    v_now, p_now = w.x[:, -1, CHANNELS.index(V)].astype(np.float32), w.x[:, -1, CHANNELS.index(P)].astype(np.float32)
    speed = dict(S_V6=v6[V], S_E=pr["speed"]["E_speed_only"], S_J=pr["speed"]["J_speed"], S_Downstream=pr["speed"]["Downstream"],
                 S_MA=moving_average(hist, bank.stat["selected_ma_window_s"]).astype(np.float32), S_Persistence=np.repeat(v_now[:, None], 60, 1))
    power = dict(P_V6=v6[P] if sel in MULTI else pr["power"]["D_power_only"], P_D=pr["power"]["D_power_only"], P_J=pr["power"]["J_power"],
                 P_EXP24=pr["power"]["EXP24_StandardTCN"], P_MA=pr["power"]["SelectedMA_power"], P_Constant=np.repeat(p_now[:, None], 60, 1))
    return speed, power


def flight_cum_mae(pred, truth, flights, target, h):
    scale = 1 / 3600 if target == P else 1.0
    e = np.abs(pred[:, :h].sum(1) - truth[:, :h].sum(1)) * scale
    return pd.Series(e).groupby(flights).mean()


def flight_end_mae(pred, truth, flights, h):
    return pd.Series(np.abs(pred[:, h - 1] - truth[:, h - 1])).groupby(flights).mean()


def evaluate():
    from energycast_v5.inference import V5ModelBank
    from energycast_v5.metrics import paired_bootstrap
    from energycast_v5.motion_data import task_windows
    body = verify()
    if (OUT / "independent_results.json").exists():
        raise SystemExit("already evaluated; the confirmatory run happens once")
    log = RunLog("EXP65-evaluate", Path(__file__))
    try:
        torch.set_num_threads(3)
        gr = frames_of(body["eligible_flights"])
        audit = K5.motion_audit(gr)
        frames = {f: K5.series_of(g, audit["vertical_sign"]["vz_sign"]) for f, g in gr.items()}
        med = float(np.nanmedian(np.concatenate([fr.power_w.to_numpy(float) for fr in frames.values()])))
        result = dict(created_utc=utc_now(), protocol_sha256=body["protocol_sha256"], motion_audit=audit, median_power_w=med)
        if not 50 <= med <= 5000:
            result.update(status="NOT_EVALUABLE", reason="unit check failed")
            write_json(OUT / "independent_results.json", result)
            log.close("completed", "results/EXP65_independent_validation/independent_results.json", note="NOT_EVALUABLE")
            return
        w = task_windows(frames, "joint_task")
        kept = sorted(set(w.flight_id))
        chain_of = {f"KIOS2024_{f}": k for k, ch in enumerate(body["chains"]) for f in ch}
        result.update(flights_with_origins=len(kept), flights_excluded=sorted(set(frames) - set(kept)), origins=int(len(w.origin_s)),
                      chains_with_origins=len({chain_of[f] for f in kept}))
        quality = pd.DataFrame([dict(flight_id=f, seconds=len(fr), power_missing=float(fr.power_w.isna().mean()),
                                     hspeed_missing=float(fr.hspeed_mps.isna().mean()),
                                     origins=int((w.flight_id == f).sum())) for f, fr in frames.items()])
        quality.to_csv(OUT / "kios2024_flight_quality.csv", index=False)
        rows, comps, prim, rng_rows, rng_comps = [], [], {}, [], []
        truth = {P: w.power, V: w.speed}
        for d in DIRS:
            m = body["models"][d]
            sel = m["selected_V6_forecaster"]
            bank = V5ModelBank(d, include=INCLUDE)
            speed, power = experts_for(d, w, bank, sel)
            named = {V: dict(V6_selected=speed["S_V6"], E_speed_only=speed["S_E"], J_speed=speed["S_J"], Downstream=speed["S_Downstream"],
                             SelectedMA_speed=speed["S_MA"], Persistence=speed["S_Persistence"]),
                     P: dict(V6_selected=power["P_V6"], D_power_only=power["P_D"], J_power=power["P_J"], EXP24_StandardTCN=power["P_EXP24"],
                             SelectedMA_power=power["P_MA"], Constant_power=power["P_Constant"])}
            s60 = {}
            for t in (V, P):
                for name, arr in named[t].items():
                    for h in (1, 5, 10, 30, 60):
                        cm = flight_cum_mae(arr, truth[t], w.flight_id, t, h)
                        em = flight_end_mae(arr, truth[t], w.flight_id, h)
                        rows.append(dict(direction=d, target=t, model=name, horizon_s=h, cum_mae_macro=float(cm.mean()),
                                         endpoint_mae_macro=float(em.mean()), flights=int(cm.size)))
                    s60[(t, name)] = flight_cum_mae(arr, truth[t], w.flight_id, t, 60)
            pairs = [(V, "V6_selected", "E_speed_only"), (V, "V6_selected", "J_speed"), (V, "V6_selected", "Downstream"),
                     (V, "V6_selected", "SelectedMA_speed"), (V, "V6_selected", "Persistence"), (V, "E_speed_only", "SelectedMA_speed"),
                     (V, "J_speed", "E_speed_only"), (P, "V6_selected", "D_power_only"), (P, "V6_selected", "J_power"),
                     (P, "V6_selected", "EXP24_StandardTCN"), (P, "V6_selected", "SelectedMA_power"), (P, "D_power_only", "SelectedMA_power")]
            for k, (t, a, b) in enumerate(pairs):
                cb = cluster_paired_bootstrap(s60[(t, a)], s60[(t, b)], chain_of, BOOT["replicates"], BOOT["seed"] + k)
                fb = paired_bootstrap(s60[(t, a)], s60[(t, b)], BOOT["replicates"], BOOT["seed"] + 100 + k)
                comps.append(dict(direction=d, target=t, model=a, reference=b, quantity="distance_m" if t == V else "energy_wh",
                                  family="primary" if (t, a, b) == (V, "V6_selected", "E_speed_only") else "secondary",
                                  ratio=cb["ratio"], mean_diff=cb["mean_diff"], chain_ci95_low=cb["ci95_low"], chain_ci95_high=cb["ci95_high"],
                                  chain_p_two_sided=cb["p_two_sided"], clusters=cb["clusters"], flights=cb["flights"],
                                  flight_ci95_low=fb.get("ci95_low"), flight_ci95_high=fb.get("ci95_high")))
            pd_ = comps[-len(pairs)]
            e_ratio = float(s60[(P, "V6_selected")].mean() / s60[(P, "D_power_only")].mean())
            prim[d] = dict(selected=sel, distance_ratio=pd_["ratio"], distance_chain_ci95_high=pd_["chain_ci95_high"],
                           distance_ok=bool(audit["passed"] and pd_["ratio"] <= .95 and pd_["chain_ci95_high"] < 0),
                           energy_ratio=e_ratio, energy_ok=bool(e_ratio <= 1.05), energy_comparison_trivial=sel not in MULTI)
            prim[d]["holds"] = prim[d]["distance_ok"] and prim[d]["energy_ok"]
            # declared-energy range (secondary)
            z = dict(speed=speed, power=power, labels=regime_labels(w.x), ex={V: speed, P: power}, truth=truth)
            f, names, aux = M63.features(d, w, speed, power)
            z.update(feats=f, names=names, aux=aux)
            _, traj, probs, reasons = M63.policy_trajectories(d, z)
            rm = m["v6_range_method"]
            combos = {"V6_range_method": (traj[(rm, P)], traj[(rm, V)]), "V6_selected": (power["P_V6"], speed["S_V6"]),
                      "V5_method": (power["P_D"], speed["S_Downstream"]), "V5_independent": (power["P_D"], speed["S_E"]),
                      "V5_CEM_Net": (power["P_J"], speed["S_J"]), "SelectedMA_energy_motion": (power["P_MA"], speed["S_MA"]),
                      "V4_statistical": (power["P_MA"], speed["S_Persistence"])}
            per_c = {}
            for a_wh in DECLARED_WH:
                avail = np.full(len(w.origin_s), a_wh)
                _, crossed_t, dist_t = crossing_within(np.maximum(w.power, 0), np.maximum(w.speed, 0), avail)
                for c, (pp, ss) in combos.items():
                    _, crossed_h, dist_h = crossing_within(np.maximum(pp, 0), np.maximum(ss, 0), avail)
                    err = dist_h - dist_t
                    g = pd.DataFrame(dict(f=w.flight_id, ae=np.abs(err), e=err, over=err > 0, opt=np.maximum(err, 0),
                                          det=crossed_h == crossed_t)).groupby("f").mean()
                    per_c[(a_wh, c)] = g.ae
                    rng_rows.append(dict(direction=d, declared_wh=a_wh, combo=c, task_C_mae_m=float(g.ae.mean()), bias_m=float(g.e.mean()),
                                         overestimation_rate=float(g.over.mean()), optimistic_mean_m=float(g.opt.mean()),
                                         crossing_detection_accuracy=float(g.det.mean()), flights=int(len(g)),
                                         true_crossing_rate=float(crossed_t.mean())))
                for k, c in enumerate(c for c in combos if c != "V5_method"):
                    cb = cluster_paired_bootstrap(per_c[(a_wh, c)], per_c[(a_wh, "V5_method")], chain_of, BOOT["replicates"], BOOT["seed"] + 300 + k)
                    rng_comps.append(dict(direction=d, declared_wh=a_wh, combo=c, reference="V5_method", **cb))
            result.setdefault("abstention_flags_share", {})[d] = {k: float(v.mean()) for k, v in reasons.items()}
        # Holm over the two primary distance tests (chain bootstrap p)
        pr_rows = [c for c in comps if c["family"] == "primary"]
        order = sorted(range(len(pr_rows)), key=lambda i: pr_rows[i]["chain_p_two_sided"])
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(order) - rank) * pr_rows[i]["chain_p_two_sided"]))
            pr_rows[i]["holm_p"] = running
        pd.DataFrame(rows).to_csv(OUT / "kios2024_horizon_metrics.csv", index=False)
        pd.DataFrame(comps).to_csv(OUT / "kios2024_paired_comparisons.csv", index=False)
        pd.DataFrame(rng_rows).to_csv(OUT / "kios2024_declared_energy_range.csv", index=False)
        pd.DataFrame(rng_comps).to_csv(OUT / "kios2024_declared_energy_range_paired.csv", index=False)
        n_hold = sum(v["holds"] for v in prim.values())
        result.update(status="EVALUATED", primary=prim, distance_evaluable=bool(audit["passed"]),
                      V6_H="PASS" if n_hold == 2 else "PARTIAL" if n_hold == 1 else "FAIL")
        write_json(OUT / "independent_results.json", result)
        log.close("completed", "results/EXP65_independent_validation/", note=f"V6-H {result['V6_H']}")
        print(json.dumps(result, indent=1, default=str))
    except BaseException as e:
        log.close("failed", note=repr(e))
        raise


if __name__ == "__main__":
    {"freeze": freeze, "evaluate": evaluate}[sys.argv[1]]()
