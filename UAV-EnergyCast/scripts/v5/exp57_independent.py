"""EXP57 family 6: independent evaluation on the KIOS DJI Matrice 300 dataset (Zenodo 10.5281/zenodo.7643456, CC BY 4.0).

Two phases, run separately:
  freeze    -> results/EXP57_generalization/independent_protocol.json: models (checkpoint hashes), preprocessing
               (code hashes), motion audit, targets, metrics, exclusions, primary criterion and statistics.
               Reads no KIOS signal value at all (only the file hash).
  evaluate  -> refuses to run unless the protocol exists and every hash it recorded is unchanged; then grids the
               data with the unchanged EXP33 rule, runs the EXP51-style motion audit and vertical-sign test,
               builds EXP51 joint_task windows and scores the frozen models of both main directions.

Eligibility (rights, signals, sampling, exposure) was checked beforehand by exp57_independent_schema.py
without reading outcome values. Nothing here is used to choose or tune any model.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd

from energycast_v5.common import PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json

sys.path.insert(0, str(PROJECT / "scripts"))
from audit_range_feasibility import causal_derived           # noqa: E402  (EXP33 gridding, unchanged)
from exp51_motion_audit import frame_check                   # noqa: E402  (EXP51 position-vs-velocity check)

OUT = RESULTS / "EXP57_generalization/independent"
PROTO = RESULTS / "EXP57_generalization/independent_protocol.json"
DATA = PROJECT / "data/raw/independent/KIOS_M300_zenodo7643456/kios_drone_onboard_multimodal.csv"
ELIG = OUT / "kios_eligibility.json"
DIRECTIONS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
INCLUDE = ("SelectedMA_power", "EXP24_StandardTCN", "EXP19_frozen", "D_power_only", "J", "E_speed_only", "L", "Sstar", "Downstream")
CODE = ["scripts/v5/exp57_independent.py", "scripts/audit_range_feasibility.py", "scripts/v5/exp51_motion_audit.py",
        "src/energycast_v5/motion_data.py", "src/energycast_v5/inference.py", "src/energycast_v5/frozen_v4.py",
        "src/energycast_v5/metrics.py", "src/energycast_v5/baselines.py", "src/energycast_v5/models.py",
        "src/energycast_v5/training.py", "src/energycast_v5/common.py"]
CFG51 = json.loads((PROJECT / "configs/v5/EXP51_motion_audit.json").read_text(encoding="utf-8"))
P, V = "power_w", "hspeed_mps"
BOOT = dict(replicates=2000, seed=5701)

PROTOCOL_RULES = dict(
    dataset="KIOS 'Drone onboard multi-modal sensor dataset' (DJI Matrice 300), 7 flights, Cyprus, Dec 2022 - Feb 2023",
    grid="EXP33 causal 1 Hz rule (latest raw sample at or before each grid second, staleness 0.6 s); KIOS timestamps are integer "
         "Unix seconds with about 10 rows per second; rows are ordered by seq and the first row of each second is that second's sample",
    power="power_w = battery_voltage x battery_current of the same raw sample (W); negative power set missing (V5 series rule)",
    motion_channels="hspeed = hypot(velocity_x, velocity_y); haccel = backward difference; vspeed_up = vz_sign * velocity_z; "
                    "accel_norm = norm(linear_acceleration_x/y/z); speed3d for the V4 common-3 inputs (V5 series rule)",
    vertical_sign="sign of corr(vz, dz/dt) on seconds with |dz/dt| >= 0.3 m/s using position_z (EXP51 rule); resolved if |r| >= 0.5, "
                  "else |vz| is used (EXP51 config text)",
    motion_audit="EXP51 Gate A thresholds on KIOS: velocity available fraction >= 0.95, Pearson(geodetic speed, velocity speed) >= 0.90 "
                 "on moving seconds (>= 1 m/s), median flight path ratio in [0.90, 1.10]; position_x = longitude, position_y = latitude. "
                 "If the audit fails, distance/speed results are NOT_EVALUABLE and only power/energy are reported",
    windows="EXP51 joint_task origins: lookback 30 s, horizon 60 s, stride 5 s, complete inputs and outcomes",
    exclusions=["unit check: if the median gridded power lies outside [50, 5000] W the dataset is NOT_EVALUABLE (incompatible units)",
                "flights with no eligible origin are excluded and counted",
                "no other exclusion; no outlier removal"],
    models="frozen V5 model banks of BOTH main directions (trained on AMOVFLY and on M100D respectively), members and hashes listed below; "
           "no refit, no recalibration, no threshold change on KIOS",
    metrics="per-flight then macro-flight: cumulative energy MAE (Wh) and cumulative distance MAE (m) at 1/5/10/30/60 s, endpoint power MAE (W) "
            "and speed MAE (m/s), signed bias; 3-seed ensembles",
    primary_criterion="G3 holds only if, for BOTH source directions: (i) J 60-s distance MAE <= 0.95 x E_speed_only with paired flight "
                      "bootstrap 95% CI upper bound of (J - E) < 0, and (ii) J 60-s energy MAE <= 1.05 x D_power_only (Gate C1/D form)",
    descriptive=["J, D, E, L, Downstream, Sstar, EXP24_StandardTCN, EXP19_frozen versus Persistence speed and SelectedMA power",
                 "results by flight; 7 flights so all intervals are wide and disclosed"],
    statistics="paired flight bootstrap, 2,000 replicates, seed 5701; no multiplicity adjustment beyond reporting all comparisons",
    claims="a G3 failure is reported as such; KIOS is never pooled with exposed cohorts",
)


def _canonical(d) -> str:
    return json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)


def model_inventory(direction):
    from energycast_v5.frozen_v4 import exp24_members
    from energycast_v5.inference import V5ModelBank
    bank = V5ModelBank(direction, include=INCLUDE)
    files = []
    for name, recs in bank.records.items():
        for r in recs:
            files.append(dict(model=name, tag=r["tag"], checkpoint=r["checkpoint"], checkpoint_sha256=r["checkpoint_sha256"]))
    for m in exp24_members(direction):
        files.append(dict(model="EXP24_StandardTCN", tag=str(m.get("tag", m.get("checkpoint"))), checkpoint=m["checkpoint"],
                          checkpoint_sha256=m["checkpoint_sha256"]))
    meta = {}
    for rel in (f"results/EXP53_joint_energy_motion/{direction}/fits.csv", "results/EXP53_joint_energy_motion/gates_C_D.json",
                "results/EXP52_speed_forecasting/gate_B.json", f"results/EXP52_speed_forecasting/{direction}/models.csv",
                f"results/EXP52_speed_forecasting/{direction}/statistical_selection.json"):
        meta[rel] = sha256(PROJECT / rel)
    return dict(J_selected=bank.J, L=bank.gate_b["learned_candidate"], Downstream=bank.gate_b["downstream_speed_method"],
                Sstar=bank.gate_b["best_simple"], selected_ma_power_window_s=bank.ma_power_window,
                selected_ma_speed_window_s=bank.stat["selected_ma_window_s"], checkpoints=files, selection_files=meta)


def hashes_now():
    return dict(data_sha256=sha256(DATA), eligibility_sha256=sha256(ELIG), code={c: sha256(PROJECT / c) for c in CODE})


def freeze():
    if PROTO.exists():
        raise SystemExit("Protocol already frozen; it is never overwritten")
    elig = json.loads(ELIG.read_text(encoding="utf-8"))
    if elig["eligibility"]["decision"] != "ELIGIBLE" or elig.get("outcome_values_read"):
        raise SystemExit("KIOS not eligible")
    body = dict(created_utc=utc_now(), rules=PROTOCOL_RULES, eligibility=elig["eligibility"], source=elig["source"],
                models={d: model_inventory(d) for d in DIRECTIONS}, hashes=hashes_now(), bootstrap=BOOT,
                exp51_thresholds=CFG51["gate_A"]["per_dataset"], environment=environment(), outcome_values_read_before_freeze=False)
    body["protocol_sha256"] = hashlib.sha256(_canonical({k: v for k, v in body.items() if k != "protocol_sha256"}).encode()).hexdigest()
    write_json(PROTO, body)
    print("frozen", body["protocol_sha256"])


def verify_protocol():
    body = json.loads(PROTO.read_text(encoding="utf-8"))
    h = hashlib.sha256(_canonical({k: v for k, v in body.items() if k != "protocol_sha256"}).encode()).hexdigest()
    if h != body["protocol_sha256"]:
        raise SystemExit("Protocol file was edited after freezing")
    now = hashes_now()
    if now != body["hashes"]:
        diff = {k: (body["hashes"].get(k), now.get(k)) for k in now if body["hashes"].get(k) != now.get(k)}
        raise SystemExit(f"Frozen inputs changed since the protocol: {diff}")
    for d, inv in body["models"].items():
        for c in inv["checkpoints"]:
            if sha256(PROJECT / c["checkpoint"].replace("\\", "/")) != c["checkpoint_sha256"]:
                raise SystemExit(f"checkpoint changed: {c['checkpoint']}")
        for rel, s in inv["selection_files"].items():
            if sha256(PROJECT / rel) != s:
                raise SystemExit(f"selection file changed: {rel}")
    return body


def grids():
    raw = pd.read_csv(DATA, sep=";")
    out = {}
    for f, g in raw.groupby("flight", sort=True):
        g = g.sort_values("seq").copy()
        g["time"] = g.timestamp.astype(float) - float(g.timestamp.iloc[0])
        d = causal_derived(g.reset_index(drop=True))
        if d is None:
            continue
        d["power_w"] = d["voltage_v"] * d["current_a"]
        out[f"KIOS_M300_{int(f)}"] = d
    return out


def motion_audit(gr):
    th = CFG51["gate_A"]["per_dataset"]
    pos, vel, ratios, dz_all, vz_all, avail = [], [], [], [], [], []
    for f, g in gr.items():
        hs, v_avg, dt, speeds, dzdt, vz_avg = frame_check("M100D", g)        # geodetic branch: lat=position_y, lon=position_x
        ok = (dt > .5) & (dt < 1.5)
        moving = ok & (v_avg >= CFG51["moving_threshold_mps"]) & np.isfinite(v_avg)
        s = speeds["geodetic"]
        m = moving & np.isfinite(s)
        pos.append(s[m]); vel.append(v_avg[m])
        if m.sum() >= 10:
            ratios.append(float(np.sum(s[m] * dt[m]) / np.sum(v_avg[m] * dt[m])))
        vm = ok & (np.abs(dzdt) >= .3) & np.isfinite(vz_avg)
        dz_all.append(dzdt[vm]); vz_all.append(vz_avg[vm])
        avail.append(np.isfinite(hs))
    p, v = np.concatenate(pos), np.concatenate(vel)
    r = float(np.corrcoef(p, v)[0, 1]) if len(p) > 10 else np.nan
    dz, vz = np.concatenate(dz_all), np.concatenate(vz_all)
    r_vz = float(np.corrcoef(dz, vz)[0, 1]) if len(dz) > 10 else np.nan
    a = float(np.concatenate(avail).mean())
    pr = float(np.median(ratios)) if ratios else np.nan
    crit = dict(velocity_available=a >= th["velocity_available_fraction_min"], pearson=bool(np.isfinite(r) and r >= th["position_vs_velocity_pearson_min"]),
                path_ratio=bool(np.isfinite(pr) and th["median_flight_path_ratio_range"][0] <= pr <= th["median_flight_path_ratio_range"][1]))
    resolved = bool(np.isfinite(r_vz) and abs(r_vz) >= .5)
    return dict(velocity_available_fraction=a, pearson_r=r, moving_seconds=int(len(p)), median_flight_path_ratio=pr, flights_with_ratio=len(ratios),
                criteria=crit, passed=all(crit.values()),
                vertical_sign=dict(r=r_vz, n_seconds=int(len(dz)), resolved=resolved, vz_sign=float(np.sign(r_vz)) if resolved else None))


def series_of(g, vz_sign):
    vx, vy, vz = g["vx_mps"], g["vy_mps"], g["vz_mps"]
    hs = np.sqrt(vx ** 2 + vy ** 2)
    ha = np.r_[np.nan, np.diff(hs)]
    acc = np.sqrt(g["accel_x"] ** 2 + g["accel_y"] ** 2 + g["accel_z"] ** 2)
    vup = vz_sign * vz if vz_sign is not None else np.abs(vz)
    out = pd.DataFrame(dict(time_s=g["time_s"], power_w=g["power_w"], hspeed_mps=hs, haccel_mps2=ha, vspeed_up_mps=vup,
                            accel_norm_mps2=acc, speed3d_mps=np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)))
    out.loc[~(out.power_w >= 0), "power_w"] = np.nan
    return out.replace([np.inf, -np.inf], np.nan)


def evaluate():
    from energycast_v5.inference import V5ModelBank
    from energycast_v5.metrics import macro, paired_bootstrap, trajectory_metrics
    from energycast_v5.motion_data import task_windows
    body = verify_protocol()
    log = RunLog("EXP57-independent-KIOS", Path(__file__))
    try:
        gr = grids()
        audit = motion_audit(gr)
        frames = {f: series_of(g, audit["vertical_sign"]["vz_sign"]) for f, g in gr.items()}
        med_power = float(np.nanmedian(np.concatenate([fr.power_w.to_numpy(float) for fr in frames.values()])))
        quality = pd.DataFrame([dict(flight_id=f, seconds=len(fr), power_missing=float(fr.power_w.isna().mean()),
                                     hspeed_missing=float(fr.hspeed_mps.isna().mean()), mean_power_w=float(fr.power_w.mean()),
                                     mean_hspeed_mps=float(fr.hspeed_mps.mean())) for f, fr in frames.items()])
        quality.to_csv(OUT / "kios_flight_quality.csv", index=False)
        result = dict(created_utc=utc_now(), protocol_sha256=body["protocol_sha256"], motion_audit=audit, median_power_w=med_power)
        if not 50 <= med_power <= 5000:
            result.update(status="NOT_EVALUABLE", reason="unit check failed (median power outside [50, 5000] W)")
            write_json(OUT / "independent_results.json", result)
            log.close("completed", "results/EXP57_generalization/independent/", note="KIOS NOT_EVALUABLE")
            return
        w = task_windows(frames, "joint_task")
        kept = sorted(set(w.flight_id))
        result.update(flights_with_origins=len(kept), flights_excluded=sorted(set(frames) - set(kept)), origins=int(len(w.origin_s)))
        rows, g3 = [], {}
        for d in DIRECTIONS:
            bank = V5ModelBank(d, include=INCLUDE)
            pr = bank.predict(w.x, w.x_common3)
            for name, arr in pr["power"].items():
                rows.append(trajectory_metrics(arr, w.power, w.flight_id, True, "m").assign(direction=d, model=name, target=P))
            for name, arr in pr["speed"].items():
                rows.append(trajectory_metrics(arr, w.speed, w.flight_id, False, "m").assign(direction=d, model=name, target=V))
        ft = pd.concat(rows, ignore_index=True)
        ft.to_csv(OUT / "kios_flight_metrics.csv.gz", index=False)
        mac = macro(ft, ["direction", "model", "target", "horizon_s"], ["m_end_mae", "m_cum_mae", "m_cum_bias"])
        mac.to_csv(OUT / "kios_metrics_macro_flight.csv", index=False)

        def s60(d, model, target):
            x = ft[(ft.direction == d) & (ft.model == model) & (ft.target == target) & (ft.horizon_s == 60)]
            return x.set_index("flight_id")["m_cum_mae"]

        comps = []
        pairs = [("J_speed", "E_speed_only", V), ("J_speed", "Observed", V), ("E_speed_only", "Observed", V), ("L", "Observed", V),
                 ("Downstream", "Observed", V), ("J_power", "D_power_only", P), ("D_power_only", "SelectedMA_power", P),
                 ("J_power", "SelectedMA_power", P), ("EXP24_StandardTCN", "SelectedMA_power", P), ("EXP19_frozen", "SelectedMA_power", P)]
        for d in DIRECTIONS:
            for a, b, t in pairs:
                bs = paired_bootstrap(s60(d, a, t), s60(d, b, t), BOOT["replicates"], BOOT["seed"])
                comps.append(dict(direction=d, model=a, reference=b, target=t, quantity="energy_wh" if t == P else "distance_m", **bs))
            jd, ed = s60(d, "J_speed", V), s60(d, "E_speed_only", V)
            je, de = s60(d, "J_power", P), s60(d, "D_power_only", P)
            bs = paired_bootstrap(jd, ed, BOOT["replicates"], BOOT["seed"])
            g3[d] = dict(distance_ratio=float(jd.mean() / ed.mean()), distance_ci95_high=bs["ci95_high"], energy_ratio=float(je.mean() / de.mean()),
                         distance_ok=bool(audit["passed"] and jd.mean() <= .95 * ed.mean() and bs["ci95_high"] < 0),
                         energy_ok=bool(je.mean() <= 1.05 * de.mean()))
            g3[d]["holds"] = g3[d]["distance_ok"] and g3[d]["energy_ok"]
        pd.DataFrame(comps).to_csv(OUT / "kios_paired_flight_bootstrap.csv", index=False)
        result.update(status="EVALUATED", G3=dict(per_direction=g3, holds=all(v["holds"] for v in g3.values())),
                      distance_evaluable=bool(audit["passed"]))
        write_json(OUT / "independent_results.json", result)
        log.close("completed", "results/EXP57_generalization/independent/", note=f"G3 holds={result['G3']['holds']}")
        print(json.dumps(result, indent=1, default=str))
    except Exception as e:
        log.close("failed", note=repr(e))
        raise


if __name__ == "__main__":
    {"freeze": freeze, "evaluate": evaluate}[sys.argv[1]]()
