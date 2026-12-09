"""EXP51: motion data feasibility audit, coordinate-frame verification and task eligibility.

Reads EXP33 grids only (hash-checked). Writes results/EXP51_motion_audit/.
"""
import json
import subprocess
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd

from energycast_v5.common import PROJECT, RESULTS, RunLog, environment, new_result_dir, sha256, utc_now, write_json
from energycast_v5.motion_data import (CHANNELS, COMMON3, EXP33, eligibility, manifest, raw_grid, series, splits)

CFG_PATH = PROJECT / "configs/v5/EXP51_motion_audit.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
R = CFG["earth_radius_m"]


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def frame_check(dataset, g):
    """Per-second position-derived speed vs velocity-derived speed (trapezoid of the two endpoints)."""
    hs = np.sqrt(g["vx_mps"] ** 2 + g["vy_mps"] ** 2)
    dt = np.diff(g["source_time_s"])
    v_avg = 0.5 * (hs[1:] + hs[:-1])
    out = {}
    if dataset == "AMOVFLY":
        step = np.hypot(np.diff(g["local_x_m"]), np.diff(g["local_y_m"]))
        out["local_metres"] = step
        out["geodetic"] = haversine(g["latitude_deg"][:-1], g["longitude_deg"][:-1], g["latitude_deg"][1:], g["longitude_deg"][1:])
    else:
        lat, lon = g["local_y_m"], g["local_x_m"]
        plausible = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
        geo = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
        geo[~(plausible[1:] & plausible[:-1])] = np.nan
        out["geodetic"] = geo
    dz = np.diff(g["local_z_m"])
    vz_avg = 0.5 * (g["vz_mps"][1:] + g["vz_mps"][:-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        speeds = {k: v / dt for k, v in out.items()}
        dzdt = dz / dt
    return hs, v_avg, dt, speeds, dzdt, vz_avg


def main():
    log = RunLog("EXP51", Path(__file__))
    root = new_result_dir("EXP51_motion_audit")
    try:
        commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(CFG_PATH)], cwd=PROJECT.parent,
                                capture_output=True, text=True).stdout.strip()
        write_json(root / "protocol.json", dict(created_utc=utc_now(), config=CFG, config_sha256=sha256(CFG_PATH),
                                                config_commit=commit, script_sha256=sha256(Path(__file__)),
                                                motion_data_sha256=sha256(PROJECT / "src/energycast_v5/motion_data.py"),
                                                environment=environment()))
        table = splits()
        q = pd.read_csv(EXP33 / "flight_quality_and_motion.csv").set_index("flight_id")
        move = CFG["moving_threshold_mps"]
        pooled = {d: dict(v=[], pos={}, dzdt=[], vz=[]) for d in ("AMOVFLY", "M100D")}
        flight_rows, frame_rows = [], []
        frames = {}
        for row in table.itertuples():
            d, f = row.dataset, row.flight_id
            g = raw_grid(f)
            hs, v_avg, dt, speeds, dzdt, vz_avg = frame_check(d, g)
            ok_dt = (dt > 0.5) & (dt < 1.5)
            moving = (v_avg >= move) & ok_dt
            rec = dict(dataset=d, flight_id=f, uav_id=row.uav_id, scenario=row.scenario, split=row.split)
            for name, s in speeds.items():
                m = moving & np.isfinite(s) & np.isfinite(v_avg)
                pooled[d]["pos"].setdefault(name, []).append(s[m])
                rec[f"{name}_moving_seconds"] = int(m.sum())
                rec[f"{name}_path_ratio"] = float(np.sum(s[m] * dt[m]) / np.sum(v_avg[m] * dt[m])) if m.sum() >= 10 else np.nan
            mv = moving & np.isfinite(v_avg)
            pooled[d]["v"].append(v_avg[mv])
            vm = ok_dt & (np.abs(dzdt) >= 0.3) & np.isfinite(vz_avg)
            pooled[d]["dzdt"].append(dzdt[vm]); pooled[d]["vz"].append(vz_avg[vm])
            frame_rows.append(rec)
            frames[f] = (d, row.split, g, hs)
        # Vertical sign per dataset, then canonical series and eligibility.
        sign = {}
        for d, p in pooled.items():
            dz, vz = np.concatenate(p["dzdt"]), np.concatenate(p["vz"])
            r_vz = float(np.corrcoef(dz, vz)[0, 1]) if len(dz) > 10 else np.nan
            resolved = bool(np.isfinite(r_vz) and abs(r_vz) >= 0.5)
            sign[d] = dict(r=r_vz, n_seconds=int(len(dz)), resolved=resolved, vz_sign=float(np.sign(r_vz)) if resolved else None)
        # Pearson per dataset and source, on exactly matched seconds.
        corr_rows = []
        for d in ("AMOVFLY", "M100D"):
            names = list(pooled[d]["pos"].keys())
            for name in names:
                xs, ys = [], []
                for f, (dd, split, g, hs) in frames.items():
                    if dd != d:
                        continue
                    _, v_avg, dt, speeds, _, _ = frame_check(d, g)
                    s = speeds[name]
                    m = (v_avg >= move) & (dt > 0.5) & (dt < 1.5) & np.isfinite(s) & np.isfinite(v_avg)
                    xs.append(v_avg[m]); ys.append(s[m])
                x, y = np.concatenate(xs), np.concatenate(ys)
                fr = pd.DataFrame(frame_rows)
                ratios = fr[(fr.dataset == d)][f"{name}_path_ratio"].dropna()
                corr_rows.append(dict(dataset=d, position_source=name, moving_seconds=int(len(x)),
                                      pearson_r=float(np.corrcoef(x, y)[0, 1]),
                                      median_second_ratio=float(np.median(y / x)),
                                      flights_with_ratio=int(len(ratios)),
                                      median_flight_path_ratio=float(ratios.median()),
                                      q25_flight_path_ratio=float(ratios.quantile(.25)),
                                      q75_flight_path_ratio=float(ratios.quantile(.75)),
                                      flights_ratio_in_0p9_1p1=int(ratios.between(0.9, 1.1).sum())))
        frame_df = pd.DataFrame(corr_rows)
        frame_df.to_csv(root / "coordinate_frame_verification.csv", index=False)
        pd.DataFrame(frame_rows).to_csv(root / "coordinate_frame_per_flight.csv", index=False)
        write_json(root / "vertical_sign.json", sign)

        # Flight-level motion statistics and eligibility.
        stats, elig_rows, origin_rows = [], [], []
        for f, (d, split, g, hs) in frames.items():
            s = series(f, vz_sign=sign[d]["vz_sign"] or 1.0, verify=False)
            if not sign[d]["resolved"]:
                s["vspeed_up_mps"] = s["vspeed_up_mps"].abs()
            v = s.hspeed_mps.to_numpy(float)
            a = s.haccel_mps2.to_numpy(float)
            fin = np.isfinite(v)
            below = np.r_[(v < CFG["hover_run"]["speed_below_mps"]) & fin, False]
            runs, count = 0, 0
            for b in below:
                if b:
                    count += 1
                else:
                    runs += count if count >= CFG["hover_run"]["minimum_seconds"] else 0
                    count = 0
            e = eligibility(s)
            rec = dict(dataset=d, flight_id=f, split=split, seconds=len(s),
                       native_median_hz=float(q.loc[f, "native_median_hz"]) if f in q.index else np.nan,
                       power_missing_fraction=float(np.mean(~np.isfinite(s.power_w))),
                       hspeed_missing_fraction=float(np.mean(~fin)),
                       both_missing_fraction=float(np.mean(~np.isfinite(s.power_w) & ~fin)),
                       hspeed_mean=float(np.nanmean(v)), hspeed_median=float(np.nanmedian(v)),
                       hspeed_p95=float(np.nanquantile(v, .95)), hspeed_max=float(np.nanmax(v)),
                       haccel_abs_median=float(np.nanmedian(np.abs(a))), haccel_abs_p95=float(np.nanquantile(np.abs(a), .95)),
                       near_zero_0p1_fraction=float(np.mean(v[fin] < 0.1)), near_zero_0p5_fraction=float(np.mean(v[fin] < 0.5)),
                       hover_run_fraction=float(runs / max(fin.sum(), 1)),
                       velocity_path_m=float(np.nansum(v)), power_mean_w=float(np.nanmean(s.power_w)),
                       max_staleness_s=float(np.nanmax(g["time_s"] - g["source_time_s"])))
            for task in ("power_task", "speed_task", "joint_task", "distance_task", "threshold_task"):
                rec[task + "_origins"] = int(e[task].sum())
            stats.append(rec)
            keep = e[e.power_task | e.joint_task]
            for r in keep.itertuples():
                origin_rows.append((d, f, split, int(r.origin_s), bool(r.power_task), bool(r.speed_task),
                                    bool(r.joint_task), bool(r.threshold_task)))
        st = pd.DataFrame(stats)
        st.to_csv(root / "flight_motion_statistics.csv", index=False)
        pd.DataFrame(origin_rows, columns=["dataset", "flight_id", "split", "origin_s", "power_task", "speed_task",
                                           "joint_task", "threshold_task"]).to_csv(root / "motion_eligibility_origins.csv.gz", index=False)
        for (d, split), g in st.groupby(["dataset", "split"]):
            for task in ("power_task", "speed_task", "joint_task", "distance_task", "threshold_task"):
                col = task + "_origins"
                elig_rows.append(dict(dataset=d, split=split, task=task, flights_total=len(g),
                                      flights_with_origins=int((g[col] > 0).sum()), origins=int(g[col].sum())))
        el = pd.DataFrame(elig_rows)
        el.to_csv(root / "motion_eligibility_manifest.csv", index=False)

        # Matched-origin check against the frozen EXP24 test predictions.
        match_rows = []
        for direction, (src, tgt) in {"AMOVFLY_to_MDFA": ("AMOVFLY", "M100D"), "MDFA_to_AMOVFLY": ("M100D", "AMOVFLY")}.items():
            for split, ds in (("source_test", src), ("target_test", tgt)):
                path = RESULTS / f"EXP24_strong_baselines_v1/{direction}/{split}_predictions.npz"
                with np.load(path) as z:
                    fid, org, truth = z["flight_id"], z["origin_s"].astype(int), z["truth_power_w"]
                og = pd.read_csv(root / "motion_eligibility_origins.csv.gz")
                og = og[og.dataset == ds].set_index(["flight_id", "origin_s"])
                keys = list(zip(fid, org))
                present = np.array([k in og.index for k in keys])
                ptask = np.array([bool(og.loc[k, "power_task"]) if p else False for k, p in zip(keys, present)])
                jtask = np.array([bool(og.loc[k, "joint_task"]) if p else False for k, p in zip(keys, present)])
                max_diff = 0.0
                for f in np.unique(fid):
                    s = series(f, verify=False).power_w.to_numpy(float)
                    i = np.flatnonzero(fid == f)
                    idx = org[i][:, None] + np.arange(1, 61)[None]
                    max_diff = max(max_diff, float(np.nanmax(np.abs(s[idx] - truth[i]))))
                v5_power = og[og.power_task].reset_index()
                v5_power = v5_power[v5_power.flight_id.isin(np.unique(fid))]
                match_rows.append(dict(direction=direction, split=split, dataset=ds, exp24_origins=len(keys),
                                       exp24_flights=int(len(np.unique(fid))),
                                       reproduced_by_v5_power_rule=int(ptask.sum()),
                                       v5_power_rule_origins_same_flights=int(len(v5_power)),
                                       retained_under_joint_rule=int(jtask.sum()),
                                       max_abs_power_truth_difference_w=max_diff))
        mt = pd.DataFrame(match_rows)
        mt.to_csv(root / "exp24_origin_match.csv", index=False)

        # Capability matrix and measured/derived/simulated registry.
        cap = []
        for d in ("AMOVFLY", "M100D"):
            fr = frame_df[frame_df.dataset == d]
            vel_ok = float(1 - st[st.dataset == d].hspeed_missing_fraction.mean())
            for var, unit, status, use in [
                ("timestamp", "s", "measured", "grid construction"),
                ("electrical power", "W", "measured (V x I)" if d == "AMOVFLY" else "measured (author-supplied power column)", "input and target"),
                ("horizontal velocity components", "m/s", "measured", "horizontal ground speed target"),
                ("vertical velocity", "m/s", "measured", "input (sign-harmonised)" if sign[d]["resolved"] else "input as |vz|"),
                ("3-D speed norm", "m/s", "derived", "input of frozen V4 power models only"),
                ("IMU linear acceleration", "m/s^2", "measured (norm includes gravity)", "input (norm)"),
                ("horizontal acceleration", "m/s^2", "derived (backward difference of horizontal speed)", "input"),
                ("GPS latitude/longitude", "deg", "measured" if d == "AMOVFLY" else "measured; stored by EXP33 as local_y_m/local_x_m", "frame verification only"),
                ("local X/Y position", "m", "measured" if d == "AMOVFLY" else "not available (columns hold degrees)", "frame verification only" if d == "AMOVFLY" else "none"),
                ("altitude / local Z", "m", "measured", "vertical-sign test only"),
                ("airspeed", "m/s", "not available", "none"),
                ("heading", "-", "quaternion present; convention not verified", "none"),
                ("flight mode", "-", "not recorded", "none"),
                ("battery usable energy", "Wh", "not available (simulated budgets only)", "simulated scenarios"),
            ]:
                cap.append(dict(dataset=d, variable=var, unit=unit, status=status, v5_use=use))
            cap.append(dict(dataset=d, variable="velocity available (fraction of grid seconds, mean over flights)", unit="-",
                            status=f"{vel_ok:.4f}", v5_use="Gate A criterion 1"))
        pd.DataFrame(cap).to_csv(root / "dataset_capability_matrix.csv", index=False)
        registry = pd.DataFrame([
            ("power_w", "recorded", "Electrical power at the grid second"),
            ("hspeed_mps", "derived from recorded", "sqrt(vx^2+vy^2) of the latest velocity sample"),
            ("haccel_mps2", "derived from recorded", "hspeed(t) - hspeed(t-1)"),
            ("vspeed_up_mps", "derived from recorded", "vertical velocity, sign harmonised per dataset"),
            ("accel_norm_mps2", "derived from recorded", "norm of IMU linear acceleration (includes gravity)"),
            ("future power / speed / energy / distance", "recorded future (evaluation only)", "never an input"),
            ("predicted power / speed trajectories", "predicted", "model outputs"),
            ("budget_wh, reserve, available energy", "simulated", "scenario budgets 5/10/20 Wh, 10% reserve"),
            ("missions, routes, stations, city map", "simulated", "Smart City simulation only"),
            ("synthetic motion", "simulated", "kept in separate simulation experiments; never mixed with recorded flights"),
        ], columns=["variable", "class", "definition"])
        registry.to_csv(root / "measured_vs_simulated_registry.csv", index=False)

        # Gate A (criteria locked in the config before this run).
        crit = CFG["gate_A"]["per_dataset"]
        gate = {}
        for d in ("AMOVFLY", "M100D"):
            fr = frame_df[frame_df.dataset == d]
            best = fr.sort_values("pearson_r", ascending=False).iloc[0]
            vel_ok = float(1 - st[st.dataset == d].hspeed_missing_fraction.mean())
            c1 = vel_ok >= crit["velocity_available_fraction_min"]
            c2 = bool(best.pearson_r >= crit["position_vs_velocity_pearson_min"])
            lo, hi = crit["median_flight_path_ratio_range"]
            c3 = bool(lo <= best.median_flight_path_ratio <= hi)
            gate[d] = dict(velocity_available_fraction=vel_ok, position_source=best.position_source,
                           pearson_r=float(best.pearson_r), median_flight_path_ratio=float(best.median_flight_path_ratio),
                           criteria=dict(velocity_available=bool(c1), pearson=c2, path_ratio=c3), passed=bool(c1 and c2 and c3))
        n_pass = sum(g["passed"] for g in gate.values())
        decision = "PASS" if n_pass == 2 else "PARTIAL" if n_pass == 1 else "FAIL"
        gate_out = dict(gate="A", decision=decision, per_dataset=gate, vertical_sign=sign,
                        criteria_source="configs/v5/EXP51_motion_audit.json (committed before this run)")
        write_json(root / "gate_A.json", gate_out)
        verification = dict(completed_utc=utc_now(), flights=len(frames), exp33_grids_hash_checked=len(frames),
                            exp24_origin_reproduction=mt.to_dict("records"), gate_A=decision,
                            raw_data_persisted=False, synthetic_motion_used=False)
        write_json(root / "verification.json", verification)
        log.close("completed", "results/EXP51_motion_audit/", note=f"Gate A {decision}")
        print(frame_df.to_string()); print(json.dumps(gate_out, indent=1)); print(mt.to_string()); print(el.to_string())
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
