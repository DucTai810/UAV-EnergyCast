"""EXP77 support: causal forecast store at every valid origin (stride 1 s) for the corrected mission simulator.

For each model direction, every flight of the source validation, calibration and test splits and of the target
test split gets one file checkpoints/smart_city/forecast_store/<direction>/<flight>.npz with the forecasts of every
frozen method (energycast_smartcity.forecasters) at every origin t whose 30-s window is complete
(rows t-29..t only). The stored prediction arrays of earlier experiments exclude origins without a 60-s future,
so they cannot decide causal availability; this store has no such exclusion and reads no row after t.

Check: at the origins the earlier experiments stored (stride 5 s), the store must equal the stored ensemble
predictions (EXP53 D/E/J, EXP52 source-selected speed model, EXP61 ACEM, EXP70 RES_local) within float32
tolerance; the maximum differences are written to results/EXP77_mission_simulator_correction/forecast_store_check.json.

Usage: exp77_forecast_store.py
"""
import json
import time
from pathlib import Path

import _scpath  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_smartcity.common import RESULTS, STORE, RunLog, environment, git_state, rel, result_dir, sha256, utc_now, write_json
from energycast_smartcity.forecasters import DIRECTIONS, SOURCE, TARGET, DirectionForecasters, flight_windows
from energycast_v5.experiment_data import frames_for
from energycast_v5.motion_data import splits

OUT = result_dir("EXP77")
ROOT = STORE / "forecast_store"
TOL = 2e-3          # W and m/s; float32 batch-order differences only


def roles(direction):
    tab = splits()
    src, tgt = SOURCE[direction], TARGET[direction]
    out = []
    for split, role in (("validation", "source_validation"), ("calibration", "source_calibration"), ("test", "source_test")):
        out += [(f, role) for f in sorted(tab[(tab.dataset == src) & (tab.split == split)].flight_id)]
    out += [(f, "target_test") for f in sorted(tab[(tab.dataset == tgt) & (tab.split == "test")].flight_id)]
    return out


def check_against_history(direction, store_dir):
    """Max |store - stored ensemble| at the historical (flight, origin) pairs of every split."""
    e53 = RESULTS / "EXP53_joint_energy_motion" / direction
    e52 = RESULTS / "EXP52_speed_forecasting" / direction
    e61 = RESULTS / "EXP61_adaptive_energy_motion" / direction
    e70 = RESULTS / "EXP70_residual_forecasting" / direction
    gate_b = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"][direction]
    j = json.loads((RESULTS / "EXP53_joint_energy_motion/gates_C_D.json").read_text(encoding="utf-8"))["directions"][direction]["joint_selected"]
    truth = np.load(e53 / "truth.npz")
    res = {}
    for s in ("validation", "calibration", "source_test", "target_test"):
        fl, og = truth[f"{s}_flight_id"], truth[f"{s}_origin_s"]
        refs = {"P_D": np.load(e53 / f"pred_D_power_only_{s}.npz")["power_w_ensemble"],
                "V_E": np.load(e53 / f"pred_E_speed_only_{s}.npz")["hspeed_mps_ensemble"],
                "P_J": np.load(e53 / f"pred_{j}_{s}.npz")["power_w_ensemble"],
                "V_J": np.load(e53 / f"pred_{j}_{s}.npz")["hspeed_mps_ensemble"],
                "P_ACEM": np.load(e61 / f"pred_ACEM_G_{s}.npz")["power_w_ensemble"],
                "V_ACEM": np.load(e61 / f"pred_ACEM_G_{s}.npz")["hspeed_mps_ensemble"],
                "P_RES": np.load(e70 / f"pred_RES_local_P_{s}.npz")["power_w_ensemble"]}
        z52 = np.load(e52 / f"predictions_{s}.npz")
        assert (z52["flight_id"] == fl).all() and (z52["origin_s"] == og).all()
        refs["V_L"] = z52[gate_b["learned_candidate"]]
        r70 = np.load(e70 / f"pred_RES_local_P_{s}.npz")
        assert (r70["flight_id"] == fl).all() and (r70["origin_s"] == og).all()
        diffs = {k: 0.0 for k in refs}
        matched = 0
        for f in pd.unique(fl):
            path = store_dir / f"{f}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            pos = {int(t): i for i, t in enumerate(z["origin_s"])}
            rows = np.flatnonzero(fl == f)
            have = [(r, pos[int(og[r])]) for r in rows if int(og[r]) in pos]
            missing = len(rows) - len(have)
            if missing:
                raise AssertionError(f"{direction} {s} {f}: {missing} historical origins absent from the store")
            if not have:
                continue
            a, b = np.array([h[0] for h in have]), np.array([h[1] for h in have])
            matched += len(a)
            for k, ref in refs.items():
                diffs[k] = max(diffs[k], float(np.max(np.abs(z[k][b].astype(np.float64) - ref[a].astype(np.float64)))))
        res[s] = dict(matched_origins=matched, max_abs_difference=diffs)
    return res


def main():
    torch.set_num_threads(6)
    log = RunLog("EXP77-forecast-store", Path(__file__))
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        manifest, checks, t_all = [], {}, time.perf_counter()
        for d in DIRECTIONS:
            fc = DirectionForecasters(d)
            store_dir = ROOT / d
            store_dir.mkdir(parents=True, exist_ok=True)
            rl = roles(d)
            frames = frames_for([f for f, _ in rl])
            t0 = time.perf_counter()
            for f, role in rl:
                fr = frames[f]
                origins, x5, x3 = flight_windows(fr)
                arrays = fc.predict(x5, x3) if len(origins) else {}
                path = store_dir / f"{f}.npz"
                np.savez_compressed(path, origin_s=origins.astype(np.int32), recording_rows=np.int32(len(fr)), **arrays)
                manifest.append(dict(direction=d, flight_id=f, role=role, recording_rows=len(fr), valid_origins=len(origins),
                                     first_valid_origin_s=int(origins[0]) if len(origins) else -1, file=rel(path), sha256=sha256(path)))
            print(d, len(rl), "flights", round(time.perf_counter() - t0, 1), "s", flush=True)
            checks[d] = check_against_history(d, store_dir)
            checks[d]["model_identity"] = fc.identity
            checks[d]["exp19_interval_horizons_s"] = fc.exp19_horizons
        worst = max(v for d in DIRECTIONS for s in ("validation", "calibration", "source_test", "target_test")
                    for v in checks[d][s]["max_abs_difference"].values())
        pd.DataFrame(manifest).to_csv(OUT / "forecast_store_manifest.csv", index=False)
        write_json(OUT / "forecast_store_check.json", dict(created_utc=utc_now(), tolerance=TOL, worst_max_abs_difference=worst,
                                                           passes=bool(worst <= TOL), directions=checks, environment=environment(),
                                                           git=git_state(), seconds=time.perf_counter() - t_all))
        if worst > TOL:
            raise AssertionError(f"store differs from stored predictions by {worst}")
        log.close("completed", rel(OUT), note=f"{len(manifest)} flight files; worst difference {worst:.2e}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
