"""EXP61 (ACEM-Net and sharing controls) and EXP62 (regime-aware speed candidates) fitting for one direction.
Resumable. Usage: exp61_62_fit.py <direction> [job ...]

Source train fits, source validation selects (configs/v6/EXP61_acem_net.json, EXP62_regime_aware.json). Predictions
for every split are stored, but no calibration or test metric is computed here; exp61_62_evaluate.py writes the
source-selection lock and the gate inputs from source validation before it scores anything else.
"""
import json
import sys
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.training import source_statistics
from energycast_v6.common import CHECKPOINTS, CONFIGS, PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json
from energycast_v6.models import DualEncoderForecaster, parameter_count
from energycast_v6.regimes import feature_stats, regime_labels, standardised
from energycast_v6.training import fit, load, predict, regime_balanced_weights

C61 = json.loads((CONFIGS / "EXP61_acem_net.json").read_text(encoding="utf-8"))
C62 = json.loads((CONFIGS / "EXP62_regime_aware.json").read_text(encoding="utf-8"))
B52 = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
E53 = RESULTS / "EXP53_joint_energy_motion"
P, V = "power_w", "hspeed_mps"
FULL = tuple(C61["inputs"])
SPLITS = ("validation", "calibration", "source_test", "target_test")
TARGET_FOR = {"ACEM_G": "EXP61", "ACEM_noR": "EXP61", "Fixed_fusion": "EXP61", "Partial_sharing": "EXP61",
              "R1_regime_conditioned": "EXP62", "R2_regime_balanced": "EXP62"}
FOLDER = {"EXP61": "EXP61_adaptive_energy_motion", "EXP62": "EXP62_regime_aware_forecasting"}
D_PLUS_E = 31704   # D_power_only + E_speed_only at width 24 (EXP54 capacity_matching.csv single24)


def closest_width(builder, target=D_PLUS_E, lo=8, hi=64):
    w = min(range(lo, hi + 1), key=lambda k: abs(builder(k) - target))
    return w, builder(w)


def job_table():
    ones = np.ones(len(FULL))
    acem = lambda w: parameter_count(DualEncoderForecaster(FULL, ones, width=w, fusion="gated", regime_dim=10))
    part = lambda w: parameter_count(DualEncoderForecaster(FULL, ones, width=w, fusion="none", shared_blocks=2))
    w_a, n_a = closest_width(acem)
    w_s, n_s = closest_width(part)
    both = dict(targets=[P, V], pw={P: 1, V: 1}, iw={P: 1, V: 1}, sel={P: .5, V: .5})
    speed = dict(targets=[V], pw={V: 1}, iw={V: 1}, sel={V: 1.0})
    jobs = {
        "ACEM_G": dict(kind="DualEncoder", width=w_a, fusion="gated", regime_dim=10, shared_blocks=0, regime=True, balanced=False, **both),
        "ACEM_noR": dict(kind="DualEncoder", width=w_a, fusion="gated", regime_dim=0, shared_blocks=0, regime=False, balanced=False, **both),
        "Fixed_fusion": dict(kind="DualEncoder", width=w_a, fusion="fixed", regime_dim=0, shared_blocks=0, regime=False, balanced=False, **both),
        "Partial_sharing": dict(kind="DualEncoder", width=w_s, fusion="none", regime_dim=0, shared_blocks=2, regime=False, balanced=False, **both),
        "R1_regime_conditioned": dict(kind="RegimeConditioned", width=24, regime_dim=10, regime=True, balanced=False, **speed),
        "R2_regime_balanced": dict(kind="V5Forecaster", width=24, regime=False, balanced=True, **speed),
    }
    sizes = dict(D_plus_E_width24=D_PLUS_E, w_A=w_a, ACEM_G_parameters=n_a, w_S=w_s, Partial_sharing_parameters=n_s)
    return jobs, sizes


def options_of(job):
    keys = ("kind", "width", "fusion", "regime_dim", "shared_blocks")
    return dict({k: job[k] for k in keys if k in job}, channels=list(FULL), targets=list(job["targets"]))


def main(direction, only=None):
    torch.set_num_threads(C61["torch_threads"])
    torch.use_deterministic_algorithms(True)
    log = RunLog(f"EXP61_62-fit-{direction}" + (f"-{'+'.join(only)}" if only else ""), Path(__file__))
    try:
        data = direction_data(direction, B52["train_window_cap"], B52["window_cap_seed"])
        t53 = np.load(E53 / direction / "truth.npz")
        for s in SPLITS:
            assert (data[s].flight_id == t53[f"{s}_flight_id"]).all() and (data[s].origin_s == t53[f"{s}_origin_s"]).all(), \
                "V6 windows differ from the V5 EXP53 origins"
        tr, va = data["train"], data["validation"]
        rstats = feature_stats(tr.x)
        r = {s: standardised(data[s].x, rstats) for s in ("train",) + SPLITS}
        balanced = regime_balanced_weights(regime_labels(tr.x), exponent=.5)
        xtr = select_channels(tr.x, FULL)
        ytr = {P: tr.power, V: tr.speed}
        jobs, sizes = job_table()
        for exp in ("EXP61", "EXP62"):
            out = RESULTS / FOLDER[exp] / direction
            out.mkdir(parents=True, exist_ok=True)
            cfg_path = CONFIGS / ("EXP61_acem_net.json" if exp == "EXP61" else "EXP62_regime_aware.json")
            if not (out / "protocol.json").exists():
                write_json(out / "protocol.json", dict(created_utc=utc_now(), config=json.loads(cfg_path.read_text(encoding="utf-8")),
                                                       config_sha256=sha256(cfg_path), protocol_sha256=sha256(CONFIGS / "V6_protocol.json"),
                                                       gates_sha256=sha256(CONFIGS / "V6_gates.json"), environment=environment(),
                                                       capacity=sizes, regime_feature_stats=rstats))
        for name, job in jobs.items():
            if only and name not in only:
                continue
            exp = TARGET_FOR[name]
            out = RESULTS / FOLDER[exp] / direction
            ck = CHECKPOINTS / FOLDER[exp] / direction
            targets = tuple(job["targets"])
            stats = source_statistics(xtr, {t: ytr[t] for t in targets}, FULL, B52["horizons_s"], B52["floor_minimum"])
            train = dict(x=xtr, y={t: ytr[t] for t in targets}, flight_id=tr.flight_id, r=r["train"] if job["regime"] else None)
            val = dict(x=select_channels(va.x, FULL), y={t: {P: va.power, V: va.speed}[t] for t in targets}, flight_id=va.flight_id,
                       r=r["validation"] if job["regime"] else None)
            sw = balanced if job["balanced"] else None
            opts = options_of(job)
            tuned = []
            for lr in B52["learning_rates"]:
                rec = fit(f"{name}_lr{lr}_seed42", ck, opts, stats, train, val, B52, 42, lr, job["pw"], job["iw"], job["sel"], sample_weights=sw)
                tuned.append(rec)
                print(f"{direction} {rec['tag']}: {rec['source_validation_score']:.4f} ({rec['training_seconds']:.0f}s)", flush=True)
            best = min(tuned, key=lambda x: x["source_validation_score"])
            lr = best["options"]["learning_rate"]
            members = [best] + [fit(f"{name}_lr{lr}_seed{s}", ck, opts, stats, train, val, B52, s, lr, job["pw"], job["iw"], job["sel"],
                                    sample_weights=sw) for s in (43, 44)]
            preds = {s: {} for s in SPLITS}
            for rec in members:
                model = load(rec)
                seed = rec["options"]["seed"]
                for s in SPLITS:
                    p = predict(model, select_channels(data[s].x, FULL), r[s] if job["regime"] else None, with_gates=True)
                    for t in targets:
                        preds[s][f"{t}_seed{seed}"] = p[t]
                    if p.get("_gates") is not None:
                        preds[s][f"gates_seed{seed}"] = p["_gates"].astype(np.float32)
            for s in SPLITS:
                for t in targets:
                    preds[s][f"{t}_ensemble"] = np.mean([preds[s][f"{t}_seed{m['options']['seed']}"] for m in members], 0).astype(np.float32)
                np.savez_compressed(out / f"pred_{name}_{s}.npz", flight_id=data[s].flight_id, origin_s=data[s].origin_s, **preds[s])
            rows = [dict(job=name, role="tuning", tag=x["tag"], lr=x["options"]["learning_rate"], seed=42, score=x["source_validation_score"],
                         parameters=x["parameters"], width=job["width"], selected_update=x["selected_update"],
                         completed_updates=x["completed_updates"], stop_reason=x["stop_reason"], training_seconds=x["training_seconds"],
                         checkpoint_sha256=x["checkpoint_sha256"]) for x in tuned]
            rows += [dict(job=name, role="member", tag=x["tag"], lr=lr, seed=x["options"]["seed"], score=x["source_validation_score"],
                          parameters=x["parameters"], width=job["width"], selected_update=x["selected_update"],
                          completed_updates=x["completed_updates"], stop_reason=x["stop_reason"], training_seconds=x["training_seconds"],
                          checkpoint_sha256=x["checkpoint_sha256"]) for x in members]
            pd.DataFrame(rows).to_csv(out / f"fits_{name}.csv", index=False)
        log.close("completed", f"results/EXP61_adaptive_energy_motion/{direction}/; results/EXP62_regime_aware_forecasting/{direction}/",
                  note=",".join(only) if only else "all jobs")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
