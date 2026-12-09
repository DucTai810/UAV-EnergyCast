"""EXP53/EXP54 fitting for one direction (resumable): CEM-Net, matched single-task encoders,
parameter-matched controls and ablations. Usage: exp53_fit.py <direction> [job ...]

Source train fits, source validation selects. Predictions for every split are stored;
metrics are computed by exp53_evaluate.py after Gates C and D are written.
"""
import json
import sys
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_v5.common import PROJECT, RESULTS, RunLog, environment, sha256, utc_now, write_json
from energycast_v5.experiment_data import direction_data, select_channels
from energycast_v5.models import V5Forecaster, parameter_count
from energycast_v5.training import fit_neural, latency_ms, load_neural, predict, source_statistics

CFG_PATH = PROJECT / "configs/v5/EXP53_54_joint_energy_motion.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
BUDGET = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
ROOT = RESULTS / "EXP53_joint_energy_motion"
P, V = "power_w", "hspeed_mps"
FULL = tuple(CFG["matched_inputs"])
NOPOWER = tuple(CFG["ablations_EXP54"]["E_without_power_input"]["inputs"])
NOMOTION = tuple(CFG["ablations_EXP54"]["D_without_motion_input"]["inputs"])
EVAL = ("validation", "calibration", "source_test", "target_test")


def lam(d):
    return ({P: d.get("P", 0), V: d.get("v", 0)}, {P: d.get("E", 0), V: d.get("D", 0)})


def width_match(target_params, builder, lo=8, hi=64):
    best = min(range(lo, hi + 1), key=lambda w: abs(builder(w) - target_params))
    return best, builder(best)


def count(targets, inputs, width):
    return parameter_count(V5Forecaster("StandardTCN", inputs, targets, np.ones(len(inputs)), width=width))


def jobs():
    g24 = count((P, V), FULL, 24)
    single24 = count((P,), FULL, 24) + count((V,), FULL, 24)
    wh, _ = width_match(g24, lambda w: count((P,), FULL, w) + count((V,), FULL, w))
    wg, _ = width_match(single24, lambda w: count((P, V), FULL, w))
    j = {
        "D_power_only": dict(targets=(P,), inputs=FULL, weights=[dict(P=1, E=1)], width=24, sel={P: 1.0}),
        "E_speed_only": dict(targets=(V,), inputs=FULL, weights=[dict(v=1, D=1)], width=24, sel={V: 1.0}),
        "F_joint_pointwise": dict(targets=(P, V), inputs=FULL, weights=[dict(P=1, v=1)], width=24, sel={P: .5, V: .5}),
        "G_joint_integrated": dict(targets=(P, V), inputs=FULL, width=24, sel={P: .5, V: .5},
                                   weights=[dict(P=1, v=1, E=1, D=1)] + CFG["controls"]["G_joint_integrated"]["bounded_weight_alternatives"]),
        "H_power_member": dict(targets=(P,), inputs=FULL, weights=[dict(P=1, E=1)], width=wh, sel={P: 1.0}),
        "H_speed_member": dict(targets=(V,), inputs=FULL, weights=[dict(v=1, D=1)], width=wh, sel={V: 1.0}),
        "G_no_energy_loss": dict(targets=(P, V), inputs=FULL, weights=[dict(P=1, v=1, D=1)], width=24, sel={P: .5, V: .5}),
        "G_no_distance_loss": dict(targets=(P, V), inputs=FULL, weights=[dict(P=1, v=1, E=1)], width=24, sel={P: .5, V: .5}),
        "G_capacity_matched": dict(targets=(P, V), inputs=FULL, weights=[dict(P=1, v=1, E=1, D=1)], width=wg, sel={P: .5, V: .5}),
        "E_without_power_input": dict(targets=(V,), inputs=NOPOWER, weights=[dict(v=1, D=1)], width=24, sel={V: 1.0}),
        "D_without_motion_input": dict(targets=(P,), inputs=NOMOTION, weights=[dict(P=1, E=1)], width=24, sel={P: 1.0}),
    }
    sizes = dict(G24=g24, single24=single24, H_width=wh, H_params=count((P,), FULL, wh) + count((V,), FULL, wh),
                 G_capacity_width=wg, G_capacity_params=count((P, V), FULL, wg))
    return j, sizes


def main(direction, only=None):
    torch.set_num_threads(CFG["torch_threads"])
    torch.use_deterministic_algorithms(True)
    log = RunLog(f"EXP53-fit-{direction}" + (f"-{'+'.join(only)}" if only else ""), Path(__file__))
    out = ROOT / direction
    ck = PROJECT / "checkpoints/v5/EXP53_joint_energy_motion" / direction
    out.mkdir(parents=True, exist_ok=True)
    try:
        if not (ROOT / "protocol.json").exists():
            write_json(ROOT / "protocol.json", dict(created_utc=utc_now(), config=CFG, config_sha256=sha256(CFG_PATH),
                                                    environment=environment()))
        data = direction_data(direction, BUDGET["train_window_cap"], BUDGET["window_cap_seed"])
        tr, va = data["train"], data["validation"]
        job_table, sizes = jobs()
        write_json(out / "capacity_matching.json", sizes)
        records = []
        for name, job in job_table.items():
            if only and name not in only:
                continue
            inputs, targets = job["inputs"], job["targets"]
            xtr, xva = select_channels(tr.x, inputs), select_channels(va.x, inputs)
            ytr = {P: tr.power, V: tr.speed}
            stats = source_statistics(xtr, {t: ytr[t] for t in targets}, inputs, BUDGET["horizons_s"], BUDGET["floor_minimum"])
            train = dict(x=xtr, y={t: ytr[t] for t in targets}, flight_id=tr.flight_id)
            val = dict(x=xva, y={t: {P: va.power, V: va.speed}[t] for t in targets}, flight_id=va.flight_id)
            tuned = []
            for wi, w in enumerate(job["weights"]):
                pw, iw = lam(w)
                for lr in BUDGET["learning_rates"]:
                    tag = f"{name}_w{wi}_lr{lr}_seed42"
                    rec = fit_neural(tag, ck, "StandardTCN", inputs, targets, stats, train, val, BUDGET, 42, lr,
                                     pw, iw, job["sel"], width=job["width"])
                    tuned.append(dict(job=name, weight_index=wi, weights=json.dumps(w), lr=lr, rec=rec))
                    print(f"{direction} {tag}: {rec['source_validation_score']:.4f} ({rec['training_seconds']:.0f}s)", flush=True)
            best = min(tuned, key=lambda t: t["rec"]["source_validation_score"])
            members = [best["rec"]]
            pw, iw = lam(json.loads(best["weights"]))
            for seed in CFG["seeds"][1:]:
                tag = f"{name}_w{best['weight_index']}_lr{best['lr']}_seed{seed}"
                members.append(fit_neural(tag, ck, "StandardTCN", inputs, targets, stats, train, val, BUDGET, seed, best["lr"],
                                          pw, iw, job["sel"], width=job["width"]))
            preds = {s: {} for s in EVAL}
            lats = []
            for rec in members:
                model = load_neural(rec)
                seed = rec["options"]["seed"]
                for s in EVAL:
                    p = predict(model, select_channels(data[s].x, inputs))
                    for t in targets:
                        preds[s][f"{t}_seed{seed}"] = p[t]
                lats.append(latency_ms(lambda x, m=model: predict(m, x), xva))
            for s in EVAL:
                for t in targets:
                    preds[s][f"{t}_ensemble"] = np.mean([preds[s][f"{t}_seed{r['options']['seed']}"] for r in members], axis=0).astype(np.float32)
                np.savez_compressed(out / f"pred_{name}_{s}.npz", **preds[s])
            for t in tuned:
                records.append(dict(job=name, role="tuning", tag=t["rec"]["tag"], weights=t["weights"], lr=t["lr"],
                                    seed=42, score=t["rec"]["source_validation_score"], parameters=t["rec"]["parameters"],
                                    width=job["width"], selected_update=t["rec"]["selected_update"],
                                    completed_updates=t["rec"]["completed_updates"], training_seconds=t["rec"]["training_seconds"],
                                    checkpoint_sha256=t["rec"]["checkpoint_sha256"]))
            for rec, lat in zip(members, lats):
                records.append(dict(job=name, role="member", tag=rec["tag"], weights=best["weights"], lr=best["lr"],
                                    seed=rec["options"]["seed"], score=rec["source_validation_score"], parameters=rec["parameters"],
                                    width=job["width"], selected_update=rec["selected_update"], completed_updates=rec["completed_updates"],
                                    training_seconds=rec["training_seconds"], checkpoint_sha256=rec["checkpoint_sha256"],
                                    latency_p50_ms=lat["p50_ms"], latency_p95_ms=lat["p95_ms"]))
            pd.DataFrame(records).to_csv(out / (f"fits_{'_'.join(only)}.csv" if only else "fits.csv"), index=False)
        np.savez_compressed(out / "truth.npz", **{f"{s}_{k}": getattr(data[s], k) for s in EVAL
                                                   for k in ("flight_id", "origin_s", "power", "speed")},
                            **{f"{s}_current_speed": data[s].x[:, -1, 1] for s in EVAL})
        log.close("completed", f"results/EXP53_joint_energy_motion/{direction}/", note=f"{len(records)} fit records")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
