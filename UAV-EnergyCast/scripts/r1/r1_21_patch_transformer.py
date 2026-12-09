"""R1 revision, Phase 3 (WP3.2 item 1): PatchTST under configs/r1/R1_baselines.json, version 3, approved by Hoang Duc Tai on
2026-12-08.

    .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_21_patch_transformer.py pilot
    .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_21_patch_transformer.py grid
    .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_21_patch_transformer.py evaluate
    (child process: ... r1_21_patch_transformer.py fit <direction> <target> <patch> <stride> <lr> <seed>)

pilot     three grid fits started at the same time as three processes of three PyTorch threads, as in the real run
          (amendment 3): AMOVFLY_to_M100D power_w, AMOVFLY_to_M100D hspeed_mps and M100D_to_AMOVFLY power_w, patch 6/3,
          learning rate 1e-3, seed 42. Projection for the 24 fits = 8 rounds x the longest pilot wall time (wall clock,
          measured by the parent process). Budget 6 h. The pilot fits are grid fits and are kept.
grid      only if the pilot projection is within the budget: the other 13 seed-42 grid fits, three at a time; the grid point
          with the lowest source-validation selection score per direction and target; seeds 43 and 44 of that point.
evaluate  predictions of the three members on source validation, source test and the other dataset's test; the 3-seed
          ensemble; metrics at 1/5/10/30/60 s; 60-s paired comparisons (energy: against the source-selected MA and
          Power-TCN; path length: against the source-selected MA and Speed-TCN; flight bootstrap, 2,000 replicates, seed
          1801; descriptive, outside the Holm families); every reference checked against the stored table first.

Training: energycast_v5.training.fit_neural, unchanged (losses, budget, early stopping, learning-rate decay and the
source-validation selection score of Power-TCN and Speed-TCN; configs/v5/EXP52_speed_forecasting.json). Only the name of its
model constructor is rebound, in this process, to a factory that builds the PatchTST model below; no file of energycast_v5 is
changed. Model (Nie et al., ICLR 2023, written here from the paper; not the authors' code): per-window instance
normalisation of each channel (mean and standard deviation with the channel floor, as the existing forecasters), the window
padded at its end with the last value repeated `stride` times and cut into patches, a linear patch embedding and a learned
positional embedding shared by the channels, a channel-independent transformer encoder (d_model 32, 4 heads, 2 layers,
feedforward 64, dropout 0.1), the flattened encodings of the five channels joined by a linear head to the 60-s trajectory of
one target, and the temperature-softplus output layer of the existing forecasters.

The local web server on port 8000 was not stopped (answer 5 of checkpoint C left unfilled): every timing is labelled so.

Writes results/R1_baselines/transformer/: pilot_timing.json, fits.csv, selection.csv, metrics_all_horizons.csv,
seed_metrics_60s.csv, paired_60s.csv, decision_rule.csv, checks.csv, summary.json, logs/; weights and predictions to
checkpoints/r1/baselines/transformer/.
"""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
for _p in (PROJECT / "src", PROJECT / "scripts" / "v5", PROJECT / "scripts" / "v6", PROJECT / "scripts" / "final"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import energycast_v5.training as T  # noqa: E402  (fit_neural used unchanged; see the docstring)
from energycast_final.common import RESULTS, utc_now  # noqa: E402
from energycast_final.evaluation import flight_mae, macro_mae, paired, per_flight, summarise  # noqa: E402
from energycast_v5.experiment_data import direction_data, select_channels  # noqa: E402

CFG = json.loads((PROJECT / "configs/r1/R1_baselines.json").read_text(encoding="utf-8"))
assert CFG["version"] == 3 and CFG["approval"]["approved_by"] and CFG["approval"]["approved_on"], "protocol not approved"
CAND = next(c for c in CFG["candidates"] if c["id"] == "B2_patchtst")
FIXED = CAND["fixed"]
BUDGET = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
C53 = json.loads((PROJECT / "configs/v5/EXP53_54_joint_energy_motion.json").read_text(encoding="utf-8"))
FULL = tuple(C53["matched_inputs"])
THREADS = int(C53["torch_threads"])          # three threads per process, as the existing models
PARALLEL = 3
BUDGET_S = 6 * 3600
OUT = RESULTS / "R1_baselines" / "transformer"
LOGS = OUT / "logs"
CK = PROJECT / "checkpoints" / "r1" / "baselines" / "transformer"
ALLH = RESULTS / "final_phase" / "all_horizon_results.csv"
P, V = "power_w", "hspeed_mps"
DIRECTIONS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
TARGETS = (P, V)
PATCHES = [tuple(x) for x in CAND["grid"]["patch_length_and_stride_s"]]
LRS = [float(x) for x in CAND["grid"]["learning_rate"]]
SEEDS = [int(s) for s in C53["seeds"]]
PILOT = [("AMOVFLY_to_M100D", P, 6, 3, 1e-3, 42), ("AMOVFLY_to_M100D", V, 6, 3, 1e-3, 42), ("M100D_to_AMOVFLY", P, 6, 3, 1e-3, 42)]
REPORTED = ("source_test", "target_test")
EVAL = ("validation",) + REPORTED
MA, PTCN, STCN = "Source-selected MA", "Power-TCN", "Speed-TCN"
REFS = {P: (MA, PTCN), V: (MA, STCN)}
NAME = {P: "PatchTST (power)", V: "PatchTST (speed)"}
DIRECT = "Direct TCN (global standardisation)"
BOOT_REPS, BOOT_SEED = 2000, 1801
DUP_MAIN = "UavR_P0A30VarS8_1"
SERVER = "local web server on port 8000 running and idle during every fit (not stopped: answer 5 of checkpoint C unanswered)"
CHECKS = []


class PatchTSTForecaster(nn.Module):
    def __init__(self, channels, targets, floor, patch, stride, d_model=32, heads=4, layers=2, feedforward=64, dropout=.1,
                 temperature=.02, lookback=30, horizon=60):
        super().__init__()
        if len(targets) != 1 or any(t not in channels for t in targets) or temperature <= 0:
            raise ValueError("PatchTST forecaster: one target among the input channels")
        self.family = f"PatchTST_p{patch}_s{stride}"
        self.channels, self.targets = tuple(channels), tuple(targets)
        self.target_index = [self.channels.index(t) for t in self.targets]
        self.lookback, self.horizon, self.temperature = lookback, horizon, temperature
        self.patch, self.stride = patch, stride
        self.n_patches = (lookback + stride - patch) // stride + 1
        self.register_buffer("floor", torch.as_tensor(np.asarray(floor, dtype=np.float32)))
        self.embed = nn.Linear(patch, d_model)
        self.position = nn.Parameter(torch.empty(self.n_patches, d_model).uniform_(-.02, .02))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, heads, feedforward, dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.heads = nn.ModuleDict()
        for name in self.targets:
            head = nn.Linear(len(self.channels) * self.n_patches * d_model, horizon)
            nn.init.normal_(head.weight, std=.01)
            nn.init.zeros_(head.bias)
            self.heads[name] = head

    def encode(self, z):
        b, _, c = z.shape
        series = z.transpose(1, 2)
        series = torch.cat([series, series[:, :, -1:].expand(b, c, self.stride)], dim=2)
        tokens = self.drop(self.embed(series.unfold(2, self.patch, self.stride)) + self.position)
        return self.encoder(tokens.reshape(b * c, self.n_patches, -1)).reshape(b, -1)

    def forward(self, raw):
        if raw.ndim != 3 or raw.shape[1:] != (self.lookback, len(self.channels)):
            raise ValueError("Expected (batch, lookback, channels)")
        mean = raw.mean(dim=1, keepdim=True)
        scale = torch.maximum(raw.var(dim=1, unbiased=False, keepdim=True).sqrt(), self.floor[None, None])
        z = self.encode((raw - mean) / scale)
        out = {}
        for name, idx in zip(self.targets, self.target_index):
            s, base = scale[:, 0, idx, None], mean[:, 0, idx, None]
            out[name] = self.temperature * s * F.softplus((base / s + self.heads[name](z)) / self.temperature)
        return out


def factory(family, channels, targets, floor, width=32, dropout=.1, temperature=.02, **_):
    if not family.startswith("PatchTST_p"):
        raise ValueError(family)
    patch, stride = (int(x) for x in family.removeprefix("PatchTST_p").split("_s"))
    return PatchTSTForecaster(channels, targets, floor, patch, stride, d_model=width, heads=FIXED["heads"],
                              layers=FIXED["encoder_layers"], feedforward=FIXED["feedforward"], dropout=dropout,
                              temperature=temperature)


def tag_of(target, patch, stride, lr, seed):
    return f"PatchTST_p{patch}_s{stride}_{target}_lr{lr:g}_seed{seed}"


def child_fit(direction, target, patch, stride, lr, seed):
    t0, c0 = time.perf_counter(), time.process_time()
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    T.V5Forecaster = factory
    data = direction_data(direction, BUDGET["train_window_cap"], BUDGET["window_cap_seed"])
    tr, va = data["train"], data["validation"]
    ytr, yva = {P: tr.power, V: tr.speed}, {P: va.power, V: va.speed}
    xtr = select_channels(tr.x, FULL)
    stats = T.source_statistics(xtr, {target: ytr[target]}, FULL, BUDGET["horizons_s"], BUDGET["floor_minimum"])
    one = {P: 0, V: 0} | {target: 1}
    tag = tag_of(target, patch, stride, lr, seed)
    rec = T.fit_neural(tag, CK / direction, f"PatchTST_p{patch}_s{stride}", FULL, (target,), stats,
                       dict(x=xtr, y={target: ytr[target]}, flight_id=tr.flight_id),
                       dict(x=select_channels(va.x, FULL), y={target: yva[target]}, flight_id=va.flight_id),
                       BUDGET, seed, lr, one, one, {target: 1.0}, width=FIXED["d_model"])
    timing = dict(tag=tag, direction=direction, target=target, patch=patch, stride=stride, learning_rate=lr, seed=seed,
                  threads=THREADS, child_wall_s=time.perf_counter() - t0, child_cpu_s=time.process_time() - c0,
                  training_seconds=rec["training_seconds"], finished_utc=utc_now())
    (CK / direction / f"{tag}_timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")


def run_parallel(jobs):
    """Run fits as child processes, at most PARALLEL at a time; returns the parent-measured wall time of each."""
    LOGS.mkdir(parents=True, exist_ok=True)
    pending, running, done = list(jobs), [], []
    while pending or running:
        while pending and len(running) < PARALLEL:
            job = pending.pop(0)
            d, t, p, s, lr, seed = job
            log = open(LOGS / f"{d}_{tag_of(t, p, s, lr, seed)}.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-E", "-s", "-X", "utf8", str(Path(__file__).resolve()), "fit", d, t, str(p), str(s), repr(lr), str(seed)]
            running.append((job, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=PROJECT),
                            time.perf_counter(), log))
        time.sleep(2)
        for item in list(running):
            job, proc, start, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                if proc.returncode:
                    raise RuntimeError(f"fit failed: {job} (see {log.name})")
                done.append(dict(job=job, parent_wall_s=time.perf_counter() - start))
                print(f"done {job} {done[-1]['parent_wall_s']:.0f}s", flush=True)
    return done


def record(direction, target, patch, stride, lr, seed):
    tag = tag_of(target, patch, stride, lr, seed)
    rec = json.loads((CK / direction / f"{tag}.json").read_text(encoding="utf-8"))
    tim = json.loads((CK / direction / f"{tag}_timing.json").read_text(encoding="utf-8"))
    return rec, tim


def pilot():
    for job in PILOT:
        d, t, p, s, lr, seed = job
        if (CK / d / f"{tag_of(t, p, s, lr, seed)}.json").exists():
            raise RuntimeError("pilot fit already exists: the pilot is timed once")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    done = run_parallel(PILOT)
    total = time.perf_counter() - t0
    rows = []
    for item in done:
        rec, tim = record(*item["job"])
        rows.append(dict(tag=tim["tag"], direction=tim["direction"], target=tim["target"], parent_wall_s=item["parent_wall_s"],
                         child_cpu_s=tim["child_cpu_s"], training_seconds=tim["training_seconds"],
                         completed_updates=rec["completed_updates"], stop_reason=rec["stop_reason"], parameters=rec["parameters"]))
    longest = max(r["parent_wall_s"] for r in rows)
    projection = 8 * longest
    res = dict(created_utc=utc_now(), rule=CAND["budget"]["pilot"], budget_s=BUDGET_S, processes=PARALLEL, threads_per_process=THREADS,
               logical_processors=os.cpu_count(), processor=platform.processor(), server=SERVER, pilot=rows,
               pilot_round_wall_s=total, longest_pilot_wall_s=longest, projection_24_fits_s=projection,
               within_budget=bool(projection <= BUDGET_S),
               decision="PatchTST grid" if projection <= BUDGET_S else "PatchTST over budget: pilot iTransformer (protocol)")
    (OUT / "pilot_timing.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def grid():
    timing = json.loads((OUT / "pilot_timing.json").read_text(encoding="utf-8"))
    if not timing["within_budget"]:
        raise RuntimeError("pilot projection over budget: PatchTST grid not run")
    jobs = [(d, t, p, s, lr, 42) for d in DIRECTIONS for t in TARGETS for p, s in PATCHES for lr in LRS]
    run_parallel([j for j in jobs if not (CK / j[0] / f"{tag_of(*j[1:])}.json").exists()])
    sel, refits = [], []
    for d in DIRECTIONS:
        for t in TARGETS:
            cands = []
            for p, s in PATCHES:
                for lr in LRS:
                    rec, _ = record(d, t, p, s, lr, 42)
                    cands.append(dict(direction=d, target=t, patch=p, stride=s, learning_rate=lr, score=rec["source_validation_score"]))
            best = min(cands, key=lambda c: c["score"])
            for c in cands:
                sel.append(dict(c, chosen=c is best))
            refits += [(d, t, best["patch"], best["stride"], best["learning_rate"], seed) for seed in SEEDS[1:]]
    pd.DataFrame(sel).to_csv(OUT / "selection.csv", index=False)
    run_parallel([j for j in refits if not (CK / j[0] / f"{tag_of(*j[1:])}.json").exists()])
    rows = []
    pilot_tags = {r["tag"] + r["direction"] for r in timing["pilot"]}
    for d in DIRECTIONS:
        for t in TARGETS:
            for p, s in PATCHES:
                for lr in LRS:
                    for seed in SEEDS:
                        if not (CK / d / f"{tag_of(t, p, s, lr, seed)}.json").exists():
                            continue
                        rec, tim = record(d, t, p, s, lr, seed)
                        rows.append(dict(direction=d, target=t, patch=p, stride=s, learning_rate=lr, seed=seed,
                                         role="tuning" if seed == 42 else "member", pilot=(tim["tag"] + d) in pilot_tags,
                                         score=rec["source_validation_score"], selected_update=rec["selected_update"],
                                         completed_updates=rec["completed_updates"], stop_reason=rec["stop_reason"],
                                         parameters=rec["parameters"], child_wall_s=tim["child_wall_s"], child_cpu_s=tim["child_cpu_s"],
                                         training_seconds=tim["training_seconds"], checkpoint_sha256=rec["checkpoint_sha256"]))
    pd.DataFrame(rows).to_csv(OUT / "fits.csv", index=False)
    print(pd.DataFrame(sel).to_string())


def load_member(d, rec):
    blob = torch.load(PROJECT / rec["checkpoint"], weights_only=False)
    o = blob["options"]
    model = factory(o["family"], tuple(o["channels"]), tuple(o["targets"]), blob["floor"], width=o["width"],
                    dropout=BUDGET["dropout"], temperature=BUDGET["positive_output_temperature_fraction"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model


def check(what, value, stored, rtol=1e-9):
    ok = bool(np.isclose(value, stored, rtol=rtol, atol=1e-12))
    CHECKS.append(dict(check=what, recomputed=float(value), stored=float(stored), rtol=rtol, equal=ok))
    assert ok, (what, value, stored)


def evaluate():
    import fp_all_horizons as FP  # noqa: E402  (reference trajectories and bootstrap CI; imported, not changed)
    torch.set_num_threads(THREADS)
    sel = pd.read_csv(OUT / "selection.csv")
    sel = sel[sel.chosen]
    allh = pd.read_csv(ALLH)
    gate_b = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"]
    metrics, seeds_rows, pairs, rule = [], [], [], []
    for d in DIRECTIONS:
        data = direction_data(d, BUDGET["train_window_cap"], BUDGET["window_cap_seed"])
        preds = {s: {} for s in EVAL}
        for t in TARGETS:
            b = sel[(sel.direction == d) & (sel.target == t)].iloc[0]
            for seed in SEEDS:
                rec, _ = record(d, t, int(b.patch), int(b.stride), float(b.learning_rate), seed)
                model = load_member(d, rec)
                for s in EVAL:
                    preds[s][f"{t}_seed{seed}"] = T.predict(model, select_channels(data[s].x, FULL))[t]
            for s in EVAL:
                preds[s][f"{t}_ensemble"] = np.mean([preds[s][f"{t}_seed{k}"] for k in SEEDS], axis=0).astype(np.float32)
        CK.mkdir(parents=True, exist_ok=True)
        for s in EVAL:
            np.savez_compressed(CK / d / f"pred_{s}.npz", flight_id=data[s].flight_id, origin_s=data[s].origin_s, **preds[s])
        for s in REPORTED:
            w = data[s]
            f = w.flight_id
            refs_all, _, _, _ = FP.models_for(d, s, w, gate_b[d])
            stored = allh[(allh.direction == d) & (allh.split == s) & (allh.horizon_s == 60)]
            for t in TARGETS:
                y = (w.power if t == P else w.speed).astype(np.float64)
                b = sel[(sel.direction == d) & (sel.target == t)].iloc[0]
                keys = dict(direction=d, split=s, target=t, model=NAME[t], patch=int(b.patch), stride=int(b.stride),
                            learning_rate=float(b.learning_rate))
                pred = preds[s][f"{t}_ensemble"].astype(np.float64)
                pf = per_flight(pred, y, f, t)
                for r in summarise(pf).to_dict("records"):
                    g = pf[pf.horizon_s == r["horizon_s"]].set_index("flight_id")
                    lo, hi = FP.boot_ci(g.cum_ae)
                    elo, ehi = FP.boot_ci(g.end_ae)
                    metrics.append(dict(**keys, member="ensemble", **r, cum_mae_ci95_low=lo, cum_mae_ci95_high=hi,
                                        end_mae_ci95_low=elo, end_mae_ci95_high=ehi))
                for seed in SEEDS:
                    arr = preds[s][f"{t}_seed{seed}"].astype(np.float64)
                    seeds_rows.append(dict(**keys, member=f"seed{seed}", horizon_s=60, cum_mae=macro_mae(arr, y, f, t, 60, "cum"),
                                           end_mae=macro_mae(arr, y, f, t, 60, "end")))
                cand = flight_mae(pred, y, f, t, 60, "cum")
                for ref in REFS[t]:
                    check(f"{d} {s} {t} {ref} 60-s cum MAE", macro_mae(np.asarray(refs_all[t][ref], np.float64), y, f, t, 60, "cum"),
                          stored[(stored.target == t) & (stored.model == ref)].cum_mae.iloc[0])
                    rb = flight_mae(np.asarray(refs_all[t][ref], np.float64), y, f, t, 60, "cum")
                    drops = [None] + ([DUP_MAIN] if d == "AMOVFLY_to_M100D" and s == "source_test" else [])
                    for drop in drops:
                        a, bb = (cand, rb) if drop is None else (cand.drop(drop), rb.drop(drop))
                        st = paired(a, bb, BOOT_REPS, BOOT_SEED)
                        pairs.append(dict(direction=d, split=s, target=t, horizon_s=60, kind="cum", candidate=NAME[t], reference=ref,
                                          flights_dropped=drop or "", **st, mae_ratio=st["candidate_mean"] / st["reference_mean"]))
                table = stored[stored.target == t].set_index("model").cum_mae
                main_models = (FP.MAIN_SPEC["power_models"] if t == P else FP.MAIN_SPEC["speed_models"]) + [DIRECT]
                rule.append(dict(direction=d, split=s, target=t, candidate=NAME[t], cum_mae_60s=float(cand.mean()),
                                 lowest_main_table_model=table.loc[main_models].idxmin(),
                                 lowest_main_table_mae=float(table.loc[main_models].min()),
                                 lower_than_every_main_table_model=bool(cand.mean() < table.loc[main_models].min()),
                                 lowest_any_stored_model=table.idxmin(), lowest_any_stored_mae=float(table.min()),
                                 lower_than_every_stored_model=bool(cand.mean() < table.min())))
            print(d, s, "done", flush=True)
    pd.DataFrame(metrics).to_csv(OUT / "metrics_all_horizons.csv", index=False)
    pd.DataFrame(seeds_rows).to_csv(OUT / "seed_metrics_60s.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "paired_60s.csv", index=False)
    pd.DataFrame(rule).to_csv(OUT / "decision_rule.csv", index=False)
    pd.DataFrame(CHECKS).to_csv(OUT / "checks.csv", index=False)
    pr, ru = pd.DataFrame(pairs), pd.DataFrame(rule)
    full = pr[pr.flights_dropped == ""]
    fits = pd.read_csv(OUT / "fits.csv")
    summary = dict(
        status="DESCRIPTIVE (protocol configs/r1/R1_baselines.json version 3; exploratory: every test cohort was scored before)",
        created_utc=utc_now(), approved_by=CFG["approval"]["approved_by"], approved_on=CFG["approval"]["approved_on"],
        model="PatchTST", fits=int(len(fits)), fits_wall_s_sum=float(fits.child_wall_s.sum()), fits_cpu_s_sum=float(fits.child_cpu_s.sum()),
        checks=len(CHECKS), all_checks_equal=all(c["equal"] for c in CHECKS),
        decision_rule_triggered=bool(ru.lower_than_every_main_table_model[ru.split == "source_test"].any()),
        comparisons_main=int(len(full)), ci_below_zero=int((full.ci_high < 0).sum()), ci_above_zero=int((full.ci_low > 0).sum()),
        ci_includes_zero=int(((full.ci_low <= 0) & (full.ci_high >= 0)).sum()), server=SERVER,
        bootstrap=dict(replicates=BOOT_REPS, seed=BOOT_SEED, unit="flight", ci_of_tables="fp_all_horizons.boot_ci (1,000, seed 7601)"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fit":
        d_, t_, p_, s_, lr_, seed_ = sys.argv[2:8]
        child_fit(d_, t_, int(p_), int(s_), float(lr_), int(seed_))
    else:
        {"pilot": pilot, "grid": grid, "evaluate": evaluate}[mode]()
