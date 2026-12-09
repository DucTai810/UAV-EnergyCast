"""Resumable, budget-matched training for V5 neural and tabular forecasters (EXP24 recipe)."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import PROJECT, sha256
from .models import V5Forecaster, parameter_count, shared_parameters, tabular_predict, tabular_targets

PER_HOUR = {"power_w": True, "hspeed_mps": False}


def cumulative(y, name):
    return y.cumsum(-1) / (3600.0 if PER_HOUR[name] else 1.0)


def predict(model, x, batch=4096):
    model.eval()
    out = {t: [] for t in model.targets}
    with torch.no_grad():
        for i in range(0, len(x), batch):
            res = model(torch.from_numpy(x[i:i + batch]))
            for t in model.targets:
                out[t].append(res[t].numpy())
    return {t: np.concatenate(v) for t, v in out.items()}


def selection_score(pred: dict, truth: dict, flights, cum_scales: dict, weights: dict, horizons) -> float:
    """Macro-flight standardised cumulative MAE averaged over horizons, weighted over targets."""
    hidx = np.asarray(horizons) - 1
    total = 0.0
    for name, w in weights.items():
        if not w:
            continue
        err = np.abs(cumulative(pred[name], name)[:, hidx] - cumulative(truth[name], name)[:, hidx]) / np.asarray(cum_scales[name])
        per_flight = pd.DataFrame(err).assign(f=flights).groupby("f").mean().mean(axis=0).mean()
        total += w * float(per_flight)
    return total


def source_statistics(train_x, train_targets: dict, channels, horizons, floor_minimum: dict) -> dict:
    flat = train_x.reshape(-1, train_x.shape[-1]).astype(np.float64)
    std = flat.std(axis=0)
    floor = np.maximum([floor_minimum[c] for c in channels], .1 * std)
    hidx = np.asarray(horizons) - 1
    return dict(channel_mean=flat.mean(axis=0).tolist(), channel_std=std.tolist(), floor=floor.tolist(),
                point_scale={k: max(1e-3, float(v.std())) for k, v in train_targets.items()},
                cum_scale={k: np.maximum(cumulative(v, k)[:, hidx].std(axis=0), 1e-4).tolist() for k, v in train_targets.items()})


def fit_neural(tag, folder: Path, family, channels, targets, stats, train, val, cfg, seed, lr,
               point_weights: dict, integrated_weights: dict, selection_weights: dict, width=None, resume=True):
    """train/val: dict(x=(n,L,C), y={name:(n,H)}, flight_id=(n,)). Returns a record dict."""
    folder.mkdir(parents=True, exist_ok=True)
    ckpt, rec_path = folder / f"{tag}.pt", folder / f"{tag}.json"
    options = dict(family=family, channels=list(channels), targets=list(targets), seed=seed, learning_rate=lr,
                   point_weights=point_weights, integrated_weights=integrated_weights, selection_weights=selection_weights,
                   width=width or cfg["channels"], budget={k: cfg[k] for k in ("batch_size", "max_optimizer_updates",
                   "minimum_optimizer_updates", "validate_every_updates", "early_stopping_patience_checks",
                   "lr_patience_checks", "minimum_learning_rate", "gradient_clip")})
    if rec_path.exists() and resume:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec["options"] == options and sha256(ckpt) == rec["checkpoint_sha256"]:
            return rec
        raise RuntimeError(f"Existing fit {rec_path} does not match; preserve it and use a new tag")
    torch.manual_seed(seed)
    np.random.seed(seed)
    hidx = torch.as_tensor(np.asarray(cfg["horizons_s"]) - 1)
    model = V5Forecaster(family, channels, targets, stats["floor"], width=options["width"], dropout=cfg["dropout"],
                         temperature=cfg["positive_output_temperature_fraction"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xs = torch.from_numpy(train["x"])
    ys = {t: torch.from_numpy(train["y"][t]) for t in targets}
    gen = torch.Generator().manual_seed(seed)
    n = len(xs)
    ps = {t: float(stats["point_scale"][t]) for t in targets}
    cs = {t: torch.tensor(stats["cum_scale"][t], dtype=torch.float32) for t in targets}
    probe = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 1000))[:512]

    def task_losses(out, idx):
        terms = {}
        for t in targets:
            y = ys[t][idx]
            div = 3600.0 if PER_HOUR[t] else 1.0
            terms[t] = (point_weights.get(t, 0) * ((out[t] - y) / ps[t]).square().mean()
                        + integrated_weights.get(t, 0) * (((out[t].cumsum(-1) - y.cumsum(-1))[:, hidx] / div) / cs[t]).square().mean())
        return terms

    best, state, selected, stale, logs = float("inf"), None, None, 0, []
    order, pos, stop = torch.randperm(n, generator=gen), 0, "maximum_updates"
    t0 = time.perf_counter()
    running, count = 0.0, 0
    for update in range(1, cfg["max_optimizer_updates"] + 1):
        if pos + cfg["batch_size"] > n:
            order, pos = torch.randperm(n, generator=gen), 0
        idx = order[pos:pos + cfg["batch_size"]]
        pos += cfg["batch_size"]
        model.train()
        opt.zero_grad()
        terms = task_losses(model(xs[idx]), idx)
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
        opt.step()
        running += float(loss.detach()) * len(idx)
        count += len(idx)
        if update % cfg["validate_every_updates"]:
            continue
        vp = predict(model, val["x"])
        score = selection_score(vp, val["y"], val["flight_id"], stats["cum_scale"], selection_weights, cfg["horizons_s"])
        entry = dict(update=update, training_loss=running / count, source_validation_score=score,
                     learning_rate=opt.param_groups[0]["lr"], epochs=update * cfg["batch_size"] / n)
        running, count = 0.0, 0
        if len(targets) > 1:   # task-gradient interaction on the shared encoder (fixed probe batch)
            model.train()
            shared = shared_parameters(model)
            grads = {}
            for t, term in task_losses(model(xs[probe]), probe).items():
                g = torch.autograd.grad(term, shared, retain_graph=True, allow_unused=True)
                grads[t] = torch.cat([(gi if gi is not None else torch.zeros_like(p)).flatten() for gi, p in zip(g, shared)])
            a, b = grads[targets[0]], grads[targets[1]]
            entry.update(grad_cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
                         grad_norm_ratio=float(a.norm() / max(b.norm(), 1e-12)))
        if score < best:
            best, state, selected, stale = score, copy.deepcopy(model.state_dict()), update, 0
        else:
            stale += 1
        entry["checks_since_improvement"] = stale
        logs.append(entry)
        if stale and stale % cfg["lr_patience_checks"] == 0:
            for group in opt.param_groups:
                group["lr"] = max(cfg["minimum_learning_rate"], group["lr"] * .5)
        if update >= cfg["minimum_optimizer_updates"] and stale >= cfg["early_stopping_patience_checks"]:
            stop = "source_validation_plateau"
            break
    model.load_state_dict(state)
    elapsed = time.perf_counter() - t0
    torch.save(dict(state_dict=state, options=options, floor=stats["floor"], selected_update=selected), ckpt)
    pd.DataFrame(logs).to_csv(folder / f"{tag}_training.csv", index=False)
    rec = dict(tag=tag, options=options, checkpoint=(ckpt.relative_to(PROJECT).as_posix() if PROJECT in ckpt.parents else str(ckpt)), checkpoint_sha256=sha256(ckpt),
               parameters=parameter_count(model), checkpoint_bytes=ckpt.stat().st_size, selected_update=selected,
               completed_updates=update, stop_reason=stop, source_validation_score=best, training_seconds=elapsed,
               training_windows=n)
    rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def load_neural(rec: dict) -> V5Forecaster:
    blob = torch.load(PROJECT / rec["checkpoint"], weights_only=False)
    o = blob["options"]
    model = V5Forecaster(o["family"], tuple(o["channels"]), tuple(o["targets"]), blob["floor"], width=o["width"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model


def fit_tabular(kind, params, train_x, train_y, floor, idx, seed, threads=2):
    features, target = tabular_targets(train_x, train_y, floor, idx)
    if kind == "Ridge":
        from sklearn.linear_model import Ridge
        est = Ridge(alpha=params["alpha"])
    else:
        from xgboost import XGBRegressor
        est = XGBRegressor(n_estimators=params["rounds"], learning_rate=params["learning_rate"], max_depth=params["max_depth"],
                           max_bin=params["max_bin"], tree_method="hist", multi_strategy="multi_output_tree",
                           random_state=seed, n_jobs=threads)
    t0 = time.perf_counter()
    est.fit(features, target)
    return est, time.perf_counter() - t0


def latency_ms(fn, x, samples=100, warmup=10):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), samples + warmup)
    times = []
    for k, i in enumerate(idx):
        t0 = time.perf_counter()
        fn(x[i:i + 1])
        if k >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return dict(p50_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)), max_ms=float(np.max(times)))
