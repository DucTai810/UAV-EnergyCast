"""V6 training: the V5 budget-matched recipe (energycast_v5.training.fit_neural, EXP24 lineage) generalised to
models that also read r_t and to optional source-only sampling weights. With a V5Forecaster, no regime input and
no sampling weights, the loop consumes random numbers in the same order as V5 and reproduces V5 fits exactly
(tests/v6/test_v6_training.py checks this on a small budget).
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from energycast_v5.training import PER_HOUR, selection_score  # noqa: F401
from energycast_v6.common import PROJECT, sha256
from energycast_v6.models import build, non_head_parameters, parameter_count

BUDGET_KEYS = ("batch_size", "max_optimizer_updates", "minimum_optimizer_updates", "validate_every_updates",
               "early_stopping_patience_checks", "lr_patience_checks", "minimum_learning_rate", "gradient_clip")


def _call(model, x, r):
    return model(x, r) if getattr(model, "uses_regime", False) else model(x)


def predict(model, x, r=None, batch=4096, with_gates=False):
    model.eval()
    out = {t: [] for t in model.targets}
    gates = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            rb = None if r is None else torch.from_numpy(r[i:i + batch])
            res = _call(model, torch.from_numpy(x[i:i + batch]), rb)
            for t in model.targets:
                out[t].append(res[t].numpy())
            if with_gates and getattr(model, "last_gates", None) is not None:
                gates.append(torch.stack([g.mean(dim=1) for g in model.last_gates], dim=1).numpy())
    res = {t: np.concatenate(v) for t, v in out.items()}
    if with_gates:
        res["_gates"] = np.concatenate(gates) if gates else None   # (n, 2): mean g_P, mean g_v per window
    return res


def fit(tag, folder: Path, options: dict, stats, train, val, cfg, seed, lr, point_weights: dict, integrated_weights: dict,
        selection_weights: dict, sample_weights=None, resume=True, init_state=None, init_note=None):
    """train/val: dict(x=(n,L,C), y={name:(n,H)}, flight_id=(n,), r=(n,R) or None).

    options: dict(kind, channels, targets, width, [fusion, regime_dim, shared_blocks]) understood by models.build.
    sample_weights: optional nonnegative (n,) source-train weights; batches are then drawn with replacement in
    proportion to them (regime-balanced training), otherwise the V5 shuffled-epoch order is used.
    init_state: optional state dict loaded after construction (fine-tuning); init_note records its provenance.
    """
    folder.mkdir(parents=True, exist_ok=True)
    ckpt, rec_path = folder / f"{tag}.pt", folder / f"{tag}.json"
    targets = tuple(options["targets"])
    record_options = dict(options, seed=seed, learning_rate=lr, point_weights=point_weights,
                          integrated_weights=integrated_weights, selection_weights=selection_weights,
                          budget={k: cfg[k] for k in BUDGET_KEYS},
                          sample_weights_sha256=None if sample_weights is None else
                          hashlib.sha256(np.asarray(sample_weights, np.float64).tobytes()).hexdigest())
    if init_state is not None:
        record_options["init_from"] = init_note or "unspecified state dict"
    if rec_path.exists() and resume:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec["options"] == json.loads(json.dumps(record_options)) and sha256(ckpt) == rec["checkpoint_sha256"]:
            return rec
        raise RuntimeError(f"Existing fit {rec_path} does not match; preserve it and use a new tag")
    torch.manual_seed(seed)
    np.random.seed(seed)
    hidx = torch.as_tensor(np.asarray(cfg["horizons_s"]) - 1)
    model = build(options, stats["floor"])
    if init_state is not None:
        model.load_state_dict(init_state)
    if options["kind"] == "V5Forecaster":   # same dropout/temperature defaults as V5 (cfg values are the V5 ones)
        assert cfg["dropout"] == .1 and cfg["positive_output_temperature_fraction"] == .02
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xs = torch.from_numpy(train["x"])
    rs = None if train.get("r") is None else torch.from_numpy(train["r"])
    ys = {t: torch.from_numpy(train["y"][t]) for t in targets}
    gen = torch.Generator().manual_seed(seed)
    n = len(xs)
    ps = {t: float(stats["point_scale"][t]) for t in targets}
    cs = {t: torch.tensor(stats["cum_scale"][t], dtype=torch.float32) for t in targets}
    probe = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 1000))[:512]
    weights = None if sample_weights is None else torch.as_tensor(np.asarray(sample_weights, np.float64))

    def run(idx):
        return _call(model, xs[idx], None if rs is None else rs[idx])

    def task_losses(out, idx):
        terms = {}
        for t in targets:
            y = ys[t][idx]
            div = 3600.0 if PER_HOUR[t] else 1.0
            terms[t] = (point_weights.get(t, 0) * ((out[t] - y) / ps[t]).square().mean()
                        + integrated_weights.get(t, 0) * (((out[t].cumsum(-1) - y.cumsum(-1))[:, hidx] / div) / cs[t]).square().mean())
        return terms

    best, state, selected, stale, logs = float("inf"), None, None, 0, []
    order, pos, stop = (torch.randperm(n, generator=gen) if weights is None else None), 0, "maximum_updates"
    t0 = time.perf_counter()
    running, count = 0.0, 0
    for update in range(1, cfg["max_optimizer_updates"] + 1):
        if weights is None:
            if pos + cfg["batch_size"] > n:
                order, pos = torch.randperm(n, generator=gen), 0
            idx = order[pos:pos + cfg["batch_size"]]
            pos += cfg["batch_size"]
        else:
            idx = torch.multinomial(weights, cfg["batch_size"], replacement=True, generator=gen)
        model.train()
        opt.zero_grad()
        terms = task_losses(run(idx), idx)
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
        vp = predict(model, val["x"], val.get("r"), with_gates=True)
        score = selection_score(vp, val["y"], val["flight_id"], stats["cum_scale"], selection_weights, cfg["horizons_s"])
        entry = dict(update=update, training_loss=running / count, source_validation_score=score,
                     learning_rate=opt.param_groups[0]["lr"], epochs=update * cfg["batch_size"] / n)
        if vp.get("_gates") is not None:
            entry.update(gate_P_mean=float(vp["_gates"][:, 0].mean()), gate_v_mean=float(vp["_gates"][:, 1].mean()))
        running, count = 0.0, 0
        if len(targets) > 1:   # task-gradient interaction below the heads (fixed probe batch), as in V5
            model.train()
            below = non_head_parameters(model)
            grads = {}
            for t, term in task_losses(run(probe), probe).items():
                g = torch.autograd.grad(term, below, retain_graph=True, allow_unused=True)
                grads[t] = torch.cat([(gi if gi is not None else torch.zeros_like(p)).flatten() for gi, p in zip(g, below)])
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
    rec = dict(tag=tag, options=json.loads(json.dumps(record_options)),
               checkpoint=(ckpt.relative_to(PROJECT).as_posix() if PROJECT in ckpt.parents else str(ckpt)),
               checkpoint_sha256=sha256(ckpt), parameters=parameter_count(model), checkpoint_bytes=ckpt.stat().st_size,
               selected_update=selected, completed_updates=update, stop_reason=stop, source_validation_score=best,
               training_seconds=elapsed, training_windows=n)
    rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def load(rec: dict):
    blob = torch.load(PROJECT / rec["checkpoint"], weights_only=False)
    model = build(blob["options"], blob["floor"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model


def regime_balanced_weights(labels: np.ndarray, exponent=0.5) -> np.ndarray:
    """Source-train sampling weights proportional to share(regime)^-exponent (0.5: square-root balancing)."""
    labels = np.asarray(labels)
    names, counts = np.unique(labels, return_counts=True)
    share = dict(zip(names, counts / counts.sum()))
    w = np.array([share[l] ** -exponent for l in labels], np.float64)
    return w / w.sum()
