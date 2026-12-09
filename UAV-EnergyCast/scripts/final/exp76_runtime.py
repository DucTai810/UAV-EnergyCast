"""EXP76 model-only CPU latency of the final-phase candidates and controls, and of the online adapter (section 13.6).

Latency does not depend on weight values, so each architecture is built with its stored options (random weights);
parameter counts are those of the evaluated models. Run on an otherwise idle machine (no training running).
Measured: batch 1 (one UAV) and batch 20 (20 UAVs in one call), torch threads 1 and 2 (2 = application default),
10 warm-up and 300 timed calls; p50/p95/p99/max in ms. The full paced pipeline and browser benchmarks of EXP67 are
rerun only if a final-phase method becomes the application default (decided in the final gate registry).

Usage: exp76_runtime.py
"""
import json
import time
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd
import torch

from energycast_final.common import RunLog, environment, result_dir, utc_now, write_json
from energycast_final.models import AnchoredForecaster, anchor_features, parameter_count
from energycast_final.online import adapt_flight_reference
from energycast_v5.models import V5Forecaster
from energycast_v6.models import DualEncoderForecaster

CH = ("power_w", "hspeed_mps", "haccel_mps2", "vspeed_up_mps", "accel_norm_mps2")
FLOOR = np.array([1., .05, .05, .05, .05], np.float32)
OUT = result_dir("EXP76")


def window(batch, L=30, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(batch, L, 5)).astype(np.float32)
    x[:, :, 0] = 250 + 40 * x[:, :, 0]
    x[:, :, 1] = np.abs(6 + 2 * x[:, :, 1])
    return x


def models():
    g = dict(channel_mean=[250., 6., 0., 0., 10.], channel_std=[40., 2., 1., 1., 1.], target_mean={"power_w": 250.}, target_std={"power_w": 40.})
    yield "Historical TCN (D_power_only / E_speed_only)", 30, lambda: V5Forecaster("StandardTCN", CH, ("power_w",), FLOOR), False
    yield "RES_local (anchored, 4 levels)", 30, lambda: AnchoredForecaster(CH, ("power_w",), FLOOR, "local"), True
    yield "RES_fixed", 30, lambda: AnchoredForecaster(CH, ("power_w",), FLOOR, "fixed", fixed_scale={"power_w": 40.}), True
    yield "DIRECT_global", 30, lambda: AnchoredForecaster(CH, ("power_w",), FLOOR, "global", global_stats=g), True
    for L in (10, 30, 60, 90):
        yield f"Temporal context L={L} (5 levels)", L, (lambda L=L: AnchoredForecaster(CH, ("power_w",), FLOOR, "local", lookback=L,
                                                                                         dilations=(1, 2, 4, 8, 16))), True
    yield "ACEM-Net (two targets)", 30, lambda: DualEncoderForecaster(CH, FLOOR, width=23, fusion="gated", regime_dim=10), "regime"


def time_calls(fn, n=300, warm=10):
    for _ in range(warm):
        fn()
    out = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        fn()
        out[i] = (time.perf_counter() - t0) * 1e3
    return out


def main():
    log = RunLog("EXP76-runtime", Path(__file__))
    try:
        rows = []
        for threads in (1, 2):
            torch.set_num_threads(threads)
            for name, L, make, aux_kind in models():
                torch.manual_seed(0)
                m = make().eval()
                for batch in (1, 20):
                    x = window(batch, L)
                    xt = torch.from_numpy(x)
                    if aux_kind is True:
                        def call():
                            a = anchor_features(x[:, -30:] if L >= 30 else window(batch, 30), CH, ("power_w",), {"power_w": 20}, FLOOR)
                            with torch.no_grad():
                                m(xt, torch.from_numpy(a))
                    elif aux_kind == "regime":
                        r = torch.zeros(batch, 10)

                        def call():
                            with torch.no_grad():
                                m(xt, r)
                    else:
                        def call():
                            with torch.no_grad():
                                m(xt)
                    ms = time_calls(call)
                    rows.append(dict(model=name, lookback_s=L, torch_threads=threads, batch=batch, parameters=parameter_count(m),
                                     p50_ms=float(np.percentile(ms, 50)), p95_ms=float(np.percentile(ms, 95)),
                                     p99_ms=float(np.percentile(ms, 99)), max_ms=float(ms.max()), calls=len(ms)))
        rng = np.random.default_rng(1)
        t = 29 + 5 * np.arange(120)
        per_tick = []
        for _ in range(5):
            t0 = time.perf_counter()
            adapt_flight_reference(t, rng.normal(200, 20, (120, 60)), rng.normal(210, 20, (120, 60)), .15, 50.)
            per_tick.append((time.perf_counter() - t0) * 1e3 / len(t))
        adapter = dict(per_update_ms_mean=float(np.mean(per_tick)), per_update_ms_max=float(np.max(per_tick)),
                       implementation="pure-Python tick replay (energycast_final.online.adapt_flight_reference), one target, 60 steps")
        pd.DataFrame(rows).to_csv(OUT / "model_latency.csv", index=False)
        write_json(OUT / "runtime_record.json", dict(created_utc=utc_now(), environment=environment(), adapter=adapter,
                                                     note="model-only latency with random weights of the evaluated architectures; "
                                                          "the EXP67 paced pipeline and browser results stand unless the default changes"))
        print(pd.DataFrame(rows)[["model", "torch_threads", "batch", "parameters", "p50_ms", "p99_ms"]].to_string(), adapter, flush=True)
        log.close("completed", "results/EXP76_runtime_and_synthesis/{model_latency.csv,runtime_record.json}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
