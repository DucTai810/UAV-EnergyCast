from __future__ import annotations

import numpy as np
import pandas as pd

from .data import cumulative_energy


def metric_rows(y, predicted_p, predicted_e, flight_ids, horizons, model, seed, split):
    truth_e = cumulative_energy(y)
    rows = []
    groups = [("pooled", "ALL", np.ones(len(y), dtype=bool))]
    groups += [("flight", flight, flight_ids == flight) for flight in np.unique(flight_ids)]
    for aggregation, flight, mask in groups:
        for h in horizons:
            true = truth_e[mask, h - 1]
            error_e = predicted_e[mask, h - 1] - true
            row = dict(model=model, seed=seed, split=split, aggregation=aggregation, flight_id=flight,
                       horizon_s=h, n_windows=int(mask.sum()),
                       energy_mae_wh=float(np.mean(np.abs(error_e))),
                       energy_rmse_wh=float(np.sqrt(np.mean(error_e ** 2))),
                       energy_bias_wh=float(error_e.mean()))
            if predicted_p is not None:
                residual = predicted_p[mask, h - 1] - y[mask, h - 1]
                path = predicted_p[mask, :h] - y[mask, :h]
                denominator = np.sum((y[mask, h - 1] - y[mask, h - 1].mean()) ** 2)
                row.update(power_mae_w=float(np.mean(np.abs(residual))),
                           power_rmse_w=float(np.sqrt(np.mean(residual ** 2))),
                           power_bias_w=float(residual.mean()),
                           power_r2=float(1 - np.sum(residual ** 2) / denominator) if denominator else np.nan,
                           power_path_rmse_w=float(np.sqrt(np.mean(path ** 2))),
                           consistency_mae_wh=float(np.mean(np.abs(predicted_e[mask, h - 1]
                                                                       - cumulative_energy(predicted_p[mask])[..., h - 1]))))
            rows.append(row)
    return rows


def flight_bootstrap_difference(metrics, model, reference="Persistence", horizon=60, replicates=2000, seed=71):
    """Paired flights are the bootstrap units; overlapping windows are not IID.

    Average each flight's metric across training seeds before resampling flights.
    CI describes flight-sampling uncertainty conditional on this pilot protocol.
    """
    frame = metrics[(metrics.split == "test") & (metrics.aggregation == "flight")
                    & (metrics.horizon_s == horizon)]
    pivot = frame.groupby(["flight_id", "model"]).energy_mae_wh.mean().unstack("model")
    paired = pivot[[model, reference]].dropna()
    delta = paired[model].to_numpy() - paired[reference].to_numpy()
    rng = np.random.default_rng(seed)
    bootstrap = delta[rng.integers(0, len(delta), size=(replicates, len(delta)))].mean(axis=1)
    return dict(model=model, reference=reference, horizon_s=horizon, n_flights=len(delta),
                mean_delta_energy_mae_wh=float(delta.mean()), ci95_low=float(np.quantile(bootstrap, .025)),
                ci95_high=float(np.quantile(bootstrap, .975)), bootstrap_replicates=replicates,
                interpretation="Negative delta favours model; exploratory pilot; no multiplicity correction")
