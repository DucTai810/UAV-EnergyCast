"""Flight-block residual intervals; empirical validity must be evaluated."""
import math
import numpy as np


def finite_sample_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 < alpha < 1:
        raise ValueError("Expected finite one-dimensional scores and alpha in (0,1)")
    rank = math.ceil((len(scores) + 1) * (1-alpha))
    if rank > len(scores):
        raise ValueError("Too few independent calibration units for a finite interval")
    return float(np.sort(scores)[rank-1])


def fit_flight_blocks(truth_e, predicted_e, flight_id, alpha=.1):
    """One max-absolute-residual score per flight and horizon, over eligible origins.

    Intended unit is a whole flight for each horizon separately. No simultaneous
    coverage across horizons is claimed. No test labels or power quantiles enter.
    """
    if truth_e.shape != predicted_e.shape or len(flight_id) != len(truth_e):
        raise ValueError("Calibration arrays are not aligned")
    error = np.abs(truth_e - predicted_e)
    blocks = np.stack([error[flight_id == f].max(axis=0) for f in np.unique(flight_id)])
    return np.array([finite_sample_quantile(blocks[:, h], alpha) for h in range(error.shape[1])])


def energy_intervals(point, correction):
    return np.maximum(0., point-correction), point+correction


def interval_metrics(truth, lower, upper, alpha):
    if (lower > upper).any():
        raise ValueError("Crossed interval bounds")
    covered = (truth >= lower) & (truth <= upper)
    score = upper-lower + 2/alpha * np.maximum(lower-truth, 0) + 2/alpha * np.maximum(truth-upper, 0)
    return dict(picp=float(covered.mean()), mpiw_wh=float((upper-lower).mean()),
                interval_score_wh=float(score.mean()), calibration_error=float(abs(covered.mean()-(1-alpha))))
