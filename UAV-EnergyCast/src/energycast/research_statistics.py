"""Flight-level descriptive statistics; these functions never select models."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def bootstrap_mean(values, replicates=2000, seed=71):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite nonempty independent flight values required')
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (replicates, len(values)))].mean(1)
    return float(values.mean()), *np.quantile(draws, [.025, .975]).tolist()


def paired_flight_difference(left, right, replicates=2000, seed=71):
    if left.index.has_duplicates or right.index.has_duplicates or set(left.index) != set(right.index):
        raise ValueError('Paired analysis requires the same unique flights')
    return bootstrap_mean(left.sort_index().to_numpy() - right.sort_index().to_numpy(), replicates, seed)


def temporal_summary(time, power):
    time, power = np.asarray(time, float), np.asarray(power, float)
    if len(time) != len(power) or (np.diff(time) <= 0).any():
        raise ValueError('Strictly increasing times required')
    finite = np.isfinite(power)
    if not finite.any():
        raise ValueError('No finite power observations')
    result = dict(duration_s=float(time[-1] - time[0]), valid_power_fraction=float(finite.mean()),
        power_mean_w=float(np.nanmean(power)), power_std_w=float(np.nanstd(power)),
        power_p05_w=float(np.nanquantile(power, .05)), power_median_w=float(np.nanmedian(power)),
        power_p95_w=float(np.nanquantile(power, .95)))
    contiguous = finite[1:] & finite[:-1] & np.isclose(np.diff(time), 1.)
    change = np.abs(np.diff(power)[contiguous])
    result['mean_abs_power_change_w_s'] = float(change.mean()) if len(change) else np.nan
    result['p95_abs_power_change_w_s'] = float(np.quantile(change, .95)) if len(change) else np.nan
    series = pd.Series(power, index=time)
    rolling = series.rolling(30, min_periods=30).var(ddof=0)
    result['rolling30_variance_median_w2'] = float(rolling.median()) if rolling.notna().any() else np.nan
    for lag in (1, 5, 10):
        a, b = power[:-lag], power[lag:]
        ok = np.isfinite(a) & np.isfinite(b) & np.isclose(time[lag:] - time[:-lag], lag)
        result[f'acf_lag{lag}'] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and min(np.std(a[ok]), np.std(b[ok])) > 0 else np.nan
    return result


def spearman_flight_ci(x, y, replicates=2000, seed=71):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5 or min(np.std(x), np.std(y)) == 0:
        return len(x), np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        ids = rng.integers(0, len(x), len(x))
        if min(np.std(x[ids]), np.std(y[ids])) > 0:
            samples.append(float(spearmanr(x[ids], y[ids]).statistic))
    lo, hi = np.quantile(samples, [.025, .975])
    return len(x), float(spearmanr(x, y).statistic), float(lo), float(hi)
