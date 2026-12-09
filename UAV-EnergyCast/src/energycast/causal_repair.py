"""Past-only repair with explicit receipt masks and measurement ages.

These are experimental inference policies. Masks/ages gate availability; they
are not silently appended to a point model trained on only three channels.
"""
import numpy as np

from .common_data import COMMON_FEATURES
from .sensor_stress import corrupt_observations


def received_telemetry(frame, flight_id, kind, value, seed, source_std):
    damage_kind = "unflagged_delay" if kind == "flagged_delay" else kind
    damaged = corrupt_observations(frame, flight_id, damage_kind, value, seed, source_std)
    timestamp = frame.source_time_s.to_numpy(float).copy()
    if kind == "flagged_delay":
        delay = int(value)
        original = timestamp.copy()
        timestamp[:delay] = np.nan
        timestamp[delay:] = original[:-delay]
    # Unflagged delay deliberately claims the current timestamp; its true age
    # is unavailable to a receiver and cannot be used by a causal safeguard.
    return damaged[list(COMMON_FEATURES)].to_numpy(float), timestamp


def forward_fill_with_age(values, times, observation_times, maximum_age_s):
    values = np.asarray(values, dtype=float)
    times = np.asarray(times, dtype=float)
    stamps = np.asarray(observation_times, dtype=float)
    if values.shape != (len(times), 3) or stamps.shape != times.shape or maximum_age_s < 0:
        raise ValueError("Aligned three-channel telemetry and nonnegative age limit required")
    if len(times) > 1 and not np.allclose(np.diff(times), 1.):
        raise ValueError("Consecutive 1 Hz times required")
    if (np.isfinite(stamps) & (stamps > times + 1e-9)).any():
        raise ValueError("Future measurement timestamp")
    mask = np.isfinite(values) & np.isfinite(stamps[:, None])
    filled = np.full_like(values, np.nan)
    age = np.full_like(values, np.inf)
    last_value = np.full(3, np.nan)
    last_time = np.full(3, np.nan)
    for index, time in enumerate(times):
        update = mask[index]
        last_value[update] = values[index, update]
        last_time[update] = stamps[index]
        current_age = time - last_time
        valid = np.isfinite(last_value) & np.isfinite(current_age) & (current_age >= -1e-9) & (current_age <= maximum_age_s + 1e-9)
        filled[index, valid] = last_value[valid]
        age[index] = np.where(np.isfinite(current_age), current_age, np.inf)
    return filled.astype(np.float32), mask, age


def repair_windows(frame, origins, values, observation_times, maximum_age_s=5., max_missing_fraction=.25, max_latest_age_s=2.):
    times = frame.time_s.to_numpy(float)
    indices = np.searchsorted(times, origins)
    if (indices >= len(times)).any() or (indices < 29).any() or not np.array_equal(times[indices], origins):
        raise ValueError("Origins must align with full 30 s histories")
    filled, mask, age = forward_fill_with_age(values, times, observation_times, maximum_age_s)
    x = np.stack([filled[i - 29:i + 1] for i in indices])
    masks = np.stack([mask[i - 29:i + 1] for i in indices])
    ages = np.stack([age[i - 29:i + 1] for i in indices])
    ff_valid = np.isfinite(x).all(axis=(1, 2)) & (x[:, :, 0] >= 0).all(axis=1)
    missing_fraction = (~masks).mean(axis=(1, 2))
    latest_age = ages[:, -1].max(axis=1)
    strict = ff_valid & masks.all(axis=(1, 2)) & (ages <= .6 + 1e-9).all(axis=(1, 2))
    guarded = ff_valid & (missing_fraction <= max_missing_fraction) & (latest_age <= max_latest_age_s)
    return x, dict(strict=strict, causal_ff5=ff_valid, mask_age_guard=guarded), dict(
        missing_fraction=missing_fraction, latest_age_s=latest_age, maximum_window_age_s=ages.max(axis=(1, 2)))
