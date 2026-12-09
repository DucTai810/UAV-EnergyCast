"""Local energy-budget distance (manuscript section on Local Energy-Budget Distance Estimation; directive section 8).

One shared function for the experiments, the simulator's risk-aware policy and the application API.

For per-second forecast trajectories P(t+h) (W) and v(t+h) (m/s), h = 1..60:
    E(h) = sum_{k<=h} P(t+k) x 1 s / 3600   (Wh)       D(h) = sum_{k<=h} v(t+k) x 1 s   (m)
For a declared local allowance A(t) > 0 (Wh, a simulated energy allowance at the origin, not a battery capacity,
not a state of charge), the threshold-crossing time tau is the first h with E(h) >= A, linear within the crossing
second; the threshold distance is the path length up to tau. If E(60) < A the threshold is not reached: tau = 60
and the distance is the 60-s path length (horizon truncation). The convention is
energycast_v5.range_tasks.crossing_within, exactly as in EXP74. A threshold distance is a forecast path length, not
a geographic reachable radius and not a measured maximum range.
"""
from __future__ import annotations

import numpy as np

from energycast_v5.range_tasks import crossing_within

HORIZON = 60


def local_budget_distance(power, speed, allowance_wh):
    """Vectorised: power, speed (n, >=60) or (>=60,), allowance (n,) or scalar > 0. Returns a dict of arrays."""
    single = np.ndim(power) == 1
    p = np.atleast_2d(np.asarray(power, float))[:, :HORIZON]
    v = np.atleast_2d(np.asarray(speed, float))[:, :HORIZON]
    a = np.broadcast_to(np.asarray(allowance_wh, float), (len(p),)).astype(float)
    if (a <= 0).any():
        raise ValueError("the local allowance must be > 0 Wh")
    tau, crossed, dist = crossing_within(p, v, a, HORIZON)
    out = dict(tau_s=tau, crossed=crossed, distance_m=dist, truncated=~crossed, cum_energy_wh=np.cumsum(p, 1) / 3600.0,
               cum_distance_m=np.cumsum(v, 1), allowance_wh=a)
    if single:
        out = {k: (val[0] if np.ndim(val) >= 1 else val) for k, val in out.items()}
    return out
