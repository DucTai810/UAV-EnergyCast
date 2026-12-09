"""Fleet inputs of the corrected simulator: recorded flights and the causal forecast store of one model direction.

ForecastView.at(u, method) returns the forecast issued at the UAV's current replay pointer k, read from the store
row of origin k. A store row of origin k was computed from recorded rows k-29..k only, so a policy calling at()
never sees a value recorded after k.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from energycast_smartcity.common import STORE
from energycast_smartcity.forecasters import METHODS, trajectory

STORE_DIR = STORE / "forecast_store"


@dataclass
class FlightRecord:
    flight_id: str
    direction: str
    power: np.ndarray
    speed: np.ndarray
    valid_origin: np.ndarray
    store_row: np.ndarray
    store: dict


def load_flight(direction: str, flight_id: str, frame) -> FlightRecord:
    """Recorded power/speed of one flight (frame from energycast_v5.experiment_data.frames_for) and its store."""
    z = np.load(STORE_DIR / direction / f"{flight_id}.npz")
    store = {k: z[k] for k in z.files}
    sel = STORE / "selection" / direction / f"{flight_id}.npz"
    if sel.exists():                                   # EXP79 causal selection trajectories (same origins)
        zs = np.load(sel)
        if not np.array_equal(zs["origin_s"], store["origin_s"]):
            raise ValueError(f"{flight_id}: selection origins differ from the store")
        store.update({k: zs[k] for k in zs.files if k != "origin_s"})
    n = len(frame)
    if int(store["recording_rows"]) != n:
        raise ValueError(f"{flight_id}: store built for {int(store['recording_rows'])} rows, frame has {n}")
    origins = store["origin_s"].astype(int)
    row = np.full(n, -1, int)
    row[origins] = np.arange(len(origins))
    valid = row >= 0
    return FlightRecord(flight_id, direction, frame.power_w.to_numpy(float), frame.hspeed_mps.to_numpy(float), valid, row, store)


class ForecastView:
    """Causal forecast access for the policies (one model direction per fleet)."""

    def __init__(self, records: dict):
        self.records = records
        self._means = {}

    def _mean(self, flight_id, method):
        key = (flight_id, method)
        if key not in self._means:
            pw, sp = trajectory(self.records[flight_id].store, method)
            self._means[key] = (pw.mean(1), sp.mean(1))
        return self._means[key]

    def row(self, u):
        if not (0 <= u.k < u.L):
            return -1
        return int(u.store_row[u.k])

    def means(self, u, method):
        """(60-s mean power W, 60-s mean ground speed m/s) issued at the current pointer, or None."""
        r = self.row(u)
        if r < 0:
            return None
        pm, vm = self._mean(u.flight_id, method)
        return float(pm[r]), float(vm[r])

    def at(self, u, method):
        """Full 60-s trajectories issued at the current pointer, or None."""
        r = self.row(u)
        if r < 0:
            return None
        pw, sp = trajectory(self.records[u.flight_id].store, method, rows=[r])
        return pw[0], sp[0]

    def field(self, u, name):
        r = self.row(u)
        if r < 0:
            return None
        return self.records[u.flight_id].store[name][r]


def methods():
    return tuple(METHODS)
