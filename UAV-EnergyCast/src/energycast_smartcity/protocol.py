"""EXP78 request protocol: dataset constants from source-development flights and seeded episode generation.

configs/smart_city/EXP78_mission_protocol.json holds the rules; derive_constants() computes the dataset constants
from development flights only (train, validation, calibration splits) and generate_episode() builds an episode.
Every policy compared on an episode receives the identical fleet, launch times, geometry, stations and requests.
"""
from __future__ import annotations

import json
import math

import numpy as np

from energycast_smartcity.common import CONFIGS

DESIGN_PATH = CONFIGS / "EXP78_mission_protocol.json"
CONSTANTS_PATH = CONFIGS / "EXP78_protocol_constants.json"
DATASET_CODE = {"AMOVFLY": 0, "M100D": 1}


def design():
    return json.loads(DESIGN_PATH.read_text(encoding="utf-8"))


def constants():
    return json.loads(CONSTANTS_PATH.read_text(encoding="utf-8"))


def _draw_mission(rng, d):
    types = list(d["mission_types"])
    tp = np.array([d["mission_types"][k]["share"] for k in types])
    kind = types[int(rng.choice(len(types), p=tp / tp.sum()))]
    classes = list(d["route_classes"])
    cp = np.array([d["route_classes"][k]["share"] for k in classes])
    cls = classes[int(rng.choice(len(classes), p=cp / cp.sum()))]
    spec = d["mission_types"][kind]
    c = d["route_classes"][cls]
    if cls == "hover":
        travel = float(rng.uniform(*c["nominal_travel_round_trip_s"]))
        service = int(round(rng.uniform(*c["service_s"])))
        r = travel / 2.0
        target = travel + service
    else:
        target = float(rng.uniform(*c["nominal_total_s"]))
        service = int(spec["service_s"])
        r = max(3.0, (target - service - spec.get("segment_nominal_s", 0)) / 2.0)
    return kind, cls, service, r, target


def expected_busy_s(d, draws=200000, seed=0):
    """Expected nominal mission time of the frozen mixes (Monte Carlo with a fixed seed) + 1 s dispatch."""
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(draws):
        kind, cls, service, r, _ = _draw_mission(rng, d)
        tot += 2 * r + service + d["mission_types"][kind].get("segment_nominal_s", 0)
    return tot / draws + 1.0


def derive_constants():
    """Dataset constants from development flights only (train, validation, calibration); returns a JSON-able dict."""
    from energycast_smartcity.forecasters import flight_windows
    from energycast_v5.experiment_data import frames_for
    from energycast_v5.motion_data import splits
    d = design()
    tab = splits()
    out = dict(source="development flights (train, validation, calibration splits); test flights never read", datasets={})
    for ds in DATASET_CODE:
        dev = sorted(tab[(tab.dataset == ds) & tab.split.isin(["train", "validation", "calibration"])].flight_id)
        assert not set(dev) & set(tab[(tab.dataset == ds) & (tab.split == "test")].flight_id)
        frames = frames_for(dev)
        first, lengths, vmean, pmean = [], [], [], []
        for f in dev:
            fr = frames[f]
            o, _, _ = flight_windows(fr)
            if len(o):
                first.append(int(o[0]))
            v = fr.hspeed_mps.to_numpy(float)
            p = fr.power_w.to_numpy(float)
            lengths.append(len(fr))
            vmean.append(float(np.nansum(np.where(v >= 0, v, np.nan)) / len(fr)))
            pmean.append(float(np.nanmean(np.where(p >= 0, p, np.nan))))
        L = np.asarray(lengths, float)
        W = int(math.ceil(np.quantile(first, 0.9) / 10.0) * 10)
        S = int(round(np.median(L)))
        L25 = float(np.quantile(L, 0.25))
        v_ref = float(np.median(vmean))
        p_ref = float(np.median(pmean))
        e_ref = p_ref * float(np.median(L)) / 3600.0
        out["datasets"][ds] = dict(development_flights=len(dev), flights_with_window=len(first), first_window_q50_s=float(np.median(first)),
                                   first_window_q90_s=float(np.quantile(first, 0.9)), warm_up_W_s=W, length_median_s=float(np.median(L)),
                                   length_q25_s=L25, length_q10_s=float(np.quantile(L, 0.1)), launch_spread_S_s=S,
                                   request_window_s=[W, int(S + L25 - 30)], v_ref_mps=v_ref, mean_power_median_w=p_ref, e_ref_wh=e_ref,
                                   allowance_wh={str(b): b * e_ref for b in d["allowance"]["beta"]})
    out["expected_busy_s"] = expected_busy_s(d)
    out["utilisation_rho"] = 0.5
    return out


def station_spec(ds, n, c=None, d=None):
    c, d = c or constants(), d or design()
    v = c["datasets"][ds]["v_ref_mps"]
    cap = int(math.ceil(n / 6))
    return [(k, (float(xy[0]) * v, float(xy[1]) * v), cap, float(d["stations"]["charge_s"][k]))
            for k, xy in d["stations"].items() if k.startswith("S-")]


def generate_episode(stratum, n, seed, pool, c=None, d=None):
    """Fleet, launches, start positions, stations and requests of one episode (identical for every policy and budget)."""
    c, d = c or constants(), d or design()
    st = d["strata"][stratum]
    ds = st["fleet_dataset"]
    k = c["datasets"][ds]
    rng = np.random.default_rng([int(seed), int(n), DATASET_CODE[ds]])
    order = [str(x) for x in rng.permutation(sorted(pool))]
    flights = order[:n]
    S = int(k["launch_spread_S_s"])
    launch = {f: int(rng.integers(0, S + 1)) for f in flights}
    stations = station_spec(ds, n, c, d)
    pos = {f: stations[j % 3][1] for j, f in enumerate(flights)}
    v = k["v_ref_mps"]
    n_eff = n * k["length_median_s"] / (S + k["length_median_s"])
    lam = c["utilisation_rho"] * n_eff / c["expected_busy_s"]
    w0, w1 = k["request_window_s"]
    reqs, t, i = [], float(w0), 0
    while True:
        t += float(rng.exponential(1.0 / lam))
        if t > w1:
            break
        kind, cls, service, r, target = _draw_mission(rng, d)
        anchor = stations[int(rng.integers(0, 3))][1]
        ang = float(rng.uniform(0, 2 * np.pi))
        wp = [[anchor[0] + r * v * math.cos(ang), anchor[1] + r * v * math.sin(ang)]]
        seg = d["mission_types"][kind].get("segment_nominal_s", 0)
        if seg:
            a2 = float(rng.uniform(0, 2 * np.pi))
            wp.append([wp[0][0] + seg * v * math.cos(a2), wp[0][1] + seg * v * math.sin(a2)])
        reqs.append(dict(id=f"M-{i:03d}", kind=kind, route_class=cls, arrival_s=int(math.ceil(t)), priority=int(d["mission_types"][kind]["priority"]),
                         waypoints=wp, service_s=int(service), max_wait_s=int(d["request_rules"]["max_wait_s"]), deadline_s=None,
                         nominal_total_s=float(2 * r + service + seg)))
        i += 1
    return dict(stratum=stratum, fleet_dataset=ds, direction=st["direction"], fleet_size=n, seed=int(seed), flights=flights, launch=launch,
                positions=pos, stations=stations, requests=reqs, arrival_rate_per_s=lam)
