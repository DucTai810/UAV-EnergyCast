"""EXP81 risk factor calibration on source-development mission probes (configs/smart_city/EXP81_risk_calibration.json).

Usage: exp81_risk_calibration.py
"""
import json
import math
from pathlib import Path

import _scpath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_smartcity.common import CONFIGS, RESULTS, RunLog, environment, git_state, rel, result_dir, sha256, utc_now, write_json
from energycast_smartcity.episodes import replay_mission
from energycast_smartcity.fleet import ForecastView, load_flight
from energycast_smartcity.forecasters import DIRECTIONS, SOURCE
from energycast_smartcity.protocol import _draw_mission, constants, design
from energycast_v5.experiment_data import frames_for

CFG_PATH = CONFIGS / "EXP81_risk_calibration.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
OUT = result_dir("EXP81")
QS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
METHODS = tuple(CFG["methods"])


class _U:
    def __init__(self, rec, k):
        self.flight_id, self.k, self.L, self.store_row = rec.flight_id, k, len(rec.power), rec.store_row


def probes(d, man, dsg, cst):
    rows = []
    src = SOURCE[d]
    v_ref = cst["datasets"][src]["v_ref_mps"]
    fl = man[(man.direction == d) & man.role.isin(["source_validation", "source_calibration"])]
    assert set(fl.role) <= {"source_validation", "source_calibration"}
    frames = frames_for(fl.flight_id.tolist())
    for i, r in enumerate(fl.itertuples()):
        rec = load_flight(d, r.flight_id, frames[r.flight_id])
        view = ForecastView({r.flight_id: rec})
        rng = np.random.default_rng([8101, i, DIRECTIONS.index(d)])
        origins = rec.store["origin_s"].astype(int)
        for k in origins[::10]:
            kind, cls, service, rr, target = _draw_mission(rng, dsg)
            seg = dsg["mission_types"][kind].get("segment_nominal_s", 0)
            go, back = (rr + seg) * v_ref, rr * v_ref
            truth = replay_mission(rec.power, rec.speed, int(k), go, service, back)
            u = _U(rec, int(k))
            for m in METHODS:
                p, v = view.means(u, m)
                plannable = v >= 0.1 and p >= 1
                planned_s = (go + back) / v + service if plannable else np.nan
                e_plan = p * planned_s / 3600.0 if plannable else np.nan
                rows.append(dict(direction=d, role=r.role, flight_id=r.flight_id, origin_s=int(k), method=m, mission_type=kind, route_class=cls,
                                 go_m=go, back_m=back, service_s=service, plannable=plannable, planned_s=planned_s, planned_energy_wh=e_plan,
                                 validated=bool(plannable and planned_s <= 60), evaluable=truth["evaluable"], censor_reason=truth["reason"],
                                 true_s=truth["duration_s"], true_energy_wh=truth["energy_wh"],
                                 ratio=(truth["energy_wh"] / e_plan) if truth["evaluable"] and plannable and e_plan > 0 else np.nan))
    return rows


def main():
    log = RunLog("EXP81-risk-calibration", Path(__file__))
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        man = pd.read_csv(RESULTS / "EXP77_mission_simulator_correction/forecast_store_manifest.csv")
        dsg, cst = design(), constants()
        P = pd.DataFrame([row for d in DIRECTIONS for row in probes(d, man, dsg, cst)])
        P.to_csv(OUT / "probes.csv.gz", index=False)
        kappa, cover, counts = {}, [], []
        for (d, m), g in P.groupby(["direction", "method"]):
            fit = g[(g.role == "source_validation") & g.evaluable & g.plannable]
            assert (fit.role == "source_validation").all()
            chk = g[(g.role == "source_calibration") & g.evaluable & g.plannable]
            kappa.setdefault(d, {})[m] = {}
            for cls, sel in (("validated", True), ("extrapolated", False)):
                f = fit[fit.validated == sel].ratio.to_numpy()
                c = chk[chk.validated == sel].ratio.to_numpy()
                kappa[d][m][cls] = {}
                for q in QS:
                    if len(f) >= 20:
                        k = max(1.0, float(np.quantile(f, q, method="higher")))
                        status = "fitted"
                    else:
                        k = None
                        status = f"NOT_FITTED ({len(f)} evaluable probes < 20)"
                    kappa[d][m][cls][str(q)] = k
                    cover.append(dict(direction=d, method=m, plan_class=cls, q=q, kappa=k, status=status, fit_probes=len(f), check_probes=len(c),
                                      check_coverage=float(np.mean(c <= k)) if k is not None and len(c) else np.nan))
            for role, h in g.groupby("role"):
                counts.append(dict(direction=d, method=m, role=role, probes=len(h), plannable=int(h.plannable.sum()), evaluable=int(h.evaluable.sum()),
                                   evaluable_plannable=int((h.evaluable & h.plannable).sum()),
                                   censored_recording_end=int((h.censor_reason == "recording_end").sum()),
                                   censored_gap=int(h.censor_reason.isin(["power_gap", "speed_gap"]).sum()),
                                   validated_share=float(h[h.plannable].validated.mean()) if h.plannable.any() else np.nan))
        # fallback for classes with too few probes: the validated factor of the same direction and method (documented)
        for d in kappa:
            for m in kappa[d]:
                for q in map(str, QS):
                    if kappa[d][m]["extrapolated"][q] is None:
                        kappa[d][m]["extrapolated"][q] = kappa[d][m]["validated"][q]
                    if kappa[d][m]["validated"][q] is None:
                        kappa[d][m]["validated"][q] = kappa[d][m]["extrapolated"][q]
        sv = P[(P.role == "source_validation") & (P.method == "Reliability_Selected") & P.plannable]
        t_norm = {d: float(g.planned_s.median()) for d, g in sv.groupby("direction")}
        pd.DataFrame(cover).to_csv(OUT / "kappa_coverage.csv", index=False)
        pd.DataFrame(counts).to_csv(OUT / "probe_counts.csv", index=False)
        write_json(OUT / "kappa_lock.json", dict(created_utc=utc_now(), config_sha256=sha256(CFG_PATH), fitted_on="source-validation probes only",
                                                 primary_q=0.9, kappa=kappa, t_norm_s=t_norm,
                                                 fallback="a class with < 20 evaluable probes takes the other class's factor (see kappa_coverage.csv status)"))
        write_json(OUT / "record.json", dict(created_utc=utc_now(), probes=len(P), environment=environment(), git=git_state()))
        log.close("completed", rel(OUT), note=f"{len(P)} probe rows")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
