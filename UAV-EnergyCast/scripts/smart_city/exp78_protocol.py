"""EXP78 request protocol: derive the dataset constants from development flights, then inventory the episodes.

    exp78_protocol.py derive      writes configs/smart_city/EXP78_protocol_constants.json (write-once; development flights only)
    exp78_protocol.py inventory   writes results/EXP78_mission_scenario_validity/request_inventory.csv and episode_inventory.csv
                                  (request counts by stratum, class and type; no policy is run and no outcome is scored)
"""
import sys
from pathlib import Path

import _scpath  # noqa: F401
import pandas as pd

from energycast_smartcity.common import RunLog, freeze, rel, result_dir, sha256, utc_now, write_json
from energycast_smartcity.protocol import CONSTANTS_PATH, DESIGN_PATH, constants, derive_constants, design, generate_episode

OUT = result_dir("EXP78")


def pools():
    from energycast_v5.motion_data import splits
    tab = splits()
    return {ds: sorted(tab[(tab.dataset == ds) & (tab.split == "test")].flight_id) for ds in ("AMOVFLY", "M100D")}


def main(mode):
    log = RunLog(f"EXP78-protocol-{mode}", Path(__file__))
    try:
        if mode == "derive":
            c = derive_constants()
            c.update(created_utc=utc_now(), design_sha256=sha256(DESIGN_PATH))
            freeze(CONSTANTS_PATH, c)
            log.close("completed", rel(CONSTANTS_PATH))
            return
        d, c, pl = design(), constants(), pools()
        OUT.mkdir(parents=True, exist_ok=True)
        reqs, eps = [], []
        for stratum, st in d["strata"].items():
            for n in d["fleet_sizes"]:
                for seed in d["seeds"]:
                    e = generate_episode(stratum, n, seed, pl[st["fleet_dataset"]], c, d)
                    eps.append(dict(stratum=stratum, fleet_dataset=e["fleet_dataset"], direction=e["direction"], fleet_size=n, seed=seed,
                                    requests=len(e["requests"]), arrival_rate_per_s=e["arrival_rate_per_s"], first_launch_s=min(e["launch"].values()),
                                    last_launch_s=max(e["launch"].values()), flights=";".join(e["flights"])))
                    for r in e["requests"]:
                        reqs.append(dict(stratum=stratum, fleet_size=n, seed=seed, id=r["id"], kind=r["kind"], route_class=r["route_class"],
                                         arrival_s=r["arrival_s"], service_s=r["service_s"], nominal_total_s=r["nominal_total_s"],
                                         waypoints=len(r["waypoints"])))
        pd.DataFrame(eps).to_csv(OUT / "episode_inventory.csv", index=False)
        pd.DataFrame(reqs).to_csv(OUT / "request_inventory.csv", index=False)
        write_json(OUT / "inventory_record.json", dict(created_utc=utc_now(), design_sha256=sha256(DESIGN_PATH),
                                                       constants_sha256=sha256(CONSTANTS_PATH), episodes=len(eps), requests=len(reqs),
                                                       outcomes_scored=False))
        log.close("completed", rel(OUT), note=f"{len(eps)} episodes, {len(reqs)} requests")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
