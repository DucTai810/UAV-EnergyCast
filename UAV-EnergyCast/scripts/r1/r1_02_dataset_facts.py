"""R1 Phase 1, WP1.3 and WP1.4: dataset facts computed from the flight metadata and the stored eligibility records.

1. AMOVFLY flights per UAV and scenario, from the hashed flight inventory the studies used (data/metadata/flight_splits.csv),
   compared with the dataset's own Flight_info.csv.
2. The UAVs in each leave-one-scenario-out fold (held-out scenario: UAVs tested, UAVs left in training, UAVs unseen).
3. The two other public datasets examined and excluded (ArduLogs, EXP41; IDF-DS, EXP47), from their stored records.

Reads only; writes results/R1_dataset_facts/. Post hoc and descriptive: nothing is fitted. Run with -I (third-party files).

    python -I -X utf8 scripts/r1/r1_02_dataset_facts.py
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
JOURNAL = PROJECT.parent
OUT = PROJECT / "results" / "R1_dataset_facts"
SPLITS = PROJECT / "data" / "metadata" / "flight_splits.csv"
FLIGHT_INFO = JOURNAL / "AMOVFLY-Dataset-main" / "Flight_info.csv"
ARDU_SUBSET = PROJECT / "results" / "EXP41_independent_validation_v1" / "locked_subset_eligibility_v2.csv"
ARDU_GATE = PROJECT / "results" / "EXP41_independent_validation_v1" / "sensor_validity_gate_v1.json"
IDF_AUDIT = PROJECT / "results" / "EXP47_independent_validation" / "eligibility_audit.csv"
IDF_META = PROJECT / "results" / "EXP47_independent_validation" / "zenodo_metadata.json"
REGISTRY = PROJECT / "results" / "EXP47_independent_validation" / "final_candidate_registry.json"
SCENARIOS = ["FAFS", "FAVS", "VAFS", "VAVS", "Random"]
INPUTS = []


def read(p):
    b = p.read_bytes()
    INPUTS.append(dict(path=p.relative_to(JOURNAL).as_posix(), sha256=hashlib.sha256(b).hexdigest(), bytes=len(b)))
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(read(SPLITS))
    assert d.flight_id.is_unique
    t = pd.crosstab(d.uav_id, d.scenario).reindex(columns=SCENARIOS, fill_value=0)
    t["Total"] = t.sum(axis=1)
    t.loc["Total"] = t.sum()
    t.index.name = "uav"
    t.to_csv(OUT / "amovfly_flights_by_uav_and_scenario.csv", lineterminator="\n")

    folds = []
    for s in SCENARIOS:
        test = sorted(d.loc[d.scenario == s, "uav_id"].unique())
        train = sorted(d.loc[d.scenario != s, "uav_id"].unique())
        folds.append(dict(held_out_scenario=s, test_flights=int((d.scenario == s).sum()), uavs_tested=";".join(test),
                          uavs_in_training=";".join(train), uavs_tested_but_unseen=";".join(sorted(set(test) - set(train))),
                          one_uav_tested=len(test) == 1, scenario_and_uav_confounded=len(test) == 1 or bool(set(test) - set(train))))
    folds = pd.DataFrame(folds)
    folds.to_csv(OUT / "amovfly_loso_fold_uavs.csv", index=False, lineterminator="\n")

    fi = pd.read_csv(read(FLIGHT_INFO))
    fi["uav_id"] = "Uav" + fi["Uav"].astype(str).str.strip()
    names_fi, names_sp = set(fi.FlightName.astype(str).str.strip()), set(d.flight_id)
    t_fi = pd.crosstab(fi.uav_id, fi["Data Dir"]).reindex(columns=SCENARIOS, fill_value=0)
    comp = dict(flight_inventory_rows=len(d), flight_info_rows=len(fi),
                in_inventory_not_in_flight_info=sorted(names_sp - names_fi), in_flight_info_not_in_inventory=sorted(names_fi - names_sp),
                cells_that_differ={f"{u}|{s}": dict(inventory=int(t.loc[u, s]), flight_info=int(t_fi.loc[u, s]) if u in t_fi.index else 0)
                                   for u in t.index if u != "Total" for s in SCENARIOS
                                   if (int(t_fi.loc[u, s]) if u in t_fi.index else 0) != int(t.loc[u, s])})
    (OUT / "amovfly_inventory_comparison.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8", newline="\n")

    sub = pd.read_csv(read(ARDU_SUBSET))
    gate = json.loads(read(ARDU_GATE).read_text(encoding="utf-8"))
    rec = gate["records"]
    assert len(rec) == 1 and int(sub.eligible.sum()) == 1, (len(rec), int(sub.eligible.sum()))
    rec = rec[0]
    reg = {c["dataset"]: c for c in json.loads(read(REGISTRY).read_text(encoding="utf-8"))["candidates"]}
    idf = pd.read_csv(read(IDF_AUDIT))
    meta = json.loads(read(IDF_META).read_text(encoding="utf-8"))
    ex = pd.DataFrame([
        dict(dataset="ArduLogs", record_doi=reg["ArduLogs"]["original_source"].replace("https://doi.org/", ""), study="EXP41",
             units_examined=len(sub), unit="log", eligible_units=int(sub.eligible.sum()), eligible_recording=rec["recording"],
             eligible_seconds=rec["canonical_seconds"], eligible_finite_power_seconds=rec["finite_power_seconds"],
             eligible_nonzero_power_seconds=rec["nonzero_finite_power_seconds"],
             eligible_median_ground_speed_mps=rec["median_ground_speed_mps"], platform_as_recorded="ArduCopter logs",
             status=reg["ArduLogs"]["status"], reason=gate["reason"]),
        dict(dataset="IDF-DS", record_doi=meta["doi"], study="EXP47", units_examined=len(idf), unit="log",
             eligible_units=int((idf.status == "ELIGIBLE").sum()), eligible_recording="", eligible_seconds=int(idf.seconds.sum()),
             eligible_finite_power_seconds=int(idf.finite_power.sum()), eligible_nonzero_power_seconds=int(idf.positive_power.sum()),
             eligible_median_ground_speed_mps=float("nan"), platform_as_recorded=meta["metadata"]["title"],
             status=reg["IDF-DS"]["status"], reason="fixed-wing aircraft (record title); the development datasets are multirotor"),
    ])
    assert "fixed-wing" in ex.loc[1, "platform_as_recorded"].lower()
    ex.to_csv(OUT / "excluded_datasets.csv", index=False, lineterminator="\n")

    pd.DataFrame(INPUTS).to_csv(OUT / "inputs_sha256.csv", index=False, lineterminator="\n")
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   status="post hoc, descriptive; counts from stored metadata; nothing fitted",
                   amovfly_flights=int(t.loc["Total", "Total"]), amovfly_uavs=int(len(t) - 1),
                   folds_with_one_uav_tested=folds.loc[folds.one_uav_tested, "held_out_scenario"].tolist(),
                   folds_with_an_unseen_uav=folds.loc[folds.uavs_tested_but_unseen != "", "held_out_scenario"].tolist(),
                   folds_confounded=folds.loc[folds.scenario_and_uav_confounded, "held_out_scenario"].tolist(),
                   inventory_vs_flight_info=dict(inventory=comp["flight_inventory_rows"], flight_info=comp["flight_info_rows"],
                                                 differ=comp["cells_that_differ"]),
                   excluded=ex[["dataset", "units_examined", "eligible_units", "status"]].to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(t.to_string())
    print(folds.to_string())
    print(json.dumps(comp, indent=1)[:1500])
    print(ex.T.to_string())


if __name__ == "__main__":
    main()
