"""EXP57 KIOS, post-freeze Amendment 1 (unit conversion). EXPLORATORY; it never replaces the confirmatory result.

The frozen protocol (results/EXP57_generalization/independent_protocol.json, sha256 recorded below) computed
power_w = battery_voltage x battery_current assuming volts and amperes. Its pre-declared unit check then
returned NOT_EVALUABLE: the median gridded power was about 8.5e8 "W". The raw KIOS columns are in millivolts
and milliamperes (raw battery_voltage 43,239-52,285; raw battery_current median 18,804), which the Zenodo
description does not state.

Amendment 1 changes exactly one rule: voltage and current are divided by 1000 before power is formed.
Everything else (models, checkpoints, code, windows, metrics, exclusions, criteria, bootstrap) is the frozen
protocol, verified by its own hash check. What had been seen before this amendment was written: the motion
audit, the median gridded power and the per-flight mean power and speed (kios_flight_quality.csv). No model
prediction or error on KIOS had been computed.

    python exp57_independent_amendment.py write      # writes and hashes the amendment (commit it before evaluating)
    python exp57_independent_amendment.py evaluate   # refuses unless the amendment exists and this file is unchanged

Writes results/EXP57_generalization/independent/amendment_1/ (the confirmatory files are not touched).
"""
from __future__ import annotations

import hashlib
import json

import _v5path  # noqa: F401
import pandas as pd

import exp57_independent as base
from energycast_v5.common import RESULTS, sha256, utc_now, write_json

AMEND = RESULTS / "EXP57_generalization/independent_protocol_amendment_1.json"
OUT = base.OUT / "amendment_1"
SCALE = 1000.0


def raw_unit_evidence():
    d = pd.read_csv(base.DATA, sep=";", usecols=["battery_voltage", "battery_current"])
    return {c: dict(min=float(d[c].min()), median=float(d[c].median()), max=float(d[c].max())) for c in d.columns}


def write_amendment():
    if AMEND.exists():
        raise SystemExit("Amendment 1 already exists; it is never overwritten")
    proto = base.verify_protocol()                               # the frozen protocol and every hash it lists are unchanged
    confirm = json.loads((base.OUT / "independent_results.json").read_text(encoding="utf-8"))
    if confirm.get("status") != "NOT_EVALUABLE" or confirm.get("protocol_sha256") != proto["protocol_sha256"]:
        raise SystemExit("Amendment 1 applies only to the NOT_EVALUABLE confirmatory run of the frozen protocol")
    body = dict(
        created_utc=utc_now(),
        base_protocol_sha256=proto["protocol_sha256"],
        status_label="EXPLORATORY_POST_FREEZE_AMENDMENT",
        confirmatory_result=dict(status=confirm["status"], reason=confirm["reason"], median_power_w_as_computed=confirm["median_power_w"],
                                 file="results/EXP57_generalization/independent/independent_results.json"),
        change="voltage_v = battery_voltage / 1000 and current_a = battery_current / 1000 before power_w = voltage_v x current_a "
               "(raw columns are millivolts and milliamperes); no other rule changes",
        unit_evidence=raw_unit_evidence(),
        seen_before_amendment=["motion audit (passed)", "median gridded power under the frozen rule",
                               "per-flight mean power and mean horizontal speed (kios_flight_quality.csv)"],
        not_seen_before_amendment=["any model prediction, error, ratio or bootstrap on KIOS"],
        reporting_rule="Amended results are reported only as exploratory and next to the confirmatory NOT_EVALUABLE status; "
                       "they do not count as the pre-registered independent test of Gate G",
        amendment_code_sha256=sha256(base.PROJECT / "scripts/v5/exp57_independent_amendment.py"),
    )
    body["amendment_sha256"] = hashlib.sha256(base._canonical(body).encode()).hexdigest()
    write_json(AMEND, body)
    print("amendment written", body["amendment_sha256"])
    return body


def evaluate():
    if not AMEND.exists():
        raise SystemExit("write the amendment first")
    amend = json.loads(AMEND.read_text(encoding="utf-8"))
    if hashlib.sha256(base._canonical({k: v for k, v in amend.items() if k != "amendment_sha256"}).encode()).hexdigest() != amend["amendment_sha256"]:
        raise SystemExit("Amendment file was edited after it was written")
    if sha256(base.PROJECT / "scripts/v5/exp57_independent_amendment.py") != amend["amendment_code_sha256"]:
        raise SystemExit("Amendment code changed since the amendment was written")
    orig_grids = base.grids

    def grids_si():
        out = orig_grids()
        for d in out.values():
            d["voltage_v"] = d["voltage_v"] / SCALE
            d["current_a"] = d["current_a"] / SCALE
            d["power_w"] = d["voltage_v"] * d["current_a"]
        return out

    OUT.mkdir(parents=True, exist_ok=True)
    base.grids, base.OUT = grids_si, OUT                         # same evaluation code, outputs to amendment_1/
    base.evaluate()
    res_path = OUT / "independent_results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    res.update(status_label=amend["status_label"], amendment_sha256=amend["amendment_sha256"],
               confirmatory_status=amend["confirmatory_result"]["status"])
    write_json(res_path, res)
    print("labelled", res_path)


if __name__ == "__main__":
    import sys
    {"write": write_amendment, "evaluate": evaluate}[sys.argv[1]]()
