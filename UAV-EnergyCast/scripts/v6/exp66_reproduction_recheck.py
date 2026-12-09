"""EXP66 follow-up: NaN-aware re-check of the EXP58 reproduction (the original check is kept).

The EXP66 `run` stage compared the stored EXP58 decisions (read from CSV, unassigned rows have NaN in
flight_id and station_id) with the in-memory EXP66 decisions (unassigned rows have None) after
`astype(str)`, so 'nan' != 'None' counted every unassigned row as a mismatch and the file
exp58_reproduction_check.json says reproduced = false although no decision differs.

This script reads both decision logs from their stored CSV files, compares every shared column with a
NaN-aware rule (numeric columns to 1e-9), and writes exp58_reproduction_recheck.json next to the original.
decision_ms is wall-clock timing and is reported but not required to match. Nothing else is changed;
gate_I.json is not rewritten (its exp58_reproduced field refers to the original check).

    python scripts/v6/exp66_reproduction_recheck.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _v6path  # noqa: E402,F401
from energycast_v6.common import PROJECT, RunLog, sha256, utc_now, write_json  # noqa: E402

RES = PROJECT / "results"
OLD = RES / "EXP58_mission_decisions" / "mission_decisions.csv.gz"
NEW = RES / "EXP66_robust_mission_decisions" / "mission_decisions.csv.gz"
OUT = RES / "EXP66_robust_mission_decisions" / "exp58_reproduction_recheck.json"
V5_POLICIES = ["Random", "Nearest", "HighestBattery", "CurrentPower_ConstantSpeed", "MovingAverage", "V4_frozen",
               "Independent", "Joint_CEM_Net", "V5_method"]
KEY = ["episode", "policy", "mission_id"]
DECISION = ["assigned", "truth_evaluable", "completed", "reserve_violation", "false_rejection", "flight_id", "station_id"]
TIMING = ["decision_ms"]


def equal(a: pd.Series, b: pd.Series) -> pd.Series:
    same = (a == b) | (a.isna() & b.isna())
    na = pd.to_numeric(a, errors="coerce").astype(float)
    nb = pd.to_numeric(b, errors="coerce").astype(float)
    return same | ((na - nb).abs() <= 1e-9)


def main():
    log = RunLog("EXP66-reproduction-recheck", Path(__file__), note="NaN-aware re-check of the EXP58 reproduction")
    try:
        old = pd.read_csv(OLD)
        new = pd.read_csv(NEW)
        new = new[(new.scenario == "H_EXP58") & new.policy.isin(V5_POLICIES)]
        m = old.merge(new, on=KEY, how="outer", suffixes=("_old", "_new"), indicator=True)
        shared = [c for c in old.columns if c in new.columns and c not in KEY]
        both = m[m["_merge"] == "both"]
        mism = {c: int((~equal(both[f"{c}_old"], both[f"{c}_new"])).sum()) for c in shared}
        required = [c for c in shared if c not in TIMING]
        out = dict(created_utc=utc_now(), original_check="exp58_reproduction_check.json (kept unchanged)",
                   reason="the original check compared astype(str) values of a CSV-read frame (NaN) with an in-memory frame (None)",
                   old_file=str(OLD.relative_to(PROJECT)), old_sha256=sha256(OLD), new_file=str(NEW.relative_to(PROJECT)),
                   new_sha256=sha256(NEW), rows_old=len(old), rows_new=len(new), unmatched=int((m["_merge"] != "both").sum()),
                   compared_columns=shared, decision_columns=DECISION, timing_columns_not_required=TIMING,
                   mismatches_nan_aware=mism, decision_mismatches=sum(mism.get(c, 0) for c in DECISION),
                   reproduced=bool((m["_merge"] == "both").all() and not any(mism[c] for c in required)))
        write_json(OUT, out)
        print(out["reproduced"], {k: v for k, v in mism.items() if v})
        log.close("completed", str(OUT.relative_to(PROJECT)), note=f"reproduced {out['reproduced']}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
