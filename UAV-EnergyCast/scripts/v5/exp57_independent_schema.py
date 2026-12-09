"""EXP57 independent-data eligibility check (schema, rights, sampling, exposure) for the KIOS candidate.

Reads ONLY non-outcome fields: flight/seq/uid/timestamp identifiers, position, wind and payload.
Battery voltage/current and velocity are checked for presence by column name only; their values
are not read, so no outcome is accessed before an independent protocol could be frozen.
Exposure test: KIOS flights are compared with the author-distributed MDFA/M100 derivative already
scored by this project (M100D), using position and wind sequences.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from energycast_v5.common import utc_now, write_json  # noqa: E402

RAW = PROJECT / "data/raw/independent/KIOS_M300_zenodo7643456"
CSV = RAW / "kios_drone_onboard_multimodal.csv"
OUT = PROJECT / "results/EXP57_generalization/independent"
SAFE = ["flight", "seq", "uid", "timestamp", "position_x", "position_y", "position_z", "altitude", "wind_speed", "wind_angle", "payload"]
REQUIRED_PRESENT = ["battery_voltage", "battery_current", "velocity_x", "velocity_y", "velocity_z"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    header = CSV.open(encoding="utf-8").readline().strip().split(";")
    rec = json.loads((RAW / "record.json").read_text(encoding="utf-8"))
    df = pd.read_csv(CSV, sep=";", usecols=SAFE)
    df["t"] = pd.to_numeric(df.timestamp, errors="coerce")          # integer Unix seconds (about 10 rows per second)
    rows = []
    for f, g in df.groupby("flight", sort=True):
        t = g.sort_values("seq").t.to_numpy(float)
        span = int(t.max() - t.min()) + 1
        covered = int(np.unique(t).size)
        rows.append(dict(flight=f, rows=len(g), uids=g.uid.nunique(), start_utc=str(pd.to_datetime(t.min(), unit="s", utc=True)),
                         end_utc=str(pd.to_datetime(t.max(), unit="s", utc=True)), duration_s=span - 1,
                         seconds_with_samples=covered, second_coverage=covered / span, mean_rows_per_second=len(g) / span,
                         timestamps_monotonic=bool((np.diff(t) >= 0).all()),
                         payload=";".join(map(str, sorted(g.payload.astype(str).unique())))))
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "kios_schema_per_flight.csv", index=False)

    # exposure: compare with the M100D (MDFA) frames already scored by the project
    man = [r for r in json.loads((PROJECT / "results/EXP33_data_feasibility_v1/dataset_manifest.json").read_text(encoding="utf-8"))
           if r["dataset"] != "AMOVFLY"]
    matches = []
    for r in man:
        z = np.load(PROJECT / r["path"], allow_pickle=True)
        k = int(r["source_reference"]["flight"])
        g = df[df.flight == k]
        if g.empty:
            matches.append(dict(mdfa_flight=k, kios_rows=0))
            continue
        mx, my, mw = z["local_x_m"].astype(float), z["local_y_m"].astype(float), z["wind_speed_mps"].astype(float)
        kx, ky, kw = g.position_x.to_numpy(float), g.position_y.to_numpy(float), g.wind_speed.to_numpy(float)
        # set-overlap of rounded position/wind triples (order- and resampling-robust)
        a = set(zip(np.round(mx, 2), np.round(my, 2), np.round(mw, 2)))
        b = set(zip(np.round(kx, 2), np.round(ky, 2), np.round(kw, 2)))
        a.discard((np.nan, np.nan, np.nan))
        inter = len(a & b)
        matches.append(dict(mdfa_flight=k, mdfa_flight_id=r["flight_id"], kios_rows=len(g), mdfa_rows=len(mx),
                            shared_position_wind_triples=inter, share_of_mdfa=inter / max(1, len(a))))
    mt = pd.DataFrame(matches)
    mt.to_csv(OUT / "kios_vs_m100d_exposure_check.csv", index=False)
    overlap = mt[mt.get("share_of_mdfa", pd.Series(dtype=float)).fillna(0) > .5] if "share_of_mdfa" in mt else mt.iloc[:0]
    cov = float(per.seconds_with_samples.sum() / (per.duration_s + 1).sum())
    summary = dict(
        created_utc=utc_now(), source=dict(doi="10.5281/zenodo.7643456", title=rec["metadata"]["title"], licence=rec["metadata"].get("license"),
                                           access=rec["metadata"].get("access_right"), file=CSV.name, bytes=CSV.stat().st_size,
                                           sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(), zenodo_md5=rec["files"][0].get("checksum")),
        columns=header, required_signals_present={c: c in header for c in REQUIRED_PRESENT},
        outcome_values_read=False, fields_read=SAFE,
        flights=int(per.shape[0]), rows=int(len(df)), mean_rows_per_second=float(len(df) / (per.duration_s + 1).sum()),
        second_coverage=cov, flights_meeting_1hz=int((per.second_coverage >= .95).sum()),
        exposure_method="rounded (0.01 deg) longitude/latitude/wind triples of each KIOS flight versus every M100D (MDFA) flight; MDFA stores "
                        "longitude/latitude under local_x_m/local_y_m (EXP51)", kios_extent_deg=dict(
            lon=[float(df.position_x.min()), float(df.position_x.max())], lat=[float(df.position_y.min()), float(df.position_y.max())]),
        m100d_flights_checked=len(mt), m100d_flights_with_majority_overlap=int(len(overlap)),
        flight_id_overlap=sorted(set(df.flight.unique()) & {int(r["source_reference"]["flight"]) for r in man})[:20],
    )
    rights_ok = (rec["metadata"].get("license") or {}).get("id") == "cc-by-4.0"
    signals_ok = all(summary["required_signals_present"].values())
    sampling_ok = bool(cov >= .95 and per.timestamps_monotonic.all())
    exposed = len(overlap) > 0
    summary["eligibility"] = dict(rights=rights_ok, signals=signals_ok, sampling_1hz=sampling_ok, untouched=not exposed,
                                  decision="ELIGIBLE" if (rights_ok and signals_ok and sampling_ok and not exposed) else "NOT_ELIGIBLE")
    write_json(OUT / "kios_eligibility.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("columns",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
