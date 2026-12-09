"""EXP65 eligibility audit of the KIOS 2024 export (Zenodo 13682870), in two separately logged stages.

    python exp65_schema_audit.py schema   # identifiers, timestamps, positions, wind, payload, labels only (no outcome field)
    python exp65_schema_audit.py units    # REGISTERED EXPOSURE: pooled raw ranges of battery voltage/current and velocity

Stage 'schema' never reads battery voltage, battery current or velocity values. It checks the header (BOM, repeated
'flight' column), per-flight sampling, rights, and exposure: every 2024 flight is compared with the seven KIOS 2023
flights already scored by V5 (Zenodo 7643456: absolute time overlap and exact (timestamp, longitude, latitude) row
matches) and with the M100D and AMOVFLY cohorts (geographic extent and calendar years).

Stage 'units' is needed because neither the Zenodo description nor the DJI Onboard SDK telemetry header states battery
units, and the V5 KIOS run failed on exactly this point. It reads, pooled over all eligible (untouched) flights together,
the 1st/50th/99th percentiles of raw battery_voltage and battery_current, the pooled median electrical power under the
mV/mA rule, and the pooled EXP51 motion-consistency statistics (velocity speed versus position-derived speed). It never
computes a per-flight power, an energy, a model prediction or an error. Decision rules (fixed here, before the run):
  voltage in mV   if the pooled median raw voltage lies in [10,000, 60,000] (a 10-60 V pack; M300 TB60 is nominally 52.8 V)
  current in mA   if the pooled median power, (V/1000)(I/1000), lies in [50, 5000] W (the V5 unit check)
  velocity in m/s if the EXP51 motion audit passes (velocity available >= 0.95, Pearson >= 0.90, path ratio in [0.90, 1.10])
  timestamps      integer Unix seconds if consecutive distinct values differ by 1 s in >= 95% of steps and rows/s is 5-15
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd

from energycast_v6.common import PROJECT, RESULTS, RunLog, sha256, utc_now, write_json
from energycast_v6.independent import (SAFE_2024, duplicate_flight_agreement, power_w_from_raw, raw_frames, read_columns,
                                       read_header)

sys.path.insert(0, str(PROJECT / "scripts"))
from audit_range_feasibility import causal_derived  # noqa: E402
from exp51_motion_audit import frame_check  # noqa: E402

RAW = PROJECT / "data/raw/independent/KIOS_M300_zenodo13682870"
CSV = RAW / "kios_2024_onboard_multimodal.csv"
OLD = PROJECT / "data/raw/independent/KIOS_M300_zenodo7643456/kios_drone_onboard_multimodal.csv"
OUT = RESULTS / "EXP65_independent_validation/schema"
CFG51 = json.loads((PROJECT / "configs/v5/EXP51_motion_audit.json").read_text(encoding="utf-8"))
MIN_FLIGHTS = 5


def per_flight(df):
    rows = []
    for f, g in df.groupby("flight", sort=True):
        g = g.sort_values("seq")
        t = pd.to_numeric(g.timestamp, errors="coerce").to_numpy(float)
        span = int(np.nanmax(t) - np.nanmin(t)) + 1
        u = np.unique(t[np.isfinite(t)])
        steps = np.diff(u)
        rows.append(dict(flight=int(f), rows=len(g), uids=int(g.uid.nunique()), start_unix=int(np.nanmin(t)), end_unix=int(np.nanmax(t)),
                         start_utc=str(pd.to_datetime(np.nanmin(t), unit="s", utc=True)),
                         end_utc=str(pd.to_datetime(np.nanmax(t), unit="s", utc=True)), duration_s=span - 1,
                         seconds_with_samples=int(u.size), second_coverage=u.size / span, mean_rows_per_second=len(g) / span,
                         unit_steps_share=float(np.mean(steps == 1)) if len(steps) else np.nan,
                         timestamps_monotonic=bool((np.diff(t) >= 0).all()), seq_unique=bool(g.seq.is_unique),
                         payload=";".join(map(str, sorted(g.payload.astype(str).unique()))),
                         logic_states=";".join(map(str, sorted(g.flight_logic_state.astype(str).unique())))[:200],
                         lon_min=float(g.position_x.min()), lon_max=float(g.position_x.max()),
                         lat_min=float(g.position_y.min()), lat_max=float(g.position_y.max())))
    return pd.DataFrame(rows)


def exposure_vs_kios2023(df, per):
    old = pd.read_csv(OLD, sep=";", usecols=["flight", "seq", "timestamp", "position_x", "position_y"])
    spans = old.groupby("flight").timestamp.agg(["min", "max"])
    keys = set(zip(old.timestamp.astype(int), np.round(old.position_x.astype(float), 7), np.round(old.position_y.astype(float), 7)))
    rows = []
    for r in per.itertuples():
        g = df[df.flight == r.flight]
        overl = [dict(kios2023_flight=int(k), seconds=int(max(0, min(r.end_unix, s["max"]) - max(r.start_unix, s["min"]) + 1)))
                 for k, s in spans.iterrows()]
        overl = [o for o in overl if o["seconds"] > 0]
        k2 = set(zip(g.timestamp.astype(int), np.round(g.position_x.astype(float), 7), np.round(g.position_y.astype(float), 7)))
        shared = len(k2 & keys)
        rows.append(dict(flight=r.flight, time_overlap_seconds=int(sum(o["seconds"] for o in overl)),
                         overlapping_2023_flights=";".join(str(o["kios2023_flight"]) for o in overl),
                         exact_row_matches=shared, share_of_2024_rows=shared / max(1, len(k2)),
                         exposed=bool(overl or shared > 0)))
    return pd.DataFrame(rows), dict(flights=int(spans.shape[0]), first_utc=str(pd.to_datetime(spans["min"].min(), unit="s", utc=True)),
                                    last_utc=str(pd.to_datetime(spans["max"].max(), unit="s", utc=True)))


def extents_of_scored_cohorts():
    man = json.loads((RESULTS / "EXP33_data_feasibility_v1/dataset_manifest.json").read_text(encoding="utf-8"))
    ext = {}
    for r in man:
        z = np.load(PROJECT / r["path"], allow_pickle=True)
        if r["dataset"] == "AMOVFLY":
            lat, lon = z["latitude_deg"].astype(float), z["longitude_deg"].astype(float)
        else:                                         # MDFA stores longitude/latitude under local_x_m/local_y_m (EXP51)
            lat, lon = z["local_y_m"].astype(float), z["local_x_m"].astype(float)
        ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180) & ((lat != 0) | (lon != 0))
        if not ok.any():
            continue
        e = ext.setdefault("M100D" if r["dataset"] != "AMOVFLY" else "AMOVFLY", dict(lat=[90, -90], lon=[180, -180], flights=0))
        e["lat"] = [min(e["lat"][0], float(lat[ok].min())), max(e["lat"][1], float(lat[ok].max()))]
        e["lon"] = [min(e["lon"][0], float(lon[ok].min())), max(e["lon"][1], float(lon[ok].max()))]
        e["flights"] += 1
    return ext


def boxes_intersect(a, b):
    return not (a["lat"][1] < b["lat"][0] or b["lat"][1] < a["lat"][0] or a["lon"][1] < b["lon"][0] or b["lon"][1] < a["lon"][0])


def schema():
    log = RunLog("EXP65-schema-audit", Path(__file__), note="identifier/position/wind/payload/label fields only")
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        if (OUT / "kios2024_schema_audit.json").exists():
            raise SystemExit("schema audit already written; it is never overwritten")
        head = read_header(CSV)
        rec = json.loads((RAW / "record.json").read_text(encoding="utf-8"))
        df = read_columns(CSV, SAFE_2024, head["columns"])
        per = per_flight(df)
        exp_old, old_info = exposure_vs_kios2023(df, per)
        per = per.merge(exp_old, on="flight")
        ext = extents_of_scored_cohorts()
        box = dict(lat=[float(df.position_y.min()), float(df.position_y.max())], lon=[float(df.position_x.min()), float(df.position_x.max())])
        per["sampling_ok"] = (per.second_coverage >= .95) & per.timestamps_monotonic & per.seq_unique
        per["eligible"] = per.sampling_ok & ~per.exposed
        per.to_csv(OUT / "kios2024_schema_per_flight.csv", index=False)
        md = rec["metadata"]
        file_meta = rec["files"][0]
        md5 = hashlib.md5(CSV.read_bytes()).hexdigest()
        rights_ok = (md.get("license") or {}).get("id") == "cc-by-4.0" and md.get("access_right") == "open"
        signals = {c: c in head["columns"] for c in ("battery_voltage", "battery_current", "velocity_x", "velocity_y", "velocity_z")}
        n_elig = int(per.eligible.sum())
        summary = dict(
            created_utc=utc_now(), stage="schema", outcome_values_read=False, fields_read=SAFE_2024,
            source=dict(doi="10.5281/zenodo.13682870", title=md.get("title"), publication_date=md.get("publication_date"),
                        licence=md.get("license"), access=md.get("access_right"), related=md.get("related_identifiers"),
                        file=file_meta["key"], stored_as=CSV.name, bytes=CSV.stat().st_size, md5=md5,
                        zenodo_md5=file_meta.get("checksum"), md5_matches=f"md5:{md5}" == file_meta.get("checksum"), sha256=sha256(CSV)),
            header=dict(columns=head["columns"], bom=head["bom"], duplicate_names=head["duplicate_names"],
                        duplicate_flight_columns=duplicate_flight_agreement(CSV, head["columns"]),
                        new_versus_2023=[c for c in head["columns"] if c not in pd.read_csv(OLD, sep=";", nrows=0).columns]),
            signals_present=signals, flights=int(len(per)), rows=int(len(df)),
            timestamp_check=dict(median_rows_per_second=float(per.mean_rows_per_second.median()),
                                 min_unit_steps_share=float(per.unit_steps_share.min()),
                                 integer_unix_seconds=bool((per.unit_steps_share >= .95).all() and per.mean_rows_per_second.between(5, 15).all())),
            exposure=dict(kios2023=old_info, flights_overlapping_kios2023=int(per.exposed.sum()),
                          method="absolute Unix-time overlap with any KIOS 2023 flight, or any exact (timestamp, lon, lat) row match "
                                 "(7 decimals); either marks the 2024 flight as exposed",
                          kios2024_extent_deg=box, scored_cohort_extents_deg=ext,
                          extent_intersects={k: boxes_intersect(box, v) for k, v in ext.items()}),
            eligibility_rule=f"rights open CC-BY-4.0; all five signals present; second coverage >= 0.95, monotonic timestamps and unique seq; "
                             f"no overlap with KIOS 2023; no extent intersection with M100D or AMOVFLY; at least {MIN_FLIGHTS} eligible flights",
            eligible_flights=per.loc[per.eligible, "flight"].astype(int).tolist(), n_eligible=n_elig,
        )
        ok = rights_ok and all(signals.values()) and n_elig >= MIN_FLIGHTS and not any(summary["exposure"]["extent_intersects"].values()) \
            and summary["source"]["md5_matches"]
        summary["decision"] = "SCHEMA_ELIGIBLE_PENDING_UNITS" if ok else "NOT_ELIGIBLE"
        write_json(OUT / "kios2024_schema_audit.json", summary)
        log.close("completed", "results/EXP65_independent_validation/schema/", note=f"{summary['decision']} n_eligible={n_elig}")
        print(json.dumps({k: v for k, v in summary.items() if k not in ("header",)}, indent=1, default=str))
    except BaseException as e:
        log.close("failed", note=repr(e))
        raise


def units():
    log = RunLog("EXP65-unit-audit", Path(__file__), note="REGISTERED EXPOSURE: pooled raw V/I/velocity ranges; no model output")
    try:
        sch = json.loads((OUT / "kios2024_schema_audit.json").read_text(encoding="utf-8"))
        if sch["decision"] != "SCHEMA_ELIGIBLE_PENDING_UNITS":
            raise SystemExit("schema stage did not pass")
        if (OUT / "kios2024_unit_audit.json").exists():
            raise SystemExit("unit audit already written; it is never overwritten")
        elig = set(sch["eligible_flights"])
        frames = {f: g for f, g in raw_frames(CSV).items() if f in elig}
        raw = pd.concat(frames.values(), ignore_index=True)
        vq = np.nanpercentile(raw.battery_voltage * 1000, [1, 50, 99])          # back to raw mV for the record
        iq = np.nanpercentile(raw.battery_current * 1000, [1, 50, 99])
        p = power_w_from_raw(raw.battery_voltage * 1000, raw.battery_current * 1000)
        med_p = float(np.nanmedian(p))
        # EXP51 motion audit on the causal 1 Hz grids, pooled
        th = CFG51["gate_A"]["per_dataset"]
        pos, vel, ratios, avail, hs_all = [], [], [], [], []
        for f, g in frames.items():
            d = causal_derived(g)
            hs, v_avg, dt, speeds, dzdt, vz_avg = frame_check("M100D", d)
            ok = (dt > .5) & (dt < 1.5)
            moving = ok & (v_avg >= CFG51["moving_threshold_mps"]) & np.isfinite(v_avg)
            s = speeds["geodetic"]
            m = moving & np.isfinite(s)
            pos.append(s[m]); vel.append(v_avg[m]); avail.append(np.isfinite(hs)); hs_all.append(hs[np.isfinite(hs)])
            if m.sum() >= 10:
                ratios.append(float(np.sum(s[m] * dt[m]) / np.sum(v_avg[m] * dt[m])))
        pv, vv = np.concatenate(pos), np.concatenate(vel)
        r = float(np.corrcoef(pv, vv)[0, 1]) if len(pv) > 10 else float("nan")
        a = float(np.concatenate(avail).mean())
        pr = float(np.median(ratios)) if ratios else float("nan")
        crit = dict(velocity_available=a >= th["velocity_available_fraction_min"],
                    pearson=bool(np.isfinite(r) and r >= th["position_vs_velocity_pearson_min"]),
                    path_ratio=bool(np.isfinite(pr) and th["median_flight_path_ratio_range"][0] <= pr <= th["median_flight_path_ratio_range"][1]))
        hq = np.percentile(np.concatenate(hs_all), [1, 50, 99])
        dec = dict(voltage_mV=bool(10000 <= vq[1] <= 60000), current_mA=bool(50 <= med_p <= 5000), velocity_mps=all(crit.values()),
                   timestamps_unix_seconds=bool(sch["timestamp_check"]["integer_unix_seconds"]))
        out = dict(created_utc=utc_now(), stage="units", registered_exposure=True,
                   exposure_scope="pooled over all eligible flights: raw voltage/current percentiles, pooled median power under the mV/mA rule, "
                                  "pooled motion-consistency statistics and pooled horizontal-speed percentiles; no per-flight power, "
                                  "energy, distance, model prediction or error was computed",
                   flights=sorted(int(f) for f in frames), raw_battery_voltage_p01_p50_p99=[float(x) for x in vq],
                   raw_battery_current_p01_p50_p99=[float(x) for x in iq], pooled_median_power_w_mV_mA_rule=med_p,
                   horizontal_speed_mps_p01_p50_p99=[float(x) for x in hq],
                   motion_audit=dict(velocity_available_fraction=a, pearson_r=r, moving_seconds=int(len(pv)), median_flight_path_ratio=pr,
                                     flights_with_ratio=len(ratios), criteria=crit),
                   documentation="Zenodo 13682870 description lists battery_voltage/battery_current without units; DJI OSDK "
                                 "dji_telemetry.hpp declares struct Battery {capacity; voltage; current; percentage} without unit "
                                 "comments; TOPIC_VELOCITY 'may be in body or ground frame based on settings in DJI Assistant 2'",
                   decisions=dec, decision="UNITS_VERIFIED" if all(dec.values()) else "UNITS_NOT_VERIFIED")
        write_json(OUT / "kios2024_unit_audit.json", out)
        log.close("completed", "results/EXP65_independent_validation/schema/kios2024_unit_audit.json", note=out["decision"])
        print(json.dumps(out, indent=1, default=str))
    except BaseException as e:
        log.close("failed", note=repr(e))
        raise


def followup():
    """Added after the schema stage (identifier and timestamp fields only): the two 'flight' columns disagree on most
    rows and nine flights span days; this stage describes both and the time-adjacency of the eligible flights, so the
    protocol can define independent bootstrap clusters. It does not change the eligible-flight list."""
    log = RunLog("EXP65-schema-followup", Path(__file__), note="identifier/timestamp fields only")
    try:
        if (OUT / "kios2024_schema_followup.json").exists():
            raise SystemExit("follow-up already written; it is never overwritten")
        sch = json.loads((OUT / "kios2024_schema_audit.json").read_text(encoding="utf-8"))
        head = read_header(CSV)
        pos = [i for i, c in enumerate(head["columns"]) if c == "flight"]
        tpos = head["columns"].index("timestamp")
        spos = head["columns"].index("seq")
        d = pd.read_csv(CSV, sep=";", header=0, usecols=pos + [tpos, spos], encoding="utf-8-sig", low_memory=False)
        d.columns = ["flight_a" if i == pos[0] else "flight_b" if i == pos[1] else head["columns"][i] for i in sorted(pos + [tpos, spos])]
        cross = (d.groupby("flight_a").flight_b.agg(lambda s: ";".join(f"{k}:{v}" for k, v in s.value_counts().sort_index().items()))
                 .rename("flight_b_value_counts").reset_index())
        segs = []
        for f, g in d.groupby("flight_a", sort=True):
            t = np.sort(pd.to_numeric(g.timestamp, errors="coerce").dropna().to_numpy(float))
            cut = np.flatnonzero(np.diff(t) > 60)
            starts, ends = np.r_[t[0], t[cut + 1]], np.r_[t[cut], t[-1]]
            segs.append(dict(flight=int(f), segments=len(starts), segment_durations_s=";".join(str(int(e - s)) for s, e in zip(starts, ends)),
                             segment_starts_utc=";".join(str(pd.to_datetime(s, unit="s", utc=True)) for s in starts)[:400]))
        segs = pd.DataFrame(segs).merge(cross, left_on="flight", right_on="flight_a").drop(columns="flight_a")
        segs.to_csv(OUT / "kios2024_schema_followup_per_flight.csv", index=False)
        per = pd.read_csv(OUT / "kios2024_schema_per_flight.csv")
        el = per[per.eligible].sort_values("start_unix")
        chains, cur, last_end = [], [], None
        for r in el.itertuples():
            if last_end is not None and r.start_unix - last_end <= 2:
                cur.append(int(r.flight))
            else:
                if cur:
                    chains.append(cur)
                cur = [int(r.flight)]
            last_end = r.end_unix
        chains.append(cur)
        overlap_pairs = []
        for i, a in enumerate(el.itertuples()):
            for b in list(el.itertuples())[i + 1:]:
                ov = min(a.end_unix, b.end_unix) - max(a.start_unix, b.start_unix)
                if ov > 2:
                    overlap_pairs.append((int(a.flight), int(b.flight), int(ov)))
        out = dict(created_utc=utc_now(), stage="schema_followup", outcome_values_read=False,
                   flight_columns=dict(positions=pos, distinct_second_column_values=int(d.flight_b.nunique()),
                                       note="first 'flight' column (position 0) is the identifier used by the schema stage"),
                   eligible_flights=sch["eligible_flights"], adjacency_chains=chains, n_chains=len(chains),
                   eligible_pairs_overlapping_more_than_2s=overlap_pairs,
                   cluster_rule="flights whose start is within 2 s of the previous eligible flight's end form one contiguous recording "
                                "chain; the confirmatory bootstrap resamples chains, not flights")
        write_json(OUT / "kios2024_schema_followup.json", out)
        log.close("completed", "results/EXP65_independent_validation/schema/kios2024_schema_followup*", note=f"{len(chains)} chains")
        print(json.dumps(out, indent=1, default=str))
        print(segs.to_string())
    except BaseException as e:
        log.close("failed", note=repr(e))
        raise


def timestamp_scope_correction():
    """Correction of a scoping error (recorded deviation): the schema stage evaluated the timestamp-unit rule over all 20
    flights, including the nine excluded multi-segment flights whose day-long spans give about 0.01 rows per second. The
    rule is meant for the flights that are evaluated. This stage re-applies the same rule to the eligible flights from the
    stored per-flight table (identifier/timestamp fields only) and states the combined unit decision. The original
    files are kept unchanged."""
    log = RunLog("EXP65-timestamp-scope-correction", Path(__file__), note="timestamp rule re-applied to eligible flights")
    try:
        target = OUT / "kios2024_unit_audit_correction.json"
        if target.exists():
            raise SystemExit("correction already written")
        per = pd.read_csv(OUT / "kios2024_schema_per_flight.csv")
        el = per[per.eligible]
        ts_ok = bool((el.unit_steps_share >= .95).all() and el.mean_rows_per_second.between(5, 15).all())
        u = json.loads((OUT / "kios2024_unit_audit.json").read_text(encoding="utf-8"))
        dec = dict(u["decisions"], timestamps_unix_seconds=ts_ok)
        out = dict(created_utc=utc_now(), corrects="kios2024_unit_audit.json decisions.timestamps_unix_seconds (scope: all 20 flights)",
                   eligible_flights=el.flight.astype(int).tolist(), min_unit_steps_share=float(el.unit_steps_share.min()),
                   rows_per_second_range=[float(el.mean_rows_per_second.min()), float(el.mean_rows_per_second.max())],
                   decisions=dec, decision="UNITS_VERIFIED" if all(dec.values()) else "UNITS_NOT_VERIFIED",
                   outcome_values_read_by_this_stage=False)
        write_json(target, out)
        log.close("completed", "results/EXP65_independent_validation/schema/kios2024_unit_audit_correction.json", note=out["decision"])
        print(json.dumps(out, indent=1))
    except BaseException as e:
        log.close("failed", note=repr(e))
        raise


if __name__ == "__main__":
    {"schema": schema, "units": units, "followup": followup, "timestamp_scope_correction": timestamp_scope_correction}[sys.argv[1]]()
