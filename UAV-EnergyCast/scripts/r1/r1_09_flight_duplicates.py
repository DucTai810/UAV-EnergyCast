"""R1 revision, answer 9 of checkpoint A: the AMOVFLY flight missing from Flight_info.csv, and a content-duplicate scan.

    .venv-final-clean/Scripts/python.exe -I -X utf8 scripts/r1/r1_09_flight_duplicates.py

Post hoc and descriptive: reads the dataset files and stored results only; nothing is refitted and no stored file is changed.
The inventory of the studies (src/energycast/data.py, inventory) drops byte-identical files only; this scan compares the
telemetry of every AMOVFLY flight with the wind columns left out (wind_speed, wind_angle; no model uses them).

Writes results/R1_flight_duplicates/:
  amovfly_content_groups.csv   every group of flights whose telemetry is identical except the wind columns
  pair_roles.csv               role of each flight of a group in the main split and in the eight held-out folds
  pair_in_stored_results.csv   stored per-flight result files of the article's studies that hold each flight
  m100d_identical_audits.csv   M100D flights with identical per-flight statistics (the raw files are read remotely, not kept)
  effect_source_test.csv       source-test 60-s macro-flight MAE, trained on AMOVFLY, with and without the test flight whose
                               copy was in training (power and energy models of the shared-encoder study, speed models of the
                               speed study); a sensitivity check, not a corrected result
  summary.json
"""
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
JOURNAL = PROJECT.parent
AMOV = JOURNAL / "AMOVFLY-Dataset-main"
RES = PROJECT / "results"
OUT = RES / "R1_flight_duplicates"
WIND = ("wind_speed", "wind_angle")
STUDIES = re.compile(r"^EXP(5[1-9]|6[0-9]|7[0-9]|8[0-9])_")


def fingerprint(path):
    d = pd.read_csv(path)
    d = d.drop(columns=[c for c in d.columns if c.startswith("Unnamed") or c == "" or c in WIND])
    return hashlib.sha256(d.to_csv(index=False).encode("utf-8")).hexdigest(), len(d), list(d.columns)


def fold_roles(ids):
    rows = []
    for info in sorted((RES / "EXP57_generalization" / "folds").glob("*/fold_info.json")):
        j = json.loads(info.read_text(encoding="utf-8"))
        sp = pd.read_csv(PROJECT / j["split_file"].replace("\\", "/"))
        role = sp.set_index("flight_id").split.to_dict()
        rows.append(dict(cohort=f"fold {j['fold']}", split_file=j["split_file"].replace("\\", "/"), **{i: role.get(i, "not in fold") for i in ids}))
    return rows


def stored_files(ids):
    rows = []
    for p in sorted(RES.iterdir()):
        if not (p.is_dir() and STUDIES.match(p.name)):
            continue
        for f in sorted(p.rglob("*")):
            if not f.is_file() or not f.name.endswith((".csv", ".csv.gz", ".json")) or f.stat().st_size > 200_000_000:
                continue
            raw = f.read_bytes()
            if f.name.endswith(".gz"):
                raw = gzip.decompress(raw)
            t = raw.decode("utf-8", errors="replace")
            hit = {i: i in t for i in ids}
            if any(hit.values()):
                split = re.search(r"(source_test|target_test|validation|calibration|test|train)", f.name)
                rows.append(dict(file=f.relative_to(JOURNAL).as_posix(), split_in_name=split.group(1) if split else "", **hit))
    return rows


def macro(path, value, models, flight, **filt):
    d = pd.read_csv(path)
    for k, v in filt.items():
        d = d[d[k] == v]
    rows = []
    for m in models:
        q = d[d.model == m]
        assert flight in set(q.flight_id), (path, m)
        rows.append(dict(source=path.relative_to(JOURNAL).as_posix(), model=m, quantity=value, flights_all=int(q.flight_id.nunique()),
                         macro_mae_all=float(q[value].mean()), macro_mae_without=float(q.loc[q.flight_id != flight, value].mean()),
                         error_of_that_flight=float(q.loc[q.flight_id == flight, value].iloc[0]),
                         rank_of_that_flight=int(q[value].rank(ascending=False).loc[q.flight_id == flight].iloc[0])))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(PROJECT / "data" / "metadata" / "flight_splits.csv")
    info = pd.read_csv(AMOV / "Flight_info.csv")
    listed = set(info.FlightName.astype(str).str.removesuffix(".csv"))
    fp = []
    for r in splits.itertuples():
        h, n, cols = fingerprint(AMOV / r.source_path)
        fp.append(dict(flight_id=r.flight_id, scenario=r.scenario, uav_id=r.uav_id, split=r.split, rows=n, content_sha256=h,
                       in_flight_info=r.flight_id in listed))
    fp = pd.DataFrame(fp)
    groups = fp[fp.content_sha256.duplicated(keep=False)].sort_values(["content_sha256", "flight_id"])
    groups.to_csv(OUT / "amovfly_content_groups.csv", index=False, lineterminator="\n")
    missing = sorted(set(splits.flight_id) - listed)
    print("not in Flight_info.csv:", missing, "| content groups:", groups.groupby("content_sha256").flight_id.apply(list).tolist())

    roles, effect, stored = [], [], []
    for _, g in groups.groupby("content_sha256"):
        ids = g.flight_id.tolist()
        a, b = (AMOV / splits.set_index("flight_id").source_path[i] for i in ids[:2])
        da, db = pd.read_csv(a), pd.read_csv(b)
        differ = [c for c in da.columns if not da[c].fillna(-1e300).equals(db[c].fillna(-1e300))]
        roles.append(dict(cohort="main split (data/metadata/flight_splits.csv)", split_file="data/metadata/flight_splits.csv",
                          **splits.set_index("flight_id").split[ids].to_dict()))
        roles += fold_roles(ids)
        stored += stored_files(ids)
        g = g.assign(columns_that_differ=";".join(differ), file_bytes=[(AMOV / splits.set_index("flight_id").source_path[i]).stat().st_size for i in ids])
        groups.loc[g.index, "columns_that_differ"] = g.columns_that_differ
        groups.loc[g.index, "file_bytes"] = g.file_bytes
        tests = [i for i in ids if splits.set_index("flight_id").split[i] == "test"]
        src53 = RES / "EXP53_joint_energy_motion" / "AMOVFLY_to_M100D" / "flight_metrics_source_test.csv.gz"
        f53 = pd.read_csv(src53)
        for t in tests:
            for target, quantity in (("power_w", "cumulative energy (Wh)"), ("hspeed_mps", "path length (m)")):
                models = sorted(f53[(f53.horizon_s == 60) & (f53.member == "ensemble") & (f53.target == target)].model.unique())
                for r in macro(src53, "m_cum_mae", models, t, horizon_s=60, member="ensemble", target=target):
                    effect.append(dict(r, quantity=quantity))
    groups.to_csv(OUT / "amovfly_content_groups.csv", index=False, lineterminator="\n")
    pd.DataFrame(roles).to_csv(OUT / "pair_roles.csv", index=False, lineterminator="\n")
    pd.DataFrame(stored).to_csv(OUT / "pair_in_stored_results.csv", index=False, lineterminator="\n")
    eff = pd.DataFrame(effect)
    if not eff.empty:
        eff["relative_change"] = eff.macro_mae_without / eff.macro_mae_all - 1
    eff.to_csv(OUT / "effect_source_test.csv", index=False, lineterminator="\n")

    st = pd.read_csv(RES / "EXP51_motion_audit" / "flight_motion_statistics.csv")
    m = st[st.dataset.astype(str).str.contains("M100", case=False)]
    stat_cols = [c for c in m.columns if c not in ("flight_id", "dataset", "split", "source_file")]
    same = m[m.duplicated(subset=stat_cols, keep=False)]
    same.to_csv(OUT / "m100d_identical_audits.csv", index=False, lineterminator="\n")
    am = st[st.dataset.astype(str).str.contains("AMOV", case=False)]
    same_am = am[am.duplicated(subset=stat_cols, keep=False)]
    print("M100D flights with identical statistics:", len(same), "| AMOVFLY:", sorted(same_am.flight_id))
    print(pd.DataFrame(roles).to_string(index=False))
    print(eff.to_string(index=False) if not eff.empty else "no effect rows")
    summary = dict(flights_scanned=len(fp), not_in_flight_info=missing,
                   content_groups=groups.groupby("content_sha256").flight_id.apply(list).tolist(),
                   columns_that_differ=sorted(set(";".join(groups.columns_that_differ.dropna()).split(";")) - {""}),
                   label_source="scenario: the dataset folder (FAVS/FAVS/); UAV: the file-name prefix Uav[A-Za-z]+ (src/energycast/data.py, inventory)",
                   m100d_flights_checked=int(len(m)), m100d_identical_statistics=int(len(same)),
                   amovfly_identical_statistics=sorted(same_am.flight_id), stat_columns=stat_cols)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
