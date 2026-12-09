"""R1 revision, answer 6 of checkpoint C: the duplicated AMOVFLY flight in the two folds in which both copies are test flights,
and a duplicate scan of the two KIOS exports.

    .venv-final-clean/Scripts/python.exe -I -X utf8 scripts/r1/r1_18_duplicate_followup.py

Post hoc and descriptive: reads stored predictions, stored per-flight metrics and the raw KIOS files; nothing is refitted and no
stored file is changed. The article's numbers stay the frozen ones; the numbers with one copy go to Online Resource 1, S1.1.

Folds. In the leave-one-UAV-out UavR and leave-one-scenario-out FAVS folds both UavR_P0A30VarS8_1 and its copy
UavR_P0A30VarS8_8 are test flights (results/R1_flight_duplicates/pair_roles.csv), so that flight counts twice. The copy kept
is the one in the dataset's flight list (Flight_info.csv): UavR_P0A30VarS8_1. Every comparison that the article's fold table
and fold text print for these two folds is recomputed with the estimator and bootstrap seed of its stored source, first with
both copies (it must equal the stored row) and then with one copy. The eight fold comparisons of the second headline family
(Speed-TCN against constant speed) are re-tested with the permutation test and Holm adjustment of scripts/r1/r1_17.

KIOS. Both exports (Zenodo 7643456, 2023; Zenodo 13682870, 2024) are scanned for flights whose telemetry repeats another
flight, within and across the exports, by a content fingerprint of the signal columns (wind and identifier columns left out,
values rounded to 4 decimals because the two exports print different numbers of digits) and by identical per-flight statistics.

Writes results/R1_duplicate_followup/: fold_comparisons.csv, family_F2_one_copy.csv, kios_flights.csv, kios_duplicates.csv,
checks.csv, summary.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
JOURNAL = PROJECT.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts" / "r1"))
from energycast_v6.evaluation import flight_mae, paired_bootstrap  # noqa: E402
from energycast_v6.independent import read_columns, read_header  # noqa: E402
import r1_17_headline_family as H  # noqa: E402  (permutation test and Holm of the headline families; imported, not changed)

RES = PROJECT / "results"
OUT = RES / "R1_duplicate_followup"
R57, R62, R87, R95 = (RES / x for x in ("EXP57_generalization", "EXP62_regime_aware_forecasting", "EXP87_refocus_fold_matrix",
                                        "EXP95_polish_fold_ma_retabulation"))
AMOV = JOURNAL / "AMOVFLY-Dataset-main"
P, V = "power_w", "hspeed_mps"
# fold order of scripts/v5/exp57_fit.FOLDS, which fixes the EXP62 bootstrap seeds (exp62_folds.evaluate)
E57_ORDER = ["LOUO_UavG", "LOUO_UavR", "LOUO_UavY", "LOSO_FAFS", "LOSO_FAVS", "LOSO_VAFS", "LOSO_VAVS", "LOSO_Random"]
TWO = ["LOUO_UavR", "LOSO_FAVS"]
BS57 = json.loads((PROJECT / "configs/v5/EXP57_generalization.json").read_text(encoding="utf-8"))["bootstrap"]
BS62 = json.loads((PROJECT / "configs/v6/EXP62_regime_aware.json").read_text(encoding="utf-8"))["bootstrap"]
# the comparisons of the article's fold table and fold text: (key, candidate, reference, target, stored source)
COMPARISONS = [
    ("Speed-TCN - constant speed", "E_speed_only", "Persistence", V, "EXP57"),
    ("CEM-Net / Speed-TCN", "J", "E_speed_only", V, "EXP57"),
    ("CEM-Net / Power-TCN", "J", "D_power_only", P, "EXP57"),
    ("Power-TCN / MA", "D_power_only", "SelectedMA_power", P, "EXP57"),
    ("Speed-TCN / MA", "E_speed_only", "SelectedMA_speed", V, "EXP95"),
    ("ACEM-Net / Speed-TCN", "ACEM_G", "E_speed_only", V, "EXP62"),
    ("ACEM-Net / MA", "ACEM_G", "SelectedMA_speed", V, "EXP62"),
    ("ACEM-Net / Power-TCN", "ACEM_G", "D_power_only", P, "EXP62"),
]
EXP62_SPEED_REFS = ["E_speed_only", "SelectedMA_speed", "Persistence", "V5_J"]
EXP62_POWER_REFS = ["D_power_only", "SelectedMA_power"]
KIOS = {"KIOS 2023 (Zenodo 7643456)": (PROJECT / "data/raw/independent/KIOS_M300_zenodo7643456/kios_drone_onboard_multimodal.csv",
                                       "KIOS_M300_", RES / "EXP57_generalization/independent/kios_flight_quality.csv"),
        "KIOS 2024 (Zenodo 13682870)": (PROJECT / "data/raw/independent/KIOS_M300_zenodo13682870/kios_2024_onboard_multimodal.csv",
                                        "KIOS2024_", RES / "EXP65_independent_validation/kios2024_flight_quality.csv")}
SIGNALS = ["battery_voltage", "battery_current", "position_x", "position_y", "position_z", "velocity_x", "velocity_y", "velocity_z",
           "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"]
CHECKS = []


def check(what, value, stored, rtol=1e-9):
    ok = bool(np.isclose(value, stored, rtol=rtol, atol=0.0))
    CHECKS.append(dict(check=what, recomputed=float(value), stored=float(stored), equal=ok))
    assert ok, (what, value, stored)


def per_flight(fold):
    """60-s cumulative MAE per test flight of every model of the comparisons, from the stored fold predictions."""
    with np.load(R57 / "folds" / fold / "predictions_test.npz") as z:
        v5 = {k: z[k] for k in z.files}
    with np.load(R62 / "folds" / fold / "pred_ACEM_G_test.npz") as z:
        a = {k: z[k] for k in z.files}
    assert (a["flight_id"] == v5["flight_id"]).all() and (a["origin_s"] == v5["origin_s"]).all()
    fl = v5["flight_id"]
    truth = {P: v5["truth_power"], V: v5["truth_speed"]}
    out = {}
    for m, t in {("E_speed_only", V), ("Persistence", V), ("J", V), ("J", P), ("D_power_only", P), ("SelectedMA_power", P),
                 ("SelectedMA_speed", V)}:
        out[(m, t)] = flight_mae(v5[f"{m}__{t}_ensemble"], truth[t], fl, t)
    for t in (P, V):
        out[("ACEM_G", t)] = flight_mae(a[f"{t}_ensemble"], truth[t], fl, t)
    return out


def seed_of(source, fold, ref, target):
    k = E57_ORDER.index(fold)
    if source == "EXP62":
        return BS62["seed"] + (100 + 10 * k + EXP62_SPEED_REFS.index(ref) if target == V else 500 + 10 * k + EXP62_POWER_REFS.index(ref))
    return BS57["seed"]


def stored_row(source, fold, cand, ref, target):
    if source == "EXP57":
        s = pd.read_csv(R57 / "fold_paired_flight_bootstrap.csv")
        s = s[(s.fold == fold) & (s.subset == "all") & (s.model == cand) & (s.reference == ref) & (s.target == target)]
    elif source == "EXP95":
        s = pd.read_csv(R95 / "fold_speedtcn_vs_ma_60s.csv")
        s = s[(s.fold == fold) & (s.model == cand) & (s.reference == ref)]
    else:
        s = pd.read_csv(R62 / "folds" / "fold_comparisons.csv")
        s = s[(s.fold == fold) & (s.reference == ref) & (s.target == target)]
    assert len(s) == 1, (source, fold, cand, ref, target, len(s))
    return s.iloc[0]


def folds(dup_kept, dup_dropped):
    rows = []
    for fold in TWO:
        m = per_flight(fold)
        for key, cand, ref, t, src in COMPARISONS:
            a, b = m[(cand, t)], m[(ref, t)]
            assert dup_kept in a.index and dup_dropped in a.index
            seed = seed_of(src, fold, ref, t)
            both = paired_bootstrap(a, b, BS57["replicates"] if src != "EXP62" else BS62["replicates"], seed)
            st = stored_row(src, fold, cand, ref, t)
            # the stored per-flight metrics were written in single precision for EXP57 (as in scripts/r1/r1_17)
            tol = 1e-6
            check(f"{fold} {key}: difference, both copies", both["difference"], st.difference, tol)
            check(f"{fold} {key}: CI low, both copies", both["ci95_low"], st.ci95_low, tol)
            check(f"{fold} {key}: CI high, both copies", both["ci95_high"], st.ci95_high, tol)
            one = paired_bootstrap(a.drop(dup_dropped), b.drop(dup_dropped), BS57["replicates"] if src != "EXP62" else BS62["replicates"], seed)
            for label, r, aa, bb in (("both copies", both, a, b), ("one copy", one, a.drop(dup_dropped), b.drop(dup_dropped))):
                rows.append(dict(fold=fold, comparison=key, candidate=cand, reference=ref, target=t, stored_source=src, bootstrap_seed=seed,
                                 flights=label, n_flights=r["n_flights"], candidate_mean=float(aa.mean()), reference_mean=float(bb.mean()),
                                 ratio=float(aa.mean() / bb.mean()), difference=r["difference"], ci95_low=r["ci95_low"], ci95_high=r["ci95_high"],
                                 ci_side="below zero" if r["ci95_high"] < 0 else "above zero" if r["ci95_low"] > 0 else "includes zero"))
    out = pd.DataFrame(rows)
    piv = out.pivot_table(index=["fold", "comparison"], columns="flights", values="ci_side", aggfunc="first")
    out.attrs["ci_side_changes"] = [f"{f}: {c}" for (f, c), r in piv.iterrows() if r["both copies"] != r["one copy"]]
    return out


def family_f2(dup_dropped):
    f = pd.read_csv(R57 / "fold_flight_metrics.csv.gz")
    f = f[(f.target == V) & (f.horizon_s == 60) & (f.member == "ensemble")]
    stored = pd.read_csv(RES / "R1_headline_family" / "family_F2_folds.csv").set_index("fold")
    rows = []
    for fold in H.FOLDS:
        x = f[f.fold == fold]
        cand = x[x.model == "E_speed_only"].set_index("flight_id").m_cum_mae
        ref = x[x.model == "Persistence"].set_index("flight_id").m_cum_mae
        diff = H.paired_flights(cand, ref)
        check(f"F2 {fold}: permutation p, both copies", H.perm_p(diff), stored.loc[fold, "p_perm"])
        if fold in TWO:
            diff, ref = diff.drop(dup_dropped), ref.drop(dup_dropped)
        rows.append(dict(id=stored.loc[fold, "id"], fold=fold, n_units=int(diff.size), difference=float(diff.mean()),
                         relative=float(diff.mean() / ref.mean()), p_perm=H.perm_p(diff), one_copy=fold in TWO))
    out = pd.DataFrame(rows)
    out["p_holm"] = H.holm(out.p_perm)
    out["survives_holm"] = out.p_holm <= H.ALPHA
    out["intersection_union_holds"] = bool((out.p_perm <= H.ALPHA).all())
    return out


def kios():
    flights, stats = [], []
    for name, (path, prefix, used_file) in KIOS.items():
        cols = read_header(path)["columns"]
        d = read_columns(path, ["flight", "seq", "timestamp"] + SIGNALS, cols)
        used = set(pd.read_csv(used_file).flight_id)
        for fid, g in d.groupby("flight", sort=True):
            g = g.sort_values("seq")
            sig = g[SIGNALS].apply(pd.to_numeric, errors="coerce").round(4)
            text = sig.to_csv(index=False, header=False, float_format="%.4f")
            flights.append(dict(export=name, flight_id=f"{prefix}{int(fid)}", used_in_article=f"{prefix}{int(fid)}" in used,
                                rows=int(len(g)), first_timestamp=float(g.timestamp.iloc[0]), last_timestamp=float(g.timestamp.iloc[-1]),
                                content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                stats_key="|".join(f"{v:.4f}" for v in [len(g)] + list(sig.mean().fillna(-1e9)) + list(sig.std().fillna(-1e9)))))
    t = pd.DataFrame(flights)
    groups = []
    for key in ("content_sha256", "stats_key"):
        for k, g in t[t[key].duplicated(keep=False)].groupby(key):
            groups.append(dict(criterion=key, flights=";".join(sorted(g.flight_id)), exports=";".join(sorted(set(g.export))),
                               any_used=bool(g.used_in_article.any())))
    ranges = t.groupby("export").agg(first=("first_timestamp", "min"), last=("last_timestamp", "max"), flights=("flight_id", "size"),
                                     used=("used_in_article", "sum"))
    return t.drop(columns="stats_key"), pd.DataFrame(groups, columns=["criterion", "flights", "exports", "any_used"]), ranges


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dupj = json.loads((RES / "R1_flight_duplicates" / "summary.json").read_text(encoding="utf-8"))
    info = pd.read_csv(AMOV / "Flight_info.csv")
    listed = set(info.FlightName.astype(str).str.removesuffix(".csv"))
    (group,) = dupj["content_groups"]
    kept = [f for f in group if f in listed]
    assert len(kept) == 1, kept          # keep the copy that the dataset's flight list names
    (dup_kept,), (dup_dropped,) = kept, [f for f in group if f not in listed]
    roles = pd.read_csv(RES / "R1_flight_duplicates" / "pair_roles.csv").set_index("cohort")
    both_test = [c.replace("fold ", "") for c in roles.index if c.startswith("fold ") and (roles.loc[c, group] == "test").all()]
    assert sorted(both_test) == sorted(TWO), both_test

    fc = folds(dup_kept, dup_dropped)
    fc.to_csv(OUT / "fold_comparisons.csv", index=False, lineterminator="\n")
    f2 = family_f2(dup_dropped)
    f2.to_csv(OUT / "family_F2_one_copy.csv", index=False, lineterminator="\n")
    kt, kg, kr = kios()
    kt.to_csv(OUT / "kios_flights.csv", index=False, lineterminator="\n")
    kg.to_csv(OUT / "kios_duplicates.csv", index=False, lineterminator="\n")
    pd.DataFrame(CHECKS).to_csv(OUT / "checks.csv", index=False, lineterminator="\n")
    summary = dict(
        status="POST_HOC_DESCRIPTIVE", copy_kept=dup_kept, copy_dropped=dup_dropped, folds=TWO,
        checks=len(CHECKS), all_checks_equal=all(c["equal"] for c in CHECKS),
        fold_ci_side_changes=fc.attrs["ci_side_changes"],
        F2_one_copy=dict(all_survive_holm=bool(f2.survives_holm.all()), intersection_union_holds=bool(f2.intersection_union_holds.iloc[0]),
                         largest_p_holm=float(f2.p_holm.max()),
                         two_folds={r.fold: dict(difference=r.difference, p_perm=r.p_perm, p_holm=r.p_holm) for r in f2[f2.one_copy].itertuples()}),
        kios=dict(flights={k: int(v) for k, v in kr.flights.items()}, used={k: int(v) for k, v in kr.used.items()},
                  timestamp_ranges={k: [float(r["first"]), float(r["last"])] for k, r in kr.iterrows()},
                  duplicate_groups=int(len(kg)), duplicate_groups_with_used_flight=int(kg.any_used.sum()) if len(kg) else 0),
        method=dict(folds="paired_bootstrap of each stored source with its own seed (EXP57/EXP95: configs/v5/EXP57_generalization.json; "
                          "EXP62: configs/v6/EXP62_regime_aware.json with the per-fold offsets of scripts/v6/exp62_folds.py); "
                          "F2: permutation test and Holm of scripts/r1/r1_17_headline_family.py",
                    kios="sha256 of the signal columns rounded to 4 decimals, and identical row count, means and standard deviations"),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("checks", "all_checks_equal", "fold_ci_side_changes", "F2_one_copy", "kios")}, indent=1))


if __name__ == "__main__":
    main()
