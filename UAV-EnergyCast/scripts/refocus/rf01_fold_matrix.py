"""Refocus phase, step 2: fold-level evidence of the AMOVFLY leave-one-UAV-out (LOUO) and leave-one-scenario-out (LOSO) folds.

    python -I rf01_fold_matrix.py        (run from UAV-EnergyCast/)

Nothing is refitted or rescored. The script re-tabulates the stored fold results of EXP57 (independent and shared models, fitted
per fold) and EXP62 (ACEM-Net refitted per fold with its structure fixed), checks the counts quoted in the article against them,
and recomputes the frozen fold rules from the stored comparisons to confirm the stored decisions.

Outputs (results/EXP87_refocus_fold_matrix/):
  fold_counts.csv                one row per fold: protocol, held-out group, train/validation/calibration/test flights and origins
  fold_comparisons_60s.csv       every stored paired comparison at 60 s (candidate minus reference, flight bootstrap, 95% CI)
  fold_metrics_all_horizons.csv  every stored per-fold metric (power, speed, energy, path length; 1/5/10/30/60 s; ensemble and seeds)
  verification.json              the counts and the recomputed rule outcomes, each compared with the stored decision files
Every row names its source file and that file's SHA-256 (first 16 hex digits).
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RES = PROJECT / "results"
R57, R62 = RES / "EXP57_generalization", RES / "EXP62_regime_aware_forecasting"
OUT = RES / "EXP87_refocus_fold_matrix"
FOLDS = ["LOUO_UavG", "LOUO_UavR", "LOUO_UavY", "LOSO_FAFS", "LOSO_FAVS", "LOSO_VAFS", "LOSO_VAVS", "LOSO_Random"]
# scenario definitions as given by the AMOVFLY README (AMOVFLY-Dataset-main/README.md, "We categorize ...")
SCENARIO = {"FAFS": "fixed altitude, fixed speed", "FAVS": "fixed altitude, varying speed", "VAFS": "varying altitude, fixed speed",
            "VAVS": "varying altitude, varying speed", "Random": "random varying altitude and speed under manual control"}
NAME = {"D_power_only": "Power-TCN", "E_speed_only": "Speed-TCN", "J": "CEM-Net", "V5_J": "CEM-Net", "ACEM_G": "ACEM-Net",
        "L": "Source-selected speed model", "SelectedMA_power": "Source-selected MA (power)", "SelectedMA_speed": "Source-selected MA (speed)"}
EXPOSURE = ("exposed: fold-test flights were scored in EXP57 before EXP62; descriptive, not independent confirmation; "
            "scope: three UAVs and five scenarios of AMOVFLY")


def sha(p: Path, n=16):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:n]


def rel(p: Path):
    return p.resolve().relative_to(PROJECT).as_posix()


def name(model, target):
    if model == "Persistence":
        return "Constant speed" if target == "hspeed_mps" else "Persistence"
    return NAME.get(model, model)


def fold_counts():
    rows = []
    for f in FOLDS:
        p = R57 / "folds" / f / "fold_info.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        prot, grp = f.split("_", 1)
        c = j["counts"]
        rows.append(dict(fold=f, protocol=prot, held_out=grp, held_out_definition=SCENARIO.get(grp, "UAV identity (AMOVFLY file prefix)"),
                         **{f"{s}_{k}": c[s][k] for s in ("train", "validation", "calibration", "test") for k in ("flights", "origins")},
                         split_file=j["split_file"].replace("\\", "/"), split_file_sha256=j["split_file_sha256"][:16],
                         source_file=rel(p), source_sha256=sha(p)))
    return pd.DataFrame(rows)


def comparisons():
    p57, p62 = R57 / "fold_paired_flight_bootstrap.csv", R62 / "folds" / "fold_comparisons.csv"
    a = pd.read_csv(p57)
    a = a.assign(study="EXP57 (per-fold refit, shared structure fixed)", source_file=rel(p57), source_sha256=sha(p57))
    b = pd.read_csv(p62)
    b = b.assign(subset="all", study="EXP62 (per-fold refit, ACEM-Net structure fixed)", source_file=rel(p62), source_sha256=sha(p62))
    b["target"] = b.target.astype(str)
    keep = ["study", "fold", "subset", "model", "reference", "target", "metric", "model_mean", "reference_mean", "n_flights", "difference",
            "ci95_low", "ci95_high", "relative", "source_file", "source_sha256"]
    d = pd.concat([a.reindex(columns=keep), b.reindex(columns=keep)], ignore_index=True)
    d["target"] = d.target.where(d.target.notna(), d.metric.map(lambda m: "power_w" if "energy" in m else "hspeed_mps"))
    d.insert(1, "protocol", d.fold.str.split("_").str[0])
    d.insert(2, "held_out", d.fold.str.split("_", n=1).str[1])
    d["candidate_name"] = [name(m, t) for m, t in zip(d.model, d.target)]
    d["reference_name"] = [name(m, t) for m, t in zip(d.reference, d.target)]
    d["horizon_s"] = 60
    d["ratio"] = d.model_mean / d.reference_mean
    d["ci_excludes_zero"] = (d.ci95_high < 0) | (d.ci95_low > 0)
    d["direction"] = "candidate minus reference; negative favours the candidate"
    d["exposure"] = EXPOSURE
    d["fold_order"] = d.fold.map({f: i for i, f in enumerate(FOLDS)})
    return d.sort_values(["fold_order", "study", "subset", "metric", "model", "reference"]).drop(columns="fold_order").reset_index(drop=True)


def metrics_all_horizons():
    p57, p62 = R57 / "fold_metrics_macro_flight.csv", R62 / "folds" / "fold_metrics_all_horizons.csv"
    a = pd.read_csv(p57)
    a = a.rename(columns={c: c[2:] for c in a.columns if c.startswith("m_")}).assign(study="EXP57", source_file=rel(p57), source_sha256=sha(p57))
    b = pd.read_csv(p62).assign(member="ensemble", study="EXP62", source_file=rel(p62), source_sha256=sha(p62))
    cols = ["study", "fold", "model", "target", "member", "horizon_s", "flights", "origins", "end_mae", "end_rmse", "cum_mae", "cum_rmse",
            "cum_bias", "source_file", "source_sha256"]
    d = pd.concat([a.reindex(columns=cols), b.reindex(columns=cols)], ignore_index=True)
    d["target"] = d.target.astype(str)
    d.insert(2, "model_name", [name(m, t) for m, t in zip(d.model, d.target)])
    d["end_unit"] = d.target.map({"power_w": "W", "hspeed_mps": "m/s"})
    d["cum_quantity"] = d.target.map({"power_w": "energy (Wh)", "hspeed_mps": "path length (m)"})
    d["note"] = "macro-flight MAE; RMSE as stored by the fold study; ensemble = mean of three seeds (42, 43, 44)"
    d["fold_order"] = d.fold.map({f: i for i, f in enumerate(FOLDS)})
    return d.sort_values(["fold_order", "study", "model", "target", "member", "horizon_s"]).drop(columns="fold_order").reset_index(drop=True)


def verify(cnt, cmp):
    checks = []

    def chk(name_, value, expected, ok, source):
        checks.append(dict(check=name_, value=value, expected=expected, ok=bool(ok), source=source))

    allc = cmp[cmp.subset == "all"]

    def sel(study, model, ref, metric):
        x = allc[allc.study.str.startswith(study) & (allc.model == model) & (allc.reference == ref) & (allc.metric == metric)]
        assert len(x) == len(FOLDS), (study, model, ref, metric, len(x))
        return x.set_index("fold").loc[FOLDS]

    gG = json.loads((R57 / "gate_G.json").read_text(encoding="utf-8"))
    gE = json.loads((R62 / "gate_E.json").read_text(encoding="utf-8"))
    # test flights: every eligible AMOVFLY flight is held out once per protocol
    louo, loso = cnt[cnt.protocol == "LOUO"].test_flights.sum(), cnt[cnt.protocol == "LOSO"].test_flights.sum()
    chk("test flights over the folds of each protocol", f"LOUO {louo}, LOSO {loso}", "equal (each flight held out once)", louo == loso, "fold_info.json")
    e_cs = sel("EXP57", "E_speed_only", "Persistence", "distance_mae_m_60s")
    chk("Speed-TCN minus constant speed, 60-s path length: folds with 95% CI below zero", int((e_cs.ci95_high < 0).sum()), 8,
        (e_cs.ci95_high < 0).all(), rel(R57 / "fold_paired_flight_bootstrap.csv"))
    l_cs = sel("EXP57", "L", "Persistence", "distance_mae_m_60s")
    chk("Source-selected speed model minus constant speed: folds with CI below zero", int((l_cs.ci95_high < 0).sum()), 8,
        (l_cs.ci95_high < 0).all(), rel(R57 / "fold_paired_flight_bootstrap.csv"))
    j_e = sel("EXP57", "J", "E_speed_only", "distance_mae_m_60s")
    j_d = sel("EXP57", "J", "D_power_only", "energy_mae_wh_60s")
    nd, ne = int((j_e.difference < 0).sum()), int((j_d.model_mean <= 1.05 * j_d.reference_mean).sum())
    chk("CEM-Net lower 60-s path-length error than Speed-TCN (folds)", nd, gG["G1"]["folds_J_distance_better_than_E"],
        nd == gG["G1"]["folds_J_distance_better_than_E"], rel(R57 / "gate_G.json"))
    chk("CEM-Net 60-s energy error within 1.05 x Power-TCN (folds)", ne, gG["G1"]["folds_J_energy_within_105pct_of_D"],
        ne == gG["G1"]["folds_J_energy_within_105pct_of_D"], rel(R57 / "gate_G.json"))
    g1 = nd >= 6 and ne >= 6
    chk("fold rule G1 recomputed (at least 6 of 8 for both)", g1, gG["G1"]["passes"], g1 == gG["G1"]["passes"], rel(R57 / "gate_G.json"))
    r = j_e.ratio
    chk("CEM-Net / Speed-TCN path-length ratio: min, median, max", f"{r.min():.3f}, {r.median():.3f}, {r.max():.3f}", "0.85, 0.99, 1.06 (rounded)",
        round(r.min(), 2) == .85 and round(r.median(), 2) == .99 and round(r.max(), 2) == 1.06, rel(R57 / "fold_paired_flight_bootstrap.csv"))
    a_e = sel("EXP62", "ACEM_G", "E_speed_only", "distance_mae_m_60s")
    for prot, key, need, n in (("LOUO", "E1_LOUO", 2, 3), ("LOSO", "E2_LOSO", 3, 5)):
        x = a_e[a_e.protocol == prot]
        low, worse = int((x.difference < 0).sum()), list(x.index[x.ci95_low > 0])
        ok = low >= need and not worse
        chk(f"ACEM-Net {prot} rule recomputed (lower in >= {need} of {n}, none higher with CI above zero)",
            f"lower in {low}; higher with CI above zero: {worse or 'none'}; pass {ok}", f"stored: pass {gE[key]['pass_']}",
            ok == gE[key]["pass_"] and low == gE[key]["lower_folds"] and worse == gE[key]["higher_with_ci"], rel(R62 / "gate_E.json"))
    chk("ACEM-Net / Speed-TCN path-length ratio range", f"{a_e.ratio.min():.3f}-{a_e.ratio.max():.3f}", "0.876-1.108",
        f"{a_e.ratio.min():.3f}" == "0.876" and f"{a_e.ratio.max():.3f}" == "1.108", rel(R62 / "folds" / "fold_comparisons.csv"))
    chk("ACEM-Net minus Speed-TCN: folds with CI below / above zero", f"{int((a_e.ci95_high < 0).sum())} / {int((a_e.ci95_low > 0).sum())}",
        "4 / 1", int((a_e.ci95_high < 0).sum()) == 4 and int((a_e.ci95_low > 0).sum()) == 1, rel(R62 / "folds" / "fold_comparisons.csv"))
    a_ma = sel("EXP62", "ACEM_G", "SelectedMA_speed", "distance_mae_m_60s")
    chk("folds in which the source-selected MA is significantly better than ACEM-Net (CI above zero)", int((a_ma.ci95_low > 0).sum()), 0,
        (a_ma.ci95_low <= 0).all(), rel(R62 / "folds" / "fold_comparisons.csv"))
    a_d = sel("EXP62", "ACEM_G", "D_power_only", "energy_mae_wh_60s")
    chk("ACEM-Net / Power-TCN 60-s energy ratio range", f"{a_d.ratio.min():.3f}-{a_d.ratio.max():.3f}", "0.790-1.384",
        f"{a_d.ratio.min():.3f}" == "0.790" and f"{a_d.ratio.max():.3f}" == "1.384", rel(R62 / "folds" / "fold_comparisons.csv"))
    d_ma = sel("EXP57", "D_power_only", "SelectedMA_power", "energy_mae_wh_60s")
    chk("Power-TCN minus source-selected MA, 60-s energy: folds with CI below / above zero",
        f"{int((d_ma.ci95_high < 0).sum())} / {int((d_ma.ci95_low > 0).sum())}", "reported as found", True,
        rel(R57 / "fold_paired_flight_bootstrap.csv"))
    # identical held-out flights: the EXP62 references reproduce the EXP57 fold models
    same = (a_e.reference_mean.round(6) == sel("EXP57", "E_speed_only", "Persistence", "distance_mae_m_60s").model_mean.round(6)).all()
    chk("EXP62 Speed-TCN reference equals the EXP57 fold Speed-TCN (same flights and model)", bool(same), True, same,
        "fold_comparisons.csv vs fold_paired_flight_bootstrap.csv")
    return checks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cnt, cmp, mt = fold_counts(), comparisons(), metrics_all_horizons()
    cnt.to_csv(OUT / "fold_counts.csv", index=False)
    cmp.to_csv(OUT / "fold_comparisons_60s.csv", index=False)
    mt.to_csv(OUT / "fold_metrics_all_horizons.csv", index=False)
    checks = verify(cnt, cmp)
    rec = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               nature="editorial re-tabulation of stored fold results; no refit, no rescoring, no new selection",
               rules=dict(G1_EXP57="CEM-Net 60-s distance MAE lower than Speed-TCN in >= 6 of 8 folds AND CEM-Net 60-s energy MAE within "
                                   "1.05 x Power-TCN in >= 6 of 8 (configs/v5/EXP57_generalization.json, gate_G)",
                          E1_LOUO="ACEM-Net 60-s distance MAE lower than the fold Speed-TCN in >= 2 of 3 folds, and in no fold higher with paired "
                                  "CI lower bound > 0 (configs/v6/V6_gates.json, V6_E_generalization)",
                          E2_LOSO="the same in >= 3 of 5 folds, and in no fold higher with CI lower bound > 0"),
               selection_limitation="CEM-Net's structure and loss weights, the source-selected speed family and ACEM-Net's structure were "
                                    "selected on the original AMOVFLY validation flights, some of which are test flights of a fold; learning "
                                    "rates, moving-average windows and loss scales were chosen or computed per fold on the fold's own "
                                    "training and validation flights (scripts/v5/exp57_fit.py: source_statistics on fold train windows)",
               exposure=EXPOSURE, checks=checks, all_ok=all(c["ok"] for c in checks),
               outputs=[rel(OUT / f) for f in ("fold_counts.csv", "fold_comparisons_60s.csv", "fold_metrics_all_horizons.csv")])
    (OUT / "verification.json").write_text(json.dumps(rec, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    for c in checks:
        print(("OK  " if c["ok"] else "FAIL") + f" {c['check']}: {c['value']} (expected {c['expected']})")
    print(f"{len(cnt)} folds, {len(cmp)} comparisons, {len(mt)} metric rows -> {rel(OUT)}")
    return 0 if rec["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
