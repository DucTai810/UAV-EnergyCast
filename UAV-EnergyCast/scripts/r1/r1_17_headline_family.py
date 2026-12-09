"""R1 checkpoint B, WP2.6: p-values and Holm adjustment of the headline families fixed in configs/r1/R1_headline_family.json (v2).

F1 = H1-H10 (source test; H9 = intersection of H9a and H9b), F2 = G1-G8 (the eight AMOVFLY folds). Forecast and distance
comparisons: paired flight sign-flip permutation test; missions: episode permutation test (an episode is run once with each
policy, so it is the paired unit). Point estimates and CIs are the stored ones; this script adds p-values only. Every per-unit
value is recomputed with the shared stored functions (fp_all_horizons, exp74_local_budget; imported, never edited) or read from
the stored per-flight and simulation records, and must reproduce the stored macro values before any p-value is computed.
No model is fitted (rule R3). Also writes the source-validation companions (unadjusted) and the duplicate-flight sensitivity
(post hoc, descriptive).

Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_17_headline_family.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "final"))
sys.path.insert(0, str(PROJECT / "scripts" / "r1"))
import _fppath  # noqa: E402,F401
import exp74_local_budget as E74  # noqa: E402  (stored local-budget functions; imported, never edited)
import fp_all_horizons as FAH  # noqa: E402  (stored all-horizon functions; imported, never edited)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energycast_final.common import RESULTS, sha256, utc_now  # noqa: E402
from energycast_final.evaluation import flight_mae  # noqa: E402
from energycast_v5.experiment_data import direction_data  # noqa: E402

CFG = PROJECT / "configs" / "r1" / "R1_headline_family.json"
OUT = RESULTS / "R1_headline_family"
SEED, B, ALPHA, RTOL, RTOL32 = 20261208, 20000, 0.05, 1e-9, 1e-6   # RTOL32: single-precision stored records
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
P, V = "power_w", "hspeed_mps"
MA = "Source-selected MA"
FPH = RESULTS / "final_phase"
R52, R57, R74, R82, R87 = (RESULTS / x for x in ("EXP52_speed_forecasting", "EXP57_generalization", "EXP74_local_budget_range",
                                                  "EXP82_mission_completion_risk", "EXP87_refocus_fold_matrix"))
MAIN_SETTING = dict(q=0.9, gap_mode="strict", route="R_continuation")
FOLDS = ["LOUO_UavG", "LOUO_UavR", "LOUO_UavY", "LOSO_FAFS", "LOSO_FAVS", "LOSO_VAFS", "LOSO_VAVS", "LOSO_Random"]
CHECKS = []


def check(what, recomputed, stored, rtol=RTOL):
    ok = bool(np.isclose(recomputed, stored, rtol=rtol, atol=1e-12))
    CHECKS.append(dict(check=what, recomputed=float(recomputed), stored=float(stored), rtol=rtol, equal=ok))
    assert ok, (what, recomputed, stored)


def perm_p(diff):
    """Two-sided paired sign-flip permutation p-value of the mean difference (fresh generator per comparison)."""
    d = np.asarray(diff, np.float64)
    rng = np.random.default_rng(SEED)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(B, d.size))
    stat = np.abs(signs @ d) / d.size
    return (1 + int((stat >= abs(d.mean()) - 1e-12).sum())) / (B + 1)


def episode_perm_p(vc, nc, vr, nr):
    """Two-sided episode permutation p-value of the difference in pooled violation rates (swap the policies within episodes)."""
    obs = vc.sum() / nc.sum() - vr.sum() / nr.sum()
    rng = np.random.default_rng(SEED)
    sw = rng.random((B, vc.size)) < 0.5
    cv, cn = np.where(sw, vr, vc).sum(1), np.where(sw, nr, nc).sum(1)
    rv, rn = np.where(sw, vc, vr).sum(1), np.where(sw, nc, nr).sum(1)
    stat = np.abs(cv / cn - rv / rn)
    return (1 + int((stat >= abs(obs) - 1e-12).sum())) / (B + 1), float(obs)


def holm(ps):
    ps = np.asarray(ps, np.float64)
    adj, run = np.empty(ps.size), 0.0
    for i, k in enumerate(np.argsort(ps, kind="mergesort")):
        run = max(run, min(1.0, (ps.size - i) * ps[k]))
        adj[k] = run
    return adj


def paired_flights(cand, ref):
    both = cand.index.intersection(ref.index)
    assert len(both) == len(cand) == len(ref), "candidate and reference must cover the same flights"
    return (cand[both] - ref[both]).astype(np.float64)


# ------------------------------------------------------------------------------------------------- H1-H2 (EXP52)
def speed_vs_constant(dup):
    pf = pd.read_csv(R52 / "paired_flight_bootstrap.csv")
    gate = json.loads((R52 / "gate_B.json").read_text(encoding="utf-8"))["directions"]
    rows, val, sens = [], [], []
    for hid, d in (("H1", DIRS[0]), ("H2", DIRS[1])):
        st = pf[(pf.direction == d) & (pf.split == "source_test") & (pf.comparison == "L_vs_Persistence") & (pf.horizon_s == 60)
                & (pf.metric == "distance_mae_m")].iloc[0]
        fm = pd.read_csv(R52 / d / "flight_metrics_source_test.csv.gz")
        fm = fm[(fm.horizon_s == 60) & (fm.split == "source_test")]
        cand = fm[fm.model == st.model].set_index("flight_id").s_cum_mae
        ref = fm[fm.model == "Persistence"].set_index("flight_id").s_cum_mae
        diff = paired_flights(cand, ref)
        check(f"{hid} reference mean", ref.mean(), st.reference_mean, RTOL32)
        check(f"{hid} difference", diff.mean(), st.difference, RTOL32)
        rows.append(dict(id=hid, split="source_test", unit="flight", n_units=diff.size, candidate=st.model, reference="Persistence",
                         candidate_mean=cand.mean(), reference_mean=ref.mean(), difference=diff.mean(), ci_low=st.ci95_low,
                         ci_high=st.ci95_high, relative=diff.mean() / ref.mean(), p_perm=perm_p(diff), p_boot_stored=st.p_value,
                         ci_source="EXP52 paired_flight_bootstrap.csv"))
        bv = gate[d]["learned"]["bootstrap_vs_persistence"]
        val.append(dict(id=hid, split="validation", candidate=gate[d]["learned_candidate"], reference="Persistence",
                        reference_mean=bv["reference_mean"], difference=bv["difference"], ci_low=bv["ci95_low"], ci_high=bv["ci95_high"],
                        relative=bv["relative"], p_perm=np.nan, source="EXP52 gate_B.json (per-flight validation values not stored)"))
        if d == DIRS[0]:
            dd = diff.drop(dup)
            sens.append(dict(id=hid, n_with=diff.size, n_without=dd.size, difference_with=diff.mean(), difference_without=dd.mean(),
                             relative_with=diff.mean() / ref.mean(), relative_without=dd.mean() / ref.drop(dup).mean(), p_perm_without=perm_p(dd)))
    return rows, val, sens


# ------------------------------------------------------------------------------------------------- H3, H4, H9 (all-horizon)
def energy_vs_ma(dup, datas):
    allh, pv = pd.read_csv(FPH / "all_horizon_results.csv"), pd.read_csv(FPH / "all_horizon_paired_vs_ma.csv")
    gate_all = json.loads((R52 / "gate_B.json").read_text(encoding="utf-8"))["directions"]
    rows, val, sens = [], [], []
    for d in DIRS:
        for s in ("source_test", "validation"):
            w = datas[d][s]
            models, _, _, _ = FAH.models_for(d, s, w, gate_all[d])
            y = w.power.astype(np.float64)
            fm = {}
            for m in (MA, "Power-TCN", "ACEM-Net"):
                pred = np.asarray(models[P][m], np.float64)
                fm[m] = flight_mae(pred, y, w.flight_id, P, 60, "cum", mask=np.isfinite(pred).all(1))
                stored = allh[(allh.direction == d) & (allh.split == s) & (allh.target == P) & (allh.model == m) & (allh.horizon_s == 60)]
                check(f"{d} {s} {m} 60-s energy MAE", fm[m].mean(), float(stored.cum_mae.iloc[0]))
            for m, hid in (("Power-TCN", "H3" if d == DIRS[0] else "H4"), ("ACEM-Net", "H9a" if d == DIRS[0] else "H9b")):
                st = pv[(pv.direction == d) & (pv.split == s) & (pv.target == P) & (pv.model == m) & (pv.kind == "cum")
                        & (pv.horizon_s == 60)].iloc[0]
                diff = paired_flights(fm[m], fm[MA])
                check(f"{hid} {s} difference", diff.mean(), st.difference)
                rec = dict(id=hid, split=s, unit="flight", n_units=diff.size, candidate=m, reference=MA, candidate_mean=fm[m].mean(),
                           reference_mean=fm[MA].mean(), difference=diff.mean(), ci_low=st.ci_low, ci_high=st.ci_high,
                           relative=diff.mean() / fm[MA].mean(), p_perm=perm_p(diff), p_boot_stored=np.nan,
                           ci_source="final_phase all_horizon_paired_vs_ma.csv")
                (rows if s == "source_test" else val).append(rec)
                if s == "source_test" and d == DIRS[0]:
                    dd = diff.drop(dup)
                    sens.append(dict(id=hid, n_with=diff.size, n_without=dd.size, difference_with=diff.mean(), difference_without=dd.mean(),
                                     relative_with=diff.mean() / fm[MA].mean(), relative_without=dd.mean() / fm[MA].drop(dup).mean(),
                                     p_perm_without=perm_p(dd)))
    return rows, val, sens


# ------------------------------------------------------------------------------------------------- H5-H6 (EXP74)
def local_speed_substitution(dup, datas):
    lock = json.loads((R74 / "budgets_lock.json").read_text(encoding="utf-8"))
    lock = lock.get("payload", lock)["budgets"]
    metrics = pd.read_csv(R74 / "local_budget_metrics.csv")
    metrics = metrics[metrics.subset == "all_origins"].set_index(["direction", "split", "budget", "method"])
    pairs = pd.read_csv(R74 / "paired_primary_budget.csv").set_index(["direction", "split", "budget", "candidate", "reference"])
    rows, val, sens = [], [], []
    for hid, d in (("H5", DIRS[0]), ("H6", DIRS[1])):
        traj = E74.load_trajectories(d, datas[d])
        b = lock[d]["source_relative"]["0.5"]
        for s in ("source_test", "validation"):
            methods, truth = traj[s]
            f = datas[d][s].flight_id
            _, _, dist_t = E74.outcome(*truth, b)
            fm = {}
            for m in ("MA", "MA_power_E_speed"):
                _, _, dist_p = E74.outcome(methods[m][0], methods[m][1], b)
                fm[m] = pd.Series(np.abs(dist_p - dist_t)).groupby(np.asarray(f)).mean()
                check(f"{hid} {s} {m} local-distance MAE", fm[m].mean(), metrics.loc[(d, s, "q0.5", m), "mae"])
            st = pairs.loc[(d, s, "q0.5", "MA_power_E_speed", "MA")]
            diff = paired_flights(fm["MA_power_E_speed"], fm["MA"])
            check(f"{hid} {s} difference", diff.mean(), st.difference)
            rec = dict(id=hid, split=s, unit="flight", n_units=diff.size, candidate="MA power x Speed-TCN speed", reference="MA x MA",
                       candidate_mean=fm["MA_power_E_speed"].mean(), reference_mean=fm["MA"].mean(), difference=diff.mean(),
                       ci_low=st.ci_low, ci_high=st.ci_high, relative=diff.mean() / fm["MA"].mean(), p_perm=perm_p(diff),
                       p_boot_stored=np.nan, ci_source="EXP74 paired_primary_budget.csv")
            (rows if s == "source_test" else val).append(rec)
            if s == "source_test" and d == DIRS[0]:
                dd = diff.drop(dup)
                sens.append(dict(id=hid, n_with=diff.size, n_without=dd.size, difference_with=diff.mean(), difference_without=dd.mean(),
                                 relative_with=diff.mean() / fm["MA"].mean(), relative_without=dd.mean() / fm["MA"].drop(dup).mean(),
                                 p_perm_without=perm_p(dd)))
    return rows, val, sens


# ------------------------------------------------------------------------------------------------- H7, H8, H10 (EXP82)
def missions(dup):
    m = pd.read_csv(R82 / "raw_exp82" / "missions.csv.gz")
    m = m[(m.suite == "exp82") & (m.q == MAIN_SETTING["q"]) & (m.gap_mode == MAIN_SETTING["gap_mode"]) & (m.route == MAIN_SETTING["route"])]
    vd = pd.read_csv(R82 / "violation_differences.csv").set_index(["stratum", "candidate", "reference"])
    rows, sens = [], []
    for hid, stratum, cand, ref in (("H7", "AMOVFLY_within", "RiskAware_Selected", "MovingAverage"),
                                    ("H8", "M100D_within", "RiskAware_Selected", "MovingAverage"),
                                    ("H10", "AMOVFLY_within", "RiskAware_Selected", "Power_CS")):
        st = vd.loc[(stratum, cand, ref)]

        def episode_sums(frame):
            x = frame[frame.stratum == stratum].copy()
            x["viol_ev"] = (x.reserve_violation.astype(bool) & x.truth_evaluable.astype(bool)).astype(int)
            g = x.groupby(["policy", "episode"]).agg(v=("viol_ev", "sum"), n=("truth_evaluable", "sum")).reset_index()
            c, r = g[g.policy == cand].set_index("episode")[["v", "n"]], g[g.policy == ref].set_index("episode")[["v", "n"]]
            eps = c.index.union(r.index)
            c, r = c.reindex(eps, fill_value=0), r.reindex(eps, fill_value=0)
            return c.v.to_numpy(float), c.n.to_numpy(float), r.v.to_numpy(float), r.n.to_numpy(float), len(eps)

        vc, nc, vr, nr, ne = episode_sums(m)
        check(f"{hid} candidate evaluable", nc.sum(), st.candidate_evaluable)
        check(f"{hid} reference evaluable", nr.sum(), st.reference_evaluable)
        check(f"{hid} candidate rate", vc.sum() / nc.sum(), st.candidate_violation_rate)
        check(f"{hid} reference rate", vr.sum() / nr.sum(), st.reference_violation_rate)
        p, obs = episode_perm_p(vc, nc, vr, nr)
        check(f"{hid} difference", obs, st.difference)
        rows.append(dict(id=hid, split=stratum, unit="episode", n_units=ne, candidate=cand, reference=ref,
                         candidate_mean=vc.sum() / nc.sum(), reference_mean=vr.sum() / nr.sum(), difference=obs, ci_low=st.ci_low,
                         ci_high=st.ci_high, relative=obs / (vr.sum() / nr.sum()), p_perm=p, p_boot_stored=np.nan,
                         ci_source="EXP82 violation_differences.csv (flight-clustered bootstrap)"))
        if stratum.startswith("AMOVFLY"):
            vc2, nc2, vr2, nr2, ne2 = episode_sums(m[m.flight_id != dup])
            p2, obs2 = episode_perm_p(vc2, nc2, vr2, nr2)
            sens.append(dict(id=hid, n_with=int(nc.sum() + nr.sum()), n_without=int(nc2.sum() + nr2.sum()), difference_with=obs,
                             difference_without=obs2, relative_with=obs / (vr.sum() / nr.sum()),
                             relative_without=obs2 / (vr2.sum() / nr2.sum()), p_perm_without=p2))
    return rows, sens


# ------------------------------------------------------------------------------------------------- F2 (folds)
def folds():
    f = pd.read_csv(R57 / "fold_flight_metrics.csv.gz")
    f = f[(f.target == V) & (f.horizon_s == 60) & (f.member == "ensemble")]
    c87 = pd.read_csv(R87 / "fold_comparisons_60s.csv")
    c87 = c87[(c87.model == "E_speed_only") & (c87.reference == "Persistence") & (c87.subset == "all")].set_index("fold")
    rows = []
    for k, fold in enumerate(FOLDS, 1):
        x = f[f.fold == fold]
        cand = x[x.model == "E_speed_only"].set_index("flight_id").m_cum_mae
        ref = x[x.model == "Persistence"].set_index("flight_id").m_cum_mae
        diff = paired_flights(cand, ref)
        st = c87.loc[fold]
        check(f"G{k} {fold} Speed-TCN mean", cand.mean(), st.model_mean, RTOL32)
        check(f"G{k} {fold} constant-speed mean", ref.mean(), st.reference_mean, RTOL32)
        check(f"G{k} {fold} difference", diff.mean(), st.difference, RTOL32)
        rows.append(dict(id=f"G{k}", fold=fold, unit="flight", n_units=diff.size, candidate="Speed-TCN (per-fold refit)",
                         reference="constant speed", candidate_mean=cand.mean(), reference_mean=ref.mean(), difference=diff.mean(),
                         ci_low=st.ci95_low, ci_high=st.ci95_high, relative=diff.mean() / ref.mean(), p_perm=perm_p(diff)))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_perm)
    out["survives_holm"] = out.p_holm <= ALPHA
    return out


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    assert cfg["version"] == 2 and cfg["status"].startswith("APPROVED"), "the family must be the approved version"
    OUT.mkdir(parents=True, exist_ok=True)
    dupj = json.loads((RESULTS / "R1_flight_duplicates" / "summary.json").read_text(encoding="utf-8"))
    (dup,) = set(dupj["content_groups"][0]) - set(dupj["not_in_flight_info"])
    assert FAH.B52["train_window_cap"] == E74.B52["train_window_cap"] and FAH.B52["window_cap_seed"] == E74.B52["window_cap_seed"]
    datas = {d: direction_data(d, FAH.B52["train_window_cap"], FAH.B52["window_cap_seed"]) for d in DIRS}

    r12, v12, s12 = speed_vs_constant(dup)
    r39, v39, s39 = energy_vs_ma(dup, datas)
    r56, v56, s56 = local_speed_substitution(dup, datas)
    r78, s78 = missions(dup)

    comp = pd.DataFrame(r12 + r39 + r56 + r78)
    h9 = comp[comp.id.isin(["H9a", "H9b"])].copy()
    f1 = comp[~comp.id.isin(["H9a", "H9b"])].copy()
    f1 = pd.concat([f1, pd.DataFrame([dict(id="H9", split="source_test", unit="flight", candidate="ACEM-Net", reference=MA,
                                           n_units=int(h9.n_units.sum()), p_perm=float(h9.p_perm.max()),
                                           ci_source="intersection-union of H9a and H9b: p = max(p_H9a, p_H9b)")])], ignore_index=True)
    order = {f"H{i}": i for i in range(1, 11)}
    f1 = f1.sort_values("id", key=lambda s: s.map(order)).reset_index(drop=True)
    f1["p_holm"] = holm(f1.p_perm)
    f1["survives_holm"] = f1.p_holm <= ALPHA
    f1["statement"] = f1.id.map({c["id"]: c["statement"] for c in cfg["comparisons"]})
    f2 = folds()

    val = pd.DataFrame(v12 + v39 + v56)
    sens = pd.DataFrame(s12 + s39 + s56 + s78)
    sens["survives_without_at_0.05_raw"] = sens.p_perm_without <= ALPHA
    f1.to_csv(OUT / "family_F1.csv", index=False)
    h9.to_csv(OUT / "h9_components.csv", index=False)
    f2.to_csv(OUT / "family_F2_folds.csv", index=False)
    val.to_csv(OUT / "validation_unadjusted.csv", index=False)
    sens.to_csv(OUT / "without_duplicate.csv", index=False)
    pd.DataFrame(CHECKS).to_csv(OUT / "checks.csv", index=False)

    summ = dict(
        created_utc=utc_now(), config=str(CFG.relative_to(PROJECT.parent)).replace("\\", "/"), config_sha256=sha256(CFG),
        permutations=B, seed=SEED, alpha=ALPHA, checks=len(CHECKS), all_checks_equal=bool(all(c["equal"] for c in CHECKS)),
        F1={r.id: dict(p_perm=r.p_perm, p_holm=r.p_holm, survives=bool(r.survives_holm)) for r in f1.itertuples()},
        F1_surviving=[r.id for r in f1.itertuples() if r.survives_holm],
        F2={r.fold: dict(p_perm=r.p_perm, p_holm=r.p_holm, survives=bool(r.survives_holm)) for r in f2.itertuples()},
        F2_all_eight_intersection_union=bool((f2.p_perm <= ALPHA).all()),
        F2_all_eight_holm=bool(f2.survives_holm.all()),
        duplicate_flight=dup,
        without_duplicate_max_abs_relative_change_of_difference=float(
            (sens.difference_without / sens.difference_with - 1).abs().max()),
        without_duplicate_sign_or_raw_0p05_changes=[r.id for r in sens.itertuples()
                                                    if (np.sign(r.difference_with) != np.sign(r.difference_without))
                                                    or ((r.p_perm_without <= ALPHA) != (f1.set_index("id").p_perm.get(r.id, h9.set_index("id").p_perm.get(r.id)) <= ALPHA))],
        inputs={str(p.relative_to(PROJECT.parent)).replace("\\", "/"): sha256(p) for p in [
            R52 / "paired_flight_bootstrap.csv", R52 / "gate_B.json", FPH / "all_horizon_results.csv", FPH / "all_horizon_paired_vs_ma.csv",
            R74 / "budgets_lock.json", R74 / "local_budget_metrics.csv", R74 / "paired_primary_budget.csv",
            R82 / "violation_differences.csv", R82 / "raw_exp82" / "missions.csv.gz", R57 / "fold_flight_metrics.csv.gz",
            R87 / "fold_comparisons_60s.csv"]},
    )
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(f1[["id", "split", "n_units", "difference", "ci_low", "ci_high", "p_perm", "p_holm", "survives_holm"]].to_string(index=False))
    print(h9[["id", "difference", "p_perm"]].to_string(index=False))
    print(f2[["id", "fold", "n_units", "difference", "p_perm", "p_holm", "survives_holm"]].to_string(index=False))
    print(sens.to_string(index=False))
    print(val[["id", "split", "difference", "ci_low", "ci_high", "p_perm"]].to_string(index=False))
    print(json.dumps({k: summ[k] for k in ("checks", "all_checks_equal", "F1_surviving", "F2_all_eight_intersection_union",
                                          "F2_all_eight_holm", "without_duplicate_sign_or_raw_0p05_changes")}, indent=1))


if __name__ == "__main__":
    main()
