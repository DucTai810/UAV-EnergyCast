"""R1 checkpoint E answers (Phase 4): the numbers and checks behind the wording of C1-C3 that the authors approved.

Reads stored results only (no model is fitted, rule R3) and writes one row per fact with its source file and selector, plus the
boolean checks the approved wording relies on. The article builder reads the same files.

C1 (answer 2): at the primary local allowance on the source test flights, the reference cell is MA power with the recorded
    future speed (Fig. B). Share of the MA error removed by the recorded speed; share of that removable error recovered by the
    Speed-TCN speed forecast; change from Power-TCN power alone. Validation numbers go to Online Resource 1 only.
C2 (answer 2): the cross-dataset statements, scoped to the neural-network models (the TCN-based models and PatchTST); the
    simple kinematic regression and the Power-CS power ensemble are reported separately.
C3 (answer 2): in the AMOVFLY setting no policy has a violation-rate interval below the MA policy's; in the M100D setting the
    policies whose interval lies below it, with counts (not adjusted for multiplicity).
Answer 9: PatchTST trained on AMOVFLY against Speed-TCN, 60-s path length on the M100D test flights (not adjusted).

Writes results/R1_phase4_facts/{facts.csv, summary.json}.
Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_24_phase4_facts.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RES = PROJECT / "results"
OUT = RES / "R1_phase4_facts"
DEC = RES / "R1_distance_decomposition"
HF = RES / "R1_headline_family"
ACC = RES / "R1_accuracy_exhibits"
R1B = RES / "R1_baselines"
R82 = RES / "EXP82_mission_completion_risk"
R95 = RES / "EXP95_polish_fold_ma_retabulation"
A, M = "AMOVFLY_to_M100D", "M100D_to_AMOVFLY"
DS = {A: "AMOVFLY", M: "M100D"}
MA = "Source-selected MA"
NEURAL_FIG_C = {"Power-TCN", "Direct TCN (global standardisation)", "CEM-Net (CEM-Integrated)", "ACEM-Net",
                "Residual TCN (selected MA anchor, local scale)", "Speed-TCN", "Source-Selected Speed Model"}
ROWS: list[dict] = []
CHECKS: dict[str, bool] = {}


def rel(p: Path) -> str:
    return p.relative_to(PROJECT).as_posix()


def fact(fid, statement, value, unit="", ci=(None, None), n=None, source=None, selector=""):
    ROWS.append(dict(id=fid, statement=statement, value=value, unit=unit, ci_low=ci[0], ci_high=ci[1], n_units=n,
                     source_file=rel(source) if source else "", selector=selector))


def check(name, ok):
    CHECKS[name] = bool(ok)


def c1():
    m = pd.read_csv(DEC / "matrix.csv")
    sh = pd.read_csv(DEC / "shares.csv")
    f1 = pd.read_csv(HF / "family_F1.csv").set_index("id")
    for split in ("source_test", "validation"):
        for d in (A, M):
            q = m[(m.direction == d) & (m.split == split) & (m.budget == "q0.5")]
            cell = lambda p, s: float(q[(q.power_source == p) & (q.speed_source == s)].mae_m.iloc[0])
            n = int(q.flights.iloc[0])
            ma, ma_rec, ma_tcn = cell("MA", "MA"), cell("MA", "recorded"), cell("MA", "TCN")
            tcn_rec, tcn_ma = cell("TCN", "recorded"), cell("TCN", "MA")
            tag = f"{DS[d]}, {split}, primary local allowance"
            sel = f"direction={d}, split={split}, budget=q0.5"
            fact(f"C1-{split}-{DS[d]}-ma", f"MA power x MA speed, {tag}", ma, "m", n=n, source=DEC / "matrix.csv", selector=sel + ", MA x MA")
            fact(f"C1-{split}-{DS[d]}-ma-rec", f"MA power x recorded speed (reference cell of C1), {tag}", ma_rec, "m", n=n,
                 source=DEC / "matrix.csv", selector=sel + ", MA x recorded")
            fact(f"C1-{split}-{DS[d]}-ma-stcn", f"MA power x Speed-TCN speed, {tag}", ma_tcn, "m", n=n, source=DEC / "matrix.csv",
                 selector=sel + ", MA x TCN")
            fact(f"C1-{split}-{DS[d]}-ptcn-rec", f"Power-TCN power x recorded speed, {tag}", tcn_rec, "m", n=n, source=DEC / "matrix.csv",
                 selector=sel + ", TCN x recorded")
            fact(f"C1-{split}-{DS[d]}-speed-share", f"share of the MA error removed by the recorded speed, {tag}", (ma - ma_rec) / ma, "share",
                 n=n, source=DEC / "matrix.csv", selector="(MA x MA - MA x recorded) / MA x MA")
            fact(f"C1-{split}-{DS[d]}-recovery", f"share of that removable error recovered by the Speed-TCN speed forecast, {tag}",
                 (ma - ma_tcn) / (ma - ma_rec), "share", n=n, source=DEC / "matrix.csv",
                 selector="(MA x MA - MA x TCN) / (MA x MA - MA x recorded)")
            fact(f"C1-{split}-{DS[d]}-recovery-ptcn-ref", f"the same share against the Power-TCN x recorded-speed cell, {tag}",
                 (ma - ma_tcn) / (ma - tcn_rec), "share", n=n, source=DEC / "matrix.csv",
                 selector="(MA x MA - MA x TCN) / (MA x MA - TCN x recorded)")
            fact(f"C1-{split}-{DS[d]}-power-alone", f"relative change from Power-TCN power alone (MA speed), {tag}", tcn_ma / ma - 1, "share",
                 n=n, source=DEC / "matrix.csv", selector="TCN x MA / MA x MA - 1")
            if split == "source_test":
                check(f"C1 {DS[d]}: the recorded speed removes most of the MA error (share > 0.5)", (ma - ma_rec) / ma > 0.5)
                check(f"C1 {DS[d]}: Speed-TCN recovers part of the removable error (0 < share < 1)", 0 < (ma - ma_tcn) / (ma - ma_rec) < 1)
                check(f"C1 {DS[d]}: Power-TCN power alone changes the MA error by less than 5 %", abs(tcn_ma / ma - 1) < 0.05)
                h = f1.loc["H5" if d == A else "H6"]
                fact(f"C1-H{'5' if d == A else '6'}", f"MA power x Speed-TCN speed minus MA x MA, {tag} (Holm family F1)", float(h.difference), "m",
                     (float(h.ci_low), float(h.ci_high)), int(h.n_units), HF / "family_F1.csv",
                     f"id=H{'5' if d == A else '6'}; p_holm={float(h.p_holm):.4g}; survives_holm={h.survives_holm}")
                check(f"C1 {DS[d]}: H5/H6 stored value equals the matrix cells", abs(float(h.difference) - (ma_tcn - ma)) < 1e-9)
    s = sh[sh.split.isin(["source_test", "validation"])]
    check("C1: speed dominates every row and column at every allowance and split (stored shares.csv)",
          bool(s.speed_dominates_every_row_and_column.all()))


def c2():
    c = pd.read_csv(ACC / "fig_C_data.csv")
    pt = pd.read_csv(R1B / "transformer" / "paired_60s.csv")
    pt = pt[pt.flights_dropped.isna() & (pt.reference == MA)]
    kin = pd.read_csv(R1B / "kinematic" / "paired_60s.csv")
    kin = kin[kin.flights_dropped.isna() & (kin.reference == MA) & (kin.split == "target_test")]
    g = lambda t, d: c[(c.target == t) & (c.direction == d)]
    p_ = lambda t, d: pt[(pt.target == t) & (pt.direction == d) & (pt.split == "target_test")].iloc[0]
    # trained on AMOVFLY, energy on the M100D test flights
    e_am = g("power_w", A)
    neural = e_am[e_am.model.isin(NEURAL_FIG_C)]
    pam = p_("power_w", A)
    check("C2: trained on AMOVFLY, every neural power model's 60-s energy MAE ratio to the MA on the M100D test flights has its "
          "interval below 1, PatchTST's paired interval below 0", bool((neural.target_test_hi < 1).all()) and pam.ci_high < 0)
    pcs = e_am[e_am.model == "Power-CS ensemble"].iloc[0]
    check("C2: the Power-CS power ensemble (not a neural model) is also below the MA there", pcs.target_test_hi < 1)
    ka = kin[kin.direction == A]
    check("C2: the simple kinematic regression (constant or Speed-TCN speed) is above the MA there", bool((ka.ci_low > 0).all()) and len(ka) == 2)
    for _, r in neural.iterrows():
        fact(f"C2-AtoM-energy-{r.label}", f"trained on AMOVFLY, {r.label}: 60-s energy MAE / MA, M100D test flights", float(r.target_test_ratio),
             "ratio", (float(r.target_test_lo), float(r.target_test_hi)), int(r.target_test_n), ACC / "fig_C_data.csv",
             f"target=power_w, direction={A}, model={r.model}")
    fact("C2-AtoM-energy-PatchTST", "trained on AMOVFLY, PatchTST minus MA, 60-s energy MAE, M100D test flights", float(pam.difference), "Wh",
         (float(pam.ci_low), float(pam.ci_high)), int(pam.n_flights), R1B / "transformer" / "paired_60s.csv",
         f"direction={A}, split=target_test, target=power_w, reference={MA}")
    # trained on M100D, on the AMOVFLY test flights
    for t, unit in (("hspeed_mps", "m"), ("power_w", "Wh")):
        e = g(t, M)
        nn = e[e.model.isin(NEURAL_FIG_C)]
        p = p_(t, M)
        above = nn[nn.target_test_lo > 1]
        incl = nn[(nn.target_test_lo <= 1) & (nn.target_test_hi >= 1)]
        if t == "hspeed_mps":
            check("C2: trained on M100D, every neural speed model is above the MA for path length on the AMOVFLY test flights (PatchTST included)",
                  len(above) == len(nn) and p.ci_low > 0)
        else:
            check("C2: trained on M100D, every neural power model except ACEM-Net is above the MA for energy on the AMOVFLY test flights; "
                  "ACEM-Net's interval includes 1; PatchTST is above", set(incl.label) == {"ACEM-Net"} and len(above) == len(nn) - 1 and p.ci_low > 0)
        for _, r in nn.iterrows():
            fact(f"C2-MtoA-{t}-{r.label}", f"trained on M100D, {r.label}: 60-s MAE / MA, AMOVFLY test flights ({t})", float(r.target_test_ratio),
                 "ratio", (float(r.target_test_lo), float(r.target_test_hi)), int(r.target_test_n), ACC / "fig_C_data.csv",
                 f"target={t}, direction={M}, model={r.model}")
        fact(f"C2-MtoA-{t}-PatchTST", f"trained on M100D, PatchTST minus MA, 60-s MAE, AMOVFLY test flights ({t})", float(p.difference), unit,
             (float(p.ci_low), float(p.ci_high)), int(p.n_flights), R1B / "transformer" / "paired_60s.csv",
             f"direction={M}, split=target_test, target={t}, reference={MA}")
    # Direct TCN: most accurate on the source test, largest error under the shift (trained on M100D)
    for t in ("power_w", "hspeed_mps"):
        e = g(t, M)
        nn = e[e.model.isin(NEURAL_FIG_C)]
        check(f"C2: trained on M100D, the Direct TCN has the lowest source-test ratio and the highest other-dataset ratio ({t})",
              nn.loc[nn.source_test_ratio.idxmin()].label == "Direct TCN" and nn.loc[nn.target_test_ratio.idxmax()].label == "Direct TCN")
    # folds: Speed-TCN against constant speed (family F2) and against the fold's MA (post hoc pairing)
    f2 = pd.read_csv(HF / "family_F2_folds.csv")
    check("C2: all eight fold comparisons with constant speed survive Holm (family F2)", len(f2) == 8 and bool(f2.survives_holm.all()))
    fm = pd.read_csv(R95 / "fold_speedtcn_vs_ma_60s.csv")
    fm = fm[(fm.model == "E_speed_only") & (fm.reference == "SelectedMA_speed")]
    lo, hi = int((fm.ci95_high < 0).sum()), int((fm.ci95_low > 0).sum())
    check("C2: against the fold MA, Speed-TCN is lower in four folds, higher in two (FAFS, FAVS), inconclusive in two",
          lo == 4 and hi == 2 and set(fm[fm.ci95_low > 0].held_out) == {"FAFS", "FAVS"})
    fact("C2-folds-vs-MA", "Speed-TCN against the fold MA, 60-s path length: folds lower / higher / inconclusive", f"{lo}/{hi}/{8 - lo - hi}",
         "folds", source=R95 / "fold_speedtcn_vs_ma_60s.csv", selector="model=E_speed_only, reference=SelectedMA_speed")
    fact("C2-folds-flights", "held-out test flights per fold (range)", f"{int(f2.n_units.min())}-{int(f2.n_units.max())}", "flights",
         source=HF / "family_F2_folds.csv", selector="n_units")


def c3():
    vd = pd.read_csv(R82 / "violation_differences.csv")
    mt = pd.read_csv(R82 / "metrics_main.csv").set_index(["stratum", "policy"])
    f1 = pd.read_csv(HF / "family_F1.csv").set_index("id")
    a = vd[(vd.stratum == "AMOVFLY_within") & (vd.reference == "MovingAverage")]
    check("C3: in the AMOVFLY setting no policy has a violation-rate interval below the MA policy's", bool((a.ci_high >= 0).all()) and len(a) == 18)
    fact("C3-A-policies", "policies compared with the MA policy in the AMOVFLY setting; intervals below zero", f"{len(a)}; {int((a.ci_high < 0).sum())}",
         "policies", source=R82 / "violation_differences.csv", selector="stratum=AMOVFLY_within, reference=MovingAverage")
    for hid in ("H7", "H8", "H10"):
        h = f1.loc[hid]
        fact(f"C3-{hid}", f"{h.candidate} minus {h.reference}, violation rate, {h.split}", float(h.difference), "rate", (float(h.ci_low), float(h.ci_high)),
             int(h.n_units), HF / "family_F1.csv", f"id={hid}; p_holm={float(h.p_holm):.4g}; survives_holm={h.survives_holm}")
    for s in ("AMOVFLY_within", "M100D_within"):
        for p in ("MovingAverage", "RiskAware_Selected", "RiskAware_Selected_validated_only", "RiskAware_MA", "Power_CS"):
            r = mt.loc[(s, p)]
            fact(f"C3-{s}-{p}", f"{p}, {s}: completed within the reserve / requests; violations / evaluable assignments",
                 f"{int(r.completed_within_reserve_requests)}/{int(r.total_requests)}; {int(r.reserve_violations)}/{int(r.truth_evaluable)}",
                 "counts", n=int(r.total_requests), source=R82 / "metrics_main.csv",
                 selector=f"stratum={s}, policy={p}: completed_within_reserve_requests, total_requests, reserve_violations, truth_evaluable")
            fact(f"C3-{s}-{p}-completion", f"{p}, {s}: completion rate", float(r.completion_rate), "rate", n=int(r.total_requests),
                 source=R82 / "metrics_main.csv", selector=f"stratum={s}, policy={p}: completion_rate")
    rs, vo = mt.loc[("AMOVFLY_within", "RiskAware_Selected")], mt.loc[("AMOVFLY_within", "RiskAware_Selected_validated_only")]
    check("C3: refusing every plan beyond 60 s cuts completion from 0.711 to 0.321 (AMOVFLY)",
          f"{rs.completion_rate:.3f}" == "0.711" and f"{vo.completion_rate:.3f}" == "0.321"
          and abs(vo.completion_rate - vo.completed_within_reserve_requests / vo.total_requests) < 1e-12)
    mm = vd[(vd.stratum == "M100D_within") & (vd.reference == "MovingAverage")]
    below = mm[mm.ci_high < 0]
    check("C3: in the M100D setting exactly two policies have intervals below the MA policy's: the risk-aware MA and the validated-horizon "
          "variant, both with no violation", set(below.candidate) == {"RiskAware_MA", "RiskAware_Selected_validated_only"}
          and all(int(mt.loc[("M100D_within", p)].reserve_violations) == 0 for p in below.candidate))
    vm = mt.loc[("M100D_within", "RiskAware_Selected_validated_only")]
    check("C3: the M100D validated-horizon variant completed more requests than the MA policy",
          vm.completion_rate > mt.loc[("M100D_within", "MovingAverage")].completion_rate)
    for _, r in below.iterrows():
        fact(f"C3-M100D-below-{r.candidate}", f"{r.candidate} minus MovingAverage, violation rate, M100D setting (not adjusted for multiplicity)",
             float(r.difference), "rate", (float(r.ci_low), float(r.ci_high)), int(r.clusters), R82 / "violation_differences.csv",
             f"stratum=M100D_within, candidate={r.candidate}, reference=MovingAverage; evaluable {int(r.candidate_evaluable)} vs {int(r.reference_evaluable)}")


def answer9():
    pt = pd.read_csv(R1B / "transformer" / "paired_60s.csv")
    r = pt[pt.flights_dropped.isna() & (pt.direction == A) & (pt.split == "target_test") & (pt.target == "hspeed_mps")
           & (pt.reference == "Speed-TCN")].iloc[0]
    check("Answer 9: trained on AMOVFLY, PatchTST's 60-s path-length error on the M100D test flights is below Speed-TCN's (interval below zero)",
          r.ci_high < 0)
    fact("A9-PatchTST-vs-SpeedTCN", "trained on AMOVFLY, PatchTST minus Speed-TCN, 60-s path length, M100D test flights (not adjusted)",
         float(r.difference), "m", (float(r.ci_low), float(r.ci_high)), int(r.n_flights), R1B / "transformer" / "paired_60s.csv",
         f"direction={A}, split=target_test, target=hspeed_mps, reference=Speed-TCN")
    fact("A9-means", "PatchTST and Speed-TCN 60-s path-length MAE there", f"{r.candidate_mean:.3f}; {r.reference_mean:.3f}", "m",
         n=int(r.n_flights), source=R1B / "transformer" / "paired_60s.csv", selector="candidate_mean; reference_mean")


def main():
    c1()
    c2()
    c3()
    answer9()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ROWS).to_csv(OUT / "facts.csv", index=False, lineterminator="\n")
    s = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), script=rel(Path(__file__)), facts=len(ROWS),
             checks=CHECKS, all_checks_hold=all(CHECKS.values()),
             note="Stored results only; no model fitted. C1 shares are ratios of macro-flight MAE (post hoc, descriptive).")
    (OUT / "summary.json").write_bytes((json.dumps(s, indent=1) + "\n").encode("utf-8"))
    for k, v in CHECKS.items():
        print(("ok   " if v else "FAIL ") + k)
    print(f"{len(ROWS)} facts; all checks hold: {s['all_checks_hold']}")


if __name__ == "__main__":
    main()
