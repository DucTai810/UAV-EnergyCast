"""EXP82/EXP83 analysis of the raw benchmark tables (configs/smart_city/EXP82_benchmark_protocol.json, EXP83_charging_reassignment.json).

Usage: exp82_analyse.py
Reads results/EXP82_mission_completion_risk/raw_exp82 and raw_exp83 (scripts/smart_city/exp82_benchmark.py) and writes, in the same folder:
  denominators.csv, metrics_main.csv, metrics_by_fleet.csv, metrics_by_beta.csv, metrics_by_route_class.csv   (strict, R_continuation, q = 0.9)
  violation_differences.csv   flight-clustered bootstrap CIs (2,000 replicates, seed 8201) of every policy vs MovingAverage and Power_CS
  advancement.json            frozen advancement decision and application default
  risk_coverage_curves.csv, fig_risk_coverage.png
  sensitivity_metrics.csv     locf5 and R_declared_nominal
  results/EXP83_charging_and_reassignment/exp83_metrics.csv, exp83_decision.json (raw EXP83 runs stay in raw_exp83 here)
  scenario_validity.csv       old (EXP77 corrected legacy schedule) vs new (EXP78) request availability and censoring
Nothing here selects a parameter; every rule was fixed in the protocol files before the benchmark was scored.
"""
import json
from pathlib import Path

import _scpath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_smartcity.common import CONFIGS, RESULTS, RunLog, environment, git_state, rel, result_dir, sha256, utc_now, write_json

OUT = result_dir("EXP82")
OUT83 = result_dir("EXP83")
CFG_PATH = CONFIGS / "EXP82_benchmark_protocol.json"
C83_PATH = CONFIGS / "EXP83_charging_reassignment.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
C83 = json.loads(C83_PATH.read_text(encoding="utf-8"))
STRATA = ["AMOVFLY_within", "M100D_within", "AMOVFLY_to_M100D_transfer", "M100D_to_AMOVFLY_transfer"]
RUN = ["suite", "stratum", "fleet_size", "seed", "beta", "policy", "gap_mode", "route", "reassignment", "recharge"]
B, SEED = 2000, 8201
UNASSIGNED = ["NO_FEASIBLE_CANDIDATE", "DEFER", "ABSTAIN", "INSUFFICIENT_TELEMETRY", "EXTRAPOLATION_REQUIRED", "NO_AVAILABLE_UAV", "RETURN_TO_HOME", "RECHARGE"]


def load(suite):
    raw = OUT / f"raw_{suite}"
    t = {k: pd.read_csv(raw / f"{k}.csv.gz", low_memory=False) for k in ("requests", "missions", "advisories", "runs")}
    for k in t:
        t[k]["suite"] = suite
    return t


def _bool(s):
    if s.dtype == bool:
        return s
    return s.map(lambda x: str(x) in ("True", "1", "1.0"))


def request_table(R, M):
    """One row per original request with its request-level completion (any mission for the request or its re-queued copy
    completed within the reserve)."""
    R = R.copy()
    M = M.copy()
    R["base_id"] = R.request_id.astype(str).str.replace(r"/R$", "", regex=True)
    M["base_id"] = M.request_id.astype(str).str.replace(r"/R$", "", regex=True)
    M["cwr"] = _bool(M.completed_within_reserve)
    done = M.groupby(RUN + ["base_id"]).cwr.any().rename("completed_within_reserve").reset_index()
    orig = R[R.requeued_from.isna()].merge(done, on=RUN + ["base_id"], how="left")
    orig["completed_within_reserve"] = orig.completed_within_reserve.fillna(False).astype(bool)
    rq = R[R.requeued_from.notna()][RUN + ["base_id", "final_outcome"]].rename(columns={"final_outcome": "requeue_outcome"})
    orig = orig.merge(rq, on=RUN + ["base_id"], how="left")
    orig["false_rejection"] = orig.false_rejection.map(lambda x: None if pd.isna(x) else (x is True or x == "True" or x == 1.0))
    return orig


def metrics(Rq, M, A, U, by):
    """Denominators and metrics per group (protocol 'metrics' field)."""
    M = M.copy()
    for c in ("truth_evaluable", "reserve_violation", "completed_within_reserve", "interrupted", "aborted"):
        M[c] = _bool(M[c])
    M["margin_at_completion_wh"] = np.where(M.outcome == "COMPLETED", M.remaining_at_end_wh - M.reserve_wh, np.nan)
    M["false_feasible"] = M.truth_evaluable & M.reserve_violation & (pd.to_numeric(M.planned_margin_wh, errors="coerce") >= 0)
    M["planned_nonneg"] = M.truth_evaluable & (pd.to_numeric(M.planned_margin_wh, errors="coerce") >= 0)
    rows = []
    rg = Rq.groupby(by)
    mg = dict(list(M.groupby(by)))
    ag = dict(list(A.groupby(by))) if len(A) else {}
    ug = dict(list(U.groupby(by))) if len(U) else {}
    for key, r in rg:
        m = mg.get(key, M.iloc[:0])
        a = ag.get(key, A.iloc[:0]) if len(A) else A
        u = ug.get(key)
        n = len(r)
        unassigned = r[r.final_outcome != "ASSIGN"]
        fr_eval = unassigned.false_rejection.notna()
        ev = int(m.truth_evaluable.sum())
        viol = int(m.reserve_violation.sum())
        ep_rate = r.groupby("episode").completed_within_reserve.mean()
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update(
            total_requests=n, available_at_first=int((r.available_at_first > 0).sum()), assigned=int((r.final_outcome == "ASSIGN").sum()),
            rejected=int((r.final_outcome == "NO_FEASIBLE_CANDIDATE").sum()), deferred_requests=int(_bool(r.deferred).sum()),
            expired_after_defer=int((r.final_outcome == "DEFER").sum()), abstained=int((r.final_outcome == "ABSTAIN").sum()),
            insufficient_telemetry=int((r.final_outcome == "INSUFFICIENT_TELEMETRY").sum()),
            extrapolation_required=int((r.final_outcome == "EXTRAPOLATION_REQUIRED").sum()),
            no_available_uav=int((r.final_outcome == "NO_AVAILABLE_UAV").sum()),
            missions=len(m), truth_evaluable=ev, censored_recording_end=int((m.outcome == "CENSORED_RECORDING_END").sum()),
            censored_telemetry_gap=int((m.outcome == "CENSORED_TELEMETRY_GAP").sum()), aborted=int(m.aborted.sum()),
            completed_within_reserve_requests=int(r.completed_within_reserve.sum()), reserve_violations=viol, interruptions=int(m.interrupted.sum()),
            completion_rate=float(r.completed_within_reserve.mean()), completion_rate_macro_episode=float(ep_rate.mean()),
            assignment_rate=float((r.final_outcome == "ASSIGN").mean()),
            violation_rate=viol / ev if ev else np.nan, violations_per_request=viol / n if n else np.nan,
            false_feasibility=int(m.false_feasible.sum()),
            false_feasibility_rate=float(m.false_feasible.sum() / m.planned_nonneg.sum()) if m.planned_nonneg.sum() else np.nan,
            false_rejection_checked=int(fr_eval.sum()), false_rejections=int((unassigned.false_rejection == True).sum()),  # noqa: E712
            false_rejection_rate=float((unassigned.false_rejection == True).sum() / fr_eval.sum()) if fr_eval.sum() else np.nan,  # noqa: E712
            response_s_median=float(m.loc[m.outcome == "COMPLETED", "true_response_s"].median()) if (m.outcome == "COMPLETED").any() else np.nan,
            margin_at_completion_wh_median=float(np.nanmedian(m.margin_at_completion_wh)) if m.margin_at_completion_wh.notna().any() else np.nan,
            recharge_advisories=len(a), early_advisories=int(_bool(a.early).sum()) if len(a) else 0,
            early_advisory_checked=int(a.early.notna().sum()) if len(a) else 0,
        )
        if u is not None:
            row.update(runs=len(u), unauthorised_assignments=int(u.unauthorised_assignments.sum()), reassigned_while_running=int(u.reassigned_while_running.sum()),
                       ledger_max_abs_difference_wh=float(u.ledger_max_abs_difference_wh.max()), charge_sessions=int(u.charge_sessions.sum()),
                       charge_queue_events=int(u.charge_queue_events.sum()), reserve_breaches=int(u.reserve_breaches.sum()),
                       idle_exhaustions=int(u.idle_exhaustions.sum()), decision_ms_p50=float(u.decision_ms_p50.median()),
                       decision_ms_p95_max=float(u.decision_ms_p95.max()))
            for c in ("reserve_breaches_in_mission", "reserve_breaches_returning", "reserve_breaches_idle"):
                if c in u:
                    row[c] = int(u[c].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def pools():
    from energycast_v5.motion_data import splits
    tab = splits()
    return {ds: sorted(tab[(tab.dataset == ds) & (tab.split == "test")].flight_id) for ds in ("AMOVFLY", "M100D")}


def flight_counts(m, flights):
    ev = m[_bool(m.truth_evaluable)]
    g = ev.groupby("flight_id").agg(e=("truth_evaluable", "size"), v=("reserve_violation", lambda s: int(_bool(s).sum())))
    g = g.reindex(flights, fill_value=0)
    assert set(ev.flight_id) <= set(flights), "a mission flew a flight outside the fleet dataset's test pool"
    return g.e.to_numpy(float), g.v.to_numpy(float)


def bootstrap_differences(M, policies, refs, pool_by_stratum):
    """Flight-clustered bootstrap of the violation-rate difference candidate - reference (common resamples within a stratum)."""
    rows = []
    for si, s in enumerate(STRATA):
        Ms = M[M.stratum == s]
        flights = pool_by_stratum[s]
        rng = np.random.default_rng([SEED, si])
        idx = rng.integers(0, len(flights), size=(B, len(flights)))
        W = np.stack([np.bincount(i, minlength=len(flights)) for i in idx]).astype(float)
        cnt = {p: flight_counts(Ms[Ms.policy == p], flights) for p in set(policies) | set(refs)}
        for ref in refs:
            er, vr = cnt[ref]
            for p in policies:
                if p == ref:
                    continue
                ec, vc = cnt[p]
                with np.errstate(invalid="ignore", divide="ignore"):
                    d = (W @ vc) / (W @ ec) - (W @ vr) / (W @ er)
                ok = np.isfinite(d)
                point = (vc.sum() / ec.sum() - vr.sum() / er.sum()) if ec.sum() and er.sum() else np.nan
                rows.append(dict(stratum=s, candidate=p, reference=ref, candidate_evaluable=int(ec.sum()), reference_evaluable=int(er.sum()),
                                 candidate_violation_rate=vc.sum() / ec.sum() if ec.sum() else np.nan,
                                 reference_violation_rate=vr.sum() / er.sum() if er.sum() else np.nan, difference=point,
                                 ci_low=float(np.percentile(d[ok], 2.5)) if ok.sum() > 100 else np.nan,
                                 ci_high=float(np.percentile(d[ok], 97.5)) if ok.sum() > 100 else np.nan,
                                 valid_replicates=int(ok.sum()), clusters=len(flights), clusters_used=int((ec + er > 0).sum())))
    return pd.DataFrame(rows)


def advancement(main, diffs):
    adv = CFG["advancement"]
    out = {"criteria": adv, "candidates": {}}
    for c in adv["candidates"]:
        per = {}
        for s in adv["decision_strata"]:
            checks = {}
            for ref in adv["references"]:
                mc = main[(main.policy == c) & (main.stratum == s)].iloc[0]
                mr = main[(main.policy == ref) & (main.stratum == s)].iloc[0]
                dd = diffs[(diffs.stratum == s) & (diffs.candidate == c) & (diffs.reference == ref)].iloc[0]
                evaluable = mc.truth_evaluable >= 30 and mr.truth_evaluable >= 30
                risk = bool(dd.difference <= -0.02 and dd.ci_high < 0)
                util = bool(mc.completion_rate >= mr.completion_rate - 0.02)
                cov = bool(mc.assignment_rate >= 0.8 * mr.assignment_rate)
                checks[ref] = dict(evaluable=bool(evaluable), risk=risk, utility=util, coverage=cov, passes=bool(evaluable and risk and util and cov),
                                   violation_difference=float(dd.difference), ci=[float(dd.ci_low), float(dd.ci_high)],
                                   candidate=dict(evaluable=int(mc.truth_evaluable), violation_rate=float(mc.violation_rate), completion_rate=float(mc.completion_rate),
                                                  assignment_rate=float(mc.assignment_rate)),
                                   reference=dict(evaluable=int(mr.truth_evaluable), violation_rate=float(mr.violation_rate), completion_rate=float(mr.completion_rate),
                                                  assignment_rate=float(mr.assignment_rate)))
            per[s] = dict(checks=checks, evaluable=all(v["evaluable"] for v in checks.values()), passes=all(v["passes"] for v in checks.values()))
        passing = [s for s, v in per.items() if v["passes"]]
        if len(passing) == len(adv["decision_strata"]):
            decision = "ADVANCES"
        elif len(passing) == 1:
            decision = "PARTIAL"
        else:
            decision = "FAIL"
        out["candidates"][c] = dict(strata=per, decision=decision)
    d = out["candidates"]
    out["application_default"] = ("RiskAware_Selected" if d["RiskAware_Selected"]["decision"] == "ADVANCES" else
                                   "Reliability_Selected" if d["Reliability_Selected"]["decision"] == "ADVANCES" else "MovingAverage")
    return out


def curves(Rq, M, A, U):
    sel = Rq[Rq.base_policy.isin(["RiskAware_Selected", "RiskAware_MA"]) & (Rq.gap_mode == "strict") & (Rq.route == "R_continuation")]
    msel = M[M.base_policy.isin(["RiskAware_Selected", "RiskAware_MA"]) & (M.gap_mode == "strict") & (M.route == "R_continuation")]
    t = metrics(sel, msel, A.iloc[:0], U[U.base_policy.isin(["RiskAware_Selected", "RiskAware_MA"])], ["base_policy", "q", "stratum"])
    return t[["base_policy", "q", "stratum", "total_requests", "assigned", "assignment_rate", "truth_evaluable", "reserve_violations", "violation_rate",
              "completion_rate", "false_rejection_rate"]]


def plot_curves(cv, main):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    colors = {"RiskAware_Selected": "#2a6fdb", "RiskAware_MA": "#d9822b"}
    for ax, s in zip(axes, ["AMOVFLY_within", "M100D_within"]):
        for p, c in colors.items():
            g = cv[(cv.base_policy == p) & (cv.stratum == s)].sort_values("q")
            ax.plot(g.assignment_rate, g.violation_rate, "-o", color=c, lw=2, ms=6, label=p.replace("_", " "))
            for _, r in g.iterrows():
                ax.annotate(f"q={r.q:g}", (r.assignment_rate, r.violation_rate), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color="#333")
        for ref, mk in (("MovingAverage", "s"), ("Power_CS", "^")):
            r = main[(main.policy == ref) & (main.stratum == s)].iloc[0]
            ax.plot(r.assignment_rate, r.violation_rate, mk, color="#555", ms=8, mfc="white", mew=1.6, label=ref.replace("_", "-") + " (V4 engine)")
        ax.set_title(s.replace("_", " "), fontsize=10)
        ax.set_xlabel("Assignment rate (share of all requests)")
        ax.set_ylabel("Reserve-violation rate (truth-evaluable)")
        ax.grid(alpha=0.25, lw=0.6)
    axes[0].legend(fontsize=8, frameon=False)
    fig.savefig(OUT / "fig_risk_coverage.png", dpi=200)
    plt.close(fig)


def exp83(R2, M2, A2, U2, R3, M3, A3, U3, default):
    pols = C83["policies"]
    base = [t[(t.policy.isin(pols)) & (t.gap_mode == "strict") & (t.route == "R_continuation")] for t in (R2, M2, A2, U2)]
    rq = request_table(pd.concat([base[0], R3]), pd.concat([base[1], M3]))
    M = pd.concat([base[1], M3])
    A = pd.concat([base[2], A3])
    U = pd.concat([base[3], U3])
    for t in (rq, M, A, U):
        t["variant"] = np.where(t.reassignment == "monitor_abort", "monitor_abort", np.where(t.recharge == "none", "no_charging", "baseline"))
    t = metrics(rq, M, A, U, ["policy", "stratum", "variant"])
    # re-assignment outcomes
    ab = M[_bool(M.aborted)]
    extra = []
    for (p, s, v), g in rq.groupby(["policy", "stratum", "variant"]):
        a = ab[(ab.policy == p) & (ab.stratum == s) & (ab.variant == v)]
        cf = a.abort_counterfactual_completed_within_reserve if "abort_counterfactual_completed_within_reserve" in a else pd.Series(dtype=object)
        requeued = g[g.requeue_outcome.notna()]
        extra.append(dict(policy=p, stratum=s, variant=v, aborts=len(a), requeued=len(requeued),
                          requeued_reassigned=int((requeued.requeue_outcome == "ASSIGN").sum()),
                          successful_reassignments=int((requeued.completed_within_reserve).sum()),
                          unnecessary_aborts=int(_bool(cf.dropna()).sum()), abort_counterfactual_evaluable=int(cf.notna().sum())))
    t = t.merge(pd.DataFrame(extra), on=["policy", "stratum", "variant"], how="left")
    dec = {}
    for s in ("AMOVFLY_within", "M100D_within"):
        b = t[(t.policy == default) & (t.stratum == s) & (t.variant == "baseline")].iloc[0]
        r = t[(t.policy == default) & (t.stratum == s) & (t.variant == "monitor_abort")].iloc[0]
        dec[s] = dict(baseline_violation_rate=float(b.violation_rate), monitor_abort_violation_rate=float(r.violation_rate),
                      baseline_completion_rate=float(b.completion_rate), monitor_abort_completion_rate=float(r.completion_rate),
                      lowers_violations=bool(r.violation_rate < b.violation_rate),
                      completion_within_tolerance=bool(r.completion_rate >= b.completion_rate - 0.02))
    enabled = all(v["lowers_violations"] and v["completion_within_tolerance"] for v in dec.values())
    return t, dict(rule=C83["decision"], policy=default, strata=dec, automatic_reassignment_enabled=bool(enabled))


def scenario_validity(main_rq, main_m):
    s = pd.read_csv(RESULTS / "EXP77_mission_simulator_correction/controlled_comparison_summary.csv")
    s = s[(s.simulator == "corrected_strict") & (s.scope == "all_types")]
    old = s.groupby(["dataset", "mapping"]).agg(requests=("requests", "sum"), available=("available_at_arrival", "sum"), assigned=("assigned", "sum"),
                                                  censored=("censored", "sum"), evaluable=("truth_evaluable", "sum")).reset_index()
    old["protocol"] = "EXP58 schedule on the corrected simulator (EXP77, legacy prefix ledger, no waiting)"
    old["scope"] = old.dataset + " / " + old.mapping
    keep = ["Random", "Nearest", "HighestBattery", "CurrentPower_ConstantSpeed", "MovingAverage", "Power_CS", "Independent_EM", "Independent_TCNs", "CEM_Net", "ACEM_Net"]
    r = main_rq[main_rq.policy.isin(keep)]
    m = main_m[main_m.policy.isin(keep)]
    new = r.groupby("stratum").agg(requests=("request_id", "size"), available=("available_at_first", lambda x: int((x > 0).sum())),
                                   assigned=("final_outcome", lambda x: int((x == "ASSIGN").sum()))).reset_index()
    cen = m.groupby("stratum").agg(censored=("outcome", lambda x: int(x.isin(["CENSORED_RECORDING_END", "CENSORED_TELEMETRY_GAP"]).sum())),
                                   evaluable=("truth_evaluable", lambda x: int(_bool(x).sum()))).reset_index()
    new = new.merge(cen, on="stratum")
    new["protocol"] = "EXP78 protocol (staggered launches, warm-up, waiting, charging)"
    new["scope"] = new.stratum
    both = pd.concat([old, new], ignore_index=True)
    both["available_share"] = both.available / both.requests
    both["assignment_share"] = both.assigned / both.requests
    both["censored_share_of_assigned"] = both.censored / both.assigned
    both["policies"] = len(keep)
    return both[["protocol", "scope", "policies", "requests", "available", "available_share", "assigned", "assignment_share", "censored",
                 "censored_share_of_assigned", "evaluable"]]


def main():
    log = RunLog("EXP82-analysis", Path(__file__))
    try:
        e2, e3 = load("exp82"), load("exp83")
        R2, M2, A2, U2 = e2["requests"], e2["missions"], e2["advisories"], e2["runs"]
        assert not U2.duplicated(RUN).any() and not e3["runs"].duplicated(RUN).any()
        assert not R2.duplicated(RUN + ["request_id"]).any()
        assert int(U2.unauthorised_assignments.sum()) == 0 and int(e3["runs"].unauthorised_assignments.sum()) == 0
        rq = request_table(R2, M2)
        is_main = lambda t: (t.gap_mode == "strict") & (t.route == "R_continuation") & (t.q == 0.9)  # noqa: E731
        mrq, mm, ma, mu = rq[is_main(rq)], M2[is_main(M2)], A2[is_main(A2)], U2[is_main(U2)]
        main_t = metrics(mrq, mm, ma, mu, ["policy", "stratum"])
        order = {p: i for i, p in enumerate(["Random", "Nearest", "HighestBattery", "CurrentPower_ConstantSpeed", "MovingAverage", "Power_CS", "Independent_EM",
                                              "Independent_TCNs", "CEM_Net", "ACEM_Net", "Residual_TCN", "Conservative_Envelope", "Reliability_Selected",
                                              "PowerCS_Upper90", "RiskAware_MA", "RiskAware_ACEM", "RiskAware_Selected", "RiskAware_Selected_validated_only",
                                              "RiskAware_Selected_abstain"])}
        main_t = main_t.sort_values(["stratum", "policy"], key=lambda s: s.map(order) if s.name == "policy" else s.map(STRATA.index)).reset_index(drop=True)
        main_t.to_csv(OUT / "metrics_main.csv", index=False)
        den = ["policy", "stratum", "total_requests", "available_at_first", "assigned", "rejected", "deferred_requests", "expired_after_defer", "abstained",
               "insufficient_telemetry", "extrapolation_required", "no_available_uav", "truth_evaluable", "censored_recording_end", "censored_telemetry_gap",
               "completed_within_reserve_requests", "reserve_violations"]
        main_t[den].to_csv(OUT / "denominators.csv", index=False)
        metrics(mrq, mm, ma, mu, ["policy", "stratum", "fleet_size"]).to_csv(OUT / "metrics_by_fleet.csv", index=False)
        metrics(mrq, mm, ma, mu, ["policy", "stratum", "beta"]).to_csv(OUT / "metrics_by_beta.csv", index=False)
        metrics(mrq, mm, ma.iloc[:0], mu.iloc[:0], ["policy", "stratum", "route_class"]).drop(columns=["recharge_advisories", "early_advisories", "early_advisory_checked"]).to_csv(
            OUT / "metrics_by_route_class.csv", index=False)
        P = pools()
        pool_by = {s: P[CFG_stratum_dataset(s)] for s in STRATA}
        diffs = bootstrap_differences(mm, list(order), ["MovingAverage", "Power_CS"], pool_by)
        diffs.to_csv(OUT / "violation_differences.csv", index=False)
        adv = advancement(main_t, diffs)
        adv.update(created_utc=utc_now(), protocol_sha256=sha256(CFG_PATH), bootstrap=dict(replicates=B, seed=SEED, cluster="flight of the fleet dataset's test pool"))
        write_json(OUT / "advancement.json", adv)
        cv = curves(rq, M2, A2, U2)
        cv.to_csv(OUT / "risk_coverage_curves.csv", index=False)
        plot_curves(cv, main_t)
        sens = rq[(rq.q == 0.9) & ((rq.gap_mode == "locf5") | (rq.route == "R_declared_nominal"))]
        sm = M2[(M2.q == 0.9) & ((M2.gap_mode == "locf5") | (M2.route == "R_declared_nominal"))]
        sa = A2[(A2.q == 0.9) & ((A2.gap_mode == "locf5") | (A2.route == "R_declared_nominal"))]
        su = U2[(U2.q == 0.9) & ((U2.gap_mode == "locf5") | (U2.route == "R_declared_nominal"))]
        metrics(sens, sm, sa, su, ["gap_mode", "route", "policy", "stratum"]).to_csv(OUT / "sensitivity_metrics.csv", index=False)
        t83, d83 = exp83(R2, M2, A2, U2, e3["requests"], e3["missions"], e3["advisories"], e3["runs"], adv["application_default"])
        t83.to_csv(OUT83 / "exp83_metrics.csv", index=False)
        d83.update(created_utc=utc_now(), protocol_sha256=sha256(C83_PATH))
        write_json(OUT83 / "exp83_decision.json", d83)
        scenario_validity(mrq, mm).to_csv(OUT / "scenario_validity.csv", index=False)
        write_json(OUT / "analysis_record.json", dict(created_utc=utc_now(), raw_records={s: json.loads((OUT / f"raw_{s}/record.json").read_text(encoding="utf-8")).get("git")
                                                                                      for s in ("exp82", "exp83")},
                                                       environment=environment(), git=git_state()))
        log.close("completed", rel(OUT), note=f"default={adv['application_default']}; " + "; ".join(f"{c}={v['decision']}" for c, v in adv["candidates"].items())
                  + f"; reassignment_enabled={d83['automatic_reassignment_enabled']}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


def CFG_stratum_dataset(s):  # noqa: N802
    from energycast_smartcity.protocol import design
    return design()["strata"][s]["fleet_dataset"]


if __name__ == "__main__":
    main()
