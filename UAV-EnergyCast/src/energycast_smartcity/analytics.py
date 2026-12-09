"""Stored research results for the Research Analytics, System Performance and Methodology pages (directive 11.8-11.9).

Only files written by earlier experiment scripts are read; nothing is recomputed or adjusted here. Every block carries
its provenance and evidence class:
  historical            results of the completed forecasting studies (final-phase registry, EXP64, EXP74)
  exploratory_new       new simulation evaluations of this phase (EXP82, EXP83), trace-driven and synthetic
  independent           the independent external cohort (EXP65, KIOS 2024), evaluated once with frozen models
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from energycast_smartcity.common import CONFIGS, EXPERIMENTS, GROUP_NAMES, PROJECT, RESULTS, sha256

FP = RESULTS / "final_phase"
MAIN_POWER = ["Persistence", "Source-selected MA", "Power-CS ensemble", "Power-TCN", "CEM-Net (CEM-Integrated)", "ACEM-Net",
              "Residual TCN (selected MA anchor, local scale)"]
MAIN_SPEED = ["Persistence", "Source-selected MA", "Source-Selected Speed Model", "Speed-TCN", "CEM-Net (CEM-Integrated)", "ACEM-Net",
              "Residual TCN (selected MA anchor, local scale)"]


def _records(df, nd=5):
    return json.loads(df.round(nd).to_json(orient="records"))


def _json(p):
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except ValueError:
        return None


@lru_cache(maxsize=1)
def load():
    out = {}
    # multi-horizon forecasting (historical)
    p = FP / "all_horizon_results.csv"
    if p.exists():
        a = pd.read_csv(p)
        a = a[a.split.isin(["source_test", "target_test"])]
        a = a[((a.target == "power_w") & a.model.isin(MAIN_POWER)) | ((a.target == "hspeed_mps") & a.model.isin(MAIN_SPEED))]
        a = a[["direction", "split", "target", "model", "horizon_s", "flights", "origins", "end_mae", "end_rmse", "cum_mae", "cum_rmse",
               "cum_mae_ci95_low", "cum_mae_ci95_high"]]
        out["horizons"] = dict(evidence="historical", source="results/final_phase/all_horizon_results.csv (macro-flight; power and speed at the "
                               "horizon endpoint; energy and distance cumulative)",
                               cohorts=dict(source_test="held-out source-domain test flights (primary cohort)",
                                            target_test="cross-dataset target flights (exposed in earlier stages; transfer, not untouched)"),
                               rows=_records(a))
    # local energy-budget distance (historical, EXP74)
    p = RESULTS / "EXP74_local_budget_range/local_budget_metrics.csv"
    if p.exists():
        b = pd.read_csv(p)
        b = b[b.split.isin(["source_test", "target_test"]) & (b.subset == "all_origins")
              & b.method.isin(["Constant", "MA", "Power_CS", "Independent_TCNs", "D_plus_L", "ACEM_Net", "RES_local"])]
        out["local_budget"] = dict(evidence="historical", source="results/EXP74_local_budget_range/local_budget_metrics.csv (threshold-distance error, m)",
                                   rows=_records(b[["direction", "split", "budget", "budget_wh", "method", "flights", "origins", "mae", "rmse", "bias",
                                                    "over_probability", "mean_optimistic_error", "detection_accuracy"]]))
    # interval coverage and width (historical, EXP64)
    p = RESULTS / "EXP64_joint_uncertainty/fixed_horizon_interval_metrics_tests.csv"
    if p.exists():
        c = pd.read_csv(p)
        c = c[c.method.isin(["marginal_conformal", "simultaneous_band"]) & c.target.isin(["energy_wh", "distance_m", "endpoint_power_w", "endpoint_speed_mps"])]
        out["intervals"] = dict(evidence="historical", source="results/EXP64_joint_uncertainty/fixed_horizon_interval_metrics_tests.csv",
                                rows=_records(c[["direction", "split", "method", "level", "target", "horizon_s", "flights", "coverage_macro",
                                                 "coverage_ci95_low", "coverage_ci95_high", "width_mean"]]))
    # independent cohort (EXP65)
    p = RESULTS / "EXP65_independent_validation/kios2024_horizon_metrics.csv"
    if p.exists():
        k = pd.read_csv(p)
        out["independent"] = dict(evidence="independent", source="results/EXP65_independent_validation/kios2024_horizon_metrics.csv "
                                  "(KIOS 2024 cohort, 11 flights, frozen models, evaluated once)", rows=_records(k))
    # mission decisions (new exploratory, EXP82/EXP83)
    e82 = RESULTS / EXPERIMENTS["EXP82"]
    if (e82 / "metrics_main.csv").exists():
        m = pd.read_csv(e82 / "metrics_main.csv")
        keep = ["policy", "stratum", "total_requests", "available_at_first", "assigned", "truth_evaluable", "reserve_violations", "completion_rate",
                "assignment_rate", "violation_rate", "violations_per_request", "false_rejection_rate", "false_rejections", "false_rejection_checked",
                "censored_recording_end", "censored_telemetry_gap", "response_s_median", "margin_at_completion_wh_median", "unauthorised_assignments"]
        out["missions"] = dict(evidence="exploratory_new", source="results/EXP82_mission_completion_risk/metrics_main.csv (EXP78 protocol, corrected "
                               "simulator, strict gaps; trace-driven synthetic simulation on exposed test recordings)",
                               rows=_records(m[[c for c in keep if c in m]]),
                               advancement=_json(e82 / "advancement.json"),
                               differences=_records(pd.read_csv(e82 / "violation_differences.csv")) if (e82 / "violation_differences.csv").exists() else [],
                               curves=_records(pd.read_csv(e82 / "risk_coverage_curves.csv")) if (e82 / "risk_coverage_curves.csv").exists() else [])
    # leave-one-UAV-out and leave-one-scenario-out folds at 60 s (historical; EXP87 re-tabulation of the EXP57/EXP62 fold studies,
    # added in the polish phase for the redesigned Research Analytics page; read only, nothing refitted or rescored)
    e87 = RESULTS / "EXP87_refocus_fold_matrix"
    if (e87 / "fold_comparisons_60s.csv").exists():
        f = pd.read_csv(e87 / "fold_comparisons_60s.csv")
        f = f[f.subset == "all"]
        ver = _json(e87 / "verification.json") or {}
        counts = pd.read_csv(e87 / "fold_counts.csv") if (e87 / "fold_counts.csv").exists() else pd.DataFrame()
        out["folds"] = dict(evidence="historical",
                            source="results/EXP87_refocus_fold_matrix/fold_comparisons_60s.csv (paired flight bootstrap, 95% CI; "
                                   "re-tabulated from results/EXP57_generalization and results/EXP62 fold files)",
                            direction="candidate minus reference; negative favours the candidate",
                            exposure=ver.get("exposure"), selection_limitation=ver.get("selection_limitation"), rules=ver.get("rules"),
                            rows=_records(f[["study", "protocol", "held_out", "fold", "candidate_name", "reference_name", "target", "metric",
                                             "model_mean", "reference_mean", "n_flights", "difference", "ci95_low", "ci95_high", "ratio"]]),
                            counts=_records(counts[["fold", "protocol", "held_out", "held_out_definition", "train_flights", "test_flights",
                                                    "test_origins"]]) if len(counts) else [])
    e83 = RESULTS / EXPERIMENTS["EXP83"]
    if (e83 / "exp83_metrics.csv").exists():
        t = pd.read_csv(e83 / "exp83_metrics.csv")
        keep = ["policy", "stratum", "variant", "completion_rate", "violation_rate", "truth_evaluable", "aborts", "successful_reassignments",
                "unnecessary_aborts", "charge_sessions", "charge_queue_events", "reserve_breaches_idle", "reserve_breaches_returning", "idle_exhaustions",
                "recharge_advisories", "early_advisories"]
        out["charging"] = dict(evidence="exploratory_new", source="results/EXP83_charging_and_reassignment/exp83_metrics.csv",
                               rows=_records(t[[c for c in keep if c in t]]), decision=_json(e83 / "exp83_decision.json"))
    return out


def stored_performance():
    out = {}
    e84 = RESULTS / EXPERIMENTS["EXP84"]
    for name in ("api_summary.csv", "paced_summary.csv", "browser_summary.csv"):
        p = e84 / name
        if p.exists():
            out[name.replace(".csv", "")] = _records(pd.read_csv(p), 3)
    if not out:
        out["status"] = "NOT_YET_MEASURED (EXP84 files absent)"
    p = RESULTS / "EXP67_runtime_application/benchmarks/C_api_summary.csv"
    if p.exists():
        out["previous_application_EXP67"] = _records(pd.read_csv(p), 3)
    return out


def provenance(svc=None):
    reg = []
    for k, v in EXPERIMENTS.items():
        d = RESULTS / v
        reg.append(dict(id=k, name=GROUP_NAMES[k], folder=f"results/{v}", exists=d.exists()))
    cfgs = {p.name: sha256(p) for p in sorted(CONFIGS.glob("*.json"))}
    adv = _json(RESULTS / EXPERIMENTS["EXP82"] / "advancement.json") or {}
    d83 = _json(RESULTS / EXPERIMENTS["EXP83"] / "exp83_decision.json") or {}
    return dict(version=__import__("energycast_smartcity.app_service", fromlist=["VERSION"]).VERSION,
                git=getattr(svc, "git", None), experiments=reg, configs=cfgs,
                decisions=dict(application_default=adv.get("application_default"),
                               candidates={c: v.get("decision") for c, v in (adv.get("candidates") or {}).items()},
                               automatic_reassignment=d83.get("automatic_reassignment_enabled")),
                kappa_lock=f"results/{EXPERIMENTS['EXP81']}/kappa_lock.json",
                forecast_store="checkpoints/smart_city/forecast_store (git-ignored arrays; manifest results/EXP77_mission_simulator_correction/forecast_store_manifest.csv)",
                project=str(PROJECT.name))
