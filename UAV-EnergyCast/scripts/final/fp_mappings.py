"""Write the reversible manuscript mappings of directive section 15.

Outputs
  docs/final_phase/MANUSCRIPT_MODEL_MAPPING.csv       internal model / method / policy label -> manuscript name, with evidence file
  docs/final_phase/MANUSCRIPT_EXPERIMENT_MAPPING.csv  experiment ID -> Study block, research question, manuscript section, decision file
  reproducibility/manuscript_evidence_mapping.json    every filled manuscript value and asserted claim -> source file and selector
                                                      (read from Paper_JINT_final/number_sources.csv and claim_checks.csv after a build)
The names follow docs/final_phase/MANUSCRIPT_TERMINOLOGY_REGISTRY.md. Each evidence path is checked to exist; decisions are read from
the gate files, never typed. Usage: python scripts/final/fp_mappings.py
"""
from __future__ import annotations

import json
from pathlib import Path

import _fppath  # noqa: F401
import pandas as pd

from energycast_final.common import JOURNAL, PROJECT, RESULTS, sha256, utc_now, write_json

DOCS = PROJECT / "docs" / "final_phase"
PAPER = JOURNAL / "Paper_JINT_final"

MODELS = [  # (internal label, manuscript name, kind, evidence path relative to UAV-EnergyCast)
    ("V4 pipeline: EXP19_frozen power + observed v(t)", "Power-CS (power forecasting with constant speed)", "range method", "results/EXP55_trajectory_range/gate_E.json"),
    ("EXP19_frozen", "frozen power ensemble of the earlier stage (inside Power-CS)", "power model", "results/EXP55_trajectory_range/gate_E.json"),
    ("EXP24_StandardTCN", "Earlier-stage TCN (3 channels)", "power model", "results/EXP65_independent_validation/kios2024_horizon_metrics.csv"),
    ("Persistence / Observed", "Persistence / constant observed speed", "baseline", "results/EXP52_speed_forecasting/gate_B.json"),
    ("SelectedMA_power / SelectedMA_speed", "Source-selected moving average (MA)", "baseline", "configs/final/EXP70_residual_forecasting.json"),
    ("D_power_only (D)", "Power-TCN", "neural forecaster", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("E_speed_only (E)", "Speed-TCN", "neural forecaster", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("D + E (policy Independent)", "Independent TCNs", "forecaster pair", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("L (LSTM_D_ensemble / StandardTCN_D_ensemble)", "Source-selected speed model (LSTM trained on AMOVFLY, TCN trained on M100D)", "neural forecaster",
     "results/EXP52_speed_forecasting/gate_B.json"),
    ("V5_method (D + L)", "Independent energy-motion method", "range method", "results/EXP55_trajectory_range/gate_E.json"),
    ("F_joint_pointwise (F)", "CEM-Pointwise", "shared model", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("G_joint_integrated (G)", "CEM-Integrated", "shared model", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("J (= G in both directions)", "CEM-Net", "shared model", "results/EXP53_joint_energy_motion/gates_C_D.json"),
    ("H_power_member + H_speed_member (H)", "Parameter-Matched Independent Models", "control", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("G_no_energy_loss / G_no_distance_loss", "CEM-NoEnergyLoss / CEM-NoDistanceLoss (lambda_v also reset to 1)", "ablation", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("G_capacity_matched", "Capacity-Matched CEM", "ablation", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("D_without_motion_input / E_without_power_input", "Power-TCN-NoMotion / Speed-TCN-NoPower", "ablation", "results/EXP53_joint_energy_motion/fits_all.csv"),
    ("ACEM_G", "ACEM-Net", "adaptive model", "results/EXP61_adaptive_energy_motion/gates_B_C_D.json"),
    ("ACEM_noR", "ACEM-NoRegime", "control", "results/EXP61_adaptive_energy_motion/gates_B_C_D.json"),
    ("Fixed_fusion / Partial_sharing", "Fixed-Fusion / Partial-Sharing", "control", "results/EXP61_adaptive_energy_motion/gates_B_C_D.json"),
    ("R1_regime_conditioned / R2_regime_balanced", "Regime-Conditioned TCN / Regime-Balanced TCN", "regime model", "results/EXP61_adaptive_energy_motion/gates_B_C_D.json"),
    ("V6_range_method (A1_global)", "ACEM-Net range method", "range method", "results/EXP63_adaptive_range/gate_F.json"),
    ("A3_fixed_mixture / A4_regime_rule", "fixed mixture / per-regime rule (adaptive range policies, not advanced)", "range policy", "results/EXP63_adaptive_range/gate_F.json"),
    ("EXP70 RES_local", "Residual TCN", "residual forecaster", "configs/final/EXP70_residual_forecasting.json"),
    ("EXP70 RES_fixed", "Residual TCN, fixed scale", "residual variant", "configs/final/EXP70_residual_forecasting.json"),
    ("EXP70 DIRECT_global", "Direct TCN", "residual control", "configs/final/EXP70_residual_forecasting.json"),
    ("EXP70 RES_local_pointwise", "Residual TCN, pointwise loss", "residual ablation", "configs/final/EXP70_residual_forecasting.json"),
    ("EXP70 RIDGE", "Ridge residual", "residual control", "configs/final/EXP70_residual_forecasting.json"),
    ("EXP71 T10/T30/T60/T90", "Residual TCN with 10/30/60/90-s history", "history-length variant", "configs/final/EXP71_temporal_context.json"),
    ("EXP72 POOL_RES_local / POOL_RES_local_balanced / POOL_DIRECT_global", "Pooled Residual TCN / Pooled Residual TCN, domain-balanced / Pooled Direct TCN",
     "pooled model", "configs/final/EXP72_multi_domain.json"),
    ("EXP73 online correction", "Online bias correction", "online adaptation", "configs/final/EXP73_online_adaptation.json"),
    ("Task A / B / C / D", "Fixed-horizon energy and distance / Truncated energy-threshold time / Truncated energy-threshold distance / Extrapolated range",
     "task", "results/EXP55_trajectory_range/gate_E.json"),
    ("EXP74 local budget", "Local energy-budget distance", "task", "configs/final/EXP74_local_budget_range.json"),
    ("M1 / M2", "Energy-to-range interval (constant speed / forecast speed)", "interval", "results/EXP64_joint_uncertainty/gate_G.json"),
    ("M3 / M4", "Direct absolute / scaled conformal interval", "interval", "results/EXP64_joint_uncertainty/gate_G.json"),
    ("M5 / M6", "Joint residual scenarios / Conformalized joint scenarios", "interval", "results/EXP64_joint_uncertainty/gate_G.json"),
    ("L1 / L2", "Direct one-sided lower bound / Conformalized scenario lower bound", "interval", "results/EXP64_joint_uncertainty/gate_G.json"),
    ("CurrentPower_ConstantSpeed", "current power with constant speed", "mission policy", "results/EXP75_mission_audit/violation_estimators.csv"),
    ("V4_frozen", "Power-CS policy", "mission policy", "results/EXP75_mission_audit/violation_estimators.csv"),
    ("MovingAverage", "moving-average policy", "mission policy", "results/EXP75_mission_audit/violation_estimators.csv"),
    ("Independent", "Independent TCNs policy", "mission policy", "results/EXP75_mission_audit/violation_estimators.csv"),
    ("V5_method", "Independent energy-motion policy", "mission policy", "results/EXP75_mission_audit/violation_estimators.csv"),
    ("Joint_CEM_Net", "CEM-Net policy", "mission policy", "results/EXP75_mission_audit/violation_estimators.csv"),
    ("V6_adaptive / V6_forecasting", "ACEM-Net policy (identical decisions)", "mission policy", "results/EXP75_mission_audit/paired_difference_reconciliation.json"),
    ("Random / Nearest / HighestBattery", "energy-blind context baselines", "mission policy", "results/EXP75_mission_audit/violation_estimators.csv"),
]

EXPERIMENTS = [  # (experiment, study, RQ, manuscript section, decision file, decision key)
    ("EXP33", 1, "RQ1", "Datasets and problem formulation", None, None),
    ("EXP51", 1, "RQ1", "Datasets and problem formulation", "EXP51_motion_audit/gate_A.json", "decision"),
    ("EXP24", 2, "RQ1", "Multi-horizon forecasting results", None, None),
    ("EXP52", 2, "RQ1", "Speed and path length", "EXP52_speed_forecasting/gate_B.json", "overall"),
    ("EXP53", 3, "RQ2", "Shared, adaptive and residual architectures", "EXP53_joint_energy_motion/gates_C_D.json", "gate_C_overall"),
    ("EXP54", 4, "RQ2", "Ablations, history length and flight regimes", None, None),
    ("EXP55", 6, "RQ4", "Threshold distance and extrapolated range", "EXP55_trajectory_range/gate_E.json", "overall"),
    ("EXP56", 7, "RQ4", "Uncertainty", "EXP56_joint_uncertainty/gate_F.json", "decision"),
    ("EXP57", 5, "RQ3", "Held-out UAVs, scenarios and datasets; Independent datasets", "EXP57_generalization/gate_G.json", "decision"),
    ("EXP58", 9, "RQ5", "Simulated mission decisions", "EXP58_mission_decisions/gate_H.json", "decision"),
    ("EXP59", 10, "RQ5", "Computation and prototype", "EXP59_cpu_application/gate_I.json", "decision"),
    ("EXP60", None, "-", "Related work (literature audit of the first stage)", "EXP60_synthesis/gate_J.json", "decision"),
    ("EXP61", 3, "RQ2", "Shared, adaptive and residual architectures", "EXP61_adaptive_energy_motion/gates_B_C_D.json", "V6_B"),
    ("EXP62", 5, "RQ3", "Held-out UAVs, scenarios and datasets", "EXP62_regime_aware_forecasting/gate_E.json", "V6_E"),
    ("EXP63", 6, "RQ4", "Threshold distance and extrapolated range", "EXP63_adaptive_range/gate_F.json", "V6_F"),
    ("EXP64", 7, "RQ4", "Uncertainty", "EXP64_joint_uncertainty/gate_G.json", "V6_G"),
    ("EXP65", 8, "RQ3", "Independent datasets", "EXP65_independent_validation/independent_results.json", "V6_H"),
    ("EXP66", 9, "RQ5", "Simulated mission decisions", "EXP66_robust_mission_decisions/gate_I.json", "decision"),
    ("EXP67", 10, "RQ5", "Computation and prototype", "EXP67_runtime_application/gate_JK.json", "V6_J"),
    ("EXP68", None, "-", "Discussion (second-stage synthesis)", "EXP68_final_synthesis/gate_L.json", "V6_L"),
    ("EXP69", None, "-", "Correction register (Online Resource 1)", None, None),
    ("EXP70", 3, "RQ2", "Shared, adaptive and residual architectures (residual anchoring)", "EXP70_residual_forecasting/gate_R.json", "decision"),
    ("EXP71", 4, "RQ2", "Ablations, history length and flight regimes", "EXP71_temporal_context/gate_T.json", "decision"),
    ("EXP72", 5, "RQ3", "Pooled training on both datasets", "EXP72_multi_domain/gate_M.json", "decision"),
    ("EXP73", 5, "RQ3", "Prequential online correction", "EXP73_online_adaptation/gate_O.json", "decision"),
    ("EXP74", 6, "RQ4", "Local energy-budget distance; Uncertainty", "EXP74_local_budget_range/gate_C.json", "decision"),
    ("EXP75", 9, "RQ5", "Simulated mission decisions (denominator audit)", None, None),
    ("EXP76", 10, "RQ5", "Computation and prototype (final latency)", None, None),
    ("final all-horizon matrix", 2, "RQ1", "Power and energy; Speed and path length (tables)", None, None),
]
STUDY_TITLES = {1: "Data quality and motion feasibility", 2: "Multi-horizon forecasting", 3: "Shared, adaptive and residual architectures",
                4: "Ablations, history length and flight regimes", 5: "Generalization and adaptation", 6: "Conditional range", 7: "Uncertainty",
                8: "Independent external validation", 9: "Smart City mission decisions", 10: "Computation and prototype"}


def main():
    rows = []
    for internal, name, kind, ev in MODELS:
        p = PROJECT / ev
        assert p.exists(), ev
        rows.append(dict(internal_label=internal, manuscript_name=name, kind=kind, evidence=ev))
    pd.DataFrame(rows).to_csv(DOCS / "MANUSCRIPT_MODEL_MAPPING.csv", index=False)
    rows = []
    for exp, study, rq, section, path, key in EXPERIMENTS:
        dec, src = "descriptive", ""
        if path:
            p = RESULTS / path
            if p.exists():
                dec, src = json.loads(p.read_text(encoding="utf-8"))[key], f"results/{path}"
            else:
                dec, src = "PENDING (decision file not written)", f"results/{path}"
        rows.append(dict(experiment=exp, study=study if study else "", study_title=STUDY_TITLES.get(study, "supporting (no study block)"), rq=rq,
                         manuscript_section=section, decision=dec, decision_file=src, decision_key=key or ""))
    pd.DataFrame(rows).to_csv(DOCS / "MANUSCRIPT_EXPERIMENT_MAPPING.csv", index=False)
    ns, cc = PAPER / "number_sources.csv", PAPER / "claim_checks.csv"
    ev = dict(created_utc=utc_now(), manuscript=str((PAPER / "uav_energycast_jint_final.tex").relative_to(JOURNAL).as_posix()),
              registry="UAV-EnergyCast/docs/final_phase/MANUSCRIPT_TERMINOLOGY_REGISTRY.md",
              model_mapping="UAV-EnergyCast/docs/final_phase/MANUSCRIPT_MODEL_MAPPING.csv",
              experiment_mapping="UAV-EnergyCast/docs/final_phase/MANUSCRIPT_EXPERIMENT_MAPPING.csv")
    if ns.exists() and cc.exists():
        n, c = pd.read_csv(ns), pd.read_csv(cc)
        ev.update(number_sources_sha256=sha256(ns), claim_checks_sha256=sha256(cc),
                  values=[dict(key=r.key, source_file=r.source_file, selector=r.selector) for r in n.itertuples()],
                  claims=[dict(claim_id=r.claim_id, holds=bool(r.holds), statement=r.statement, evidence=r.evidence) for r in c.itertuples()])
    else:
        ev.update(values=[], claims=[], note="manuscript not built yet")
    out = PROJECT / "reproducibility" / "manuscript_evidence_mapping.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, ev)
    print(len(MODELS), "model rows,", len(EXPERIMENTS), "experiment rows,", len(ev["values"]), "values,", len(ev["claims"]), "claims")


if __name__ == "__main__":
    main()
