# Model and experiment index

Online Resource 1, Section S9.4 (tables of model names and experiments) and Online Resource 4, Section S10 map the names used
in the article to the repository identifiers. The two mapping files are in `docs/final_phase/` (MANUSCRIPT_MODEL_MAPPING.csv,
MANUSCRIPT_EXPERIMENT_MAPPING.csv).

Experiment folders in this package (`results/`), with the study of the article where the mapping names one:

| Folder | Study (from MANUSCRIPT_EXPERIMENT_MAPPING.csv) |
|---|---|
| EXP51_motion_audit | Data quality and motion feasibility |
| EXP52_speed_forecasting | Multi-horizon forecasting |
| EXP53_joint_energy_motion | Shared, adaptive and residual architectures |
| EXP54_multi_task_ablation | Ablations, history length and flight regimes |
| EXP55_trajectory_range | Conditional range |
| EXP56_joint_uncertainty | Uncertainty |
| EXP57_generalization | Generalization and adaptation |
| EXP58_mission_decisions | Smart City mission decisions |
| EXP59_cpu_application | Computation and prototype |
| EXP60_synthesis | supporting (no study block) |
| EXP61_adaptive_energy_motion | Shared, adaptive and residual architectures |
| EXP62_regime_aware_forecasting | Generalization and adaptation |
| EXP63_adaptive_range | Conditional range |
| EXP64_joint_uncertainty | Uncertainty |
| EXP65_independent_validation | Independent external validation |
| EXP66_robust_mission_decisions | Smart City mission decisions |
| EXP67_runtime_application | Computation and prototype |
| EXP68_final_synthesis | supporting (no study block) |
| EXP69_final_preflight_audit | supporting (no study block) |
| EXP70_residual_forecasting | Shared, adaptive and residual architectures |
| EXP71_temporal_context | Ablations, history length and flight regimes |
| EXP72_multi_domain | Generalization and adaptation |
| EXP73_online_adaptation | Generalization and adaptation |
| EXP74_local_budget_range | Conditional range |
| EXP75_mission_audit | Smart City mission decisions |
| EXP76_runtime_and_synthesis | Computation and prototype |
| EXP77_mission_simulator_correction | see the mapping files |
| EXP78_mission_scenario_validity | see the mapping files |
| EXP79_reliability_aware_selection | see the mapping files |
| EXP80_local_budget_mission_integration | see the mapping files |
| EXP81_risk_aware_mission_allocation | see the mapping files |
| EXP82_mission_completion_risk | see the mapping files |
| EXP83_charging_and_reassignment | see the mapping files |
| EXP84_end_to_end_performance | see the mapping files |
| EXP85_smart_city_application_validation | see the mapping files |
| EXP87_refocus_fold_matrix | see the mapping files |
| EXP92_premium_ui_performance | see the mapping files |
| EXP93_premium_ui_validation | see the mapping files |
| EXP95_polish_fold_ma_retabulation | see the mapping files |

`results/final_phase/` holds the all-horizon result tables of the final stage (its decision register is summarised by
`results/R1_register/scientific_decisions.json`, from which Online Resource 1, Table S12, is read);
EXP87 and EXP95 are re-tabulations of stored fold results (no model refitted); EXP92 and EXP93 are the timing and validation
of the redesigned interface (Online Resource 4, S11).

Folders `R1_accuracy_exhibits`, `R1_article_figures`, `R1_author_pack_final`, `R1_baselines`, `R1_dataset_facts`, `R1_dirty_files_audit`, `R1_distance_decomposition`, `R1_duplicate_followup`, `R1_exp77_audit_columns`, `R1_exp77_rerun`, `R1_exp77_rerun_failed_attempt1`, `R1_exp77_rerun_failed_attempt2`, `R1_fig1_illustrated`, `R1_flight_duplicates`, `R1_headline_family`, `R1_karima_check`, `R1_phase4_facts`, `R1_reference_records`, `R1_reference_records_g1b`, `R1_register`, `R1_relabelled_figures`, `R1_revised_figures`, `R1_threshold_oracle` hold the analyses run after the main analyses (Section 5 of
the article). They were computed from stored files without refitting any model, except `R1_baselines`, whose two
baselines (PatchTST and a simple kinematic regression) were fitted under the protocol `configs/r1/R1_baselines.json`,
approved by the authors before either was fitted. `../analysis_v4/` holds the motivating diagnostic of the article's
introduction (Online Resource 1, Section S1) and the two tables its script reads.
