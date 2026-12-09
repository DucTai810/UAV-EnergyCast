# What is not included

Not distributed: raw or processed telemetry of any dataset, derived arrays, model checkpoints, run logs, per-run raw records,
per-event, per-episode, per-window and per-origin records, screenshots, submission drafts and internal progress notes.
Their SHA-256 values are recorded in the result files and run logs of the repository. Result tables that no Online
Resource cites (per-call, per-tick, per-seed, profiling and intermediate tables) and superseded trial runs are left out
to keep the package to what the resources use; they are kept in the authors' repository. Files outside
these rules are included because a resource cites them or the reproduction check reads them:

- `UAV-EnergyCast/results/EXP57_generalization/fold_flight_metrics.csv.gz`: per-flight fold errors of every model (no telemetry); input of the reproduction check
- `UAV-EnergyCast/results/EXP57_generalization/fold_paired_flight_bootstrap.csv`: stored fold comparisons that the reproduction check compares with
- `UAV-EnergyCast/results/EXP92_premium_ui_performance/premium/superseded_runs.jsonl`: timing rows of the two set-aside runs cited in Online Resource 4, S11

Every other file tracked in the repository folders `UAV-EnergyCast/` and `analysis_v4/` is left out (2220 files; 654 are included). The files left out, by reason:

| Reason | Files |
|---|---|
| result table not cited by Online Resources 1, 2 and 4 (per-call, per-tick, per-seed, profiling or intermediate) | 595 |
| register or note of the project not cited by the article or an Online Resource | 230 |
| not cited by the resources (outside the packaged experiments) | 181 |
| per-run raw record | 172 |
| figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) | 162 |
| script whose output no Online Resource reports (earlier stages, figures, inventories, packaging) | 149 |
| run log | 142 |
| screenshot or capture | 80 |
| literature notes and copies of source texts of the project (third-party text is not redistributed) | 76 |
| analysis of the conference stage that the article does not report (only the motivating diagnostic is included) | 69 |
| per-event, per-episode, per-window or per-origin record | 68 |
| code of the earlier interface of the prototype and of earlier demonstrators, not cited by an Online Resource | 66 |
| preflight, release, status or report-writing script, not cited by the article or an Online Resource and not read by the reproduction check | 31 |
| protocol of a study of an earlier stage that the article does not report (not cited by an Online Resource) | 31 |
| working notes of the analyses after the main analyses (not cited by an Online Resource) | 31 |
| environment, manifest or checksum record of an earlier stage or release, not cited by an Online Resource | 31 |
| test of code of an earlier stage that is not included | 30 |
| superseded run or trial | 27 |
| script of the work after the main analyses that writes no file the article or an Online Resource reports (checks, inventories and notes) | 23 |
| instructions, notes and settings of the project at the top of the repository | 8 |
| submission draft or internal note | 7 |
| trial report superseded by CLEAN_ENVIRONMENT_REPRODUCTION_REPORT.md | 2 |
| run record not cited by the article, an Online Resource or a claim (Online Resource 4 reads the api, browser and paced summaries of the same run); its git status list names internal notes of the project | 2 |
| not source code (binary or build output) | 2 |
| draft superseded by 06_literature_and_novelty_audit.md | 1 |
| final-stage decision register, which also lists internal checks of the manuscript's preparation; Table S12 of Online Resource 1 is read from its derived file `results/R1_register/scientific_decisions.json`, which is included | 1 |
| script that writes only the internal status registry of the final stage (`results/final_phase/final_gate_registry.json` and `results/final_phase/status.json`), which is not distributed | 1 |
| the repository's readme, replaced here by the readme of this archive | 1 |
| task list of the project | 1 |

Left out by name (the article and the Online Resources read other files):

| File | Reason | SHA-256 in the repository |
|---|---|---|
| `UAV-EnergyCast/results/EXP92_premium_ui_performance/classic/summary.json` | run record not cited by the article, an Online Resource or a claim (Online Resource 4 reads the api, browser and paced summaries of the same run); its git status list names internal notes of the project | `4f1521243a03ff117bec76c0a242b4ef763ab1c819a0156a08d32e80ad712527` |
| `UAV-EnergyCast/results/EXP92_premium_ui_performance/premium/summary.json` | run record not cited by the article, an Online Resource or a claim (Online Resource 4 reads the api, browser and paced summaries of the same run); its git status list names internal notes of the project | `9fee133097083d7731530a151c32fba9b64b8fc0bc938ad3bae1545c3ca78777` |
| `UAV-EnergyCast/results/final_phase/final_gate_registry.json` | final-stage decision register, which also lists internal checks of the manuscript's preparation; Table S12 of Online Resource 1 is read from its derived file `results/R1_register/scientific_decisions.json`, which is included | `6c693e416a946522e2e95f0f5972eece16538f54798212f326ac47ef9fd50a37` |
| `UAV-EnergyCast/scripts/final/fp_status.py` | script that writes only the internal status registry of the final stage (`results/final_phase/final_gate_registry.json` and `results/final_phase/status.json`), which is not distributed | `208bfd6dd738415cd31214df2b60b9007b866ded4ef27c45f1098129f8166ead` |

Packaged with one field removed: the git status list (`git.dirty_files`, the uncommitted files of the working copy
when the run was recorded) of these run records names internal notes of the project and is left out; no number of the
article or of an Online Resource is read from it. Every other field is unchanged.

| File | Field removed | Entries | SHA-256 in the repository | SHA-256 as packaged |
|---|---|---|---|---|
| `UAV-EnergyCast/results/EXP84_end_to_end_performance/summary.json` | `git.dirty_files` | 31 | `cbc62000db2e52fe9142cceeaad378c90892b8113453c6228bb1ffc3432e5544` | `df55944cbd765072937ead34947caef6f7b1b00577143c479898f77c5a9ef1e0` |

Packaged with the folder of the authors' notes replaced by the placeholder `<AUTHORS_NOTES>`, in the same way as
local paths: the script also writes a note for the authors there, which is not part of this archive. Nothing else
differs from the repository's file.

| File | Places replaced | SHA-256 in the repository | SHA-256 as packaged |
|---|---|---|---|
| `UAV-EnergyCast/scripts/r1/r1_27_author_fact_sheet.py` | 2 | `345a1592729a3838d7930ed074a0d640a6f2828b02c0c82fb838acaca032753c` | `369bf16b1c1991cf04065abe2276ae8a62804f6b291f527a94bb53ba5b22e37e` |

Files named by Online Resources 1, 2 and 4 that this archive does not hold:

| File | Reason |
|---|---|
| `Paper_JINT_refocused/references.bib` | bibliography file of the article's LaTeX source, not part of the repository folders packaged here; the DOI is printed in the article's list of references and is in `UAV-EnergyCast/results/R1_reference_records_g1b/reference_records.csv` (the records of the article's references), which is included |
| `UAV-EnergyCast/data/metadata/EXP08_louo_v1/UavG_splits.csv` | split list of the leave-one-UAV-out fold of UavG; besides the flight ID and the split label it holds the scenario, the UAV, the dataset's path and the SHA-256 of each telemetry file of the dataset, and the repository's data/ folder is not tracked; the UAVs that flew each held-out scenario are in `UAV-EnergyCast/results/R1_dataset_facts/amovfly_loso_fold_uavs.csv`, which is included |
| `UAV-EnergyCast/data/metadata/flight_splits.csv` | split list of the 271 AMOVFLY flights; besides the flight ID and the split label it holds the scenario, the UAV, the dataset's path and the SHA-256 of each telemetry file of the dataset, and the repository's data/ folder is not tracked; the 271 flight IDs with the same split labels are in `UAV-EnergyCast/results/EXP51_motion_audit/flight_motion_statistics.csv` (columns flight_id, split), which is included |
| `UAV-EnergyCast/figures/final/FF_adaptation.pdf` | figure file |
| `UAV-EnergyCast/figures/final/FF_adaptive_sharing.pdf` | figure file |
| `UAV-EnergyCast/figures/final/FF_generalization_folds.pdf` | figure file |
| `UAV-EnergyCast/figures/final/FF_prototype.pdf` | figure file |
| `UAV-EnergyCast/figures/final/FF_regime_errors.pdf` | figure file |
| `UAV-EnergyCast/figures/final/FF_uncertainty_task_c.pdf` | figure file |
| `UAV-EnergyCast/figures/print_width/PW_architectures.pdf` | figure file |
| `UAV-EnergyCast/figures/print_width/PW_comparisons.pdf` | figure file |
| `UAV-EnergyCast/figures/print_width/PW_local_budget.pdf` | figure file |
| `UAV-EnergyCast/figures/print_width/PW_range_task_c.pdf` | figure file |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/SC_fig10_mission_evaluation.png` | figure file |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/SC_fig9_forecasting_energy.png` | figure file |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/SC_figmap_fleet_operations.png` | figure file |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/01_fleet_command_center_dark.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/02_fleet_command_center_light.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/03_ai_forecasting_lab.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/04_energy_range_intelligence_2wh.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/05_energy_truncated_20wh.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/06_energy_unavailable.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/07_mission_recommended.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/08_mission_deferred.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/09_mission_experimental_policy.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/10_charging_return_to_home.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/11_research_analytics_folds.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/12_system_performance.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/manuscript/figures/smart_city_polished/screens/13_methodology_provenance.jpg` | figure file, screenshot or figure manifest (the figures are printed in the article and Online Resources 1 and 4) |
| `UAV-EnergyCast/results/EXP82_mission_completion_risk/raw_exp82/missions.csv.gz` | per-run raw record |
| `UAV-EnergyCast/results/EXP82_mission_completion_risk/raw_exp82/runs.csv.gz` | per-run raw record |
| `UAV-EnergyCast/results/EXP90_polish_baseline_captures/capture_manifest.csv` | not cited by the resources (outside the packaged experiments) |
| `UAV-EnergyCast/results/final_phase/final_gate_registry.json` | final-stage decision register, which also lists internal checks of the manuscript's preparation; Table S12 of Online Resource 1 is read from its derived file `results/R1_register/scientific_decisions.json`, which is included |
