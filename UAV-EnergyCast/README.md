# Online Resource 3: experimental protocols and reproducibility materials

Article: Forecasting Ground Speed as Well as Power for Short-Horizon Energy–Distance Prediction in Multirotor UAVs
Journal: Journal of Intelligent & Robotic Systems
Authors: Hoang Duc Tai, Phan Tan Nhat Truong, Quach The Duong, Thu Le (FPT University, Ho Chi Minh City, Vietnam)
Corresponding author: Hoang Duc Tai, ductaiph810@gmail.com
Repository: https://github.com/DucTai810/UAV-EnergyCast, tag v1.3-jint-submission (archived on Zenodo; DOI in the article)

This archive has the layout of the authors' repository (https://github.com/DucTai810/UAV-EnergyCast): the project folder `UAV-EnergyCast/` and, in
`analysis_v4/`, the motivating diagnostic of the article's introduction. Paths printed under the tables of Online Resources 1
and 4 and the `source_file` paths of Online Resource 2 are relative to the repository root, so a path that names a file of
these two folders names it here; EXCLUSIONS.md lists the cited files that are not included. Unzip it anywhere; no file has to
be moved.

| Folder or file | Content |
|---|---|
| `results/EXP51...` to `results/EXP95...`, `results/final_phase/`, `results/R1_...` | decision files (gates) and summaries of every stage and every result file that Online Resources 1, 2 and 4 cite (371 files); the other per-run tables are not included (EXCLUSIONS.md) |
| `results/R1_reference_records_g1b/` | every reference of the article with its DOI or arXiv identifier and the record it was checked against. Every reference was checked against its DOI record (Crossref or DataCite) or, where the reference gives no DOI, against its OpenAlex or arXiv record or its publisher's page; the page of the dataset repository [59] was checked to resolve. |
| `configs/v5`, `configs/v6`, `configs/final`, `configs/smart_city` | frozen protocols, each committed before the outcomes it judges (of the protocols at the top of `configs/`, five are included because a study reported in the article or in Online Resource 1 uses them: `ardulogs_mapping_v1.json`, `final_mission_protocol_v1.json`, `final_range_calibration_v1.json`, `idf_confirmation_mapping_v1.json`, `independent_range_protocol_v1.json`; the other 32 belong to studies of earlier stages that the article does not report and are not included; EXCLUSIONS.md) |
| `configs/r1/R1_baselines.json`, `configs/r1/R1_headline_family.json` | the two protocol files written after the main analyses (provenance below; commit times in Online Resource 1, Table S11) |
| `configs/r1/R1_exp77_rerun.json`, `configs/r1/R1_exp77_rerun_v2.json` | the rule of the EXP77 rerun (`3e78ba0`) and the amendment of its procedure (`90b6450`), each committed before the run it governs (run records, below) |
| `docs/final_phase/` | registers that the resources cite: `02_historical_exposure_registry.csv`, `07_negative_results_and_not_run_register.md`, `MANUSCRIPT_EXPERIMENT_MAPPING.csv`, `MANUSCRIPT_MODEL_MAPPING.csv` |
| `src/`, `scripts/`, `tests/`, `web/smart_city/` | analysis code, study scripts, tests, server and redesigned interface of the prototype (MIT licence); in `scripts/r1/` and `scripts/polish/`, the scripts that wrote the result files of the analyses after the main analyses and of the redesigned interface; preflight, release and report-writing scripts are not included (EXCLUSIONS.md) |
| `../analysis_v4/` | the diagnostic of Online Resource 1, Section S1 (Power-CS pipeline): its result table, the two tables its script reads, the script and its helper |
| `pyproject.toml`, `requirements*.txt`, `reproducibility/` | software environment (236 code, test and environment files in all) |
| `ESM_2_data_dictionary.md` | columns of Online Resource 2 |
| `MODEL_AND_EXPERIMENT_INDEX.md` | experiment folders and the studies of the article |
| `DATA_ACCESS.md`, `THIRD_PARTY_NOTICES.md`, `EXCLUSIONS.md` | where the data come from, what is not distributed and why |
| `REPRODUCIBILITY.md` | environment, what can be rerun from this archive alone, and a worked check |
| `MANIFEST.csv`, `SHA256SUMS.txt` | every file with its size and SHA-256 |

Splits are by flight: validation, calibration and source_test are flights of the training dataset; target_test is the other
dataset's test flights. Every test cohort (source_test, target_test, the AMOVFLY folds and both KIOS datasets) had been scored in
earlier stages, so test results are exploratory; frozen criteria were decided on validation or calibration flights. Battery
budgets are declared scenario values, not measured capacities. No result here is a physical flight test.

Folders `results/R1_*` hold the analyses run after the main analyses (Section 5 of the article).

`configs/final/final_gate_rules.json` is included exactly as committed; its criterion FG13 is an internal checklist for preparing
the manuscript, not a scientific criterion.

Protocols of earlier stages that a reported study uses, included exactly as committed:

- `configs/ardulogs_mapping_v1.json`: channel mapping and subset lock of the ArduLogs examination (EXP41), locked before the logs were opened
- `configs/final_mission_protocol_v1.json`: parent protocol of the first mission simulation (EXP58), whose protocol reuses its values unless stated
- `configs/final_range_calibration_v1.json`: advancement criteria that the first uncertainty study (EXP56) reads as its decision criteria
- `configs/idf_confirmation_mapping_v1.json`: channel mapping and log selection of the IDF-DS examination (EXP47) reported in Online Resource 1, Section S2.2
- `configs/independent_range_protocol_v1.json`: protocol of the ArduLogs examination (EXP41) reported in Online Resource 1, Section S2.2

7 passages in 4 included files keep the wording of the project's internal management checklists: 5 in the frozen protocols `configs/final/final_gate_rules.json`, `configs/smart_city/acceptance_criteria.json` and `configs/v6/V6_gates.json`, and 2 in the frozen script `scripts/v5/exp60_synthesis.py`. These files are kept byte-identical to the repository; their SHA-256 values are listed in SHA256SUMS.txt.

The files in `configs/r1/` and the scripts in `scripts/r1/` are also included exactly as committed (three docstrings of the
scripts were shortened, code unchanged), so they keep the working wording of the time they were written: "revision" for the work after the main analyses, decision points of the authors named "checkpoint", work items named
"WP", the authors' working rules R1 to R12, the names of the authors' internal notes that asked for a step, and the path
of an internal citation log that is not distributed. The
"physics-shaped kinematic power model" they name is the simple kinematic regression of the article, and "no graphics
processor" means no discrete graphics processor (all computation ran on the CPU). `scripts/r1/r1_29_reference_records.py` imports
the reference checker of the manuscript sources (`Paper_JINT_refocused/verify_references.py`), which is not part of this archive.
`scripts/r1/r1_27_author_fact_sheet.py`, which wrote `results/R1_author_pack_final/`, also reads the article's .aux file (for the
number of one reference) and writes a note for the authors; neither file is part of this archive. In its packaged copy the
folder of that note is the placeholder `<AUTHORS_NOTES>` (EXCLUSIONS.md).

Protocol provenance. The protocol files in `configs/` were drafted by AI coding agents from written research directives provided by the authors: OpenAI Codex for the earlier protocols and Claude Opus 5.5 (Anthropic) for the later ones. Fields named "directive" or "Master Prompt" refer to sections of those directives. Each protocol was committed to the repository before the outcomes it judges were computed (commit times: Online Resource 1, Table S11; Online Resource 4, Table S36). The authors reviewed each protocol before it was run; this holds for every protocol listed in those two tables. Two protocol files were written after the main analyses (and the rule of the EXP77 rerun, under Run records below): the protocol of the two baselines added after the main analyses (`configs/r1/R1_baselines.json`) was approved by the authors before either baseline was fitted, and the family of comparisons whose p-values are adjusted with the Holm method (`configs/r1/R1_headline_family.json`) was fixed after the unadjusted results were known, but before the adjusted p-values were computed. The directive documents are available from the corresponding author on request.

Run records. The git status lists (`git.dirty_files`) of 27 run records name the files of the working copy that were not committed when the record took its git status: at the start of the run for the twelve EXP67 benchmark and profiling records, the EXP66 protocol and the EXP61 and EXP62 selection locks (15), and at the end of the run, when the record was written, for the other 12 (from the run logs, and for runs shorter than 10 s from the code; `results/R1_dirty_files_audit/records.csv`). Most entries are manuscript drafts, figures, build tables and logs. Outside EXP77, five lists also name code: 10 build scripts of earlier versions of the article and figure or synthesis scripts of the final synthesis, with 9 manuscript sources, and no configuration file; none of them was imported or called by the run that wrote the record (`entries.csv`, from the code at the commit each record names). The EXP77 controlled comparison lists the two simulator modules (`src/energycast_smartcity/simulator.py` and `episodes.py`), committed 46 s after its record was written. It was rerun at the commit its record names (`1739406`) and at the commit that added the two modules (`603228d`): at both commits the request, mission and summary tables and the run record were reproduced, and the per-run audit table in every column except its two wall-clock columns (time per decision), which no result reads. The rule fixed before the rerun required identical files, so by that rule the result is not reproduced; it is reproduced except for the wall-clock columns (`results/R1_exp77_rerun/`, `results/R1_exp77_audit_columns/`, rule `configs/r1/R1_exp77_rerun.json`; two earlier attempts stopped before any comparison and are kept). The EXP77 forecast-store check lists `simulator.py`, which was not yet in git and which that run does not import. The lists are left in the records so that the SHA-256 values that Online Resource 2 prints for eight of them match the packaged files; only the EXP84 summary is packaged without its list (EXCLUSIONS.md), and in the twelve EXP67 records local paths are replaced by placeholders (MANIFEST.csv).

Local paths of the authors' machine in run records were replaced by placeholders such as `<REPOSITORY>`; MANIFEST.csv gives
the SHA-256 of such files both as packaged and as in the repository.

Licence: the software (`src/`, `scripts/`, `tests/`, `web/`) is released under the MIT licence in `LICENSE`. The licence does
not extend to the datasets, which are not included (DATA_ACCESS.md).
