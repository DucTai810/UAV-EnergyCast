# Online Resource 2: data dictionary

Article: Forecasting Ground Speed as Well as Power for Short-Horizon Energy–Distance Prediction in Multirotor UAVs

Journal: Journal of Intelligent & Robotic Systems

Authors: Hoang Duc Tai, Phan Tan Nhat Truong, Quach The Duong, Thu Le (FPT University, Ho Chi Minh City, Vietnam). Corresponding author: Hoang Duc Tai, ductaiph810@gmail.com.

Online Resource 2 (ESM_2.csv): every number in this article, with its source file, and the stored results of the main analyses.

ESM_2.csv is a comma-separated file (UTF-8) in long format: one header line, then one value per row. The first rows (record_type metadata) give the article title, journal, authors, affiliation and corresponding author in the text column. Rows by record type: result_forecast 10,200, result_fold 5,400, result_mission 912, article_number 406, claim 371, result_fold_comparison 300, result_mission_difference 144, result_timing 94, metadata 7.

| Column | Meaning |
|---|---|
| record_type | metadata: the file's own metadata (value in the text column); article_number: a value printed in the article, or in a passage of the article moved to Online Resource 1 or 4 (article_ref then names that Online Resource); claim: a condition asserted by the article build (holds = True); result_forecast, result_fold, result_fold_comparison, result_mission, result_mission_difference, result_timing: stored results in long format (one value per row) |
| record_id | stable identifier: the article key, the claim identifier, or the identifying fields of the source row joined by | |
| study_block | study block of Table 3 of the article (1-10); empty for article numbers and claims |
| experiment | original experiment identifier of the result folder (EXP57, EXP62, EXP82, EXP84) or final_phase (the five-horizon matrix re-scored from the stored predictions of the earlier stages; nothing refitted). Online Resource 1, S9.4, and Online Resource 4, S10, map identifiers to the article's names |
| trained_on | training dataset of the forecasting models (AMOVFLY or M100D); empty where not applicable |
| evaluated_on | dataset whose flights the value is computed on (for missions: the fleet dataset whose test recordings are replayed) |
| split | validation, calibration or test flights; for fold comparisons the subset of test flights (all, seen UAV, unseen UAV); for missions the stratum; for timing the run mode |
| fold | AMOVFLY fold (LOUO_UavG, LOUO_UavR, LOUO_UavY, LOSO_FAFS, LOSO_FAVS, LOSO_VAFS, LOSO_VAVS, LOSO_Random); empty otherwise |
| model | model or policy in the article's naming |
| reference | reference model or policy of a paired comparison |
| target | power, speed (ground speed), energy (Wh), path length (m), mission or timing |
| horizon_s | forecast horizon in seconds (1, 5, 10, 30, 60) |
| member | ensemble (three seeds), deterministic, or a single seed (seed42, seed43, seed44) |
| quantity | what the value is, e.g. cum_mae (MAE of cumulative energy or path length), end_mae (endpoint power or speed), difference (model minus reference), ratio, completion_rate, violation_rate, truth_evaluable (the number of assignments whose outcome can be determined), roundtrip_ms_p99 |
| aggregation | how the value is aggregated and how its interval was obtained; macro-flight: averaged within each flight, then across flights (Section 5 of the article) |
| value | the number; for some rows read from the fact sheet a count written k/n, or two values separated by "; " |
| unit | Wh, m, W, m/s, ms, s, rate, count or ratio; rows read from the fact sheet also use share, counts, folds, flights and policies |
| ci95_low | lower bound of the 95% confidence interval, where stored (empty otherwise; never filled with zero) |
| ci95_high | upper bound of that interval, where stored |
| n | flights (forecasts), assignments whose outcome can be determined (missions) or measured updates (timing) |
| exposure | when the cohort was first scored: development cohorts (validation, calibration) or test cohorts scored in earlier stages (exposed); empty where not applicable |
| evidence_status | decision cohort (frozen criteria were decided on it), exploratory (exposed cohort; descriptive), measurement (timing on one laptop), article value or build check |
| article_ref | where the value is reported: table or figure of the article and section of Online Resource 1 or 4 |
| text | plain text: for article numbers the printed text (where the article's passage is longer than 200 characters, an excerpt that ends at a whole word, marked with an ellipsis) or, for the rows read from the fact sheet, the row's statement; "paragraph" (or "table", or the figure file) where the row gives the sources of a whole passage (table, figure); a table or section of Online Resource 1 or 4 is named with its resource ("Table S40 of Online Resource 1"), also where that Online Resource prints the passage; for claims the asserted statement |
| holds | claims only: True if the condition held when the article was built (the build stops otherwise) |
| source_file | the stored files the value is read from: one or more repository paths, separated by "; "; each is in Online Resource 3 or listed in its EXCLUSIONS.md; the rows read from the fact sheet (results/R1_author_pack_final/fact_sheet.csv) have the selector id = <row id> |
| source_sha256 | first 16 hex digits of the SHA-256 of each file of source_file, in the same order and separated by "; " (the repository file; where the copy in Online Resource 3 differs, the selector says so) |
| selector | rows, columns or keys of the source files, and for claims what of them the condition reads |

Inapplicable fields are empty, never zero. Budgets and allowances are declared values, not measured battery capacity. No value is a physical flight test.
