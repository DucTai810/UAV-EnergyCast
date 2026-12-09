# V6 dataset provenance, rights and exposure

This document answers Master Prompt V6 §14.1 and §14.4. It extends `docs/V5_DATASET_PROVENANCE.md`, which stays unchanged and remains the record for AMOVFLY, M100D and KIOS 2023. V6 adds one dataset, KIOS 2024, and an explicit exposure registry. The licence endpoints recorded in V5 on 3–4 December 2026 were not queried again in V6.

## 1. Datasets

| Item | AMOVFLY | M100D | KIOS 2023 | KIOS 2024 (new in V6) |
|---|---|---|---|---|
| Role in V6 | source/target development and exposed tests | source/target development and exposed tests | exposed (V5 EXP57) | untouched confirmatory cohort (EXP65) |
| Copy | author GitHub repository, 271 recording files | MDFA author repository, commit `bf4c5056…`, 179 cruise flights | Zenodo 10.5281/zenodo.7643456, 7 flights | Zenodo 10.5281/zenodo.13682870 (version DOI; concept DOI 10.5281/zenodo.13682869), 20 flights, 11 eligible |
| Version identifier | file hashes in `data/metadata/flight_splits.csv` | pinned commit and file hashes | record 7643456, MD5 `e2f188e8…` | record 13682870, MD5 `ce031b8e54719c9f44f3d896a297bd8a`, SHA-256 `eb62a7ba…de7e6` |
| Licence found | none (licence endpoint 404) | original M100 collection CC BY 4.0; MDFA derivative none | CC BY 4.0 | CC BY 4.0 |
| Academic reuse | local research use; terms unknown (dataset paper closed access) | original CC BY 4.0 permits reuse with attribution; derivative terms unknown | permitted with attribution | permitted with attribution |
| Redistribution by this project | no | no | no | no (allowed by CC BY 4.0 with attribution, but no release without the owner's approval) |
| Citation | Lee et al., IEEE T-ITS 2026 + repository | Rodrigues et al., Sci. Data 2021; KiltHub 10.1184/R1/12683453; Karima et al., Drones 2026 (MDFA) | Zenodo record | Zenodo record 13682870 (creators as listed in the Zenodo metadata) |
| Platform | three AMOV airframe identities | DJI Matrice 100 (claimed origin of the derivative) | DJI Matrice 300 | DJI Matrice 300 RTK |

**M100D relationship to the DJI Matrice 100 (unchanged from V5).** Karima et al. attribute the 179 cruise flights to the Rodrigues et al. M100 collection. Three things remain unestablished: byte-level correspondence with the original archive (209 records, not 179), the transformation steps, and usable battery energy. "M100D" therefore names the author-distributed derivative, not a verified raw M100 copy.

## 2. KIOS 2024 units and conventions

| Quantity | Convention used | Evidence |
|---|---|---|
| Voltage | raw `battery_voltage` in mV, divided by 1000 | registered unit audit: pooled median 45,161 (`results/EXP65_independent_validation/schema/kios2024_unit_audit.json`) |
| Current | raw `battery_current` in mA, divided by 1000 | pooled median power 818 W under the mV/mA rule |
| Power | V × A of the same raw sample | same rule as V5 EXP57 Amendment 1 |
| Velocity | m/s, horizontal ground velocity | velocity speed versus position-derived speed: Pearson 0.989, path ratio 1.002 |
| Position | `position_x` = longitude, `position_y` = latitude (degrees) | extent 33.412–33.415° E, 35.143–35.146° N |
| Timestamp | integer Unix seconds, about 10 rows per second | eligible flights: unit-step share 1.0, 9.99–10.00 rows/s |

Documentation gaps: the Zenodo description and the DJI Onboard SDK header do not state battery units. The SDK says velocity "may be in body or ground frame based on settings in DJI Assistant 2". The position-consistency check is what supports the ground-frame reading. No dataset gives a usable battery capacity.

## 3. Exposure registry

| Cohort | Status before V6 | V6 use |
|---|---|---|
| AMOVFLY target-test and source-test cohorts (both directions) | exposed (V4, V5) | reported, never called untouched |
| M100D target-test and source-test cohorts | exposed | reported, never called untouched |
| AMOVFLY LOUO/LOSO folds (EXP08, EXP22, EXP57) | exposed | EXP62 fold refits are a re-analysis of exposed folds |
| Source-validation splits | development (used for selection in V5 and V6) | V6 selection, lock and policy fitting |
| Calibration splits | development (V5 calibration) | V6 EXP64 calibration only |
| KIOS 2023, 7 flights | exposed (V5 confirmatory NOT_EVALUABLE, then exploratory Amendment 1) | not used for confirmation |
| KIOS 2024, flights 2, 3, 5, 6, 8, 10, 14, 15, 17, 18, 19 | untouched | EXP65 confirmatory cohort |
| KIOS 2024, flights 1, 4, 7, 9, 11, 12, 13, 16, 20 | untouched, excluded by the sampling rule | not used |
| KIOS 2024 pooled unit statistics (11 eligible flights) | **registered exposure** before the freeze | voltage/current percentiles, pooled median power and pooled motion-consistency statistics only |
| KIOS 2026 (Zenodo 20392506) | not downloaded | not used (synthetic augmentation) |

## 4. Release rule

No raw data, derived grids, windows, predictions on third-party data, or checkpoints are released. Manifests carry only paths and hashes. Raw files live under `data/raw/independent/` and the search responses under `research/v6/raw/`; both are excluded by `.gitignore`. Any external release of the code, data, models, website or manuscript needs the owner's explicit approval (Master Prompt V6 §31).
