# Data access

Raw telemetry, processed telemetry, derived arrays and model weights are not distributed in this archive. Obtain the data from
their sources:

| Dataset | Source | Licence stated by the source | Use in the article |
|---|---|---|---|
| AMOVFLY | https://github.com/YujiaoHu/AMOVFLY-Dataset | none stated | development and test (and the AMOVFLY folds) |
| M100D | derivative linked by Karima et al., Drones 10(3):215, 2026, https://doi.org/10.3390/drones10030215 | none stated | development and test |
| Matrice 100 raw data (origin of M100D) | Rodrigues et al., KiltHub, https://doi.org/10.1184/R1/12683453 | CC BY 4.0 | origin of M100D |
| KIOS 2023 | Zenodo, https://doi.org/10.5281/zenodo.7643456 | CC BY 4.0 | external test only |
| KIOS 2024 | Zenodo, https://doi.org/10.5281/zenodo.13682870 | CC BY 4.0 | external test only |

A public repository without a stated licence does not by itself grant permission to redistribute its data; for this reason no
record of AMOVFLY or M100D, raw or processed, is included. The aggregate results here contain no time series: they are
model errors, coverages, counts and summary statistics per cohort, per fold or per flight. The scripts in `scripts/` expect the
datasets in the folders named in their protocols (`configs/`); they cannot be rerun without the data.
