# Reproducibility

Environment of the reported runs: Python 3.14.4, platform Windows-11-10.0.26300-SP0, CPU only (processor Intel64 Family 6 Model 186 Stepping 3, GenuineIntel; 12 logical CPUs), as recorded with
the final-stage fits (Online Resource 1, Table S102). Hardware, as confirmed by the authors and not taken from the environment record: one laptop with an Intel Core i7-1355U (13th generation, 1.70 GHz) and 16 GB RAM, no discrete graphics processor; all computation ran on the CPU. The authors confirm that every reported experiment ran on it. Install with
`pip install -r requirements-final.txt` (versions pinned in `reproducibility/requirements-final.lock.txt`; PyTorch CPU wheels
from https://download.pytorch.org/whl/cpu). Online Resource 1, Section S9, and Online Resource 4, Section S10, list the
component versions.

What this archive alone can rerun:

1. Fold re-tabulation against the moving average (Online Resource 1, Table S79):
   from the folder that holds `UAV-EnergyCast/`, run `python UAV-EnergyCast/scripts/polish/pl_fold_ma.py`. It reads the stored
   per-flight fold errors (`results/EXP57_generalization/fold_flight_metrics.csv.gz`) and the EXP57 protocol, recomputes the
   paired flight bootstrap (2,000 resamples, seed of the protocol) and rewrites
   `results/EXP95_polish_fold_ma_retabulation/fold_speedtcn_vs_ma_60s.csv`, which must equal the packaged file (its
   `summary.json` also gets a new time stamp). The script stops if its constant-speed rows differ from the stored EXP57 rows.
2. Every table of Online Resources 1 and 4 is a rendering of one file named under it; the values can be compared directly.

What needs the datasets: every training, forecast, range, uncertainty and mission study (`scripts/v5`, `scripts/v6`,
`scripts/final`, `scripts/smart_city`); the protocols in `configs/` give the inputs, seeds and decision rules, and the result
files record the SHA-256 of their inputs.

Repository commit of this archive: 84f0d6e3170a21b1d76a5ebdb1c15e99cdf1af7e
