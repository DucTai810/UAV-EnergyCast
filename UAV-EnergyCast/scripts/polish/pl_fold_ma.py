"""Post-hoc re-tabulation for the final polish (directive section 3, folds): Speed-TCN against each fold's source-selected
moving average of speed, 60-s path-length MAE, in the eight AMOVFLY LOUO/LOSO folds.

Why: the stored fold comparison (EXP57 fold_paired_flight_bootstrap.csv, summarised in EXP87) pairs Speed-TCN only with constant
speed. The per-flight fold metrics of the moving average were already stored by EXP57 (fold_flight_metrics.csv.gz) but were never
paired with Speed-TCN. This script pairs them with the same estimator EXP57 used (energycast_v5.metrics.paired_bootstrap, flight
resampling, 2,000 replicates, seed 5701 from configs/v5/EXP57_generalization.json). Nothing is refitted or re-predicted.

Status: POST-HOC and DESCRIPTIVE. It is not part of any frozen decision rule; the fold cohorts were scored before (EXP57/EXP62),
and the speed-model family was selected on AMOVFLY validation flights that are test flights of some folds (EXP87 verification.json).

Writes results/EXP95_polish_fold_ma_retabulation/{fold_speedtcn_vs_ma_60s.csv, summary.json}.
Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/polish/pl_fold_ma.py
"""
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

import pandas as pd  # noqa: E402

from energycast_v5.common import utc_now, write_json  # noqa: E402
from energycast_v5.metrics import paired_bootstrap  # noqa: E402

R57 = PROJECT / "results" / "EXP57_generalization"
OUT = PROJECT / "results" / "EXP95_polish_fold_ma_retabulation"
CFG = json.loads((PROJECT / "configs/v5/EXP57_generalization.json").read_text(encoding="utf-8"))
BS = CFG["bootstrap"]
FOLDS = ("LOUO_UavG", "LOUO_UavR", "LOUO_UavY", "LOSO_FAFS", "LOSO_FAVS", "LOSO_VAFS", "LOSO_VAVS", "LOSO_Random")
PAIRS = [("E_speed_only", "SelectedMA_speed"), ("E_speed_only", "Persistence")]  # the second reproduces the stored EXP57 rows


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = R57 / "fold_flight_metrics.csv.gz"
    ft = pd.read_csv(src)
    ft = ft[(ft.horizon_s == 60) & (ft.member == "ensemble") & (ft.target == "hspeed_mps")]
    stored = pd.read_csv(R57 / "fold_paired_flight_bootstrap.csv")
    stored = stored[(stored.subset == "all") & (stored.model == "E_speed_only") & (stored.reference == "Persistence")].set_index("fold")
    rows = []
    for fold in FOLDS:
        g = ft[ft.fold == fold]
        for a, b in PAIRS:
            sa = g[g.model == a].set_index("flight_id").m_cum_mae
            sb = g[g.model == b].set_index("flight_id").m_cum_mae
            r = paired_bootstrap(sa, sb, BS["replicates"], BS["seed"])
            rows.append(dict(fold=fold, protocol=fold.split("_")[0], held_out=fold.split("_", 1)[1], model=a, reference=b,
                             target="hspeed_mps", metric="distance_mae_m_60s", model_mean=float(sa.loc[sa.index.intersection(sb.index)].mean()),
                             **r, ci_excludes_zero=bool(r["ci95_high"] < 0 or r["ci95_low"] > 0)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fold_speedtcn_vs_ma_60s.csv", index=False)
    # reproduction check: the Persistence pairing must equal the stored EXP57 rows exactly
    rep = df[df.reference == "Persistence"].set_index("fold")
    TOL = 1e-4  # metres; the per-flight CSV holds the metrics at float precision (observed max deviation about 1e-6 m)
    repro = {f: bool(abs(rep.loc[f, "difference"] - stored.loc[f, "difference"]) < TOL and abs(rep.loc[f, "ci95_low"] - stored.loc[f, "ci95_low"]) < TOL
                     and abs(rep.loc[f, "ci95_high"] - stored.loc[f, "ci95_high"]) < TOL and rep.loc[f, "n_flights"] == stored.loc[f, "n_flights"]) for f in FOLDS}
    ma = df[df.reference == "SelectedMA_speed"].set_index("fold")
    summary = dict(
        created_utc=utc_now(), status="POST_HOC_DESCRIPTIVE",
        purpose="Speed-TCN against the fold's source-selected moving average of speed (the stronger simple reference); the stored fold study paired Speed-TCN with constant speed only.",
        estimator=f"energycast_v5.metrics.paired_bootstrap: mean over shared held-out flights of (Speed-TCN - reference) macro-flight 60-s path-length MAE; percentile 95% CI from {BS['replicates']} flight resamples, seed {BS['seed']} (EXP57 configuration)",
        source=dict(file=str(src.relative_to(PROJECT)).replace("\\", "/"), sha256=sha(src)),
        reproduces_stored_constant_speed_rows=repro, reproduction_ok=all(repro.values()), reproduction_tolerance_m=TOL,
        vs_moving_average=dict(
            lower_ci_below_zero=[f for f in FOLDS if ma.loc[f, "ci95_high"] < 0],
            higher_ci_above_zero=[f for f in FOLDS if ma.loc[f, "ci95_low"] > 0],
            inconclusive_ci_includes_zero=[f for f in FOLDS if ma.loc[f, "ci95_low"] <= 0 <= ma.loc[f, "ci95_high"]],
            point_estimate_lower=[f for f in FOLDS if ma.loc[f, "difference"] < 0]),
        limitations=["post hoc: added after the fold results were known; not a frozen criterion and not used to select anything",
                     "fold cohorts were scored before (EXP57/EXP62); all fold results are descriptive",
                     "the speed-model family was selected on AMOVFLY validation flights that are test flights of some folds",
                     "UAV and scenario are confounded (UavG flew only FAVS; FAFS was flown only by UavY and VAVS only by UavR)",
                     "per-fold 95% CIs, no multiplicity adjustment"])
    write_json(OUT / "summary.json", summary)
    print(df[df.reference == "SelectedMA_speed"][["fold", "n_flights", "model_mean", "reference_mean", "difference", "ci95_low", "ci95_high"]].round(3).to_string(index=False))
    print(json.dumps(summary["vs_moving_average"]), "reproduction_ok", summary["reproduction_ok"])
    if not summary["reproduction_ok"]:
        raise SystemExit("the constant-speed pairing does not reproduce the stored EXP57 rows")


if __name__ == "__main__":
    main()
