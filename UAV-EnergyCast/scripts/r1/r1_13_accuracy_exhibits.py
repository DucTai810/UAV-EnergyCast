"""R1 revision, Phase 2, WP2.3 and WP2.1: accuracy over horizons (Fig. A) and the within-domain / cross-domain trade-off (Fig. C).

Both figures are drawn from the stored all-horizon matrix of the final stage (results/final_phase/all_horizon_results.csv and
all_horizon_paired_vs_ma.csv, written by scripts/final/fp_all_horizons.py from stored predictions); no model is fitted.

Fig. A: macro-flight MAE of cumulative energy (Wh) and path length (m) against horizon (1, 5, 10, 30, 60 s), source test, both
training datasets, with the stored flight-bootstrap 95 % CI as a ribbon. Models as WP2.3 lists them: persistence (current value
held), the source-selected moving average (MA), Power-CS (energy only), Power-TCN / Speed-TCN, the Direct TCN, CEM-Net, ACEM-Net.

Fig. C: one point per learned model and training dataset: x = 60-s cumulative MAE relative to the MA on source test, y = the same
on the other dataset's test flights (exposed cohort); panels for energy and path length; reference lines at 1. Whiskers: the
stored flight-bootstrap 95 % CI of the paired difference against the MA, divided by the MA's mean (the MA mean held fixed).

Post hoc sensitivity: the 60-s source-test macro MAE of every plotted model trained on AMOVFLY, recomputed from the stored
predictions with the functions of fp_all_horizons.py (imported, not edited; the recomputed values must equal the stored ones),
with and without the AMOVFLY test flight whose telemetry a training flight repeats (results/R1_flight_duplicates).

Writes results/R1_accuracy_exhibits/: fig_A_horizons.{pdf,png,svg}, fig_C_tradeoff.{pdf,png,svg}, fig_A_data.csv,
fig_C_data.csv, without_duplicate.csv, summary.json. Run from the repository:
    .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_13_accuracy_exhibits.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "final"))
sys.path.insert(0, str(PROJECT / "scripts" / "r1"))
import _fppath  # noqa: E402,F401
import fp_all_horizons as FAH  # noqa: E402  (stored all-horizon functions; imported, never edited)
import r1_figstyle as FS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from energycast_final.common import RESULTS, sha256, utc_now  # noqa: E402
from energycast_final.evaluation import flight_mae  # noqa: E402
from energycast_v5.experiment_data import direction_data  # noqa: E402

OUT = RESULTS / "R1_accuracy_exhibits"
FPH = RESULTS / "final_phase"
ALLH, PAIRS = FPH / "all_horizon_results.csv", FPH / "all_horizon_paired_vs_ma.csv"
DUP = RESULTS / "R1_flight_duplicates" / "summary.json"
P, V = "power_w", "hspeed_mps"
DIRS = ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY")
DIRL = {"AMOVFLY_to_M100D": "Trained on AMOVFLY", "M100D_to_AMOVFLY": "Trained on M100D"}
HZ = [1, 5, 10, 30, 60]
MA = "Source-selected MA"
DIRECT = "Direct TCN (global standardisation)"
FIG_A = {P: ["Persistence", MA, "Power-CS ensemble", "Power-TCN", DIRECT, "CEM-Net (CEM-Integrated)", "ACEM-Net"],
         V: ["Persistence", MA, "Speed-TCN", DIRECT, "CEM-Net (CEM-Integrated)", "ACEM-Net"]}
FIG_C = {P: ["Power-CS ensemble", "Power-TCN", DIRECT, "CEM-Net (CEM-Integrated)", "ACEM-Net",
             "Residual TCN (selected MA anchor, local scale)"],
         V: ["Source-Selected Speed Model", "Speed-TCN", DIRECT, "CEM-Net (CEM-Integrated)", "ACEM-Net",
             "Residual TCN (selected MA anchor, local scale)"]}
QUANT = {P: ("Cumulative energy", "Wh"), V: ("Path length", "m")}
PANEL = {P: "Energy", V: "Path length"}          # short panel titles (the y label names the quantity in full)
STY = dict(FS.FP.STY)
STY["Persistence"] = ("Persistence (current value held)", FS.FP.NEUTRAL, "h")


def label(m):
    return STY[m][0]


def fig_a(allh):
    a = allh[allh.split == "source_test"]
    fig, axes = plt.subplots(2, 2, figsize=(FS.ART_W, 112 / 25.4), sharex=True)
    rows = []
    for r, t in enumerate((P, V)):
        for c, d in enumerate(DIRS):
            ax = axes[r, c]
            for m in FIG_A[t]:
                g = a[(a.direction == d) & (a.target == t) & (a.model == m)].set_index("horizon_s").reindex(HZ)
                assert g.cum_mae.notna().all(), (d, t, m)
                name, col, mk = STY[m]
                ax.fill_between(HZ, g.cum_mae_ci95_low, g.cum_mae_ci95_high, color=col, alpha=.16, linewidth=0)
                ax.plot(HZ, g.cum_mae, color=col, marker=mk, markersize=3.6, linewidth=1.1, label=name,
                        markeredgecolor="#ffffff", markeredgewidth=.4)
                rows += [dict(direction=d, target=t, model=m, label=name, horizon_s=h, flights=int(g.loc[h, "flights"]),
                              cum_mae=g.loc[h, "cum_mae"], ci95_low=g.loc[h, "cum_mae_ci95_low"], ci95_high=g.loc[h, "cum_mae_ci95_high"])
                         for h in HZ]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(HZ, [str(h) for h in HZ])
            ax.minorticks_off()
            lo_, hi_ = ax.get_ylim()
            yt = [v for v in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300) if lo_ <= v <= hi_]
            ax.set_yticks(yt, [f"{v:g}" for v in yt])
            ax.minorticks_off()
            q, u = QUANT[t]
            if c == 0:
                ax.set_ylabel(f"{q} MAE ({u})", fontsize=FS.SMALL, color=FS.INK2)
            if r == 1:
                ax.set_xlabel("Horizon (s)", fontsize=FS.SMALL, color=FS.INK2)
            ax.set_title(f"{PANEL[t]}, trained on {d.split('_to_')[0]}", loc="left", fontsize=FS.SMALL, color=FS.INK)
            ax.tick_params(labelsize=FS.SMALL)
    handles, seen = [], set()
    for t in (P, V):
        for m in FIG_A[t]:
            name, col, mk = STY[m]
            if name not in seen:
                seen.add(name)
                handles.append(Line2D([], [], color=col, marker=mk, markersize=4, linewidth=1.1, label=name))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=FS.SMALL, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    size = FS.save(fig, OUT / "fig_A_horizons")
    plt.close(fig)
    return pd.DataFrame(rows), size


def fig_c(pairs, allh):
    p = pairs[(pairs.horizon_s == 60) & (pairs.kind == "cum") & pairs.split.isin(["source_test", "target_test"])]
    rows = []
    for t in (P, V):
        for d in DIRS:
            for m in FIG_C[t]:
                rec = {}
                for s in ("source_test", "target_test"):
                    (row,) = p[(p.direction == d) & (p.target == t) & (p.model == m) & (p.split == s)].to_dict("records")
                    ref = row["reference_mean"]
                    rec[s] = dict(ratio=row["candidate_mean"] / ref, lo=1 + row["ci_low"] / ref, hi=1 + row["ci_high"] / ref,
                                  candidate=row["candidate_mean"], ma=ref, n=row["n_flights"])
                rows.append(dict(target=t, direction=d, model=m, label=label(m),
                                 **{f"{s}_{k}": v for s in rec for k, v in rec[s].items()}))
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(FS.ART_W, 74 / 25.4))
    for ax, t in zip(axes, (P, V)):
        g = df[df.target == t]
        for r in g.itertuples():
            name, col, mk = STY[r.model]
            filled = r.direction == DIRS[0]
            ax.errorbar(r.source_test_ratio, r.target_test_ratio,
                        xerr=[[r.source_test_ratio - r.source_test_lo], [r.source_test_hi - r.source_test_ratio]],
                        yerr=[[r.target_test_ratio - r.target_test_lo], [r.target_test_hi - r.target_test_ratio]],
                        fmt="none", ecolor=col, elinewidth=.6, alpha=.8, zorder=2)
            ax.plot(r.source_test_ratio, r.target_test_ratio, marker=mk, linestyle="none", markersize=5.5, zorder=3,
                    markerfacecolor=col if filled else "#ffffff", markeredgecolor=col, markeredgewidth=1.1)
            if r.model == DIRECT and not filled:
                ax.annotate("Direct TCN,\ntrained on M100D", (r.source_test_ratio, r.target_test_ratio),
                            xytext=(0.04, 0.62 if t == P else 0.47), textcoords="axes fraction", fontsize=FS.SMALL,
                            color=FS.INK, va="center", ha="left",
                            arrowprops=dict(arrowstyle="-", color=FS.INK2, linewidth=.6, shrinkA=2, shrinkB=5))
        ax.axvline(1, color=FS.INK2, linewidth=.9, linestyle=(0, (4, 2)), zorder=1)
        ax.axhline(1, color=FS.INK2, linewidth=.9, linestyle=(0, (4, 2)), zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        lo = min(g.source_test_lo.min(), g.target_test_lo.min(), 1) * .85
        hi = max(g.source_test_hi.max(), g.target_test_hi.max(), 1) * 1.15
        ax.set_xlim(min(g.source_test_lo.min(), 1) * .85, max(g.source_test_hi.max(), 1) * 1.15)
        ax.set_ylim(lo, hi)
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            wide = lim[1] / lim[0] > 12          # more than about a decade: fewer ticks, so that labels do not touch
            ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5] if wide else [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5]
            tk = [v for v in ticks if lim[0] <= v <= lim[1]]
            axis.set_ticks(tk, [f"{v:g}" for v in tk])
        ax.minorticks_off()
        ax.set_title(f"{QUANT[t][0]} at 60 s", loc="left", fontsize=FS.SMALL, color=FS.INK)
        ax.set_xlabel("MAE / MA MAE, source test", fontsize=FS.SMALL, color=FS.INK2)
        ax.tick_params(labelsize=FS.SMALL)
    axes[0].set_ylabel("MAE / MA MAE, other-dataset test", fontsize=FS.SMALL, color=FS.INK2)
    handles, seen = [], set()
    for t in (P, V):
        for m in FIG_C[t]:
            name, col, mk = STY[m]
            if name not in seen:
                seen.add(name)
                handles.append(Line2D([], [], color=col, marker=mk, linestyle="none", markersize=5, label=name))
    handles += [Line2D([], [], color=FS.INK2, marker="o", linestyle="none", markersize=5, label="Trained on AMOVFLY (filled)"),
                Line2D([], [], color=FS.INK2, marker="o", markerfacecolor="#ffffff", linestyle="none", markersize=5,
                       label="Trained on M100D (open)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=FS.SMALL, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.23, 1, 1))
    size = FS.save(fig, OUT / "fig_C_tradeoff")
    plt.close(fig)
    # the most accurate model within the domain and the least robust across domains, per target and training dataset
    ext = {}
    for (t, d), g in df.groupby(["target", "direction"]):
        ext[f"{t}|{d}"] = dict(lowest_source_test_ratio=g.loc[g.source_test_ratio.idxmin(), "label"],
                               highest_other_dataset_ratio=g.loc[g.target_test_ratio.idxmax(), "label"],
                               same_model=bool(g.source_test_ratio.idxmin() == g.target_test_ratio.idxmax()))
    return df, size, ext


def without_duplicate(allh):
    """60-s source-test macro MAE of every plotted model trained on AMOVFLY, recomputed from stored predictions, with and without
    the duplicated test flight (post hoc)."""
    dup = json.loads(DUP.read_text(encoding="utf-8"))
    (flight,) = set(dup["content_groups"][0]) - set(dup["not_in_flight_info"])
    d, s = DIRS[0], "source_test"
    data = direction_data(d, FAH.B52["train_window_cap"], FAH.B52["window_cap_seed"])
    gate_b = json.loads((RESULTS / "EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"][d]
    w = data[s]
    models, _, _, _ = FAH.models_for(d, s, w, gate_b)
    rows = []
    for t in (P, V):
        y = (w.power if t == P else w.speed).astype(np.float64)
        for m in sorted(set(FIG_A[t]) | set(FIG_C[t])):
            pred = np.asarray(models[t][m], np.float64)
            ok = np.isfinite(pred).all(1)
            fm = flight_mae(pred, y, w.flight_id, t, 60, "cum", mask=ok)
            stored = float(allh[(allh.direction == d) & (allh.split == s) & (allh.target == t) & (allh.model == m)
                                & (allh.horizon_s == 60)].cum_mae.iloc[0])
            assert np.isclose(fm.mean(), stored, rtol=1e-10), (t, m, fm.mean(), stored)
            rows.append(dict(direction=d, split=s, target=t, model=m, flights_all=int(fm.size), mae_all=float(fm.mean()),
                             stored_mae=stored, flights_without=int(fm.drop(flight).size), mae_without=float(fm.drop(flight).mean()),
                             error_of_that_flight=float(fm[flight])))
    out = pd.DataFrame(rows)
    out["relative_change"] = out.mae_without / out.mae_all - 1
    ranks = {}
    for t, g in out.groupby("target"):
        ranks[t] = bool(g.mae_all.rank().equals(g.mae_without.rank()))
    return out, flight, ranks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allh, pairs = pd.read_csv(ALLH), pd.read_csv(PAIRS)
    a_df, a_size = fig_a(allh)
    c_df, c_size, ext = fig_c(pairs, allh)
    a_df.to_csv(OUT / "fig_A_data.csv", index=False)
    c_df.to_csv(OUT / "fig_C_data.csv", index=False)
    wd, flight, rank_same = without_duplicate(allh)
    wd.to_csv(OUT / "without_duplicate.csv", index=False)
    s60 = allh[(allh.horizon_s == 60)].set_index(["direction", "split", "target", "model"]).cum_mae
    shift = {m: float(s60[(DIRS[1], "target_test", P, m)]) for m in (DIRECT, "Power-TCN", "ACEM-Net", MA)}
    summary = dict(
        created_utc=utc_now(), figure_size_mm=dict(A=a_size, C=c_size),
        direct_tcn_60s_source_test={f"{t}|{d}": dict(direct=float(s60[(d, "source_test", t, DIRECT)]),
                                                     acem=float(s60[(d, "source_test", t, "ACEM-Net")]),
                                                     lowest_of_all_models=bool(s60[(d, "source_test", t, DIRECT)] ==
                                                                               s60.loc[(d, "source_test", t)].min()))
                                    for t in (P, V) for d in DIRS},
        trained_on_m100d_energy_60s_on_amovfly_test_wh=shift,
        tradeoff_extremes=ext,
        duplicate_flight=flight, without_duplicate_max_abs_relative_change=float(wd.relative_change.abs().max()),
        without_duplicate_ranking_unchanged=rank_same,
        inputs={p.relative_to(PROJECT.parent).as_posix(): sha256(p) for p in (ALLH, PAIRS, FPH / "main_table_spec.json", DUP)},
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("direct_tcn_60s_source_test", "trained_on_m100d_energy_60s_on_amovfly_test_wh",
                                              "tradeoff_extremes", "without_duplicate_max_abs_relative_change",
                                              "without_duplicate_ranking_unchanged", "figure_size_mm")}, indent=1))


if __name__ == "__main__":
    main()
