"""R1 revision, Phase 2, WP2.2: where the local-allowance distance error comes from (power source x speed source; Fig. B).

Task: the local allowance of the final stage (configs/final/EXP74_local_budget_range.json): the distance flown before a budget of
energy is spent within 60 s, from a power and a speed trajectory, with the crossing convention of
energycast_v5.range_tasks.crossing_within applied in the same way to forecasts and to the recorded future. Budgets as locked in
results/EXP74_local_budget_range/budgets_lock.json: q = 0.25, 0.5 (primary), 0.75 of the median source-train 60-s energy, and the
10 Wh historical budget. Cohorts: source validation and source test, both training datasets; all forecast origins; metric:
macro-flight MAE of the distance (m), as stored.

Power source (rows): current power held constant, moving average (MA, source-selected window), Power-TCN, recorded.
Speed source (columns): current speed held constant, MA, Speed-TCN, the source-selected speed model, recorded.
Every trajectory is read from stored forecasts and recorded truth by the stored function exp74_local_budget.load_trajectories
(imported, not copied, not edited); no model is fitted (rule R3). Cells stored by EXP74 (11 methods) are recomputed and must
equal the stored MAE; the other cells are computed here and labelled post hoc. Recorded power with recorded speed is the truth
itself (error 0 by definition; checked).

Also: paired flight-bootstrap differences of every cell against the MA cell (exp74's bootstrap: 2000 replicates, seed 7401,
energycast_final.evaluation.paired), the shares of the MA-to-best reduction recovered by changing speed alone and power alone,
and a post hoc sensitivity without the AMOVFLY test flight whose telemetry is repeated in a training flight
(results/R1_flight_duplicates).

Writes results/R1_distance_decomposition/: matrix.csv, paired_vs_ma.csv, shares.csv, without_duplicate.csv, summary.json and
fig_B_validation.{pdf,png,svg} (article candidate) and fig_B_source_test.{pdf,png,svg} (Online Resource 1 candidate).
Run from the repository:
    .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_12_distance_decomposition.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "final"))
import _fppath  # noqa: E402,F401
import exp74_local_budget as E74  # noqa: E402  (stored local-budget functions; imported, never edited)
sys.path.insert(0, str(PROJECT / "scripts" / "r1"))
import r1_figstyle as FS  # noqa: E402  (article style, label check and save of the R1 figures)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from energycast_final.common import RESULTS, sha256, utc_now  # noqa: E402
from energycast_v5.experiment_data import direction_data  # noqa: E402

OUT = RESULTS / "R1_distance_decomposition"
R74 = RESULTS / "EXP74_local_budget_range"
DUP = RESULTS / "R1_flight_duplicates" / "summary.json"
SPLITS = ("validation", "source_test")
BUDGETS = ("q0.25", "q0.5", "q0.75", "10Wh")
PRIMARY = "q0.5"
POWER = [("constant", "Constant"), ("MA", "Moving average"), ("TCN", "Power-TCN"), ("recorded", "Recorded")]
SPEED = [("constant", "Constant"), ("MA", "Moving\naverage"), ("TCN", "Speed-TCN"), ("selected", "Selected\nspeed model"),
         ("recorded", "Recorded")]
STORED = {("constant", "constant"): "Constant", ("MA", "MA"): "MA", ("TCN", "constant"): "Power_CS",
          ("TCN", "TCN"): "Independent_TCNs", ("TCN", "selected"): "D_plus_L", ("TCN", "MA"): "D_power_MA_speed",
          ("MA", "TCN"): "MA_power_E_speed", ("recorded", "TCN"): "Oracle_power_E_speed", ("TCN", "recorded"): "D_power_oracle_speed"}
FORECAST_METHODS = ["Constant", "MA", "Power_CS", "Independent_TCNs", "D_plus_L", "ACEM_Net", "RES_local", "D_power_MA_speed",
                    "MA_power_E_speed"]          # stored methods with no recorded input
DIRL = {"AMOVFLY_to_M100D": "Trained on AMOVFLY", "M100D_to_AMOVFLY": "Trained on M100D"}
SPLITL = {"validation": "source validation", "source_test": "source test"}


def sources(methods, truth):
    """Power and speed trajectories of each source, taken from the stored methods (and checked to be the same arrays)."""
    tp, tv = truth
    p = {"constant": methods["Constant"][0], "MA": methods["MA"][0], "TCN": methods["Power_CS"][0], "recorded": tp}
    v = {"constant": methods["Constant"][1], "MA": methods["MA"][1], "TCN": methods["Independent_TCNs"][1],
         "selected": methods["D_plus_L"][1], "recorded": tv}
    for (ps, vs), m in STORED.items():
        assert np.array_equal(methods[m][0], p[ps]) and np.array_equal(methods[m][1], v[vs]), m
    return p, v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    B52 = E74.B52
    lock = json.loads((R74 / "budgets_lock.json").read_text(encoding="utf-8"))
    lock = lock.get("payload", lock)["budgets"]
    grid = {d: {"q0.25": lock[d]["source_relative"]["0.25"], "q0.5": lock[d]["source_relative"]["0.5"],
                "q0.75": lock[d]["source_relative"]["0.75"], "10Wh": lock[d]["historical"]["10"]} for d in E74.DIRECTIONS}
    stored = pd.read_csv(R74 / "local_budget_metrics.csv")
    stored = stored[stored.subset == "all_origins"].set_index(["direction", "split", "budget", "method"])
    stored_pairs = pd.read_csv(R74 / "paired_primary_budget.csv").set_index(["direction", "split", "budget", "candidate", "reference"])
    dup = json.loads(DUP.read_text(encoding="utf-8"))
    (dup_test,) = set(dup["content_groups"][0]) - set(dup["not_in_flight_info"])
    boot = E74.BOOT

    rows, prs, sens, checks = [], [], [], []
    for d in E74.DIRECTIONS:
        data = direction_data(d, B52["train_window_cap"], B52["window_cap_seed"])
        traj = E74.load_trajectories(d, data)
        for s in SPLITS:
            methods, truth = traj[s]
            p, v = sources(methods, truth)
            f = data[s].flight_id
            for bname in BUDGETS:
                b = grid[d][bname]
                tau_t, cr_t, dist_t = E74.outcome(*truth, b)
                fm = {}
                for ps, _ in POWER:
                    for vs, _ in SPEED:
                        tau_p, cr_p, dist_p = E74.outcome(p[ps], v[vs], b)
                        r = E74.metrics(dist_p, dist_t, f, cr_t, cr_p, tau_p - tau_t)
                        fm[(ps, vs)] = pd.Series(np.abs(dist_p - dist_t)).groupby(f).mean()
                        m = STORED.get((ps, vs))
                        if (ps, vs) == ("recorded", "recorded"):
                            prov, smae = "recorded future (error 0 by definition)", np.nan
                            assert r["mae"] == 0.0, r
                        elif m:
                            prov, smae = f"stored (EXP74 method {m})", float(stored.loc[(d, s, bname, m), "mae"])
                            checks.append(dict(direction=d, split=s, budget=bname, method=m, stored=smae, recomputed=r["mae"],
                                               equal=bool(np.isclose(r["mae"], smae, rtol=1e-12, atol=1e-12))))
                        else:
                            prov, smae = "post hoc (computed here from stored forecasts)", np.nan
                        rows.append(dict(direction=d, split=s, budget=bname, budget_wh=b, power_source=ps, speed_source=vs,
                                         flights=r["flights"], origins=r["origins"], mae_m=r["mae"], rmse_m=r["rmse"], bias_m=r["bias"],
                                         provenance=prov, stored_mae_m=smae))
                for key, ser in fm.items():
                    if key == ("MA", "MA"):
                        continue
                    pr = E74.paired(ser, fm[("MA", "MA")], boot["replicates"], boot["seed"])
                    prs.append(dict(direction=d, split=s, budget=bname, power_source=key[0], speed_source=key[1], reference="MA x MA", **pr))
                    m = STORED.get(key)
                    if bname == PRIMARY and m and (d, s, bname, m, "MA") in stored_pairs.index:
                        sp = stored_pairs.loc[(d, s, bname, m, "MA")]
                        checks.append(dict(direction=d, split=s, budget=bname, method=f"paired {m} - MA", stored=float(sp.ci_high),
                                           recomputed=pr["ci_high"], equal=bool(np.isclose(pr["ci_high"], sp.ci_high, rtol=1e-12))))
                # post hoc sensitivity: without the test flight whose telemetry a training flight repeats
                if s == "source_test" and dup_test in set(f):
                    keep = f != dup_test
                    for ps, _ in POWER:
                        for vs, _ in SPEED:
                            ser = fm[(ps, vs)].drop(dup_test)
                            sens.append(dict(direction=d, split=s, budget=bname, power_source=ps, speed_source=vs,
                                             flights_without=int(ser.size), mae_all_m=float(fm[(ps, vs)].mean()),
                                             mae_without_m=float(ser.mean()), origins_dropped=int((~keep).sum())))
    mat = pd.DataFrame(rows)
    chk = pd.DataFrame(checks)
    assert chk.equal.all(), chk[~chk.equal]
    mat.to_csv(OUT / "matrix.csv", index=False)
    pd.DataFrame(prs).to_csv(OUT / "paired_vs_ma.csv", index=False)
    chk.to_csv(OUT / "stored_cell_checks.csv", index=False)
    sv = pd.DataFrame(sens)
    if len(sv):
        sv["relative_change"] = sv.mae_without_m / sv.mae_all_m - 1
    sv.to_csv(OUT / "without_duplicate.csv", index=False)

    # shares of the MA-to-best reduction
    sh = []
    allst = pd.read_csv(R74 / "local_budget_metrics.csv")
    allst = allst[allst.subset == "all_origins"]
    for (d, s, bname), g in mat.groupby(["direction", "split", "budget"]):
        c = g.set_index(["power_source", "speed_source"]).mae_m
        ma, speed_only, power_only = c[("MA", "MA")], c[("MA", "TCN")], c[("TCN", "MA")]
        fc = c[[k for k in c.index if "recorded" not in k]]
        best_matrix_key = fc.idxmin()
        st = allst[(allst.direction == d) & (allst.split == s) & (allst.budget == bname) & allst.method.isin(FORECAST_METHODS)]
        best_stored = st.loc[st.mae.idxmin()]
        # MA speed -> Speed-TCN in every forecast power row; MA power -> Power-TCN in every forecast speed column
        speed_gain = {ps: c[(ps, "MA")] - c[(ps, "TCN")] for ps, _ in POWER[:3]}
        power_gain = {vs: c[("MA", vs)] - c[("TCN", vs)] for vs, _ in SPEED[:4]}
        sh.append(dict(direction=d, split=s, budget=bname, ma_m=ma, ma_power_speed_tcn_m=speed_only, power_tcn_ma_speed_m=power_only,
                       speed_alone_relative=speed_only / ma - 1, power_alone_relative=power_only / ma - 1,
                       best_matrix_cell=f"{best_matrix_key[0]} power x {best_matrix_key[1]} speed", best_matrix_m=float(fc.min()),
                       best_stored_method=best_stored.method, best_stored_m=float(best_stored.mae),
                       share_speed_alone_of_best_matrix=(ma - speed_only) / (ma - fc.min()),
                       share_power_alone_of_best_matrix=(ma - power_only) / (ma - fc.min()),
                       share_speed_alone_of_best_stored=(ma - speed_only) / (ma - best_stored.mae),
                       share_power_alone_of_best_stored=(ma - power_only) / (ma - best_stored.mae),
                       power_tcn_recorded_speed_m=c[("TCN", "recorded")], recorded_power_speed_tcn_m=c[("recorded", "TCN")],
                       speed_dominates_at_ma=bool(ma - speed_only > ma - power_only),
                       min_speed_gain_over_power_rows_m=float(min(speed_gain.values())),
                       max_power_gain_over_speed_columns_m=float(max(power_gain.values())),
                       speed_dominates_every_row_and_column=bool(min(speed_gain.values()) > max(power_gain.values()))))
    shares = pd.DataFrame(sh)
    shares.to_csv(OUT / "shares.csv", index=False)

    sizes = {s: fig_b(mat, s, "fig_B_validation" if s == "validation" else "fig_B_source_test") for s in SPLITS}

    prim = shares[shares.budget == PRIMARY].set_index(["direction", "split"])
    summary = dict(
        created_utc=utc_now(), stored_cells_checked=int((~chk.method.str.startswith("paired")).sum()),
        stored_pairs_checked=int(chk.method.str.startswith("paired").sum()), all_equal=bool(chk.equal.all()),
        post_hoc_cells_per_matrix=int((mat.provenance.str.startswith("post hoc")).sum() / mat.groupby(["direction", "split", "budget"]).ngroups),
        budgets={d: grid[d] for d in grid}, bootstrap=boot,
        primary={f"{d}|{s}": {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in prim.loc[(d, s)].items()}
                 for d, s in prim.index},
        speed_dominates_at_ma_every_budget_and_split=bool(shares.speed_dominates_at_ma.all()),
        speed_dominates_every_row_and_column_every_budget_and_split=bool(shares.speed_dominates_every_row_and_column.all()),
        figure_size_mm=sizes, duplicate_test_flight=dup_test,
        without_duplicate_max_abs_relative_change=float(sv.relative_change.abs().max()) if len(sv) else None,
        inputs={p.relative_to(PROJECT.parent).as_posix(): sha256(p) for p in
                (R74 / "budgets_lock.json", R74 / "local_budget_metrics.csv", R74 / "paired_primary_budget.csv", DUP)},
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("stored_cells_checked", "stored_pairs_checked", "all_equal",
                                              "speed_dominates_at_ma_every_budget_and_split",
                                              "speed_dominates_every_row_and_column_every_budget_and_split",
                                              "without_duplicate_max_abs_relative_change")}))


def fig_b(mat, split, name):
    """One heatmap per training dataset (stacked) at the primary budget; log colour scale shared by both panels; values printed;
    a star marks a post hoc cell; the recorded x recorded cell is the truth (0, grey)."""
    from matplotlib.ticker import FixedLocator, ScalarFormatter
    sub = mat[(mat.split == split) & (mat.budget == PRIMARY)]
    pos = sub[sub.mae_m > 0].mae_m
    norm = LogNorm(vmin=pos.min() / 1.15, vmax=pos.max() * 1.15)
    cmap = LinearSegmentedColormap.from_list("r1_blue", FS.RAMP)
    fig, axes = plt.subplots(2, 1, figsize=(FS.ART_W, 92 / 25.4), constrained_layout=True)
    for ax, d in zip(axes, E74.DIRECTIONS):
        g = sub[sub.direction == d].set_index(["power_source", "speed_source"])
        z = np.array([[g.loc[(ps, vs), "mae_m"] for vs, _ in SPEED] for ps, _ in POWER])
        im = ax.imshow(np.ma.masked_equal(z, 0.0), cmap=cmap, norm=norm, aspect="auto")
        ax.set_facecolor("#efefef")
        ax.grid(False, which="major")
        for i, (ps, _) in enumerate(POWER):
            for j, (vs, _) in enumerate(SPEED):
                val = z[i, j]
                post = g.loc[(ps, vs), "provenance"].startswith("post hoc")
                if val == 0:
                    txt, col = "0", FS.INK
                else:
                    col = FS.ink_on(cmap(norm(val)))
                    txt = (f"{val:.1f}" if val < 100 else f"{val:.0f}") + ("*" if post else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=FS.SMALL, color=col)
        last = d == E74.DIRECTIONS[-1]
        ax.set_xticks(range(len(SPEED)), [l for _, l in SPEED] if last else [""] * len(SPEED), fontsize=FS.SMALL)
        ax.set_yticks(range(len(POWER)), [l for _, l in POWER], fontsize=FS.SMALL)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks(np.arange(-.5, len(SPEED)), minor=True)
        ax.set_yticks(np.arange(-.5, len(POWER)), minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=1.5)
        ax.tick_params(which="minor", length=0)
        ax.set_title(DIRL[d], loc="left", fontsize=FS.SMALL, color=FS.INK)
        ax.set_ylabel("Power source", fontsize=FS.SMALL, color=FS.INK2)
        if last:
            ax.set_xlabel("Speed source", fontsize=FS.SMALL, color=FS.INK2)
    cb = fig.colorbar(im, ax=list(axes), shrink=0.8, pad=0.02, aspect=30)
    ticks = [t for t in (2, 5, 10, 20, 50, 100, 200) if norm.vmin <= t <= norm.vmax]
    cb.ax.yaxis.set_major_locator(FixedLocator(ticks))
    cb.ax.yaxis.set_major_formatter(ScalarFormatter())
    cb.ax.yaxis.set_minor_locator(FixedLocator([]))
    cb.set_label("Distance MAE (m), log scale", fontsize=FS.SMALL, color=FS.INK2)
    cb.ax.tick_params(labelsize=FS.SMALL)
    size = FS.save(fig, OUT / name)
    plt.close(fig)
    return size


if __name__ == "__main__":
    main()
