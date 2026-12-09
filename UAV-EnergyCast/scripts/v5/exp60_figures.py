"""V5 publication figures with a figure-to-artifact traceability manifest.

Every result figure is drawn only from result files written by the experiment scripts; the manifest
records each figure's source files and their SHA-256. Conceptual diagrams are labelled CONCEPTUAL in
the figure and in the manifest. A figure whose sources are missing is skipped and listed as
NOT_AVAILABLE (never drawn from placeholders).

Usage:  python exp60_figures.py [figure ids ...]      (default: all)
Output: figures/v5/FigNN_<name>.{png,pdf,svg}, figures/v5/figure_manifest.csv
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import _v5path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch   # noqa: E402

from energycast_v5.common import PROJECT, RESULTS, utc_now   # noqa: E402

OUT = PROJECT / "figures/v5"
CK = PROJECT / "checkpoints/v5"
DIRS = dict(E51="EXP51_motion_audit", E52="EXP52_speed_forecasting", E53="EXP53_joint_energy_motion", E54="EXP54_multi_task_ablation", E55="EXP55_trajectory_range",
            E56="EXP56_joint_uncertainty", E57="EXP57_generalization", E58="EXP58_mission_decisions", E59="EXP59_cpu_application",
            QA="EXP59_cpu_application/application_qa")
HORIZONS = [1, 5, 10, 30, 60]
DIRECTION_LABEL = {"AMOVFLY_to_M100D": "AMOVFLY → M100D", "M100D_to_AMOVFLY": "M100D → AMOVFLY"}
SPLIT_LABEL = {"source_test": "source test", "target_test": "target test (exposed)", "validation": "source validation", "calibration": "calibration"}

# Categorical slots (light mode, reference palette), fixed order; colour follows the method entity in every figure.
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac", green="#008a17", violet="#6a4ce2", red="#ec4647")
# JINT artwork rules (author guidelines read 4 Dec 2026): large-format single-column width 174 mm, height <= 234 mm,
# Helvetica/Arial lettering at 8-12 pt final size, lines >= 0.3 pt, no titles or captions inside the artwork.
FIG_W, MAX_W_MM, MAX_H_MM, SMALL = 174 / 25.4, 174.0, 234.0, 8
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
ENTITY = {   # model key -> (label, colour, marker)
    "C_EXP24_StandardTCN": ("V4 EXP24 TCN (frozen)", C["blue"], "s"), "EXP19_frozen": ("V4 EXP19 (frozen)", C["blue"], "s"),
    "B_SelectedMA_power": ("Moving average", C["orange"], "o"), "SelectedMA_power": ("Moving average", C["orange"], "o"),
    "D_power_only": ("Single-task TCN (D)", C["aqua"], "^"), "E_speed_only": ("Single-task TCN (E)", C["aqua"], "^"),
    "J": ("Joint CEM-Net (J)", C["yellow"], "D"),
    "H_power_member": ("Param.-matched pair (H)", C["violet"], "v"), "H_speed_member": ("Param.-matched pair (H)", C["violet"], "v"),
    "EXP52_Persistence": ("Constant speed (V4)", C["blue"], "s"), "EXP52_best_simple": ("Best simple speed (S*)", C["orange"], "o"),
    "EXP52_learned_candidate": ("EXP52 learned (L)", C["green"], "P"),
}
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": SMALL, "axes.titlesize": SMALL, "axes.labelsize": SMALL,
                     "legend.fontsize": SMALL, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "lines.linewidth": 1.6, "lines.markersize": 4.5,
                     "savefig.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none"})
MANIFEST: list[dict] = []


def src(key, *parts) -> Path:
    return RESULTS / DIRS[key] / Path(*parts)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rel(p) -> str:
    p = Path(p)
    return str(p.relative_to(PROJECT)) if p.is_relative_to(PROJECT) else str(p)


def need(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("; ".join(missing))


def caption_note(fig, text):
    """Explanatory text that belongs in the manuscript caption, not inside the artwork (JINT rule)."""
    fig._caption_notes = getattr(fig, "_caption_notes", []) + [text]


def letter_panels(fig):
    """JINT: panels are lettered (a), (b), ... in reading order; the caption describes them."""
    axs = [a for a in fig.axes if a.get_title(loc="left") or a.get_title()]
    if len(axs) < 2:
        return
    for i, a in enumerate(axs):
        loc = "left" if a.get_title(loc="left") else "center"
        t = a.get_title(loc=loc)
        if not t.startswith("("):
            a.set_title(f"({chr(97 + i)}) {t}", loc=loc)


def save(fig, fid, name, title, kind, sources, note=""):
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"Fig{fid:02d}_{name}"
    letter_panels(fig)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())          # savefig crops to this box plus 0.1 in padding per side
    w_mm, h_mm = (bb.width + .2) * 25.4, (bb.height + .2) * 25.4
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    size_ok = w_mm <= MAX_W_MM + 0.5 and h_mm <= MAX_H_MM
    if not size_ok:
        print(f"WARN Fig{fid:02d}: {w_mm:.0f} x {h_mm:.0f} mm exceeds the JINT limit ({MAX_W_MM:.0f} x {MAX_H_MM:.0f} mm)", flush=True)
    MANIFEST.append(dict(figure=f"Fig{fid:02d}", file=stem.name, title=title, kind=kind, status="CREATED", note=note,
                         caption_note=" ".join(getattr(fig, "_caption_notes", [])), width_mm=round(w_mm, 1),
                         height_mm=round(h_mm, 1), jint_size_ok=size_ok,
                         sources=";".join(_rel(s) for s in sources),
                         source_sha256=";".join(sha(Path(s)) for s in sources), created_utc=utc_now()))


def gates53():
    p = src("E53", "gates_C_D.json")
    return json.loads(p.read_text(encoding="utf-8")), p


def j_name(g, d):
    return g["directions"][d]["joint_selected"]


# ---------------------------------------------------------------- conceptual diagrams
def box(ax, xy, w, h, text, fc="#f4f6f8", ec=INK2, fs=SMALL, bold=False):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=.8))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=.8, color=INK2))


def fig01():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.7))
    for ax, title, steps, tint in (
            (axes[0], "V4 (frozen)", ["Observed power\n30 s history", "Power forecast\n(EXP19 / EXP24)", "Energy E(h)\n= Σ$\\hat{P}$/3600",
                                      "Remaining time\nA / mean $\\hat{P}$", "Distance = time ×\nconstant observed speed"], C["blue"]),
            (axes[1], "V5 (this study)", ["Power + motion\n30 s history", "Power and speed\nforecasts (joint or single-task)",
                                          "E(h) = Σ$\\hat{P}$/3600\nD(h) = Σ$\\hat{v}$", "Threshold crossing\nwithin 60 s (validated)",
                                          "Beyond 60 s: labelled\nextrapolation / abstain"], C["yellow"])):
        ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(-.06, 1)
        ax.set_title(title, loc="left", weight="bold")
        for i, s in enumerate(steps):
            y = .82 - i * .19
            box(ax, (.08, y - .07), .84, .14, s, fc="white", ec=tint)
            if i:
                arrow(ax, (.5, y + .12 + .0), (.5, y + .075))
    caption_note(fig, "CONCEPTUAL DIAGRAM — not a result")
    save(fig, 1, "v4_vs_v5_methodology", "V4 versus V5 methodology", "conceptual", [], "drawn from the locked V4/V5 protocols")


def fig02():
    fig, ax = plt.subplots(figsize=(FIG_W, 2.6))
    ax.set_axis_off(); ax.set_xlim(-.02, 1.0); ax.set_ylim(0, 1)
    box(ax, (.0, .26), .165, .48, "Window t−29…t\npower, h-speed,\nh-accel, v-speed,\n|accel|\n(per-window\nnormalisation)", fc="white", ec=INK2)
    box(ax, (.21, .25), .25, .50, "Shared causal\nTCN encoder\n1×1 conv + 4 residual\nblocks (kernel 3,\ndilations 1,2,4,8)\nwidth 24, dropout 0.1",
        fc="#fff5dc", ec=C["yellow"])
    box(ax, (.52, .58), .17, .22, "Power head\n$\\hat{P}$(t+1…t+60)", fc="white", ec=C["yellow"])
    box(ax, (.52, .20), .17, .22, "Speed head\n$\\hat{v}$(t+1…t+60)", fc="white", ec=C["yellow"])
    box(ax, (.75, .58), .23, .22, "Energy E(h) = Σ$\\hat{P}$/3600\nh ∈ {1,5,10,30,60} s", fc="white", ec=INK2)
    box(ax, (.75, .20), .23, .22, "Path length D(h) = Σ$\\hat{v}$\nthreshold crossing ≤ 60 s", fc="white", ec=INK2)
    for a, b in (((.16, .5), (.21, .5)), ((.46, .6), (.52, .69)), ((.46, .4), (.52, .31)), ((.69, .69), (.75, .69)), ((.69, .31), (.75, .31))):
        arrow(ax, a, b)
    ax.text(.335, .14, "Loss: λP·MSE(P) + λv·MSE(v) + λE·MSE(E) + λD·MSE(D), each scaled by source-train sd", ha="center", fontsize=SMALL, color=INK2)
    caption_note(fig, "CONCEPTUAL DIAGRAM — controls D/E (single-task) and H (parameter-matched pair) use the same encoder per task")
    save(fig, 2, "cem_net_architecture", "Causal energy–motion architecture", "conceptual", [], "architecture from configs/v5/EXP53_54_joint_energy_motion.json")


# ---------------------------------------------------------------- data
def fig03():
    s1, s2 = src("E51", "flight_motion_statistics.csv"), src("E51", "motion_eligibility_manifest.csv")
    need(s1, s2)
    st, mf = pd.read_csv(s1), pd.read_csv(s2)
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.5))
    handles = []
    for ds, col in (("AMOVFLY", C["blue"]), ("M100D", C["orange"])):
        x = np.sort(st[st.dataset == ds].hspeed_mean.dropna().to_numpy())
        h, = axes[0].step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=col, label=f"{ds} ({len(x)} flights)")
        handles.append(h)
        y = np.sort(st[st.dataset == ds].hover_run_fraction.dropna().to_numpy())
        axes[1].step(y, np.arange(1, len(y) + 1) / len(y), where="post", color=col, label=ds)
    axes[0].set(xlabel="Mean horizontal ground speed per flight (m/s)", ylabel="Cumulative share of flights")
    axes[1].set(xlabel="Hover-run fraction per flight", ylabel="Cumulative share of flights")
    t = mf[mf.task == "joint_task"].pivot_table(index="split", columns="dataset", values="origins", aggfunc="sum")
    short = {"train": "Train", "validation": "Val.", "calibration": "Cal.", "test": "Test"}
    order = [s for s in short if s in t.index]
    x = np.arange(len(order))
    for i, (ds, col) in enumerate((("AMOVFLY", C["blue"]), ("M100D", C["orange"]))):
        if ds in t:
            axes[2].bar(x + (i - .5) * .38, t.loc[order, ds], width=.36, color=col, label=ds, edgecolor="white", linewidth=1)
    axes[2].set_xticks(x, [short[s] for s in order]); axes[2].set(xlabel="Split", ylabel="Joint-task origins", yscale="log")
    for ax, lab in zip(axes, "abc"):
        ax.set_title(f"({lab})", loc="left")
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .09, 1, 1))
    save(fig, 3, "motion_data_availability", "Motion data availability", "result", [s1, s2])


def horizon_figure(fid, name, title, target, metric, ylabel, models):
    s = src("E53", "metrics_macro_flight.csv")
    need(s)
    g, gp = gates53()
    m = pd.read_csv(s)
    m = m[(m.member == "ensemble") & (m.target == target)]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.4), sharex=True)
    handles = {}
    for r, d in enumerate(DIRECTION_LABEL):
        for c, split in enumerate(("source_test", "target_test")):
            ax = axes[r, c]
            for key in models:
                model = j_name(g, d) if key == "J" else key
                x = m[(m.direction == d) & (m.split == split) & (m.model == model)].sort_values("horizon_s")
                if x.empty:
                    continue
                lab, col, mk = ENTITY[key]
                h, = ax.plot(x.horizon_s, x[metric], color=col, marker=mk, label=lab, markeredgecolor="white", markeredgewidth=.6)
                handles[lab] = h
            ax.set_xscale("log"); ax.set_xticks(HORIZONS, [str(h) for h in HORIZONS]); ax.minorticks_off()
            ax.set_title(f"({'abcd'[2 * r + c]}) {DIRECTION_LABEL[d]} · {SPLIT_LABEL[split]}", loc="left")
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 1:
                ax.set_xlabel("Forecast horizon (s)")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .1, 1, 1))
    save(fig, fid, name, title, "result", [s, gp], "macro-flight mean of per-flight MAE; 3-seed ensembles; target-test cohorts were exposed in V4")


def fig04():
    horizon_figure(4, "power_error_horizons", "Power forecasting error at five horizons", "power_w", "m_end_mae", "Power MAE at t+h (W)",
                   ["C_EXP24_StandardTCN", "B_SelectedMA_power", "D_power_only", "H_power_member", "J"])


def fig05():
    horizon_figure(5, "speed_error_horizons", "Speed forecasting error at five horizons", "hspeed_mps", "m_end_mae", "Speed MAE at t+h (m/s)",
                   ["EXP52_Persistence", "EXP52_best_simple", "EXP52_learned_candidate", "E_speed_only", "H_speed_member", "J"])


def fig06():
    horizon_figure(6, "cumulative_energy_error", "Cumulative-energy errors", "power_w", "m_cum_mae", "Cumulative energy MAE (Wh)",
                   ["C_EXP24_StandardTCN", "B_SelectedMA_power", "D_power_only", "H_power_member", "J"])


def fig07():
    horizon_figure(7, "cumulative_distance_error", "Cumulative-distance errors", "hspeed_mps", "m_cum_mae", "Cumulative path-length MAE (m)",
                   ["EXP52_Persistence", "EXP52_best_simple", "EXP52_learned_candidate", "E_speed_only", "H_speed_member", "J"])


def forest(ax, rows, label_col="label"):
    y = np.arange(len(rows))[::-1]
    for yi, (_, r) in zip(y, rows.iterrows()):
        col = C["aqua"] if r.ci95_high < 0 else C["red"] if r.ci95_low > 0 else NEUTRAL
        ax.plot([100 * r.ci95_low / r.reference_mean, 100 * r.ci95_high / r.reference_mean], [yi, yi], color=col, lw=1.6, solid_capstyle="round")
        ax.plot(100 * r.difference / r.reference_mean, yi, "o", color=col, markeredgecolor="white", markeredgewidth=.6)
    ax.axvline(0, color=INK2, lw=.8)
    ax.set_yticks(y, rows[label_col]); ax.grid(axis="y", visible=False)


def fig08():
    s = src("E53", "paired_flight_bootstrap.csv")
    need(s)
    b = pd.read_csv(s)
    b = b[(b.family == "primary") & b.split.isin(["validation", "source_test", "target_test"])].copy()
    rows = [(d, sp) for d in DIRECTION_LABEL for sp in ("validation", "source_test", "target_test")]
    ylab = [f"{DIRECTION_LABEL[d]} · {SPLIT_LABEL[sp]}" for d, sp in rows]
    comps = list(dict.fromkeys(b.comparison))
    nc = 2
    nr = int(np.ceil(len(comps) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(FIG_W, 1.0 + 1.7 * nr), sharey=True, squeeze=False)
    for ax, cmp in zip(axes.ravel(), comps):
        r = b[b.comparison == cmp]
        for yi, (d, sp) in enumerate(rows):
            q = r[(r.direction == d) & (r.split == sp)]
            if q.empty:
                continue
            q = q.iloc[0]
            col = C["aqua"] if q.ci95_high < 0 else C["red"] if q.ci95_low > 0 else NEUTRAL
            ax.plot([100 * q.ci95_low / q.reference_mean, 100 * q.ci95_high / q.reference_mean], [yi, yi], color=col, lw=1.8, solid_capstyle="round")
            ax.plot(100 * q.difference / q.reference_mean, yi, "o", color=col, markeredgecolor="white", markeredgewidth=.6)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_yticks(range(len(rows)), ylab); ax.grid(axis="y", visible=False)
        qty = "60-s path length" if "distance" in r.metric.iloc[0] else "60-s energy"
        ax.set_title(f"J vs {r.reference.iloc[0].replace('_', ' ')}", loc="left")
        ax.set_xlabel(f"Δ MAE vs reference, {qty} (%)")
    for ax in axes.ravel()[len(comps):]:
        ax.set_axis_off()
    axes[0, 0].invert_yaxis()
    caption_note(fig, "Point: mean paired difference over flights / reference mean. Bar: flight-bootstrap 95% CI. Teal: CI < 0 (joint better); "
             "red: CI > 0 (joint worse); grey: inconclusive. Validation rows decide Gates C/D; target-test cohorts were exposed in V4.")
    fig.tight_layout(rect=(0, .03, 1, 1))
    save(fig, 8, "shared_vs_independent", "Independent versus shared multi-task comparison", "result", [s])


def fig09():
    s = src("E54", "ablation_table_60s.csv")
    need(s)
    a = pd.read_csv(s)
    a = a[a.split == "source_test"]
    order = ["D_power_only", "E_speed_only", "H_power_member", "H_speed_member", "F_joint_pointwise", "G_joint_integrated", "G_no_energy_loss",
             "G_no_distance_loss", "G_capacity_matched", "E_without_power_input", "D_without_motion_input"]
    assert set(a.model) <= set(order), f"Fig09: models not placed: {set(a.model) - set(order)}"
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.1), sharey=True)    # shared rows: one model per row in both panels
    for ax, col, lab in ((axes[0], "energy_mae_wh_60s", "60-s energy MAE (Wh)"), (axes[1], "distance_mae_m_60s", "60-s path-length MAE (m)")):
        for d, mk, colr in (("AMOVFLY_to_M100D", "o", C["blue"]), ("M100D_to_AMOVFLY", "s", C["orange"])):
            x = a[(a.direction == d) & a[col].notna()].set_index("model").reindex(order).dropna(subset=[col])
            ax.plot(x[col], [order.index(i) for i in x.index], mk, color=colr, label=DIRECTION_LABEL[d], markeredgecolor="white")
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [o.replace("_", " ") for o in order])
    axes[0].set_ylim(len(order) - .5, -.5)                               # first model on top (set once: the y axis is shared)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .08, 1, 1))
    save(fig, 9, "integrated_loss_ablation", "Integrated-loss and input ablations (source test)", "result", [s], "3-seed ensembles; macro-flight")


def fig10():
    s = src("E54", "task_gradient_interaction.csv")
    need(s)
    t = pd.read_csv(s)
    # Every run in the table is drawn: a missing training log or a check count that differs from the table stops the figure.
    vals, paths = [], []
    for _, r in t.iterrows():
        p = CK / "EXP53_joint_energy_motion" / r.direction / f"{r.tag}_training.csv"
        need(p)
        x = pd.read_csv(p).grad_cosine.dropna()
        assert len(x) == r.checks, f"Fig10: {r.tag} has {len(x)} cosine checks, table says {r.checks}"
        vals.append(pd.DataFrame(dict(direction=r.direction, job=r.job, cos=x.to_numpy())))
        paths.append(p)
    v = pd.concat(vals)
    jobs = list(dict.fromkeys(t.job))
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.4), sharey=True, sharex=True)
    for ax, d in zip(axes, DIRECTION_LABEL):
        data = [v[(v.direction == d) & (v.job == j)].cos.to_numpy() for j in jobs]
        ax.boxplot(data, positions=range(len(jobs)), vert=False, whis=(0, 100), widths=.55, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor="#d6e6f8", edgecolor=C["blue"], linewidth=.8), whiskerprops=dict(color=C["blue"], linewidth=.8),
                   capprops=dict(color=C["blue"], linewidth=.8), medianprops=dict(color=INK, linewidth=1.2))
        for i, x in enumerate(data):
            ax.plot(x.mean(), i, "o", color=INK, markersize=3.5, markeredgecolor="white", markeredgewidth=.5)
            n_runs = int(((t.direction == d) & (t.job == jobs[i])).sum())
            ax.annotate(f"{100 * (x < 0).mean():.0f}% < 0 · {n_runs} runs", (x.max(), i), xytext=(4, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=SMALL - 1, color=INK2)
        ax.axvline(0, color=INK2, lw=.8); ax.set_title(DIRECTION_LABEL[d], loc="left")
        ax.set_xlabel("Cosine of power and speed loss gradients\non the shared encoder"); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(jobs)), [j.replace("_", " ") for j in jobs])
    axes[0].set_ylim(len(jobs) - .5, -.5)
    axes[0].set_xlim(right=float(v.cos.max()) + .75)                     # room for the annotations after each whisker
    axes[0].set_xticks([-.5, 0, .5, 1])                                  # a cosine never exceeds 1
    caption_note(fig, "Box: interquartile range of all validation checks of all runs of a model; whiskers: minimum and maximum; line: median; "
                 "dot: mean. Right: share of checks with a negative cosine and number of runs.")
    fig.tight_layout()
    save(fig, 10, "task_gradient_interaction", "Joint task-gradient analysis", "result", [s] + paths,
         "fixed 512-window source-train probe at each validation check")


# ---------------------------------------------------------------- range
COMBO = {"1": ("V4: EXP19 + constant speed", C["blue"], "s"), "2": ("MA power + constant speed", C["orange"], "o"),
         "3": ("MA power + forecast speed", C["orange"], "P"), "5": ("Single-task D + E", C["aqua"], "^"), "5b": ("Param.-matched H", C["violet"], "v"),
         "6": ("Joint CEM-Net J", C["yellow"], "D"), "4": ("EXP19 + learned speed L", C["green"], "X"), "4b": ("EXP24 TCN + learned speed L", C["green"], "h"),
         "8a": ("Oracle power + constant speed", NEUTRAL, "o"), "8b": ("J power + oracle speed", NEUTRAL, "^"), "8c": ("Oracle power + oracle speed", INK2, "s"),
         "GE_v5": ("Gate E V5 arm (D + forecast speed)", C["magenta"], "*"), "GE_ref": ("Gate E reference (D + constant speed)", C["red"], "p")}


def fig11():
    s = src("E55", "per_origin_tasks_B_C_D.csv.gz")
    need(s)
    d = pd.read_csv(s)
    d = d[(d.budget_wh == 10) & (d.split == "source_test") & d.crossed60_obs & d.combo.isin(["1", "GE_v5"])]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.2), sharex=True, sharey=True)
    for ax, dr in zip(axes, DIRECTION_LABEL):
        x = d[d.direction == dr]
        ns = {cb: int((x.combo == cb).sum()) for cb in ("1", "GE_v5")}
        assert len(set(ns.values())) == 1, f"Fig11: methods scored on different origins {ns}"
        for cb, size in (("1", 9), ("GE_v5", 16)):
            y = x[x.combo == cb]
            lab, col, mk = COMBO[cb]
            ax.scatter(y.dist_tau60_obs, y.dist_tau60_hat, s=size, color=col, marker=mk, alpha=.6, linewidths=0, label=lab)
        lim = [0, max(1.0, float(np.nanmax(x[["dist_tau60_obs", "dist_tau60_hat"]].to_numpy())) if len(x) else 1.0)]
        ax.plot(lim, lim, color=INK2, lw=.8, ls="--")
        ax.set_title(f"{DIRECTION_LABEL[dr]} · source test · 10 Wh · {ns['1']} origins", loc="left")
        ax.set_xlabel("Observed path length to crossing (m)")
    axes[0].set_ylabel("Predicted path length to crossing (m)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.01), markerscale=1.6)
    caption_note(fig, "Origins whose observed crossing of the simulated available energy occurs within 60 s. When no crossing is predicted within "
             "60 s, the prediction is the forecast path length at 60 s (horizon-censored).")
    fig.tight_layout(rect=(0, .07, 1, 1))
    save(fig, 11, "conditional_range_estimation", "Conditional remaining-range estimation within 60 s", "result", [s])


def range_dot(fid, name, title, task, metric, xlabel, combos, note=""):
    s = src("E55", "metrics_macro_flight.csv")
    need(s)
    m = pd.read_csv(s)
    m = m[(m.task == task) & (m.budget_wh == 10)]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 1.0 + .24 * len(combos)), sharey=True)
    for ax, dr in zip(axes, DIRECTION_LABEL):
        for k, (split, off) in enumerate((("source_test", -.15), ("target_test", .15))):
            x = m[(m.direction == dr) & (m.split == split)].set_index("combo")
            for i, cb in enumerate(combos):
                if cb in x.index and pd.notna(x.loc[cb, metric]):
                    lab, col, mk = COMBO[cb]
                    ax.plot(x.loc[cb, metric], i + off, mk, color=col, markerfacecolor=col if k == 0 else "white", markeredgecolor=col)
        ax.set_yticks(range(len(combos)), [COMBO[c][0] for c in combos]); ax.grid(axis="y", visible=False)
        ax.set_title(DIRECTION_LABEL[dr] + " · 10 Wh", loc="left"); ax.set_xlabel(xlabel)
    axes[0].invert_yaxis()          # shared y: invert once
    caption_note(fig, "Filled: source test · open: target test (exposed cohort). " + note)
    fig.tight_layout()
    save(fig, fid, name, title, "result", [s])


def fig12():
    range_dot(12, "v4_vs_v5_range_error", "V4 versus V5 range error (Task C)", "C_distance_m", "mae", "Path length to crossing, MAE (m)",
              ["1", "2", "3", "4", "4b", "5", "5b", "6", "GE_ref", "GE_v5"], "Macro-flight MAE over all scorable origins; without a crossing within 60 s, the path length to 60 s is scored.")


def fig13():
    range_dot(13, "oracle_vs_deployable", "Oracle versus deployable velocity forecasting (Task C)", "C_distance_m", "mae",
              "Path length to crossing, MAE (m)", ["1", "8a", "6", "8b", "8c"], "Oracle rows use recorded future values: diagnostic, never deployable.")


def fig16():
    range_dot(16, "range_overestimation", "Range overestimation (Task C)", "C_distance_m", "over_rate", "Share of origins overestimated\n(predicted > observed path length)",
              ["1", "2", "3", "4", "4b", "5", "5b", "6", "GE_ref", "GE_v5"], "Overestimation = optimistic range.")


def fig14():
    s = src("E56", "range_interval_metrics.csv")
    need(s)
    r = pd.read_csv(s)
    r = r[(r.budget_wh == 10) & (r.level == .9) & (r.unit == "anchor") & r.split.isin(["source_test", "target_test"])]
    methods = list(dict.fromkeys(r.method))
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 1.0 + .3 * len(methods)), sharey=True)
    for ax, dr in zip(axes, DIRECTION_LABEL):
        for k, (split, off) in enumerate((("source_test", -.15), ("target_test", .15))):
            x = r[(r.direction == dr) & (r.split == split)].set_index("method")
            for i, mth in enumerate(methods):
                if mth in x.index and pd.notna(x.loc[mth, "coverage_macro_flight"]):
                    q = x.loc[mth]
                    col = C["blue"] if mth.startswith("V4") else C["yellow"] if "paired" in mth else C["aqua"] if "predicted" in mth else C["violet"] if "direct" in mth else C["orange"]
                    ax.plot([q.coverage_macro_ci95_low, q.coverage_macro_ci95_high], [i + off] * 2, color=col, lw=1.4)
                    ax.plot(q.coverage_macro_flight, i + off, "o", color=col, markerfacecolor=col if k == 0 else "white")
        ax.axvline(.9, color=INK2, ls="--", lw=.8); ax.axvline(.85, color=GRID, lw=.8)
        ax.set_yticks(range(len(methods)), [m.replace("_", " ") for m in methods]); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1.02); ax.set_title(DIRECTION_LABEL[dr], loc="left"); ax.set_xlabel("Empirical coverage (macro-flight)")
    axes[0].invert_yaxis()
    caption_note(fig, "90% intervals, 10 Wh budget, one anchor origin per flight. Filled: source test · open: target test. Bars: flight-bootstrap "
             "95% CI. Dashed: nominal 0.90; grey: V4 criterion 0.85.")
    fig.tight_layout()
    save(fig, 14, "range_coverage", "Range-interval coverage comparison", "result", [s])


def fig15():
    s = src("E56", "range_interval_metrics.csv")
    need(s)
    r = pd.read_csv(s)
    r = r[(r.budget_wh == 10) & (r.unit == "anchor") & (r.split == "source_test")]
    # identity: colour = method family, line style = absolute (solid) or prediction-scaled (dashed); never colour alone
    style = {"V4_EXP19_transformed_observed_speed": ("V4 (EXP19, constant speed)", C["blue"], "s", "-"),
             "transformed_energy_observed_speed": ("Transformed energy, observed speed", C["orange"], "o", "-"),
             "transformed_energy_predicted_speed": ("Transformed energy, forecast speed", C["aqua"], "^", "-"),
             "paired_residual_scenarios": ("Paired residual scenarios", C["yellow"], "D", "-"),
             "direct_one_anchor_absolute": ("Direct, one anchor, absolute", C["violet"], "o", "-"),
             "direct_one_anchor_prediction_scaled": ("Direct, one anchor, scaled", C["violet"], "o", "--"),
             "direct_all_windows_blocked_absolute": ("Direct, all windows, absolute", C["magenta"], "v", "-"),
             "direct_all_windows_blocked_prediction_scaled": ("Direct, all windows, scaled", C["magenta"], "v", "--")}
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 4.0), sharey=True)
    for ax, dr in zip(axes, DIRECTION_LABEL):
        x = r[r.direction == dr]
        for mth, (lab, col, mk, ls) in style.items():
            g = x[x.method == mth].sort_values("level")
            if not len(g) or g.coverage_macro_flight.isna().all():
                continue
            ax.plot(g.normalized_width, g.coverage_macro_flight, marker=mk, ls=ls, color=col, label=lab, lw=1)
        ax.axhline(.9, color=INK2, ls="--", lw=.8); ax.axhline(.8, color=GRID, ls="--", lw=.8)
        ax.set_title(DIRECTION_LABEL[dr] + " · source test · 10 Wh", loc="left"); ax.set_xlabel("Interval width / median observed path length")
    axes[0].set_ylabel("Empirical coverage")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=SMALL, ncol=2, loc="lower center", bbox_to_anchor=(.5, 0))
    caption_note(fig, "Each line joins the 80%, 90% and 95% intervals of one method; dashed horizontal line: 90% nominal level.")
    fig.tight_layout(rect=(0, .25, 1, 1))
    save(fig, 15, "coverage_width_tradeoff", "Coverage-versus-width trade-off (80%, 90% and 95%)", "result", [s])


# ---------------------------------------------------------------- generalisation, missions, CPU
def fig17():
    s = src("E57", "fold_summary.csv")
    need(s)
    f = pd.read_csv(s)
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.8), sharey=True)
    cross = f.fold.str.startswith("cross")
    y = np.arange(len(f))
    names = [("Cross: " + n.split(": ", 1)[1].replace("_to_", " → ")) if n.startswith("cross") else n.replace("_", " ") for n in f.fold]
    for ax, (col, lab, thr, title) in zip(axes, (("J_over_E_distance", "J / E 60-s path-length MAE", .95, "Path length"),
                                                 ("J_over_D_energy", "J / D 60-s energy MAE", 1.05, "Energy"))):
        ax.plot(f.loc[~cross, col], y[~cross], "D", color=C["yellow"], markeredgecolor="white", label="LOUO / LOSO fold")
        ax.plot(f.loc[cross, col], y[cross], "D", color="white", markeredgecolor=C["yellow"], mew=1.2, label="cross-dataset (exposed, descriptive)")
        ax.axvline(1, color=INK2, lw=.8); ax.axvline(thr, color=INK2, ls="--", lw=.8)
        ax.set_yticks(y, names); ax.set_xlabel(lab); ax.grid(axis="y", visible=False); ax.set_title(title, loc="left")
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=SMALL, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.01))
    caption_note(fig, "Ratios < 1 favour the joint model. Gate G1 (folds): distance ratio < 1 and energy ratio ≤ 1.05 (dashed) in ≥ 6 of 8 folds.\n"
             "Cross-dataset rows are compared with the Gate C1/D1 thresholds (0.95 and 1.05, dashed).")
    fig.tight_layout(rect=(0, .08, 1, 1))
    save(fig, 17, "cross_domain_generalization", "Cross-domain generalization (LOUO, LOSO, cross-dataset)", "result", [s])


def fig18():
    s = src("E58", "primary_mission_summary.csv")
    need(s)
    p = pd.read_csv(s)
    p = p[(p.route == "R_continuation") & (p.mapping == "primary_V4_matched")]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    # fixed method colours (V4 blue, statistical orange, independent aqua, joint yellow); V5 arm green, uncertainty violet; V4 controls neutral
    # the V5 arm keeps its range-figure identity (magenta star: D + forecast speed)
    pol_col = dict(V4_frozen=C["blue"], MovingAverage=C["orange"], Independent=C["aqua"], Joint_CEM_Net=C["yellow"], V5_method=C["magenta"],
                   Uncertainty_aware=C["violet"])
    names = dict(V4_frozen="V4 (frozen)", CurrentPower_ConstantSpeed="Current power, constant speed", MovingAverage="Moving average",
                 Independent="Independent D + E", Joint_CEM_Net="Joint CEM-Net J", V5_method="V5 (D + forecast speed)", Nearest="Nearest",
                 Random="Random", HighestBattery="Highest battery")
    offset = dict(V4_frozen=(-5, -12, "right"), CurrentPower_ConstantSpeed=(6, -11, "left"), V5_method=(-6, -11, "right"),
                  Independent=(6, -11, "left"), Joint_CEM_Net=(5, 4, "left"), HighestBattery=(-5, 5, "right"))
    for _, r in p.iterrows():
        col = pol_col.get(r.policy, NEUTRAL)
        x, y = r.reserve_violation_rate_evaluable, r.completion_rate_all
        ax.plot(x, y, "*" if r.policy == "V5_method" else "o", color=col, markeredgecolor="white", ms=12 if r.policy == "V5_method" else 6)
        dx, dy, ha = offset.get(r.policy, (5, 3, "left"))
        ax.annotate(names.get(r.policy, r.policy.replace("_", " ")), (x, y), fontsize=SMALL, xytext=(dx, dy), textcoords="offset points", ha=ha)
    ax.set(xlabel="Reserve-violation rate among truth-evaluable assignments", ylabel="Completion rate, all requests")
    caption_note(fig, "Simulated primary missions, continuation route, V4-matched mapping; recorded power and motion are the truth.")
    fig.tight_layout()
    save(fig, 18, "mission_tradeoffs", "Mission decision trade-offs", "result", [s])


def fig19():
    s = src("E59", "throughput_summary.csv")
    need(s)
    t = pd.read_csv(s)
    cols = dict(V4_frozen=C["blue"], Statistical=C["orange"], Independent_neural=C["aqua"], Joint_CEM_Net=C["yellow"], Joint_uncertainty=C["violet"],
                Complete_V5_mission=C["green"])
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.6))
    for p, g in t.groupby("pipeline"):
        g = g.sort_values("agents")
        axes[0].plot(g.agents, g.total_ms_p95, "-o", color=cols.get(p, NEUTRAL), label=p.replace("CEM_Net", "CEM-Net").replace("_", " "))
        axes[1].plot(g.agents, g.throughput_agent_forecasts_per_s, "-o", color=cols.get(p, NEUTRAL))
    axes[0].axhline(1000, color=INK2, ls="--", lw=.8)
    axes[0].set(xlabel="Virtual UAVs per tick", ylabel="p95 tick processing (ms)", yscale="log", title="Processing time per tick")
    axes[1].set(xlabel="Virtual UAVs per tick", ylabel="Agent forecasts per second", title="Throughput")
    for ax in axes:
        ax.set_xticks(sorted(t.agents.unique()))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.01))
    caption_note(fig, "Single CPU thread, existing development computer. Dashed: 1-s update deadline.")
    fig.tight_layout(rect=(0, .13, 1, 1))
    save(fig, 19, "cpu_latency_scalability", "CPU latency and scalability", "result", [s])


def fig20():
    allshots = sorted(src("QA").glob("screenshot_*.png")) if src("QA").exists() else []
    if not allshots:
        raise FileNotFoundError("no application screenshots")
    # one view per function (power, motion, range, allocation, 20-UAV monitoring, gates) rather than the first six captures,
    # which repeat the power/range views; the 20-UAV frame keeps its own processing-time label (deadline missed in the QA run)
    pick = {"01": "Power forecast", "02": "Ground-speed forecast", "04": "Range estimates", "06": "Fleet schematic and Return-to-Home",
            "08": "Twenty-UAV replay", "09": "Gate decisions"}
    shots = [p for p in allshots if p.stem.split("_")[1] in pick]
    assert len(shots) == len(pick), [p.name for p in shots]
    n = len(shots)
    fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 3.6))
    for ax, p in zip(axes.ravel(), shots):
        ax.imshow(plt.imread(p)); ax.set_axis_off(); ax.set_title(pick[p.stem.split("_")[1]], fontsize=SMALL)
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    fig.tight_layout()
    save(fig, 20, "application_screenshots", "Actual Smart City prototype screenshots", "screenshot", shots[:n], "captured from the running local application")


FIGS = {1: fig01, 2: fig02, 3: fig03, 4: fig04, 5: fig05, 6: fig06, 7: fig07, 8: fig08, 9: fig09, 10: fig10, 11: fig11, 12: fig12,
        13: fig13, 14: fig14, 15: fig15, 16: fig16, 17: fig17, 18: fig18, 19: fig19, 20: fig20}


def main(ids):
    for i in ids:
        try:
            FIGS[i]()
        except FileNotFoundError as e:
            MANIFEST.append(dict(figure=f"Fig{i:02d}", file="", title=FIGS[i].__name__, kind="", status="NOT_AVAILABLE", note=str(e)[:300],
                                 sources="", source_sha256="", created_utc=utc_now()))
    man = OUT / "figure_manifest.csv"
    old = pd.read_csv(man) if man.exists() else pd.DataFrame()
    new = pd.DataFrame(MANIFEST)
    if len(old):
        old = old[~old.figure.isin(new.figure)]
    pd.concat([old, new], ignore_index=True).sort_values("figure").to_csv(man, index=False)
    print(new[["figure", "status", "note"]].to_string(index=False))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or list(FIGS))
