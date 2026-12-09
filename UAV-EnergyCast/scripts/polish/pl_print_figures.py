"""Article figures at their printed width (7 Dec 2026; acceptance criterion D, lettering of the article figures).

The article (Paper_JINT_refocused/build_paper.py) prints a figure at its native size when it is narrower than the 130.7-mm text
width and reduces it to the text width otherwise. Figs. 1, 2, 3, 5 and 6 of the 38-page article were drawn 171-174 mm wide
(scripts/final/fp_figures.py), so their 8-pt lettering was printed at about 6 pt (4.9 pt for the smallest label). This script draws
them again at the printed width, with the style, data, wording and names of the final-manuscript figures:
  - the two conceptual diagrams are laid out within 124 mm: same boxes, text and visual grammar; the drawn UAV, battery and speed
    icons are left out, and the forecaster variants are written at 8 pt instead of 6.5 pt;
  - the three plots are 123 mm wide: split names on two lines, long panel titles and y labels wrapped, one y label for panels that
    share it, fewer ticks on the 2 x 2 log axes, legends in two or three columns;
  - Fig. 4, the refocus-phase forest plot (130 mm, printed at that size, lettering 7.5 and 7 pt), is drawn by its own function with
    every letter at 8 pt (PW_fold_forest).
Plotted values are not touched. scripts/final/fp_figures.py, scripts/v6/exp68_figures.py and the files of figures/final are
historical artifacts (reproducibility/smart_city_initial_manifest.json): they are imported or left as they are, never edited or
overwritten.

Usage:  python -E -s -X utf8 scripts/polish/pl_print_figures.py [names ...]      (default: all five)
Output: figures/print_width/PW_<name>.{png,pdf,svg}; figures/print_width/figure_manifest.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "final"))
import _fppath  # noqa: E402,F401
import fp_figures as FP  # noqa: E402  (final-manuscript figures: names, styles, relabelling; imported, never edited)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energycast_final.common import PROJECT, utc_now  # noqa: E402

G, F = FP.G, FP.F
C, INK2, DIRL = FP.C, FP.INK2, FP.DIRL
OUT = PROJECT / "figures" / "print_width"
MANIFEST: list[dict] = []
TEXTWIDTH_MM = 130.7                       # Paper_JINT_refocused/build_paper.py: narrower figures are printed at native size
ART_W, ARTICLE_MAX_MM = 123 / 25.4, 130.5  # plot width (inches); largest saved width accepted (with the margins of savefig)
SPLIT_WRAP = {"source validation": "source\nvalidation", "source test": "source\ntest", "other-dataset test": "other-dataset\ntest"}


def save(fig, name, title, kind, sources, origin, note="", caption=None, tight=True):
    """Relabel and check as fp_figures.save does, refuse a figure wider than the text width, write PW_<name> and a manifest row.
    tight=False keeps the figure's own size (a figure laid out to its printed size, as the refocus-phase forest plot)."""
    F.letter_panels(fig)
    FP.relabel_and_check(fig)
    fig.canvas.draw()
    if tight:
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        w_mm, h_mm = (bb.width + .2) * 25.4, (bb.height + .2) * 25.4
    else:
        w_mm, h_mm = fig.get_size_inches() * 25.4
    if w_mm > ARTICLE_MAX_MM:
        plt.close(fig)
        raise ValueError(f"PW_{name}: {w_mm:.1f} mm is wider than the article text width; it would be printed below 8 pt")
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"PW_{name}"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), bbox_inches="tight" if tight else None, facecolor="white",
                    dpi=300 if ext == "png" else None)
    plt.close(fig)
    ok = w_mm <= F.MAX_W_MM + .5 and h_mm <= F.MAX_H_MM
    MANIFEST.append(dict(figure=f"PW_{name}", file=stem.name, title=title, kind=kind, status="CREATED", origin=origin, note=note,
                         **({"caption": caption} if caption is not None else {}),
                         caption_note=" ".join(getattr(fig, "_caption_notes", [])), width_mm=round(w_mm, 1), height_mm=round(h_mm, 1),
                         jint_size_ok=ok, printed_at_native_size=w_mm < TEXTWIDTH_MM, sources=";".join(F._rel(s) for s in sources),
                         source_sha256=";".join(F.sha(Path(s)) for s in sources), created_utc=utc_now()))


def article_layout(fig, axes, h_in, ncol, rect_bottom):
    """Printed width for a plot: split names on two lines, long titles and y labels wrapped, one y label for panels that share it,
    and the shared legend drawn again below with ncol columns. Plotted values are not touched."""
    fig.set_size_inches(ART_W, h_in)
    for lg in list(fig.legends):
        lg.remove()
    axs = list(np.ravel(axes))
    same_y = len(axs) > 1 and len({ax.get_ylabel() for ax in axs}) == 1
    for i, ax in enumerate(axs):
        labs = [t.get_text() for t in ax.get_xticklabels()]
        if labs and all(x in SPLIT_WRAP for x in labs):
            ax.set_xticks(ax.get_xticks(), [SPLIT_WRAP[x] for x in labs])
        yl = ax.get_ylabel()
        if same_y and i:
            ax.set_ylabel("")
        elif len(yl) > 30 and ", " in yl:
            a, b = yl.split(", ", 1)
            ax.set_ylabel(f"{a},\n{b}")
        t = ax.get_title(loc="left")
        if len(t) > 28 and " (" in t:
            ax.set_title(t.replace(" (", "\n(", 1), loc="left")
    G.legend_below(fig, axes, ncol=ncol, rect_bottom=rect_bottom)


def log_ticks(ax, axis, ticks):
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    t = [v for v in ticks if lo <= v <= hi]
    (ax.set_yticks if axis == "y" else ax.set_xticks)(t, [f"{v:g}" for v in t])
    ax.minorticks_off()


# ------------------------------------------------------------------ conceptual diagrams (fp_figures.fig_framework, fig_architectures)
def fig_framework():
    dk = G
    fig, ax = dk.dk_canvas(140, 110)
    # columns shared by both rows: window | forecaster | forecast | time or sum | distance or threshold
    win, fc, fo, op3, op4 = (0, 16), (19, 45), (48, 68.5), (71.5, 95), (98, 123)
    mid = lambda c: (c[0] + c[1]) / 2   # noqa: E731
    wid = lambda c: c[1] - c[0]          # noqa: E731
    ya = 84
    dk.dk_text(ax, 0, ya + 16.5, "(a) Power forecasting with constant speed (Power-CS, earlier stage)", ha="left", weight="bold")
    dk.dk_window(ax, win[0], ya - 2.5, wid(win), 5)
    dk.dk_text(ax, mid(win), ya - 7.6, "power,\n30 s at 1 Hz")
    dk.dk_flow(ax, (win[1], ya), (fc[0], ya))
    dk.dk_op(ax, mid(fc), ya, wid(fc), 12, "Power forecaster\n(frozen ensemble)")
    dk.dk_flow(ax, (fc[1], ya), (fo[0], ya))
    dk.dk_data(ax, mid(fo), ya, wid(fo), 7, G.P_HAT)
    dk.dk_flow(ax, (fo[1], ya), (op3[0], ya))
    dk.dk_op(ax, mid(op3), ya, wid(op3), 12, "Remaining time\n$\\hat{T}=3600\\,A(t)/\\overline{\\hat{P}}$")
    dk.dk_flow(ax, (op3[1], ya), (op4[0], ya))
    dk.dk_op(ax, mid(op4), ya, wid(op4), 12, "Distance\n$\\hat{T}\\times v(t)$")
    dk.dk_data(ax, mid(op4), ya + 15.5, 17, 9, "observed\nspeed $v(t)$")
    dk.dk_flow(ax, (mid(op4), ya + 11), (mid(op4), ya + 6), label="held constant", at=(mid(op4) - 1.5, ya + 8.5), ha="right")
    yb = ya - 36
    av = (mid(op3) + mid(op4)) / 2
    dk.dk_data(ax, av, ya - 17, 37, 13, "Available energy $A(t)$ [Wh]\n$=0.9B\\,-$ recorded spend\n$B$: declared 5, 10 or 20 Wh")
    dk.dk_flow(ax, (mid(op3), ya - 10.5), (mid(op3), ya - 6))
    dk.dk_flow(ax, (mid(op4), ya - 23.5), (mid(op4), yb + 9))
    dk.dk_text(ax, 0, ya - 17, "(b) Energy–motion forecasting (this article)", ha="left", weight="bold")
    dk.dk_window(ax, win[0], yb - 6, wid(win), 12, rows=5)
    dk.dk_text(ax, mid(win), yb - 11.1, "5 channels,\n30 s at 1 Hz")
    dk.dk_flow(ax, (win[1], yb), (fc[0], yb))
    dk.dk_op(ax, mid(fc), yb, wid(fc), 22, "", v6=True)
    dk.dk_text(ax, mid(fc), yb + 5.2, "Power and speed\nforecasters", weight="bold")
    dk.dk_text(ax, mid(fc), yb - 4.6, "independent,\nshared, adaptive,\nresidual")
    for dy, lab in ((5, G.P_HAT), (-5, G.V_HAT)):
        dk.dk_flow(ax, (fc[1], yb + dy), (fo[0], yb + dy))
        dk.dk_data(ax, mid(fo), yb + dy, wid(fo), 7, lab)
        dk.dk_flow(ax, (fo[1], yb + dy), (op3[0], yb + dy))
    dk.dk_op(ax, mid(op3), yb, wid(op3), 18, "Sum over 1–60 s\n$E(h)=\\Sigma\\hat{P}/3600$\n$D(h)=\\Sigma\\hat{v}$")
    dk.dk_flow(ax, (op3[1], yb), (op4[0], yb))
    dk.dk_op(ax, mid(op4), yb, wid(op4), 18, "Energy threshold:\nfirst second $k$\nwith $E_k\\geq A(t)$")
    yc, ys = yb - 25, yb - 13.5           # range boxes; branch line
    rw, rb = (63, 91), (93.5, 123)        # range within 60 s; range beyond 60 s
    dk.dk_flow(ax, (mid(op4), yb - 9), (mid(op4), ys), (mid(rw), ys), (mid(rw), yc + 6.5), label="crossing within 60 s",
               at=((mid(rw) + mid(op4)) / 2 + 3, ys + 1.6))
    dk.dk_flow(ax, (mid(op4), ys), (mid(op4), yc + 6.5), label="no crossing", at=(mid(op4) - 1.5, ys - 2.6), ha="right")
    dk.dk_data(ax, mid(rw), yc, wid(rw), 13, "Range within 60 s:\ncrossing time $\\tau$ and\ndistance $C$ (scored)")
    dk.dk_data(ax, mid(rb), yc, wid(rb), 13, "Range beyond 60 s:\nlabelled extrapolation\nor abstention", dashed=True)
    fig.canvas.draw()
    for i, items in enumerate(([("data", "data"), ("op", "operation")], [("v6", "forecasters compared")],
                               [("dashed", "extrapolated, not validated")], [("flow", "information flow")])):
        dk.dk_legend(fig, ax, 0, yb - 19 - 4.6 * i, items)
    dk.dk_fit(fig, ax)
    F.caption_note(fig, "CONCEPTUAL DIAGRAM")
    save(fig, "framework", "Constant-speed and energy-motion range pipelines", "conceptual", [],
         "scripts/polish/pl_print_figures.py (layout of fp_figures.fig_framework at the printed width)",
         "same content as FF_framework (remaining-time label 3600 A/mean P); 8-pt lettering at the printed width; icons left out")


def fig_architectures():
    dk = G
    fig, ax = dk.dk_canvas(140, 110)
    top = 100
    # input column: window with channel labels, label below; bus feeding every encoder
    wx, ww, wy = 4.5, 12.5, top - 25
    dk.dk_text(ax, 9.8, top - 3, "telemetry, 1 Hz")
    dk.dk_flow(ax, (wx + ww / 2, top - 5), (wx + ww / 2, wy + 15))
    dk.dk_window(ax, wx, wy, ww, 15, rows=5, labels=("$P$", "$v$", "$a$", "$v_z$", "$|a|$"))
    dk.dk_text(ax, wx + ww / 2, wy - 7, "30-s window,\n5 channels,\nnormalised\nper window")
    bus = 20
    enc = (22.5, 52)          # encoders and shared TCN
    exc = (55, 84)            # exchange box
    head = (87.5, 99)         # heads
    out = (102, 123)          # outputs
    mid = lambda c: (c[0] + c[1]) / 2   # noqa: E731
    wid = lambda c: c[1] - c[0]          # noqa: E731
    dk.dk_flow(ax, (wx + ww, wy + 7.5), (bus, wy + 7.5), head=False)
    ya = top - 11
    dk.dk_text(ax, enc[0], top + .5, "(a) CEM-Net: one shared encoder", ha="left", weight="bold")
    dk.dk_flow(ax, (bus, ya), (enc[0], ya))
    dk.dk_op(ax, mid(enc), ya, wid(enc), 16, "Shared causal TCN\n1×1 conv + 4 residual\nblocks, dilations\n1, 2, 4, 8; width 24")
    split = head[0] - 3
    dk.dk_flow(ax, (enc[1], ya), (split, ya), head=False, label="$z$, shared\nby both heads", at=((enc[1] + split) / 2, ya + .9),
               va="bottom")
    for dy, hd, o in ((5, "Power\nhead", G.P_HAT), (-5, "Speed\nhead", G.V_HAT)):
        dk.dk_flow(ax, (split, ya), (split, ya + dy), (head[0], ya + dy))
        dk.dk_op(ax, mid(head), ya + dy, wid(head), 8, hd)
        dk.dk_flow(ax, (head[1], ya + dy), (out[0], ya + dy))
        dk.dk_data(ax, mid(out), ya + dy, wid(out), 7, o)
    yb = ya - 39
    dk.dk_text(ax, enc[0], ya - 15, "(b) ACEM-Net: task-specific encoders with a regime-gated exchange", ha="left", weight="bold")
    rows = ((yb + 14, "Power TCN $E_P$\nwidth 23", "$z_P$", False), (yb, "Regime descriptor\nfrom the window", "$r_t$", True),
            (yb - 14, "Speed TCN $E_v$\nwidth 23", "$z_v$", False))
    for y, text, z, mark in rows:
        dk.dk_flow(ax, (bus, y), (enc[0], y))
        dk.dk_op(ax, mid(enc), y, wid(enc), 9.5, text, v6=mark)
        dk.dk_flow(ax, (enc[1], y), (exc[0], y), label=z, at=((enc[1] + exc[0]) / 2, y + .9), va="bottom")
    dk.dk_flow(ax, (bus, yb - 14), (bus, ya), head=False)
    dk.dk_op(ax, mid(exc), yb, wid(exc), 38, v6=True)
    dk.dk_text(ax, mid(exc), yb + 13.5, "Gated residual\nexchange", weight="bold")
    dk.dk_text(ax, mid(exc), yb - 3.5, "$g_P=\\sigma(G_P[z_P,z_v,r_t])$\n$\\tilde{z}_P=z_P+g_P\\odot F_{vP}(z_v)$\n\n"
                                        "$g_v=\\sigma(G_v[z_v,z_P,r_t])$\n$\\tilde{z}_v=z_v+g_v\\odot F_{Pv}(z_P)$", linespacing=1.35)
    for y, zt, hd, o in ((yb + 14, "$\\tilde{z}_P$", "Power\nhead", G.P_HAT), (yb - 14, "$\\tilde{z}_v$", "Speed\nhead", G.V_HAT)):
        dk.dk_flow(ax, (exc[1], y), (head[0], y), label=zt, at=((exc[1] + head[0]) / 2, y + .9), va="bottom")
        dk.dk_op(ax, mid(head), y, wid(head), 8, hd)
        dk.dk_flow(ax, (head[1], y), (out[0], y))
        dk.dk_data(ax, mid(out), y, wid(out), 7, o)
    fig.canvas.draw()
    dk.dk_legend(fig, ax, 0, yb - 25, [("data", "data"), ("op", "operation"), ("v6", "added in ACEM-Net"), ("flow", "information flow")])
    dk.dk_fit(fig, ax)
    F.caption_note(fig, "CONCEPTUAL DIAGRAM")
    save(fig, "architectures", "CEM-Net and ACEM-Net architectures", "conceptual", [],
         "scripts/polish/pl_print_figures.py (layout of fp_figures.fig_architectures at the printed width)",
         "same content as FF_architectures; 8-pt lettering at the printed width; icons left out")


# ------------------------------------------------------------------ plots (fp_figures.fig_comparisons, fig_local_budget; V6 fig05)
def fig_comparisons():
    """As fp_figures.fig_comparisons, at the printed width."""
    p = FP.FP / "all_horizon_results.csv"
    F.need(p)
    a = pd.read_csv(p)
    a = a[a.horizon_s == 60]
    fig, axes = plt.subplots(2, 2, figsize=(ART_W, 3.9), sharey=True)
    y = np.arange(len(FP.CMP_MODELS))[::-1]
    for r, (tgt, ref, q) in enumerate((("power_w", "Power-TCN", "Energy"), ("hspeed_mps", "Speed-TCN", "Path length"))):
        for c, d in enumerate(DIRL):
            ax = axes[r, c]
            for j, sp in enumerate(("validation", "source_test", "target_test")):
                lab, col, mk, filled = FP.SPLIT_STY[sp]
                b = a[(a.direction == d) & (a.target == tgt) & (a.split == sp)]
                assert b.origins.nunique() == 1, (d, tgt, sp)
                base = b[b.model == ref].cum_mae.iloc[0]
                xs = [b[b.model == m].cum_mae.iloc[0] / base for m in FP.CMP_MODELS]
                ax.scatter(xs, y + (1 - j) * .24, marker=mk, s=20, color=col, facecolor=col if filled else "white", edgecolor=col,
                           label=lab, zorder=3, linewidths=1)
            ax.axvline(1, color=INK2, lw=.8)
            ax.set_xscale("log")
            ax.set_xlim(0.15, 6)
            log_ticks(ax, "x", [0.2, 0.5, 1, 2, 5])
            ax.set_title(f"{q},\nt{DIRL[d][1:]}", loc="left")
            if r == 1:
                ax.set_xlabel("60-s MAE / MAE of the\nsingle-task TCN")
        axes[r, 0].set_yticks(y, [FP.STY[m][0] for m in FP.CMP_MODELS])
    F.caption_note(fig, "Ratio of macro-flight 60-s cumulative MAE to that of Power-TCN (energy) or Speed-TCN (path length) on the same origins; "
                        "log scale; values below 1 favour the model. Only source validation decided anything; test cohorts were exposed. Trained on "
                        "AMOVFLY the Residual TCN speed model is Speed-TCN (ratio 1).")
    G.legend_below(fig, axes, ncol=3, rect_bottom=.07)
    save(fig, "comparisons", "Shared, adaptive, residual and direct models against the single-task TCN", "result", [p],
         "scripts/polish/pl_print_figures.py (fp_figures.fig_comparisons at the printed width)")


def fig_local_budget():
    """As fp_figures.fig_local_budget, at the printed width."""
    p, bp = FP.R74 / "local_budget_metrics.csv", FP.R74 / "budgets_lock.json"
    F.need(p, bp)
    m = pd.read_csv(p)
    m = m[(m.budget == "q0.5") & (m.subset == "all_origins")]
    budgets = json.loads(bp.read_text(encoding="utf-8"))["budgets"]
    methods = [("MA", "Source-selected MA", C["orange"], "o"), ("Power_CS", "Power-TCN, constant speed", C["blue"], "s"),
               ("D_plus_L", "Independent energy–motion", C["aqua"], "^"), ("ACEM_Net", "ACEM-Net", C["magenta"], "D"),
               ("RES_local", "Residual TCN", C["green"], "P"), ("D_power_oracle_speed", "Power-TCN + recorded speed (oracle)", INK2, "x")]
    splits = ["validation", "source_test", "target_test"]
    fig, axes = plt.subplots(1, 2, figsize=(ART_W, 2.7))
    for ax, d in zip(axes, DIRL):
        for j, (key, lab, col, mk) in enumerate(methods):
            for i, sp in enumerate(splits):
                q = m[(m.direction == d) & (m.split == sp) & (m.method == key)]
                assert len(q) == 1, (d, sp, key)
                x = i + (j - (len(methods) - 1) / 2) * .12
                ax.scatter(x, q.mae.iloc[0], color=col, marker=mk, s=20, facecolor=col if sp != "target_test" or mk == "x" else "white",
                           edgecolor=col, label=lab, zorder=3, linewidths=1)
        ax.set_xticks(range(len(splits)), ["source validation", "source test", "other-dataset test"])
        ax.set_yscale("log")
        yt = [v for v in (1, 2, 3, 5, 10, 20, 30, 50, 100) if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]]
        ax.set_yticks(yt, [str(v) for v in yt])
        ax.minorticks_off()
        ax.set_ylabel("Local threshold-distance\nMAE (m)")
        ax.set_title(f"{DIRL[d]}\n({float(budgets[d]['source_relative']['0.5']):.2f} Wh allowance)", loc="left")
    F.caption_note(fig, "Primary allowance: half the median recorded 60-s energy of the source training windows; all eligible origins; "
                        "macro-flight MAE, log scale. Open markers: the other dataset's (exposed) test flights. The oracle is not deployable.")
    article_layout(fig, axes, h_in=2.7, ncol=2, rect_bottom=.21)
    save(fig, "local_budget", "Local energy-budget threshold distance", "result", [p, bp],
         "scripts/polish/pl_print_figures.py (fp_figures.fig_local_budget at the printed width)")


def fig_range():
    """The frozen V6 fig05 (called, as fp_figures.run_v6 does), laid out at the printed width before it is saved."""
    G.ENT.clear()
    G.ENT.update(FP.ENT)

    def _save(fig, _fid, _name, title, kind, sources, note=""):
        article_layout(fig, fig.axes, h_in=2.6, ncol=2, rect_bottom=.25)
        save(fig, "range_task_c", title.split(" (EXP")[0], kind, sources,
             "scripts/polish/pl_print_figures.py (frozen scripts/v6/exp68_figures.py fig05 at the printed width)", note)
    G.save = _save
    G.FIGS[5]()


def fig_fold_forest():
    """The refocus-phase forest plot (scripts/refocus/rf02_figures.py forest(), called, not edited) with every letter at 8 pt
    instead of 7.5 and 7 pt; same size (130 mm, its printed width), data and caption. rf02's style is applied inside an rc_context,
    so it does not leak into the other figures; its own save is replaced, so figures/refocus is not written."""
    import importlib
    from matplotlib.text import Text
    sys.path.insert(0, str(HERE.parent / "refocus"))
    with plt.rc_context():
        RF = importlib.import_module("rf02_figures")
        plt.rcParams.update({k: 8 for k in ("font.size", "axes.titlesize", "axes.labelsize", "legend.fontsize", "xtick.labelsize",
                                            "ytick.labelsize")})
        RF.PT = 8

        def _save(fig, _name, title, caption, sources, note=""):
            for t in fig.findobj(Text):
                if t.get_text() and t.get_fontsize() < 8:
                    t.set_fontsize(8)
            # the legend panel: at 8 pt the legend text reaches the right edge; move the legend left to keep it 1 mm inside the
            # figure (the note below it fits and stays clear of panel g)
            fig.canvas.draw()
            rend = fig.canvas.get_renderer()
            lax = next(a for a in fig.axes if a.get_legend() is not None)
            lg = lax.get_legend()
            over = lg.get_window_extent(rend).x1 - (fig.bbox.x1 - fig.dpi / 25.4)
            if over > 0:
                x0, y0 = lg.get_bbox_to_anchor().transformed(lax.transAxes.inverted()).p0
                lg.set_bbox_to_anchor((x0 - over / lax.bbox.width, y0), transform=lax.transAxes)
            assert all(t.get_window_extent(rend).x1 <= fig.bbox.x1 for t in lax.texts), "forest-plot note outside the figure"
            save(fig, "fold_forest", title, "result", sources,
                 "scripts/polish/pl_print_figures.py (scripts/refocus/rf02_figures.py forest() with 8-pt lettering)", note,
                 caption=caption, tight=False)
        RF.save_plot = _save
        RF.forest()


FIGURES = {"framework": fig_framework, "architectures": fig_architectures, "comparisons": fig_comparisons,
           "fold_forest": fig_fold_forest, "local_budget": fig_local_budget, "range_task_c": fig_range}


def main(names):
    for name in names or list(FIGURES):
        FIGURES[name]()
        print("created", f"PW_{name}", flush=True)
    man = OUT / "figure_manifest.csv"
    old = pd.read_csv(man) if man.exists() else pd.DataFrame()
    new = pd.DataFrame(MANIFEST)
    if len(old):
        old = old[~old.figure.isin(new.figure)]
    pd.concat([old, new], ignore_index=True).to_csv(man, index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
