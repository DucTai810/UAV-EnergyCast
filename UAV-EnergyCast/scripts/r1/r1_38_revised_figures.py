"""R1, answers of the authors at stop G, part 1 (9 Dec 2026), item 12: Figs. 1 and 5 of the article drawn again; no value changes.

Fig. 1 (conceptual diagram). The stored diagram (figures/print_width/PW_framework, relabelled by r1_28) draws the historical budget
(A(t) = 0.9B - recorded spend, B = 5, 10 or 20 Wh), a remaining time 3600 A / mean power, and two boxes labelled "Range within
60 s" and "Range beyond 60 s: labelled extrapolation". The article's primary task is the local allowance (configs/final/
EXP74_local_budget_range.json): A(t) = B_local, declared afresh at every origin, the crossing time tau is the first time at which
the summed forecast energy reaches A(t) (linear within the second), and without a crossing within 60 s tau = 60 and the threshold
distance C is the 60-s path length (horizon-truncated, also scored). This drawing shows exactly that, with the article's terms:
  (a) constant speed: a power forecast is summed to energy, tau is its crossing time and C = v(t) tau;
  (b) energy-motion forecasting: power and speed are forecast and summed, C is the forecast path length up to tau;
  both outcomes of the threshold (crossing within 60 s, no crossing) are scored; nothing is extrapolated, so the dashed
  "extrapolated, not validated" box and its legend entry are gone. Same layout, boxes, arrows and 8-pt lettering as PW_framework.

Fig. 5 (fold forest plot). The stored plot (figures/print_width/PW_fold_forest, relabelled by r1_28) shows in panel (d) ACEM-Net
against the fold's moving average (path length), which the article does not discuss, while Section 6.3 and Table 4 compare
Speed-TCN with the fold's moving average, which was not plotted. Panel (d) is replaced by that comparison, read from the stored
post hoc file results/EXP95_polish_fold_ma_retabulation/fold_speedtcn_vs_ma_60s.csv (the source of Table 4's Speed/MA column),
and the panels are ordered as the text reads them: (a) Speed-TCN - constant speed, (b) Speed-TCN - fold MA, (c) CEM-Net -
Speed-TCN, (d) ACEM-Net - Speed-TCN (path length, m); (e) Power-TCN - fold MA, (f) CEM-Net - Power-TCN, (g) ACEM-Net - Power-TCN
(cumulative energy, Wh). The other six panels read results/EXP87_refocus_fold_matrix/fold_comparisons_60s.csv exactly as
scripts/refocus/rf02_figures.forest does. ACEM-Net against the fold's moving average stays in Online Resource 1 (fold tables).

Every plotted estimate and interval is written to fold_forest_values.csv and compared with its stored row (exact equality).
Drawing helpers are imported, not edited: scripts/polish/pl_print_figures.py (save, 8-pt style, diagram primitives) and
scripts/refocus/rf02_figures.py (forest-plot colours and fold order). Stored figures and their folders are not written.
No model is fitted and no stored result is rewritten (R2, R3).

Output: results/R1_revised_figures/R1G_framework.{pdf,svg,png}, R1G_fold_forest.{pdf,svg,png}, fold_forest_values.csv,
figure_manifest.csv.
Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_38_revised_figures.py
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "results" / "R1_revised_figures"
sys.path.insert(0, str(PROJECT / "scripts" / "polish"))
import pl_print_figures as PW  # noqa: E402  (save, style and diagram primitives; imported, never edited)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402

G, F = PW.G, PW.F
FOLDM = PROJECT / "results" / "EXP87_refocus_fold_matrix" / "fold_comparisons_60s.csv"
FOLDMA = PROJECT / "results" / "EXP95_polish_fold_ma_retabulation" / "fold_speedtcn_vs_ma_60s.csv"
PANELS = [  # (letter, file, study prefix (EXP87 only), candidate, reference, metric, title)
    ("a", "EXP87", "EXP57", "E_speed_only", "Persistence", "distance_mae_m_60s", "Speed-TCN\n− constant speed"),
    ("b", "EXP95", None, "E_speed_only", "SelectedMA_speed", "distance_mae_m_60s", "Speed-TCN\n− fold MA"),
    ("c", "EXP87", "EXP57", "J", "E_speed_only", "distance_mae_m_60s", "CEM-Net\n− Speed-TCN"),
    ("d", "EXP87", "EXP62", "ACEM_G", "E_speed_only", "distance_mae_m_60s", "ACEM-Net\n− Speed-TCN"),
    ("e", "EXP87", "EXP57", "D_power_only", "SelectedMA_power", "energy_mae_wh_60s", "Power-TCN\n− fold MA"),
    ("f", "EXP87", "EXP57", "J", "D_power_only", "energy_mae_wh_60s", "CEM-Net\n− Power-TCN"),
    ("g", "EXP87", "EXP62", "ACEM_G", "D_power_only", "energy_mae_wh_60s", "ACEM-Net\n− Power-TCN"),
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------- Fig. 1
def fig_framework_local():
    dk = G
    fig, ax = dk.dk_canvas(140, 110)
    win, fc, fo, op3, op4 = (0, 16), (19, 45), (48, 68.5), (71.5, 95), (98, 123)      # as PW_framework
    mid = lambda c: (c[0] + c[1]) / 2   # noqa: E731
    wid = lambda c: c[1] - c[0]          # noqa: E731
    ya = 84
    dk.dk_text(ax, 0, ya + 16.5, "(a) Power forecasting with constant speed (reference)", ha="left", weight="bold")
    dk.dk_window(ax, win[0], ya - 2.5, wid(win), 5)
    dk.dk_text(ax, mid(win), ya - 7.6, "power,\n30 s at 1 Hz")
    dk.dk_flow(ax, (win[1], ya), (fc[0], ya))
    dk.dk_op(ax, mid(fc), ya, wid(fc), 12, "Power\nforecaster")
    dk.dk_flow(ax, (fc[1], ya), (fo[0], ya))
    dk.dk_data(ax, mid(fo), ya, wid(fo), 7, G.P_HAT)
    dk.dk_flow(ax, (fo[1], ya), (op3[0], ya))
    dk.dk_op(ax, mid(op3), ya, wid(op3), 12, "Crossing time $\\tau$:\nfirst time with\n$\\Sigma\\hat{P}/3600\\geq A(t)$")
    dk.dk_flow(ax, (op3[1], ya), (op4[0], ya))
    dk.dk_op(ax, mid(op4), ya, wid(op4), 12, "Threshold\ndistance\n$C=v(t)\\,\\tau$")
    dk.dk_data(ax, mid(op4), ya + 15.5, 17, 9, "observed\nspeed $v(t)$")
    dk.dk_flow(ax, (mid(op4), ya + 11), (mid(op4), ya + 6), label="held constant", at=(mid(op4) - 1.5, ya + 8.5), ha="right")
    yb = ya - 36
    av = (mid(op3) + mid(op4)) / 2
    dk.dk_data(ax, av, ya - 17, 37, 13, "Local allowance $A(t)$ [Wh]\ndeclared afresh at each\norigin (primary task)")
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
    dk.dk_op(ax, mid(op4), yb, wid(op4), 18, "Crossing time $\\tau$:\nfirst time with\n$E\\geq A(t)$")
    yc, ys = yb - 25, yb - 13.5           # outcome boxes; branch line (as PW_framework)
    rw, rb = (63, 91), (93.5, 123)        # crossing within 60 s; no crossing
    dk.dk_flow(ax, (mid(op4), yb - 9), (mid(op4), ys), (mid(rw), ys), (mid(rw), yc + 6.5), label="crossing within 60 s",
               at=((mid(rw) + mid(op4)) / 2 + 3, ys + 1.6))
    dk.dk_flow(ax, (mid(op4), ys), (mid(op4), yc + 6.5), label="no crossing", at=(mid(op4) - 1.5, ys - 2.6), ha="right")
    dk.dk_data(ax, mid(rw), yc, wid(rw), 13, "Threshold distance\n$C=D(\\tau)$\n(scored)")
    dk.dk_data(ax, mid(rb), yc, wid(rb), 13, "$\\tau=60$, $C=D(60)$\n(horizon-truncated,\nscored)")
    fig.canvas.draw()
    for i, items in enumerate(([("data", "data"), ("op", "operation")], [("v6", "forecasters compared")],
                               [("flow", "information flow")])):
        dk.dk_legend(fig, ax, 0, yb - 19 - 4.6 * i, items)
    dk.dk_fit(fig, ax)
    F.caption_note(fig, "CONCEPTUAL DIAGRAM")
    texts = [t.get_text() for t in fig.findobj(Text) if t.get_text()]
    assert not any("Range" in s or "range" in s or "extrapolat" in s or "0.9B" in s or "Available energy" in s for s in texts), texts
    PW.save(fig, "framework", "Constant-speed and energy-motion pipelines for the threshold distance (local allowance)", "conceptual",
            [PROJECT / "configs" / "final" / "EXP74_local_budget_range.json"],
            "scripts/r1/r1_38_revised_figures.py (layout of pl_print_figures.fig_framework; local allowance)",
            "answers at stop G, part 1, item 12: local allowance of the primary task, no 'Range' label, no extrapolation box")


# ------------------------------------------------------------------------------------------------------------- Fig. 5
def fig_fold_forest_panels():
    """rf02_figures.forest with the panels of the text; its style is applied inside an rc_context, as pl_print_figures does."""
    sys.path.insert(0, str(PROJECT / "scripts" / "refocus"))
    values = []
    with plt.rc_context():
        RF = importlib.import_module("rf02_figures")
        plt.rcParams.update({k: 8 for k in ("font.size", "axes.titlesize", "axes.labelsize", "legend.fontsize", "xtick.labelsize",
                                            "ytick.labelsize")})
        d87 = pd.read_csv(FOLDM)
        d87 = d87[d87.subset == "all"]
        d95 = pd.read_csv(FOLDMA)
        fig, axs = plt.subplots(2, 4, figsize=(RF.TEXT_W_MM / 25.4, 108 / 25.4), sharey=True)
        y = np.array([0, 1, 2, 3.6, 4.6, 5.6, 6.6, 7.6])
        n = d87[(d87.model == "E_speed_only") & (d87.reference == "Persistence")].set_index("fold").n_flights
        labels = [f"{f.split('_', 1)[1]} ({int(n[f])})" for f in RF.FOLDS]
        counts = {}
        for ax, (k, src, study, cand, ref, metric, title) in zip(axs.flat, PANELS):
            if src == "EXP87":
                x = d87[d87.study.str.startswith(study) & (d87.model == cand) & (d87.reference == ref) & (d87.metric == metric)]
                path = FOLDM
            else:
                x = d95[(d95.model == cand) & (d95.reference == ref) & (d95.metric == metric)]
                path = FOLDMA
            x = x.set_index("fold").loc[RF.FOLDS]
            assert len(x) == 8 and x.index.is_unique
            below, above = x.ci95_high < 0, x.ci95_low > 0
            counts[k] = dict(below=int(below.sum()), above=int(above.sum()), includes=int((~below & ~above).sum()))
            for yi, (fold, r), b, a in zip(y, x.iterrows(), below, above):
                col = RF.BLUE if b else RF.ORANGE if a else RF.NEUTRAL
                ax.plot([r.ci95_low, r.ci95_high], [yi, yi], color=col, lw=1.3, solid_capstyle="butt")
                ax.plot([r.difference], [yi], marker="o" if b else "s" if a else "o", ms=4.2, color=col,
                        mfc=col if (a or b) else "white", mew=1.1, zorder=3)
                values.append(dict(panel=k, title=title.replace("\n", " "), fold=fold, candidate=cand, reference=ref, metric=metric,
                                   difference=r.difference, ci95_low=r.ci95_low, ci95_high=r.ci95_high,
                                   ci_side="below zero" if b else "above zero" if a else "includes zero",
                                   source_file=path.relative_to(PROJECT).as_posix()))
            ax.axvline(0, color=RF.INK, lw=.8, zorder=1)
            ax.axhline(2.8, color=RF.GRID, lw=.8)
            lo, hi = min(x.ci95_low.min(), 0), max(x.ci95_high.max(), 0)
            pad = .08 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_title(f"({k}) {title}", loc="left", fontsize=8, pad=3)
            ax.set_xlabel("Difference (m)" if "distance" in metric else "Difference (Wh)", labelpad=1.5)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", length=2, pad=1.5)
            ax.locator_params(axis="x", nbins=4)
        axs[0, 0].set_yticks(y, labels)
        axs[1, 0].set_yticks(y, labels)
        axs[0, 0].invert_yaxis()
        for ax in (axs[0, 0], axs[1, 0]):
            ax.text(-0.86, 1.0, "LOUO", transform=ax.get_yaxis_transform(), fontsize=8, fontweight="bold", va="center", ha="center",
                    rotation=90)
            ax.text(-0.86, 5.6, "LOSO", transform=ax.get_yaxis_transform(), fontsize=8, fontweight="bold", va="center", ha="center",
                    rotation=90)
        leg = axs[1, 3]
        leg.axis("off")
        handles = [Line2D([], [], color=RF.BLUE, marker="o", mfc=RF.BLUE, lw=1.3, ms=4.2, label="CI below zero\n(favours candidate)"),
                   Line2D([], [], color=RF.ORANGE, marker="s", mfc=RF.ORANGE, lw=1.3, ms=4.2, label="CI above zero\n(favours reference)"),
                   Line2D([], [], color=RF.NEUTRAL, marker="o", mfc="white", lw=1.3, ms=4.2, label="CI includes zero")]
        leg.legend(handles=handles, loc="upper left", bbox_to_anchor=(-.3, 1.0), frameon=False, handlelength=1.4, borderaxespad=0,
                   labelspacing=1.0, handletextpad=.5)
        leg.text(-.3, .02, "MA: moving average\nselected on the fold's\nvalidation flights", fontsize=8, color=RF.INK2,
                 transform=leg.transAxes, va="bottom")
        fig.subplots_adjust(left=.165, right=.985, top=.92, bottom=.09, wspace=.28, hspace=.62)
        for t in fig.findobj(Text):
            if t.get_text() and t.get_fontsize() < 8:
                t.set_fontsize(8)
        # as pl_print_figures.fig_fold_forest: keep the legend 1 mm inside the figure at 8 pt
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        lg = leg.get_legend()
        over = lg.get_window_extent(rend).x1 - (fig.bbox.x1 - fig.dpi / 25.4)
        if over > 0:
            x0, y0 = lg.get_bbox_to_anchor().transformed(leg.transAxes.inverted()).p0
            lg.set_bbox_to_anchor((x0 - over / leg.bbox.width, y0), transform=leg.transAxes)
        fig.canvas.draw()
        assert all(t.get_window_extent(rend).x1 <= fig.bbox.x1 for t in leg.texts), "forest-plot note outside the figure"
        undrawn = {id(lab) for a in fig.axes for tk, lab in zip(a.get_xticks(), a.get_xticklabels())
                   if not min(a.get_xlim()) <= tk <= max(a.get_xlim())}      # tick labels beyond the axis limits are not drawn
        outside = [(t.get_text(), round(t.get_window_extent(rend).x0, 1), round(t.get_window_extent(rend).x1, 1))
                   for t in fig.findobj(Text) if t.get_text() and t.get_visible() and id(t) not in undrawn
                   and (t.get_window_extent(rend).x1 > fig.bbox.x1 + .5 or t.get_window_extent(rend).x0 < fig.bbox.x0 - .5)]
        assert not outside, f"text outside the figure ({fig.bbox.x0}, {fig.bbox.x1}): {outside}"
        PW.save(fig, "fold_forest", "LOUO and LOSO forest plot (panels of the text)", "result", [FOLDM, FOLDMA],
                "scripts/r1/r1_38_revised_figures.py (rf02_figures.forest with panel (d) replaced by Speed-TCN - fold MA, EXP95)",
                json.dumps(counts), caption="", tight=False)
    return values, counts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PW.OUT = OUT
    PW.MANIFEST.clear()
    fig_framework_local()
    values, counts = fig_fold_forest_panels()
    assert len(PW.MANIFEST) == 2
    # every plotted value equals its stored row
    v = pd.DataFrame(values)
    d87 = pd.read_csv(FOLDM)
    d87 = d87[d87.subset == "all"]
    d95 = pd.read_csv(FOLDMA)
    for r in v.itertuples():
        src = d87 if r.source_file.endswith(FOLDM.name) else d95
        m = src[(src.fold == r.fold) & (src.model == r.candidate) & (src.reference == r.reference) & (src.metric == r.metric)]
        if r.source_file.endswith(FOLDM.name):
            m = m[m.study.str.startswith(next(p[2] for p in PANELS if p[0] == r.panel))]
        assert len(m) == 1, (r.panel, r.fold)
        m = m.iloc[0]
        assert (m.difference, m.ci95_low, m.ci95_high) == (r.difference, r.ci95_low, r.ci95_high), (r.panel, r.fold)
    v.to_csv(OUT / "fold_forest_values.csv", index=False, lineterminator="\n")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for row, name in zip(PW.MANIFEST, ("framework", "fold_forest")):
        old = OUT / row["file"]
        new = OUT / f"R1G_{name}"
        for ext in ("pdf", "svg", "png"):
            old.with_suffix("." + ext).replace(new.with_suffix("." + ext))
        assert b"/Subtype /Image" not in new.with_suffix(".pdf").read_bytes(), f"{name}: raster image in the PDF"
        rows.append(dict(figure=f"R1G_{name}", file=new.name, title=row["title"], kind=row["kind"], status="CREATED",
                         origin=row["origin"], note=row["note"], caption="", width_mm=row["width_mm"], height_mm=row["height_mm"],
                         jint_size_ok=row["jint_size_ok"], sources=row["sources"], source_sha256=row["source_sha256"],
                         pdf_sha256=sha(new.with_suffix(".pdf")), svg_sha256=sha(new.with_suffix(".svg")),
                         values_checked=len(v) if name == "fold_forest" else 0,
                         panel_counts=json.dumps(counts) if name == "fold_forest" else "", created_utc=now))
        print(f"R1G_{name}: {row['width_mm']} x {row['height_mm']} mm; JINT size ok {row['jint_size_ok']}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "figure_manifest.csv", index=False, lineterminator="\n")
    print("panel counts:", counts)


if __name__ == "__main__":
    main()
