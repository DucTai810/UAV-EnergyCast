"""V6 publication figures with a figure-to-artifact traceability manifest (Master Prompt V6 section 24).

The style helpers come from the frozen V5 figure script (imported, never edited). Every result figure is
drawn only from result files written by the V6 experiment scripts; the manifest records each source file
and its SHA-256. Conceptual diagrams are labelled CONCEPTUAL in the manifest. A figure whose sources are
missing is skipped and listed as NOT_AVAILABLE (never drawn from placeholders).

Usage:  python exp68_figures.py [figure ids ...]      (default: all)
Output: figures/v6/V6Fig<NN>_<name>.{png,pdf,svg}, figures/v6/figure_manifest.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
import _v6path  # noqa: E402,F401
import exp60_figures as F  # noqa: E402  (frozen V5 style helpers)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from energycast_v6.common import PROJECT, RESULTS, utc_now  # noqa: E402

OUT = PROJECT / "figures" / "v6"
C, INK, INK2, NEUTRAL, SMALL, FIG_W = F.C, F.INK, F.INK2, F.NEUTRAL, F.SMALL, F.FIG_W
MANIFEST: list[dict] = []
R61, R62, R63 = RESULTS / "EXP61_adaptive_energy_motion", RESULTS / "EXP62_regime_aware_forecasting", RESULTS / "EXP63_adaptive_range"
R64, R65, R66 = RESULTS / "EXP64_joint_uncertainty", RESULTS / "EXP65_independent_validation", RESULTS / "EXP66_robust_mission_decisions"
R67 = RESULTS / "EXP67_runtime_application"
DIRL = {"AMOVFLY_to_M100D": "Trained on AMOVFLY", "M100D_to_AMOVFLY": "Trained on M100D"}
SPL = {"validation": "source validation", "calibration": "calibration", "source_test": "source test",
       "target_test": "other-dataset test (exposed)"}
# entity -> (label, colour, marker); colour follows the entity in every V6 figure
ENT = {
    "ACEM_G": ("ACEM-Net (V6)", C["magenta"], "D"), "V6_range_method": ("V6 range method", C["magenta"], "D"),
    "E_speed_only": ("Single-task TCN (E/D, V5)", C["aqua"], "^"), "D_power_only": ("Single-task TCN (E/D, V5)", C["aqua"], "^"),
    "V5_method": ("V5 method (D + E)", C["aqua"], "^"),
    "EXP52_SelectedMA": ("Moving average", C["orange"], "o"), "SelectedMA_speed": ("Moving average", C["orange"], "o"),
    "SelectedMA_power": ("Moving average", C["orange"], "o"), "SelectedMA_energy_motion": ("Moving average", C["orange"], "o"),
    "MovingAverage": ("Moving average", C["orange"], "o"),
    "EXP52_Persistence": ("Constant speed", C["blue"], "s"), "Persistence": ("Constant speed", C["blue"], "s"),
    "V4": ("V4 (constant speed)", C["blue"], "s"), "V4_frozen": ("V4 policy", C["blue"], "s"),
    "R1_regime_conditioned": ("Regime-conditioned (R1)", C["green"], "P"), "R2_regime_balanced": ("Regime-balanced (R2)", C["violet"], "v"),
    "G_joint_integrated": ("Shared CEM-Net (V5)", C["yellow"], "X"), "J_speed": ("Shared CEM-Net (V5)", C["yellow"], "X"),
    "J_power": ("Shared CEM-Net (V5)", C["yellow"], "X"), "V5_CEM_Net": ("Shared CEM-Net (V5)", C["yellow"], "X"),
    "V6_selected": ("ACEM-Net (V6)", C["magenta"], "D"), "Constant_power": ("Constant power", NEUTRAL, "h"),
    "EXP24_StandardTCN": ("V4 TCN (frozen)", C["blue"], "s"), "V6_adaptive": ("V6 policy", C["magenta"], "D"),
    "V5_policy": ("V5 policy", C["aqua"], "^"),
}


def save(fig, fid, name, title, kind, sources, note=""):
    """F.save with the V6 output folder and V6Fig numbering (same size check and manifest fields)."""
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"V6Fig{fid:02d}_{name}"
    F.letter_panels(fig)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w_mm, h_mm = (bb.width + .2) * 25.4, (bb.height + .2) * 25.4
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    ok = w_mm <= F.MAX_W_MM + .5 and h_mm <= F.MAX_H_MM
    if not ok:
        print(f"WARN V6Fig{fid:02d}: {w_mm:.0f} x {h_mm:.0f} mm exceeds the JINT limit", flush=True)
    MANIFEST.append(dict(figure=f"V6Fig{fid:02d}", file=stem.name, title=title, kind=kind, status="CREATED", note=note,
                         caption_note=" ".join(getattr(fig, "_caption_notes", [])), width_mm=round(w_mm, 1), height_mm=round(h_mm, 1),
                         jint_size_ok=ok, sources=";".join(F._rel(s) for s in sources),
                         source_sha256=";".join(F.sha(Path(s)) for s in sources), created_utc=utc_now()))


def legend_below(fig, axes, ncol=4, rect_bottom=.12):
    seen = {}
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, rect_bottom, 1, 1))


# ---------------------------------------------------------------- diagram kit for the conceptual figures (V6Fig01, V6Fig11)
# Drawn in millimetres on one axis that fills the figure. Visual grammar, repeated in each figure's legend: rounded light-blue box =
# data, square white box = operation, red outline = what V6 changes, dashed outline = extrapolated (not validated), arrow =
# information flow, italic brown text = what travels along an arrow or which branch it is.
DK = dict(ink="#262626", data_fc="#dce9f5", data_ec="#2c4c6e", v6="#d94a35", label="#8c2d04", lw=.8)
P_HAT, V_HAT = "$\\hat{P}(t+1\\ldots t+60)$", "$\\hat{v}(t+1\\ldots t+60)$"


def dk_canvas(w_mm, h_mm):
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w_mm)
    ax.set_ylim(0, h_mm)
    ax.set_axis_off()
    return fig, ax


def dk_fit(fig, ax, pad=.6):
    """Crop the canvas to the drawn content and scale the geometry (not the 8-pt lettering) so that the saved artwork, with the
    0.1-inch margins of save(), stays within the JINT width."""
    fig.canvas.draw()
    rend, inv = fig.canvas.get_renderer(), ax.transData.inverted()
    pts = np.vstack([inv.transform(a.get_window_extent(rend).get_points()) for a in [*ax.patches, *ax.texts, *ax.lines]])
    (x0, y0), (x1, y1) = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    k = min(1., (F.MAX_W_MM - 5.6) / (x1 - x0))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    fig.set_size_inches(k * (x1 - x0) / 25.4, k * (y1 - y0) / 25.4)


def dk_text(ax, x, y, s, **kw):
    return ax.text(x, y, s, **{**dict(ha="center", va="center", fontsize=SMALL, color=DK["ink"], linespacing=1.2, zorder=6), **kw})


def dk_data(ax, cx, cy, w, h, text="", dashed=False, **kw):
    r = min(h * .38, 2.4)
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=DK["data_fc"],
                                ec=DK["data_ec"], lw=DK["lw"], ls=(0, (3, 1.5)) if dashed else "-", zorder=2))
    if text:
        dk_text(ax, cx, cy, text, **kw)


def dk_op(ax, cx, cy, w, h, text="", v6=False, **kw):
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec=DK["v6"] if v6 else DK["ink"], lw=1.6 if v6 else DK["lw"],
                           zorder=2))
    if text:
        dk_text(ax, cx, cy, text, **({"weight": "bold"} if v6 else {}), **kw)


def dk_flow(ax, *pts, label=None, at=None, head=True, **lkw):
    ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle="-|>" if head else "-", mutation_scale=9, lw=DK["lw"], color=DK["ink"],
                                 joinstyle="miter", capstyle="butt", zorder=3))
    if label:
        dk_text(ax, *at, label, style="italic", color=DK["label"], **lkw)


def dk_window(ax, x, y, w, h, n=30, rows=1, labels=()):
    """A causal history window drawn as n one-second cells (rows: channels, top row first)."""
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="none", zorder=2))
    for i in range(1, n):
        ax.plot([x + i * w / n] * 2, [y, y + h], color=DK["ink"], lw=.3, zorder=3)
    for r in range(1, rows):
        ax.plot([x, x + w], [y + r * h / rows] * 2, color=DK["ink"], lw=.3, zorder=3)
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=DK["ink"], lw=DK["lw"], zorder=4))
    for r, lab in enumerate(labels):
        dk_text(ax, x - 1, y + h - (r + .5) * h / rows, lab, ha="right")


def icon_uav(ax, cx, cy, s=7.):
    a = s * .3
    for dx in (-1, 1):
        for dy in (-1, 1):
            ax.plot([cx, cx + dx * a], [cy, cy + dy * a], color=DK["ink"], lw=1.1, solid_capstyle="round", zorder=3)
            ax.add_patch(Circle((cx + dx * a, cy + dy * a), s * .17, fc="white", ec=DK["ink"], lw=.8, zorder=4))
            ax.add_patch(Circle((cx + dx * a, cy + dy * a), s * .035, fc=DK["ink"], ec="none", zorder=5))
    ax.add_patch(FancyBboxPatch((cx - s * .11, cy - s * .11), s * .22, s * .22, boxstyle=f"round,pad=0,rounding_size={s * .05}",
                                fc=DK["ink"], ec="none", zorder=5))


def icon_battery(ax, cx, cy, s=7.):
    w, h, g = s * .78, s * .4, s * .05
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={s * .05}", fc="white",
                                ec=DK["ink"], lw=.9, zorder=3))
    ax.add_patch(Rectangle((cx + w / 2, cy - h * .2), s * .07, h * .4, fc=DK["ink"], ec="none", zorder=3))
    bw = (w - 4 * g) / 3
    for i in range(3):
        ax.add_patch(Rectangle((cx - w / 2 + g + i * (bw + g), cy - h / 2 + g), bw, h - 2 * g, fc=DK["ink"], ec="none", zorder=4))


def icon_speed(ax, cx, cy, s=7.):
    r, by = s * .4, cy - s * .15
    ax.add_patch(Arc((cx, by), 2 * r, 2 * r, theta1=0, theta2=180, ec=DK["ink"], lw=.9, zorder=3))
    for t in np.radians([15, 52, 90, 128, 165]):
        ax.plot([cx + .7 * r * np.cos(t), cx + .88 * r * np.cos(t)], [by + .7 * r * np.sin(t), by + .88 * r * np.sin(t)],
                color=DK["ink"], lw=.7, zorder=3)
    t = np.radians(40)
    ax.plot([cx, cx + .72 * r * np.cos(t)], [by, by + .72 * r * np.sin(t)], color=DK["ink"], lw=1.1, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle((cx, by), s * .055, fc=DK["ink"], ec="none", zorder=5))
    ax.plot([cx - r, cx + r], [by, by], color=DK["ink"], lw=.9, zorder=3)


def dk_legend(fig, ax, x, y, items, gap=5.):
    """One row of legend entries from (x, y): kind in data, dashed, op, v6, flow. Returns the x where the row ends."""
    rend = fig.canvas.get_renderer()
    for kind, lab in items:
        if kind == "flow":
            dk_flow(ax, (x, y), (x + 7, y))
        elif kind in ("data", "dashed"):
            dk_data(ax, x + 3.5, y, 7, 3.6, dashed=kind == "dashed")
        else:
            dk_op(ax, x + 3.5, y, 7, 3.6, v6=kind == "v6")
        t = dk_text(ax, x + 9, y, lab, ha="left")
        x += 9 + t.get_window_extent(rend).width / fig.dpi * 25.4 + gap
    return x - gap


# ---------------------------------------------------------------- 1 conceptual architectures (V5 CEM-Net and V6 ACEM-Net)
def fig01():
    fig, ax = dk_canvas(174, 118)
    # shared input
    icon_uav(ax, 7, 105)
    icon_battery(ax, 19.5, 108)
    icon_speed(ax, 19.5, 101.5)
    dk_text(ax, 13, 95, "telemetry, 1 Hz")
    dk_flow(ax, (19.5, 92.5), (19.5, 83))
    dk_window(ax, 8, 67, 23, 15, rows=5, labels=("$P$", "$v$", "$a$", "$v_z$", "$|a|$"))
    dk_text(ax, 17, 60.5, "30-s window,\n5 channels,\nnormalised per window")
    bus = 34.5
    dk_flow(ax, (31, 74.5), (bus, 74.5), head=False)
    dk_flow(ax, (bus, 43), (bus, 101), head=False)
    # (a) V5 CEM-Net
    ya = 101
    dk_text(ax, 37.5, 114, "(a) V5 CEM-Net: one shared encoder", ha="left", weight="bold")
    dk_flow(ax, (bus, ya), (37.5, ya))
    dk_op(ax, 55, ya, 35, 17, "Shared causal TCN\n1×1 conv + 4 residual\nblocks, dilations\n1, 2, 4, 8; width 24")
    dk_flow(ax, (72.5, ya), (114, ya), head=False, label="$z$, shared by both heads", at=(93, ya + .9), va="bottom")
    for dy, head, out in ((4.75, "Power head", P_HAT), (-4.75, "Speed head", V_HAT)):
        dk_flow(ax, (114, ya), (114, ya + dy), (120, ya + dy))
        dk_op(ax, 130, ya + dy, 20, 6.5, head)
        dk_flow(ax, (140, ya + dy), (146, ya + dy))
        dk_data(ax, 160, ya + dy, 28, 6.5, out)
    # (b) V6 ACEM-Net
    dk_text(ax, 37.5, 84, "(b) V6 ACEM-Net: task-specific encoders with a regime-gated exchange", ha="left", weight="bold")
    rows = ((70, "Power TCN $E_P$\nwidth 23", "$z_P$", False), (56.5, "Regime descriptor\nfrom the window", "$r_t$", True),
            (43, "Speed TCN $E_v$\nwidth 23", "$z_v$", False))
    for y, text, z, v6 in rows:
        dk_flow(ax, (bus, y), (37.5, y))
        dk_op(ax, 55, y, 35, 9.5, text, v6=v6)
        dk_flow(ax, (72.5, y), (78, y), label=z, at=(75.2, y + .9), va="bottom")
    dk_op(ax, 97, 56.5, 38, 37, v6=True)
    dk_text(ax, 97, 68, "Gated residual exchange", weight="bold")
    dk_text(ax, 97, 53.5, "$g_P=\\sigma(G_P[z_P,z_v,r_t])$\n$\\tilde{z}_P=z_P+g_P\\odot F_{vP}(z_v)$\n\n"
                          "$g_v=\\sigma(G_v[z_v,z_P,r_t])$\n$\\tilde{z}_v=z_v+g_v\\odot F_{Pv}(z_P)$", linespacing=1.35)
    for y, zt, head, out in ((70, "$\\tilde{z}_P$", "Power head", P_HAT), (43, "$\\tilde{z}_v$", "Speed head", V_HAT)):
        dk_flow(ax, (116, y), (120, y), label=zt, at=(118, y + .9), va="bottom")
        dk_op(ax, 130, y, 20, 6.5, head)
        dk_flow(ax, (140, y), (146, y))
        dk_data(ax, 160, y, 28, 6.5, out)
    fig.canvas.draw()
    dk_legend(fig, ax, 37.5, 29, [("data", "data"), ("op", "operation"), ("v6", "added in V6"), ("flow", "information flow")])
    dk_fit(fig, ax)
    F.caption_note(fig, "CONCEPTUAL DIAGRAM")
    save(fig, 1, "cem_vs_acem_architecture", "V5 CEM-Net and V6 ACEM-Net architectures", "conceptual", [],
         "architectures from configs/v5/EXP53_54_joint_energy_motion.json and src/energycast_v6/models.py; redrawn 2026-12-05 in the "
         "V6 diagram style (previous rendering kept in figures/v6/superseded/)")


# ---------------------------------------------------------------- 2 adaptive sharing: paired comparisons (EXP61)
def fig02():
    p, g = R61 / "paired_flight_bootstrap.csv", R61 / "gates_B_C_D.json"
    F.need(p, g)
    b = pd.read_csv(p)
    gates = json.loads(g.read_text(encoding="utf-8"))
    comps = [("ACEM_vs_independent_speed", "vs single-task E", C["aqua"], "^"), ("ACEM_regime_vs_no_regime", "vs ACEM-Net without $r_t$", C["red"], "h"),
             ("ACEM_vs_SelectedMA_speed", "vs moving average", C["orange"], "o")]
    ecomps = [("ACEM_vs_independent_power", "vs single-task D", C["aqua"], "^"), ("ACEM_vs_SelectedMA_power", "vs moving average", C["orange"], "o")]
    rows = [(d, s) for d in DIRL for s in ("validation", "calibration", "source_test", "target_test")]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.9), sharey=True)
    for ax, cl, quantity in ((axes[0], comps, "60-s distance"), (axes[1], ecomps, "60-s energy")):
        for j, (cmp, lab, col, mk) in enumerate(cl):
            off = (j - (len(cl) - 1) / 2) * .22
            labelled = False
            for i, (d, s) in enumerate(rows):
                y = len(rows) - 1 - i + off
                if s == "validation":
                    if cmp == "ACEM_vs_independent_speed":
                        r = gates["directions"][d]["B"]["B1_bootstrap"]
                    elif cmp == "ACEM_regime_vs_no_regime":
                        r = gates["directions"][d]["D"]["ACEM_G_vs_ACEM_noR"]
                    else:
                        continue
                    rel, lo, hi = r["relative"], r["ci95_low"] / r["reference_mean"], r["ci95_high"] / r["reference_mean"]
                else:
                    q = b[(b.direction == d) & (b.split == s) & (b.comparison == cmp)]
                    if q.empty:
                        continue
                    q = q.iloc[0]
                    rel, lo, hi = q.relative, q.ci95_low / q.reference_mean, q.ci95_high / q.reference_mean
                fill = col if s != "target_test" else "white"
                ax.errorbar(100 * rel, y, xerr=[[100 * (rel - lo)], [100 * (hi - rel)]], fmt=mk, color=col, mfc=fill, mec=col,
                            ms=4.5, lw=1, capsize=0, label=None if labelled else lab)
                labelled = True
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_xlabel(f"Relative difference in {quantity} MAE (%)")
        ax.set_title(f"{quantity.capitalize()} error", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False, ncol=1)
    axes[0].set_yticks(range(len(rows)), [f"{d.split('_')[0]}-trained: {SPL[s]}" for d, s in rows][::-1])
    axes[1].set_xlim(-60, 25)
    axes[0].set_xlim(-90, 200)
    F.caption_note(fig, "Point: mean paired difference over flights divided by the reference mean; bar: flight-bootstrap 95% CI. "
                        "Open markers: other-dataset test (exposed). Negative values favour ACEM-Net. Source validation decided the gates.")
    fig.tight_layout()
    save(fig, 2, "adaptive_sharing_comparison", "ACEM-Net against matched controls (EXP61)", "result", [p, g])


# ---------------------------------------------------------------- 3 regime errors (EXP61 + EXP62)
def fig03():
    p1, p2 = R61 / "regime_errors_all_splits.csv", R62 / "regime_errors_all_splits.csv"
    F.need(p1, p2)
    a, b = pd.read_csv(p1), pd.read_csv(p2)
    a = a[(a.model == "ACEM_G")] if "model" in a else a
    d = pd.concat([a, b[b.model.isin(["E_speed_only", "R1_regime_conditioned", "R2_regime_balanced", "EXP52_SelectedMA"])]])
    d = d[(d.target == "hspeed_mps") & (d.member == "ensemble")]
    regimes = ["steady", "low_speed", "accelerating", "decelerating", "vertical"]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.4))
    for r, dr in enumerate(DIRL):
        for c, sp in enumerate(("source_test", "target_test")):
            ax = axes[r, c]
            for m in ["E_speed_only", "ACEM_G", "R1_regime_conditioned", "R2_regime_balanced", "EXP52_SelectedMA"]:
                q = d[(d.direction == dr) & (d.split == sp) & (d.model == m)].set_index("regime").reindex(regimes)
                lab, col, mk = ENT[m]
                ok = q.sufficient.fillna(False).astype(bool) if "sufficient" in q else pd.Series(True, index=q.index)
                x = np.arange(len(regimes))
                ax.plot(x, q.mae_60s, color=col, lw=1, alpha=.8)
                ax.scatter(x[ok.values], q.mae_60s[ok.values], color=col, marker=mk, s=18, label=lab, zorder=3)
                ax.scatter(x[~ok.values], q.mae_60s[~ok.values], facecolor="white", edgecolor=col, marker=mk, s=18, zorder=3)
            ax.set_xticks(range(len(regimes)), ["steady", "low", "accel.", "decel.", "vertical"])
            ax.set_ylabel("60-s distance MAE (m)")
            ax.set_title(f"{DIRL[dr]}, {SPL[sp]}", loc="left")
    F.caption_note(fig, "Proxy regimes from recorded motion (not autopilot modes); macro-flight mean of per-flight 60-s distance MAE; "
                        "3-seed ensembles. Open markers: fewer flights than the pre-set sufficiency threshold.")
    legend_below(fig, axes, ncol=3, rect_bottom=.1)
    save(fig, 3, "regime_errors", "Speed-forecast error by proxy flight regime (EXP61/EXP62)", "result", [p1, p2])


# ---------------------------------------------------------------- 4 generalization folds (EXP62)
def fig04():
    p = R62 / "folds" / "fold_comparisons.csv"
    F.need(p)
    s = pd.read_csv(p)
    folds = list(dict.fromkeys(s.fold))
    y = np.arange(len(folds))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.9), sharey=True)
    panels = ((axes[0], "hspeed_mps", [("E_speed_only", "vs single-task E", C["aqua"], "^"), ("SelectedMA_speed", "vs moving average", C["orange"], "o")],
               "60-s distance MAE"),
              (axes[1], "power_w", [("D_power_only", "vs single-task D", C["aqua"], "^"), ("SelectedMA_power", "vs moving average", C["orange"], "o")],
               "60-s energy MAE"))
    for ax, tgt, refs, q in panels:
        for j, (ref, lab, col, mk) in enumerate(refs):
            r = s[(s.target == tgt) & (s.reference == ref)].set_index("fold").reindex(folds)
            if r.ratio.isna().all():
                continue
            yy = y + (j - .5) * .25
            lo, hi = r.ci95_low / r.reference_mean, r.ci95_high / r.reference_mean
            ax.errorbar(100 * r.relative, yy, xerr=[100 * (r.relative - lo), 100 * (hi - r.relative)], fmt=mk, color=col, ms=4.5, lw=1,
                        capsize=0, label=lab)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_xlabel(f"Relative difference in {q} (%)")
        ax.set_title(q.replace("60-s ", "60-s ").capitalize(), loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.25), frameon=False, ncol=2)
    axes[0].set_yticks(y, [f.replace("_", " ") for f in folds])
    F.caption_note(fig, "ACEM-Net refitted in every fold on the fold's own training flights and compared with the V5 fold models on the same "
                        "test windows; fold cohorts were exposed in V5. Point: relative paired difference; bar: flight-bootstrap 95% CI. "
                        "Negative values favour ACEM-Net.")
    fig.tight_layout()
    save(fig, 4, "generalization_folds", "Leave-one-UAV-out and leave-one-scenario-out folds (EXP62)", "result", [p])


# ---------------------------------------------------------------- 5 range (EXP63)
def fig05():
    p = R63 / "range_metrics_macro_flight.csv"
    F.need(p)
    m = pd.read_csv(p)
    m = m[(m.task == "C_distance_m") & (m.budget_wh == 10)]
    combos = ["V4", "SelectedMA_energy_motion", "V5_method", "V6_range_method", "V6_power_oracle_speed"]
    labels = {"V6_power_oracle_speed": ("V6 power + recorded speed (oracle)", NEUTRAL, "s"), "oracle_both": ("Recorded power and speed (oracle)", INK2, "x")}
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.9), sharey=False)
    for ax, dr in zip(axes, DIRL):
        splits = ["validation", "source_test", "target_test"]
        for j, cb in enumerate(combos):
            lab, col, mk = labels.get(cb, ENT.get(cb, (cb, INK2, "o")))
            for i, sp in enumerate(splits):
                q = m[(m.direction == dr) & (m.split == sp) & (m.combo == cb)]
                if q.empty:
                    continue
                q = q.iloc[0]
                x = i + (j - (len(combos) - 1) / 2) * .12
                ax.scatter(x, q.mae, color=col, marker=mk, s=20, facecolor=col if sp != "target_test" else "white",
                           edgecolor=col, label=lab, zorder=3)
            ax.set_xticks(range(len(splits)), ["source validation", "source test", "other-dataset test"])
        ax.set_yscale("log")
        ax.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.set_ylabel("Task C MAE (m), 10 Wh, log scale")
        n = m[(m.direction == dr) & (m.split == "validation") & (m.combo == "V6_range_method")]
        nv = int(n.flights.iloc[0]) if len(n) else 0
        ax.set_title(f"{DIRL[dr]} ({nv} validation flight{'s' if nv != 1 else ''})", loc="left")
    F.caption_note(fig, "Task C: path length until cumulative energy reaches 0.9 x 10 Wh minus the recorded spend, truncated at 60 s. "
                        "Macro-flight MAE over scorable origins. Oracle rows use recorded future values and are not deployable. Open markers: exposed cohort.")
    legend_below(fig, axes, ncol=3, rect_bottom=.17)
    save(fig, 5, "range_task_c", "Conditional range (Task C) by method (EXP63)", "result", [p])


# ---------------------------------------------------------------- 6 interval coverage vs width (EXP64)
def fig06():
    pv, pt = R64 / "task_C_interval_metrics_validation.csv", R64 / "task_C_interval_metrics_tests.csv"
    F.need(pv, pt)
    v, t = pd.read_csv(pv), pd.read_csv(pt)
    names = {"M1_V4_transformed_observed_speed": ("M1 V4 transformed", C["blue"], "s"), "M2_V5_transformed_predicted_speed": ("M2 V5 transformed", C["aqua"], "^"),
             "M3_direct_one_anchor_absolute": ("M3 direct absolute", C["orange"], "o"), "M4_direct_one_anchor_scaled": ("M4 direct scaled", C["yellow"], "X"),
             "M5_joint_residual_scenarios": ("M5 joint scenarios", C["green"], "P"), "M6_conformalized_joint_scenarios": ("M6 conformalized scenarios", C["magenta"], "D")}
    fig, ax = plt.subplots(figsize=(FIG_W * .62, 3.0))
    for frame, split, filled in ((v, "validation", True), (t, "source_test", False)):
        q = frame[(frame.direction == "AMOVFLY_to_M100D") & (frame.split == split) & (frame.budget_wh == 10) & (frame.level == .9) & (frame.unit == "anchor")]
        for meth, (lab, col, mk) in names.items():
            r = q[q.method == meth]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.scatter(r.normalised_width_median, r.coverage_macro_flight, color=col, marker=mk, s=26,
                       facecolor=col if filled else "white", edgecolor=col, label=lab if filled else None, zorder=3)
    ax.axhspan(.85, .95, color=F.GRID, zorder=0)
    ax.axvline(1.0, color=INK2, lw=.8, ls="--")
    ax.set(xlabel="Median interval width / observed Task C distance", ylabel="Coverage (macro-flight)", ylim=(-.03, 1.05))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), frameon=False)
    F.caption_note(fig, "Trained on AMOVFLY; 90% intervals at 10 Wh, one anchor origin per flight. Filled: source validation (decides Gate V6-G); "
                        "open: source test. Shaded: coverage window 0.85-0.95; dashed: width criterion 1.0.")
    fig.tight_layout()
    save(fig, 6, "task_c_coverage_width", "Task C interval coverage and width (EXP64)", "result", [pv, pt])


# ---------------------------------------------------------------- 7 independent KIOS 2024 (EXP65)
def fig07():
    p = R65 / "kios2024_horizon_metrics.csv"
    F.need(p)
    h = pd.read_csv(p)
    h = h[h.horizon_s == 60]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.6))
    for ax, (tgt, models, lab, scale) in zip(axes, (
            ("hspeed_mps", ["V6_selected", "E_speed_only", "J_speed", "SelectedMA_speed", "Persistence"], "60-s distance MAE (m)", 1.0),
            ("power_w", ["V6_selected", "D_power_only", "J_power", "SelectedMA_power", "Constant_power", "EXP24_StandardTCN"], "60-s energy MAE (Wh)", 1.0))):
        for i, dr in enumerate(DIRL):
            for j, m in enumerate(models):
                q = h[(h.direction == dr) & (h.target == tgt) & (h.model == m)]
                if q.empty:
                    continue
                name, col, mk = ENT.get(m, (m, INK2, "o"))
                ax.scatter(i + (j - (len(models) - 1) / 2) * .11, q.cum_mae_macro.iloc[0] * scale, color=col, marker=mk, s=22, label=name, zorder=3)
        ax.set_xticks([0, 1], [DIRL[d] for d in DIRL])
        ax.set_ylabel(lab)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        ax.set_title("Distance" if tgt == "hspeed_mps" else "Energy", loc="left")
    F.caption_note(fig, "KIOS 2024 (independent, untouched before the frozen protocol), macro-flight MAE; no model was refitted or selected on KIOS.")
    legend_below(fig, axes, ncol=4, rect_bottom=.2)
    save(fig, 7, "kios2024_independent", "Independent KIOS 2024 evaluation (EXP65)", "result", [p])


# ---------------------------------------------------------------- 8 missions (EXP66)
def fig08():
    p = R66 / "primary_mission_summary.csv"
    F.need(p)
    s = pd.read_csv(p)
    pols = {"V6_adaptive": ENT["V6_adaptive"], "V5_method": ENT["V5_policy"], "V4_frozen": ENT["V4_frozen"], "MovingAverage": ENT["MovingAverage"],
            "Nearest": ("Nearest (no feasibility check)", NEUTRAL, "x")}
    offs = {"V6_adaptive": (5, 3, "left"), "V5_method": (5, -9, "left"), "V4_frozen": (5, 3, "left"), "MovingAverage": (5, 4, "left"),
            "Nearest": (-5, 4, "right")}
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.9))
    for ax, sc, title in ((axes[0], "H_EXP58", "Frozen EXP58 scenario (Gate V6-I)"), (axes[1], "S_local", "S_local (secondary)")):
        q = s[(s.scenario == sc) & (s.route == "R_continuation") & (s.mapping == "primary_V4_matched")]
        for pol, (lab, col, mk) in pols.items():
            r = q[q.policy == pol]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.scatter(100 * r.reserve_violation_rate_evaluable, 100 * r.completion_rate_all, color=col, marker=mk, s=26, label=lab, zorder=3)
            dx, dy, ha = offs[pol]
            ax.annotate(f"n={int(r.evaluable_assignments)}", (100 * r.reserve_violation_rate_evaluable, 100 * r.completion_rate_all),
                        textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7, color=INK2)
        ax.set(xlabel="Reserve violations (% of evaluable assignments)", ylabel="Completed (% of all requests)")
        ax.margins(x=.12, y=.12)
        ax.set_title(title, loc="left")
    F.caption_note(fig, "Trace-driven simulation on exposed test flights, continuation route, V4 model mapping; recorded power and motion are the truth. "
                        "n: truth-evaluable assignments out of 648 requests.")
    legend_below(fig, axes, ncol=3, rect_bottom=.17)
    save(fig, 8, "mission_tradeoffs", "Mission completion and reserve violations (EXP66)", "result", [p])


# ---------------------------------------------------------------- 9 runtime (EXP67)
def fig09():
    tp, br = R67 / "benchmarks" / "B_pipeline_throughput_summary.csv", R67 / "benchmarks" / "D_E_browser_summary.csv"
    F.need(tp)
    F.need(br)
    t, b = pd.read_csv(tp), pd.read_csv(br)
    b = b[b.run == "D"].sort_values("agents")
    modes = {"V5_app": ("V5 application path", C["aqua"], "^"), "V6_reference": ("V6 reference path", NEUTRAL, "s"),
             "V6_optimised": ("V6 optimised path", C["magenta"], "D")}
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.7))
    for mode, (lab, col, mk) in modes.items():
        g = t[t["mode"] == mode].sort_values("agents")
        if len(g):
            axes[0].plot(g.agents, g.total_ms_p95, "-", marker=mk, color=col, label=lab, lw=1.4, ms=5)
    axes[1].plot(b.agents, b.freshness_ms_p95, "-", marker="D", color=C["magenta"], label="V6 optimised, 95th percentile", lw=1.4, ms=5)
    axes[1].plot(b.agents, b.freshness_ms_p50, "--", marker="D", color=C["magenta"], label="V6 optimised, median", lw=1.0, ms=4, mfc="white")
    for ax in axes:
        ax.axhline(1000, color=INK2, ls="--", lw=.8)
        ax.set_xticks(sorted(set(t.agents) | set(b.agents)))
        ax.set_xlabel("Virtual UAVs per update")
    axes[0].set(ylabel="95th-percentile update time (ms)", yscale="log")
    axes[0].set_title("Pipeline (server only, unpaced)", loc="left")
    axes[1].set(ylabel="Freshness at paint (ms)")
    axes[1].set_ylim(0, max(1100, b.freshness_ms_p95.max() * 1.1))
    axes[1].set_title("End to end in the browser (1 Hz)", loc="left")
    F.caption_note(fig, "One laptop CPU; dashed line: one-second update deadline. Pipeline time and browser freshness are different quantities.")
    # one legend per panel: the two panels show different quantities
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, frameon=False)
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=1, frameon=False)
    fig.tight_layout()
    save(fig, 9, "runtime_pipeline_browser", "V6 pipeline and browser timing (EXP67)", "result", [tp, br])


# ---------------------------------------------------------------- 10 actual application screenshots (EXP67)
def fig10():
    qa = R67 / "application_qa"
    allshots = sorted(qa.glob("screenshot_*.png")) if qa.exists() else []
    if not allshots:
        raise FileNotFoundError("no V6 application screenshots")
    pick = {"01": "Fleet command center", "02": "Power forecasting", "04": "Proxy flight regime", "06": "Conditional remaining distance",
            "08": "Mission allocation", "11": "Computational performance"}
    shots = [p for p in allshots if p.stem.split("_")[1] in pick]
    assert len(shots) == len(pick), [p.name for p in shots]
    crop_h = 1000  # pages are full-length captures 1600 px wide; show the first 1600x1000 px (the top of the view) so it stays legible
    fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 3.4))
    for ax, p in zip(axes.ravel(), shots):
        ax.imshow(plt.imread(p)[:crop_h])
        ax.set_axis_off()
        ax.set_title(pick[p.stem.split("_")[1]], fontsize=SMALL)
    fig.tight_layout()
    save(fig, 10, "application_screenshots", "Actual V6 prototype screenshots (EXP67)", "screenshot", shots,
         "captured by scripts/v6/exp67_app_qa.py from the running local application")


# ---------------------------------------------------------------- 11 conceptual pipelines (redraws V5 Fig. 1 in the V6 diagram style)
def fig11():
    fig, ax = dk_canvas(174, 102)
    # (a) V4
    dk_text(ax, 0, 99, "(a) V4 pipeline (frozen, earlier stage)", ha="left", weight="bold")
    ya = 84
    icon_uav(ax, 6, ya)
    icon_battery(ax, 15.5, ya)
    dk_text(ax, 10.5, ya - 7, "power, 1 Hz")
    dk_flow(ax, (20.5, ya), (25, ya))
    dk_window(ax, 25, ya - 2.5, 26, 5)
    dk_text(ax, 38, ya - 7, "30-s power history")
    dk_flow(ax, (51, ya), (55, ya))
    dk_op(ax, 68, ya, 26, 12, "Power forecaster\n(V4, frozen)")
    dk_flow(ax, (81, ya), (86, ya))
    dk_data(ax, 98.5, ya, 25, 7, P_HAT)
    dk_flow(ax, (111, ya), (116, ya))
    dk_op(ax, 129.5, ya, 27, 12, "Remaining time\n$\\hat{T}=A(t)\\,/\\,$mean $\\hat{P}$")
    dk_flow(ax, (143, ya), (146, ya))
    dk_op(ax, 160, ya, 28, 12, "Distance\n$\\hat{T}\\times v(t)$")
    dk_data(ax, 160, 98.5, 28, 6, "observed speed $v(t)$")
    dk_flow(ax, (160, 95.5), (160, 90), label="held constant", at=(158.5, 92.7), ha="right")
    # shared energy accounting
    dk_data(ax, 145, 67, 40, 12, "Available energy $A(t)$\n$=0.9B\\,-$ recorded spend\n$B$: declared 5, 10 or 20 Wh")
    dk_flow(ax, (129.5, 73), (129.5, 78))
    dk_flow(ax, (160.5, 61), (160.5, 55))
    # (b) V5, kept in V6
    dk_text(ax, 0, 67, "(b) V5 pipeline (V6 replaces the forecaster)", ha="left", weight="bold")
    yb = 46
    icon_uav(ax, 6, yb + 1)
    icon_battery(ax, 15.5, yb + 3.5)
    icon_speed(ax, 15.5, yb - 2)
    dk_text(ax, 10.5, yb - 9.5, "power and\nmotion, 1 Hz")
    dk_flow(ax, (20.5, yb), (25, yb))
    dk_window(ax, 25, yb - 6, 26, 12, rows=5)
    dk_text(ax, 38, yb - 9.5, "30 s × 5 channels")
    dk_flow(ax, (51, yb), (55, yb))
    dk_op(ax, 69, yb, 28, 18, "", v6=True)
    dk_text(ax, 69, yb + 3.6, "Power and speed\nforecaster", weight="bold")
    dk_text(ax, 69, yb - 4.4, "V5: D and L\nV6: ACEM-Net")
    for dy, lab in ((5, P_HAT), (-5, V_HAT)):
        dk_flow(ax, (83, yb + dy), (87, yb + dy))
        dk_data(ax, 99.5, yb + dy, 25, 7, lab)
        dk_flow(ax, (112, yb + dy), (117, yb + dy))
    dk_op(ax, 130, yb, 26, 18, "Sum over 1–60 s\n$E(h)=\\Sigma\\hat{P}/3600$\n$D(h)=\\Sigma\\hat{v}$")
    dk_flow(ax, (143, yb), (147, yb))
    dk_op(ax, 160.5, yb, 27, 18, "Energy threshold:\nfirst second $k$\nwith $E_k\\geq A(t)$")
    # outcomes
    yc = 20
    dk_flow(ax, (160.5, 37), (160.5, 32.5), (119, 32.5), (119, yc + 6.5), label="crossing within 60 s", at=(140, 34.3))
    dk_flow(ax, (160.5, 32.5), (160.5, yc + 6.5), label="no crossing", at=(159, 29.8), ha="right")
    dk_data(ax, 119, yc, 36, 13, "Range within 60 s:\ncrossing time $\\tau$ and\ndistance $C$ (scored)")
    dk_data(ax, 156, yc, 36, 13, "Range beyond 60 s:\nlabelled extrapolation\nor abstention", dashed=True)
    fig.canvas.draw()
    dk_legend(fig, ax, 0, 24, [("data", "data"), ("op", "operation"), ("v6", "changed in V6")])
    dk_legend(fig, ax, 0, 16.5, [("flow", "information flow"), ("dashed", "extrapolated, not validated")])
    dk_fit(fig, ax)
    F.caption_note(fig, "CONCEPTUAL DIAGRAM")
    save(fig, 11, "v4_vs_v5_pipeline", "V4 and V5 range pipelines", "conceptual", [],
         "drawn from the locked V4/V5 protocols; V5 forecaster = combo V5_method of scripts/v6/exp63_adaptive_range.py (D_power_only with "
         "the Gate V5-B downstream speed method, the learned candidate L); V6 forecaster = selected_V6_forecaster in "
         "results/EXP63_adaptive_range/<direction>/policy_frozen.json (ACEM_G in both directions). Redraws V5 Fig01, which stays unchanged")


FIGS = {1: fig01, 2: fig02, 3: fig03, 4: fig04, 5: fig05, 6: fig06, 7: fig07, 8: fig08, 9: fig09, 10: fig10, 11: fig11}


def main(ids):
    for i in ids:
        try:
            FIGS[i]()
        except FileNotFoundError as e:
            MANIFEST.append(dict(figure=f"V6Fig{i:02d}", file="", title=FIGS[i].__name__, kind="", status="NOT_AVAILABLE", note=str(e)[:300],
                                 sources="", source_sha256="", created_utc=utc_now()))
    man = OUT / "figure_manifest.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(man) if man.exists() else pd.DataFrame()
    new = pd.DataFrame(MANIFEST)
    if len(old):
        old = old[~old.figure.isin(new.figure)]
    pd.concat([old, new], ignore_index=True).sort_values("figure").to_csv(man, index=False)
    print(new[["figure", "status", "width_mm", "height_mm"]].to_string(index=False) if "width_mm" in new else new.to_string())


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or list(FIGS))
