"""Final-manuscript figures with reader-facing names and a traceability manifest (directive sections 15 and 17.3).

Earlier-stage figures are redrawn by calling the frozen V6 figure functions (scripts/v6/exp68_figures.py, imported, never
edited) with three presentation-only changes:
  - entity labels use the names of docs/final_phase/MANUSCRIPT_TERMINOLOGY_REGISTRY.md (ENT below);
  - every text artist is passed through RELABEL (exact substring replacements of presentation text only; plotted values
    are never touched) and the build fails if a version, experiment or gate label remains (BANNED);
  - the two conceptual diagrams are redrawn here with corrected wording: the remaining-time box of the constant-speed
    pipeline reads 3600 A(t) / mean P_hat (A in Wh, P in W, T in s; the code was always correct, the label was not), and the
    range legend of the independent method names Power-TCN with the source-selected speed model (D+L, not D+E).
Final-phase figures (multi-horizon matrix, residual study, temporal context, pooled training, online correction, local
budget) are drawn from results/final_phase and results/EXP70-EXP74 only.

Usage:  fp_figures.py [names ...]      (default: all)
Output: figures/final/FF_<name>.{png,pdf,svg}; figures/final/figure_manifest.csv
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v5"))
sys.path.insert(0, str(HERE.parent / "v6"))
import _fppath  # noqa: E402,F401
import exp68_figures as G  # noqa: E402  (frozen V6 figure functions)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from energycast_final.common import PROJECT, RESULTS, utc_now  # noqa: E402

F = G.F
C, INK, INK2, NEUTRAL, SMALL, FIG_W = F.C, F.INK, F.INK2, F.NEUTRAL, F.SMALL, F.FIG_W
OUT = PROJECT / "figures" / "final"
MANIFEST: list[dict] = []
FP = RESULTS / "final_phase"
R70, R71, R72, R73, R74 = (RESULTS / d for d in ("EXP70_residual_forecasting", "EXP71_temporal_context", "EXP72_multi_domain",
                                                 "EXP73_online_adaptation", "EXP74_local_budget_range"))
DIRL = {"AMOVFLY_to_M100D": "Trained on AMOVFLY", "M100D_to_AMOVFLY": "Trained on M100D"}

ENT = dict(G.ENT)
ENT.update({
    "ACEM_G": ("ACEM-Net", C["magenta"], "D"), "V6_selected": ("ACEM-Net", C["magenta"], "D"),
    "V6_range_method": ("ACEM-Net", C["magenta"], "D"), "V6_adaptive": ("ACEM-Net policy", C["magenta"], "D"),
    "E_speed_only": ("Speed-TCN / Power-TCN", C["aqua"], "^"), "D_power_only": ("Speed-TCN / Power-TCN", C["aqua"], "^"),
    "V5_method": ("Independent energy–motion", C["aqua"], "^"),
    "V5_policy": ("Independent energy–motion policy", C["aqua"], "^"),
    "V4": ("Power-CS (constant speed)", C["blue"], "s"), "V4_frozen": ("Power-CS policy", C["blue"], "s"),
    "EXP24_StandardTCN": ("Earlier-stage TCN", C["violet"], "p"),   # distinct from constant speed (blue square) in the same legend
    "R1_regime_conditioned": ("Regime-Conditioned TCN", C["green"], "P"), "R2_regime_balanced": ("Regime-Balanced TCN", C["violet"], "v"),
    "G_joint_integrated": ("CEM-Net", C["yellow"], "X"), "J_speed": ("CEM-Net", C["yellow"], "X"), "J_power": ("CEM-Net", C["yellow"], "X"),
    "V5_CEM_Net": ("CEM-Net", C["yellow"], "X"),
})
RELABEL = [  # (old, new): exact substrings of drawn text; order matters (longer first)
    ("vs single-task E", "vs Speed-TCN"), ("vs single-task D", "vs Power-TCN"),
    ("M1 V4 transformed", "Energy-to-range, constant speed"), ("M2 V5 transformed", "Energy-to-range, forecast speed"),
    ("M3 direct absolute", "Direct absolute conformal"), ("M4 direct scaled", "Direct scaled conformal"),
    ("M5 joint scenarios", "Joint residual scenarios"), ("M6 conformalized scenarios", "Conformalized joint scenarios"),
    ("V6 power + recorded speed (oracle)", "ACEM-Net power + recorded speed (oracle)"),
    ("Frozen EXP58 scenario (Gate V6-I)", "Primary scenario (frozen)"), ("S_local (secondary)", "Secondary scenario (shorter routes)"),
    ("V6 optimised, 95th percentile", "Optimised path, 95th percentile"), ("V6 optimised, median", "Optimised path, median"),
    ("V5 application path", "Earlier application path"), ("V6 reference path", "ACEM-Net reference path"),
    ("V6 optimised path", "ACEM-Net optimised path"),
    ("Median interval width / observed Task C distance", "Median width / observed threshold distance"),
    ("Task C MAE", "Threshold-distance MAE"), ("Task C ", "Threshold-distance "),
    ("60-s distance mae", "60-s distance MAE"), ("60-s energy mae", "60-s energy MAE"),
]
BANNED = re.compile(r"Task [A-D]\b|\bV[4-6]\b|EXP\d|\bGate\b|single-task [DE]\b|\(E/D|\bR[12]\b|\bM[1-6]\b|\bL[12]\b|D \+ E")


def relabel_and_check(fig):
    seen = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if not s:
            continue
        new = s
        for old, rep in RELABEL:
            new = new.replace(old, rep)
        if new != s:
            t.set_text(new)
        if BANNED.search(new):
            seen.append(new)
    if seen:
        raise ValueError(f"internal labels left in figure text: {seen}")


def save(fig, fid, name, title, kind, sources, note=""):
    """Final-manuscript save: relabel, check, write FF_<name>.{png,pdf,svg} and a manifest row (JINT size check kept)."""
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"FF_{name}"
    F.letter_panels(fig)
    relabel_and_check(fig)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w_mm, h_mm = (bb.width + .2) * 25.4, (bb.height + .2) * 25.4
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), bbox_inches="tight", facecolor="white", dpi=300 if ext == "png" else None)
    plt.close(fig)
    ok = w_mm <= F.MAX_W_MM + .5 and h_mm <= F.MAX_H_MM
    if not ok:
        print(f"WARN FF_{name}: {w_mm:.0f} x {h_mm:.0f} mm exceeds the JINT limit", flush=True)
    origin = f"redrawn from scripts/v6/exp68_figures.py fig{fid:02d}" if isinstance(fid, int) else "scripts/final/fp_figures.py"
    MANIFEST.append(dict(figure=f"FF_{name}", file=stem.name, title=title, kind=kind, status="CREATED", origin=origin, note=note,
                         caption_note=" ".join(getattr(fig, "_caption_notes", [])), width_mm=round(w_mm, 1), height_mm=round(h_mm, 1),
                         jint_size_ok=ok, sources=";".join(F._rel(s) for s in sources),
                         source_sha256=";".join(F.sha(Path(s)) for s in sources), created_utc=utc_now()))


V6_NAMES = {2: "adaptive_sharing", 3: "regime_errors", 4: "generalization_folds", 5: "range_task_c", 6: "uncertainty_task_c",
            7: "kios2024", 8: "missions", 9: "runtime"}


def run_v6(fid):
    """Call a frozen V6 figure function with the final labels, numbering and output folder."""
    G.ENT.clear()
    G.ENT.update(ENT)
    G.save = lambda fig, _fid, _name, title, kind, sources, note="": save(fig, _fid, V6_NAMES[_fid], title.split(" (EXP")[0], kind, sources, note)
    G.FIGS[fid]()


# ------------------------------------------------------------------ conceptual diagrams (redrawn with corrected wording)
def fig_framework():
    dk = G
    fig, ax = dk.dk_canvas(174, 102)
    dk.dk_text(ax, 0, 99, "(a) Power forecasting with constant speed (Power-CS, earlier stage)", ha="left", weight="bold")
    ya = 84
    dk.icon_uav(ax, 6, ya)
    dk.icon_battery(ax, 15.5, ya)
    dk.dk_text(ax, 10.5, ya - 7, "power, 1 Hz")
    dk.dk_flow(ax, (20.5, ya), (25, ya))
    dk.dk_window(ax, 25, ya - 2.5, 26, 5)
    dk.dk_text(ax, 38, ya - 7, "30-s power history")
    dk.dk_flow(ax, (51, ya), (55, ya))
    dk.dk_op(ax, 68, ya, 26, 12, "Power forecaster\n(frozen ensemble)")
    dk.dk_flow(ax, (81, ya), (86, ya))
    dk.dk_data(ax, 98.5, ya, 25, 7, G.P_HAT)
    dk.dk_flow(ax, (111, ya), (116, ya))
    dk.dk_op(ax, 129.5, ya, 27, 12, "Remaining time\n$\\hat{T}=3600\\,A(t)/\\overline{\\hat{P}}$")
    dk.dk_flow(ax, (143, ya), (146, ya))
    dk.dk_op(ax, 160, ya, 28, 12, "Distance\n$\\hat{T}\\times v(t)$")
    dk.dk_data(ax, 160, 98.5, 28, 6, "observed speed $v(t)$")
    dk.dk_flow(ax, (160, 95.5), (160, 90), label="held constant", at=(158.5, 92.7), ha="right")
    dk.dk_data(ax, 145, 67, 40, 12, "Available energy $A(t)$ [Wh]\n$=0.9B\\,-$ recorded spend\n$B$: declared 5, 10 or 20 Wh")
    dk.dk_flow(ax, (129.5, 73), (129.5, 78))
    dk.dk_flow(ax, (160.5, 61), (160.5, 55))
    dk.dk_text(ax, 0, 67, "(b) Energy–motion forecasting (this article)", ha="left", weight="bold")
    yb = 46
    dk.icon_uav(ax, 6, yb + 1)
    dk.icon_battery(ax, 15.5, yb + 3.5)
    dk.icon_speed(ax, 15.5, yb - 2)
    dk.dk_text(ax, 10.5, yb - 9.5, "power and\nmotion, 1 Hz")
    dk.dk_flow(ax, (20.5, yb), (25, yb))
    dk.dk_window(ax, 25, yb - 6, 26, 12, rows=5)
    dk.dk_text(ax, 38, yb - 9.5, "30 s × 5 channels")
    dk.dk_flow(ax, (51, yb), (55, yb))
    dk.dk_op(ax, 69, yb, 28, 18, "", v6=True)
    dk.dk_text(ax, 69, yb + 4.2, "Power and speed\nforecasters", weight="bold")
    dk.dk_text(ax, 69, yb - 4.4, "independent, shared,\nadaptive, residual", fontsize=6.5)
    for dy, lab in ((5, G.P_HAT), (-5, G.V_HAT)):
        dk.dk_flow(ax, (83, yb + dy), (87, yb + dy))
        dk.dk_data(ax, 99.5, yb + dy, 25, 7, lab)
        dk.dk_flow(ax, (112, yb + dy), (117, yb + dy))
    dk.dk_op(ax, 130, yb, 26, 18, "Sum over 1–60 s\n$E(h)=\\Sigma\\hat{P}/3600$\n$D(h)=\\Sigma\\hat{v}$")
    dk.dk_flow(ax, (143, yb), (147, yb))
    dk.dk_op(ax, 160.5, yb, 27, 18, "Energy threshold:\nfirst second $k$\nwith $E_k\\geq A(t)$")
    yc = 20
    dk.dk_flow(ax, (160.5, 37), (160.5, 32.5), (119, 32.5), (119, yc + 6.5), label="crossing within 60 s", at=(140, 34.3))
    dk.dk_flow(ax, (160.5, 32.5), (160.5, yc + 6.5), label="no crossing", at=(159, 29.8), ha="right")
    dk.dk_data(ax, 119, yc, 36, 13, "Range within 60 s:\ncrossing time $\\tau$ and\ndistance $C$ (scored)")
    dk.dk_data(ax, 156, yc, 36, 13, "Range beyond 60 s:\nlabelled extrapolation\nor abstention", dashed=True)
    fig.canvas.draw()
    dk.dk_legend(fig, ax, 0, 24, [("data", "data"), ("op", "operation"), ("v6", "forecasters compared")])
    dk.dk_legend(fig, ax, 0, 16.5, [("flow", "information flow"), ("dashed", "extrapolated, not validated")])
    dk.dk_fit(fig, ax)
    F.caption_note(fig, "CONCEPTUAL DIAGRAM")
    save(fig, "framework", "framework", "Constant-speed and energy-motion range pipelines", "conceptual", [],
         "redraw of V6Fig11 with reader-facing names; remaining-time label corrected to 3600 A/mean P (correction register)")


def fig_architectures():
    dk = G
    fig, ax = dk.dk_canvas(174, 118)
    dk.icon_uav(ax, 7, 105)
    dk.icon_battery(ax, 19.5, 108)
    dk.icon_speed(ax, 19.5, 101.5)
    dk.dk_text(ax, 13, 95, "telemetry, 1 Hz")
    dk.dk_flow(ax, (19.5, 92.5), (19.5, 83))
    dk.dk_window(ax, 8, 67, 23, 15, rows=5, labels=("$P$", "$v$", "$a$", "$v_z$", "$|a|$"))
    dk.dk_text(ax, 17, 60.5, "30-s window,\n5 channels,\nnormalised per window")
    bus = 34.5
    dk.dk_flow(ax, (31, 74.5), (bus, 74.5), head=False)
    dk.dk_flow(ax, (bus, 43), (bus, 101), head=False)
    ya = 101
    dk.dk_text(ax, 37.5, 114, "(a) CEM-Net: one shared encoder", ha="left", weight="bold")
    dk.dk_flow(ax, (bus, ya), (37.5, ya))
    dk.dk_op(ax, 55, ya, 35, 17, "Shared causal TCN\n1×1 conv + 4 residual\nblocks, dilations\n1, 2, 4, 8; width 24")
    dk.dk_flow(ax, (72.5, ya), (114, ya), head=False, label="$z$, shared by both heads", at=(93, ya + .9), va="bottom")
    for dy, head, out in ((4.75, "Power head", G.P_HAT), (-4.75, "Speed head", G.V_HAT)):
        dk.dk_flow(ax, (114, ya), (114, ya + dy), (120, ya + dy))
        dk.dk_op(ax, 130, ya + dy, 20, 6.5, head)
        dk.dk_flow(ax, (140, ya + dy), (146, ya + dy))
        dk.dk_data(ax, 160, ya + dy, 28, 6.5, out)
    dk.dk_text(ax, 37.5, 84, "(b) ACEM-Net: task-specific encoders with a regime-gated exchange", ha="left", weight="bold")
    rows = ((70, "Power TCN $E_P$\nwidth 23", "$z_P$", False), (56.5, "Regime descriptor\nfrom the window", "$r_t$", True),
            (43, "Speed TCN $E_v$\nwidth 23", "$z_v$", False))
    for y, text, z, mark in rows:
        dk.dk_flow(ax, (bus, y), (37.5, y))
        dk.dk_op(ax, 55, y, 35, 9.5, text, v6=mark)
        dk.dk_flow(ax, (72.5, y), (78, y), label=z, at=(75.2, y + .9), va="bottom")
    dk.dk_op(ax, 97, 56.5, 38, 37, v6=True)
    dk.dk_text(ax, 97, 68, "Gated residual exchange", weight="bold")
    dk.dk_text(ax, 97, 53.5, "$g_P=\\sigma(G_P[z_P,z_v,r_t])$\n$\\tilde{z}_P=z_P+g_P\\odot F_{vP}(z_v)$\n\n"
                             "$g_v=\\sigma(G_v[z_v,z_P,r_t])$\n$\\tilde{z}_v=z_v+g_v\\odot F_{Pv}(z_P)$", linespacing=1.35)
    for y, zt, head, out in ((70, "$\\tilde{z}_P$", "Power head", G.P_HAT), (43, "$\\tilde{z}_v$", "Speed head", G.V_HAT)):
        dk.dk_flow(ax, (116, y), (120, y), label=zt, at=(118, y + .9), va="bottom")
        dk.dk_op(ax, 130, y, 20, 6.5, head)
        dk.dk_flow(ax, (140, y), (146, y))
        dk.dk_data(ax, 160, y, 28, 6.5, out)
    fig.canvas.draw()
    dk.dk_legend(fig, ax, 37.5, 29, [("data", "data"), ("op", "operation"), ("v6", "added in ACEM-Net"), ("flow", "information flow")])
    dk.dk_fit(fig, ax)
    F.caption_note(fig, "CONCEPTUAL DIAGRAM")
    save(fig, "architectures", "architectures", "CEM-Net and ACEM-Net architectures", "conceptual", [],
         "redraw of V6Fig01 with reader-facing names")


def fig_prototype():
    """Two interface panels of the running prototype (scripts/final/fp_prototype_shots.py, device scale 2), stacked at full width.
    Pixels are not altered; the candidate panel is cropped below its explanatory note (empty panel background)."""
    from PIL import Image
    d = OUT / "prototype"
    meta = json.loads((d / "prototype_shots.json").read_text(encoding="utf-8"))
    ok = {r["name"] for r in meta["panels"] if r["status"] == "CREATED"}
    if not {"fleet_map", "candidate_evaluation"} <= ok:
        raise FileNotFoundError("prototype panels missing: run scripts/final/fp_prototype_shots.py")
    a = np.asarray(Image.open(d / "fleet_map.png").convert("RGB"))
    b = np.asarray(Image.open(d / "candidate_evaluation.png").convert("RGB"))
    bg = b[-5:, b.shape[1] // 2].mean(axis=0)                    # empty panel background colour
    rows = np.where(np.abs(b[:, 40:-40].astype(float) - bg).max(axis=(1, 2)) > 40)[0]
    b = b[: min(b.shape[0], rows.max() + 40)]
    w_mm = 140.0
    ha, hb = w_mm * a.shape[0] / a.shape[1], w_mm * b.shape[0] / b.shape[1]
    gap, top = 9.0, 6.0
    H = ha + hb + 2 * top + gap
    fig = plt.figure(figsize=(w_mm / 25.4, H / 25.4))
    ax1 = fig.add_axes([0, (hb + top + gap) / H, 1, ha / H])
    ax2 = fig.add_axes([0, 0, 1, hb / H])
    for ax, im, t in ((ax1, a, "(a) Fleet map (schematic city) with energy states"),
                      (ax2, b, "(b) Candidate evaluation for a synthetic mission")):
        ax.imshow(im, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(t, loc="left", fontsize=SMALL, color=INK, pad=4)
    fig._caption_notes = [f"Panels captured from the running prototype at origin {meta['origin_s']} s ({meta['fleet']} virtual UAVs, "
                          f"{meta['budget_wh']} Wh simulated budget, {meta['dataset']} replay); pixels unaltered."]
    save(fig, "proto", "prototype", "Prototype interface panels", "screenshot",
         [d / "fleet_map.png", d / "candidate_evaluation.png", d / "prototype_shots.json"])


# ------------------------------------------------------------------ final-phase result figures
HZ = [1, 5, 10, 30, 60]
STY = {  # display name in results/final_phase -> (legend label, colour, marker); one style per entity across figures
    "Persistence": ("Persistence", NEUTRAL, "h"), "Source-selected MA": ("Source-selected MA", C["orange"], "o"),
    "Power-CS ensemble": ("Power-CS power ensemble", C["blue"], "s"), "Source-Selected Speed Model": ("Source-selected speed model", C["red"], "<"),
    "Power-TCN": ("Power-TCN / Speed-TCN", C["aqua"], "^"), "Speed-TCN": ("Power-TCN / Speed-TCN", C["aqua"], "^"),
    "CEM-Net (CEM-Integrated)": ("CEM-Net", C["yellow"], "X"), "ACEM-Net": ("ACEM-Net", C["magenta"], "D"),
    "Residual TCN (selected MA anchor, local scale)": ("Residual TCN", C["green"], "P"),
    "Residual TCN (selected MA anchor, fixed scale)": ("Residual TCN, fixed scale", C["green"], "p"),
    "Residual TCN, pointwise loss": ("Residual TCN, pointwise loss", C["green"], "*"),
    "Direct TCN (global standardisation)": ("Direct TCN", C["violet"], "v"),
}
SPLIT_STY = {"validation": ("Source validation (decision)", C["blue"], "o", True), "calibration": ("Source calibration (decision)", C["blue"], "o", True),
             "source_test": ("Source test", C["aqua"], "s", True), "target_test": ("Other-dataset test (exposed)", C["orange"], "^", False)}
LOG_TICKS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5]


def log_ticks(ax, axis="y"):
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    t = [v for v in LOG_TICKS if lo <= v <= hi]
    (ax.set_yticks if axis == "y" else ax.set_xticks)(t, [f"{v:g}" for v in t])
    ax.minorticks_off()


def fig_all_horizons():
    """Error relative to the source-selected MA at every horizon, source test (frozen main-table cohort and models)."""
    p, sp = FP / "all_horizon_results.csv", FP / "main_table_spec.json"
    F.need(p, sp)
    a, spec = pd.read_csv(p), json.loads(sp.read_text(encoding="utf-8"))
    a = a[a.split == "source_test"]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.7), sharex=True)
    for r, (tgt, models, q) in enumerate((("power_w", spec["power_models"], "Energy"), ("hspeed_mps", spec["speed_models"], "Path length"))):
        for c, d in enumerate(DIRL):
            ax = axes[r, c]
            b = a[(a.direction == d) & (a.target == tgt)]
            assert b.groupby("horizon_s").origins.nunique().max() == 1, (d, tgt)
            ma = b[b.model == "Source-selected MA"].set_index("horizon_s").cum_mae.reindex(HZ)
            for m in [x for x in models if x != "Source-selected MA"] + ["Direct TCN (global standardisation)"]:
                lab, col, mk = STY[m]
                v = b[b.model == m].set_index("horizon_s").cum_mae.reindex(HZ)
                ax.plot(HZ, v / ma, color=col, marker=mk, ms=4.5, lw=1.2, label=lab, zorder=3)
            ax.axhline(1, color=C["orange"], lw=1, ls="--", label="Source-selected MA", zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(HZ, [str(h) for h in HZ])
            log_ticks(ax)
            ax.set_title(f"{q}, t{DIRL[d][1:]}", loc="left")
            if c == 0:
                ax.set_ylabel("MAE / MAE of the MA")
            if r == 1:
                ax.set_xlabel("Horizon (s)")
    F.caption_note(fig, "Source test flights (held out, scored in earlier stages); cumulative macro-flight MAE divided by that of the "
                        "source-selected MA on the same origins; log scales. Trained on AMOVFLY the Residual TCN speed model is Speed-TCN, so "
                        "their lines coincide.")
    G.legend_below(fig, axes, ncol=4, rect_bottom=.13)
    save(fig, "all_horizons", "all_horizons", "Error relative to the moving average at every horizon", "result", [p, sp])


CMP_MODELS = ["CEM-Net (CEM-Integrated)", "ACEM-Net", "Residual TCN (selected MA anchor, local scale)",
              "Residual TCN (selected MA anchor, fixed scale)", "Residual TCN, pointwise loss", "Direct TCN (global standardisation)",
              "Source-selected MA"]


def fig_comparisons():
    """60-s error of the shared, adaptive, residual and direct models relative to the matched single-task TCN, per split."""
    p = FP / "all_horizon_results.csv"
    F.need(p)
    a = pd.read_csv(p)
    a = a[a.horizon_s == 60]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.6), sharey=True)
    y = np.arange(len(CMP_MODELS))[::-1]
    for r, (tgt, ref, q) in enumerate((("power_w", "Power-TCN", "Energy"), ("hspeed_mps", "Speed-TCN", "Path length"))):
        for c, d in enumerate(DIRL):
            ax = axes[r, c]
            for j, sp in enumerate(("validation", "source_test", "target_test")):
                lab, col, mk, filled = SPLIT_STY[sp]
                b = a[(a.direction == d) & (a.target == tgt) & (a.split == sp)]
                assert b.origins.nunique() == 1, (d, tgt, sp)
                base = b[b.model == ref].cum_mae.iloc[0]
                xs = [b[b.model == m].cum_mae.iloc[0] / base for m in CMP_MODELS]
                ax.scatter(xs, y + (1 - j) * .24, marker=mk, s=20, color=col, facecolor=col if filled else "white", edgecolor=col,
                           label=lab, zorder=3, linewidths=1)
            ax.axvline(1, color=INK2, lw=.8)
            ax.set_xscale("log")
            ax.set_xlim(0.15, 6)
            log_ticks(ax, "x")
            ax.set_title(f"{q}, t{DIRL[d][1:]}", loc="left")
            if r == 1:
                ax.set_xlabel("60-s MAE / MAE of the single-task TCN")
        axes[r, 0].set_yticks(y, [STY[m][0] for m in CMP_MODELS])
    F.caption_note(fig, "Ratio of macro-flight 60-s cumulative MAE to that of Power-TCN (energy) or Speed-TCN (path length) on the same origins; "
                        "log scale; values below 1 favour the model. Only source validation decided anything; test cohorts were exposed. Trained on "
                        "AMOVFLY the Residual TCN speed model is Speed-TCN (ratio 1).")
    G.legend_below(fig, axes, ncol=3, rect_bottom=.09)
    save(fig, "comparisons", "comparisons", "Shared, adaptive, residual and direct models against the single-task TCN", "result", [p])


def fig_adaptation():
    """Effect of the prequential bias correction on the 60-s error of each frozen base model (EXP73)."""
    p = R73 / "paired_comparisons_60s.csv"
    F.need(p)
    s = pd.read_csv(p)
    bases = [("SelectedMA", "Source-selected MA"), ("Historical_TCNs", "Power-TCN / Speed-TCN"), ("RES_local", "Residual TCN"), ("ACEM_G", "ACEM-Net")]
    rows = [(t, b, lab) for t in ("power_w", "hspeed_mps") for b, lab in bases]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.5), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, d in zip(axes, DIRL):
        for j, sp in enumerate(("calibration", "source_test", "target_test")):
            lab, col, mk, filled = SPLIT_STY[sp]
            for i, (t, b, _) in enumerate(rows):
                q = s[(s.direction == d) & (s.split == sp) & (s.target == t) & (s.comparison == f"{b}+C vs {b}")]
                assert len(q) == 1, (d, sp, t, b)
                q = q.iloc[0]
                lo, hi = q.ci_low / q.reference_mean, q.ci_high / q.reference_mean
                ax.errorbar(100 * q.relative, y[i] + (1 - j) * .24, xerr=[[100 * (q.relative - lo)], [100 * (hi - q.relative)]], fmt=mk,
                            color=col, mfc=col if filled else "white", mec=col, ms=4.5, lw=1, capsize=0, label=lab if i == 0 else None, zorder=3)
        ax.axvline(0, color=INK2, lw=.8)
        ax.axvline(-5, color=INK2, lw=.6, ls=":")
        ax.set_xlabel("Change in 60-s MAE (%)")
        ax.set_title(DIRL[d], loc="left")
    axes[0].set_yticks(y, [f"{lab}, {'energy' if t == 'power_w' else 'path length'}" for t, _, lab in rows])
    F.caption_note(fig, "Change in 60-s cumulative MAE from the prequential bias correction. Point: relative paired difference of the corrected and frozen forecasts over flights; bar: flight-bootstrap 95% CI; "
                        "dotted line: the 5% improvement required. Negative values favour the correction.")
    G.legend_below(fig, axes, ncol=3, rect_bottom=.14)
    save(fig, "adaptation", "adaptation", "Prequential online bias correction", "result", [p])


def fig_local_budget():
    """Local energy-budget threshold distance at the primary (source-relative) allowance (EXP74)."""
    p, bp = R74 / "local_budget_metrics.csv", R74 / "budgets_lock.json"
    F.need(p, bp)
    m = pd.read_csv(p)
    m = m[(m.budget == "q0.5") & (m.subset == "all_origins")]
    budgets = json.loads(bp.read_text(encoding="utf-8"))["budgets"]
    methods = [("MA", "Source-selected MA", C["orange"], "o"), ("Power_CS", "Power-TCN, constant speed", C["blue"], "s"),  # EXP74 Power_CS = D_power_only + constant observed speed, not the frozen-ensemble Power-CS
               ("D_plus_L", "Independent energy–motion", C["aqua"], "^"), ("ACEM_Net", "ACEM-Net", C["magenta"], "D"),
               ("RES_local", "Residual TCN", C["green"], "P"), ("D_power_oracle_speed", "Power-TCN + recorded speed (oracle)", INK2, "x")]
    splits = ["validation", "source_test", "target_test"]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.9))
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
        ax.set_ylabel("Local threshold-distance MAE (m)")
        ax.set_title(f"{DIRL[d]} ({float(budgets[d]['source_relative']['0.5']):.2f} Wh allowance)", loc="left")
    F.caption_note(fig, "Primary allowance: half the median recorded 60-s energy of the source training windows; all eligible origins; "
                        "macro-flight MAE, log scale. Open markers: the other dataset's (exposed) test flights. The oracle is not deployable.")
    G.legend_below(fig, axes, ncol=3, rect_bottom=.2)
    save(fig, "local_budget", "local_budget", "Local energy-budget threshold distance", "result", [p, bp])


FIGURES = {"framework": fig_framework, "architectures": fig_architectures, "prototype": fig_prototype,
           "all_horizons": fig_all_horizons, "comparisons": fig_comparisons, "adaptation": fig_adaptation, "local_budget": fig_local_budget,
           **{name: (lambda i=i: run_v6(i)) for i, name in V6_NAMES.items()}}


def main(names):
    plt.rcParams.update(F.plt.rcParams) if hasattr(F, "plt") else None
    for name in names or list(FIGURES):
        try:
            FIGURES[name]()
            print("created", name, flush=True)
        except FileNotFoundError as e:
            MANIFEST.append(dict(figure=f"FF_{name}", status="NOT_AVAILABLE", note=str(e)[:300], created_utc=utc_now()))
            print("NOT AVAILABLE", name, e, flush=True)
    man = OUT / "figure_manifest.csv"
    old = pd.read_csv(man) if man.exists() else pd.DataFrame()
    new = pd.DataFrame(MANIFEST)
    if len(old):
        old = old[~old.figure.isin(new.figure)]
    pd.concat([old, new], ignore_index=True).to_csv(man, index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
