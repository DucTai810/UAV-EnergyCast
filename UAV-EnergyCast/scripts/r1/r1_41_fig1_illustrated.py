"""R1, answers at stop G, part 4 (9 Dec 2026): Fig. 1 of the article drawn again as an illustrated workflow, after the authors
approved the preview of 9 Dec 2026 ("ok tôi duyệt"). Conceptual diagram, not a result; no value is read or changed.

Same content as Fig. 1 of results/R1_revised_figures (r1_38), in five numbered steps with a drawn quadrotor:
  01 the UAV is recorded at 1 Hz up to the forecast origin t; the path of the next 1-60 s ends at the threshold distance C;
  02 the last 30 s of the five channels P, v, a, v_z, |a| are read;
  03 (a) reference: a power forecast with the speed observed at t held constant; (b) this article: power and speed forecasters;
  04 the per-second forecasts are summed: E(h) = sum P_hat / 3600, D(h) = sum v_hat (or v(t) h in the reference);
  05 tau is the first time at which E reaches the local allowance A(t), declared afresh at each origin; C = v(t) tau in (a) and
     C = D(tau) in (b); without a crossing within 60 s, tau = 60 and C = D(60) (configs/final/EXP74_local_budget_range.json).
The panel letters (a) and (b) keep their meaning, so Online Resource 1's reference to "Fig. 1a" (the constant-speed principle)
stays true. The curves of step 05 and the shades of the window in step 02 are illustrative (the figure says so; the caption says
"conceptual diagram, not a result"). The quadrotor is drawn here: it is not a photograph and not a commercial model, so no
third-party material is used. Lettering 8 pt and the diagram colours of Fig. 2 (scripts/v6/exp68_figures.py, DK; imported, never
edited); saved through scripts/polish/pl_print_figures.save (relabel and banned-term check, JINT size check).

The drawing is the approved preview (scratch draft fig1_illustrated.py, 9 Dec 2026) with nothing changed but the output and the
checks: the printed size may not exceed that of the Fig. 1 it replaces (results/R1_revised_figures/figure_manifest.csv), so the
article keeps its pages; the PDF holds no raster image. Stored figures and their folders are not written (R2).

Output: results/R1_fig1_illustrated/R1H_framework.{pdf,svg,png}, figure_manifest.csv.
Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_41_fig1_illustrated.py
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "results" / "R1_fig1_illustrated"
OLD = PROJECT / "results" / "R1_revised_figures" / "figure_manifest.csv"
PROTOCOL = PROJECT / "configs" / "final" / "EXP74_local_budget_range.json"
sys.path.insert(0, str(PROJECT / "scripts" / "polish"))
import pl_print_figures as PW  # noqa: E402  (save, style and diagram primitives; imported, never edited)
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

G = PW.G
DK = G.DK
INK, NAVY, FILL, RED, BROWN = DK["ink"], DK["data_ec"], DK["data_fc"], DK["v6"], DK["label"]
GREY, STEPNO, SKY, GROUND, PANEL = "#7a7a7a", "#8796a5", "#eaf1f8", "#d9e3ea", "#f3f6f9"
W, H = 123.0, 87.5
C1, C2, C3 = (0.0, 29.5), (33.5, 71.0), (77.0, 123.0)      # column extents (mm)


def T(ax, x, y, s, **kw):
    return G.dk_text(ax, x, y, s, **kw)


def step(ax, x, y, no, title):
    T(ax, x, y, no, ha="left", weight="bold", color=STEPNO)
    T(ax, x + 4.4, y, title, ha="left", weight="bold")


def panel(ax, x0, y0, x1, y1, fc=PANEL):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec="none", zorder=0))


def drone(ax, cx, cy, s=1.0):
    """A generic quadrotor seen from the front and slightly above (drawn; not a photograph and not a product)."""
    def P(x, y):
        return cx + s * x, cy + s * y
    motors = [(-8.2, 2.4, .8), (8.2, 2.4, .8), (-11.0, -0.6, 1.0), (11.0, -0.6, 1.0)]   # x, y, depth scale (rear, front)
    for x, y, k in motors:
        for lw, col in ((3.4 * k, NAVY), (2.2 * k, "white")):
            ax.plot(*zip(P(0, .6), P(x, y)), color=col, lw=lw * s, solid_capstyle="round", zorder=8 if k < 1 else 10)
    for x, y, k in motors:
        z = 9 if k < 1 else 11
        mx, my = P(x, y)
        ax.add_patch(Rectangle((mx - .9 * s * k, my - .2 * s), 1.8 * s * k, 2.0 * s * k, fc="#c9d2da", ec=NAVY, lw=.6, zorder=z))
        px, py = P(x, y + 2.1 * k)
        ax.add_patch(Ellipse((px, py), 10.5 * s * k, 1.5 * s * k, fc=FILL, ec=NAVY, lw=.4, alpha=.75, zorder=z))
        ax.plot([px - 4.6 * s * k, px + 4.6 * s * k], [py + .05, py - .05], color=NAVY, lw=.7, alpha=.8, zorder=z)
        ax.add_patch(Ellipse((px, py), 1.0 * s * k, .7 * s * k, fc=NAVY, ec="none", zorder=z))
    for sx in (-1, 1):
        ax.plot(*zip(P(2.2 * sx, -1.4), P(4.2 * sx, -5.4)), color=NAVY, lw=1.0, solid_capstyle="round", zorder=9)
        ax.plot(*zip(P(2.4 * sx, -5.4), P(6.0 * sx, -5.4)), color=NAVY, lw=1.2, solid_capstyle="round", zorder=9)
    ax.add_patch(Ellipse(P(0, 0), 10.0 * s, 5.0 * s, fc="white", ec=NAVY, lw=.8, zorder=12))
    ax.add_patch(Ellipse(P(0, 1.1), 5.6 * s, 2.2 * s, fc=NAVY, ec="none", zorder=13))
    ax.add_patch(Ellipse(P(-.9, 1.5), 1.6 * s, .5 * s, fc="white", ec="none", alpha=.6, zorder=14))
    ax.add_patch(Rectangle(P(-1.3, -2.9), 2.6 * s, 1.5 * s, fc="#c9d2da", ec=NAVY, lw=.6, zorder=12))


def column1(ax):
    x0, x1 = C1
    step(ax, x0, 85, "01", "Fly and record")
    panel(ax, x0, 7, x1, 81, fc=SKY)
    xs = np.linspace(x0, x1, 60)
    ax.fill_between(xs, 7, 14 + 1.5 * np.sin(xs / 5.0) + .06 * xs, color=GROUND, lw=0, zorder=1)
    cx, cy, s = 14.8, 46.0, .82
    # recorded track: one dot per second up to the forecast origin t
    tt = np.linspace(0, 1, 12)
    tx, ty = 3.0 + (cx - 3.0) * tt, 15.5 + (cy - 5.6 * s - 15.5) * tt ** 1.5
    ax.plot(tx, ty, color=NAVY, lw=.6, ls=(0, (1, 1.6)), zorder=4)
    ax.scatter(tx[:-1], ty[:-1], s=4, color=NAVY, zorder=5, lw=0)
    # the next 60 s: path flown until the allowance is used up (the threshold distance)
    ft = np.linspace(0, 1, 40)
    fx, fy = cx + 4.2 + 6.4 * np.sin(ft * 1.4), cy + 3.2 + 17.8 * ft
    ax.add_patch(Ellipse((cx + 1.0, 12.0), 15.0, 1.6, fc="#c3ced8", ec="none", alpha=.7, zorder=2))   # shadow on the ground
    ax.plot(fx, fy, color=BROWN, lw=.9, ls=(0, (3, 1.6)), zorder=4)
    ax.plot([fx[-1]] * 2, [fy[-1], fy[-1] + 4.0], color=BROWN, lw=.8, zorder=5)
    ax.fill([fx[-1], fx[-1] - 2.6, fx[-1]], [fy[-1] + 4.0, fy[-1] + 3.2, fy[-1] + 2.4], color=BROWN, lw=0, zorder=5)
    drone(ax, cx, cy, s=s)
    T(ax, fx[-1] - 3.4, fy[-1] + 1.2, "threshold\ndistance $C$", ha="right")
    T(ax, cx - 1.0, cy + 13.0, "next\n1–60 s", ha="right", style="italic", color=BROWN)
    T(ax, 16.8, 34.0, "forecast\norigin $t$", ha="left")
    T(ax, 11.2, 20.5, "recorded\nat 1 Hz", ha="left")


def window(ax, x, y, w, h):
    rng = np.random.default_rng(7)
    shade = ["#f3f7fb", "#dce9f5", "#c3d7ec", "#a8c4e0"]
    for r in range(5):
        for c in range(30):
            ax.add_patch(Rectangle((x + c * w / 30, y + r * h / 5), w / 30, h / 5, fc=shade[rng.integers(0, 4)], ec="white",
                                   lw=.25, zorder=2))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=NAVY, lw=.8, zorder=3))


def column2(ax):
    x0, x1 = C2
    panel(ax, x0, 64, x1, 87.6)
    step(ax, x0 + 1, 85, "02", "Read the last 30 s")
    window(ax, x0 + 1.5, 71.5, x1 - x0 - 3, 9)
    T(ax, (x0 + x1) / 2, 67.6, "$P$, $v$, $a$, $v_z$, $|a|$ at 1 Hz")
    G.dk_flow(ax, (x1 - 5, 64), (x1 - 5, 60.5))
    panel(ax, x0, 7, x1, 60.5)
    step(ax, x0 + 1, 57, "03", "Forecast 1–60 s")
    oc, dc = x0 + 10.5, x1 - 8.0          # centres of the operation and data boxes
    ya = 46.5
    T(ax, x0 + 1, 52.6, "(a) Reference", ha="left", weight="bold")
    G.dk_op(ax, oc, ya, 18, 7, "Power\nforecaster")
    G.dk_flow(ax, (oc + 9, ya + 2.4), (dc - 6.5, ya + 2.4))
    G.dk_data(ax, dc, ya + 2.4, 13, 4.6, "$\\hat{P}$")
    G.dk_data(ax, dc, ya - 3.0, 13, 4.6, "$v(t)$ held")
    yb = 27.0
    T(ax, x0 + 1, 37.0, "(b) This article", ha="left", weight="bold")
    G.dk_op(ax, oc, yb, 18, 13, "Power and\nspeed\nforecasters", v6=True)
    for dy, lab in ((3.0, "$\\hat{P}$"), (-3.0, "$\\hat{v}$")):
        G.dk_flow(ax, (oc + 9, yb + dy), (dc - 6.5, yb + dy))
        G.dk_data(ax, dc, yb + dy, 13, 4.6, lab)
    T(ax, (x0 + x1) / 2, 12.5, "$\\hat{P}$, $\\hat{v}$: each second\nof the next 60 s")
    # 01 -> 02 and 03 -> 04
    G.dk_flow(ax, (C1[1] + .5, 76), (x0 - .4, 76))
    G.dk_flow(ax, (x1 + .4, 36), (74.0, 36), (74.0, 79.5), (C3[0] - .4, 79.5))


def plot_axes(ax, x, y, w, h, ylab):
    ax.plot([x, x + w + 1.5], [y, y], color=INK, lw=.7, zorder=4)
    ax.plot([x, x], [y, y + h + 1.0], color=INK, lw=.7, zorder=4)
    T(ax, x - 2.0, y + h / 2, ylab, rotation=90)


def column3(ax):
    x0, x1 = C3
    step(ax, x0, 85, "04", "Sum per second")
    G.dk_op(ax, (x0 + x1) / 2, 76.5, x1 - x0, 8.4, "energy $E(h)=\\Sigma\\hat{P}/3600$\npath $D(h)=\\Sigma\\hat{v}$  or  $v(t)\\,h$")
    G.dk_flow(ax, ((x0 + x1) / 2, 72.3), ((x0 + x1) / 2, 69.6))
    step(ax, x0, 66.6, "05", "Cross the allowance")
    px, pw = x0 + 3.5, 36.0
    h_tau = 38
    hx = lambda h: px + pw * h / 60      # noqa: E731
    hh = np.linspace(0, 60, 121)
    # energy
    ey, eh = 47.5, 13.5
    plot_axes(ax, px, ey, pw, eh, "Energy")
    E = (hh / h_tau) ** 1.15
    ey_ = lambda e: ey + eh * e / 1.75   # noqa: E731
    ax.plot(hx(hh), ey_(E), color=NAVY, lw=1.4, zorder=5)
    ax.plot([px, px + pw], [ey_(1), ey_(1)], color=BROWN, lw=1.0, ls=(0, (3, 1.6)), zorder=5)
    T(ax, px + 1.0, ey_(1) + 2.2, "allowance $A(t)$", ha="left")
    T(ax, hx(49), ey_(1.42) + 1.6, "$E(h)$", ha="right")
    ax.scatter([hx(h_tau)], [ey_(1)], s=16, color="white", edgecolor=NAVY, lw=1.0, zorder=7)
    # distance
    dy, dh = 19.5, 21.0
    plot_axes(ax, px, dy, pw, dh, "Distance")
    shape = lambda h: h / 60 * (1 - .32 * h / 60)    # noqa: E731
    dyy = lambda d: dy + dh * d / 1.08               # noqa: E731
    ax.plot(hx(hh), dyy(hh / 60), color=GREY, lw=1.2, ls=(0, (4, 2)), zorder=5)
    ax.plot(hx(hh), dyy(shape(hh)), color=NAVY, lw=1.4, zorder=5)
    ax.plot([hx(h_tau)] * 2, [dy, ey_(1)], color=INK, lw=.6, ls=(0, (1, 1.4)), zorder=4)
    for d, col in ((h_tau / 60, GREY), (shape(h_tau), NAVY)):
        ax.scatter([hx(h_tau)], [dyy(d)], s=16, color=col, zorder=7, edgecolor="white", lw=.6)
    T(ax, hx(h_tau) - 1.2, dyy(h_tau / 60) + 2.3, "(a) $C=v(t)\\,\\tau$", ha="right")
    T(ax, hx(h_tau) + 1.3, dyy(shape(h_tau)) - 2.4, "(b) $C=D(\\tau)$", ha="left")
    for h, s in ((0, "0"), (h_tau, "$\\tau$"), (60, "60")):
        T(ax, hx(h), dy - 2.6, s)
    T(ax, hx(h_tau), ey - 2.6, "$\\tau$")
    T(ax, px + pw / 2, dy - 5.4, "horizon $h$ (s)")
    T(ax, x0, 7.4, "No crossing within 60 s:\n$\\tau=60$ and $C=D(60)$", ha="left")


def legend(ax):
    y, x = 2.2, 0.0
    G.dk_data(ax, x + 2.5, y, 5, 3.4)
    T(ax, x + 6, y, "data", ha="left")
    G.dk_op(ax, x + 17.5, y, 5, 3.4)
    T(ax, x + 21, y, "operation", ha="left")
    G.dk_op(ax, x + 38.5, y, 5, 3.4, "", v6=True)
    T(ax, x + 42, y, "forecasters compared", ha="left")
    G.dk_flow(ax, (x + 72, y), (x + 78, y))
    T(ax, x + 79.5, y, "information flow", ha="left")
    T(ax, W, y, "curves illustrative", ha="right", style="italic", color=GREY)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)          # a new folder (R2): never written twice
    PW.OUT = OUT
    PW.MANIFEST.clear()
    fig, ax = G.dk_canvas(W, H)
    column1(ax)
    column2(ax)
    column3(ax)
    legend(ax)
    F_ = PW.F
    F_.caption_note(fig, "CONCEPTUAL DIAGRAM")
    texts = [t.get_text() for t in fig.findobj(Text) if t.get_text()]
    assert not any(w in s for s in texts for w in ("Range", "range", "extrapolat", "0.9B")), texts
    PW.save(fig, "framework", "Illustrated workflow: constant-speed and energy-motion pipelines for the threshold distance (local "
            "allowance)", "conceptual", [PROTOCOL], "scripts/r1/r1_41_fig1_illustrated.py (preview approved 9 Dec 2026)",
            "answers at stop G, part 4: Fig. 1 as an illustrated workflow with a drawn quadrotor; curves illustrative")
    assert len(PW.MANIFEST) == 1
    row = PW.MANIFEST[0]
    old = pd.read_csv(OLD).set_index("figure").loc["R1G_framework"]
    assert row["width_mm"] <= float(old.width_mm) and row["height_mm"] <= float(old.height_mm), (row["width_mm"], row["height_mm"])
    src, new = OUT / row["file"], OUT / "R1H_framework"
    for ext in ("pdf", "svg", "png"):
        src.with_suffix("." + ext).replace(new.with_suffix("." + ext))
    assert b"/Subtype /Image" not in new.with_suffix(".pdf").read_bytes(), "raster image in the PDF"
    pd.DataFrame([dict(figure="R1H_framework", file=new.name, title=row["title"], kind=row["kind"], status="CREATED",
                       origin=row["origin"], note=row["note"], caption="", width_mm=row["width_mm"], height_mm=row["height_mm"],
                       jint_size_ok=row["jint_size_ok"], replaces="R1G_framework", replaced_width_mm=float(old.width_mm),
                       replaced_height_mm=float(old.height_mm), sources=row["sources"], source_sha256=row["source_sha256"],
                       pdf_sha256=sha(new.with_suffix(".pdf")), svg_sha256=sha(new.with_suffix(".svg")),
                       created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))]).to_csv(
        OUT / "figure_manifest.csv", index=False, lineterminator="\n")
    print(f"R1H_framework: {row['width_mm']} x {row['height_mm']} mm (replaces {old.width_mm} x {old.height_mm} mm); "
          f"JINT size ok {row['jint_size_ok']}")


if __name__ == "__main__":
    main()
