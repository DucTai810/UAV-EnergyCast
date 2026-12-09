"""Smart City manuscript figures drawn from stored result files (directive sections 13 and 15).

    sc_figures.py [tradeoff] [runtime]      (default: both)

Output: manuscript/figures/smart_city_final/SC_<name>.{pdf,png,svg} and a row per figure in
manuscript/figures/smart_city_final/figure_manifest.csv (the screenshot figures A-C add their own rows, written by
sc_screenshots.py). Figures are drawn at the final printed width (130 mm, the text width of the JINT template), so the
8-pt text stays 8 pt in the article. Plotted values are read from:
  tradeoff: results/EXP82_mission_completion_risk/metrics_main.csv and risk_coverage_curves.csv
  runtime:  results/EXP84_end_to_end_performance/all_runs.csv
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
RES = PROJECT / "results"
OUT = PROJECT / "manuscript" / "figures" / "smart_city_final"
TEXT_W_MM, MAX_H_MM = 130.0, 234.0
PT = 8
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# entity colours and markers as in the earlier manuscript figures (figures/final)
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac", green="#008a17", violet="#6a4ce2", grey="#9a9a9a")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": PT, "axes.titlesize": PT, "axes.labelsize": PT,
                     "legend.fontsize": PT, "xtick.labelsize": PT, "ytick.labelsize": PT, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "lines.linewidth": 1.6,
                     "savefig.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none"})
MANIFEST: list[dict] = []


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return p.resolve().relative_to(PROJECT).as_posix()


def save(fig, name, title, caption, sources, note=""):
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"SC_{name}"
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w_mm, h_mm = (bb.width + .1) * 25.4, (bb.height + .1) * 25.4
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), bbox_inches="tight", pad_inches=.05, facecolor="white", dpi=300 if ext == "png" else None)
    plt.close(fig)
    ok = w_mm <= TEXT_W_MM + 1 and h_mm <= MAX_H_MM
    assert caption[-1:] not in ".,;:", "caption ends with punctuation"
    MANIFEST.append(dict(figure=f"SC_{name}", file=stem.name, title=title, kind="result", status="CREATED", origin=rel(Path(__file__)), note=note,
                         caption=caption, width_mm=round(w_mm, 1), height_mm=round(h_mm, 1), jint_size_ok=ok, min_font_pt=PT,
                         sources=";".join(rel(s) for s in sources), source_sha256=";".join(sha(s)[:16] for s in sources),
                         created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    print(f"SC_{name}: {w_mm:.0f} x {h_mm:.0f} mm", flush=True)


def letter(ax, s):
    ax.text(-.02, 1.04, s, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


# ---------------------------------------------------------------------------------------------- completion-risk trade-off
POINTS = [  # policy, label, colour, marker, filled
    ("MovingAverage", "Moving average (default)", C["orange"], "o", True),
    ("Power_CS", "Power-CS", C["blue"], "s", True),
    ("ACEM_Net", "ACEM-Net", C["magenta"], "D", True),
    ("Reliability_Selected", "Reliability-selected", C["green"], "P", False),
    ("Conservative_Envelope", "Conservative envelope", C["violet"], "v", True),
    ("RiskAware_Selected_validated_only", "Risk-aware, validated horizon only", C["green"], "X", True),
]
CURVES = [("RiskAware_Selected", "Risk-aware, reliability-selected (q = 0.5 to 0.99)", C["green"], "-"),
          ("RiskAware_MA", "Risk-aware, moving average (q = 0.5 to 0.99)", C["orange"], "--")]
CONTROLS = ["Random", "Nearest", "HighestBattery"]
Q_LABEL = {("AMOVFLY_within", "RiskAware_Selected", .99): (6, 3, "left"), ("AMOVFLY_within", "RiskAware_MA", .99): (2, -9, "left"),
           ("M100D_within", "RiskAware_Selected", .5): (0, -10, "center")}
STRATA = [("AMOVFLY_within", "AMOVFLY fleet, AMOVFLY-trained models"), ("M100D_within", "M100D fleet, M100D-trained models")]


def fig_tradeoff():
    mp, cp = RES / "EXP82_mission_completion_risk" / "metrics_main.csv", RES / "EXP82_mission_completion_risk" / "risk_coverage_curves.csv"
    m, cv = pd.read_csv(mp), pd.read_csv(cp)
    fig, axes = plt.subplots(2, 1, figsize=(TEXT_W_MM / 25.4 - .1, 4.75))
    handles, nreq, notes = {}, {}, {}
    for ax, (s, title), let in zip(axes, STRATA, "ab"):
        ms = m[m.stratum == s].set_index("policy")
        nreq[s] = int(ms.total_requests.iloc[0])
        ctl = ms.loc[CONTROLS]
        # an extreme point is moved to a note when it would compress the rest of the panel (the values stay in Table sc-missions)
        off = [p for p in ("RiskAware_Selected_validated_only",) if s == "AMOVFLY_within"]
        keep = ms.drop(index=CONTROLS + off)
        cvs = cv[cv.stratum == s]
        for pol, lab, col, ls in CURVES:
            c = cvs[cvs.base_policy == pol].sort_values("q")
            assert list(c.q) == [.5, .7, .8, .9, .95, .99], (s, pol)
            assert abs(float(c[c.q == .9].violation_rate.iloc[0]) - float(ms.loc[pol, "violation_rate"])) < 1e-12   # q = 0.9 is the benchmarked policy
            h, = ax.plot(c.violation_rate, c.completion_rate, ls, color=col, lw=1.2, marker="o", ms=3, zorder=2)
            handles[lab] = h
            p9 = c[c.q == .9].iloc[0]
            ax.plot(p9.violation_rate, p9.completion_rate, "o", ms=7, mfc="none", mec=col, mew=1.4, zorder=5)
            for qv in (.5, .99):
                r = c[c.q == qv].iloc[0]
                dx, dy, ha = Q_LABEL.get((s, pol, qv), (5, -1, "left"))     # placement only, chosen by eye to avoid overlaps
                ax.annotate(f"q = {qv:g}", (r.violation_rate, r.completion_rate), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va="center", color=col, fontsize=PT)
        for pol, lab, col, mk, filled in POINTS:
            if pol in off:
                continue
            r = ms.loc[pol]
            h = ax.scatter(r.violation_rate, r.completion_rate, s=36, marker=mk, color=col, facecolor=col if filled else "white",
                           edgecolor=col, linewidths=1.2, zorder=4)
            handles[lab] = h
        xmax = max(float(keep.violation_rate.max()), float(cvs.violation_rate.max())) * 1.12
        assert (ctl.violation_rate > xmax).all(), "controls must lie beyond the plotted range to be noted as such"
        ax.set_xlim(-.02 * xmax, xmax)
        lo = min(float(keep.completion_rate.min()), float(cvs.completion_rate.min()))
        hi = max(float(keep.completion_rate.max()), float(cvs.completion_rate.max()))
        pad = (.18 if s == "AMOVFLY_within" else .1) * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        notes[s] = (ctl, [ms.loc[pol] for pol in off])
        for pol in off:
            assert ms.loc[pol].completion_rate < lo - pad
        ax.set_ylabel("Completion rate")
        ax.set_title(f"{title} ({nreq[s]:,} requests per policy)", loc="left")
        letter(ax, let)
    axes[1].set_xlabel("Reserve-violation rate over truth-evaluable assignments")
    order = [p[1] for p in POINTS] + [c[1] for c in CURVES]
    fig.legend([handles[k] for k in order], order, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 0),
               handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, .17, 1, 1), h_pad=1.2)
    cap = (r"Completion--risk trade-offs in the corrected mission simulator, within-domain strata: (a) AMOVFLY fleet with AMOVFLY-trained "
           rf"models ({nreq['AMOVFLY_within']:,} requests per policy); (b) M100D fleet with M100D-trained models ({nreq['M100D_within']}). "
           r"Completion over all requests against reserve-violation rate over truth-evaluable assignments. Lines: risk-aware policies across "
           r"the risk quantile $q$ from 0.5 to 0.99 (end points labelled); open circles mark the frozen primary level $q=0.9$, which is the "
           r"benchmarked policy (the other levels are shown, never selected). Outside the plotted range (Table~\ref{tab:sc-missions}): the "
           rf"controls without an energy check (violation rates {notes['AMOVFLY_within'][0].violation_rate.min():.2f}--"
           rf"{notes['AMOVFLY_within'][0].violation_rate.max():.2f} in (a) and {notes['M100D_within'][0].violation_rate.min():.2f}--"
           rf"{notes['M100D_within'][0].violation_rate.max():.2f} in (b)) and, in (a), the validated-horizon-only variant (completion "
           rf"{notes['AMOVFLY_within'][1][0].completion_rate:.3f}). Trace-driven synthetic simulation on exposed test recordings")
    save(fig, "mission_tradeoff", "Completion-risk trade-offs (corrected simulator)", cap, [mp, cp])


# ---------------------------------------------------------------------------------------------- end-to-end runtime (EXP84)
def fig_runtime():
    d84 = RES / "EXP84_end_to_end_performance"
    ap, pp, ip, sp = d84 / "all_runs.csv", d84 / "paced_summary.csv", d84 / "online_inference.csv", d84 / "summary.json"
    a, pc, inf = pd.read_csv(ap), pd.read_csv(pp), pd.read_csv(ip)
    sizes = [1, 5, 10, 20]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W_MM / 25.4 - .1, 2.55), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    # (a) latency per update at each fleet size: P50 (filled) to P99 (open), three measurement paths
    series = [("request_response", "roundtrip_ms", "Request round trip", C["grey"], "o", -.22),
              ("websocket_1s", "server_update_ms", "Server update", C["blue"], "s", 0.0),
              ("browser_1s", "pipeline_ms", "Server tick to browser paint", C["orange"], "D", .22)]
    hs = []
    for mode, col, lab, colr, mk, dx in series:
        q = a[a["mode"] == mode].set_index("uavs").loc[sizes]
        x = [i + dx for i in range(len(sizes))]
        axes[0].vlines(x, q[f"{col}_p50"], q[f"{col}_p99"], color=colr, lw=1.4)
        axes[0].scatter(x, q[f"{col}_p50"], marker=mk, s=22, color=colr, zorder=3)
        h = axes[0].scatter(x, q[f"{col}_p99"], marker=mk, s=22, facecolor="white", edgecolor=colr, linewidths=1.2, zorder=3)
        hs.append((h, lab))
    axes[0].set_xticks(range(len(sizes)), [str(s) for s in sizes])
    axes[0].set_xlabel("Virtual UAVs")
    axes[0].set_ylabel("Latency per update (ms)")
    axes[0].set_ylim(0, None)
    letter(axes[0], "a")
    # (b) paced 1-s workloads at 20 UAVs, server tick to browser paint
    pc = pc.sort_values("duration_min")
    x = range(len(pc))
    axes[1].vlines(x, pc.p50_ms, pc.p99_ms, color=C["orange"], lw=1.4)
    axes[1].scatter(x, pc.p50_ms, marker="D", s=22, color=C["orange"], zorder=3)
    axes[1].scatter(x, pc.p99_ms, marker="D", s=22, facecolor="white", edgecolor=C["orange"], linewidths=1.2, zorder=3)
    hmax = axes[1].scatter(x, pc.max_ms, marker="_", s=60, color=INK, linewidths=1.4, zorder=3)
    axes[1].set_xticks(list(x), [f"{m:g} min" for m in pc.duration_min])
    axes[1].set_xlabel("Paced run, 20 UAVs")
    axes[1].set_ylim(0, None)
    letter(axes[1], "b")
    # (c) cost of re-running every frozen model online for all forecastable UAVs at each update (not done by the application)
    q = inf.set_index("uavs").loc[sizes]
    xi = range(len(sizes))
    axes[2].vlines(xi, q.inference_ms_p50, q.inference_ms_p99, color=C["violet"], lw=1.4)
    axes[2].scatter(xi, q.inference_ms_p50, marker="^", s=24, color=C["violet"], zorder=3)
    hi = axes[2].scatter(xi, q.inference_ms_p99, marker="^", s=24, facecolor="white", edgecolor=C["violet"], linewidths=1.2, zorder=3)
    axes[2].set_xticks(list(xi), [str(s) for s in sizes])
    axes[2].set_xlabel("Virtual UAVs")
    axes[2].set_ylim(0, None)
    letter(axes[2], "c")
    hs += [(hmax, "Maximum (b)"), (hi, "Online re-run of all models (c)")]
    fig.legend([h for h, _ in hs], [lab for _, lab in hs], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 0),
               handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, .2, 1, 1), w_pad=1.2)
    s = json.loads(sp.read_text(encoding="utf-8"))
    ev = s["evaluation"]
    assert ev["paced_deadline_misses"] == 0, "the caption states zero misses"
    cap = (r"End-to-end timing of the Smart City application on one laptop processor (production build, one server process, headless "
           r"browser, 1-s updates); markers show the 50th (filled) and 99th (open) percentiles per update. (a) Request round trip, server "
           r"update (simulation step, fleet frame, serialisation and send) and server tick to browser paint at 1, 5, 10 and 20 virtual UAVs; "
           rf"(b) paced runs of {', '.join(f'{m:g}' for m in pc.duration_min)}~min at 20 UAVs, with the maximum, and no missed 1-s "
           r"deadline; (c) cost of re-running every frozen model for all forecastable UAVs at each update, which the application does not "
           r"do (it reads the forecasts the same models wrote causally to a store). Timings hold for this laptop only")
    save(fig, "runtime", "End-to-end runtime of the Smart City application", cap, [ap, pp, ip, sp])


FIGS = {"tradeoff": fig_tradeoff, "runtime": fig_runtime}


def main(names):
    for n in names or list(FIGS):
        FIGS[n]()
    man = OUT / "figure_manifest.csv"
    old = pd.read_csv(man) if man.exists() else pd.DataFrame()
    new = pd.DataFrame(MANIFEST)
    if len(old):
        old = old[~old.figure.isin(new.figure)]
    pd.concat([old, new], ignore_index=True).to_csv(man, index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
