"""A1-V. Scope check of the PI-proposed A1 sentence (amendment 1, section 2). Reads A1 outputs only."""
import pandas as pd

from v4common import OUT, run


def main(folder):
    d = pd.read_csv(OUT / "A1/A1_cell_differences.csv")
    c = pd.read_csv(OUT / "A1/A1_coverage_cells.csv")
    rows = []
    for (dr, b), g in d.groupby(["direction", "budget_wh"], sort=False):
        g = g.set_index(["cell", "minus"])
        sp = g.loc[("distance_FP_RS", "distance_FP_OS")]
        pos = g.loc[("distance_RP_OS", "distance_FP_OS")]
        prs = g.loc[("distance_RP_RS", "distance_FP_RS")]
        t = c[(c.direction == dr) & (c.budget_wh == b) & (c.cell == "time_FP")].iloc[0]
        rows.append(dict(direction=dr, budget_wh=b, n_flights=int(sp.n_flights),
                         speed_effect_pp=100 * sp.difference, speed_ci_low_pp=100 * sp.ci95_low, speed_ci_high_pp=100 * sp.ci95_high,
                         speed_effect_positive_ci_excludes_0=bool(sp.ci95_low > 0),
                         power_effect_observed_speed_pp=100 * pos.difference, pos_ci_low_pp=100 * pos.ci95_low, pos_ci_high_pp=100 * pos.ci95_high,
                         power_effect_realized_speed_pp=100 * prs.difference, prs_ci_low_pp=100 * prs.ci95_low, prs_ci_high_pp=100 * prs.ci95_high,
                         time_coverage_pct=100 * t.coverage_macro, time_ci_low_pct=100 * t.ci95_low, time_ci_high_pct=100 * t.ci95_high,
                         time_empirically_conservative=bool(t.ci95_low > .9)))
    f = pd.DataFrame(rows)
    summary = []
    for label, col in (("observed speed (as deployed)", "power_effect_observed_speed_pp"), ("realized mean speed", "power_effect_realized_speed_pp")):
        m = f[col].abs().max()
        arg = f.loc[f[col].abs().idxmax()]
        summary.append(dict(scope=f"power effect, {label}", max_abs_pp=m, at=f"{arg.direction} {arg.budget_wh} Wh",
                            at_most_2pp_holds=bool(m <= 2.0)))
    summary.append(dict(scope="speed effect", min_pp=f.speed_effect_pp.min(), max_pp=f.speed_effect_pp.max(),
                        substantial_portion_supported=bool(f.speed_effect_positive_ci_excludes_0.all())))
    summary.append(dict(scope="time intervals empirically conservative", cells=int(f.time_empirically_conservative.sum()), of=len(f),
                        min_time_coverage_pct=f.time_coverage_pct.min(), max_time_coverage_pct=f.time_coverage_pct.max()))
    f.to_csv(folder / "A1V_scope_check.csv", index=False)
    pd.DataFrame(summary).to_csv(folder / "A1V_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(f.round(2).to_string())
    print(pd.DataFrame(summary).round(2).to_string())
    return "scope check written"


if __name__ == "__main__":
    run("A1V", __file__, main)
