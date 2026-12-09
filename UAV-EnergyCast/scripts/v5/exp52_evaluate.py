"""EXP52 evaluation: Gate B on source validation first (written to disk), then test scoring.

Writes results/EXP52_speed_forecasting/{gate_B.json, metrics_*.csv, paired_*.csv, ...}.
"""
import json
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd

from energycast_v5.common import PROJECT, RESULTS, RunLog, utc_now, write_json
from energycast_v5.metrics import bootstrap_p, holm, macro, paired_bootstrap, trajectory_metrics

CFG = json.loads((PROJECT / "configs/v5/EXP52_speed_forecasting.json").read_text(encoding="utf-8"))
ROOT = RESULTS / "EXP52_speed_forecasting"
DIRS = list(CFG["directions"])
STAT = ("Persistence", "MA30", "SelectedMA", "ConstantAcceleration")
BS = CFG["bootstrap"]


def load(direction, split):
    with np.load(ROOT / direction / f"predictions_{split}.npz") as z:
        return {k: z[k] for k in z.files}


def flight_table(d, models, hover=False):
    keep = d["current_speed"] < 0.5 if hover else np.ones(len(d["flight_id"]), bool)
    rows = []
    for m in models:
        ft = trajectory_metrics(d[m][keep], d["truth_speed"][keep], d["flight_id"][keep], per_hour=False, prefix="s")
        rows.append(ft.assign(model=m))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


METRICS = ["s_end_mae", "s_end_mse", "s_end_bias", "s_cum_mae", "s_cum_mse", "s_cum_bias", "s_cum_over"]


def summarise(ft):
    return macro(ft, ["model", "horizon_s"], METRICS).rename(columns=lambda c: c.replace("s_end", "speed").replace("s_cum", "distance"))


def at60(ft, model):
    g = ft[(ft.model == model) & (ft.horizon_s == 60)].set_index("flight_id")
    return g.s_cum_mae


def main():
    log = RunLog("EXP52-evaluate", Path(__file__))
    try:
        names = {d: [k for k in load(d, "validation") if k not in ("flight_id", "origin_s", "truth_speed", "truth_power", "current_speed")]
                 for d in DIRS}
        models_meta = {d: pd.read_csv(ROOT / d / "models.csv") for d in DIRS}
        # ---------------- Gate B: source validation only ----------------
        gate = dict(evaluated_utc=utc_now(), split="source validation", criteria=CFG["gate_B"], directions={})
        val_tables = []
        for d in DIRS:
            v = load(d, "validation")
            ft = flight_table(v, names[d])
            fth = flight_table(v, names[d], hover=True)
            sm = summarise(ft).assign(direction=d, split="validation", subset="all")
            smh = summarise(fth).assign(direction=d, split="validation", subset="hover") if len(fth) else pd.DataFrame()
            val_tables += [sm, smh]
            d60 = sm[sm.horizon_s == 60].set_index("model").distance_mae
            # Learned candidates: each family's selected feature set (3-seed ensemble; Ridge has one deterministic member).
            learned = [m for m in names[d] if m.endswith("_ensemble")]
            L = min(learned, key=lambda m: d60[m])
            S = min(STAT, key=lambda m: d60[m])
            P = "Persistence"
            spd = sm.groupby("model").speed_mae.mean()
            hov_flights = fth[fth.model == P].flight_id.nunique() if len(fth) else 0
            meta = models_meta[d]

            def crit(m):
                b = paired_bootstrap(at60(ft, m), at60(ft, P), BS["replicates"], BS["seed"])
                c1 = bool(d60[m] <= .90 * d60[P] and b["ci95_high"] < 0)
                c2 = bool(spd[m] <= spd[P])
                if hov_flights >= 5:
                    h60 = summarise(fth).query("horizon_s == 60").set_index("model").distance_mae
                    c3, c3v = bool(h60[m] <= 1.10 * h60[P]), dict(model=h60[m], persistence=h60[P], flights=int(hov_flights))
                else:
                    c3, c3v = True, dict(note="not evaluable (<5 flights with hover origins)", flights=int(hov_flights))
                member = m.replace("_ensemble", "_seed42")
                lat = meta[meta.model == member]
                lat_ms = float(json.loads(lat.latency.iloc[0])["p95_ms"])
                if m.endswith("_ensemble") and not m.startswith("Ridge_"):
                    lat_ms *= 3   # three members run in sequence
                c4 = bool(lat_ms <= 50)
                c5 = bool(np.isfinite(load(d, "validation")[m]).all())
                return dict(B1=c1, B2=c2, B3=c3, B4=c4, B5=c5, distance60_mae=float(d60[m]), persistence_distance60_mae=float(d60[P]),
                            relative_to_persistence=float(d60[m] / d60[P] - 1), bootstrap_vs_persistence=b,
                            mean_speed_mae=float(spd[m]), persistence_mean_speed_mae=float(spd[P]), hover=c3v, latency_p95_ms=lat_ms)
            cl, cs = crit(L), crit(S)
            b6 = paired_bootstrap(at60(ft, L), at60(ft, S), BS["replicates"], BS["seed"] + 1)
            cl["B6"] = bool(d60[L] <= .95 * d60[S] and b6["ci95_high"] < 0)
            cl["bootstrap_vs_simple"] = b6
            l_ok = all(cl[k] for k in ("B1", "B2", "B3", "B4", "B5"))
            s_ok = all(cs[k] for k in ("B1", "B2", "B3", "B4", "B5"))
            if l_ok and cl["B6"]:
                decision, downstream = "PASS", L
            elif l_ok or s_ok:
                decision, downstream = "PARTIAL", S if s_ok else L
            else:
                decision, downstream = "FAIL", P
            gate["directions"][d] = dict(decision=decision, learned_candidate=L, best_simple=S, learned=cl, simple=cs,
                                         downstream_speed_method=downstream)
        dec = [g["decision"] for g in gate["directions"].values()]
        gate["overall"] = "PASS" if all(x == "PASS" for x in dec) else "FAIL" if all(x == "FAIL" for x in dec) else "PARTIAL"
        write_json(ROOT / "gate_B.json", gate)
        print(json.dumps({d: (g["decision"], g["learned_candidate"], g["best_simple"], g["downstream_speed_method"]) for d, g in gate["directions"].items()}, indent=1))

        # ---------------- test scoring (after the gate is on disk) ----------------
        tables, paired, pvals = [t for t in val_tables if len(t)], [], {}
        for d in DIRS:
            g = gate["directions"][d]
            for split in ("source_test", "target_test", "calibration"):
                x = load(d, split)
                ft = flight_table(x, names[d])
                ft.assign(direction=d, split=split).to_csv(ROOT / d / f"flight_metrics_{split}.csv.gz", index=False)
                tables.append(summarise(ft).assign(direction=d, split=split, subset="all"))
                fth = flight_table(x, names[d], hover=True)
                if len(fth):
                    tables.append(summarise(fth).assign(direction=d, split=split, subset="hover"))
                if split == "calibration":
                    continue
                for a, b, label in ((g["learned_candidate"], "Persistence", "L_vs_Persistence"),
                                    (g["best_simple"], "Persistence", "Sstar_vs_Persistence"),
                                    (g["learned_candidate"], g["best_simple"], "L_vs_Sstar"),
                                    (g["downstream_speed_method"], "Persistence", "Downstream_vs_Persistence")):
                    if a == b:
                        continue
                    for h in CFG["horizons_s"]:
                        aa = ft[(ft.model == a) & (ft.horizon_s == h)].set_index("flight_id").s_cum_mae
                        bb = ft[(ft.model == b) & (ft.horizon_s == h)].set_index("flight_id").s_cum_mae
                        r = paired_bootstrap(aa, bb, BS["replicates"], BS["seed"] + h)
                        p = bootstrap_p(aa, bb, BS["replicates"], BS["seed"] + 100 + h)
                        paired.append(dict(direction=d, split=split, comparison=label, model=a, reference=b, horizon_s=h,
                                           metric="distance_mae_m", p_value=p, **r))
                        if h == 60 and label == "L_vs_Persistence":
                            pvals[f"{d}|{split}"] = p
        adj = holm(pvals)
        pdf = pd.DataFrame(paired)
        pdf["holm_p_primary_family"] = [adj.get(f"{r.direction}|{r.split}") if (r.comparison == "L_vs_Persistence" and r.horizon_s == 60) else np.nan
                                        for r in pdf.itertuples()]
        pdf.to_csv(ROOT / "paired_flight_bootstrap.csv", index=False)
        allm = pd.concat(tables, ignore_index=True)
        allm.to_csv(ROOT / "metrics_macro_flight.csv", index=False)
        # seed stability for the selected feature set of each family
        seeds = []
        for d in DIRS:
            for split in ("validation", "source_test", "target_test"):
                sm = allm[(allm.direction == d) & (allm.split == split) & (allm.subset == "all") & (allm.horizon_s == 60)].set_index("model")
                for m in sm.index:
                    if "_seed" in m:
                        seeds.append(dict(direction=d, split=split, model=m, family=m.split("_")[0], feature_set=m.split("_")[1],
                                          seed=int(m.split("seed")[-1]), distance60_mae=sm.loc[m, "distance_mae"]))
        sdf = pd.DataFrame(seeds)
        sdf.to_csv(ROOT / "seed_results.csv", index=False)
        cap = pd.concat([models_meta[d].assign(direction=d) for d in DIRS])
        cap.to_csv(ROOT / "model_capacity_latency.csv", index=False)
        write_json(ROOT / "verification.json", dict(completed_utc=utc_now(), gate_B_written_before_test_scoring=True,
                   gate_B_file_mtime_utc=pd.Timestamp((ROOT / "gate_B.json").stat().st_mtime, unit="s", tz="UTC").isoformat(),
                   holm_primary_family=adj, models_per_direction={d: len(names[d]) for d in DIRS}))
        log.close("completed", "results/EXP52_speed_forecasting/", note=f"Gate B {gate['overall']}")
    except Exception as error:
        log.close("error", note=repr(error))
        raise


if __name__ == "__main__":
    main()
