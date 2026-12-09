"""EXP79 reliability-aware forecast selection (configs/smart_city/EXP79_reliability_selection.json).

Order: (1) per flight, causal matured-error scores and the candidate trajectories at every stored origin;
(2) gamma of policy C fitted on source-validation flights only (asserted); (3) advancement decided on source
calibration flights; (4) source-test and target-test (exposed) results reported as exploratory; (5) causal
per-origin selected trajectories written for the simulator (checkpoints/smart_city/selection, hashes recorded).

Usage: exp79_selection.py
"""
import json
from pathlib import Path

import _scpath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.evaluation import paired
from energycast_smartcity.common import CONFIGS, RESULTS, STORE, RunLog, environment, git_state, rel, result_dir, sha256, utc_now, write_json
from energycast_smartcity.forecasters import DIRECTIONS, METHODS, trajectory
from energycast_smartcity.local_budget import local_budget_distance
from energycast_v5.experiment_data import frames_for

CFG_PATH = CONFIGS / "EXP79_reliability_selection.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
OUT = result_dir("EXP79")
SEL = STORE / "selection"
GAMMAS = (0.8, 1.0, 1.25, 1.5, 2.0)
MATURE, WIN, MIN_N = 10, 20, 10
BOOT = dict(replicates=2000, seed=7901)
REFERENCE = ("Persistence", "Power_CS", "Independent_TCNs", "Independent_EM", "CEM_Net", "Residual_TCN")


def budgets():
    b = json.loads((RESULTS / "EXP74_local_budget_range/budgets_lock.json").read_text(encoding="utf-8"))["budgets"]
    return {d: float(b[d]["source_relative"]["0.5"]) for d in DIRECTIONS}


def rolling_score(err, origins, n_rows):
    """score[i] = mean of err at issuance rows o in [t-29, t-10] (t = origins[i]) with finite err; count of such rows."""
    e = np.full(n_rows + 1, np.nan)
    e[origins] = err
    ok = np.isfinite(e)
    cs = np.r_[0.0, np.cumsum(np.where(ok, e, 0.0))]
    cn = np.r_[0, np.cumsum(ok)]
    hi = origins - MATURE + 1                      # exclusive end: rows <= t-10
    lo = np.maximum(origins - MATURE - WIN + 1, 0)  # rows >= t-29
    hi = np.maximum(hi, lo)
    n = cn[hi] - cn[lo]
    s = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    return s, n


def flight_arrays(d, f, frame):
    z = np.load(STORE / "forecast_store" / d / f"{f}.npz")
    st = {k: z[k] for k in z.files}
    o = st["origin_s"].astype(int)
    p = frame.power_w.to_numpy(float)
    v = frame.hspeed_mps.to_numpy(float)
    n = len(p)
    fut = np.full((len(o), 60), np.nan)
    futv = np.full((len(o), 60), np.nan)
    for i, t in enumerate(o):
        seg = slice(t + 1, min(t + 61, n))
        fut[i, :seg.stop - seg.start] = p[seg]
        futv[i, :seg.stop - seg.start] = v[seg]
    out = dict(origins=o, store=st, true_p=fut, true_v=futv, n_rows=n)
    # matured 10-s errors of MA and ACEM (observed values at o+1..o+10 only, known at o+10)
    obs10_e = fut[:, :MATURE].sum(1) / 3600.0
    obs10_d = futv[:, :MATURE].sum(1)
    rec = []
    for m in ("MovingAverage", "ACEM_Net"):
        pw, sp = trajectory(st, m)
        pe, pd_ = pw[:, :MATURE].sum(1) / 3600.0, sp[:, :MATURE].sum(1)
        ee, ed = np.abs(pe - obs10_e), np.abs(pd_ - obs10_d)
        out[f"score_P_{m}"], out[f"n_P_{m}"] = rolling_score(ee, o, n)
        out[f"score_V_{m}"], out[f"n_V_{m}"] = rolling_score(ed, o, n)
        rec.append(pd.DataFrame(dict(flight_id=f, model=m, issuance_s=o, maturity_s=o + MATURE, predicted_E10_wh=pe, observed_E10_wh=obs10_e,
                                     residual_E10_wh=obs10_e - pe, predicted_D10_m=pd_, observed_D10_m=obs10_d, residual_D10_m=obs10_d - pd_)))
    out["matured_records"] = pd.concat(rec)
    return out


def policy_trajectories(a, gamma):
    st = a["store"]
    pm, vm = trajectory(st, "MovingAverage")
    pa, va = trajectory(st, "ACEM_Net")
    unsup = st["flag_unsupported_regime"].astype(bool)
    flag_p = unsup | st["flag_disagreement_power"].astype(bool)
    flag_v = unsup | st["flag_disagreement_speed"].astype(bool)
    enough_p = (a["n_P_MovingAverage"] >= MIN_N) & (a["n_P_ACEM_Net"] >= MIN_N)
    enough_v = (a["n_V_MovingAverage"] >= MIN_N) & (a["n_V_ACEM_Net"] >= MIN_N)
    with np.errstate(invalid="ignore"):
        ma_p = flag_p | (enough_p & (gamma * a["score_P_MovingAverage"] < a["score_P_ACEM_Net"]))
        ma_v = flag_v | (enough_v & (gamma * a["score_V_MovingAverage"] < a["score_V_ACEM_Net"]))
    sel = (np.where(ma_p[:, None], pm, pa), np.where(ma_v[:, None], vm, va))
    env = (np.maximum(pm, pa), np.minimum(vm, va))
    abstain = flag_p | flag_v | ~enough_p | ~enough_v
    return dict(C=sel, D=env, A=(pm, vm), B=(pa, va), use_ma_p=ma_p, use_ma_v=ma_v, abstain=abstain, flag_p=flag_p, flag_v=flag_v,
                enough_p=enough_p, enough_v=enough_v)


def evaluate(a, trajs, budget, f, role, d, label_cov=None):
    ok = np.isfinite(a["true_p"]).all(1) & np.isfinite(a["true_v"]).all(1) & (a["true_p"] >= 0).all(1) & (a["true_v"] >= 0).all(1)
    if not ok.any():
        return []
    tp, tv = a["true_p"][ok], a["true_v"][ok]
    truth = local_budget_distance(tp, tv, budget)
    rows = []
    for name, (pp, pv) in trajs.items():
        pp, pv = pp[ok], pv[ok]
        pred = local_budget_distance(pp, pv, budget)
        err = pred["distance_m"] - truth["distance_m"]
        cov = np.ones(len(err), bool) if label_cov is None or name != "F" else ~label_cov[ok]
        rows.append(dict(direction=d, role=role, flight_id=f, method=name, origins=int(ok.sum()), covered=int(cov.sum()),
                         e60_ae=float(np.mean(np.abs(pp[cov].sum(1) - tp[cov].sum(1)) / 3600.0)) if cov.any() else np.nan,
                         d60_ae=float(np.mean(np.abs(pv[cov].sum(1) - tv[cov].sum(1)))) if cov.any() else np.nan,
                         thr_ae=float(np.mean(np.abs(err[cov]))) if cov.any() else np.nan,
                         thr_optimistic=float(np.mean(np.maximum(err[cov], 0))) if cov.any() else np.nan))
    return rows


def macro(rows, role, metric):
    r = rows[rows.role == role]
    return {m: g.set_index("flight_id")[metric] for m, g in r.groupby("method")}


def main():
    log = RunLog("EXP79-selection", Path(__file__))
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        man = pd.read_csv(RESULTS / "EXP77_mission_simulator_correction/forecast_store_manifest.csv")
        B = budgets()
        fit, chosen = [], {}
        allrows, cov_rows, mat, hashes = [], [], [], []
        SEL.mkdir(parents=True, exist_ok=True)
        for d in DIRECTIONS:                       # one direction in memory at a time
            fl = man[man.direction == d]
            frames = frames_for(fl.flight_id.tolist())
            data = {d: {r.flight_id: (r.role, flight_arrays(d, r.flight_id, frames[r.flight_id])) for r in fl.itertuples()}}
            del frames
            # ---- (2) fit gamma on source validation only
            rows = []
            for f, (role, a) in data[d].items():
                if role != "source_validation":
                    continue
                assert role == "source_validation"
                for g in GAMMAS:
                    rows += [dict(r, gamma=g) for r in evaluate(a, {"C": policy_trajectories(a, g)["C"]}, B[d], f, role, d)]
            r = pd.DataFrame(rows)
            score = r.groupby("gamma").thr_ae.apply(lambda s: s.groupby(r.loc[s.index, "flight_id"]).mean().mean())
            best = min(GAMMAS, key=lambda g: (round(float(score[g]), 12), -g))
            chosen[d] = best
            fit += [dict(direction=d, gamma=g, source_validation_thr_mae=float(score[g]), chosen=g == best) for g in GAMMAS]
            pd.DataFrame(fit).to_csv(OUT / "gamma_fit_source_validation.csv", index=False)
            write_json(OUT / "selection_lock.json", dict(created_utc=utc_now(), fitted_on="source validation flights only", gamma=chosen,
                                                         config_sha256=sha256(CFG_PATH)))
            # ---- (3)+(4) all candidates on every role
            (SEL / d).mkdir(parents=True, exist_ok=True)
            for f, (role, a) in data[d].items():
                pol = policy_trajectories(a, chosen[d])
                trajs = {"A": pol["A"], "B": pol["B"], "C": pol["C"], "D": pol["D"], "F": pol["C"]}
                for m in REFERENCE:
                    trajs[m] = trajectory(a["store"], m)
                allrows += evaluate(a, trajs, B[d], f, role, d, label_cov=pol["abstain"])
                cov_rows.append(dict(direction=d, role=role, flight_id=f, origins=len(a["origins"]), abstain_F=int(pol["abstain"].sum()),
                                     use_ma_power=int(pol["use_ma_p"].sum()), use_ma_speed=int(pol["use_ma_v"].sum()),
                                     flag_power=int(pol["flag_p"].sum()), flag_speed=int(pol["flag_v"].sum()),
                                     insufficient_matured=int((~pol["enough_p"] | ~pol["enough_v"]).sum())))
                path = SEL / d / f"{f}.npz"
                np.savez_compressed(path, origin_s=a["origins"].astype(np.int32), P_SEL=pol["C"][0].astype(np.float32), V_SEL=pol["C"][1].astype(np.float32),
                                    P_ENV=pol["D"][0].astype(np.float32), V_ENV=pol["D"][1].astype(np.float32), abstain_F=pol["abstain"],
                                    use_ma_power=pol["use_ma_p"], use_ma_speed=pol["use_ma_v"])
                hashes.append(dict(direction=d, flight_id=f, role=role, file=rel(path), sha256=sha256(path)))
                mat.append(a["matured_records"].assign(direction=d, role=role))
        R = pd.DataFrame(allrows)
        R.to_csv(OUT / "per_flight_metrics.csv.gz", index=False)
        pd.DataFrame(cov_rows).to_csv(OUT / "selection_counts.csv", index=False)
        pd.DataFrame(hashes).to_csv(OUT / "selection_store_manifest.csv", index=False)
        M = pd.concat(mat)
        mpath = STORE / "selection" / "matured_records.csv.gz"
        M.to_csv(mpath, index=False)
        M[M.flight_id == M.flight_id.iloc[0]].head(200).to_csv(OUT / "matured_records_sample.csv", index=False)
        summ = []
        for (d, role, m), g in R.groupby(["direction", "role", "method"]):
            summ.append(dict(direction=d, role=role, method=m, flights=g.flight_id.nunique(), origins=int(g.origins.sum()),
                             coverage=float(g.covered.sum() / g.origins.sum()), e60_mae_wh=g.e60_ae.mean(), d60_mae_m=g.d60_ae.mean(),
                             thr_mae_m=g.thr_ae.mean(), thr_optimistic_m=g.thr_optimistic.mean()))
        pd.DataFrame(summ).to_csv(OUT / "summary_by_role.csv", index=False)
        # ---- advancement on source calibration
        adv = dict(created_utc=utc_now(), split="source calibration flights", rule=CFG["advancement"], gamma=chosen, directions={})
        pairs = []
        for d in DIRECTIONS:
            r = R[R.direction == d]
            mae, opt = macro(r, "source_calibration", "thr_ae"), macro(r, "source_calibration", "thr_optimistic")
            res = {}
            k = 0
            for cand, refs in (("C", ("A", "B")), ("D", ("A", "B"))):
                comp = {}
                for ref in refs:
                    for metric, tab in (("thr_mae", mae), ("thr_optimistic", opt)):
                        p = paired(tab[cand], tab[ref], BOOT["replicates"], BOOT["seed"] + k)
                        k += 1
                        comp[f"{metric}_vs_{ref}"] = p
                        pairs.append(dict(direction=d, split="source_calibration", candidate=cand, reference=ref, metric=metric, **p))
                if cand == "C":
                    ok = comp["thr_mae_vs_A"]["ci_high"] < 0 and comp["thr_mae_vs_B"]["ci_high"] < 0 and \
                        comp["thr_optimistic_vs_B"]["candidate_mean"] <= 1.05 * comp["thr_optimistic_vs_B"]["reference_mean"]
                else:
                    ok = comp["thr_optimistic_vs_A"]["ci_high"] < 0 and comp["thr_optimistic_vs_B"]["ci_high"] < 0 and \
                        comp["thr_mae_vs_A"]["candidate_mean"] <= 1.05 * comp["thr_mae_vs_A"]["reference_mean"]
                res[cand] = dict(advances=bool(ok), comparisons=comp)
            adv["directions"][d] = res
        any_adv = any(v[c]["advances"] for v in adv["directions"].values() for c in ("C", "D"))
        adv["E_learned_selector"] = "eligible (C or D advanced somewhere)" if any_adv else \
            "NOT RUN: neither C nor D advanced on source calibration, and the EXP63 A5 learned gate already failed"
        for role in ("source_test", "target_test"):
            for d in DIRECTIONS:
                r = R[R.direction == d]
                mae, opt = macro(r, role, "thr_ae"), macro(r, role, "thr_optimistic")
                for cand in ("C", "D", "F"):
                    for ref in ("A", "B"):
                        for metric, tab in (("thr_mae", mae), ("thr_optimistic", opt)):
                            pairs.append(dict(direction=d, split=role + " (exploratory, exposed)", candidate=cand, reference=ref, metric=metric,
                                              **paired(tab[cand], tab[ref], BOOT["replicates"], BOOT["seed"] + 100)))
        pd.DataFrame(pairs).to_csv(OUT / "paired_comparisons.csv", index=False)
        write_json(OUT / "advancement.json", adv)
        write_json(OUT / "record.json", dict(created_utc=utc_now(), config_sha256=sha256(CFG_PATH), budgets_wh=B, gamma=chosen,
                                             matured_records=dict(file=rel(mpath), sha256=sha256(mpath), rows=len(M)),
                                             methods_reference=list(REFERENCE), environment=environment(), git=git_state()))
        log.close("completed", rel(OUT), note=f"gamma {chosen}; " + ", ".join(f"{d}: C {v['C']['advances']}, D {v['D']['advances']}"
                                                                           for d, v in adv["directions"].items()))
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
