"""EXP79 candidate E: lightweight learned selector (configs/smart_city/EXP79E_learned_selector.json).

Usage: exp79e_learned_selector.py
"""
import json
from pathlib import Path

import _scpath  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import exp79_selection as X79
from energycast_final.evaluation import paired
from energycast_smartcity.common import CONFIGS, RESULTS, RunLog, rel, result_dir, sha256, utc_now, write_json
from energycast_smartcity.forecasters import DIRECTIONS
from energycast_smartcity.local_budget import local_budget_distance
from energycast_v5.experiment_data import frames_for

CFG_PATH = CONFIGS / "EXP79E_learned_selector.json"
OUT = result_dir("EXP79") / "E_learned_selector"
TAUS = (0.3, 0.4, 0.5, 0.6, 0.7)


def features(a):
    st = a["store"]
    out = []
    for t in ("P", "V"):
        sm, sa = a[f"score_{t}_MovingAverage"], a[f"score_{t}_ACEM_Net"]
        en = (a[f"n_{t}_MovingAverage"] >= X79.MIN_N) & (a[f"n_{t}_ACEM_Net"] >= X79.MIN_N)
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.clip(np.log((sm + 1e-9) / (sa + 1e-9)), -3, 3)
        out += [np.where(en, np.nan_to_num(lr), 0.0), en.astype(float)]
    out += [st["disagreement_speed"].astype(float), st["disagreement_power"].astype(float), st["flag_unsupported_regime"].astype(float)]
    reg = st["regime"].astype(int)
    out += [(reg == i).astype(float) for i in range(5)]
    return np.column_stack(out)


def labels_and_mask(a, budget):
    ok = np.isfinite(a["true_p"]).all(1) & np.isfinite(a["true_v"]).all(1) & (a["true_p"] >= 0).all(1) & (a["true_v"] >= 0).all(1)
    pol = X79.policy_trajectories(a, 1.0)
    truth = local_budget_distance(a["true_p"][ok], a["true_v"][ok], budget)["distance_m"]
    ea = np.abs(local_budget_distance(pol["A"][0][ok], pol["A"][1][ok], budget)["distance_m"] - truth)
    eb = np.abs(local_budget_distance(pol["B"][0][ok], pol["B"][1][ok], budget)["distance_m"] - truth)
    y = np.full(len(ok), -1)
    y[ok] = (ea < eb).astype(int)
    return y, ok, pol


def select(a, proba, tau, pol):
    use = proba > tau
    return np.where(use[:, None], pol["A"][0], pol["B"][0]), np.where(use[:, None], pol["A"][1], pol["B"][1])


def main():
    log = RunLog("EXP79E-learned-selector", Path(__file__))
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        man = pd.read_csv(RESULTS / "EXP77_mission_simulator_correction/forecast_store_manifest.csv")
        B = X79.budgets()
        rows, lock = [], {}
        for d in DIRECTIONS:
            fl = man[man.direction == d]
            frames = frames_for(fl.flight_id.tolist())
            data = {r.flight_id: (r.role, X79.flight_arrays(d, r.flight_id, frames[r.flight_id])) for r in fl.itertuples()}
            del frames
            prep = {}
            for f, (role, a) in data.items():
                y, ok, pol = labels_and_mask(a, B[d])
                prep[f] = (role, a, features(a), y, ok, pol)
            val = [f for f, v in prep.items() if v[0] == "source_validation"]
            assert all(prep[f][0] == "source_validation" for f in val)
            X = np.vstack([prep[f][2][prep[f][4]] for f in val])
            Y = np.concatenate([prep[f][3][prep[f][4]] for f in val])
            G = np.concatenate([[f] * int(prep[f][4].sum()) for f in val])
            mu, sd = X.mean(0), np.maximum(X.std(0), 1e-9)
            # out-of-fold tau on source validation (5 flight-grouped folds)
            rng = np.random.default_rng(7902)
            folds = {f: i % 5 for i, f in enumerate(rng.permutation(val))}
            oof = {}
            for k in range(5):
                tr = np.array([folds[g] != k for g in G])
                clf = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, Y[tr])
                for f in val:
                    if folds[f] == k:
                        oof[f] = clf.predict_proba((prep[f][2] - mu) / sd)[:, 1]
            score = {}
            for tau in TAUS:
                errs = []
                for f in val:
                    role, a, F, y, ok, pol = prep[f]
                    pp, pv = select(a, oof[f], tau, pol)
                    errs += [dict(r, tau=tau) for r in X79.evaluate(a, {"E": (pp, pv)}, B[d], f, role, d)]
                score[tau] = pd.DataFrame(errs).thr_ae.mean()
            tau = min(TAUS, key=lambda t: (round(float(score[t]), 12), -t))
            clf = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, Y)
            lock[d] = dict(tau=tau, oof_scores={str(k): float(v) for k, v in score.items()}, coef=clf.coef_.tolist(), intercept=clf.intercept_.tolist(),
                           feature_mean=mu.tolist(), feature_std=sd.tolist(), training_origins=int(len(Y)), share_ma_better=float(Y.mean()))
            for f, (role, a, F, y, ok, pol) in prep.items():
                pr = clf.predict_proba((F - mu) / sd)[:, 1]
                trajs = {"A": pol["A"], "B": pol["B"], "C": X79.policy_trajectories(a, json.loads((RESULTS / "EXP79_reliability_aware_selection/selection_lock.json").read_text(encoding="utf-8"))["gamma"][d])["C"],
                         "E": select(a, pr, tau, pol)}
                rows += X79.evaluate(a, trajs, B[d], f, role, d)
        R = pd.DataFrame(rows)
        R.to_csv(OUT / "per_flight_metrics.csv.gz", index=False)
        write_json(OUT / "selector_lock.json", dict(created_utc=utc_now(), config_sha256=sha256(CFG_PATH), fitted_on="source validation only", directions=lock))
        adv = dict(created_utc=utc_now(), split="source calibration", directions={})
        pairs = []
        for d in DIRECTIONS:
            r = R[R.direction == d]
            mae, opt = X79.macro(r, "source_calibration", "thr_ae"), X79.macro(r, "source_calibration", "thr_optimistic")
            comp = {f"{m}_vs_{ref}": paired(tab["E"], tab[ref], 2000, 7903) for ref in ("A", "B") for m, tab in (("thr_mae", mae), ("thr_optimistic", opt))}
            ok = comp["thr_mae_vs_A"]["ci_high"] < 0 and comp["thr_mae_vs_B"]["ci_high"] < 0 and \
                comp["thr_optimistic_vs_B"]["candidate_mean"] <= 1.05 * comp["thr_optimistic_vs_B"]["reference_mean"]
            adv["directions"][d] = dict(advances=bool(ok), comparisons=comp)
            for role in ("source_test", "target_test"):
                m2 = X79.macro(r, role, "thr_ae")
                for ref in ("A", "B"):
                    pairs.append(dict(direction=d, split=role + " (exploratory)", reference=ref, **paired(m2["E"], m2[ref], 2000, 7904)))
        pd.DataFrame(pairs).to_csv(OUT / "paired_tests_exploratory.csv", index=False)
        summ = R.groupby(["direction", "role", "method"]).agg(flights=("flight_id", "nunique"), thr_mae_m=("thr_ae", "mean"),
                                                              thr_optimistic_m=("thr_optimistic", "mean"), e60_mae_wh=("e60_ae", "mean")).reset_index()
        summ.to_csv(OUT / "summary_by_role.csv", index=False)
        write_json(OUT / "advancement.json", adv)
        log.close("completed", rel(OUT), note=", ".join(f"{d}: E {v['advances']}" for d, v in adv["directions"].items()))
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main()
