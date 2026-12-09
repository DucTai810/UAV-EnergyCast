"""V5 core tests: causality, future-mutation invariance, window alignment, motion targets,
integration, zero speed, invalid inputs, threshold crossing, censoring, extrapolation,
interval ordering, reserve accounting, reproducibility and historical regressions."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from energycast.operational_range import budget_crossing, estimate_range
from energycast_v5.motion_data import CHANNELS, COMMON3, eligibility, integrate, raw_grid, series, task_windows
from energycast_v5.models import V5Forecaster
from energycast_v5.range_tasks import crossing_within, extrapolated_range
from energycast_v5.training import cumulative, fit_neural, source_statistics
from energycast_v5.uncertainty import conformal_offsets, paired_scenario_bounds, transformed_bounds, v4_score


def synthetic_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    f = pd.DataFrame(dict(time_s=t.astype(float), power_w=200 + 20 * rng.standard_normal(n), hspeed_mps=np.abs(3 + rng.standard_normal(n))))
    f["haccel_mps2"] = np.r_[np.nan, np.diff(f.hspeed_mps)]
    f["vspeed_up_mps"] = .1 * rng.standard_normal(n)
    f["accel_norm_mps2"] = 9.8 + .2 * rng.standard_normal(n)
    f["speed3d_mps"] = np.sqrt(f.hspeed_mps ** 2 + f.vspeed_up_mps ** 2)
    return f


def model(channels=CHANNELS, targets=("power_w", "hspeed_mps"), family="StandardTCN", seed=0):
    torch.manual_seed(seed)
    m = V5Forecaster(family, channels, targets, np.ones(len(channels)), dropout=0.0).eval()
    return m


class Causality(unittest.TestCase):
    def test_tcn_encoder_is_causal_within_the_window(self):
        m = model()
        x = torch.randn(4, len(CHANNELS), 30)
        base = m.encoder(x)
        for k in (5, 17, 29):
            y = x.clone()
            y[:, :, k:] += 5 * torch.randn_like(y[:, :, k:])
            out = m.encoder(y)
            self.assertTrue(torch.allclose(base[:, :, :k], out[:, :, :k], atol=1e-6), k)
            self.assertFalse(torch.allclose(base[:, :, k:], out[:, :, k:]))

    def test_future_mutation_invariance_of_windows_and_predictions(self):
        frame = synthetic_frame()
        w = task_windows({"F": frame}, "joint_task")
        i = len(w.origin_s) // 2
        t = int(w.origin_s[i])
        mutated = frame.copy()
        cols = list(dict.fromkeys(CHANNELS + COMMON3))
        mutated.loc[t + 1:, cols] = mutated.loc[t + 1:, cols].to_numpy() * 3 + 7    # finite, so eligibility is unchanged
        w2 = task_windows({"F": mutated}, "joint_task")
        j = int(np.flatnonzero(w2.origin_s == t)[0])
        np.testing.assert_array_equal(w.x[i], w2.x[j])
        np.testing.assert_array_equal(w.x_common3[i], w2.x_common3[j])
        self.assertFalse(np.allclose(w.power[i], w2.power[j]))      # targets are future values: they do change
        for fam in ("StandardTCN", "GRU", "LSTM", "DLinear"):
            m = model(family=fam)
            with torch.no_grad():
                a, b = m(torch.from_numpy(w.x[i:i + 1])), m(torch.from_numpy(w2.x[j:j + 1]))
            for k in a:
                self.assertTrue(torch.equal(a[k], b[k]), (fam, k))

    def test_window_alignment(self):
        frame = synthetic_frame()
        w = task_windows({"F": frame}, "joint_task")
        for i in (0, len(w.origin_s) - 1):
            t = int(w.origin_s[i])
            np.testing.assert_allclose(w.x[i, -1], frame.loc[t, list(CHANNELS)].to_numpy(float), rtol=1e-6)
            np.testing.assert_allclose(w.x[i, 0], frame.loc[t - 29, list(CHANNELS)].to_numpy(float), rtol=1e-6)
            self.assertAlmostEqual(float(w.power[i, 0]), float(frame.power_w[t + 1]), places=3)
            self.assertAlmostEqual(float(w.speed[i, -1]), float(frame.hspeed_mps[t + 60]), places=4)


class MotionTargets(unittest.TestCase):
    def test_horizontal_speed_acceleration_and_vertical_sign_on_a_recorded_flight(self):
        flight = "UavG_P0A10VarS2_1"
        g = raw_grid(flight)
        s = series(flight, vz_sign=-1.0)
        hs = np.sqrt(g["vx_mps"] ** 2 + g["vy_mps"] ** 2)
        np.testing.assert_allclose(s.hspeed_mps.to_numpy(), hs, equal_nan=True)
        np.testing.assert_allclose(s.haccel_mps2.to_numpy()[1:], np.diff(hs), equal_nan=True)     # backward difference only
        self.assertTrue(np.isnan(s.haccel_mps2.iloc[0]))
        np.testing.assert_allclose(s.vspeed_up_mps.to_numpy(), -g["vz_mps"], equal_nan=True)
        self.assertTrue((s.hspeed_mps.dropna() >= 0).all())
        self.assertTrue((s.power_w.dropna() >= 0).all())

    def test_invalid_inputs_change_eligibility_only_where_they_occur(self):
        frame = synthetic_frame()
        base = eligibility(frame).set_index("origin_s")
        t = int(base.index[base.joint_task][len(base) // 2])
        bad = frame.copy()
        bad.loc[t - 3, "power_w"] = np.nan
        e = eligibility(bad).set_index("origin_s")
        self.assertFalse(e.loc[t, "joint_task"])               # missing input inside the lookback
        self.assertFalse(e.loc[t, "threshold_task"])
        later = e.index[e.index > t + 40][0]
        self.assertTrue(e.loc[later, "joint_task"])            # later windows are unaffected ...
        self.assertFalse(e.loc[later, "threshold_task"])       # ... but no longer have a complete power prefix
        fut = frame.copy()
        fut.loc[t + 30, "hspeed_mps"] = np.nan
        e = eligibility(fut).set_index("origin_s")
        self.assertFalse(e.loc[t, "speed_task"])
        self.assertTrue(e.loc[t, "power_task"])


class Integration(unittest.TestCase):
    def test_energy_and_distance_integration_units(self):
        p, v = np.full((1, 60), 3600.0), np.full((1, 60), 2.0)
        self.assertAlmostEqual(float(integrate(p, True)[0, 59]), 60.0)
        self.assertAlmostEqual(float(integrate(v, False)[0, 59]), 120.0)
        np.testing.assert_allclose(cumulative(p, "power_w"), integrate(p, True))
        np.testing.assert_allclose(cumulative(v, "hspeed_mps"), integrate(v, False))

    def test_zero_speed_and_hover(self):
        m = model(targets=("hspeed_mps",))
        x = np.zeros((2, 30, len(CHANNELS)), np.float32)
        x[:, :, 0] = 150.0
        with torch.no_grad():
            out = m(torch.from_numpy(x))["hspeed_mps"]
        self.assertTrue((out >= 0).all())
        tau, crossed, dist = crossing_within(np.full((1, 60), 360.0), np.zeros((1, 60)), np.array([1.0]))
        self.assertTrue(crossed[0])
        self.assertAlmostEqual(float(tau[0]), 10.0)
        self.assertEqual(float(dist[0]), 0.0)
        t, d, abst = extrapolated_range(np.array([1.0]), np.array([0.0]), np.array([2.0]))
        self.assertFalse(abst[0])
        self.assertAlmostEqual(float(t[0]), 120.0)
        self.assertEqual(float(d[0]), 0.0)


class Crossing(unittest.TestCase):
    def test_crossing_matches_v4_budget_crossing(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(50, 600, (400, 60))
        v = rng.uniform(0, 8, (400, 60))
        a = rng.uniform(0.01, 8, 400)
        a[:5] = p[:5, 0] / 3600 * .3          # crossing inside the first second
        a[5:10] = p[5:10].sum(1) / 3600       # exactly at 60 s
        a[10:15] = 50.0                       # never within 60 s
        tau, crossed, dist = crossing_within(p, v, a)
        for i in range(len(a)):
            ev = budget_crossing(p[i], v[i], a[i])
            self.assertEqual(bool(crossed[i]), bool(ev["event"]))
            if ev["event"]:
                self.assertAlmostEqual(float(tau[i]), ev["time_s"], places=9)
                self.assertAlmostEqual(float(dist[i]), ev["distance_m"], places=9)
            else:
                self.assertEqual(float(tau[i]), 60.0)       # horizon-censored prediction
                self.assertAlmostEqual(float(dist[i]), float(v[i].sum()), places=9)

    def test_linear_interpolation_inside_the_crossing_second(self):
        tau, crossed, dist = crossing_within(np.full((1, 60), 360.0), np.full((1, 60), 2.0), np.array([.15]))
        self.assertAlmostEqual(float(tau[0]), 1.5)
        self.assertAlmostEqual(float(dist[0]), 3.0)

    def test_right_censoring_and_exhaustion(self):
        self.assertFalse(budget_crossing([360, np.nan, 360], [2, 2, 2], .15)["event"])
        self.assertTrue(budget_crossing([360], [2], 0)["already_exhausted"])

    def test_extrapolation_guard_and_labelling(self):
        t, d, abst = extrapolated_range(np.array([0.001, 1.0, 400.0]), np.array([2.0, 2.0, 2.0]), np.array([9.0, 9.0, 9.0]))
        self.assertTrue(abst[0])               # 0.06 W average: outside the V4 guard
        self.assertFalse(abst[1])
        self.assertTrue(abst[2])               # 24 kW average
        self.assertAlmostEqual(float(t[1]), 540.0)
        v4 = estimate_range(1.0, 60, 9.0, 2.0)
        self.assertAlmostEqual(float(d[1]), v4["distance_m"])
        self.assertTrue(v4["extrapolation"])
        self.assertEqual(v4["status"], "FORECAST_EXTRAPOLATION")


class Intervals(unittest.TestCase):
    def test_conformal_offsets_ordered_and_nested(self):
        r = np.random.default_rng(0).standard_normal(500)
        prev = None
        for lv in (0.8, 0.9, 0.95):
            lo, hi = conformal_offsets(r, lv)
            self.assertLessEqual(lo, hi)
            if prev:
                self.assertLessEqual(lo, prev[0])
                self.assertGreaterEqual(hi, prev[1])
            prev = (lo, hi)

    def test_paired_scenario_bounds_ordered(self):
        rng = np.random.default_rng(1)
        e, dd, a = rng.uniform(.5, 5, 50), rng.uniform(0, 300, 50), rng.uniform(.1, 9, 50)
        out = paired_scenario_bounds(e, dd, a, rng.uniform(.7, 1.3, 300), rng.uniform(.5, 1.5, 300), (0.8, 0.9, 0.95))
        for lv in (0.8, 0.9, 0.95):
            lo, hi, low1 = out[lv]
            self.assertTrue((lo <= low1).all() and (low1 <= hi).all())
        self.assertTrue((out[0.95][0] <= out[0.8][0]).all() and (out[0.95][1] >= out[0.8][1]).all())

    def test_transformed_bounds_follow_v4_validity(self):
        lo, hi = transformed_bounds(np.array([1.0, 0.001, 2.0]), np.array([2.0, 1.0, 1.0]), np.array([2.0, 2.0, 2.0]), np.array([9.0, 9.0, 9.0]))
        self.assertAlmostEqual(float(lo[0]), 60 * 9 * 2 / 2.0)
        self.assertAlmostEqual(float(hi[0]), 60 * 9 * 2 / 1.0)
        self.assertTrue(np.isnan(lo[1]) and np.isnan(lo[2]))     # lower energy below 1 W average; crossed bounds

    def test_v4_score_counts_censoring_and_optimism(self):
        y = np.array([100.0, np.nan, 50.0, 200.0])
        s = v4_score(y, np.array([110, 90, 60, 150.0]), np.array([80, 70, 55, 100.0]), np.array([140, 120, 80, 180.0]),
                     np.array([80, 70, 55, 100.0]), np.array([False, True, False, False]), 0.9)
        self.assertEqual(s["censored_origins"], 1)
        self.assertEqual(s["coverage_denominator"], 3)
        self.assertAlmostEqual(s["coverage"], 1 / 3)            # 100 in, 50 below 55, 200 above 180
        self.assertAlmostEqual(s["lower_optimistic_rate"], 1 / 3)


class Reproducibility(unittest.TestCase):
    def test_fit_neural_is_deterministic(self):
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        rng = np.random.default_rng(0)
        x = rng.standard_normal((300, 30, 2)).astype(np.float32) + np.array([200, 3], np.float32)
        y = np.abs(rng.standard_normal((300, 60))).astype(np.float32) + 3
        stats = source_statistics(x, {"hspeed_mps": y}, ("power_w", "hspeed_mps"), [1, 5, 10, 30, 60], {"power_w": 1.0, "hspeed_mps": .05})
        cfg = dict(channels=8, batch_size=64, max_optimizer_updates=40, minimum_optimizer_updates=20, validate_every_updates=20,
                   early_stopping_patience_checks=6, lr_patience_checks=3, minimum_learning_rate=1e-5, gradient_clip=5.0,
                   horizons_s=[1, 5, 10, 30, 60], dropout=.1, positive_output_temperature_fraction=.02)
        data = dict(x=x, y={"hspeed_mps": y}, flight_id=np.repeat(np.arange(30), 10))
        recs = []
        for k in range(2):
            with tempfile.TemporaryDirectory() as d:
                recs.append(fit_neural("t", Path(d), "StandardTCN", ("power_w", "hspeed_mps"), ("hspeed_mps",), stats, data, data, cfg,
                                       42, 1e-3, {"hspeed_mps": 1}, {"hspeed_mps": 1}, {"hspeed_mps": 1}, width=8, resume=False))
        self.assertEqual(recs[0]["source_validation_score"], recs[1]["source_validation_score"])
        self.assertEqual(recs[0]["checkpoint_sha256"], recs[1]["checkpoint_sha256"])


class HistoricalRegression(unittest.TestCase):
    def test_frozen_exp24_and_exp19_reproduce_stored_v4_predictions(self):
        from energycast_v5.experiment_data import direction_data
        from energycast_v5.frozen_v4 import exp19_energy_interval, exp24_neural_predict, exp24_stored
        d = "M100D_to_AMOVFLY"
        w = direction_data(d)["source_test"]
        tcn = exp24_neural_predict(d, w.x_common3)["ensemble"]
        ref = exp24_stored(d, "source_test", "StandardTCN_ensemble", w.flight_id, w.origin_s)
        self.assertLess(float(np.nanmax(np.abs(tcn - ref))), 1e-3)
        e19 = exp19_energy_interval(d, w.x_common3, 0.9)[3]
        ref19 = exp24_stored(d, "source_test", "EXP19_frozen_reference", w.flight_id, w.origin_s)
        self.assertLess(float(np.nanmax(np.abs(np.diff(np.c_[np.zeros(len(e19)), e19 * 3600], axis=1) - ref19))), 1e-2)


@unittest.skipUnless((ROOT / "checkpoints/v5/EXP53_joint_energy_motion").exists() and (ROOT / "checkpoints/v5/EXP52_speed_forecasting").exists(),
                     "local V5 checkpoints absent")
class StoredTrajectories(unittest.TestCase):
    """Power and speed trajectory prediction: the deployable model bank, loaded from the checkpoints, reproduces the
    trajectories that EXP52 and EXP53 stored, including the Gate B downstream speed method used by range and missions."""

    def test_power_and_speed_trajectories_reproduce_stored_predictions(self):
        from energycast_v5.experiment_data import direction_data
        from energycast_v5.inference import V5ModelBank
        d = "AMOVFLY_to_M100D"
        w = direction_data(d)["target_test"]
        out = V5ModelBank(d, include=("D_power_only", "E_speed_only", "Downstream")).predict(w.x, w.x_common3)
        e53 = ROOT / "results/EXP53_joint_energy_motion" / d
        with np.load(e53 / "pred_D_power_only_target_test.npz") as z:
            self.assertLess(float(np.abs(out["power"]["D_power_only"] - z["power_w_ensemble"]).max()), 1e-2)    # W
        with np.load(e53 / "pred_E_speed_only_target_test.npz") as z:
            self.assertLess(float(np.abs(out["speed"]["E_speed_only"] - z["hspeed_mps_ensemble"]).max()), 1e-3)  # m/s
        with np.load(ROOT / "results/EXP52_speed_forecasting" / d / "predictions_target_test.npz") as z:
            self.assertTrue(np.array_equal(z["origin_s"], w.origin_s))
            down = json.loads((ROOT / "results/EXP52_speed_forecasting/gate_B.json").read_text(encoding="utf-8"))["directions"][d]["downstream_speed_method"]
            self.assertLess(float(np.abs(out["speed"]["Downstream"] - z[down]).max()), 1e-3)
        self.assertTrue((out["power"]["D_power_only"] >= 0).all() and (out["speed"]["Downstream"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
