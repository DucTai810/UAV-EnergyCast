"""Tests for the EXP64 helpers (unittest; run: python -m unittest discover -s tests/v6)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from energycast_v5.range_tasks import crossing_within  # noqa: E402
from energycast_v6.uncertainty import (censored_lpb_apply, censored_lpb_calibrate, cqr_lower, cqr_two_sided,  # noqa: E402
                                       feasible, finite_quantile, flight_balanced_sample, scenario_bounds,
                                       scenario_crossings)


class V6UncertaintyTests(unittest.TestCase):
    def test_finite_quantile_and_feasibility(self):
        s = np.arange(1, 10, dtype=float)                      # n = 9
        self.assertEqual(finite_quantile(s, .9), 9.0)          # ceil(10 * .9) = 9
        self.assertTrue(np.isinf(finite_quantile(s, .95)))     # ceil(10 * .95) = 10 > 9
        self.assertTrue(feasible(9, .9))
        self.assertFalse(feasible(9, .95))
        self.assertFalse(feasible(8, .9))

    def test_flight_balanced_sample(self):
        fl = np.array(["a"] * 90 + ["b"] * 10)
        idx = flight_balanced_sample(fl, 40, 0)
        self.assertEqual(len(np.unique(idx)), 40)
        share_b = np.mean(fl[idx] == "b")
        self.assertGreater(share_b, .2)                         # b would be 10% under uniform sampling

    def test_zero_residual_scenarios_reproduce_point(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(100, 400, (20, 60))
        v = rng.uniform(0, 10, (20, 60))
        a = rng.uniform(.5, 4, 20)
        tau, dist = scenario_crossings(p, v, a, np.zeros((3, 60)), np.zeros((3, 60)))
        t0, _, d0 = crossing_within(p, v, a)
        np.testing.assert_allclose(dist, np.repeat(d0[:, None], 3, 1))
        np.testing.assert_allclose(tau, np.repeat(t0[:, None], 3, 1))
        lo, hi, low1 = scenario_bounds(dist, .9)
        np.testing.assert_allclose(lo, d0)

    def test_more_power_means_shorter_distance(self):
        p = np.full((1, 60), 200.0)
        v = np.full((1, 60), 5.0)
        a = np.array([2.0])
        _, d = scenario_crossings(p, v, a, np.array([[0.0] * 60, [100.0] * 60]), np.zeros((2, 60)))
        self.assertLess(d[0, 1], d[0, 0])

    def test_cqr_coverage(self):
        rng = np.random.default_rng(2)
        covered, covered_low = [], []
        for _ in range(400):
            y = rng.normal(size=30)
            lo, hi = np.full(30, -.5), np.full(30, .5)             # deliberately too narrow
            q = cqr_two_sided(lo[:19], hi[:19], y[:19], .9)
            covered.append(np.mean((y[19:] >= lo[19:] - q) & (y[19:] <= hi[19:] + q)))
            q1 = cqr_lower(np.zeros(19), y[:19], .9)
            covered_low.append(np.mean(y[19:] >= -q1))
        self.assertGreaterEqual(np.mean(covered), .88)
        self.assertGreaterEqual(np.mean(covered_low), .88)

    def test_censored_lpb_coverage_under_independent_censoring(self):
        rng = np.random.default_rng(3)
        hits = []
        for _ in range(300):
            n = 60
            t = rng.exponential(100, n + 200)
            c = rng.uniform(20, 300, n + 200)                   # independent of t
            point = t * rng.lognormal(0, .3, n + 200)
            event = t <= c
            rec = censored_lpb_calibrate(point[:n], np.where(event[:n], t[:n], np.nan), c[:n], event[:n], .9)
            lb = censored_lpb_apply(point[n:], rec)
            hits.append(np.mean(t[n:] >= lb))
        self.assertGreaterEqual(np.mean(hits), .89)


if __name__ == "__main__":
    unittest.main()
