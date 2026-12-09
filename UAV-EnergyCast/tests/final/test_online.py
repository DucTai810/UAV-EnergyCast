"""Causality tests for the EXP73 prequential adapter (run: python -m unittest tests.final.test_online)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from energycast_final.online import adapt_all, adapt_flight, adapt_flight_reference  # noqa: E402


def flight(n=40, seed=0, gaps=True):
    rng = np.random.default_rng(seed)
    step = rng.choice([5, 5, 5, 10, 15], size=n) if gaps else np.full(n, 5)
    t = 29 + np.cumsum(np.r_[0, step[1:]])
    base = rng.normal(200, 20, (n, 60))
    truth = base + rng.normal(15, 10, (n, 60))      # systematic under-forecast to be corrected
    return t, base, truth


class TestOnline(unittest.TestCase):
    def test_vectorised_equals_tick_replay(self):
        for seed in range(4):
            t, base, truth = flight(seed=seed)
            fast, _ = adapt_flight(t, base, truth, .15, 30.)
            slow, ledger = adapt_flight_reference(t, base, truth, .15, 30.)
            np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-9)
            self.assertTrue((ledger.target_time_s <= ledger.matured_at_tick_s).all())
            self.assertTrue((ledger.target_time_s == ledger.origin_s + ledger.step_s).all())

    def test_future_mutation_invariance(self):
        t, base, truth = flight(seed=5)
        ref, _ = adapt_flight(t, base, truth, .4, 50.)
        for i in (0, 3, 17, 39):
            b2, y2 = base.copy(), truth.copy()
            b2[i + 1:] += 1e3                      # forecasts issued after t_i
            for j in range(len(t)):                # observations after t_i
                late = t[j] + np.arange(1, 61) > t[i]
                y2[j, late] -= 1e3
            out, _ = adapt_flight(t, b2, y2, .4, 50.)
            np.testing.assert_allclose(out[i], ref[i], atol=1e-9)

    def test_maturity_timing_alpha_one(self):
        t, base, truth = flight(seed=2, gaps=False)
        out, used = adapt_flight(t, base, truth, 1.0, np.inf)
        for i in range(len(t)):
            for h in (1, 5, 10, 30, 60):
                done = np.flatnonzero(t + h <= t[i])
                expect = 0.0 if not len(done) else truth[done[-1], h - 1] - base[done[-1], h - 1]
                self.assertAlmostEqual(out[i, h - 1], max(0.0, base[i, h - 1] + expect), places=9)
                self.assertEqual(used[i, h - 1], len(done))
        self.assertEqual(used[0].sum(), 0)          # cold start: nothing matured at the first origin

    def test_reset_per_flight_and_order_independence(self):
        t1, b1, y1 = flight(seed=1)
        t2, b2, y2 = flight(seed=2)
        f = np.r_[np.full(len(t1), "a"), np.full(len(t2), "b")]
        o = np.r_[t1, t2]
        base, truth = np.vstack([b1, b2]), np.vstack([y1, y2])
        out = adapt_all(f, o, base, truth, .15, 30.)
        np.testing.assert_allclose(out[:len(t1)], adapt_flight(t1, b1, y1, .15, 30.)[0])
        perm = np.random.default_rng(0).permutation(len(f))
        out_p = adapt_all(f[perm], o[perm], base[perm], truth[perm], .15, 30.)
        np.testing.assert_allclose(out_p, out[perm])
        y2b = y2 + 500.                              # another flight's outcomes cannot leak
        out_b = adapt_all(f, o, base, np.vstack([y1, y2b]), .15, 30.)
        np.testing.assert_allclose(out_b[:len(t1)], out[:len(t1)])

    def test_replay_seek_reconstructs_state_from_prefix(self):
        t, base, truth = flight(seed=7)
        full, _ = adapt_flight(t, base, truth, .05, 20.)
        for k in (1, 10, 25):
            part, _ = adapt_flight(t[:k], base[:k], truth[:k], .05, 20.)
            np.testing.assert_allclose(part, full[:k], atol=1e-9)

    def test_nonnegative_output_and_clip(self):
        t, base, truth = flight(seed=3)
        out, _ = adapt_flight(t, base * 0 + 1., truth * 0 - 100., 1.0, 5.)
        self.assertTrue((out >= 0).all())
        self.assertTrue(np.isclose(out[-1], 0.).all())


if __name__ == "__main__":
    unittest.main()
