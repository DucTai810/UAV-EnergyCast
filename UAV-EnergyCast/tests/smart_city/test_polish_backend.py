"""Backend checks added in the polish phase (UAV_ENERGYCAST_FINAL_POLISH_AND_PREMIUM_UI.md, sections 4.4, 4.6 and 5).

Run: python -m unittest tests.smart_city.test_polish_backend

1. The fold block of the analytics endpoint reproduces EXP87 exactly: eight Speed-TCN minus constant-speed folds (three LOUO, five
   LOSO), every 95% CI below zero, values equal to the stored CSV.
2. Local energy allowance: without an explicit allowance the backend uses remaining - reserve; with an explicit allowance that value is
   used as given (the reserve is not subtracted a second time), and the crossing flag, time and path length follow from the
   returned cumulative curves.
The second test is skipped if the forecast store (git-ignored) has not been built.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from energycast_smartcity.common import STORE  # noqa: E402


class TestFoldAnalytics(unittest.TestCase):
    def test_fold_block_matches_exp87(self):
        from energycast_smartcity import analytics
        a = analytics.load()
        self.assertIn("folds", a)
        rows = [r for r in a["folds"]["rows"] if r["candidate_name"] == "Speed-TCN" and r["reference_name"] == "Constant speed" and r["study"].startswith("EXP57")]
        self.assertEqual(len(rows), 8)
        self.assertEqual(sorted(r["protocol"] for r in rows).count("LOUO"), 3)
        self.assertEqual(sorted(r["protocol"] for r in rows).count("LOSO"), 5)
        self.assertTrue(all(r["ci95_high"] < 0 for r in rows))
        csv = pd.read_csv(ROOT / "results" / "EXP87_refocus_fold_matrix" / "fold_comparisons_60s.csv")
        csv = csv[(csv.subset == "all") & (csv.candidate_name == "Speed-TCN") & (csv.reference_name == "Constant speed")].set_index("fold")
        for r in rows:
            for k in ("difference", "ci95_low", "ci95_high", "model_mean", "reference_mean"):
                self.assertAlmostEqual(r[k], round(float(csv.loc[r["fold"], k]), 5), places=5)
            self.assertEqual(r["n_flights"], int(csv.loc[r["fold"], "n_flights"]))


@unittest.skipUnless((STORE / "forecast_store").exists(), "forecast store not built")
class TestAllowanceSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from energycast_smartcity.app_service import SmartCityService
        cls.svc = SmartCityService()
        cls.s = cls.svc.create_session(stratum="AMOVFLY_within", fleet_size=20, seed=2101, beta=0.6)
        cls.s.seek(600)

    def _uid(self):
        for uid in self.s.sim.order:
            r = self.s.budget(uid)
            if r.get("available"):
                return uid, r
        self.skipTest("no UAV with a complete window at t = 600")

    def test_default_is_net_of_reserve(self):
        uid, r = self._uid()
        self.assertAlmostEqual(r["budget_wh"], round(max(r["remaining_wh"] - r["reserve_wh"], 0.0), 4), places=2)
        self.assertEqual(r["budget_wh"], r["default_budget_wh"])

    def test_explicit_allowance_is_used_as_given(self):
        uid, _ = self._uid()
        r = self.s.budget(uid, 2.0)
        self.assertEqual(r["budget_wh"], 2.0)
        for m, M in r["methods"].items():
            ce, cd = np.asarray(M["cum_energy_wh"]), np.asarray(M["cum_distance_m"])
            self.assertEqual(M["crossed"], bool(ce[-1] >= 2.0), m)
            self.assertEqual(M["truncated"], not M["crossed"], m)
            if M["crossed"]:
                self.assertLessEqual(M["tau_s"], 60.0)
                k = int(np.ceil(M["tau_s"])) - 1
                self.assertGreaterEqual(ce[k] + 1e-4, 2.0 - 1e-3, m)
                self.assertLessEqual(M["distance_m"], cd[k] + 0.1, m)
            else:
                self.assertAlmostEqual(M["distance_m"], cd[-1], delta=0.1)
                self.assertIsNotNone(M["extrapolated_tau_s"])


if __name__ == "__main__":
    unittest.main()
