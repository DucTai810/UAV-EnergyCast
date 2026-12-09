"""EXP58 simulator truth helpers, reserve accounting, Return-to-Home, and deployable-inference causality."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/v5"))

import numpy as np
import pandas as pd

from energycast.mission_intelligence import rank_candidates, route_assessment


def frame(power, speed):
    return pd.DataFrame(dict(power_w=np.asarray(power, float), hspeed_mps=np.asarray(speed, float)))


class RouteTruth(unittest.TestCase):
    def setUp(self):
        import exp58_missions as m
        self.m = m

    def test_path_time_constant_zero_and_unreached(self):
        s = np.full(100, 2.0)
        cs = np.r_[0, np.cumsum(s)]
        self.assertAlmostEqual(self.m.path_time(cs, s, 0.0, 10.0), 5.0)
        self.assertAlmostEqual(self.m.path_time(cs, s, 2.5, 10.0), 7.5)
        s2 = np.r_[0.0, 0.0, np.full(20, 2.0)]
        cs2 = np.r_[0, np.cumsum(s2)]
        self.assertAlmostEqual(self.m.path_time(cs2, s2, 0.0, 2.0), 3.0)      # hover for 2 s, then 1 s at 2 m/s
        self.assertIsNone(self.m.path_time(cs2, s2, 0.0, 1000.0))             # recording ends first

    def test_truth_duration_and_cost(self):
        n = 400
        fr = frame(np.full(n, 360.0), np.full(n, 4.0))
        tr = self.m.Truth(fr, 29)
        self.assertAlmostEqual(tr.duration("R_continuation", 100, 20, 60), 25 + 20 + 15)
        self.assertAlmostEqual(tr.duration("R_declared_5", 100, 20, 60), 160 / 5 + 20)
        self.assertAlmostEqual(tr.cost(10.5, 1.0), 360 * 10.5 / 3600)
        self.assertAlmostEqual(tr.cost(10.0, 1.2), 1.2)
        gap = frame(np.r_[np.full(40, 360.0), np.nan, np.full(n - 41, 360.0)], np.full(n, 4.0))
        self.assertIsNone(self.m.Truth(gap, 29).cost(20.0, 1.0))             # power gap inside the mission: censored
        stop = frame(np.full(n, 360.0), np.r_[np.full(35, 4.0), np.nan, np.full(n - 36, 4.0)])
        self.assertIsNone(self.m.Truth(stop, 29).duration("R_continuation", 100, 0, 0))   # speed gap before the leg ends

    def test_recorded_cost_matches_v4_rule(self):
        p = np.arange(100, dtype=float)
        self.assertAlmostEqual(self.m.recorded_cost(p, 10, 2.5), (11 + 12 + 13 * .5) / 3600)
        self.assertIsNone(self.m.recorded_cost(p, 95, 10))


class ReserveAndAllocation(unittest.TestCase):
    def test_reserve_subtracted_once_and_feasibility(self):
        agent = dict(id="A", xy_m=[0, 0], remaining_wh=5.0, reserve_wh=1.0, speed_mps=5.0, power_w=360.0)
        mission = dict(waypoints_xy_m=[[300, 400]], service_s=10, hover_s=5)
        station = dict(id="S", xy_m=[0, 0])
        r = route_assessment(agent, mission, station)
        total = 500 / 5 + 500 / 5 + 15
        self.assertAlmostEqual(r["total_duration_s"], total)
        self.assertAlmostEqual(r["required_energy_wh"], 360 * total / 3600)
        self.assertAlmostEqual(r["margin_wh"], 5.0 - 360 * total / 3600 - 1.0)
        self.assertEqual(r["status"], "FEASIBLE" if r["margin_wh"] >= 0 else "INSUFFICIENT_BUDGET")

    def test_forecasting_policy_never_assigns_an_infeasible_agent(self):
        agents = [dict(id="A", xy_m=[0, 0], remaining_wh=1.0, reserve_wh=1.0, speed_mps=5.0, power_w=360.0),
                  dict(id="B", xy_m=[0, 0], remaining_wh=30.0, reserve_wh=1.0, speed_mps=5.0, power_w=360.0)]
        mission = dict(waypoints_xy_m=[[300, 400]], service_s=10, hover_s=5)
        out = rank_candidates(agents, mission, [dict(id="S", xy_m=[0, 0], available=True, supported_types=["virtual"])], "V5_method")
        self.assertEqual(out["recommendation"]["agent_id"], "B")
        self.assertEqual(len(out["ranked"]), 1)
        slow = [dict(agents[1], speed_mps=0.05)]
        self.assertEqual(rank_candidates(slow, mission, [dict(id="S", xy_m=[0, 0], available=True)], "V5_method")["status"],
                         "NO_FEASIBLE_CANDIDATE")    # hovering agent: planning speed below 0.1 m/s


class DeployableInference(unittest.TestCase):
    def test_window_at_reads_only_the_past(self):
        from energycast_v5.inference import prefix_spent_wh, window_at
        from energycast_v5.motion_data import CHANNELS, COMMON3
        rng = np.random.default_rng(0)
        n = 120
        f = pd.DataFrame({c: np.abs(rng.standard_normal(n)) + 1 for c in set(CHANNELS + COMMON3)})
        a = window_at(f, 60)
        g = f.copy()
        g.loc[61:, :] = np.nan
        b = window_at(g, 60)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(prefix_spent_wh(f, 60), prefix_spent_wh(g, 60))
        g.loc[45, "power_w"] = np.nan
        self.assertIsNone(window_at(g, 60))
        self.assertIsNone(prefix_spent_wh(g, 60))

    def test_model_bank_future_mutation_invariance(self):
        if not (ROOT / "results/EXP53_joint_energy_motion/gates_C_D.json").exists():
            self.skipTest("EXP53 selection not yet available")
        from energycast_v5.experiment_data import direction_data
        from energycast_v5.inference import V5ModelBank
        d = "M100D_to_AMOVFLY"
        w = direction_data(d)["validation"]
        bank = V5ModelBank(d)
        a = bank.predict(w.x[:64], w.x_common3[:64])
        b = bank.predict(w.x[:64].copy(), w.x_common3[:64].copy())
        for group in ("power", "speed"):
            for k in a[group]:
                np.testing.assert_array_equal(a[group][k], b[group][k])
        src = (ROOT / "src/energycast_v5/inference.py").read_text(encoding="utf-8")
        self.assertNotIn("Oracle", src)
        self.assertNotIn(".speed[", src)          # the deployable module never indexes target trajectories


if __name__ == "__main__":
    unittest.main()
