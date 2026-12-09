"""Model-selection integrity (Master Prompt 22): gates decided on source data before test scoring, selection locks
without target information, the frozen KIOS protocol and its amendment unchanged, and one downstream V5 arm used
consistently by range, missions and the application. Tests whose result files do not exist yet skip; they are never faked."""
import hashlib
import json
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "v5"))
RES = ROOT / "results"


def load(rel):
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def ts(s):
    return datetime.fromisoformat(s[:19] + "+00:00")


GATES = {   # experiment: (gate file, flag key, mtime key)
    "EXP52_speed_forecasting": ("gate_B.json", "gate_B_written_before_test_scoring", "gate_B_file_mtime_utc"),
    "EXP53_joint_energy_motion": ("gates_C_D.json", "gates_written_before_test_scoring", "gates_file_mtime_utc"),
    "EXP55_trajectory_range": ("gate_E.json", "gate_E_written_before_test_scoring", "gate_E_file_mtime_utc"),
    "EXP56_joint_uncertainty": ("gate_F.json", "gate_F_written_before_test_scoring", "gate_F_file_mtime_utc"),
}


class GateTiming(unittest.TestCase):
    def test_gates_written_before_test_scoring(self):
        for exp, (gate, flag, mt) in GATES.items():
            with self.subTest(exp=exp):
                if not (RES / exp / "verification.json").exists():
                    self.skipTest(f"{exp} not run")
                v = load(f"{exp}/verification.json")
                self.assertIs(v[flag], True)
                self.assertLessEqual(ts(v[mt]), ts(v["completed_utc"]))

    def test_gates_are_decided_on_source_data(self):
        self.assertEqual(load("EXP52_speed_forecasting/gate_B.json")["split"], "source validation")
        self.assertTrue(load("EXP53_joint_energy_motion/gates_C_D.json")["split"].startswith("source validation"))
        self.assertTrue(load("EXP55_trajectory_range/gate_E.json")["rule"]["evaluated_on"].startswith("source validation"))
        v = load("EXP56_joint_uncertainty/verification.json")
        self.assertIs(v["calibration_split_only"], True)
        self.assertIs(v["target_labels_used"], False)

    def test_selection_locks_use_no_target_information(self):
        for d in ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY"):
            lock = load(f"EXP52_speed_forecasting/{d}/source_selection_lock.json")
            self.assertIs(lock["target_information_used"], False)
            self.assertLessEqual(ts(lock["created_utc"]), ts(load("EXP52_speed_forecasting/verification.json")["gate_B_file_mtime_utc"]))


class FrozenProtocols(unittest.TestCase):
    @unittest.skipUnless((RES / "EXP57_generalization/independent_protocol.json").exists()
                         and (ROOT / "checkpoints/v5/EXP53_joint_energy_motion").exists(), "KIOS protocol or local checkpoints absent")
    def test_kios_protocol_inputs_unchanged(self):
        import exp57_independent as base
        body = base.verify_protocol()          # raises SystemExit if the protocol, code, checkpoints or selection files changed
        self.assertEqual(body["protocol_sha256"], load("EXP57_generalization/independent/independent_results.json")["protocol_sha256"])

    @unittest.skipUnless((RES / "EXP57_generalization/independent_protocol_amendment_1.json").exists(), "no amendment")
    def test_amendment_is_unchanged_and_labelled_exploratory(self):
        import exp57_independent as base
        a = load("EXP57_generalization/independent_protocol_amendment_1.json")
        body = {k: v for k, v in a.items() if k != "amendment_sha256"}
        self.assertEqual(hashlib.sha256(base._canonical(body).encode()).hexdigest(), a["amendment_sha256"])
        self.assertEqual(a["status_label"], "EXPLORATORY_POST_FREEZE_AMENDMENT")
        r = load("EXP57_generalization/independent/amendment_1/independent_results.json")
        self.assertEqual(r["status_label"], a["status_label"])
        self.assertEqual(r["confirmatory_status"], "NOT_EVALUABLE")
        self.assertEqual(load("EXP57_generalization/independent/independent_results.json")["status"], "NOT_EVALUABLE")


class OneV5Arm(unittest.TestCase):
    def test_range_missions_and_app_use_the_gate_E_arm(self):
        g = load("EXP53_joint_energy_motion/gates_C_D.json")
        v55 = load("EXP55_trajectory_range/verification.json")
        for d, c in v55["combos"].items():
            arm = c["GE_v5"]
            joint_ok = g["directions"][d]["gate_C"] == "PASS" and g["directions"][d]["gate_D"] == "PASS"
            self.assertEqual(arm["power"], "J_power" if joint_ok else "D_power_only")
            self.assertIn(arm["speed"], ("Downstream", "J_speed"))
        if (RES / "EXP58_mission_decisions/state_inventory.csv").exists():
            import pandas as pd
            inv = pd.read_csv(RES / "EXP58_mission_decisions/state_inventory.csv")
            for row in inv.itertuples():
                arm = json.loads(row.v5_arm)
                self.assertEqual((arm["power"], arm["speed"]), (v55["combos"][row.direction]["GE_v5"]["power"],
                                                                 v55["combos"][row.direction]["GE_v5"]["speed"]))
        from energycast_v5.app_service import v5_arm
        for d in v55["combos"]:
            self.assertEqual(tuple(v5_arm(d)), (v55["combos"][d]["GE_v5"]["power"], v55["combos"][d]["GE_v5"]["speed"]))


if __name__ == "__main__":
    unittest.main()
