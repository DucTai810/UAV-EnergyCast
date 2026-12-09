"""V5 application and integrity tests (Master Prompt 22): oracle isolation from deployment code,
default-method rule, calibration feedback timing, replay seeking, Return-to-Home accounting and
API/dashboard consistency. Tests that need trained EXP53 models and the EXP55 Gate E file skip
until those results exist; they are never faked."""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np

from energycast_v5 import app_service
from energycast_v5.app_service import METHODS, V5_ARM, V5Service

DEPLOYMENT = [ROOT / "src/energycast_v5/inference.py", ROOT / "src/energycast_v5/app_service.py", ROOT / "web/v5/backend/app.py"]
RESULTS_READY = ((ROOT / "results/EXP53_joint_energy_motion/gates_C_D.json").exists()
                 and (ROOT / "results/EXP55_trajectory_range/gate_E.json").exists())


def bare_service(gates):
    s = V5Service.__new__(V5Service)      # no model loading: only the gate/method logic is exercised
    s.gates, s.banks, s.frames = gates, {}, {}
    return s


class OracleIsolation(unittest.TestCase):
    def test_deployment_code_never_names_an_oracle_or_future_target(self):
        """No identifier in deployable code refers to oracle values or future outcome arrays."""
        banned = ("oracle", "truth", "future_speed", "future_power", "y_future")
        for path in DEPLOYMENT:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            names |= {a.arg for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda)) for a in n.args.args}
            hits = sorted(x for x in names if any(b in x.lower() for b in banned))
            self.assertEqual(hits, [], f"{path.name}: {hits}")

    def test_deployment_code_does_not_import_training_targets(self):
        """Deployable modules do not import the experiment window builders that carry future targets."""
        for path in DEPLOYMENT:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
            self.assertNotIn("task_windows", imported, path.name)
            self.assertNotIn("direction_data", imported if path.name != "inference.py" else set(), path.name)


class DefaultMethodRule(unittest.TestCase):
    def setUp(self):
        self._orig = app_service.v5_arm

    def tearDown(self):
        app_service.v5_arm = self._orig

    def test_v4_stays_default_unless_gates_E_and_H_pass(self):
        app_service.v5_arm = lambda d: ("J_power", "J_speed")
        for gates in ({"E": "PASS", "H": "FAIL"}, {"E": "PARTIAL", "H": "PASS"}, {"E": "NOT_EVALUATED", "H": "NOT_EVALUATED"}):
            self.assertEqual(bare_service(gates)._default_method("AMOVFLY"), "V4 constant speed", gates)

    def test_default_is_the_gate_E_arm(self):
        s = bare_service({"E": "PASS", "H": "PASS"})
        app_service.v5_arm = lambda d: ("J_power", "J_speed")
        self.assertEqual(s._default_method("AMOVFLY"), "Joint CEM-Net")
        self.assertNotIn(V5_ARM, s.methods("AMOVFLY"))
        app_service.v5_arm = lambda d: ("D_power_only", "Downstream")
        self.assertEqual(s._default_method("AMOVFLY"), V5_ARM)
        self.assertEqual(s.methods("AMOVFLY")[V5_ARM], ("D_power_only", "Downstream"))
        self.assertEqual({k: v for k, v in s.methods("AMOVFLY").items() if k != V5_ARM}, METHODS)

    def test_no_gate_E_file_means_no_v5_default(self):
        app_service.v5_arm = lambda d: None
        s = bare_service({"E": "PASS", "H": "PASS"})
        self.assertEqual(s._default_method("M100D"), "V4 constant speed")
        self.assertEqual(s.methods("M100D"), METHODS)

    def test_fleet_without_a_method_uses_the_gate_default(self):
        import inspect
        self.assertIsNone(inspect.signature(V5Service.fleet).parameters["method"].default)
        backend = (Path(__file__).resolve().parents[2] / "web/v5/backend/app.py").read_text(encoding="utf-8")
        front = (Path(__file__).resolve().parents[2] / "web/v5/frontend/src/V5.tsx").read_text(encoding="utf-8")
        self.assertNotIn('"Joint CEM-Net")', backend)          # no hard-coded planning default in the API or the WebSocket
        self.assertIn("method:g.default_method", front)        # the page adopts the gate-derived default


@unittest.skipUnless(RESULTS_READY, "needs EXP53 checkpoints/gates and the EXP55 Gate E file")
class WithModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = V5Service()
        cls.flight = cls.svc.flights["AMOVFLY"][0]

    def test_matured_errors_use_only_outcomes_recorded_by_the_origin(self):
        origin = 150
        out = self.svc.forecast("AMOVFLY", self.flight, origin)
        fr = self.svc.frame_of("AMOVFLY", self.flight)
        self.assertTrue(out["matured"])
        for r in out["matured"]:
            self.assertLessEqual(r["issued_at_s"] + r["horizon_s"], origin)
            rec = fr.power_w.to_numpy(float)[r["issued_at_s"] + 1:r["issued_at_s"] + r["horizon_s"] + 1].sum() / 3600
            self.assertAlmostEqual(r["recorded_energy_wh"], rec, places=3)
        self.assertEqual(max(out["recorded"]["time_s"]), origin)

    def test_replay_seeking_is_stateless(self):
        a = self.svc.forecast("AMOVFLY", self.flight, 120)
        self.svc.forecast("AMOVFLY", self.flight, 300)          # seek forward, then back
        b = self.svc.forecast("AMOVFLY", self.flight, 120)
        for m in a["methods"]:
            np.testing.assert_allclose(a["methods"][m]["energy_wh_at"], b["methods"][m]["energy_wh_at"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(a["methods"][m]["distance_m_at"], b["methods"][m]["distance_m_at"], rtol=0, atol=1e-6)

    def test_return_to_home_margin_accounting(self):
        fl = self.svc.fleet("AMOVFLY", 150, size=5, budget=10.0, reserve=0.1)
        for c in fl["agents"]:
            if c["status"] != "ok" or c["return_to_home"]["margin_wh"] is None:
                continue
            r = c["return_to_home"]
            self.assertAlmostEqual(r["margin_wh"], c["remaining_wh"] - r["return_energy_wh"] - c["reserve_wh"], places=3)
            self.assertEqual(r["advisory"], "FEASIBLE" if r["margin_wh"] >= 0 else "INSUFFICIENT_MARGIN")
            self.assertEqual(r["extrapolated"], r["duration_s"] > 60)
        self.assertTrue(fl["advisory_only"] and fl["simulation"] and not fl["certified_safe"])

    def test_api_returns_the_service_values(self):
        from fastapi.testclient import TestClient
        from web.v5.backend.app import create_app
        client = TestClient(create_app(service=self.svc))
        api = client.get("/api/v5/forecast", params=dict(dataset="AMOVFLY", flight=self.flight, origin=150)).json()
        ref = self.svc.forecast("AMOVFLY", self.flight, 150)
        self.assertEqual(set(api["methods"]), set(ref["methods"]))
        for m in ref["methods"]:
            self.assertEqual(api["methods"][m]["energy_wh_at"], ref["methods"][m]["energy_wh_at"])
            self.assertEqual(api["methods"][m]["distance_m_at"], ref["methods"][m]["distance_m_at"])
        g = client.get("/api/v5/gates", params=dict(dataset="AMOVFLY")).json()
        self.assertEqual(g["methods"], list(self.svc.methods("AMOVFLY")))


if __name__ == "__main__":
    unittest.main()
