"""EXP67 numerical-equivalence and causality tests for the V6 application service (unittest).

The optimised service (models loaded once, batched inference, LRU store of immutable historical forecasts,
array-sliced windows) must give the same outputs as the reference composition of the existing functions
(energycast_v5 bank at batch 1, exp65_independent.v6_predict, exp24_neural_predict, EXP63 policy_trajectories,
V5 _matured), to float32 tolerance, and must not read any recorded value after the forecast origin.
The V5 methods shown by V6 must equal the unchanged V5 service. Requires the trained V5/V6 checkpoints.
"""
import ast
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from energycast_v5.app_service import V5Service  # noqa: E402
from energycast_v5.frozen_v4 import exp24_neural_predict  # noqa: E402
from energycast_v5.inference import V5ModelBank, window_at  # noqa: E402
from energycast_v6 import app_service as A  # noqa: E402
from energycast_v6.app_service import ForecastCache, V6Service  # noqa: E402

DS = "AMOVFLY"
D = "AMOVFLY_to_M100D"
TIMING = {"inference_ms", "reused_forecast", "service_ms", "processing_ms", "stages_ms", "cache", "serialization_ms"}
RTOL, ATOL = 1e-5, 2e-4        # float32 arithmetic; values are rounded to 4 decimals by the V5 serialiser


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in TIMING}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def differences(a, b, path=""):
    """Leaves that differ beyond float32 tolerance (floats) or at all (everything else)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [(path, "keys", sorted(set(a) ^ set(b)))]
        for k in a:
            out += differences(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(path, "length", (len(a), len(b)))]
        for i, (x, y) in enumerate(zip(a, b)):
            out += differences(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if not math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL):
            out.append((path, a, b))
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)):
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def arrays_close(a, b):
    return np.allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=RTOL, atol=ATOL)


class Equivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.opt = V6Service(optimised=True)
        cls.ref = V6Service(optimised=False)
        cls.v5 = V5Service()
        cls.flights = cls.opt.flights[DS][:6]

    # ------------------------------------------------------------------ model level
    def test_batched_inference_equals_reference_per_window(self):
        pairs = [(f, o) for f in self.flights[:4] for o in (29, 30, 75, 140)]
        self.opt.prefetch(DS, pairs)
        ms = self.opt.model_set(DS)
        for f, o in pairs:
            a = self.opt.cache.data[(D, f, o, ms)]
            b = self.ref._reference_predict(DS, f, o)
            if b is None:                       # no complete causal window (origin 29: the backward-difference channel starts at row 1)
                self.assertIs(a, A.UNAVAILABLE, (f, o))
                continue
            self.assertEqual(set(a["power"]), set(b["power"]))
            self.assertEqual(set(a["speed"]), set(b["speed"]))
            for k in a["power"]:
                self.assertTrue(arrays_close(a["power"][k], b["power"][k]), (f, o, k))
            for k in a["speed"]:
                self.assertTrue(arrays_close(a["speed"][k], b["speed"][k]), (f, o, k))
            self.assertTrue(np.array_equal(a["window"][0], b["window"][0]) and np.array_equal(a["window"][1], b["window"][1]))
            self.assertEqual(a["regime"]["label"], b["regime"]["label"])
            self.assertEqual(a["reliability"]["flags"], b["reliability"]["flags"])
            self.assertTrue(arrays_close(a["exp19_interval"]["lower_wh"], b["exp19_interval"]["lower_wh"]))
            self.assertTrue(arrays_close(a["exp19_interval"]["upper_wh"], b["exp19_interval"]["upper_wh"]))
            self.assertAlmostEqual(a["acem_gates"]["g_power"], b["acem_gates"]["g_power"], places=5)

    def test_v6_forecaster_equals_exp65_v6_predict_and_experts_for(self):
        w = [window_at(self.opt.frame_of(DS, f), 90) for f in self.flights]
        X5, X3 = np.stack([x[0] for x in w]), np.stack([x[1] for x in w])
        sel = self.opt.selected(DS)
        mine, _ = self.opt._v6_predict(D, sel, X5)
        theirs = A.X65.v6_predict(D, sel, X5)
        for t in theirs:
            self.assertTrue(arrays_close(mine[t], theirs[t]), t)
        bank = V5ModelBank(D, include=A.X65.INCLUDE)
        speed, power = A.X65.experts_for(D, SimpleNamespace(x=X5, x_common3=X3), bank, sel)
        res = self.opt._infer(DS, X5, X3)
        for i, r in enumerate(res):
            self.assertTrue(arrays_close(r["speed"]["V6:" + sel], speed["S_V6"][i]))
            self.assertTrue(arrays_close(r["power"]["V6:" + sel], power["P_V6"][i]))
            self.assertTrue(arrays_close(r["speed"]["Downstream"], speed["S_Downstream"][i]))
            self.assertTrue(arrays_close(r["speed"]["SelectedMA_speed"], speed["S_MA"][i]))
            self.assertTrue(arrays_close(r["power"]["EXP24_StandardTCN"], power["P_EXP24"][i]))
            self.assertTrue(arrays_close(r["power"]["P_Constant"], power["P_Constant"][i]))

    def test_cached_exp24_equals_frozen_function(self):
        w = [window_at(self.opt.frame_of(DS, f), 120) for f in self.flights]
        X3 = np.stack([x[1] for x in w])
        self.assertTrue(arrays_close(self.opt._exp24_predict(D, X3), exp24_neural_predict(D, X3)["ensemble"]))

    def test_policy_equals_frozen_policy_trajectories(self):
        w = [window_at(self.opt.frame_of(DS, f), 200) for f in self.flights]
        X5, X3 = np.stack([x[0] for x in w]), np.stack([x[1] for x in w])
        res = self.opt._infer(DS, X5, X3)
        speed = {k: np.stack([r["speed"][m] for r in res]) for k, m in
                 (("S_V6", "V6:ACEM_G"), ("S_E", "E_speed_only"), ("S_J", "J_speed"), ("S_Downstream", "Downstream"),
                  ("S_MA", "SelectedMA_speed"), ("S_Persistence", "Observed"))} if self.opt.selected(DS) == "ACEM_G" else None
        if speed is None:
            self.skipTest("selected forecaster changed")
        power = {k: np.stack([r["power"][m] for r in res]) for k, m in
                 (("P_V6", "V6:ACEM_G"), ("P_D", "D_power_only"), ("P_J", "J_power"), ("P_EXP24", "EXP24_StandardTCN"),
                  ("P_MA", "SelectedMA_power"), ("P_Constant", "P_Constant"))}
        f, _, aux = A.X63.features(D, SimpleNamespace(x=X5), speed, power)
        z = dict(labels=A.regime_labels(X5), feats=f, ex={A.V: speed, A.P: power}, aux=aux)
        pol, traj, _, reasons = A.X63.policy_trajectories(D, z)
        for key in {pol["adaptive_policy"], pol["v6_range_method"]}:
            for i, r in enumerate(res):
                self.assertTrue(arrays_close(r["speed"]["policy:" + key], traj[(key, A.V)][i]))
                self.assertTrue(arrays_close(r["power"]["policy:" + key], traj[(key, A.P)][i]))
        for i, r in enumerate(res):
            self.assertEqual(r["reliability"]["flags"], {k: bool(reasons[k].iloc[i]) for k in reasons.columns})

    # ------------------------------------------------------------------ application level
    def test_forecast_and_fleet_equal_reference(self):
        for f in self.flights[:2]:
            for o in (31, 64, 150):
                a, b = strip(self.opt.forecast(DS, f, o)), strip(self.ref.forecast(DS, f, o))
                self.assertEqual(differences(a, b), [], (f, o))
        for o in (60, 150):
            a, b = strip(self.opt.fleet(DS, o, 6)), strip(self.ref.fleet(DS, o, 6))
            self.assertEqual(differences(a, b), [], o)

    def test_frame_equals_separate_reference_calls(self):
        f = self.flights[0]
        msg = self.opt.frame(dict(dataset=DS, origin=101, size=5, flight=f))
        self.assertEqual(differences(strip(msg["fleet"]), strip(self.ref.fleet(DS, 101, 5))), [])
        self.assertEqual(differences(strip(msg["forecast"]), strip(self.ref.forecast(DS, f, 101))), [])
        only = self.opt.frame(dict(dataset=DS, origin=102, size=5, flight=f, parts=dict(fleet=False, detail=True)))
        self.assertIsNone(only["fleet"])
        self.assertIsNotNone(only["forecast"])

    def test_v5_methods_unchanged_by_v6(self):
        for o in (64, 180):
            a, b = self.opt.forecast(DS, self.flights[1], o), self.v5.forecast(DS, self.flights[1], o)
            for m, vb in b["methods"].items():
                va = {k: v for k, v in a["methods"][m].items() if k in vb}
                self.assertEqual(differences(strip(va), strip(vb)), [], (o, m))
            self.assertEqual(differences(strip(a["simulated_budget"]), strip(b["simulated_budget"])), [])
            self.assertEqual(a["recorded"], b["recorded"])

    def test_cache_reuse_across_updates_matches_fresh_computation(self):
        f = self.flights[2]
        for o in range(140, 146):
            self.opt.frame(dict(dataset=DS, origin=o, size=6, flight=f))
        fresh = V6Service.__new__(V6Service)
        fresh.__dict__.update({k: v for k, v in self.opt.__dict__.items()})
        fresh.cache = ForecastCache(100)
        fresh._hold = None
        a, b = strip(self.opt.forecast(DS, f, 146)), strip(fresh.forecast(DS, f, 146))
        self.assertEqual(differences(a, b), [])
        self.assertTrue(self.opt.cache.hits > 0)

    def test_unavailable_and_completed_states(self):
        for s in (self.opt, self.ref):
            self.assertEqual(s.forecast(DS, self.flights[0], 10)["status"], "UNAVAILABLE")
            n = len(s.frame_of(DS, self.flights[0])) - 1
            self.assertEqual(s.forecast(DS, self.flights[0], n)["status"], "completed")

    # ------------------------------------------------------------------ causality
    def test_no_value_after_the_origin_is_read(self):
        f, origin = self.flights[3], 130
        pert = V6Service.__new__(V6Service)
        pert.__dict__.update({k: v for k, v in self.opt.__dict__.items()})
        pert.cache, pert._hold, pert._arrays, pert.frames = ForecastCache(100), None, {}, dict(self.opt.frames)
        fr = self.opt.frame_of(DS, f).copy()
        rng = np.random.default_rng(67)
        for c in ("power_w", "hspeed_mps", "haccel_mps2", "vspeed_up_mps", "accel_norm_mps2", "speed3d_mps"):
            fr.loc[fr.index > origin, c] = rng.uniform(0, 900, int((fr.index > origin).sum()))
        pert.frames[f] = fr
        a, b = strip(self.opt.forecast(DS, f, origin)), strip(pert.forecast(DS, f, origin))
        self.assertEqual(differences(a, b), [])
        self.assertEqual(max(a["recorded"]["time_s"]), origin)
        for r in a["matured"]:
            self.assertLessEqual(r["issued_at_s"] + r["horizon_s"], origin)
        self.assertLessEqual(a["regime"]["timeline"]["end_s"], origin)
        self.assertEqual(a["issued_at_s"], origin)

    def test_window_slicing_equals_v5_window_at(self):
        fr = self.opt.frame_of(DS, self.flights[5])
        for o in (0, 28, 29, 30, 77, len(fr) - 2, len(fr) - 1, len(fr)):
            w1, w2 = self.opt._window(DS, self.flights[5], o), window_at(fr, o)
            self.assertEqual(w1 is None, w2 is None, o)
            if w1 is not None:
                self.assertTrue(np.array_equal(w1[0], w2[0]) and np.array_equal(w1[1], w2[1]), o)


class Rules(unittest.TestCase):
    def bare(self, gates6, promoted):
        s = V6Service.__new__(V6Service)
        s.gates, s.gates6, s.banks, s.frames = {"E": "PASS", "H": "FAIL"}, gates6, {}, {}
        s._prom, s._sel, s._policy, s._methods = {DS: promoted}, {D: "ACEM_G"}, {}, {}
        s.optimised = True
        return s

    def test_v4_stays_default_unless_v6_gates_authorise(self):
        for g6, prom in (({"V6-F": "FAIL", "V6-I": "PASS"}, True), ({"V6-F": "PASS", "V6-I": "NOT_EVALUATED"}, True),
                         ({"V6-F": "PASS", "V6-I": "PASS"}, False)):
            self.assertEqual(self.bare(g6, prom)._default_method(DS), "V4 constant speed", (g6, prom))
        self.assertTrue(self.bare({"V6-F": "PASS", "V6-I": "PASS"}, True)._default_method(DS).startswith("V6"))

    def test_missing_gate_file_is_not_evaluated(self):
        orig = A.V6_GATES
        try:
            A.V6_GATES = (("V6-X", "EXP67_runtime_application/does_not_exist.json", "V6_X", "none"),)
            self.assertEqual(A.v6_gate_summary(), {"V6-X": "NOT_EVALUATED"})
        finally:
            A.V6_GATES = orig

    def test_cache_is_bounded_lru(self):
        c = ForecastCache(3)
        for i in range(5):
            c.put(i, i)
        self.assertEqual(list(c.data), [2, 3, 4])
        c.get(2)
        c.put(5, 5)
        self.assertEqual(list(c.data), [4, 2, 5])
        self.assertEqual(c.evictions, 3)

    def test_deployment_code_never_names_an_oracle_or_future_target(self):
        banned = ("oracle", "truth", "future_speed", "future_power", "y_future")
        for path in (ROOT / "src/energycast_v6/app_service.py", ROOT / "web/v6/backend/app.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            hits = sorted(x for x in names if any(b in x.lower() for b in banned))
            self.assertEqual(hits, [], path.name)
            imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
            self.assertFalse(imported & {"task_windows", "direction_data"}, path.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
