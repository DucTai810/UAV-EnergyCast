"""The Smart City application service reproduces the benchmark and never shows unobserved truth.

Run: python -m unittest tests.smart_city.test_app_service

1. The application's policy tables equal those of the EXP82 benchmark script.
2. A live session (one simulated second per step) gives the same request outcomes as the benchmark's batch run of the
   same episode, policy and configuration.
3. Seeking is deterministic: going back rebuilds the episode and replays it to the same state.
4. The forecast view exposes matured truth only for rows already replayed (row <= current replay row).
5. Mission evaluation is read-only unless committed; committing queues exactly one request.
Skipped if the forecast store (checkpoints/smart_city/forecast_store, git-ignored) has not been built.
"""
import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "smart_city"))

from energycast_smartcity.common import STORE  # noqa: E402

STORE_DIR = STORE / "forecast_store"


@unittest.skipUnless(STORE_DIR.exists(), "forecast store not built")
class TestAppService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from energycast_smartcity.app_service import SmartCityService
        cls.svc = SmartCityService()
        cls.bench = importlib.import_module("exp82_benchmark")

    def test_policy_tables_match_benchmark(self):
        from energycast_smartcity import app_service
        self.assertEqual(app_service.STANDARD, self.bench.STANDARD)
        self.assertEqual(app_service.RISK, self.bench.RISK)

    def _small_episode(self):
        d = self.svc.d
        return "AMOVFLY_within", min(d["fleet_sizes"]), d["seeds"][0], d["allowance"]["beta"][0]

    def test_live_session_matches_benchmark_run(self):
        from energycast_smartcity.episodes import mission_rows, request_rows
        stratum, n, seed, beta = self._small_episode()
        for policy in ("MovingAverage", "RiskAware_Selected"):
            s = self.svc.create_session(stratum, n, seed, beta, policy=policy, gap_mode="strict", reassignment="none")
            while not s.sim.finished():
                s.step(97)
            ep = self.svc.episode(stratum, n, seed)
            rq_bench, ms_bench, _, _ = self.bench.run_job((ep, beta, policy, "0.9", "strict", "R_continuation", "none", "forecast", "test"))
            live_rows = request_rows(s.sim, {})
            keys = sorted(live_rows[0])                 # every per-request field (the benchmark adds only metadata columns)
            self.assertTrue({"request_id", "final_outcome", "first_reason", "wait_s", "attempts"} <= set(keys))
            live = {r["request_id"]: {k: r.get(k) for k in keys} for r in live_rows}
            bench = {r["request_id"]: {k: r.get(k) for k in keys} for r in rq_bench}
            self.assertEqual(set(live), set(bench), policy)
            for rid in bench:
                for k in keys:
                    a, b = live[rid][k], bench[rid][k]
                    if isinstance(b, float) and isinstance(a, float):
                        self.assertTrue((np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9, (policy, rid, k, a, b))
                    else:
                        self.assertEqual(a, b, (policy, rid, k))
            mk = ("request_id", "uid", "station_id", "assigned_s", "outcome", "planned_margin_wh", "remaining_at_end_wh", "consumed_wh", "reserve_violation")
            norm = lambda rows: [tuple(None if (isinstance(r[k], float) and np.isnan(r[k])) else (round(r[k], 9) if isinstance(r[k], float) else r[k])
                                       for k in mk) for r in rows]
            self.assertEqual(norm(mission_rows(s.sim, {})), norm(ms_bench), policy)
            self.assertGreater(len(ms_bench), 0)

    def test_seek_is_deterministic(self):
        stratum, n, seed, beta = self._small_episode()
        a = self.svc.create_session(stratum, n, seed, beta)
        a.seek(360)
        fa = a.frame()
        b = self.svc.create_session(stratum, n, seed, beta)
        b.seek(500)
        b.seek(360)                                   # going back rebuilds and replays
        fb = b.frame()
        strip = lambda f: [(u["uid"], u["state"], u["k"], round(u["remaining_wh"], 9), tuple(round(v, 6) for v in u["xy"])) for u in f["uavs"]]
        self.assertEqual(fa["t"], fb["t"])
        self.assertEqual(strip(fa), strip(fb))
        self.assertEqual(fa["counts"], fb["counts"])
        self.assertEqual([r["id"] for r in fa["recent_decisions"]], [r["id"] for r in fb["recent_decisions"]])

    def test_forecast_view_shows_only_observed_truth(self):
        stratum, n, seed, beta = self._small_episode()
        s = self.svc.create_session(stratum, n, seed, beta)
        s.seek(300)
        checked = 0
        for u in s.frame()["uavs"]:
            d = s.forecast_detail(u["uid"])
            if not d.get("available"):
                continue
            k_now, origin = d["latest_observation_k"], d["origin_k"]
            self.assertLessEqual(origin, k_now)
            self.assertLessEqual(d["matured"]["rows"], k_now - origin)
            self.assertLessEqual(len(d["history"]["power_w"]), 60)
            # pinning an earlier origin: matured rows grow with elapsed replay time but never pass the current row
            if origin - 20 >= 0:
                e = s.forecast_detail(u["uid"], origin_k=origin - 20)
                if e.get("available"):
                    self.assertLessEqual(e["matured"]["rows"], k_now - e["origin_k"])
                    self.assertLessEqual(e["matured"]["rows"], 60)
            checked += 1
        self.assertGreater(checked, 0)

    def test_plan_is_read_only_unless_committed(self):
        stratum, n, seed, beta = self._small_episode()
        s = self.svc.create_session(stratum, n, seed, beta)
        s.seek(420)
        st = next(x for x in s.frame()["stations"] if x["id"] == "S-CENTRAL")
        spec = dict(name="test", kind="bridge_inspection", waypoints=[[st["xy"][0] + 160, st["xy"][1] + 90]], priority=2, service_s=45,
                    reserve_fraction=0.1, route="recorded", max_wait_s=60)
        before = len(s.sim.pending)
        r = s.plan(spec, commit=False)
        self.assertEqual(len(s.sim.pending), before)
        rec = [c["uid"] for c in r["candidates"] if c["outcome"] == "RECOMMENDED"]
        if r["decision"]["outcome"] == "ASSIGN":
            self.assertEqual(rec, [r["decision"]["uid"]])
        else:
            self.assertEqual(rec, [])
        for c in r["candidates"]:
            if c["available"] and c.get("margin_wh") is not None:
                self.assertTrue(np.isfinite(c["margin_wh"]))
        s.plan(spec, commit=True)
        self.assertEqual(len(s.sim.pending), before + 1)


if __name__ == "__main__":
    unittest.main()
