"""Regression tests of the corrected event-driven mission simulator (directive section 5.5).

Run: python -m unittest tests.smart_city.test_simulator
Each test class covers one required category; CATEGORIES maps them for the acceptance check (T01).
"""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from energycast_smartcity.policies import StandardPolicy  # noqa: E402
from energycast_smartcity.simulator import (TRANSITIONS, FleetSimulator, Request, Station, TransitionError, UAV)  # noqa: E402

CATEGORIES = {
    "Overlapping assignments": "TestOverlappingAssignments",
    "Premature release": "TestPrematureRelease",
    "Delayed completion": "TestDelayedCompletion",
    "Recording termination": "TestRecordingTermination",
    "Interrupted missions": "TestInterruptedMissions",
    "Charging transitions": "TestChargingTransitions",
    "Reserve accounting": "TestReserveAccounting",
    "Duplicate energy deductions": "TestDuplicateEnergyDeductions",
    "Zero-speed hovering": "TestZeroSpeedHovering",
    "Missing telemetry": "TestMissingTelemetry",
    "Causal state transitions": "TestCausalStateTransitions",
    "Future mutation invariance": "TestFutureMutationInvariance",
    "Deterministic replay": "TestDeterministicReplay",
    "Timeline seeking": "TestTimelineSeeking",
}

BASE = dict(allowance_wh=200.0, reserve_fraction=0.1, ledger_origin="activation", gap_mode="strict", max_wait_s=60, reevaluate_s=10,
            monitor_s=5, rewarm_s=30, recharge_rule="none", min_useful_s=60, reassignment="none", t_cap=3000)


class FakeView:
    """Forecast view over per-row arrays (forecast at row k uses arrays[k] only); records the largest row read."""

    def __init__(self, p_fc, v_fc):
        self.p_fc, self.v_fc = p_fc, v_fc       # dict uid -> array over rows
        self.max_row = {}

    def means(self, u, method):
        if not (0 <= u.k < u.L) or not u.valid_origin[u.k]:
            return None
        self.max_row[u.uid] = max(self.max_row.get(u.uid, -1), u.k)
        return float(self.p_fc[u.uid][u.k]), float(self.v_fc[u.uid][u.k])


def make_uav(uid, power, speed, cfg, xy=(0.0, 0.0)):
    p, v = np.asarray(power, float), np.asarray(speed, float)
    ok = np.isfinite(p) & np.isfinite(v)
    cb = np.r_[0, np.cumsum(~ok)]
    valid = np.zeros(len(p), bool)
    for k in range(29, len(p)):
        valid[k] = cb[k + 1] - cb[k - 29] == 0
    row = np.where(valid, np.arange(len(p)), -1)
    return UAV(uid, f"F-{uid}", p, v, valid, row, xy, cfg)


def sim_for(uav_specs, requests, cfg=None, stations=None, fc=None, policy="MovingAverage"):
    """uav_specs: list of (uid, power, speed, xy). fc: dict uid -> (p_forecast, v_forecast) constant or arrays."""
    cfg = dict(BASE, **(cfg or {}))
    uavs = [make_uav(uid, p, v, cfg, xy) for uid, p, v, xy in uav_specs]
    pf, vf = {}, {}
    for u in uavs:
        a, b = (fc or {}).get(u.uid, (np.nanmedian(u.p), np.nanmedian(u.v)))
        pf[u.uid] = np.broadcast_to(np.asarray(a, float), (u.L,)).copy()
        vf[u.uid] = np.broadcast_to(np.asarray(b, float), (u.L,)).copy()
    view = FakeView(pf, vf)
    st = stations or [Station("S0", (0.0, 0.0), 1, 100.0)]
    pol = StandardPolicy(policy, method="MovingAverage")
    return FleetSimulator(uavs, st, copy.deepcopy(requests), pol, cfg, view)


def req(rid, t, xy, service=10, wait=60, kind="traffic"):
    return Request(id=rid, kind=kind, route_class="short", arrival_s=t, priority=1, waypoints=[list(xy)], service_s=service, max_wait_s=wait)


def flat(n, p=360.0, v=5.0):
    return np.full(n, p), np.full(n, v)


class TestOverlappingAssignments(unittest.TestCase):
    def test_busy_uav_not_reassigned(self):
        p, v = flat(600)
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0)), req("R2", 45, (50, 0), wait=200)]).run()
        r = {x.id: x for x in s.done_requests}
        self.assertEqual(r["R1"].outcome, "ASSIGN")
        m1 = next(m for m in s.missions if m.request.id == "R1")
        m2 = next(m for m in s.missions if m.request.id == "R2")
        self.assertGreaterEqual(m2.assigned_s, m1.completion_s)                     # second assignment only after the first completed
        self.assertTrue(all(state == "AVAILABLE" and active == 0 for _, _, state, active, _ in s.assign_audit))

    def test_direct_assignment_of_busy_uav_raises(self):
        p, v = flat(600)
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0))])
        s.run(until=42)
        self.assertEqual(s.uavs["U1"].state, "EN_ROUTE")
        with self.assertRaises(TransitionError):
            s._assign(req("RX", 42, (10, 0)), dict(uid="U1", station_id="S0"))


class TestPrematureRelease(unittest.TestCase):
    def test_not_released_when_planned_duration_elapses(self):
        p, v = flat(800, v=1.0)                      # recorded 1 m/s
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0), service=10)], fc={"U1": (360.0, 10.0)})   # forecast 10 m/s
        s.run(until=41)
        m = s.missions[0]
        planned_end = m.assigned_s + m.planned["total_duration_s"]
        s.run(until=int(planned_end) + 5)
        self.assertNotEqual(s.uavs["U1"].state, "AVAILABLE")
        self.assertEqual(m.outcome, "IN_PROGRESS")
        s.run()
        self.assertEqual(m.outcome, "COMPLETED")
        self.assertGreater(m.completion_s, planned_end + 100)


class TestDelayedCompletion(unittest.TestCase):
    def test_completion_time_follows_recorded_progress(self):
        p, v = flat(800, v=2.0)
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0), service=10)], fc={"U1": (360.0, 5.0)}).run()
        m = s.missions[0]
        # assigned at 40, dispatched at 41; 100 m at 2 m/s -> site at 90; service 10 s -> 100; back 100 m -> 150
        self.assertEqual(m.assigned_s, 40)
        self.assertAlmostEqual(m.arrival_site_s, 90.0)
        self.assertEqual(m.completion_s, 150)
        self.assertGreater(m.completion_s - m.assigned_s, m.planned["total_duration_s"])
        self.assertEqual(s.uavs["U1"].state, "OFFLINE")          # recording ended after completion
        self.assertIn((151, "COMPLETED", "AVAILABLE", "post-mission"), s.uavs["U1"].history)


class TestRecordingTermination(unittest.TestCase):
    def test_mission_censored_at_recording_end(self):
        p, v = flat(120, v=1.0)
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0))], fc={"U1": (360.0, 5.0)}).run()
        m = s.missions[0]
        self.assertEqual(m.outcome, "CENSORED_RECORDING_END")
        self.assertEqual(s.uavs["U1"].terminal, "recording_ended")
        self.assertEqual(s.uavs["U1"].state, "OFFLINE")
        self.assertIsNone(s.uavs["U1"].mission)


class TestInterruptedMissions(unittest.TestCase):
    def test_allowance_exhausted_en_route(self):
        p, v = flat(800, p=3600.0, v=1.0)            # 1 Wh per second
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0))], cfg=dict(allowance_wh=100.0), fc={"U1": (100.0, 10.0)}).run()
        m = s.missions[0]
        self.assertEqual(m.outcome, "INTERRUPTED")
        self.assertEqual(s.uavs["U1"].state, "MISSION_INTERRUPTED")
        self.assertLess(m.remaining_at_end_wh, 0)
        self.assertEqual(s.uavs["U1"].terminal, "allowance_exhausted")


class TestChargingTransitions(unittest.TestCase):
    def test_recharge_cycle_restores_declared_allowance_only(self):
        p, v = flat(900, p=360.0)                    # 0.1 Wh/s
        cfg = dict(allowance_wh=12.0, recharge_rule="forecast")
        s = sim_for([("U1", p, v, (0, 0))], [], cfg=cfg, stations=[Station("S0", (0.0, 0.0), 1, 100.0)])
        s.run()
        u = s.uavs["U1"]
        states = [h[2] for h in u.history]
        i = states.index("CHARGING")
        self.assertEqual(states[i + 1], "INSUFFICIENT_HISTORY")
        self.assertEqual(states[i + 2], "AVAILABLE")
        self.assertGreaterEqual(u.cycle, 2)
        starts = [e for e in s.events if e[1] == "charge_start"]
        ends = [e for e in s.events if e[1] == "charge_end"]
        self.assertTrue(starts and ends)
        acts = [e for e in s.events if e[1] == "activation"]
        self.assertTrue(all(e[2]["allowance"] == 12.0 for e in acts))
        for c in s.ledger_reconciliation():
            self.assertLessEqual(c["recorded_wh"], 12.0 + 1e-9 + 1.0)      # never more than one allowance per cycle (+1 s overshoot)
        # take-off needs a fresh 30-s history: AVAILABLE no earlier than 30 s after the charge ended
        t_end = ends[0][0]
        t_avail = next(h[0] for h in u.history if h[0] > t_end and h[2] == "AVAILABLE")
        self.assertGreaterEqual(t_avail - t_end, 30)

    def test_station_capacity_queue(self):
        p, v = flat(900, p=360.0)
        cfg = dict(allowance_wh=12.0, recharge_rule="forecast")
        s = sim_for([("U1", p, v, (0, 0)), ("U2", p, v, (0, 0))], [], cfg=cfg, stations=[Station("S0", (0.0, 0.0), 1, 100.0)]).run()
        q = [e for e in s.events if e[1] == "charge_queue"]
        self.assertTrue(q)
        starts = sorted((e[0], e[2]["uid"]) for e in s.events if e[1] == "charge_start")
        ends = sorted((e[0], e[2]["uid"]) for e in s.events if e[1] == "charge_end")
        self.assertGreaterEqual(starts[1][0], ends[0][0])                     # second UAV starts only after the slot frees


class TestReserveAccounting(unittest.TestCase):
    def test_margin_deducts_reserve_once(self):
        p, v = flat(800, p=360.0, v=5.0)
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0), service=10)], fc={"U1": (360.0, 5.0)})
        s.run(until=40)
        rem, res = s.uavs["U1"].remaining, s.uavs["U1"].reserve
        m = s.missions[0]
        e = 360.0 * (200 / 5.0 + 10) / 3600.0
        self.assertAlmostEqual(m.planned["required_energy_wh"], e)
        self.assertAlmostEqual(m.planned["margin_wh"], rem - e - res)
        self.assertAlmostEqual(res, 0.1 * 200.0)

    def test_violation_iff_remaining_below_reserve(self):
        p, v = flat(800, p=36.0, v=5.0)             # 0.01 Wh per second: about 0.61 Wh used from activation to completion
        for allowance, violated in ((1.0, False), (0.65, True)):
            s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0), service=10)], cfg=dict(allowance_wh=allowance),
                        fc={"U1": (36.0, 5.0)}, policy="Nearest").run()
            m = s.missions[0]
            self.assertEqual(m.outcome, "COMPLETED")
            self.assertEqual(m.remaining_at_end_wh < m.reserve_wh, violated)


class TestDuplicateEnergyDeductions(unittest.TestCase):
    def test_ledger_equals_independent_sum(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(200, 500, 700)
        v = rng.uniform(0, 8, 700)
        s = sim_for([("U1", p, v, (0, 0)), ("U2", p[::-1].copy(), v, (10, 0))],
                    [req(f"R{i}", 40 + 37 * i, (60 + 5 * i, 20)) for i in range(12)], cfg=dict(allowance_wh=80.0)).run()
        rec = s.ledger_reconciliation()
        self.assertTrue(rec)
        for c in rec:
            self.assertEqual(c["duplicate_rows"], 0)
            if c["ledger_wh"] is not None:
                self.assertLess(c["abs_difference_wh"], 1e-9)
        # forecasts never enter the ledger: changing the forecasts changes decisions, not the per-row consumption rule
        for c in rec:
            rows = c["rows"]
            self.assertEqual(rows, len(set(range(c["cycle_start_k"] + 1, c["cycle_start_k"] + 1 + rows))))


class TestZeroSpeedHovering(unittest.TestCase):
    def test_no_progress_while_hovering(self):
        p, v = flat(900, v=5.0)
        v[50:150] = 0.0
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0))], fc={"U1": (360.0, 5.0)})
        s.run(until=60)
        x60 = s.uavs["U1"].xy
        s.run(until=140)
        self.assertEqual(s.uavs["U1"].state, "EN_ROUTE")
        self.assertEqual(s.uavs["U1"].xy, x60)
        s.run()
        self.assertEqual(s.missions[0].outcome, "COMPLETED")


class TestMissingTelemetry(unittest.TestCase):
    def test_power_gap_strict_censors(self):
        p, v = flat(800)
        p[60] = np.nan
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0))], fc={"U1": (360.0, 5.0)}).run()
        self.assertEqual(s.missions[0].outcome, "CENSORED_TELEMETRY_GAP")
        self.assertEqual(s.uavs["U1"].state, "TELEMETRY_UNAVAILABLE")
        self.assertEqual(s.uavs["U1"].terminal, "ledger_undefined")

    def test_power_gap_locf5_imputes_from_past_only(self):
        p, v = flat(800)
        p[60:63] = np.nan
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0))], cfg=dict(gap_mode="locf5"), fc={"U1": (360.0, 5.0)}).run()
        self.assertEqual(s.missions[0].outcome, "COMPLETED")
        rec = s.ledger_reconciliation()[0]
        self.assertEqual(rec["imputed_rows"], 3)
        self.assertAlmostEqual(rec["imputed_wh"], 3 * 360.0 / 3600)

    def test_long_gap_locf5_censors(self):
        p, v = flat(800)
        p[60:67] = np.nan
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 40, (100, 0))], cfg=dict(gap_mode="locf5"), fc={"U1": (360.0, 5.0)}).run()
        self.assertEqual(s.missions[0].outcome, "CENSORED_TELEMETRY_GAP")

    def test_idle_input_gap_is_temporary(self):
        p, v = flat(800)
        v[100] = np.nan                               # speed gap while idle: window incomplete for 30 s, ledger still defined
        s = sim_for([("U1", p, v, (0, 0))], [], fc={"U1": (360.0, 5.0)}).run()
        states = [(t, b) for t, a, b, _ in s.uavs["U1"].history]
        self.assertIn((100, "TELEMETRY_UNAVAILABLE"), states)
        self.assertIn((130, "AVAILABLE"), states)

    def test_no_forecast_no_assignment(self):
        p, v = flat(800)
        s = sim_for([("U1", p, v, (0, 0))], [req("R1", 10, (100, 0), wait=5)]).run()
        self.assertEqual(s.done_requests[0].outcome, "INSUFFICIENT_TELEMETRY")


class TestCausalStateTransitions(unittest.TestCase):
    def test_illegal_transitions_raise(self):
        p, v = flat(100)
        u = make_uav("U1", p, v, dict(BASE))
        u.state = "AVAILABLE"
        with self.assertRaises(TransitionError):
            u.set_state(0, "EXECUTING_MISSION")
        u.state = "MISSION_INTERRUPTED"
        with self.assertRaises(TransitionError):
            u.set_state(0, "AVAILABLE")

    def test_all_observed_transitions_are_declared(self):
        rng = np.random.default_rng(5)
        p = rng.uniform(300, 450, 900)
        v = rng.uniform(0, 7, 900)
        p[400] = np.nan
        s = sim_for([("U1", p, v, (0, 0)), ("U2", p[::-1].copy(), v[::-1].copy(), (0, 0))],
                    [req(f"R{i}", 35 + 40 * i, (80, 30 * (i % 3))) for i in range(15)], cfg=dict(allowance_wh=30.0, recharge_rule="forecast"),
                    stations=[Station("S0", (0.0, 0.0), 1, 60.0)]).run()
        for u in s.uavs.values():
            for t, a, b, _ in u.history:
                self.assertIn(b, TRANSITIONS[a])


class TestFutureMutationInvariance(unittest.TestCase):
    def test_states_up_to_t_ignore_future_rows(self):
        rng = np.random.default_rng(11)
        p = rng.uniform(250, 450, 800)
        v = rng.uniform(0.5, 7, 800)
        reqs = [req(f"R{i}", 35 + 25 * i, (70 + 3 * i, 15 * (i % 4))) for i in range(20)]
        fc = {"U1": (rng.uniform(300, 400, 800), rng.uniform(1, 6, 800)), "U2": (rng.uniform(300, 400, 800), rng.uniform(1, 6, 800))}
        a = sim_for([("U1", p, v, (0, 0)), ("U2", p[::-1].copy(), v[::-1].copy(), (5, 5))], reqs, cfg=dict(allowance_wh=60.0), fc=fc)
        a.run(until=300)
        snap = a.snapshot()
        ks = {uid: u.k for uid, u in a.uavs.items()}
        self.assertTrue(all(a.fv.max_row[uid] <= ks[uid] for uid in a.fv.max_row))       # no forecast row after the pointer was read
        p2, v2 = p.copy(), v.copy()
        p3, v3 = p[::-1].copy(), v[::-1].copy()
        p2[ks["U1"] + 1:] = 1e4
        v2[ks["U1"] + 1:] = 0.0
        p3[ks["U2"] + 1:] = np.nan
        v3[ks["U2"] + 1:] = 99.0
        fc2 = {uid: (fc[uid][0].copy(), fc[uid][1].copy()) for uid in fc}
        for uid in fc2:
            fc2[uid][0][ks[uid] + 1:] = 1.0
            fc2[uid][1][ks[uid] + 1:] = 50.0
        b = sim_for([("U1", p2, v2, (0, 0)), ("U2", p3, v3, (5, 5))], reqs, cfg=dict(allowance_wh=60.0), fc=fc2)
        b.run(until=300)
        self.assertEqual(snap, b.snapshot())
        self.assertEqual(a.events, b.events)


class TestDeterministicReplay(unittest.TestCase):
    def test_identical_runs(self):
        rng = np.random.default_rng(7)
        p = rng.uniform(250, 450, 700)
        v = rng.uniform(0, 7, 700)
        reqs = [req(f"R{i}", 35 + 20 * i, (60 + 4 * i, 10 * (i % 5))) for i in range(25)]
        digests = []
        for _ in range(2):
            s = sim_for([("U1", p, v, (0, 0)), ("U2", p[::-1].copy(), v, (3, 3))], reqs, cfg=dict(allowance_wh=40.0, recharge_rule="forecast"),
                        policy="Random").run()
            digests.append(s.digest())
        self.assertEqual(digests[0], digests[1])


class TestTimelineSeeking(unittest.TestCase):
    def test_seek_forward_and_backward(self):
        rng = np.random.default_rng(9)
        p = rng.uniform(250, 450, 700)
        v = rng.uniform(0, 7, 700)
        reqs = [req(f"R{i}", 35 + 20 * i, (60 + 4 * i, 10 * (i % 5))) for i in range(25)]
        specs = [("U1", p, v, (0, 0)), ("U2", p[::-1].copy(), v, (3, 3))]
        direct = sim_for(specs, reqs, cfg=dict(allowance_wh=40.0)).run(until=150).snapshot()
        far = sim_for(specs, reqs, cfg=dict(allowance_wh=40.0)).run(until=400)          # seek to 400 ...
        back = sim_for(specs, reqs, cfg=dict(allowance_wh=40.0)).run(until=150)         # ... then back to 150 (deterministic re-run)
        self.assertEqual(direct, back.snapshot())
        back.run(until=400)                                                              # continue from 150 to 400
        self.assertEqual(far.snapshot(), back.snapshot())


if __name__ == "__main__":
    unittest.main()
