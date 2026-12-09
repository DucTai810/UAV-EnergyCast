"""Corrected event-driven trace-replay mission simulator (directive section 5; EXP77).

The original simulator (scripts/v5/exp58_missions.py, reused by EXP66) is preserved unchanged. It released a UAV at
arrival + planned duration, so a UAV could be assigned again while its recorded trace said it was still flying (4 of
57 planner assignments and 189 of 531 control assignments overlapped), and it moved a UAV to its return station
instantly. This module replaces those rules; nothing here is imported by the frozen scripts.

Model of the world (all synthetic, advisory, trace-driven; no physical aircraft is simulated):
* Each virtual UAV replays one recorded flight in real time. Its replay pointer k is the last recorded row it has
  observed; k advances by one row per simulated second while the UAV is airborne and pauses while it is on the
  ground at a charging station. A UAV is airborne for its whole recording except while charging.
* Recorded-trajectory continuation: after an assignment the UAV keeps its recorded power and ground speed; a route
  leg of length L is covered when the recorded horizontal path length since the leg started reaches L. Service
  time is spent hovering at the task site. Idle UAVs loiter where they are. This is a declared counterfactual
  assumption: the recordings are not responses to the assigned routes.
* Energy ledger: a declared simulated allowance (Wh) is granted when the UAV first has a complete 30-s history
  (activation) or, after charging, at take-off; consumption is the recorded power of every airborne second
  (right rectangles, W x 1 s / 3600). Forecasts never enter the ledger. With ledger_origin="recording_start" the
  ledger instead starts at row 0 (the V4/V5 prefix rule, used only for the controlled comparison).
* Missing telemetry: gap_mode="strict" (primary) treats a missing power value as an unknown consumption, so the
  ledger becomes undefined and the UAV leaves the fleet (TELEMETRY_UNAVAILABLE, terminal; an active mission is
  censored); a missing speed value during a travel leg censors the mission. gap_mode="locf5" (separate sensitivity)
  carries the last observed value forward for gaps of at most 5 s (past values only).
* Completion is causal: a mission is COMPLETED only when the replay shows the UAV back at its station after the
  service; the UAV is released then, never when a predicted duration elapses. If the recording ends first the
  mission is CENSORED (recording termination); if the ledger falls below zero first it is INTERRUPTED.
* Charging (declared model, not a battery model): a UAV on the ground at a station charges for
  charge_s x (1 - remaining / allowance) seconds once a slot is free (FIFO queue, station capacity), and leaves with
  exactly the declared allowance (never more). It then takes off and needs a fresh 30-s history before it is
  AVAILABLE again.
* Policies see only AVAILABLE UAVs and causal forecasts issued at their current pointer (rows <= k). Ground truth
  (future rows) is read only by the replay itself and by the separate counterfactual evaluator.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

STATES = ("OFFLINE", "INSUFFICIENT_HISTORY", "AVAILABLE", "RESERVED", "EN_ROUTE", "EXECUTING_MISSION", "RETURNING", "CHARGING",
          "COMPLETED", "MISSION_INTERRUPTED", "TELEMETRY_UNAVAILABLE")
TERMINAL_REASONS = ("recording_ended", "ledger_undefined", "allowance_exhausted")
# Valid transitions. RETURNING without a mission is a recharge / return-to-home leg. TELEMETRY_UNAVAILABLE is temporary
# while only the forecast window is incomplete and terminal when the ledger is undefined (see UAV.terminal).
TRANSITIONS = {
    "OFFLINE": {"INSUFFICIENT_HISTORY"},
    "INSUFFICIENT_HISTORY": {"AVAILABLE", "TELEMETRY_UNAVAILABLE", "OFFLINE", "MISSION_INTERRUPTED"},
    "AVAILABLE": {"RESERVED", "RETURNING", "CHARGING", "TELEMETRY_UNAVAILABLE", "OFFLINE", "MISSION_INTERRUPTED"},
    "RESERVED": {"EN_ROUTE", "TELEMETRY_UNAVAILABLE", "OFFLINE", "MISSION_INTERRUPTED"},
    "EN_ROUTE": {"EN_ROUTE", "EXECUTING_MISSION", "RETURNING", "TELEMETRY_UNAVAILABLE", "OFFLINE", "MISSION_INTERRUPTED"},
    "EXECUTING_MISSION": {"RETURNING", "TELEMETRY_UNAVAILABLE", "OFFLINE", "MISSION_INTERRUPTED"},
    "RETURNING": {"COMPLETED", "CHARGING", "AVAILABLE", "TELEMETRY_UNAVAILABLE", "OFFLINE", "MISSION_INTERRUPTED"},
    "COMPLETED": {"AVAILABLE", "CHARGING", "TELEMETRY_UNAVAILABLE", "OFFLINE", "MISSION_INTERRUPTED"},
    "CHARGING": {"INSUFFICIENT_HISTORY", "OFFLINE"},
    "MISSION_INTERRUPTED": set(),
    "TELEMETRY_UNAVAILABLE": {"AVAILABLE", "OFFLINE", "MISSION_INTERRUPTED", "RETURNING", "CHARGING"},
}
BUSY = {"RESERVED", "EN_ROUTE", "EXECUTING_MISSION", "RETURNING", "CHARGING", "COMPLETED"}
REQUEST_OUTCOMES = ("ASSIGN", "DEFER", "RECHARGE", "RETURN_TO_HOME", "NO_FEASIBLE_CANDIDATE", "ABSTAIN", "INSUFFICIENT_TELEMETRY",
                    "EXTRAPOLATION_REQUIRED", "NO_AVAILABLE_UAV")
MISSION_OUTCOMES = ("COMPLETED", "INTERRUPTED", "CENSORED_RECORDING_END", "CENSORED_TELEMETRY_GAP", "ABORTED_REASSIGNED", "IN_PROGRESS")


class TransitionError(RuntimeError):
    pass


@dataclass
class Station:
    id: str
    xy: tuple
    capacity: int
    charge_s: float
    available: bool = True
    slots: list = field(default_factory=list)      # uids charging
    queue: list = field(default_factory=list)      # uids waiting (FIFO)

    def as_engine(self):
        return dict(id=self.id, xy_m=[float(self.xy[0]), float(self.xy[1])], available=self.available, capacity=self.capacity,
                    queue=len(self.queue), charge_s=self.charge_s, supported_types=["virtual"])


@dataclass
class Request:
    id: str
    kind: str
    route_class: str
    arrival_s: int
    priority: int
    waypoints: list                 # [[x, y], ...] metres
    service_s: int
    max_wait_s: int = 60
    deadline_s: float | None = None   # latest completion time the planner must respect (None: no completion deadline)
    nominal_total_s: float | None = None   # protocol's nominal mission duration (geometry / v_ref + service), for strata
    attempts: int = 0
    last_eval_s: int = -10 ** 9
    outcome: str | None = None      # final request outcome
    last_reason: str | None = None
    decisions: list = field(default_factory=list)
    requeued_from: str | None = None
    cf: list = field(default_factory=list)   # AVAILABLE UAVs at the first evaluation (evaluation-only snapshot for false rejection)


@dataclass
class MissionRun:
    request: Request
    uid: str
    station_id: str
    assigned_s: int
    planned: dict
    go_len: float
    back_len: float
    start_xy: tuple
    leg: str = "reserved"
    progress: float = 0.0
    service_left: int = 0
    arrival_site_s: float | None = None
    completion_s: float | None = None
    outcome: str = "IN_PROGRESS"
    energy_at_assign_wh: float = 0.0
    remaining_at_end_wh: float | None = None
    reserve_wh: float = 0.0
    consumed_wh: float = 0.0
    abort: dict | None = None


class UAV:
    def __init__(self, uid, flight_id, power, speed, valid_origin, store_row, xy, cfg, launch_s=0):
        self.uid, self.flight_id = uid, flight_id
        self.launch_s = int(launch_s)     # simulated second at which the recording (row 0) starts
        self.p = np.asarray(power, float)
        self.v = np.asarray(speed, float)
        self.L = len(self.p)
        self.valid_origin = np.asarray(valid_origin, bool)     # complete causal 30-s window at row k
        self.store_row = np.asarray(store_row, int)             # row of the forecast store for origin k (-1: none)
        self.xy = (float(xy[0]), float(xy[1]))
        self.cfg = cfg
        self.state, self.since = "OFFLINE", 0
        self.k = -1
        self.terminal = None             # reason once the UAV has left the fleet
        self.allowance = float(cfg["allowance_wh"])
        self.reserve = float(cfg["reserve_fraction"]) * self.allowance
        self.activated = False
        self.ledger_defined = True
        self.consumed = 0.0              # Wh in the current allowance cycle
        self.cycle = 0
        self.cycle_log = []              # per allowance cycle: dict(start_k, rows=[...], imputed=[...])
        self.gap_run, self.vgap_run = 0, 0
        self.last_p, self.last_v = None, None
        self.mission: MissionRun | None = None
        self.rth = None                  # dict(station_id, length, progress, reason) for a return without mission
        self.station_id = None           # station where the UAV is on the ground
        self.charge_end = None
        self.rewarm_left = 0
        self.reserve_breached_cycle = False
        self.history = []                # (t, from, to, reason)

    # ------------------------------------------------------------------ state machine
    def set_state(self, t, new, reason=""):
        if new != self.state and new not in TRANSITIONS[self.state]:
            raise TransitionError(f"{self.uid}: {self.state} -> {new} not allowed ({reason})")
        if new != self.state:
            self.history.append((t, self.state, new, reason))
            self.state, self.since = new, t

    @property
    def remaining(self):
        return self.allowance - self.consumed if self.ledger_defined else None

    def window_ok(self):
        if not (0 <= self.k < self.L) or not self.valid_origin[self.k] or self.store_row[self.k] < 0:
            return False
        # V4 input-quality rule (as EXP58): current power and 10-s mean power >= 1 W
        p = self.p[max(0, self.k - 9):self.k + 1]
        return bool(self.p[self.k] >= 1 and np.isfinite(p).all() and p.mean() >= 1)


class FleetSimulator:
    """One episode: a fleet, a request list, a policy; run() replays second by second.

    cfg keys: allowance_wh, reserve_fraction, ledger_origin ('activation'|'recording_start'), gap_mode ('strict'|'locf5'),
    max_wait_s, reevaluate_s, monitor_s, rewarm_s, recharge_rule ('forecast'|'none'), min_useful_s, reassignment
    ('none'|'monitor_abort'), dispatch_delay_s (1), t_cap.
    """

    def __init__(self, uavs, stations, requests, policy, cfg, forecast_view, reassign_policy=None):
        self.uavs = {u.uid: u for u in uavs}
        self.order = [u.uid for u in uavs]
        self.stations = {s.id: s for s in stations}
        self.requests = sorted(requests, key=lambda r: (r.arrival_s, r.id))
        self.policy, self.cfg, self.fv = policy, cfg, forecast_view
        self.reassign_policy = reassign_policy
        self.t = -1
        self.pending: list[Request] = []
        self.next_req = 0
        self.missions: list[MissionRun] = []
        self.active: dict = {}           # uid -> active MissionRun (the overlap audit reads this and the missions list)
        self.events = []                 # (t, kind, payload)
        self.assign_audit = []           # (t, uid, state_before, active_missions_before)
        self.decision_ms = []
        self.advisories = []
        self.timeline = []
        self.done_requests: list[Request] = []

    # ------------------------------------------------------------------ helpers
    def log(self, kind, **payload):
        self.events.append((self.t, kind, payload))

    def _terminate(self, u: UAV, reason, state):
        if u.mission is not None and u.mission.outcome == "IN_PROGRESS":
            out = {"recording_ended": "CENSORED_RECORDING_END", "ledger_undefined": "CENSORED_TELEMETRY_GAP",
                   "speed_gap": "CENSORED_TELEMETRY_GAP", "allowance_exhausted": "INTERRUPTED"}[reason]
            self._end_mission(u, out)
        if u.station_id and u.uid in self.stations[u.station_id].slots:
            self.stations[u.station_id].slots.remove(u.uid)
        if u.station_id and u.uid in self.stations[u.station_id].queue:
            self.stations[u.station_id].queue.remove(u.uid)
        u.rth = None
        u.set_state(self.t, state, reason)
        u.terminal = reason
        self.log("terminal", uid=u.uid, reason=reason, state=state)

    def _end_mission(self, u: UAV, outcome):
        m = u.mission
        m.outcome = outcome
        m.completion_s = self.t
        self.active.pop(u.uid, None)
        m.remaining_at_end_wh = u.remaining
        m.consumed_wh = (u.consumed - m.energy_at_assign_wh) if u.ledger_defined else None
        self.log("mission_end", uid=u.uid, request=m.request.id, outcome=outcome, remaining=u.remaining)
        u.mission = None

    def _speed_step(self, u: UAV):
        """Recorded horizontal path increment of the current row (m); None if unknown under the gap rule.
        With cfg route_speed_mps set, legs are flown at that declared speed instead (synthetic route-response sensitivity)."""
        if self.cfg.get("route_speed_mps"):
            return float(self.cfg["route_speed_mps"])
        v = u.v[u.k]
        if np.isfinite(v) and v >= 0:
            u.vgap_run, u.last_v = 0, float(v)
            return float(v)
        u.vgap_run += 1
        if self.cfg["gap_mode"] == "locf5" and u.vgap_run <= 5 and u.last_v is not None:
            return u.last_v
        return None

    def _consume(self, u: UAV):
        """Ledger update for the row just observed (airborne seconds only)."""
        if not u.activated or not u.ledger_defined:
            return
        p = u.p[u.k]
        log = u.cycle_log[-1]
        mult = float(self.cfg.get("power_multiplier", 1.0))
        if np.isfinite(p) and p >= 0:
            u.consumed += mult * p / 3600.0
            u.gap_run, u.last_p = 0, float(p)
            log["rows"].append(u.k)
            return
        u.gap_run += 1
        if self.cfg["gap_mode"] == "locf5" and u.gap_run <= 5 and u.last_p is not None:
            u.consumed += mult * u.last_p / 3600.0
            log["imputed"].append((u.k, u.last_p))
            return
        u.ledger_defined = False
        self._terminate(u, "ledger_undefined", "TELEMETRY_UNAVAILABLE")

    def _activate(self, u: UAV, start_k):
        if u.cycle_log:
            u.cycle_log[-1]["ledger_wh_at_end"] = u.consumed if u.ledger_defined else None
        u.activated, u.ledger_defined = True, True
        u.consumed, u.cycle = 0.0, u.cycle + 1
        u.reserve_breached_cycle = False
        u.cycle_log.append(dict(start_k=start_k, start_t=self.t, rows=[], imputed=[]))
        self.log("activation", uid=u.uid, k=start_k, allowance=u.allowance)
        u.cycle_log[-1]["consumed_before"] = 0.0

    # ------------------------------------------------------------------ one second
    def step(self):
        self.t += 1
        t = self.t
        for uid in self.order:
            u = self.uavs[uid]
            if u.terminal is not None:
                continue
            if u.state == "CHARGING":
                self._charging(u)
                continue
            if t < u.launch_s:
                continue                      # not launched yet (staggered launch): OFFLINE, no replay
            # advance the replay by one recorded row
            u.k += 1
            if u.k >= u.L:
                u.k = u.L - 1
                self._terminate(u, "recording_ended", "OFFLINE")
                continue
            if u.state == "OFFLINE":
                u.set_state(t, "INSUFFICIENT_HISTORY", "recording started")
                if self.cfg["ledger_origin"] == "recording_start":
                    self._activate(u, 0)
                    if not (np.isfinite(u.p[0]) and u.p[0] >= 0):
                        u.ledger_defined = False          # V4 prefix rule: a gap since recording start leaves it undefined
                        u.cycle_log[-1]["undefined_at_start"] = True
                continue
            self._consume(u)
            if u.terminal is not None:
                continue
            self._energy_check(u)              # the second just flown is paid before any arrival in it
            if u.terminal is not None:
                continue
            if u.state == "RESERVED":
                u.set_state(t, "EN_ROUTE", "dispatched")
                u.mission.leg = "go"
            if u.mission is not None:
                self._advance_mission(u)
            elif u.rth is not None:
                self._advance_rth(u)
            if u.terminal is not None:
                continue
            self._idle_update(u)
        self._monitor()
        self._requests()
        self._audit()
        self.timeline.append((t, tuple(self.uavs[u].state for u in self.order)))

    def _energy_check(self, u: UAV):
        if not u.activated or not u.ledger_defined:
            return
        rem = u.remaining
        if rem < 0:
            self._terminate(u, "allowance_exhausted", "MISSION_INTERRUPTED" if u.mission is not None else "OFFLINE")
            return
        if rem < u.reserve and not u.reserve_breached_cycle:
            u.reserve_breached_cycle = True
            self.log("reserve_breach", uid=u.uid, state=u.state, remaining=rem, in_mission=u.mission is not None, rth=u.rth is not None)

    def _advance_mission(self, u: UAV):
        m = u.mission
        if m.leg == "go":
            step = self._speed_step(u)
            if step is None:
                self._terminate(u, "speed_gap", "TELEMETRY_UNAVAILABLE")
                return
            m.progress += step
            u.xy = _along(m.start_xy, m.request.waypoints, m.progress)
            if m.progress >= m.go_len:
                over = m.progress - m.go_len
                m.arrival_site_s = self.t - (over / step if step > 0 else 0.0)
                m.leg, m.service_left, m.progress = "service", int(m.request.service_s), 0.0
                u.xy = tuple(m.request.waypoints[-1])
                u.set_state(self.t, "EXECUTING_MISSION", "arrived at task site")
            return
        if m.leg == "service":
            m.service_left -= 1
            if m.service_left <= 0:
                m.leg, m.progress = "back", 0.0
                u.set_state(self.t, "RETURNING", "service complete")
                if m.back_len <= 0:
                    self._arrive_station(u)
            return
        if m.leg == "back":
            step = self._speed_step(u)
            if step is None:
                self._terminate(u, "speed_gap", "TELEMETRY_UNAVAILABLE")
                return
            m.progress += step
            st = self.stations[m.station_id]
            u.xy = _along(tuple(m.request.waypoints[-1]), [list(st.xy)], m.progress)
            if m.progress >= m.back_len:
                self._arrive_station(u)

    def _arrive_station(self, u: UAV):
        m = u.mission
        st = self.stations[m.station_id]
        u.xy = tuple(st.xy)
        u.set_state(self.t, "COMPLETED", "returned to station")
        self._end_mission(u, "COMPLETED")
        self._after_return(u, st.id)

    def _advance_rth(self, u: UAV):
        step = self._speed_step(u)
        if step is None:
            self._terminate(u, "speed_gap", "TELEMETRY_UNAVAILABLE")
            return
        r = u.rth
        r["progress"] += step
        st = self.stations[r["station_id"]]
        u.xy = _along(r["start_xy"], [list(st.xy)], r["progress"])
        if r["progress"] >= r["length"]:
            u.xy = tuple(st.xy)
            self.log("rth_arrival", uid=u.uid, station=st.id, remaining=u.remaining, reason=r["reason"])
            u.rth = None
            self._start_charging(u, st.id)

    def _after_return(self, u: UAV, station_id):
        """A UAV that just completed a mission at a station: charge if the recharge rule says so, else available."""
        if self.cfg["recharge_rule"] != "none" and self.policy.needs_recharge(self, u, at_station=True):
            self._start_charging(u, station_id)

    def _start_charging(self, u: UAV, station_id):
        st = self.stations[station_id]
        u.station_id = station_id
        u.set_state(self.t, "CHARGING", "landed for charging")
        if len(st.slots) < st.capacity:
            self._begin_slot(u, st)
        else:
            st.queue.append(u.uid)
            u.charge_end = None
            self.log("charge_queue", uid=u.uid, station=st.id, position=len(st.queue))

    def _begin_slot(self, u: UAV, st: Station):
        st.slots.append(u.uid)
        frac = 1.0 if not u.ledger_defined else min(1.0, max(0.0, 1.0 - u.remaining / u.allowance))
        u.charge_end = self.t + int(math.ceil(st.charge_s * frac))
        self.log("charge_start", uid=u.uid, station=st.id, remaining=u.remaining, until=u.charge_end)

    def _charging(self, u: UAV):
        st = self.stations[u.station_id]
        if u.charge_end is None:
            if st.queue and st.queue[0] == u.uid and len(st.slots) < st.capacity:
                st.queue.pop(0)
                self._begin_slot(u, st)
            return
        if self.t >= u.charge_end:
            st.slots.remove(u.uid)
            u.charge_end, u.station_id = None, None
            u.ledger_defined = True
            u.set_state(self.t, "INSUFFICIENT_HISTORY", "charged; taking off")
            u.rewarm_left = int(self.cfg["rewarm_s"])
            self._activate(u, u.k)          # new allowance cycle at take-off (the declared allowance, never more)
            self.log("charge_end", uid=u.uid, station=st.id)
            # the next queued UAV starts in its own tick

    def _idle_update(self, u: UAV):
        t = self.t
        if u.state == "COMPLETED":
            if u.since < t:                  # COMPLETED is visible for the second of the return
                u.set_state(t, "AVAILABLE" if u.window_ok() else "TELEMETRY_UNAVAILABLE", "post-mission")
            return
        if u.state == "INSUFFICIENT_HISTORY":
            if u.rewarm_left > 0:
                u.rewarm_left -= 1
                return
            if u.window_ok() and u.ledger_defined:
                if not u.activated:
                    self._activate(u, u.k)
                u.set_state(t, "AVAILABLE", "complete 30-s history")
            return
        if u.state == "AVAILABLE" and not u.window_ok():
            u.set_state(t, "TELEMETRY_UNAVAILABLE", "incomplete input window")
            return
        if u.state == "TELEMETRY_UNAVAILABLE" and u.terminal is None and u.window_ok() and u.ledger_defined and u.activated:
            u.set_state(t, "AVAILABLE", "input window complete again")

    # ------------------------------------------------------------------ advisories, reassignment
    def _monitor(self):
        if self.t % int(self.cfg["monitor_s"]):
            return
        for uid in self.order:
            u = self.uavs[uid]
            if u.terminal is not None:
                continue
            if u.state == "AVAILABLE" and self.cfg["recharge_rule"] != "none" and u.rth is None:
                adv = self.policy.needs_recharge(self, u, at_station=False)
                if adv:
                    self._send_home(u, adv)
            if u.state == "EN_ROUTE" and self.cfg["reassignment"] == "monitor_abort" and u.mission is not None:
                self._maybe_abort(u)

    def _send_home(self, u: UAV, adv: dict):
        st = self.stations[adv["station_id"]]
        length = float(np.hypot(st.xy[0] - u.xy[0], st.xy[1] - u.xy[1]))
        self.advisories.append(dict(t=self.t, uid=u.uid, kind=adv.get("kind", "RECHARGE"), station_id=st.id, remaining_wh=u.remaining,
                                    predicted_return_wh=adv.get("predicted_return_wh"), reserve_wh=u.reserve, distance_m=length,
                                    k=u.k, flight_id=u.flight_id))
        if length <= 1e-9:
            self._start_charging(u, st.id)
            return
        u.rth = dict(station_id=st.id, length=length, progress=0.0, start_xy=u.xy, reason=adv.get("kind", "RECHARGE"))
        u.set_state(self.t, "RETURNING", adv.get("kind", "RECHARGE"))

    def _maybe_abort(self, u: UAV):
        m = u.mission
        dec = self.reassign_policy.check(self, u, m) if self.reassign_policy else None
        if not dec:
            return
        st = self.stations[dec["station_id"]]
        length = float(np.hypot(st.xy[0] - u.xy[0], st.xy[1] - u.xy[1]))
        m.abort = dict(t=self.t, progress_m=m.progress, go_len=m.go_len, reason=dec["reason"], consumed_wh=u.consumed - m.energy_at_assign_wh,
                       remaining_wh=u.remaining, predicted_margin_wh=dec.get("margin_wh"), station_id=st.id)
        self._end_mission(u, "ABORTED_REASSIGNED")
        u.rth = dict(station_id=st.id, length=length, progress=0.0, start_xy=u.xy, reason="ABORT_" + dec["reason"])
        u.set_state(self.t, "RETURNING", "mission aborted: " + dec["reason"])
        req = m.request
        new = Request(id=req.id + "/R", kind=req.kind, route_class=req.route_class, arrival_s=self.t, priority=req.priority + 1,
                      waypoints=req.waypoints, service_s=req.service_s, max_wait_s=req.max_wait_s, requeued_from=req.id)
        self.pending.append(new)
        self.log("reassignment_requeue", uid=u.uid, request=req.id, new_request=new.id, reason=dec["reason"])

    # ------------------------------------------------------------------ requests
    def _requests(self):
        t = self.t
        while self.next_req < len(self.requests) and self.requests[self.next_req].arrival_s <= t:
            self.pending.append(self.requests[self.next_req])
            self.next_req += 1
        if not self.pending:
            return
        self.pending.sort(key=lambda r: (-r.priority, r.arrival_s, r.id))
        keep = []
        for r in self.pending:
            due = r.attempts == 0 or t - r.last_eval_s >= int(self.cfg["reevaluate_s"])
            if due:
                cands = [self.uavs[uid] for uid in self.order if self.uavs[uid].state == "AVAILABLE" and self.uavs[uid].terminal is None]
                r.attempts += 1
                r.last_eval_s = t
                dec = self.policy.decide(self, r, cands)
                if r.attempts == 1 and dec["outcome"] != "ASSIGN":
                    r.cf = [(u.uid, u.flight_id, u.k, u.xy, u.remaining, u.reserve) for u in cands if u.remaining is not None]
                self.decision_ms.append(dec.get("decision_ms", float("nan")))
                r.decisions.append(dict(t=t, outcome=dec["outcome"], reason=dec.get("reason_code"), uid=dec.get("uid"), n_candidates=len(cands),
                                        n_available=sum(1 for u in self.uavs.values() if u.state == "AVAILABLE"),
                                        n_telemetry=sum(1 for u in self.uavs.values() if u.state in ("TELEMETRY_UNAVAILABLE", "INSUFFICIENT_HISTORY")
                                                        and u.terminal is None)))
                if dec["outcome"] == "ASSIGN":
                    self._assign(r, dec)
                    r.outcome = "ASSIGN"
                    self.done_requests.append(r)
                    continue
                r.last_reason = dec["outcome"]
            if t - r.arrival_s >= r.max_wait_s:
                r.outcome = r.last_reason or "NO_AVAILABLE_UAV"
                self.done_requests.append(r)
                self.log("request_expired", request=r.id, outcome=r.outcome)
                continue
            keep.append(r)
        self.pending = keep

    def _assign(self, r: Request, dec: dict):
        u = self.uavs[dec["uid"]]
        active = int(u.uid in self.active)
        self.assign_audit.append((self.t, u.uid, u.state, active, u.mission is not None))
        if u.state != "AVAILABLE" or u.mission is not None or u.terminal is not None:
            raise TransitionError(f"unauthorised assignment of {u.uid} in state {u.state}")
        st = self.stations[dec["station_id"]]
        go = _path_len(u.xy, r.waypoints)
        back = float(np.hypot(st.xy[0] - r.waypoints[-1][0], st.xy[1] - r.waypoints[-1][1]))
        m = MissionRun(request=r, uid=u.uid, station_id=st.id, assigned_s=self.t, planned=dec.get("planned", {}), go_len=go, back_len=back,
                       start_xy=u.xy, energy_at_assign_wh=u.consumed, reserve_wh=u.reserve)
        m.remaining_at_assign_wh = u.remaining
        m.k_at_assign = u.k
        u.mission = m
        self.missions.append(m)
        self.active[u.uid] = m
        u.set_state(self.t, "RESERVED", f"assigned {r.id}")
        self.log("assign", uid=u.uid, request=r.id, station=st.id)

    # ------------------------------------------------------------------ audit and run
    def _audit(self):
        in_progress = [m.uid for m in self.missions if m.outcome == "IN_PROGRESS"]
        if len(in_progress) != len(set(in_progress)):
            raise TransitionError("a UAV holds two active missions")
        if set(in_progress) != set(self.active):
            raise TransitionError("active-mission index inconsistent")
        for uid in self.order:
            u = self.uavs[uid]
            if (u.mission is None) != (uid not in self.active) or (u.mission is not None and self.active[uid] is not u.mission):
                raise TransitionError(f"{uid} mission pointer inconsistent")
            if u.state in ("EN_ROUTE", "EXECUTING_MISSION", "RESERVED") and u.mission is None:
                raise TransitionError(f"{uid} in {u.state} without a mission")
            if u.state == "AVAILABLE" and (u.mission is not None or u.rth is not None):
                raise TransitionError(f"{uid} available while committed")

    def finished(self):
        return all(u.terminal is not None for u in self.uavs.values()) and not self.pending and self.next_req >= len(self.requests)

    def run(self, until=None):
        cap = int(self.cfg.get("t_cap", 100000)) if until is None else int(until)
        while self.t < cap and not (until is None and self.finished()):
            self.step()
        if until is None:
            for r in self.pending:
                r.outcome = r.last_reason or "NO_AVAILABLE_UAV"
                self.done_requests.append(r)
            self.pending = []
        return self

    # ------------------------------------------------------------------ outputs
    def ledger_reconciliation(self):
        """Per UAV and allowance cycle: ledger vs an independent sum of the recorded rows the replay observed."""
        out = []
        for u in self.uavs.values():
            for i, c in enumerate(u.cycle_log):
                last = i == len(u.cycle_log) - 1
                ledger = (u.consumed if u.ledger_defined else None) if last else c.get("ledger_wh_at_end")
                rows = np.asarray(c["rows"], int)
                mult = float(self.cfg.get("power_multiplier", 1.0))
                rec = float(mult * u.p[rows].sum() / 3600.0) if len(rows) else 0.0
                imp = float(mult * sum(p for _, p in c["imputed"]) / 3600.0)
                out.append(dict(uid=u.uid, flight_id=u.flight_id, cycle_start_k=c["start_k"], rows=len(rows), imputed_rows=len(c["imputed"]),
                                recorded_wh=rec, imputed_wh=imp, ledger_wh=ledger,
                                abs_difference_wh=None if ledger is None else abs(ledger - rec - imp),
                                duplicate_rows=int(len(rows) - len(np.unique(rows)))))
        return out

    def snapshot(self):
        """Deterministic state at the current second (used by timeline seeking and its tests)."""
        uavs = {}
        for uid in self.order:
            u = self.uavs[uid]
            uavs[uid] = (u.state, u.k, round(u.consumed, 12), u.ledger_defined, u.terminal, round(u.xy[0], 9), round(u.xy[1], 9),
                         None if u.mission is None else (u.mission.request.id, u.mission.leg, round(u.mission.progress, 9), u.mission.service_left),
                         None if u.rth is None else (u.rth["station_id"], round(u.rth["progress"], 9)), u.charge_end, u.rewarm_left, u.cycle)
        return dict(t=self.t, uavs=uavs, pending=sorted(r.id for r in self.pending), done=sorted((r.id, r.outcome) for r in self.done_requests),
                    stations={k: (tuple(s.slots), tuple(s.queue)) for k, s in self.stations.items()})

    def digest(self):
        h = hashlib.sha256()
        h.update(json.dumps([(t, k, sorted((a, str(b)) for a, b in p.items())) for t, k, p in self.events], default=str).encode())
        h.update(json.dumps(self.timeline).encode())
        return h.hexdigest()


def _path_len(start, waypoints):
    pts = [tuple(start)] + [tuple(w) for w in waypoints]
    return float(sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])))


def _along(start, waypoints, s):
    """Position after path length s along start -> waypoints (clamped at the end)."""
    pts = [tuple(start)] + [tuple(w) for w in waypoints]
    for a, b in zip(pts, pts[1:]):
        seg = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        if s <= seg or seg == 0 and s <= 0:
            f = 0.0 if seg == 0 else s / seg
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
        s -= seg
    return pts[-1]
