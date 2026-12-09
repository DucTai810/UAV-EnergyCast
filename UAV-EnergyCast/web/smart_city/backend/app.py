"""UAV-EnergyCast - Smart City UAV Intelligence Platform: local application backend (directive sections 11-12).

All scientific values come from energycast_smartcity.app_service (the modules used by EXP77-EXP83) and from stored
result files. The earlier V4/V5/V6 applications under web/ are unchanged and still run on their own.

Routes (JSON):
  GET  /api/sc/health                     service, version, causality statement
  GET  /api/sc/scenarios                  EXP78 strata, fleet sizes, seeds, allowance levels, policies with status
  POST /api/sc/session                    new live episode {stratum, fleet_size, seed, beta, policy?}
  GET  /api/sc/session/{sid}/frame        current fleet frame (also streamed over the WebSocket)
  POST /api/sc/session/{sid}/seek         {t}: deterministic replay to simulated second t
  GET  /api/sc/session/{sid}/forecast     ?uid&origin_k: multi-method forecasts, horizons, intervals, matured truth
  GET  /api/sc/session/{sid}/live_check   ?uid: re-run every frozen model on the recorded window and compare with the store
  GET  /api/sc/session/{sid}/budget       ?uid&budget_wh: local energy-budget distance per method
  POST /api/sc/session/{sid}/plan         synthetic mission -> candidate table and decision (commit=true queues it)
  GET  /api/sc/session/{sid}/charging     stations, queues, return energy, advisories, interrupted/aborted missions
  GET  /api/sc/analytics                  stored research results (with provenance labels)
  GET  /api/sc/performance                live server measurements and stored EXP84 benchmark files
  GET  /api/sc/provenance                 versions, configuration hashes, experiment registry
  WS   /ws/sc/live                        {"session", "rate", "playing"} -> one frame per update (server-paced, 1 Hz default)

Run from the project root:
  .venv-final-clean/Scripts/python -m uvicorn web.smart_city.backend.app:app --port 8010
Local only; advisory decision support on recorded replays; nothing here controls an aircraft.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
for p in (PROJECT, PROJECT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from energycast_smartcity import analytics  # noqa: E402
from energycast_smartcity.app_service import VERSION, SmartCityService  # noqa: E402

RESULTS = PROJECT / "results"
# Two frontends share this backend, its endpoints and its calculations (polish phase, UAV_ENERGYCAST_FINAL_POLISH_AND_PREMIUM_UI.md):
#   premium  web/smart_city/frontend_premium/dist   redesigned interface (default when it has been built)
#   classic  web/smart_city/frontend/dist           interface measured and captured before the redesign (EXP84, EXP85)
# Select with the environment variable SC_FRONTEND=premium|classic. Only the static files differ; every API value is the same.
FRONTENDS = {"premium": Path(__file__).resolve().parents[1] / "frontend_premium" / "dist",
             "classic": Path(__file__).resolve().parents[1] / "frontend" / "dist"}
FRONTEND = os.environ.get("SC_FRONTEND", "premium" if FRONTENDS["premium"].exists() else "classic")
if FRONTEND not in FRONTENDS:
    raise ValueError(f"SC_FRONTEND must be one of {sorted(FRONTENDS)}, not {FRONTEND!r}")
DIST = FRONTENDS[FRONTEND]


class Perf:
    """Live server measurements (directive 11.9 / 12.1): per update latency, deadline misses, dropped updates, CPU, RAM."""

    def __init__(self):
        self.ticks = deque(maxlen=3600)
        self.client = {}
        self.proc = psutil.Process(os.getpid())
        self.proc.cpu_percent(None)
        self.started = time.time()
        self.rss0 = self.proc.memory_info().rss
        # optional per-update log for the end-to-end benchmark (EXP84); one JSON line per WebSocket update
        path = os.environ.get("SC_PERF_LOG")
        self.log = open(path, "a", encoding="utf-8") if path else None

    def add(self, **row):
        self.ticks.append(row)
        if self.log is not None:
            self.log.write(json.dumps(row, separators=(",", ":")) + "\n")
            self.log.flush()

    def summary(self):
        t = list(self.ticks)
        lat = np.array([x["update_ms"] for x in t]) if t else np.array([])
        q = (lambda p: float(np.percentile(lat, p)) if len(lat) else None)
        return dict(updates=len(t), p50_ms=q(50), p95_ms=q(95), p99_ms=q(99), max_ms=float(lat.max()) if len(lat) else None,
                    deadline_misses=int(sum(1 for x in t if x["deadline_miss"])), dropped_updates=int(sum(x.get("dropped", 0) for x in t)),
                    active_uavs=t[-1]["uavs"] if t else 0, step_ms_p50=float(np.median([x["step_ms"] for x in t])) if t else None,
                    frame_ms_p50=float(np.median([x["frame_ms"] for x in t])) if t else None,
                    serialize_ms_p50=float(np.median([x["serialize_ms"] for x in t])) if t else None,
                    payload_kb_p50=float(np.median([x["bytes"] for x in t]) / 1024) if t else None,
                    cpu_percent=self.proc.cpu_percent(None), system_cpu_percent=psutil.cpu_percent(None),
                    rss_mb=self.proc.memory_info().rss / 2**20, rss_growth_mb=(self.proc.memory_info().rss - self.rss0) / 2**20,
                    uptime_s=time.time() - self.started, client=self.client, recent=t[-120:])


def create_app(service: SmartCityService | None = None) -> FastAPI:
    app = FastAPI(title="UAV-EnergyCast Smart City UAV Intelligence Platform", version=VERSION)
    svc = service or SmartCityService()
    perf = Perf()
    app.state.svc, app.state.perf = svc, perf

    def sess(sid):
        s = svc.sessions.get(sid)
        if s is None:
            raise HTTPException(404, f"unknown session {sid}")
        return s

    @app.get("/api/sc/health")
    def health():
        return dict(service="UAV-EnergyCast Smart City UAV Intelligence Platform", version=VERSION, git=svc.git.get("commit") if isinstance(svc.git, dict) else None,
                    causality="forecasts are issued from rows <= the replay pointer; ground truth is shown only after it is observable",
                    mode="advisory decision support on recorded replays; synthetic city geometry; simulated energy allowances",
                    default_policy=svc.default_policy, reassignment=svc.reassignment, sessions=len(svc.sessions))

    @app.get("/api/sc/scenarios")
    def scenarios():
        return svc.scenarios()

    @app.post("/api/sc/session")
    def new_session(body: dict = Body(default={})):
        try:
            s = svc.create_session(**{k: body[k] for k in ("stratum", "fleet_size", "seed", "beta", "policy", "gap_mode") if k in body})
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        if body.get("t"):
            s.seek(int(body["t"]))
        return s.frame()

    @app.get("/api/sc/session/{sid}/frame")
    def frame(sid: str):
        return sess(sid).frame()

    @app.post("/api/sc/session/{sid}/seek")
    def seek(sid: str, body: dict = Body(...)):
        s = sess(sid)
        s.seek(int(body["t"]))
        return s.frame()

    @app.post("/api/sc/session/{sid}/step")
    def step(sid: str, body: dict = Body(default={})):
        s = sess(sid)
        s.step(int(body.get("n", 1)))
        return s.frame()

    @app.get("/api/sc/session/{sid}/forecast")
    def forecast(sid: str, uid: str, origin_k: int | None = None):
        try:
            return sess(sid).forecast_detail(uid, origin_k=origin_k)
        except KeyError:
            raise HTTPException(404, f"unknown UAV {uid}")

    @app.get("/api/sc/session/{sid}/live_check")
    def live_check(sid: str, uid: str, origin_k: int | None = None):
        try:
            return sess(sid).live_check(uid, origin_k)
        except KeyError:
            raise HTTPException(404, f"unknown UAV {uid}")

    @app.get("/api/sc/session/{sid}/budget")
    def budget(sid: str, uid: str, budget_wh: float | None = None):
        if budget_wh is not None and not (0 < budget_wh <= 1000):
            raise HTTPException(400, "budget must be within (0, 1000] Wh")
        try:
            return sess(sid).budget(uid, budget_wh)
        except KeyError:
            raise HTTPException(404, f"unknown UAV {uid}")

    @app.post("/api/sc/session/{sid}/plan")
    def plan(sid: str, body: dict = Body(...)):
        try:
            return sess(sid).plan(body, commit=bool(body.get("commit")))
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(400, str(e))

    @app.get("/api/sc/session/{sid}/charging")
    def charging(sid: str):
        return sess(sid).charging()

    @app.get("/api/sc/analytics")
    def get_analytics():
        return analytics.load()

    @app.get("/api/sc/performance")
    def performance():
        return dict(live=perf.summary(), stored=analytics.stored_performance(), note="live = this server process since start; stored = EXP84 measurement files")

    @app.post("/api/sc/performance/client")
    def client_stats(body: dict = Body(...)):
        perf.client = {k: body[k] for k in ("render_fps", "update_rate_hz", "freshness_ms_p50", "freshness_ms_p95", "dropped", "received") if k in body}
        return dict(ok=True)

    @app.get("/api/sc/provenance")
    def provenance():
        return {**analytics.provenance(svc), "frontend": FRONTEND}

    @app.websocket("/ws/sc/live")
    async def live(ws: WebSocket):
        await ws.accept()
        state = dict(session=None, rate=1, playing=True, interval=1.0, seq=0)
        loop = asyncio.get_running_loop()
        next_t = loop.time()

        async def reader():
            while True:
                msg = json.loads(await ws.receive_text())
                if "session" in msg:
                    state["session"] = msg["session"]
                for k in ("rate", "playing", "interval"):
                    if k in msg:
                        state[k] = msg[k]
                if msg.get("client"):
                    perf.client = msg["client"]

        task = asyncio.create_task(reader())
        try:
            while True:
                s = svc.sessions.get(state["session"]) if state["session"] else None
                interval = float(state["interval"])
                if s is not None:
                    t0, w0 = time.perf_counter(), time.time() * 1000
                    step_ms = await asyncio.to_thread(s.step, int(state["rate"])) if state["playing"] and not s.sim.finished() else 0.0
                    t1 = time.perf_counter()
                    fr = s.frame()
                    t2 = time.perf_counter()
                    state["seq"] += 1
                    fr["seq"], fr["server_time_ms"] = state["seq"], time.time() * 1000
                    txt = json.dumps(fr, separators=(",", ":"))
                    t3 = time.perf_counter()
                    await ws.send_text(txt)
                    t4 = time.perf_counter()
                    upd = 1000 * (t4 - t0)
                    perf.add(t=s.sim.t, uavs=len(s.sim.order), step_ms=step_ms, frame_ms=1000 * (t2 - t1), serialize_ms=1000 * (t3 - t2),
                             send_ms=1000 * (t4 - t3), update_ms=upd, bytes=len(txt), deadline_miss=upd > 1000 * interval, dropped=0, wall=time.time(),
                             seq=fr["seq"], tick_start_ms=w0, server_time_ms=fr["server_time_ms"], interval_s=interval)
                next_t += interval
                delay = next_t - loop.time()
                if delay < 0:                         # overran: skip the missed slots instead of bursting (counted as dropped)
                    missed = int(-delay // interval) + 1
                    if perf.ticks:
                        perf.ticks[-1]["dropped"] = missed
                    next_t += missed * interval
                    delay = next_t - loop.time()
                await asyncio.sleep(max(0.0, delay))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            task.cancel()

    if DIST.exists():
        app.mount("/", StaticFiles(directory=DIST, html=True), name="smart-city")
    return app


app = create_app()
