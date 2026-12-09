"""EXP84: end-to-end computational performance of the Smart City application (directive section 12).

Protocol: configs/smart_city/EXP84_performance_protocol.json (frozen before the first run).
Every server run starts a fresh uvicorn process of the committed application (production frontend build), samples its
CPU time and resident memory every second, and logs every WebSocket update (SC_PERF_LOG). Clients:
  request_response  sequential POST /step round trips (latency and maximum sequential throughput)
  websocket         Python client at the paced interval (server update latency, received freshness, misses, drops)
  browser           headless Google Chrome on the Fleet Command Center (browser freshness and pipeline latency)
  paced             browser runs of 5, 15 and 30 min at 20 UAVs
  headroom          Python client at 0.5-s and 0.2-s intervals, 20 UAVs
  online_inference  in-process cost of re-running all frozen models for every forecastable UAV at each update

Run:  .venv-final-clean/Scripts/python -E -s -X utf8 scripts/smart_city/exp84_performance.py [all|short|paced|inference|<run name>]
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import _scpath  # noqa: F401
import httpx
import numpy as np
import pandas as pd
import psutil

from energycast_smartcity.common import CONFIGS, PROJECT, RunLog, environment, git_state, rel, result_dir, sha256, utc_now, write_json

CFG_PATH = CONFIGS / "EXP84_performance_protocol.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
OUT = result_dir("EXP84")
RAW = OUT / "raw"
CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT = 8020
BASE = f"http://127.0.0.1:{PORT}"
SC = CFG["scenario"]


def pct(a, p):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    return float(np.percentile(a, p)) if len(a) else None


def stats(prefix, a):
    a = [x for x in a if x is not None]
    return {f"{prefix}_p50": pct(a, 50), f"{prefix}_p95": pct(a, 95), f"{prefix}_p99": pct(a, 99),
            f"{prefix}_max": float(np.max(a)) if len(a) else None, f"{prefix}_n": len(a)}


# ---------------------------------------------------------------------------------------------- server
class Server:
    """A fresh application server process with a 1-s CPU/RSS sampler."""

    def __init__(self, run):
        self.run = run
        self.tick_log = RAW / f"{run}_server_ticks.jsonl"
        self.tick_log.unlink(missing_ok=True)
        if any(c.laddr and c.laddr.port == PORT and c.status == "LISTEN" for c in psutil.net_connections("tcp")):
            raise RuntimeError(f"port {PORT} already in use before {run}")
        env = dict(os.environ, SC_PERF_LOG=str(self.tick_log))
        self.err = open(RAW / f"{run}_server.log", "w", encoding="utf-8")
        self.p = subprocess.Popen([sys.executable, "-E", "-s", "-X", "utf8", "-m", "uvicorn", "web.smart_city.backend.app:app", "--host", "127.0.0.1",
                                   "--port", str(PORT), "--log-level", "warning"], cwd=PROJECT, env=env, stdout=self.err, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            try:
                if httpx.get(BASE + "/api/sc/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if self.p.poll() is not None or time.time() - t0 > 180:
                raise RuntimeError(f"server did not start for {run}")
            time.sleep(0.5)
        self.startup_s = time.time() - t0
        # on Windows the virtual-environment python.exe is a launcher that runs the interpreter as a child process:
        # CPU time and memory are summed over the launcher and all its descendants
        self.proc = psutil.Process(self.p.pid)
        self.tree = [self.proc] + self.proc.children(recursive=True)
        self.samples = []
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._sample, daemon=True)
        self.th.start()

    def _sample(self):
        while not self._stop.is_set():
            try:
                cpu = rss = 0.0
                for q in self.tree:
                    c = q.cpu_times()
                    cpu += c.user + c.system
                    rss += q.memory_info().rss / 2**20
                self.samples.append((time.time(), cpu, rss))
            except psutil.Error:
                break
            self._stop.wait(1.0)

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if len(s) < 2:
            return {}
        w = np.array(s)
        slope = float(np.polyfit(w[:, 0] - w[0, 0], w[:, 2], 1)[0] * 3600) if len(w) >= 10 else None
        return dict(server_cpu_pct_of_one_core=100 * (w[-1, 1] - w[0, 1]) / (w[-1, 0] - w[0, 0]), start_rss_mb=float(w[0, 2]),
                    peak_rss_mb=float(w[:, 2].max()), end_rss_mb=float(w[-1, 2]), rss_growth_mb=float(w[-1, 2] - w[0, 2]), rss_slope_mb_per_h=slope)

    def ticks(self):
        if not self.tick_log.exists():
            return []
        return [json.loads(x) for x in self.tick_log.read_text(encoding="utf-8").splitlines() if x.strip()]

    def stop(self):
        self._stop.set()
        self.th.join(timeout=3)
        pd.DataFrame(self.samples, columns=["wall", "cpu_s", "rss_mb"]).to_csv(RAW / f"{self.run}_server_samples.csv", index=False)
        for q in reversed(self.tree):
            try:
                q.terminate()
            except psutil.Error:
                pass
        psutil.wait_procs(self.tree, timeout=20)
        for q in self.tree:
            if q.is_running():
                q.kill()
        self.err.close()
        t0 = time.time()                              # the port must be free before the next run starts
        while any(c.laddr and c.laddr.port == PORT and c.status == "LISTEN" for c in psutil.net_connections("tcp")) and time.time() - t0 < 30:
            time.sleep(0.5)


def new_session(n, seed=None):
    r = httpx.post(BASE + "/api/sc/session", json=dict(stratum=SC["stratum"], fleet_size=n, seed=seed or SC["seed"], beta=SC["beta"], t=SC["start_t_s"]),
                   timeout=120)
    r.raise_for_status()
    return r.json()["session"]


def server_tick_summary(ticks, interval):
    upd = [x["update_ms"] for x in ticks]
    out = stats("server_update_ms", upd)
    out.update(server_deadline_misses=int(sum(1 for x in ticks if x["update_ms"] > 1000 * interval)),
               server_dropped_slots=int(sum(x.get("dropped", 0) for x in ticks)),
               step_ms_p50=pct([x["step_ms"] for x in ticks], 50), frame_ms_p50=pct([x["frame_ms"] for x in ticks], 50),
               serialize_ms_p50=pct([x["serialize_ms"] for x in ticks], 50), send_ms_p50=pct([x["send_ms"] for x in ticks], 50),
               payload_kb_p50=(pct([x["bytes"] for x in ticks], 50) or 0) / 1024, server_updates=len(ticks))
    return out


# ---------------------------------------------------------------------------------------------- clients
def run_request_response(n):
    run = f"rr_n{n:02d}"
    srv = Server(run)
    try:
        sid = new_session(n)
        with httpx.Client(base_url=BASE, timeout=30) as c:
            for _ in range(10):
                c.post(f"/api/sc/session/{sid}/step", json={"n": 1}).raise_for_status()
            time.sleep(CFG["warm_up_s"])
            lat, size = [], []
            t0 = time.time()
            for _ in range(CFG["runs"]["request_response"]["updates"]):
                a = time.perf_counter()
                r = c.post(f"/api/sc/session/{sid}/step", json={"n": 1})
                r.raise_for_status()
                body = r.content
                lat.append(1000 * (time.perf_counter() - a))
                size.append(len(body))
            t1 = time.time()
        row = dict(run=run, mode="request_response", uavs=n, updates=len(lat), throughput_hz=len(lat) / (t1 - t0), payload_kb_p50=pct(size, 50) / 1024,
                   **stats("roundtrip_ms", lat), **srv.window(t0, t1), startup_s=srv.startup_s)
        json.dump(dict(latency_ms=lat), open(RAW / f"{run}_client.json", "w"))
        return row
    finally:
        srv.stop()


async def _ws_client(sid, interval, duration):
    import websockets
    recv, seqs, arrive = [], [], []
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/ws/sc/live", max_size=None) as ws:
        await ws.send(json.dumps(dict(session=sid, playing=True, rate=1, interval=interval)))
        t_end = time.time() + duration
        while time.time() < t_end:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=max(0.1, t_end - time.time()))
            except asyncio.TimeoutError:
                break
            now = time.time() * 1000
            f = json.loads(msg)
            recv.append(now - f["server_time_ms"])
            seqs.append(f["seq"])
            arrive.append(now)
    return recv, seqs, arrive


def run_ws(n, interval, duration, run):
    srv = Server(run)
    try:
        sid = new_session(n)
        time.sleep(CFG["warm_up_s"])
        t0 = time.time()
        recv, seqs, arrive = asyncio.run(_ws_client(sid, interval, duration))
        t1 = time.time()
        ticks = srv.ticks()
        gaps = int(sum(max(0, b - a - 1) for a, b in zip(seqs, seqs[1:])))
        st = server_tick_summary(ticks, interval)
        row = dict(run=run, mode=f"websocket_{interval:g}s", uavs=n, interval_s=interval, duration_s=duration, updates=len(recv),
                   throughput_hz=(len(arrive) - 1) / ((arrive[-1] - arrive[0]) / 1000) if len(arrive) > 2 else None,
                   client_seq_gaps=gaps, **stats("received_freshness_ms", recv), **st, **srv.window(t0, t1), startup_s=srv.startup_s)
        row["deadline_misses"] = st["server_deadline_misses"] + st["server_dropped_slots"] + gaps
        row["dropped"] = st["server_dropped_slots"] + gaps
        json.dump(dict(received_freshness_ms=recv, seq=seqs, arrive_ms=arrive), open(RAW / f"{run}_client.json", "w"))
        return row
    finally:
        srv.stop()


def _chrome_procs():
    me = psutil.Process()
    return [p for p in me.children(recursive=True) if p.name().lower().startswith("chrome")]


def _cpu(procs):
    t = 0.0
    for p in procs:
        try:
            c = p.cpu_times()
            t += c.user + c.system
        except psutil.Error:
            pass
    return t


def run_browser(n, duration, run, paced=False):
    from playwright.sync_api import sync_playwright
    srv = Server(run)
    console_errors, segments, switches = [], [], 0
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=CHROME, headless=True,
                                  args=["--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows"])
            ctx = b.new_context(viewport=dict(width=1920, height=1080), device_scale_factor=1)
            page = ctx.new_page()
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: console_errors.append(str(e)))
            seed = SC["seed"]

            def open_page(sd):
                page.goto("about:blank")
                page.goto(f"{BASE}/#/fleet?stratum={SC['stratum']}&n={n}&seed={sd}&beta={SC['beta']}&t={SC['start_t_s']}&play=1&rate=1")
                page.wait_for_function("() => window.__scLive && window.__scLive.log.render.length > 2", timeout=120000)

            def collect():
                return page.evaluate("() => window.__scLive.log")

            open_page(seed)
            time.sleep(CFG["warm_up_s"])
            procs = _chrome_procs()
            c0, t0 = _cpu(procs), time.time()
            # restart the measurement log after warm-up so only the measured window counts
            page.evaluate("() => { const L = window.__scLive.log; for (const k of ['recv','render','renderSeq','arrive','seq','t']) L[k].length = 0; }")
            t_end = t0 + duration
            while time.time() < t_end:
                page.wait_for_timeout(min(5000, max(100, int(1000 * (t_end - time.time())))))
                if paced and time.time() < t_end - 10 and page.evaluate("() => window.__scLive.log.finished"):
                    segments.append(dict(seed=seed, **collect()))
                    seed += 1
                    switches += 1
                    open_page(seed)
                    page.evaluate("() => { const L = window.__scLive.log; for (const k of ['recv','render','renderSeq','arrive','seq','t']) L[k].length = 0; }")
            segments.append(dict(seed=seed, **collect()))
            t1 = time.time()
            browser_cpu = 100 * (_cpu(procs) - c0) / (t1 - t0)
            b.close()
    finally:
        srv.stop()
    ticks = srv.ticks()
    # pipeline latency per update = (send - tick start) on the server + (paint - send) in the browser, matched on the send
    # timestamp (unique per update; the client recovers it as arrival - received freshness, both on the same clock)
    tick_by_send = {int(round(x["server_time_ms"])): x for x in ticks}
    recv, render, pipeline, gaps, arrivals = [], [], [], 0, []
    for sg in segments:
        recv += sg["recv"]
        render += sg["render"]
        seqs = sg["seq"]
        gaps += int(sum(max(0, b2 - a2 - 1) for a2, b2 in zip(seqs, seqs[1:])))
        if len(sg["arrive"]) > 2:
            arrivals.append((len(sg["arrive"]) - 1, (sg["arrive"][-1] - sg["arrive"][0]) / 1000))
        sent_of = {s_: a_ - r_ for s_, a_, r_ in zip(sg["seq"], sg["arrive"], sg["recv"])}   # sequence numbers are unique within one connection
        for s_, fresh in zip(sg["renderSeq"], sg["render"]):
            if s_ not in sent_of:
                continue
            k = int(round(sent_of[s_]))
            x = tick_by_send.get(k) or tick_by_send.get(k - 1) or tick_by_send.get(k + 1)
            if x is not None:
                pipeline.append(fresh + (x["server_time_ms"] - x["tick_start_ms"]))
    win_ticks = [x for x in ticks if t0 <= x["wall"] <= t1]
    st = server_tick_summary(win_ticks, 1.0)
    late = int(sum(1 for v in pipeline if v > 1000))
    row = dict(run=run, mode="browser_1s" if not paced else "paced_browser_1s", uavs=n, duration_s=duration, duration_min=duration / 60,
               updates=len(render), throughput_hz=sum(a for a, _ in arrivals) / sum(w for _, w in arrivals) if arrivals else None,
               client_seq_gaps=gaps, pipeline_matched=len(pipeline), pipeline_over_1s=late, episode_switches=switches,
               console_errors=len(console_errors), browser_cpu_pct_of_one_core=browser_cpu,
               **stats("browser_freshness_ms", render), **stats("received_freshness_ms", recv), **stats("pipeline_ms", pipeline),
               **st, **srv.window(t0, t1), startup_s=srv.startup_s)
    row["deadline_misses"] = st["server_deadline_misses"] + st["server_dropped_slots"] + gaps + late
    row["dropped"] = st["server_dropped_slots"] + gaps
    json.dump(dict(segments=segments, console_errors=console_errors[:50]), open(RAW / f"{run}_client.json", "w"))
    return row


def run_online_inference():
    """In-process: batched re-inference of every frozen model for all forecastable UAVs at each 1-s update."""
    import torch
    from energycast_smartcity.app_service import CHANNELS, COMMON3, FORECAST_KEYS, SmartCityService
    svc = SmartCityService()
    rows = []
    oc = CFG["runs"]["online_inference"]
    for n in oc["fleet_sizes"]:
        s = svc.create_session(SC["stratum"], n, SC["seed"], SC["beta"])
        s.seek(SC["start_t_s"])
        fc = svc.forecasters(s.direction)
        times, counts, diffs = [], [], []
        for i in range(oc["ticks"] + 3):
            s.step(1)
            X5, X3, rows_ = [], [], []
            for uid in s.sim.order:
                u = s.sim.uavs[uid]
                if u.k < 0 or getattr(u, "terminal", False):
                    continue
                o = svc.last_valid(s.direction, u.flight_id, int(u.k))
                rec = s.recs[u.flight_id]
                if o < 29 or rec.store_row[o] < 0:
                    continue
                fr = svc.frames[u.flight_id]
                X5.append(fr[list(CHANNELS)].to_numpy(np.float32)[o - 29:o + 1])
                X3.append(fr[list(COMMON3)].to_numpy(np.float32)[o - 29:o + 1])
                rows_.append((rec, int(rec.store_row[o])))
            if not X5:
                continue
            a = time.perf_counter()
            out = fc.predict(np.stack(X5), np.stack(X3))
            ms = 1000 * (time.perf_counter() - a)
            if i < 3:                                    # warm-up updates are not counted
                continue
            times.append(ms)
            counts.append(len(X5))
            for j, (rec, row) in enumerate(rows_):
                d = [float(np.max(np.abs(np.asarray(out[k][j], float) - np.asarray(rec.store[k][row], float)))) for k in FORECAST_KEYS if k in out and k in rec.store]
                diffs.append(max(d))
        rows.append(dict(run=f"inference_n{n:02d}", uavs=n, updates=len(times), forecastable_uavs_mean=float(np.mean(counts)) if counts else 0,
                         torch_threads=torch.get_num_threads(), max_abs_difference_from_store=max(diffs) if diffs else None,
                         **stats("inference_ms", times)))
    return rows


# ---------------------------------------------------------------------------------------------- orchestration
def write_tables(rows):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "all_runs.csv", index=False)
    short = df[df["mode"].isin(["request_response", "websocket_1s", "browser_1s"])] if "mode" in df else df.iloc[0:0]
    if len(short):
        api = []
        for _, r in short.sort_values(["uavs", "mode"]).iterrows():
            rr = r["mode"] == "request_response"
            api.append(dict(run=r["run"], uavs=int(r["uavs"]), mode=r["mode"].replace("_", " "), updates=r["updates"],
                            p50_ms=r["roundtrip_ms_p50"] if rr else r["server_update_ms_p50"], p95_ms=r["roundtrip_ms_p95"] if rr else r["server_update_ms_p95"],
                            p99_ms=r["roundtrip_ms_p99"] if rr else r["server_update_ms_p99"], max_ms=r["roundtrip_ms_max"] if rr else r["server_update_ms_max"],
                            latency_kind="client round trip" if rr else "server update",
                            browser_freshness_ms_p50=r.get("browser_freshness_ms_p50"), browser_freshness_ms_p95=r.get("browser_freshness_ms_p95"),
                            pipeline_ms_p99=r.get("pipeline_ms_p99"), throughput_hz=r["throughput_hz"],
                            deadline_misses=None if rr else r.get("deadline_misses"), dropped=None if rr else r.get("dropped"),
                            server_cpu_pct_of_one_core=r.get("server_cpu_pct_of_one_core"), peak_rss_mb=r.get("peak_rss_mb"), rss_growth_mb=r.get("rss_growth_mb")))
        pd.DataFrame(api).to_csv(OUT / "api_summary.csv", index=False)
    paced = df[df["mode"] == "paced_browser_1s"] if "mode" in df else df.iloc[0:0]
    if len(paced):
        pd.DataFrame([dict(run=r["run"], duration_min=r["duration_min"], uavs=int(r["uavs"]), updates=r["updates"],
                           p50_ms=r["pipeline_ms_p50"], p95_ms=r["pipeline_ms_p95"], p99_ms=r["pipeline_ms_p99"], max_ms=r["pipeline_ms_max"],
                           latency_kind="pipeline (server tick start to browser paint)",
                           server_update_ms_p99=r["server_update_ms_p99"], browser_freshness_ms_p95=r["browser_freshness_ms_p95"],
                           deadline_misses=r["deadline_misses"], dropped=r["dropped"], episode_switches=r["episode_switches"],
                           server_cpu_pct_of_one_core=r["server_cpu_pct_of_one_core"], peak_rss_mb=r["peak_rss_mb"], rss_growth_mb=r["rss_growth_mb"],
                           rss_slope_mb_per_h=r["rss_slope_mb_per_h"], console_errors=r["console_errors"])
                      for _, r in paced.iterrows()]).to_csv(OUT / "paced_summary.csv", index=False)
    br = df[df["mode"].isin(["browser_1s", "paced_browser_1s"])] if "mode" in df else df.iloc[0:0]
    if len(br):
        cols = [c for c in br.columns if c.startswith(("browser_", "received_", "pipeline_")) or c in ("run", "mode", "uavs", "duration_s", "updates",
                                                                                                      "client_seq_gaps", "console_errors", "throughput_hz")]
        br[cols].to_csv(OUT / "browser_summary.csv", index=False)
    hd = df[df["mode"].isin(["websocket_0.5s", "websocket_0.2s"])] if "mode" in df else df.iloc[0:0]
    if len(hd):
        hd.to_csv(OUT / "headroom_summary.csv", index=False)


def evaluate(rows):
    df = pd.DataFrame(rows)
    sizes = set(CFG["fleet_sizes"])
    measured = {m: set(df[df["mode"] == m].uavs.astype(int)) for m in ("request_response", "websocket_1s", "browser_1s")} if "mode" in df else {}
    all_sizes = all(sizes <= v for v in measured.values()) and len(measured) == 3
    paced = df[df["mode"] == "paced_browser_1s"] if "mode" in df else df.iloc[0:0]
    durs = sorted(paced.duration_min.round().astype(int)) if len(paced) else []
    target = (len(paced) == 3 and durs == CFG["runs"]["paced"]["durations_min"] and int(paced.deadline_misses.sum()) == 0
              and float(paced.pipeline_ms_p99.max()) < 1000 and all(paced.uavs == 20))
    if not all_sizes or len(paced) < 3:
        verdict = "FAIL" if not all_sizes and len(paced) == 0 else "INCOMPLETE"
    else:
        verdict = "PASS" if target else "PARTIAL"
    hd = df[df["mode"].isin(["websocket_0.5s", "websocket_0.2s"])] if "mode" in df else df.iloc[0:0]
    sustain = [dict(interval_s=float(r.interval_s), deadline_misses=int(r.deadline_misses), server_update_ms_p99=r.server_update_ms_p99)
               for _, r in hd.iterrows()]
    return dict(T10_performance_measured=verdict, all_fleet_sizes_measured=all_sizes, paced_durations_min=durs,
                paced_deadline_misses=int(paced.deadline_misses.sum()) if len(paced) else None,
                paced_pipeline_p99_max_ms=float(paced.pipeline_ms_p99.max()) if len(paced) else None, headroom=sustain,
                rule=CFG["T10_operationalisation"])


def main(which="all"):
    log = RunLog(f"EXP84-performance-{which}", Path(__file__))
    try:
        RAW.mkdir(parents=True, exist_ok=True)
        rows_path = OUT / "runs.jsonl"
        done = {}
        if rows_path.exists():
            for x in rows_path.read_text(encoding="utf-8").splitlines():
                if x.strip():
                    r = json.loads(x)
                    done[r["run"]] = r
        plan = []
        if which in ("all", "short") or which.startswith(("rr_", "ws_", "br_")):
            for n in CFG["fleet_sizes"]:
                plan += [(f"rr_n{n:02d}", lambda n=n: run_request_response(n)),
                         (f"ws_n{n:02d}", lambda n=n: run_ws(n, 1.0, CFG["runs"]["websocket"]["duration_s"], f"ws_n{n:02d}")),
                         (f"br_n{n:02d}", lambda n=n: run_browser(n, CFG["runs"]["browser"]["duration_s"], f"br_n{n:02d}"))]
            for iv in CFG["runs"]["headroom"]["interval_s"]:
                name = f"ws_headroom_{str(iv).replace('.', 'p')}s"
                plan.append((name, lambda iv=iv, name=name: run_ws(CFG["runs"]["headroom"]["fleet_size"], iv, CFG["runs"]["headroom"]["duration_s"], name)))
        if which in ("all", "paced") or which.startswith("paced_"):
            for m in CFG["runs"]["paced"]["durations_min"]:
                plan.append((f"paced_{m:02d}min", lambda m=m: run_browser(CFG["runs"]["paced"]["fleet_size"], 60 * m, f"paced_{m:02d}min", paced=True)))
        if which.startswith(("rr_", "ws_", "br_", "paced_")):
            plan = [p for p in plan if p[0] == which]
        t0 = time.time()
        for name, fn in plan:
            if name in done:
                print("skip (done)", name, flush=True)
                continue
            print(utc_now(), "start", name, flush=True)
            r = fn()
            r["utc_end"] = utc_now()
            done[name] = r
            with rows_path.open("a", encoding="utf-8") as h:
                h.write(json.dumps(r, default=float) + "\n")
            print(utc_now(), "done", name, {k: r.get(k) for k in ("server_update_ms_p50", "server_update_ms_p99", "pipeline_ms_p99",
                                                               "browser_freshness_ms_p95", "deadline_misses", "roundtrip_ms_p50")}, flush=True)
        if which in ("all", "inference"):
            inf = run_online_inference()
            pd.DataFrame(inf).to_csv(OUT / "online_inference.csv", index=False)
        rows = list(done.values())
        write_tables(rows)
        ev = evaluate(rows)
        write_json(OUT / "summary.json", dict(created_utc=utc_now(), protocol=rel(CFG_PATH), protocol_sha256=sha256(CFG_PATH), evaluation=ev,
                                              runs=sorted(done), environment=environment(), git=git_state(),
                                              host=dict(cpu=psutil.cpu_count(logical=False), logical=psutil.cpu_count(), ram_gb=psutil.virtual_memory().total / 2**30),
                                              seconds_this_invocation=time.time() - t0))
        log.close("completed", rel(OUT), note=f"{which}: T10={ev['T10_performance_measured']}")
    except Exception as error:
        log.close("failed", note=repr(error))
        raise


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
