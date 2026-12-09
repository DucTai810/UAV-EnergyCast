"""EXP67 CPU and end-to-end benchmarks (protocol: configs/v6/EXP67_runtime_application.json).

    exp67_benchmark.py A                  model-only inference, torch-thread sweep -> benchmarks/thread_choice.json
    exp67_benchmark.py B_throughput       in-process application updates: V6_optimised, V6_reference, V5_app (before/after)
    exp67_benchmark.py B_paced <minutes>  paced 1 Hz in-process run of the V6 application update at 20 agents
    exp67_benchmark.py C                  backend/API: WebSocket client against the V6 backend, 1/5/10/20 agents (+ unoptimised 20)
    exp67_benchmark.py D                  real browser (Chrome via Playwright, no video), command center, 1/5/10/20 agents
    exp67_benchmark.py E                  the D protocol at 20 agents with video recording (reported separately)
    exp67_benchmark.py summarise          summaries, before/after table and gate_JK.json

Every run writes its raw per-update log (kept even when a run fails; a rerun of a failed run must first rename the
old files with a _failed_attemptN suffix) and a protocol file with hardware, power plan and concurrent processes.
Timing runs start only after results/EXP67_runtime_application/MACHINE_IDLE_OK exists.
Output: results/EXP67_runtime_application/benchmarks/ and logs/.
"""
from __future__ import annotations

import asyncio
import csv
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import psutil
import torch

from energycast_v5.app_service import V5Service
from energycast_v6.app_service import WITHIN, ForecastCache, V6Service
from energycast_v6.common import PROJECT, RESULTS, RunLog, git_state, sha256, utc_now, write_json

CFG_PATH = PROJECT / "configs/v6/EXP67_runtime_application.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
GATES = json.loads((PROJECT / "configs/v6/V6_gates.json").read_text(encoding="utf-8"))
OUT = RESULTS / "EXP67_runtime_application"
BENCH, LOGS = OUT / "benchmarks", OUT / "logs"
IDLE_FLAG = OUT / "MACHINE_IDLE_OK"
PY = PROJECT / ".venv-final-clean/Scripts/python.exe"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 8003
DATASET = CFG["dataset"]
BUDGET, RESERVE = CFG["simulated_budget"]["initial_wh"], CFG["simulated_budget"]["reserve_fraction"]
SIZES = CFG["fleet_sizes"]
START_ORIGIN, WRAP = 60, 400               # in-process origin = 60 + (k mod 400) (config "replay")
BROWSER_TICKS = 300                        # 5 min at 1 Hz (C, D, E)
V6_STAGES = ("window_assembly", "model_inference", "power_inference", "joint_inference", "motion_inference", "regime_descriptors",
             "adaptive_policy", "uncertainty", "matured_errors", "forecast_assembly", "fleet_state", "mission")


# ---------------------------------------------------------------------------------------------- environment
def require_idle():
    if not IDLE_FLAG.exists():
        raise RuntimeError(f"{IDLE_FLAG} does not exist: timing runs are not allowed yet")


def top_processes(n=12):
    procs = []
    for p in psutil.process_iter(["pid", "name"]):
        try:
            p.cpu_percent(None)
            procs.append(p)
        except psutil.Error:
            pass
    time.sleep(1.0)
    rows = []
    for p in procs:
        try:
            rows.append(dict(pid=p.pid, name=p.info["name"], cpu_percent=p.cpu_percent(None), rss_mb=round(p.memory_info().rss / 2**20, 1)))
        except psutil.Error:
            pass
    return sorted(rows, key=lambda r: -r["cpu_percent"])[:n]


def hardware():
    plan = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    bat = psutil.sensors_battery()
    freq = psutil.cpu_freq()
    return dict(platform=platform.platform(), processor=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                physical_cores=psutil.cpu_count(logical=False), logical_cores=psutil.cpu_count(), RAM_bytes=psutil.virtual_memory().total,
                RAM_available_bytes=psutil.virtual_memory().available, cpu_freq_mhz=None if freq is None else dict(current=freq.current, max=freq.max),
                power_plan=plan, on_ac_power=None if bat is None else bool(bat.power_plugged), battery_percent=None if bat is None else bat.percent,
                python=sys.version.split()[0],
                software={x: importlib.metadata.version(x) for x in ("torch", "numpy", "pandas", "psutil", "fastapi", "uvicorn", "websockets", "playwright")},
                system_cpu_percent_1s=psutil.cpu_percent(1.0), top_processes=top_processes(),
                concurrent_python=[dict(pid=p.pid, cmd=" ".join(p.info["cmdline"] or [])[-160:]) for p in psutil.process_iter(["name", "cmdline"])
                                   if (p.info["name"] or "").lower() == "python.exe" and p.pid != os.getpid()])


def protocol(name, **extra):
    BENCH.mkdir(parents=True, exist_ok=True)
    path = BENCH / f"protocol_{name}.json"
    if path.exists():
        raise FileExistsError(f"preserve {path} (rename it with a _failed_attemptN suffix before a rerun)")
    write_json(path, dict(created_utc=utc_now(), run=name, config=CFG, config_sha256=sha256(CFG_PATH), script_sha256=sha256(Path(__file__)),
                          app_service_sha256=sha256(PROJECT / "src/energycast_v6/app_service.py"),
                          backend_sha256=sha256(PROJECT / "web/v6/backend/app.py"), git=git_state(), hardware=hardware(),
                          torch_threads=torch.get_num_threads(), machine_idle_flag=IDLE_FLAG.exists(), **extra))


def fresh(path: Path):
    if path.exists():
        raise FileExistsError(f"preserve {path} (rename it with a _failed_attemptN suffix before a rerun)")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def chosen_threads():
    p = BENCH / "thread_choice.json"
    if p.exists():
        return int(json.loads(p.read_text(encoding="utf-8"))["chosen_threads"])
    return int(CFG["torch_threads"]["default_before_choice"])


def pct(a, q):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    return float(np.quantile(a, q)) if len(a) else float("nan")


class RowWriter:
    """CSV written row by row and flushed, so a run that fails keeps its partial log."""

    def __init__(self, path, fields):
        self.f = fresh(path).open("w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=list(fields), extrasaction="ignore")
        self.w.writeheader()
        self.n = 0

    def write(self, row):
        self.w.writerow(row)
        self.n += 1
        if self.n % 20 == 0:
            self.f.flush()

    def close(self):
        self.f.close()


# ---------------------------------------------------------------------------------------------- in-process workload
def in_origin(k):
    return START_ORIGIN + k % WRAP


class Runner:
    """One application update exactly as the backends serve it: V6 -> V6Service.frame + compact json.dumps (web/v6/backend);
    V5 -> V5Service.fleet + V5Service.forecast + json.dumps (web/v5/backend replay handler)."""

    def __init__(self, mode, threads):
        torch.set_num_threads(int(threads))
        self.mode = mode
        t0 = time.perf_counter()
        self.svc = V5Service() if mode == "V5_app" else V6Service(optimised=mode == "V6_optimised", cache_pairs=CFG["cache"]["max_pairs"])
        self.init_s = time.perf_counter() - t0
        self.flight = self.svc.flights[DATASET][0]

    def reset_cache(self):
        if self.mode != "V5_app":
            self.svc.cache = ForecastCache(CFG["cache"]["max_pairs"])

    def update(self, origin, size):
        t0 = time.perf_counter()
        if self.mode == "V5_app":
            fleet = self.svc.fleet(DATASET, origin, size, BUDGET, RESERVE, None)
            detail = self.svc.forecast(DATASET, self.flight, origin, BUDGET, RESERVE)
            t1 = time.perf_counter()
            msg = dict(status="ok", request_id=0, fleet=fleet, forecast=detail, processing_ms=round(1000 * (t1 - t0), 2), deadline_missed=(t1 - t0) > 1)
            text = json.dumps(msg, allow_nan=False)
            stages, cache = {}, {}
        else:
            msg = self.svc.frame(dict(dataset=DATASET, origin=origin, size=size, budget=BUDGET, reserve=RESERVE, method=None, flight=self.flight,
                                      parts=dict(fleet=True, detail=True)))
            t1 = time.perf_counter()
            text = json.dumps(msg, allow_nan=False, separators=(",", ":"))
            stages, cache = msg["stages_ms"], msg["cache"]
        t2 = time.perf_counter()
        return dict(processing_ms=1000 * (t1 - t0), serialization_ms=1000 * (t2 - t1), total_ms=1000 * (t2 - t0), bytes=len(text),
                    frame_hits=cache.get("frame_hits"), frame_misses=cache.get("frame_misses"), cache_entries=cache.get("entries"),
                    **{f"stage_{s}_ms": stages.get(s, 0.0) for s in V6_STAGES})


# ---------------------------------------------------------------------------------------------- A: model-only
def model_only():
    require_idle()
    protocol("A_model_only", thread_candidates=CFG["torch_threads"]["candidates"])
    svc, v5 = V6Service(optimised=True), V5Service()
    d, sel = WITHIN[DATASET], svc.selected(DATASET)
    flights = svc.flights[DATASET]
    bank6, bank5 = svc.bank(DATASET), v5.bank(DATASET)
    warm, calls = 10, 200
    out = RowWriter(BENCH / "A_model_only_calls.csv", ["kind", "threads", "agents", "phase", "call", "origin", "windows", "bank_ms", "exp24_ms", "v6_ms",
                                                         "total_ms"])
    try:
        for threads in CFG["torch_threads"]["candidates"]:
            torch.set_num_threads(int(threads))
            for n in SIZES:
                for k in range(warm + calls):
                    o = in_origin(k)
                    ws = [w for w in (svc._window(DATASET, f, o) for f in flights[:n]) if w is not None]
                    X5, X3 = np.stack([w[0] for w in ws]), np.stack([w[1] for w in ws])
                    t0 = time.perf_counter()
                    bank6.predict(X5, X3, with_exp19_interval=True)
                    t1 = time.perf_counter()
                    svc._exp24_predict(d, X3)
                    t2 = time.perf_counter()
                    svc._v6_predict(d, sel, X5)
                    t3 = time.perf_counter()
                    out.write(dict(kind="V6_optimised_batched", threads=threads, agents=n, phase="warmup" if k < warm else "timed", call=k, origin=o,
                                   windows=len(ws), bank_ms=1000 * (t1 - t0), exp24_ms=1000 * (t2 - t1), v6_ms=1000 * (t3 - t2), total_ms=1000 * (t3 - t0)))
                for k in range(warm + calls):
                    o = in_origin(k)
                    ws = [w for w in (svc._window(DATASET, f, o) for f in flights[:n]) if w is not None]
                    t0 = time.perf_counter()
                    for w in ws:                       # the V5 application path: one bank call per agent (EXP24 checkpoints re-read per call)
                        bank5.predict(w[0][None], w[1][None])
                    t1 = time.perf_counter()
                    out.write(dict(kind="V5_app_batch1", threads=threads, agents=n, phase="warmup" if k < warm else "timed", call=k, origin=o,
                                   windows=len(ws), bank_ms=1000 * (t1 - t0), total_ms=1000 * (t1 - t0)))
                print("A", threads, n, flush=True)
    finally:
        out.close()
    t = pd.read_csv(BENCH / "A_model_only_calls.csv")
    t = t[(t.phase == "timed") & (t.kind == "V6_optimised_batched") & (t.agents == 20)]
    p95 = {int(k): round(float(g.total_ms.quantile(.95)), 1) for k, g in t.groupby("threads")}
    best = min(p95.values())
    choice = min(k for k, v in p95.items() if v == best)          # ties (equal to 0.1 ms): fewer threads
    write_json(BENCH / "thread_choice.json", dict(created_utc=utc_now(), rule=CFG["torch_threads"]["rule"], p95_model_ms_at_20_agents=p95,
                                                  chosen_threads=choice, source="benchmarks/A_model_only_calls.csv"))


# ---------------------------------------------------------------------------------------------- B: in-process pipeline
UPDATE_FIELDS = ["mode", "agents", "phase", "k", "origin", "processing_ms", "serialization_ms", "total_ms", "bytes", "frame_hits", "frame_misses",
                 "cache_entries", "rss_bytes"] + [f"stage_{s}_ms" for s in V6_STAGES]


def throughput():
    require_idle()
    threads = chosen_threads()
    protocol("B_throughput", threads=threads)
    out = RowWriter(BENCH / "B_throughput_updates.csv", UPDATE_FIELDS)
    proc = psutil.Process()
    init = []
    try:
        for mode in ("V6_optimised", "V6_reference", "V5_app"):
            r = Runner(mode, threads)
            init.append(dict(mode=mode, init_s=r.init_s))
            warm, n_upd = 10, (120 if mode == "V6_optimised" else 30)
            for n in SIZES:
                r.reset_cache()                     # every fleet size starts from an empty forecast store
                for k in range(-warm, n_upd):
                    o = in_origin(k) if k >= 0 else START_ORIGIN + k     # warm-up on the 10 seconds before the first timed origin
                    res = r.update(o, n)
                    out.write(dict(mode=mode, agents=n, phase="warmup" if k < 0 else "timed", k=k, origin=o, rss_bytes=proc.memory_info().rss, **res))
                print("B", mode, n, flush=True)
            del r
    finally:
        out.close()
    pd.DataFrame(init).to_csv(BENCH / "B_throughput_init.csv", index=False)


def paced(minutes):
    require_idle()
    threads = chosen_threads()
    raw = BENCH / f"B_paced_{minutes}min_ticks.csv"
    fresh(raw)
    protocol(f"B_paced_{minutes}min", threads=threads)
    r = Runner("V6_optimised", threads)
    for o in range(START_ORIGIN - 10, START_ORIGIN):
        r.update(o, 20)
    proc = psutil.Process()
    psutil.cpu_percent(None)
    fields = ["tick", "origin", "scheduled_s", "begin_s", "end_s", "queue_delay_ms", "completion_from_schedule_ms", "deadline_miss"] + UPDATE_FIELDS[5:] + \
             ["cpu_total_s", "system_cpu_percent"]
    out = RowWriter(raw, fields)
    base = time.perf_counter()
    try:
        for tick in range(int(minutes * 60)):
            scheduled = base + tick * CFG["update_period_s"]
            delay = scheduled - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            begin = time.perf_counter()
            res = r.update(in_origin(tick), 20)
            end = time.perf_counter()
            cpu = proc.cpu_times()
            out.write(dict(tick=tick, origin=in_origin(tick), scheduled_s=scheduled - base, begin_s=begin - base, end_s=end - base,
                           queue_delay_ms=max(0.0, 1000 * (begin - scheduled)), completion_from_schedule_ms=1000 * (end - scheduled),
                           deadline_miss=end > scheduled + CFG["deadline_s"], rss_bytes=proc.memory_info().rss, cpu_total_s=cpu.user + cpu.system,
                           system_cpu_percent=psutil.cpu_percent(None), **res))
            if tick % 60 == 59:
                print(minutes, "min run, tick", tick + 1, round(res["total_ms"], 1), "ms", flush=True)
    finally:
        out.close()


# ---------------------------------------------------------------------------------------------- servers and samplers
def port_open(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def http_json(url, timeout=600):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    """A fresh uvicorn process per run (no forecast store carried over between runs)."""

    def __init__(self, tag, optimised=True, port=PORT, app="web.v6.backend.app:app", health="/api/v6/health", threads=None):
        self.tag, self.optimised, self.port, self.app, self.health = tag, optimised, port, app, health
        self.threads = chosen_threads() if threads is None else threads
        self.proc = self.log = self.pid = None
        self.startup_s = self.warmup_s = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def alive(self):
        try:
            http_json(self.url + self.health, timeout=2)
            return True
        except OSError:
            return False

    def start(self):
        if port_open(self.port):
            raise RuntimeError(f"port {self.port} is already in use; stop that server first")
        LOGS.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, ENERGYCAST_V6_OPTIMISED="1" if self.optimised else "0", ENERGYCAST_TORCH_THREADS=str(self.threads),
                   PYTHONUNBUFFERED="1")
        self.log = (LOGS / f"server_{self.tag}.log").open("w", encoding="utf-8")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen([str(PY), "-m", "uvicorn", self.app, "--host", "127.0.0.1", "--port", str(self.port)], cwd=PROJECT, env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT)
        while not self.alive():
            if self.proc.poll() is not None or time.perf_counter() - t0 > 600:
                raise RuntimeError(f"server {self.tag} did not start; see logs/server_{self.tag}.log")
            time.sleep(0.5)
        self.startup_s = time.perf_counter() - t0
        # the venv python.exe is a launcher that runs the interpreter as a child process: measure and stop the real server
        kids = [c for c in psutil.Process(self.proc.pid).children(recursive=True) if (c.name() or "").lower().startswith("python")]
        self.pid = kids[-1].pid if kids else self.proc.pid
        return self

    def warmup(self, size):
        t0 = time.perf_counter()
        http_json(f"{self.url}/api/v6/warmup?dataset={DATASET}&size={size}")
        self.warmup_s = time.perf_counter() - t0
        return self.warmup_s

    def stop(self):
        if self.proc is not None:
            try:
                tree = psutil.Process(self.proc.pid).children(recursive=True) + [psutil.Process(self.proc.pid)]
            except psutil.Error:
                tree = []
            for q in tree:
                try:
                    q.terminate()
                except psutil.Error:
                    pass
            psutil.wait_procs(tree, timeout=30)
            t0 = time.perf_counter()
            while port_open(self.port) and time.perf_counter() - t0 < 60:
                time.sleep(0.5)
        if self.log:
            self.log.close()


class Sampler(threading.Thread):
    """1-s samples of RSS and CPU time of the server process (and of the browser processes when given)."""

    def __init__(self, server_pid, browser=False, period=1.0):
        super().__init__(daemon=True)
        self.server, self.browser, self.period = psutil.Process(server_pid), browser, period
        self.rows, self.halt = [], threading.Event()

    def chrome(self):
        out = []
        for p in psutil.Process().children(recursive=True):
            try:
                if (p.name() or "").lower().startswith("chrome"):
                    out.append(p)
            except psutil.Error:
                pass
        return out

    def run(self):
        psutil.cpu_percent(None)
        t0 = time.perf_counter()
        while not self.halt.is_set():
            try:
                c = self.server.cpu_times()
                row = dict(t_s=time.perf_counter() - t0, server_rss_bytes=self.server.memory_info().rss, server_cpu_s=c.user + c.system,
                           system_cpu_percent=psutil.cpu_percent(None))
                if self.browser:
                    rss = cpu = 0.0
                    for p in self.chrome():
                        try:
                            rss += p.memory_info().rss
                            ct = p.cpu_times()
                            cpu += ct.user + ct.system
                        except psutil.Error:
                            pass
                    row.update(browser_rss_bytes=rss, browser_cpu_s=cpu)
                self.rows.append(row)
            except psutil.Error:
                break
            self.halt.wait(self.period)

    def stop(self):
        self.halt.set()
        self.join(5)
        return pd.DataFrame(self.rows)


def command(origin, size, flight, request_id, tick):
    return dict(dataset=DATASET, origin=origin, size=size, budget=BUDGET, reserve=RESERVE, method=None, flight=flight,
                parts=dict(fleet=True, detail=True), mission=None, request_id=request_id, client_tick=tick)


# ---------------------------------------------------------------------------------------------- C: backend/API
async def _api_client(port, size, flight, ticks):
    import websockets
    rows, state = {}, dict(pending=None)
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws/v6/replay", max_size=None, ping_interval=None) as ws:
        await ws.send(json.dumps(command(START_ORIGIN, size, flight, 0, -1)))       # the first manual frame, as the browser does
        await ws.recv()

        async def receiver():
            async for message in ws:
                t = time.perf_counter()
                m = json.loads(message)
                r = rows.get(m.get("client_tick"))
                if r is None or "recv" in r:
                    continue
                r.update(recv=t, status=m.get("status"), processing_ms=m.get("processing_ms"), serialization_ms=m.get("serialization_ms"),
                         server_ms=m.get("server_ms"), bytes=len(message), frame_misses=(m.get("cache") or {}).get("frame_misses"))
                if state["pending"] == r["k"]:
                    state["pending"] = None

        task = asyncio.create_task(receiver())
        base = time.perf_counter() + 0.5
        for k in range(ticks):
            scheduled = base + k * CFG["update_period_s"]
            await asyncio.sleep(max(0.0, scheduled - time.perf_counter()))
            r = rows[k] = dict(k=k, scheduled=scheduled, origin=START_ORIGIN + 1 + k, dropped=False)
            if state["pending"] is not None:       # skip-if-pending: the tick is dropped
                r["dropped"] = True
                continue
            r["sent"] = time.perf_counter()
            state["pending"] = k
            await ws.send(json.dumps(command(START_ORIGIN + 1 + k, size, flight, k + 1, k)))
        end = time.perf_counter() + 120
        while state["pending"] is not None and time.perf_counter() < end:
            await asyncio.sleep(0.05)
        task.cancel()
    df = pd.DataFrame([rows[k] for k in sorted(rows)])
    for c in ("sent", "recv"):
        if c not in df:
            df[c] = np.nan
    df["freshness_ms"] = 1000 * (df.recv - df.scheduled)
    df["round_trip_ms"] = 1000 * (df.recv - df.sent)
    df["scheduled"] = df.scheduled - base
    df["sent"], df["recv"] = df.sent - base, df.recv - base
    return df


def api_runs():
    require_idle()
    protocol("C_api", threads=chosen_threads(), ticks=BROWSER_TICKS)
    plan = [(n, True) for n in SIZES] + [(20, False)]
    meta = []
    for n, opt in plan:
        tag = f"C_api_{n}agents_{'optimised' if opt else 'unoptimised'}"
        raw = fresh(BENCH / f"{tag}_ticks.csv")
        srv = Server(tag, optimised=opt).start()
        try:
            srv.warmup(n)
            flight = http_json(f"{srv.url}/api/v6/flights?dataset={DATASET}")[0]["flight_id"]
            smp = Sampler(srv.pid)
            smp.start()
            df = asyncio.run(_api_client(srv.port, n, flight, BROWSER_TICKS))
            res = smp.stop()
            df.to_csv(raw, index=False)
            res.to_csv(BENCH / f"{tag}_resources.csv", index=False)
            meta.append(dict(run=tag, agents=n, optimised=opt, startup_s=srv.startup_s, warmup_s=srv.warmup_s, flight=flight))
            print("C", tag, flush=True)
        finally:
            srv.stop()
    pd.DataFrame(meta).to_csv(fresh(BENCH / "C_api_runs.csv"), index=False)


# ---------------------------------------------------------------------------------------------- D/E: browser
def browser_run(size, tag, video=False, ticks=BROWSER_TICKS):
    from playwright.sync_api import sync_playwright
    raw = fresh(BENCH / f"{tag}_records.csv")
    srv = Server(tag).start()
    console = []
    try:
        srv.warmup(size)
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=CHROME, headless=True)
            opts = dict(viewport=dict(width=1600, height=900))
            if video:
                opts.update(record_video_dir=str(BENCH / f"{tag}_video"), record_video_size=dict(width=1600, height=900))
            ctx = b.new_context(**opts)
            page = ctx.new_page()
            page.on("console", lambda m: console.append(dict(type=m.type, text=m.text[:300])) if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: console.append(dict(type="pageerror", text=str(e)[:300])))
            page.goto(f"{srv.url}/#v6command", wait_until="domcontentloaded")
            page.wait_for_function("()=>window.__energycastV6Bench && window.__energycastV6Bench.state().connected && window.__energycastV6 && "
                                   "window.__energycastV6.fleet", timeout=180000, polling=500)
            page.evaluate(f"window.__energycastV6Bench.configure({{size:{size}}})")
            page.wait_for_function(f"()=>window.__energycastV6.fleet && window.__energycastV6.fleet.agents.length==={size}", timeout=180000, polling=500)
            page.evaluate(f"window.__energycastV6Bench.step({START_ORIGIN})")
            page.wait_for_function(f"()=>window.__energycastV6.msg && window.__energycastV6.msg.origin_s==={START_ORIGIN} && "
                                   f"window.__energycastV6.msg.size==={size} && !window.__energycastV6Bench.state().pending", timeout=180000, polling=500)
            page.wait_for_timeout(2000)
            page.evaluate("window.__energycastV6Bench.clear()")
            smp = Sampler(srv.pid, browser=True)
            smp.start()
            heap = []
            page.evaluate("window.__energycastV6Bench.play()")
            t0 = time.perf_counter()
            while (left := ticks - 0.5 - (time.perf_counter() - t0)) > 0:      # stop after the last scheduled tick (k = ticks - 1)
                page.wait_for_timeout(int(1000 * min(10.0, left)))
                heap.append(dict(t_s=time.perf_counter() - t0,
                                 js_heap_bytes=page.evaluate("performance.memory ? performance.memory.usedJSHeapSize : null")))
            page.evaluate("window.__energycastV6Bench.pause()")
            page.wait_for_timeout(5000)                                     # the update in flight at the last tick is painted
            recs = page.evaluate("window.__energycastV6Bench.records()")
            res = smp.stop()
            vid = page.video
            ctx.close()
            if video and vid:
                vid.save_as(str(BENCH / f"{tag}.webm"))
            b.close()
    finally:
        srv.stop()
    df = pd.DataFrame(recs)
    df = df[(df.k >= 0) & (df.k < ticks)].copy()
    t_base = df.scheduled.min()
    for c in ("scheduled", "sent", "recv", "parsed", "commit", "paint"):
        if c not in df:
            df[c] = np.nan
    df["freshness_ms"] = df.paint - df.scheduled
    df["receipt_ms"] = df.recv - df.scheduled
    df["transport_ms"] = df.recv - df.sent - df.server_ms
    df["parse_ms"], df["react_commit_ms"], df["paint_after_commit_ms"] = df.parsed - df.recv, df.commit - df.parsed, df.paint - df.commit
    for c in ("scheduled", "sent", "recv", "parsed", "commit", "paint"):
        df[c] = df[c] - t_base
    df.to_csv(raw, index=False)
    res.to_csv(BENCH / f"{tag}_resources.csv", index=False)
    pd.DataFrame(heap).to_csv(BENCH / f"{tag}_js_heap.csv", index=False)
    write_json(BENCH / f"{tag}_meta.json", dict(created_utc=utc_now(), agents=size, video=video, ticks=ticks, startup_s=srv.startup_s,
                                                warmup_s=srv.warmup_s, console=console, url=srv.url + "/#v6command",
                                                frontend_bundle=sorted(x.name for x in (PROJECT / "web/v6/frontend/dist/assets").glob("*"))))
    print("browser", tag, flush=True)


def browser_runs(video=False):
    require_idle()
    if video:
        protocol("E_recording", threads=chosen_threads(), ticks=BROWSER_TICKS)
        browser_run(20, "E_recording_20agents", video=True)
    else:
        protocol("D_browser", threads=chosen_threads(), ticks=BROWSER_TICKS)
        for n in SIZES:
            browser_run(n, f"D_browser_{n}agents")


# ---------------------------------------------------------------------------------------------- summaries and gates
def _q(s, prefix):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not len(s):
        return {f"{prefix}_{k}": float("nan") for k in ("p50", "p95", "p99", "max")}
    return {f"{prefix}_p50": s.quantile(.5), f"{prefix}_p95": s.quantile(.95), f"{prefix}_p99": s.quantile(.99), f"{prefix}_max": s.max()}


def _resources(path, seconds):
    if not path.exists():
        return {}
    r = pd.read_csv(path)
    if r.empty:
        return {}
    out = dict(server_peak_rss_mb=r.server_rss_bytes.max() / 2**20, server_rss_growth_mb=(r.server_rss_bytes.iloc[-1] - r.server_rss_bytes.iloc[0]) / 2**20,
               server_cpu_pct_of_one_core=100 * (r.server_cpu_s.iloc[-1] - r.server_cpu_s.iloc[0]) / max(1e-9, r.t_s.iloc[-1] - r.t_s.iloc[0]),
               system_cpu_pct_mean=r.system_cpu_percent.iloc[1:].mean())
    if "browser_cpu_s" in r:
        out.update(browser_peak_rss_mb=r.browser_rss_bytes.max() / 2**20,
                   browser_cpu_pct_of_one_core=100 * (r.browser_cpu_s.iloc[-1] - r.browser_cpu_s.iloc[0]) / max(1e-9, r.t_s.iloc[-1] - r.t_s.iloc[0]))
    return out


def summarise():
    BENCH.mkdir(parents=True, exist_ok=True)
    tables = {}
    # A
    p = BENCH / "A_model_only_calls.csv"
    if p.exists():
        t = pd.read_csv(p)
        t = t[t.phase == "timed"]
        rows = []
        for (kind, th, n), g in t.groupby(["kind", "threads", "agents"]):
            rows.append(dict(kind=kind, threads=th, agents=n, calls=len(g), **_q(g.total_ms, "total_ms"), bank_ms_p50=g.bank_ms.median(),
                             exp24_ms_p50=g.exp24_ms.median(), v6_ms_p50=g.v6_ms.median()))
        tables["A_model_only_summary"] = pd.DataFrame(rows)
    # B throughput and before/after
    p = BENCH / "B_throughput_updates.csv"
    if p.exists():
        t = pd.read_csv(p)
        t = t[t.phase == "timed"]
        rows = []
        for (mode, n), g in t.groupby(["mode", "agents"], sort=False):
            rows.append(dict(mode=mode, agents=n, updates=len(g), **_q(g.total_ms, "total_ms"), mean_ms=g.total_ms.mean(),
                             updates_per_s=1000 / g.total_ms.mean(), agent_forecasts_per_s=n * 1000 / g.total_ms.mean(),
                             serialization_ms_p50=g.serialization_ms.median(), bytes_mean=g.bytes.mean(),
                             model_inference_ms_mean=g.stage_model_inference_ms.mean() + g.stage_power_inference_ms.mean() + g.stage_joint_inference_ms.mean(),
                             frame_misses_mean=pd.to_numeric(g.frame_misses, errors="coerce").mean()))
        b = pd.DataFrame(rows)
        tables["B_pipeline_throughput_summary"] = b
        ba = []
        for n in SIZES:
            def get(mode, col):
                s = b[(b["mode"] == mode) & (b.agents == n)]
                return float(s[col].iloc[0]) if len(s) else float("nan")
            row = dict(agents=n)
            for mode in ("V5_app", "V6_reference", "V6_optimised"):
                row[f"{mode}_p50_ms"], row[f"{mode}_p95_ms"] = get(mode, "total_ms_p50"), get(mode, "total_ms_p95")
            row["speedup_p50_vs_V6_reference"] = row["V6_reference_p50_ms"] / row["V6_optimised_p50_ms"]
            row["speedup_p50_vs_V5_app"] = row["V5_app_p50_ms"] / row["V6_optimised_p50_ms"]
            ba.append(row)
        tables["before_after"] = pd.DataFrame(ba)
    # B paced
    paced_rows = []
    for m in (5, 15, 30):
        p = BENCH / f"B_paced_{m}min_ticks.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p)
        complete = len(g) == m * 60
        paced_rows.append(dict(duration_min=m, ticks=len(g), complete=complete, **_q(g.total_ms, "total_ms"), mean_ms=g.total_ms.mean(),
                               deadline_misses=int(g.deadline_miss.sum()), miss_pct=100 * g.deadline_miss.mean(),
                               max_queue_delay_ms=g.queue_delay_ms.max(), max_completion_from_schedule_ms=g.completion_from_schedule_ms.max(),
                               achieved_rate_hz=(len(g) - 1) / max(1e-9, g.end_s.iloc[-1] - g.scheduled_s.iloc[0]) if len(g) > 1 else float("nan"),
                               peak_rss_mb=g.rss_bytes.max() / 2**20, rss_growth_mb=(g.rss_bytes.iloc[-1] - g.rss_bytes.iloc[0]) / 2**20,
                               process_cpu_pct_of_one_core=100 * (g.cpu_total_s.iloc[-1] - g.cpu_total_s.iloc[0]) / max(1e-9, g.end_s.iloc[-1] - g.end_s.iloc[0]),
                               system_cpu_pct_mean=g.system_cpu_percent.iloc[1:].mean(), bytes_mean=g.bytes.mean(),
                               frame_misses_mean=g.frame_misses.mean(), cache_entries_max=g.cache_entries.max()))
    if paced_rows:
        tables["B_paced_summary"] = pd.DataFrame(paced_rows)
    # C
    c_rows = []
    for n, opt in [(n, True) for n in SIZES] + [(20, False)]:
        tag = f"C_api_{n}agents_{'optimised' if opt else 'unoptimised'}"
        p = BENCH / f"{tag}_ticks.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p)
        got = g[g.recv.notna()]
        on = (g.freshness_ms <= 1000) & ~g.dropped
        c_rows.append(dict(run=tag, agents=n, optimised=opt, scheduled_ticks=len(g), received=len(got), on_time_pct=100 * on.mean(),
                           **_q(got.freshness_ms, "freshness_api_ms"), dropped=int(g.dropped.sum()), dropped_pct=100 * g.dropped.mean(),
                           **_q(got.processing_ms, "server_processing_ms"), server_ms_p50=got.server_ms.median(),
                           transport_ms_p50=(got.round_trip_ms - got.server_ms).median(), transport_ms_p95=(got.round_trip_ms - got.server_ms).quantile(.95),
                           bytes_mean=got.bytes.mean(), **_resources(BENCH / f"{tag}_resources.csv", len(g))))
    if c_rows:
        tables["C_api_summary"] = pd.DataFrame(c_rows)
    # D / E
    d_rows = []
    for tag, n, run in [(f"D_browser_{n}agents", n, "D") for n in SIZES] + [("E_recording_20agents", 20, "E")]:
        p = BENCH / f"{tag}_records.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p)
        g["stale"] = g.get("stale", pd.Series(False, index=g.index)).fillna(False).astype(bool)
        g["dropped"] = g.dropped.astype(bool)
        painted = g[g.paint.notna() & ~g.dropped & ~g.stale]
        lost = g.dropped | g.stale
        on = (g.freshness_ms <= 1000) & ~lost
        heap = pd.read_csv(BENCH / f"{tag}_js_heap.csv") if (BENCH / f"{tag}_js_heap.csv").exists() else pd.DataFrame()
        dur = (painted.paint.max() - g.scheduled.min()) / 1000 if len(painted) else float("nan")
        row = dict(run=run, tag=tag, agents=n, video=run == "E", scheduled_ticks=len(g), painted=len(painted), on_time_pct=100 * on.mean(),
                   **_q(painted.freshness_ms, "freshness_ms"), dropped=int(lost.sum()), dropped_pct=100 * lost.mean(),
                   achieved_update_rate_hz=len(painted) / dur if dur and dur > 0 else float("nan"),
                   **_q(painted.processing_ms, "server_processing_ms"), transport_ms_p50=painted.transport_ms.median(),
                   transport_ms_p95=painted.transport_ms.quantile(.95), parse_ms_p50=painted.parse_ms.median(),
                   react_commit_ms_p50=painted.react_commit_ms.median(), react_commit_ms_p95=painted.react_commit_ms.quantile(.95),
                   paint_after_commit_ms_p50=painted.paint_after_commit_ms.median(), map_ms_p50=painted.map_ms.median(),
                   bytes_mean=painted.bytes.mean(), js_heap_peak_mb=heap.js_heap_bytes.max() / 2**20 if len(heap) else float("nan"),
                   js_heap_growth_mb=(heap.js_heap_bytes.iloc[-1] - heap.js_heap_bytes.iloc[0]) / 2**20 if len(heap) > 1 else float("nan"),
                   **_resources(BENCH / f"{tag}_resources.csv", len(g)))
        row["k_criteria_met"] = bool(row["on_time_pct"] >= 95 and row["freshness_ms_p95"] <= 1000 and row["dropped_pct"] <= 1 and len(g) >= BROWSER_TICKS)
        d_rows.append(row)
    if d_rows:
        tables["D_E_browser_summary"] = pd.DataFrame(d_rows)
    for name, df in tables.items():
        df.to_csv(BENCH / f"{name}.csv", index=False, float_format="%.4f")
    gate_jk(tables)


def gate_jk(tables):
    paced_t = tables.get("B_paced_summary")
    runs = [] if paced_t is None else paced_t.to_dict("records")
    complete = paced_t is not None and sorted(paced_t.duration_min) == [5, 15, 30] and bool(paced_t.complete.all())
    if not complete:
        j, j_reason = "NOT_EVALUATED", "the 5-, 15- and 30-min paced runs at 20 agents are not all present and complete"
    elif all(r["deadline_misses"] == 0 and r["total_ms_p99"] < 1000 for r in runs):
        j, j_reason = "PASS", "zero missed 1-s deadlines and P99 < 1000 ms in all three paced runs at 20 agents"
    elif all(r["deadline_misses"] <= .01 * r["ticks"] for r in runs):
        j, j_reason = "PARTIAL", "deadline misses <= 1% of ticks in every paced run, but not zero (or P99 >= 1000 ms)"
    else:
        j, j_reason = "FAIL", "deadline misses > 1% of ticks in at least one paced run"
    qa_path = OUT / "application_qa" / "qa_summary.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8")) if qa_path.exists() else None
    qa_ok = qa is not None and not qa.get("failed")
    d = tables.get("D_E_browser_summary")
    per = {} if d is None else {int(r["agents"]): r for r in d[d.run == "D"].to_dict("records")}
    met = {n: bool(per[n]["k_criteria_met"]) for n in per}
    sustain = max([n for n in met if met[n]], default=None)
    if not all(n in per for n in SIZES):
        k, k_reason = "NOT_EVALUATED", f"browser runs present for {sorted(per)} only"
    elif qa is None:
        k, k_reason = "PENDING_QA", "browser criteria measured; the application QA has not been run yet"
    elif not qa_ok:
        k, k_reason = "FAIL", f"application QA checks failed: {qa.get('failed')}"
    elif met[20]:
        k, k_reason = "PASS", "at 20 agents >= 95% on time, P95 freshness <= 1000 ms, dropped <= 1%, and the QA checks pass"
    elif met[5] or met[10]:
        k, k_reason = "PARTIAL", f"criteria hold at {[n for n in (5, 10) if met[n]]} agents but not at 20; sustainable workload {sustain} agents at 1 Hz"
    else:
        k, k_reason = "FAIL", "criteria do not hold at 5 agents"
    e = None if d is None else d[d.run == "E"].to_dict("records")
    write_json(OUT / "gate_JK.json", dict(
        evaluated_utc=utc_now(), V6_J=j, V6_J_reason=j_reason, V6_J_rule=GATES["V6_J_computational_pipeline"]["rule"], V6_J_runs=runs,
        V6_K=k, V6_K_reason=k_reason, V6_K_rule=GATES["V6_K_interactive_application"]["rule"],
        V6_K_per_fleet_size={str(n): dict(criteria_met=met[n], on_time_pct=per[n]["on_time_pct"], freshness_p95_ms=per[n]["freshness_ms_p95"],
                                          dropped_pct=per[n]["dropped_pct"], scheduled_ticks=per[n]["scheduled_ticks"]) for n in sorted(per)},
        sustainable_fleet_size=sustain, qa=dict(present=qa is not None, passed=qa_ok, failed=None if qa is None else qa.get("failed")),
        recording_run_reported_separately=e or None,
        end_to_end_20_uavs_at_1s_sustained=bool(met.get(20)) and j == "PASS",
        claim=("20 UAVs at 1 s were sustained end-to-end in the browser and in the paced pipeline" if met.get(20) and j == "PASS" else
               f"real-time operation at 20 UAVs is not claimed; largest sustained browser workload: {sustain} UAVs at 1 Hz"),
        note="Pipeline latency (benchmark B) is never presented as browser latency (benchmark D); the recording run (E) is not used for V6-K.",
        sources=dict(paced="benchmarks/B_paced_*min_ticks.csv", browser="benchmarks/D_browser_*agents_records.csv",
                     qa="application_qa/qa_summary.json")))


if __name__ == "__main__":
    mode = sys.argv[1]
    torch.set_num_threads(chosen_threads())
    log = RunLog(f"EXP67-{mode}" + (f"-{sys.argv[2]}" if len(sys.argv) > 2 else ""), Path(__file__))
    try:
        if mode == "A":
            model_only()
        elif mode == "B_throughput":
            throughput()
        elif mode == "B_paced":
            paced(int(sys.argv[2]))
        elif mode == "C":
            api_runs()
        elif mode == "D":
            browser_runs(video=False)
        elif mode == "E":
            browser_runs(video=True)
        elif mode == "summarise":
            summarise()
        else:
            raise SystemExit(__doc__)
        log.close("completed", "results/EXP67_runtime_application/")
    except BaseException as error:
        log.close("error", note=repr(error)[:400])
        raise
