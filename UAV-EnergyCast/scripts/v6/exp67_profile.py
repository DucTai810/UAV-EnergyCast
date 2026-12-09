"""EXP67 stage profiling of the interactive application path (protocol: configs/v6/EXP67_runtime_application.json, "profiling").

    exp67_profile.py inproc <V5_app|V6_reference|V6_optimised>   stage timings, 1/5/10/20 agents, 3 warm-up + 30 updates
    exp67_profile.py cprofile <mode>                             cProfile of 10 updates at 20 agents (after 3 warm-up)
    exp67_profile.py browser                                     V5 app and V6 app in Chrome, 20 UAVs, 30 updates on two views
    exp67_profile.py summarise                                   profiling/stage_summary.csv, browser_summary.csv, bottlenecks.json

Stage attribution: the functions an update calls are wrapped (in this process only) with an exclusive/inclusive stage timer
(energycast_v6.app_service.Stages): nested stages are subtracted from their parent, so per-update exclusive times add up to
the update's wall time ("unattributed" is the remainder). Each mode runs in its own process. Nothing in the application
code is changed by the wrappers; they only time calls. Timing runs start only after MACHINE_IDLE_OK exists.
Output: results/EXP67_runtime_application/profiling/.
"""
from __future__ import annotations

import cProfile
import io
import json
import pstats
import sys
import time
from pathlib import Path

import _v6path  # noqa: F401
import numpy as np
import pandas as pd
import psutil
import torch

import energycast_v5.app_service as A5
import energycast_v5.frozen_v4 as F4
import energycast_v5.inference as INF
import energycast_v6.app_service as A6
from energycast_v6.common import RunLog, utc_now, write_json
from exp67_benchmark import (BUDGET, CFG, DATASET, OUT, RESERVE, START_ORIGIN, RowWriter, Runner, Server, fresh, port_open, protocol,
                             require_idle)

PROF = OUT / "profiling"
P, V = "power_w", "hspeed_mps"
WARM, UPDATES = CFG["profiling"]["warmup_updates"], CFG["profiling"]["updates_per_configuration"]
BROWSER_UPDATES, BROWSER_AGENTS = 30, 20


def neural_stage(model, *a, **k):
    t = set(getattr(model, "targets", ()))
    return "joint_inference" if {P, V} <= t else "power_inference" if P in t else "motion_inference"


def instrument(stages, mode):
    """Wrap the functions of one update with stage timers (module attributes, this process only)."""
    w = stages.wrap
    torch.load = w("model_loading", torch.load)
    F4.sha256 = w("model_loading", F4.sha256)                    # checkpoint verification inside exp24_neural_predict
    A6.X65.load = w("model_loading", A6.X65.load)                # exp65_independent.v6_predict loads members per call
    A6.X65.members = w("model_loading", A6.X65.members)
    A6.load_v6 = w("model_loading", A6.load_v6)
    INF.V5ModelBank.predict = w("model_inference", INF.V5ModelBank.predict)     # exclusive part = bank overhead
    INF.predict = w(neural_stage, INF.predict)                   # V5 neural members (D power, E speed, J joint, Downstream)
    INF.V5ModelBank._speed = w("motion_inference", INF.V5ModelBank._speed)
    INF.exp24_neural_predict = w("power_inference", INF.exp24_neural_predict)
    INF.exp19_energy_interval = w("power_inference", INF.exp19_energy_interval)
    INF.ma_power = w("power_inference", INF.ma_power)
    A6.X65.predict = w("joint_inference", A6.X65.predict)
    A6.predict_v6 = w("joint_inference", A6.predict_v6)
    for name in ("crossing_within", "extrapolated_range"):
        setattr(A5, name, w("range", getattr(A5, name)))
    for name in ("rank_candidates", "station_recommendation", "route_assessment", "reassign"):
        setattr(A5, name, w("mission", getattr(A5, name)))
    A6.rank_candidates = w("mission", A6.rank_candidates)
    orig_clean = A5.clean

    def timed_clean(x):        # clean() is recursive through the A5 module global: time the outermost call only
        with stages("serialisation_clean"):
            A5.clean = orig_clean
            try:
                return orig_clean(x)
            finally:
                A5.clean = timed_clean
    A5.clean = A6.clean = timed_clean
    if mode == "V5_app":
        A5.window_at = w("window_assembly", A5.window_at)
        A5.moving_average = w("motion_inference", A5.moving_average)
        A5.V5Service.fleet = w("fleet_state", A5.V5Service.fleet)
        A5.V5Service.forecast = w("forecast_assembly", A5.V5Service.forecast)
        A5.V5Service._matured = w("matured_errors", A5.V5Service._matured)


def inproc(mode):
    require_idle()
    threads = int(CFG["torch_threads"]["default_before_choice"])
    protocol(f"profile_{mode}", threads=threads, note="profiling runs before the thread choice and uses the configured default")
    PROF.mkdir(parents=True, exist_ok=True)
    r = Runner(mode, threads)
    stages = r.svc.stages if mode != "V5_app" else A6.Stages()
    instrument(stages, mode)
    upd = RowWriter(PROF / f"inprocess_{mode}_updates.csv", ["mode", "agents", "phase", "k", "origin", "total_ms", "frame_ms", "json_ms", "bytes",
                                                             "attributed_ms", "frame_misses"])
    st = RowWriter(PROF / f"inprocess_{mode}_stages.csv", ["mode", "agents", "phase", "k", "stage", "exclusive_ms", "inclusive_ms", "calls"])
    proc = psutil.Process()
    try:
        for n in CFG["profiling"]["fleet_sizes"]:
            r.reset_cache()
            for k in range(-WARM, UPDATES):
                o = START_ORIGIN + k
                if mode == "V5_app":
                    stages.reset()
                t0 = time.perf_counter()
                if mode == "V5_app":
                    msg = dict(status="ok", fleet=r.svc.fleet(DATASET, o, n, BUDGET, RESERVE, None),
                               forecast=r.svc.forecast(DATASET, r.flight, o, BUDGET, RESERVE))
                else:
                    msg = r.svc.frame(dict(dataset=DATASET, origin=o, size=n, budget=BUDGET, reserve=RESERVE, flight=r.flight,
                                           parts=dict(fleet=True, detail=True)))
                t1 = time.perf_counter()
                text = json.dumps(msg, allow_nan=False) if mode == "V5_app" else json.dumps(msg, allow_nan=False, separators=(",", ":"))
                t2 = time.perf_counter()
                snap = stages.snapshot_ms()
                excl = dict(snap["exclusive"], serialisation_json=1000 * (t2 - t1))
                total = 1000 * (t2 - t0)
                excl["unattributed"] = total - sum(excl.values())
                phase = "warmup" if k < 0 else "timed"
                upd.write(dict(mode=mode, agents=n, phase=phase, k=k, origin=o, total_ms=total, frame_ms=1000 * (t1 - t0), json_ms=1000 * (t2 - t1),
                               bytes=len(text), attributed_ms=total - excl["unattributed"],
                               frame_misses=(msg.get("cache") or {}).get("frame_misses")))
                for s, v in excl.items():
                    st.write(dict(mode=mode, agents=n, phase=phase, k=k, stage=s, exclusive_ms=v, inclusive_ms=snap["inclusive"].get(s, v),
                                  calls=snap["calls"].get(s, 1)))
            print("profile", mode, n, "rss MB", round(proc.memory_info().rss / 2**20), flush=True)
    finally:
        upd.close()
        st.close()


def cprof(mode):
    require_idle()
    PROF.mkdir(parents=True, exist_ok=True)
    path = fresh(PROF / f"cprofile_{mode}_20agents.txt")
    r = Runner(mode, int(CFG["torch_threads"]["default_before_choice"]))
    for k in range(-WARM, 0):
        r.update(START_ORIGIN + k, 20)
    pr = cProfile.Profile()
    pr.enable()
    for k in range(10):
        r.update(START_ORIGIN + k, 20)
    pr.disable()
    s = io.StringIO()
    s.write(f"cProfile of 10 application updates at 20 agents, mode {mode} (origins {START_ORIGIN}-{START_ORIGIN + 9}, after {WARM} warm-up "
            f"updates); profiler overhead inflates absolute times - use profiling/stage_summary.csv for timings.\n\n== by cumulative time ==\n")
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(45)
    s.write("\n== by internal time ==\n")
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(30)
    path.write_text(s.getvalue().replace(str(Path.cwd()), "."), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- browser transport/render profile
WS_HOOK = """(()=>{const W=window.WebSocket;const log=[];window.__wsProf=log;
function H(url,prot){const s=prot?new W(url,prot):new W(url);const send=s.send.bind(s);
 s.send=d=>{try{const m=JSON.parse(d);log.push({id:m.request_id,size:m.size,origin:m.origin,sent:performance.now()})}catch(e){}return send(d)};
 s.addEventListener('message',e=>{const t=performance.now(),x=e.data;const m=/"request_id":\\s*(\\d+)/.exec(x);if(!m)return;const id=+m[1];
  let r=null;for(let i=log.length-1;i>=0;i--){if(log[i].id===id&&log[i].recv===undefined){r=log[i];break}}if(!r)return;
  r.recv=t;r.bytes=x.length;const p=/"processing_ms":\\s*([0-9.]+)/.exec(x),q=/"serialization_ms":\\s*([0-9.]+)/.exec(x);
  r.processing_ms=p?+p[1]:null;r.serialization_ms=q?+q[1]:null;requestAnimationFrame(()=>requestAnimationFrame(()=>{r.paint=performance.now()}))});
 return s}
H.prototype=W.prototype;H.CONNECTING=0;H.OPEN=1;H.CLOSING=2;H.CLOSED=3;window.WebSocket=H;})();"""


def _collect(page, n_updates, start, stop, timeout_s=900):
    page.evaluate("window.__wsProf.length=0")
    start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        page.wait_for_timeout(2000)
        if page.evaluate("window.__wsProf.filter(r=>r.paint!==undefined).length") >= n_updates:
            break
    stop()
    page.wait_for_timeout(4000)
    return page.evaluate("window.__wsProf.map(r=>({...r}))")


def browser():
    require_idle()
    from playwright.sync_api import sync_playwright
    from exp67_benchmark import CHROME
    protocol("profile_browser")
    PROF.mkdir(parents=True, exist_ok=True)
    rows, n_upd, na = [], BROWSER_UPDATES, BROWSER_AGENTS
    v5_port = 8002 if not port_open(8002) else 8012
    plans = [("V5_app", Server("profile_browser_V5", port=v5_port, app="web.v5.backend.app:app", health="/api/v5/health",
                               threads=int(CFG["torch_threads"]["default_before_choice"]))),
             ("V6_app", Server("profile_browser_V6", threads=int(CFG["torch_threads"]["default_before_choice"])))]
    for app, srv in plans:
        srv.start()
        try:
            with sync_playwright() as p:
                b = p.chromium.launch(executable_path=CHROME, headless=True)
                ctx = b.new_context(viewport=dict(width=1600, height=900))
                ctx.add_init_script(WS_HOOK)
                page = ctx.new_page()
                if app == "V5_app":
                    page.goto(f"{srv.url}/#v5fleet", wait_until="domcontentloaded")
                    page.wait_for_function("()=>window.__energycastV5!==undefined", timeout=600000, polling=500)
                    page.get_by_label("V5 fleet size", exact=True).select_option(str(na))
                    page.wait_for_function(f"()=>window.__energycastV5.msg.fleet.agents.length==={na}", timeout=600000, polling=500)
                    views = [("fleet", "v5fleet"), ("power", "v5power")]
                    def start():
                        page.locator(".v5-controls .play-controls button.primary", has_text="Play").click()

                    def stop():
                        page.locator(".v5-controls .play-controls button.primary", has_text="Pause").click()
                else:
                    page.goto(f"{srv.url}/#v6command", wait_until="domcontentloaded")
                    page.wait_for_function("()=>window.__energycastV6Bench && window.__energycastV6Bench.state().connected && window.__energycastV6 && "
                                           "window.__energycastV6.fleet", timeout=600000, polling=500)
                    page.evaluate(f"window.__energycastV6Bench.configure({{size:{na}}})")
                    page.wait_for_function(f"()=>window.__energycastV6.fleet.agents.length==={na}", timeout=600000, polling=500)
                    views = [("fleet", "v6command"), ("power", "v6power")]
                    def start():
                        page.evaluate("window.__energycastV6Bench.clear(); window.__energycastV6Bench.play()")

                    def stop():
                        page.evaluate("window.__energycastV6Bench.pause()")
                for view, route in views:
                    page.goto(f"{srv.url}/#{route}", wait_until="domcontentloaded")
                    page.wait_for_timeout(3000)
                    recs = _collect(page, n_upd, start, stop)
                    v6recs = page.evaluate("window.__energycastV6Bench ? window.__energycastV6Bench.records() : []") if app == "V6_app" else []
                    byid = {r.get("request_id"): r for r in v6recs}
                    for r in recs:
                        if r.get("paint") is None:
                            continue
                        x = byid.get(r["id"], {})
                        rows.append(dict(app=app, view=view, request_id=r["id"], agents=r.get("size"), origin=r.get("origin"), bytes=r.get("bytes"),
                                         processing_ms=r.get("processing_ms"), serialization_ms=r.get("serialization_ms"),
                                         round_trip_ms=r["recv"] - r["sent"],
                                         transport_ms=r["recv"] - r["sent"] - (r.get("processing_ms") or 0) - (r.get("serialization_ms") or 0),
                                         render_ms=r["paint"] - r["recv"], end_to_end_ms=r["paint"] - r["sent"], sent_ms=r["sent"],
                                         parse_ms=(x["parsed"] - x["recv"]) if x.get("parsed") else None,
                                         frontend_state_update_ms=(x["commit"] - x["parsed"]) if x.get("commit") else None,
                                         map_update_ms=x.get("map_ms") if view == "fleet" else None))
                    print("browser profile", app, view, len(recs), flush=True)
                ctx.close()
                b.close()
        finally:
            srv.stop()
    df = pd.DataFrame(rows)
    df.to_csv(fresh(PROF / "browser_updates.csv"), index=False)
    write_json(PROF / "browser_profile_meta.json", dict(created_utc=utc_now(), v5_port=v5_port, v6_port=8003, updates_per_view=n_upd, agents=na,
                                                        torch_threads=int(CFG["torch_threads"]["default_before_choice"]),
                                                        note="V5: web/v5/backend + web/v5/frontend/dist unchanged; V6: web/v6 (optimised service). "
                                                             "Headless Chrome, no recording. Transport = round trip - server processing - "
                                                             "serialisation; render = double requestAnimationFrame after receipt."))


# ---------------------------------------------------------------------------------------------- summary
def summarise():
    rows, totals = [], []
    for mode in CFG["profiling"]["configurations"]:
        pu, ps = PROF / f"inprocess_{mode}_updates.csv", PROF / f"inprocess_{mode}_stages.csv"
        if not (pu.exists() and ps.exists()):
            continue
        u, s = pd.read_csv(pu), pd.read_csv(ps)
        u, s = u[u.phase == "timed"], s[s.phase == "timed"]
        for n, g in u.groupby("agents"):
            totals.append(dict(mode=mode, agents=n, updates=len(g), total_ms_mean=g.total_ms.mean(), total_ms_p50=g.total_ms.median(),
                               total_ms_p95=g.total_ms.quantile(.95), json_ms_mean=g.json_ms.mean(), bytes_mean=g.bytes.mean()))
            sg = s[s.agents == n]
            mean_total = g.total_ms.mean()
            for stage, h in sg.groupby("stage"):
                per = h.groupby("k").exclusive_ms.sum().reindex(g.k, fill_value=0.0)
                rows.append(dict(mode=mode, agents=n, stage=stage, exclusive_ms_mean=per.mean(), exclusive_ms_p50=per.median(),
                                 exclusive_ms_p95=per.quantile(.95), share_of_update_pct=100 * per.mean() / mean_total,
                                 calls_per_update=h.groupby("k").calls.sum().mean()))
    st = pd.DataFrame(rows).sort_values(["mode", "agents", "exclusive_ms_mean"], ascending=[True, True, False])
    st.to_csv(PROF / "stage_summary.csv", index=False, float_format="%.4f")
    tot = pd.DataFrame(totals)
    tot.to_csv(PROF / "update_totals.csv", index=False, float_format="%.4f")
    out = dict(created_utc=utc_now(), source="profiling/inprocess_*_stages.csv", top_stages_at_20_agents={})
    for mode in st["mode"].unique():
        g = st[(st["mode"] == mode) & (st.agents == 20)].head(6)
        out["top_stages_at_20_agents"][mode] = g[["stage", "exclusive_ms_mean", "share_of_update_pct"]].round(2).to_dict("records")
    bu = PROF / "browser_updates.csv"
    if bu.exists():
        b = pd.read_csv(bu)
        brow = []
        for (app, view), g in b.groupby(["app", "view"]):
            r = dict(app=app, view=view, updates=len(g), bytes_mean=g.bytes.mean())
            for c in ("processing_ms", "serialization_ms", "transport_ms", "render_ms", "end_to_end_ms", "parse_ms", "frontend_state_update_ms",
                      "map_update_ms"):
                x = pd.to_numeric(g[c], errors="coerce").dropna()
                r[f"{c}_p50"], r[f"{c}_p95"] = (x.median(), x.quantile(.95)) if len(x) else (np.nan, np.nan)
            gaps = np.diff(np.sort(g.sent_ms.to_numpy()))
            r["achieved_update_interval_ms_p50"] = float(np.median(gaps)) if len(gaps) else np.nan
            brow.append(r)
        pd.DataFrame(brow).to_csv(PROF / "browser_summary.csv", index=False, float_format="%.4f")
        out["browser"] = pd.DataFrame(brow).round(2).to_dict("records")
    write_json(PROF / "bottlenecks.json", out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    log = RunLog(f"EXP67-profile-{cmd}" + (f"-{sys.argv[2]}" if len(sys.argv) > 2 else ""), Path(__file__))
    try:
        if cmd == "inproc":
            inproc(sys.argv[2])
        elif cmd == "cprofile":
            cprof(sys.argv[2])
        elif cmd == "browser":
            browser()
        elif cmd == "summarise":
            summarise()
        else:
            raise SystemExit(__doc__)
        log.close("completed", "results/EXP67_runtime_application/profiling/")
    except BaseException as error:
        log.close("error", note=repr(error)[:400])
        raise
