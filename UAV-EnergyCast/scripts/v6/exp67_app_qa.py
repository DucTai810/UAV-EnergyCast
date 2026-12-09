"""EXP67 application QA of the V6 Smart City application in a real browser (Chrome via Playwright).

    exp67_app_qa.py            11 actual screenshots + value, causality, label, provenance and console checks
    exp67_app_qa.py --video    the same walk-through recorded as a local demonstration video with English captions
                               (written to application_qa/video_run/; recording runs are never used for timing gates)

Starts a fresh V6 backend (uvicorn, 127.0.0.1:8003, optimised service, torch threads from benchmarks/thread_choice.json).
Checks compare what the page shows with the service's API output for the same request, and the gate labels with the
gate files read independently here. Nothing is uploaded or published. Runs only after MACHINE_IDLE_OK exists
(the command-center screenshots show live timings).
Output: results/EXP67_runtime_application/application_qa/
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import time
from pathlib import Path

import _v6path  # noqa: F401
from playwright.sync_api import sync_playwright

from energycast_v6.common import PROJECT, RESULTS, RunLog, sha256, utc_now, write_json
from exp67_benchmark import CHROME, OUT, Server, http_json, require_idle

FLEET, ORIGIN, DATASET = 20, 150, "AMOVFLY"
BUDGET = 20        # simulated usable energy for the walk-through (a 10-Wh budget leaves no feasible candidate by t = 150 s)
SHOTS = [("v6command", "fleet_command_center", "Fleet command center: 20 virtual UAVs replaying held-out recordings, energy states, warnings, mission, freshness and latency."),
         ("v6power", "power_forecasting", "Power forecasting: recorded power up to the origin, 60-s forecasts of every method with gate status, energy at 1-60 s, matured errors."),
         ("v6motion", "ground_speed_forecasting", "Ground-speed forecasting: recorded horizontal speed, constant-speed V4 default, V5 and V6 research methods, path length at 1-60 s."),
         ("v6regime", "flight_regime_monitoring", "Proxy flight regime from the causal 30-s window (not an autopilot mode), descriptors, ACEM gates and the frozen adaptive rule."),
         ("v6compare", "model_comparison", "Model comparison: statuses from gate files, no ranking; session errors only from matured forecasts."),
         ("v6range", "conditional_remaining_distance", "Conditional remaining distance within the validated 60-s window; extrapolation labelled; no validated interval (V6-G)."),
         ("v6reliability", "reliability_uncertainty", "Reliability flags of the frozen EXP63 rules (uncalibrated) and the calibrated V4 EXP19 energy interval."),
         ("v6missions", "mission_allocation", "User-created mission evaluated against every candidate UAV with energy-budget explanation (advisory only)."),
         ("v6rth", "return_to_home", "Return-to-Home margins per UAV over straight schematic routes; durations above 60 s marked extrapolated."),
         ("v6charging", "charging_reassignment", "Charging recommendations, station queues, advisory reassignment and the event history with CSV export."),
         ("v6perf", "computational_performance", "Computational performance: live freshness and server time, per-stage breakdown, and the measured EXP67 benchmark files.")]
DOM_TABLE = """(title)=>{const p=[...document.querySelectorAll('section.panel')].filter(s=>s.offsetParent!==null)
 .find(s=>(s.querySelector('h2')?.textContent||'').startsWith(title));
 return p?[...p.querySelectorAll('tbody')[0]?.querySelectorAll(':scope > tr')||[]].map(tr=>[...tr.children].map(td=>td.innerText.trim())):null}"""


def num(text):
    m = re.search(r"-?[\d,]*\.?\d+", text or "")
    return float(m.group(0).replace(",", "")) if m else None


def close(dom, value, digits):
    return value is None and (dom or "").startswith("—") or (value is not None and num(dom) is not None and abs(num(dom) - value) <= .5 * 10 ** -digits + 1e-9)


def gates_from_files():
    """V6 gate decisions read directly from the result files (independently of the application code)."""
    def read(path, key):
        p = RESULTS / path
        if not p.exists():
            return "NOT_EVALUATED"
        try:
            return json.loads(p.read_text(encoding="utf-8")).get(key, "NOT_EVALUATED")
        except ValueError:
            return "NOT_EVALUATED"
    g = {f"V6-{k}": read("EXP61_adaptive_energy_motion/gates_B_C_D.json", f"V6_{k}") for k in "BCD"}
    g.update({"V6-E": read("EXP62_regime_aware_forecasting/gate_E.json", "V6_E"), "V6-F": read("EXP63_adaptive_range/gate_F.json", "V6_F"),
              "V6-G": read("EXP64_joint_uncertainty/gate_G.json", "V6_G"), "V6-H": read("EXP65_independent_validation/independent_results.json", "V6_H"),
              "V6-I": read("EXP66_robust_mission_decisions/gate_I.json", "decision")})
    return g


def main(video=False):
    require_idle()
    out = OUT / "application_qa" / ("video_run" if video else "")
    out.mkdir(parents=True, exist_ok=True)
    checks, steps, console, chapters = [], [], [], []
    began = time.perf_counter()

    def check(name, ok, detail=""):
        checks.append(dict(check=name, passed=bool(ok), detail=str(detail)[:400]))
        print(("PASS " if ok else "FAIL ") + name, "" if ok else detail, flush=True)

    srv = Server("qa_video" if video else "qa").start()
    try:
        srv.warmup(FLEET)
        api = lambda path: http_json(srv.url + path)          # noqa: E731
        gates_api = api(f"/api/v6/gates?dataset={DATASET}")
        flights = api(f"/api/v6/flights?dataset={DATASET}")
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)
            opts = dict(viewport=dict(width=1600, height=900))
            if video:
                opts.update(record_video_dir=str(out / "video_parts"), record_video_size=dict(width=1600, height=900))
            ctx = browser.new_context(**opts)
            page = ctx.new_page()
            began = time.perf_counter()          # the recorded video starts with the page: caption times are relative to it
            page.on("console", lambda m: console.append(dict(type=m.type, text=m.text[:300])) if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: console.append(dict(type="pageerror", text=str(e)[:300])))
            state = lambda: page.evaluate("({fleet:window.__energycastV6.fleet, detail:window.__energycastV6.detail, msg:window.__energycastV6.msg})")  # noqa: E731

            def chapter(text):
                chapters.append(dict(at_s=time.perf_counter() - began, text=text))

            def go(view):
                page.evaluate(f"location.hash='#{view}'")
                page.wait_for_function(f"()=>location.hash==='#{view}'", timeout=10000)
                page.wait_for_timeout(1200)

            def wait_origin(o):
                page.wait_for_function("(o)=>window.__energycastV6 && window.__energycastV6.msg && window.__energycastV6.msg.origin_s===o && "
                                       "window.__energycastV6.detail && window.__energycastV6.detail.origin_s===o && !window.__energycastV6Bench.state().pending",
                                       arg=o, timeout=120000, polling=200)

            def text():
                return page.locator("main").inner_text()

            def play(seconds):
                page.get_by_role("button", name="Play", exact=True).click()
                page.wait_for_timeout(int(seconds * 1000))
                page.get_by_role("button", name="Pause", exact=True).click()
                page.wait_for_function("()=>!window.__energycastV6Bench.state().pending", timeout=60000, polling=200)
                page.wait_for_timeout(800)

            def shot(i, hold_ms=5000):
                view, name, caption = SHOTS[i - 1]
                chapter(caption)
                page.wait_for_timeout(500)
                path = out / f"screenshot_{i:02d}_{name}.png"
                page.screenshot(path=str(path), full_page=not video)
                s = state()
                last = page.evaluate("window.__energycastV6.last || null")
                steps.append(dict(step=i, name=name, route=view, screenshot=path.name, sha256=sha256(path), origin_s=s["msg"]["origin_s"],
                                  fleet_size=s["msg"]["size"], server_processing_ms=s["msg"]["processing_ms"],
                                  last_freshness_ms=(last["paint"] - last["scheduled"]) if last and last.get("paint") and last.get("k", -1) >= 0 else None))
                if video:
                    page.wait_for_timeout(hold_ms)

            # ---------------------------------------------------------------- command center, 20 UAVs
            page.goto(f"{srv.url}/#v6command", wait_until="domcontentloaded")
            page.wait_for_function("()=>window.__energycastV6Bench && window.__energycastV6Bench.state().connected && window.__energycastV6 && "
                                   "window.__energycastV6.fleet && window.__energycastV6.detail", timeout=180000, polling=500)
            chapter("UAV-EnergyCast V6 local Smart City application: recorded-flight replay, simulated city and battery budget, advisory only.")
            page.get_by_label("V6 fleet size", exact=True).select_option(str(FLEET))
            page.wait_for_function(f"()=>window.__energycastV6.fleet.agents.length==={FLEET}", timeout=120000, polling=200)
            page.get_by_label("V6 budget", exact=True).select_option(str(BUDGET))
            page.wait_for_function(f"()=>window.__energycastV6.detail && window.__energycastV6.detail.simulated_budget && "
                                   f"window.__energycastV6.detail.simulated_budget.initial_wh==={BUDGET}", timeout=120000, polling=200)
            page.get_by_label("V6 origin", exact=True).fill(str(ORIGIN))
            wait_origin(ORIGIN)
            chapter("Twenty virtual UAVs replay twenty held-out AMOVFLY test recordings at 1 Hz; every update uses inputs up to the origin only.")
            play(20 if video else 8)
            s = state()
            o = s["msg"]["origin_s"]
            fl, f = s["fleet"], s["detail"]
            check("fleet size 20 shown (cards and table rows)", len(fl["agents"]) == FLEET and
                  len(page.evaluate(DOM_TABLE, "Fleet energy states") or []) == FLEET, len(fl["agents"]))
            check("fleet and detail share the update origin", fl["origin_s"] == f["origin_s"] == o, (fl["origin_s"], f["origin_s"], o))
            shot(1)

            # ---------------------------------------------------------------- values: page equals service
            ref = api(f"/api/v6/forecast?dataset={DATASET}&flight={f['flight_id']}&origin={o}&budget={BUDGET}&reserve=0.1")
            for m in ref["methods"]:
                a, b = f["methods"].get(m), ref["methods"][m]
                check(f"page equals service: {m} energy/distance at 1-60 s",
                      a is not None and a["energy_wh_at"] == b["energy_wh_at"] and a["distance_m_at"] == b["distance_m_at"], (a or {}).get("energy_wh_at"))
            fref = api(f"/api/v6/fleet?dataset={DATASET}&origin={o}&size={FLEET}&budget={BUDGET}&reserve=0.1")
            same = all(x.get(k) == y.get(k) for x, y in zip(fl["agents"], fref["agents"])
                       for k in ("agent_id", "status", "predicted_avg_power_w", "predicted_avg_speed_mps", "remaining_wh", "energy_state", "proxy_regime"))
            check("page fleet equals service fleet (20 agents: forecasts, remaining energy, energy state, proxy regime)", same)
            rows = page.evaluate(DOM_TABLE, "Fleet energy states") or []
            dom_ok = all(r[0].startswith(a["agent_id"]) and (a["status"] != "ok" or (close(r[6], a["remaining_wh"], 2) and r[7] == a["energy_state"]))
                         for r, a in zip(rows, fl["agents"]))
            check("fleet table shows the service's remaining energy and energy state", dom_ok and len(rows) == FLEET, rows[:1])

            # ---------------------------------------------------------------- causality
            rec_t = f["recorded"]["time_s"]
            check("displayed recorded history ends at the origin (no future values)", max(rec_t) == o and min(rec_t) >= o - 119, (min(rec_t), max(rec_t)))
            later = api(f"/api/v6/forecast?dataset={DATASET}&flight={f['flight_id']}&origin={o + 30}&budget={BUDGET}&reserve=0.1")
            lt = dict(zip(later["recorded"]["time_s"], later["recorded"]["power_w"]))
            check("displayed recorded power equals the recording at the same seconds",
                  all(lt.get(t) == pw for t, pw in zip(rec_t, f["recorded"]["power_w"]) if t in lt), "")
            check("matured errors only from forecasts whose outcome time <= origin",
                  all(r["issued_at_s"] + r["horizon_s"] <= o for r in f["matured"]), f["matured"][:1])
            tl = f["regime"]["timeline"]
            check("proxy-regime timeline ends at the origin", tl["end_s"] == o and tl["start_s"] >= o - 119, (tl["start_s"], tl["end_s"]))
            check("forecast issued at the origin", f["issued_at_s"] == o, f["issued_at_s"])

            # ---------------------------------------------------------------- gates and labels
            g_files = gates_from_files()
            check("V6 gate decisions equal the result files (read independently)", all(gates_api["gates6"].get(k) == v for k, v in g_files.items()),
                  {k: (gates_api["gates6"].get(k), v) for k, v in g_files.items()})
            strip = page.locator("[aria-label='Gate decisions']:visible").first.inner_text()
            check("gate strip shows every V6 gate decision", all(f"{k}: {gates_api['gates6'].get(k) or 'NOT_EVALUATED'}" in strip for k in g_files), strip[:300])
            g5 = gates_api["gates"]
            promoted = gates_api["v6"]["promoted_in_direction"]
            if g_files["V6-F"] == "PASS" and g_files["V6-I"] == "PASS" and promoted:
                expect = gates_api["v6"]["range_method_display"]
            elif g5.get("E") == "PASS" and g5.get("H") == "PASS":
                expect = next(m["name"] for m in gates_api["method_info"] if m["name"].startswith("V5 method"))
            else:
                expect = "V4 constant speed"
            check(f"gate-derived default method ({expect}) is the application default", gates_api["default_method"] == expect and
                  fl["method"] == expect and fl["method_status"] == "default", (gates_api["default_method"], fl["method"]))
            check("default shown in the gate strip", f"Default: {expect}" in strip, strip[-120:])
            info = {m["name"]: m["status"] for m in gates_api["method_info"]}
            check("exactly one method has status default", sum(v == "default" for v in info.values()) == 1, info)
            check("V6 methods are not the default while V6-F/V6-I do not pass",
                  g_files["V6-F"] == "PASS" and g_files["V6-I"] == "PASS" or all(info[m] != "default" for m in info if m.startswith("V6")), info)
            check("each forecast method carries its gate status and provenance", all(f["methods"][m].get("method_status") == info[m] and
                                                                                      f["methods"][m].get("provenance") for m in f["methods"]), "")

            # ---------------------------------------------------------------- views
            best = re.compile(r"\bbest\b", re.I)
            for i, (view, name, caption) in enumerate(SHOTS, start=1):
                if view == "v6command":
                    continue
                go(view)
                t = text()
                hit = best.search(t.replace("no method is ranked or labelled best", ""))      # the disclaimer itself is not a label
                check(f"{view}: no method is labelled best", not hit, t[max(0, hit.start() - 80):hit.end() + 20] if hit else "")
                check(f"{view}: provenance chips and legend present", page.locator("main .prov").count() >= 10 and
                      page.locator("[aria-label='Provenance legend']:visible").count() >= 1, page.locator("main .prov").count())
                if view == "v6power":
                    rows = page.evaluate(DOM_TABLE, "Forecast cumulative energy") or []
                    ok = len(rows) == len(f["method_order"]) and all(
                        r[0] == m and r[1].startswith(info[m]) and all(close(r[3 + j], f["methods"][m]["energy_wh_at"][j], 4) for j in range(5))
                        for r, m in zip(rows, f["method_order"]))
                    check("power view: energy table equals the service's forecasts and statuses (every method, 1-60 s)", ok, rows[:2])
                    check("power chart rendered", page.locator("svg[aria-label='Recorded power and forecast trajectories'] path").count() >= 3)
                if view == "v6motion":
                    rows = page.evaluate(DOM_TABLE, "Path length at 1, 5, 10, 30, 60 s") or []
                    ok = len(rows) == len(f["method_order"]) and all(all(close(r[3 + j], f["methods"][m]["distance_m_at"][j], 1) for j in range(5))
                                                                     for r, m in zip(rows, f["method_order"]))
                    check("motion view: path-length table equals the service's forecasts", ok, rows[:2])
                if view == "v6regime":
                    check("regime view labelled as proxy regime, not an autopilot flight mode",
                          "PROXY FLIGHT REGIME" in t and "NOT AN AUTOPILOT FLIGHT MODE" in t, t[:200])
                    check("regime view shows the service's proxy regime", f["regime"]["label"].replace("_", " ") in t, f["regime"]["label"])
                if view == "v6compare":
                    rows = page.evaluate(DOM_TABLE, "Forecasting methods") or []
                    check("comparison view lists every method with its gate status", len(rows) == len(info) and
                          all(r[0] == m and r[2].startswith(info[m]) for r, m in zip(rows, f["method_order"])), rows[:2])
                    check("comparison view states no ranking", "no method is ranked or labelled best" in t, "")
                if view == "v6range":
                    check("one range card per method", page.locator(".v5-range-card:visible").count() == len(f["methods"]),
                          page.locator(".v5-range-card:visible").count())
                    check("extrapolation labelled not validated beyond 60 s", "NOT VALIDATED BEYOND 60 S" in t.upper(), "")
                    if g_files["V6-G"] != "PASS":
                        check("no range interval shown as validated (V6-G not PASS)", "none shown as validated" in t and "validated (V6-G PASS)" not in t, "")
                    check("simulated budget labelled simulated", "SIMULATED" in t, "")
                if view == "v6reliability":
                    check("reliability flags labelled uncalibrated", "Uncalibrated" in t or "UNCAL" in t, "")
                    iv = f["uncertainty"]["exp19_interval"]
                    rows = page.evaluate(DOM_TABLE, "V4 EXP19 90% fixed-horizon energy interval") or []
                    check("EXP19 interval table equals the service", iv is not None and len(rows) == len(iv["horizons_s"]) and
                          all(close(r[1], iv["lower_wh"][j], 4) and close(r[3], iv["upper_wh"][j], 4) for j, r in enumerate(rows)), rows[:1])
                if view == "v6missions":
                    page.get_by_label("Mission x", exact=True).fill("700")
                    page.get_by_label("Mission y", exact=True).fill("650")
                    page.get_by_label("Mission deadline", exact=True).fill("300")
                    page.get_by_role("button", name="Evaluate mission").click()
                    page.wait_for_function("()=>window.__energycastV6.fleet && window.__energycastV6.fleet.user_mission", timeout=60000, polling=200)
                    page.wait_for_timeout(800)
                    um = state()["fleet"]["user_mission"]
                    rows = page.evaluate(DOM_TABLE, "Candidate evaluation") or []
                    ranked = um["allocation"]["ranked"]
                    check("user mission: every feasible candidate ranked, each FEASIBLE (infeasible UAVs are not ranked)",
                          len(rows) == len(ranked) > 0 and all(x["status"] == "FEASIBLE" for x in ranked) and
                          f"{len(ranked)} of {state()['fleet']['summary']['active']} UAVs feasible" in text(), (len(rows), len(ranked)))
                    check("allocation table equals the service ranking", all(r[1] == x["agent_id"] for r, x in zip(rows, um["allocation"]["ranked"])), rows[:2])
                    check("mission labelled advisory/simulated", "advisory only" in text().lower(), "")
                if view == "v6rth":
                    rows = page.evaluate(DOM_TABLE, "Return-to-Home margins") or []
                    fl2 = state()["fleet"]
                    check("Return-to-Home table equals the service margins (20 UAVs)", len(rows) == FLEET and all(
                        a["status"] != "ok" or close(r[5], a["return_to_home"]["margin_wh"], 3) for r, a in zip(rows, fl2["agents"])), rows[:1])
                if view == "v6charging":
                    rows = page.evaluate(DOM_TABLE, "Charging recommendations") or []
                    check("charging table lists 20 UAVs", len(rows) == FLEET, len(rows))
                    check("event export and frame export offered", page.get_by_role("button", name="Export events (CSV)").is_visible() and
                          page.get_by_role("link", name="Export forecast frame (CSV)").is_visible(), "")
                if view == "v6perf":
                    play(20 if video else 15)
                    perf = api("/api/v6/performance")
                    check("performance view shows live session freshness", "scheduled ticks this session" in text(), "")
                    if perf["files"].get("gate_JK"):
                        check("performance view shows the measured V6-J / V6-K decisions",
                              f"V6-J: {perf['files']['gate_JK']['V6_J']}" in text() and f"V6-K: {perf['files']['gate_JK']['V6_K']}" in text(), "")
                    check("pipeline latency not presented as browser latency", "never presented as browser latency" in text(), "")
                shot(i)

            # ---------------------------------------------------------------- timeline seeking (backwards and forwards)
            go("v6power")
            o2 = o - 40
            page.get_by_label("V6 origin", exact=True).fill(str(o2))
            wait_origin(o2)
            s2 = state()
            ref2 = api(f"/api/v6/forecast?dataset={DATASET}&flight={f['flight_id']}&origin={o2}&budget={BUDGET}&reserve=0.1")
            check("timeline seek back: page equals service at the earlier origin; history, matured errors and fleet end there",
                  all(s2["detail"]["methods"][m]["energy_wh_at"] == ref2["methods"][m]["energy_wh_at"] and
                      s2["detail"]["methods"][m]["distance_m_at"] == ref2["methods"][m]["distance_m_at"] for m in ref2["methods"]) and
                  max(s2["detail"]["recorded"]["time_s"]) == o2 and s2["fleet"]["origin_s"] == o2 and
                  all(r["issued_at_s"] + r["horizon_s"] <= o2 for r in s2["detail"]["matured"]), o2)
            page.get_by_label("V6 origin", exact=True).fill(str(o))
            wait_origin(o)
            s3 = state()["detail"]
            check("seek forward again restores identical forecasts (stored forecasts are immutable)",
                  all(s3["methods"][m]["energy_wh_at"] == f["methods"][m]["energy_wh_at"] and
                      s3["methods"][m]["power_w"] == f["methods"][m]["power_w"] for m in f["methods"]), o)

            # ---------------------------------------------------------------- planning-method switch and export
            go("v6missions")
            exp_method = next(m for m in info if m.startswith("V6 candidate"))
            page.get_by_label("V6 planning method", exact=True).select_option(exp_method)
            page.wait_for_function("(m)=>window.__energycastV6.fleet && window.__energycastV6.fleet.method===m", arg=exp_method, timeout=60000, polling=200)
            page.wait_for_timeout(600)
            check("an experimental planning method is labelled experimental with a banner", "experimental planning method" in text().lower() and
                  state()["fleet"]["method_status"] == "experimental", state()["fleet"]["method_status"])
            page.get_by_label("V6 planning method", exact=True).select_option(expect)
            page.wait_for_function("(m)=>window.__energycastV6.fleet && window.__energycastV6.fleet.method===m", arg=expect, timeout=60000, polling=200)
            s = state()
            with __import__("urllib.request").request.urlopen(f"{srv.url}/api/v6/export?dataset={DATASET}&flight={s['detail']['flight_id']}"
                                                              f"&origin={s['detail']['origin_s']}&budget={BUDGET}&reserve=0.1", timeout=120) as r:
                exp_rows = list(csv.DictReader(io.StringIO(r.read().decode())))
            check("CSV export carries method status, provenance and proxy regime for every method and horizon",
                  len(exp_rows) == 5 * len(s["detail"]["methods"]) and all(x["method_status"] and x["provenance"] and x["proxy_regime"] for x in exp_rows),
                  len(exp_rows))
            errors = [c for c in console if c["type"] in ("error", "pageerror")]
            check("no console or page errors", not errors, errors[:3])
            chapter("All values come from the local service; simulated quantities and proxy regimes are labelled; no method is ranked best.")
            duration = time.perf_counter() - began
            vid = page.video
            ctx.close()
            if video and vid:
                vid.save_as(str(out / "UAV_EnergyCast_V6_demo.webm"))
            browser.close()
    finally:
        srv.stop()
    if video:
        def stamp(t):
            ms = int(t * 1000)
            return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
        cap = [f"{i + 1}\n{stamp(c['at_s'])} --> {stamp(chapters[i + 1]['at_s'] - .1 if i + 1 < len(chapters) else duration)}\n{c['text']}\n"
               for i, c in enumerate(chapters)]
        (out / "captions.en.srt").write_text("\n".join(cap), encoding="utf-8")
    import pandas as pd
    pd.DataFrame(checks).to_csv(out / "qa_checks.csv", index=False)
    pd.DataFrame(steps).to_csv(out / "qa_steps.csv", index=False)
    write_json(out / "qa_summary.json", dict(created_utc=utc_now(), url=srv.url, fleet_size=FLEET, start_origin=ORIGIN, simulated_budget_wh=BUDGET, flights=[x["flight_id"] for x in flights[:FLEET]],
                                             checks=len(checks), passed=sum(c["passed"] for c in checks), failed=[c["check"] for c in checks if not c["passed"]],
                                             console=console, screenshots=[s["screenshot"] for s in steps], video=bool(video), recording_run=bool(video),
                                             duration_s=round(duration, 1), server_startup_s=srv.startup_s, published=False,
                                             frontend_bundle=sorted(x.name for x in (PROJECT / "web/v6/frontend/dist/assets").glob("*"))))


if __name__ == "__main__":
    vid = "--video" in sys.argv
    log = RunLog("EXP67-app-qa" + ("-video" if vid else ""), Path(__file__))
    try:
        main(vid)
        log.close("completed", "results/EXP67_runtime_application/application_qa/")
    except BaseException as error:
        log.close("error", note=repr(error)[:400])
        raise
