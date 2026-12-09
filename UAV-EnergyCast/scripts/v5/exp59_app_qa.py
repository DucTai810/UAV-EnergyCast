"""EXP59 application QA: drives the running local V5 application in a real browser, captures actual
screenshots (never mockups), checks that displayed values equal the service's model outputs, checks
causality of the displayed recorded history, collects console errors and browser timings, and
optionally records a local demonstration video. Nothing is uploaded.

    python exp59_app_qa.py [--video]

Starts the V5 backend (uvicorn, 127.0.0.1:8002) if it is not already running.
Output: results/EXP59_cpu_application/application_qa/
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import _v5path  # noqa: F401
from playwright.sync_api import sync_playwright

from energycast_v5.common import PROJECT, RESULTS, sha256, utc_now, write_json

OUT = RESULTS / "EXP59_cpu_application/application_qa"
URL = "http://127.0.0.1:8002"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PY = PROJECT / ".venv-final-clean/Scripts/python.exe"


def alive():
    try:
        with urllib.request.urlopen(URL + "/api/v5/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def api(path):
    with urllib.request.urlopen(URL + path, timeout=120) as r:
        return json.loads(r.read())


def main(video=False):
    OUT.mkdir(parents=True, exist_ok=True)
    server = None
    if not alive():
        log = (OUT / "server.log").open("w", encoding="utf-8")
        server = subprocess.Popen([str(PY), "-m", "uvicorn", "web.v5.backend.app:app", "--host", "127.0.0.1", "--port", "8002"],
                                  cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while not alive():
            if time.time() - t0 > 600 or server.poll() is not None:
                raise RuntimeError("V5 backend did not start; see server.log")
            time.sleep(2)
    checks, steps, console, chapters = [], [], [], []
    began = time.perf_counter()

    def check(name, ok, detail=""):
        checks.append(dict(check=name, passed=bool(ok), detail=str(detail)[:400]))
        print(("PASS " if ok else "FAIL ") + name, detail if not ok else "", flush=True)

    try:
        flights = api("/api/v5/flights?dataset=AMOVFLY")
        flight = flights[0]["flight_id"]
        origin = 150
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)
            opts = dict(viewport=dict(width=1600, height=900))     # 16:9, a JINT video aspect ratio (16:9 or 4:3)
            if video:
                opts.update(record_video_dir=str(OUT / "video_parts"), record_video_size=dict(width=1600, height=900))
            ctx = browser.new_context(**opts)
            page = ctx.new_page()
            page.on("console", lambda m: console.append(dict(type=m.type, text=m.text[:300])) if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: console.append(dict(type="pageerror", text=str(e)[:300])))

            def chapter(text):
                chapters.append(dict(at_s=time.perf_counter() - began, text=text))

            def frame():
                return page.evaluate("window.__energycastV5")

            def wait_origin(o):
                page.wait_for_function("(o)=>window.__energycastV5 && window.__energycastV5.msg.fleet.origin_s===o", arg=o, timeout=120000)

            def shot(n, name, text, hold_ms=6000):
                chapter(text)
                page.wait_for_timeout(600)
                path = OUT / f"screenshot_{n:02d}_{name}.png"
                page.screenshot(path=str(path), full_page=False)
                f = frame()
                steps.append(dict(step=n, name=name, route=page.url.split("#")[-1], screenshot=path.name, sha256=sha256(path),
                                  processing_ms=f["msg"]["processing_ms"] if f else None, browser_ms=f["browser_ms"] if f else None))
                if video:
                    page.wait_for_timeout(hold_ms)

            def nav(view):
                page.goto(f"{URL}/#{view}", wait_until="domcontentloaded")
                page.wait_for_function("window.__energycastV5!==undefined", timeout=120000)

            def set_origin(o):
                page.get_by_label("V5 origin", exact=True).fill(str(o))
                wait_origin(o)

            page.goto(f"{URL}/#v5power", wait_until="domcontentloaded")
            page.wait_for_function("window.__energycastV5!==undefined", timeout=180000)
            page.get_by_label("V5 recording", exact=True).select_option(flight)
            set_origin(origin)

            # --- value fidelity: the page shows the service's model outputs for the same request
            f = frame()["msg"]
            ref = api(f"/api/v5/forecast?dataset=AMOVFLY&flight={flight}&origin={origin}&budget=10&reserve=0.1")
            for m in ref["methods"]:
                a, b = f["forecast"]["methods"][m], ref["methods"][m]
                check(f"page equals service: {m} energy/distance at 1-60 s",
                      a["energy_wh_at"] == b["energy_wh_at"] and a["distance_m_at"] == b["distance_m_at"], (a["energy_wh_at"], b["energy_wh_at"]))
            rec = f["forecast"]["recorded"]["time_s"]
            check("displayed recorded history ends at the origin (no future values)", max(rec) == origin, max(rec))
            check("matured errors only from forecasts issued before the origin",
                  all(r["issued_at_s"] + r["horizon_s"] <= origin for r in f["forecast"]["matured"]), f["forecast"]["matured"][:1])
            check("gate banner rendered", page.locator(".v5-gates .tag").count() >= 9)
            shot(1, "power_forecasting", "V5 power panel: recorded power, four forecast trajectories, energy at 1-60 s and matured errors.")
            nav("v5motion"); wait_origin(origin)
            check("motion chart rendered", page.locator(".v5-chart svg path").count() >= 5)
            shot(2, "motion_forecasting", "Motion panel: recorded ground speed, constant-speed and moving-average baselines, neural speed forecasts.")
            page.locator(".v5-chart svg").first.hover(position=dict(x=700, y=120))
            shot(3, "joint_power_speed_hover", "Joint CEM-Net power and speed heads; hover shows each method at one second.")
            nav("v5range"); wait_origin(origin)
            n_methods = len(ref["methods"])
            check(f"one range card per service method ({n_methods})", page.locator(".v5-range-card").count() == n_methods,
                  page.locator(".v5-range-card").count())
            text = page.locator(".v5-range-grid").inner_text().lower()
            check("extrapolation labelled as not validated", "not validated beyond 60 s" in text)
            shot(4, "v4_vs_v5_range", "V4 constant-speed range versus statistical, independent and joint energy-motion estimates.")
            page.locator(".v5-range-grid").scroll_into_view_if_needed()
            shot(5, "range_uncertainty_status", "Range states: crossing within 60 s, horizon-censored, extrapolation, abstention and Gate F status.")
            nav("v5fleet"); wait_origin(origin)
            page.get_by_label("V5 fleet size", exact=True).select_option("10")
            page.wait_for_function("window.__energycastV5.msg.fleet.agents.length===10", timeout=120000)
            check("schematic labelled", "SCHEMATIC" in page.locator(".v5-schematic").inner_text())
            shot(6, "mission_allocation", "Advisory task allocation and reassignment over a schematic synthetic city.")
            # the page's last <table> can be a hidden one from another view; target the RTH/charging panel itself
            rth = page.locator("section.panel", has=page.locator("h2", has_text="Fleet monitoring, Return-to-Home and charging")).locator("table")
            check("Return-to-Home table rendered", rth.count() == 1 and rth.first.is_visible(), rth.count())
            rth.first.scroll_into_view_if_needed()
            shot(7, "return_to_home", "Return-to-Home margins and charging recommendations per virtual UAV.")
            page.get_by_label("V5 fleet size", exact=True).select_option("20")
            page.wait_for_function("window.__energycastV5.msg.fleet.agents.length===20", timeout=120000)
            page.evaluate("window.scrollTo(0,0)")
            t0 = time.perf_counter()
            page.get_by_role("button", name="Play").click()
            page.wait_for_function(f"window.__energycastV5.msg.fleet.origin_s>={origin + 5}", timeout=120000)
            elapsed = time.perf_counter() - t0
            page.get_by_role("button", name="Pause").click()
            fr = frame()
            check("20-UAV replay advances 5 ticks", True, f"{elapsed:.1f} s for 5 ticks")
            steps.append(dict(step=8, name="replay_20_uav_5_ticks", route="v5fleet", seconds_for_5_ticks=elapsed,
                              last_processing_ms=fr["msg"]["processing_ms"], last_browser_ms=fr["browser_ms"]))
            shot(8, "multi_uav_monitoring", "Twenty virtual UAVs replay held-out recordings; per-frame processing time is measured.")
            nav("v5gates")
            page.wait_for_timeout(1500)
            shot(9, "cpu_and_gates", "Gate decisions and the measured CPU benchmark (or NOT MEASURED if absent).")
            nav("allocation")
            page.wait_for_timeout(2500)
            shot(10, "v4_allocation_preserved", "V4 task allocation and charging views are preserved unchanged.")
            check("no page errors", not [c for c in console if c["type"] == "pageerror"], console[:3])
            duration = time.perf_counter() - began
            vid = page.video
            ctx.close()
            if video and vid:
                vid.save_as(str(OUT / "UAV_EnergyCast_V5_demo.webm"))
            browser.close()
        if video:
            def stamp(t):
                ms = int(t * 1000)
                return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
            cap = [f"{i + 1}\n{stamp(c['at_s'])} --> {stamp(chapters[i + 1]['at_s'] - .1 if i + 1 < len(chapters) else duration)}\n{c['text']}\n"
                   for i, c in enumerate(chapters)]
            (OUT / "captions.en.srt").write_text("\n".join(cap), encoding="utf-8")
        import pandas as pd
        pd.DataFrame(checks).to_csv(OUT / "qa_checks.csv", index=False)
        pd.DataFrame(steps).to_csv(OUT / "qa_steps.csv", index=False)
        write_json(OUT / "qa_summary.json", dict(created_utc=utc_now(), url=URL, flight=flight, origin=origin, checks=len(checks),
                                                  failed=[c["check"] for c in checks if not c["passed"]], console=console,
                                                  video=bool(video), published=False, frontend_bundle=sorted(p.name for p in (PROJECT / "web/v5/frontend/dist/assets").glob("*"))))
    finally:
        if server is not None:
            server.terminate()


if __name__ == "__main__":
    main("--video" in sys.argv)
