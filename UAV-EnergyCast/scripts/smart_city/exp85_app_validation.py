"""EXP85: validation of the Smart City application in a real browser (acceptance criteria T05-T09 of configs/smart_city/acceptance_criteria.json).

    exp85_app_validation.py            backend unit tests, then the browser QA, then the direct model re-run

Backend tests: python -m unittest discover tests/smart_city (run as a subprocess; the counts are recorded).
Browser QA: a fresh uvicorn process of the committed application (production frontend build) on 127.0.0.1:8032 and headless
Google Chrome via Playwright. Every page is opened at the desktop (1920x1080) and the mobile (390x844) viewport with reduced
motion on a fresh paused session of the QA scenario, and checked for console and page errors, failed API calls, horizontally
clipped text, page-level horizontal overflow and missing charts. On the desktop viewport the QA also checks that keyboard focus
reaches every navigation item, that the number keys switch pages, that reduced motion removes transitions, and it compares the
values displayed with the JSON the page received from the service (fleet counters, forecast table, local energy-budget table,
mission candidates, charging stations). Mission scenarios include a rejection.
Direct model re-run (T05): for sampled UAVs and forecast origins displayed by the Forecasting page, every frozen model of the
direction is re-run in this process on the recorded 30-s window ending at the origin (not through the application), and its
forecasts at 1, 5, 10, 30 and 60 s are compared with the values the page displayed, at the displayed rounding.
Output: results/EXP85_smart_city_application_validation/ (qa_checks.csv, pages.csv, console.csv, direct_rerun.csv, summary.json).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import _scpath  # noqa: F401
import httpx
import numpy as np
import pandas as pd
import psutil
from playwright.sync_api import sync_playwright

from energycast_smartcity.common import PROJECT, RunLog, environment, git_state, rel, result_dir, sha256, utc_now, write_json

CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT = 8032
BASE = f"http://127.0.0.1:{PORT}"
OUT = result_dir("EXP85")
PY = [sys.executable, "-E", "-s", "-X", "utf8"]
PAGES = ["fleet", "forecast", "energy", "mission", "charging", "analytics", "performance", "methodology"]
NAV_LABELS = ["Fleet Command Center", "AI Forecasting Lab", "Energy & Range Intelligence", "Mission Intelligence", "Charging & Return-to-Home",
              "Research Analytics", "System Performance", "Methodology & Provenance"]
CHARTS = {"forecast": ".chart-grid svg", "energy": ".energy-charts svg", "analytics": "svg", "performance": "svg", "fleet": ".map-panel svg",
          "mission": ".mission-map svg", "charging": "svg"}
VIEWPORTS = {"desktop": dict(viewport={"width": 1920, "height": 1080}, device_scale_factor=1),
             "mobile": dict(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)}
QA_SCEN = [dict(stratum="AMOVFLY_within", n=20, seed=None, beta=None, t=300), dict(stratum="M100D_within", n=10, seed=None, beta=None, t=240)]

CHECKS: list[dict] = []


def check(name, ok, page="", viewport="", detail="", criterion=""):
    CHECKS.append(dict(check=name, criterion=criterion, page=page, viewport=viewport, passed=bool(ok), detail=str(detail)[:600]))
    if not ok:
        print(f"  FAIL {criterion} {name} [{page}/{viewport}] {str(detail)[:200]}", flush=True)


class Server:
    def __init__(self):
        if any(c.laddr and c.laddr.port == PORT and c.status == "LISTEN" for c in psutil.net_connections("tcp")):
            raise RuntimeError(f"port {PORT} already in use")
        self.err = open(OUT / "logs" / "qa_server.log", "w", encoding="utf-8")
        self.p = subprocess.Popen(PY + ["-m", "uvicorn", "web.smart_city.backend.app:app", "--host", "127.0.0.1", "--port", str(PORT),
                                        "--log-level", "warning"], cwd=PROJECT, stdout=self.err, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            try:
                if httpx.get(BASE + "/api/sc/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if self.p.poll() is not None or time.time() - t0 > 180:
                raise RuntimeError("server did not start")
            time.sleep(0.5)
        self.health = httpx.get(BASE + "/api/sc/health").json()
        self.scen = httpx.get(BASE + "/api/sc/scenarios").json()

    def stop(self):
        proc = psutil.Process(self.p.pid)
        tree = [proc] + proc.children(recursive=True)
        for q in reversed(tree):
            try:
                q.terminate()
            except psutil.Error:
                pass
        psutil.wait_procs(tree, timeout=20)
        self.err.close()


# ------------------------------------------------------------------ backend tests
def backend_tests():
    p = subprocess.run(PY + ["-m", "unittest", "discover", "-s", "tests/smart_city", "-t", ".", "-v"], cwd=PROJECT, capture_output=True, text=True)
    (OUT / "logs" / "unittest_smart_city.txt").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    err = p.stderr
    ran = re.search(r"Ran (\d+) tests?", err)
    m = dict(ran=int(ran.group(1)) if ran else 0, skipped=len(re.findall(r"\.\.\. skipped", err)),
             failed=len(re.findall(r"\.\.\. (?:FAIL|ERROR)", err)))
    tail = (err.strip().splitlines() or [""])[-1]
    check("backend unit tests pass", p.returncode == 0 and m["ran"] > 0 and m["failed"] == 0 and m["skipped"] < m["ran"], detail=f"{m}; {tail}",
          criterion="T09")
    return dict(returncode=p.returncode, summary=tail, counts=m)


# ------------------------------------------------------------------ browser helpers
CLIPPED = """() => {
  const out = []; const W = window.innerWidth;
  for (const el of document.querySelectorAll('body *')) {
    if (!el.childNodes.length || el.closest('svg') || el.closest('.table-scroll')) continue;
    const own = [...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim()); if (!own) continue;
    const cs = getComputedStyle(el); if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const r = el.getBoundingClientRect(); if (!r.width || !r.height) continue;
    const ox = cs.overflowX; const clipped = (ox === 'hidden' || ox === 'clip') && el.scrollWidth > el.clientWidth + 1;
    const outside = r.right > W + 1 && !el.closest('.table-scroll');
    if (clipped || outside) out.push({tag: el.tagName, cls: el.className?.toString?.().slice(0, 40), text: el.textContent.trim().slice(0, 50),
                                      why: clipped ? 'clipped' : 'beyond viewport', right: Math.round(r.right)});
  }
  return {items: out.slice(0, 20), n: out.length, doc_overflow: document.documentElement.scrollWidth - window.innerWidth};
}"""

CHART_OK = """(sel) => {
  const svgs = [...document.querySelectorAll(sel)].filter(s => s.getBoundingClientRect().width > 40);
  const drawn = svgs.filter(s => [...s.querySelectorAll('path,polyline,circle,rect,line')].some(p => (p.getAttribute('d') || '').length > 8 ||
                                  p.tagName !== 'path'));
  return {svgs: svgs.length, drawn: drawn.length};
}"""

TABLE = """(sel) => {const t = document.querySelector(sel); if (!t) return null;
  return [...t.querySelectorAll('tbody tr')].map(tr => [...tr.children].map(td => td.innerText.trim()));}"""

TILES = """() => Object.fromEntries([...document.querySelectorAll('.tile')].map(t => [t.querySelector('.tile-label')?.innerText.trim(),
            t.querySelector('.tile-value')?.innerText.trim()]))"""

MOTION = """() => {const els = [...document.querySelectorAll('.pill, .appear, .ebar-fill, .uav')].slice(0, 200);
  let maxT = 0, maxA = 0;
  for (const e of els) {const cs = getComputedStyle(e);
    const t = Math.max(...cs.transitionDuration.split(',').map(s => parseFloat(s) * (s.includes('ms') ? 1 : 1000)));
    const a = Math.max(...cs.animationDuration.split(',').map(s => parseFloat(s) * (s.includes('ms') ? 1 : 1000)));
    maxT = Math.max(maxT, t || 0); maxA = Math.max(maxA, a || 0);}
  return {elements: els.length, max_transition_ms: maxT, max_animation_ms: maxA};}"""


def num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", (s or "").replace(",", "").replace("−", "-"))
    return float(m.group(0)) if m else None


def same(shown, value, digits):
    """The displayed text equals the value at the displayed rounding (half a unit of the last digit, plus float noise)."""
    if value is None:
        return (shown or "").strip().startswith("—")
    x = num(shown)
    return x is not None and abs(x - value) <= 0.5 * 10 ** -digits + 1e-9


class Tab:
    """One browser tab on a fresh session; records console messages, page errors, failed API calls and the API JSON received."""

    def __init__(self, browser, vp, page_id, params):
        self.ctx = browser.new_context(reduced_motion="reduce", color_scheme="dark", **VIEWPORTS[vp])
        self.page = self.ctx.new_page()
        self.console, self.failed, self.json = [], [], {}
        self.page.on("console", lambda m: self.console.append((m.type, m.text[:300])) if m.type in ("error", "warning") else None)
        self.page.on("pageerror", lambda e: self.console.append(("pageerror", str(e)[:300])))
        self.page.on("requestfailed", lambda r: self.failed.append(f"{r.method} {r.url} {r.failure}") if "/api/" in r.url else None)
        self.page.on("response", self._resp)
        self.url = f"{BASE}/#/{page_id}?" + "&".join(f"{k}={v}" for k, v in params.items())
        self.page.goto(self.url)
        self.page.wait_for_selector(".topbar h1", timeout=120_000)
        self.page.wait_for_function("() => !document.querySelector('.loading')", timeout=120_000)

    def _resp(self, r):
        if "/api/" not in r.url:
            return
        if r.status >= 400:
            self.failed.append(f"{r.request.method} {r.url} -> {r.status}")
            return
        try:
            path = r.url.split(BASE, 1)[1].split("?")[0]
            key = re.sub(r"/session/S\d+", "/session/{sid}", path)
            self.json[key] = (r.url, r.json())
        except Exception:  # noqa: BLE001  (non-JSON bodies such as CSV exports)
            pass

    def close(self):
        self.ctx.close()


def page_qa(browser, vp, pid, params, waits, rows):
    tab = Tab(browser, vp, pid, params)
    p = tab.page
    try:
        for w in waits:
            p.wait_for_selector(w, timeout=60_000, state="attached")
        p.wait_for_timeout(1500)
        cl = p.evaluate(CLIPPED)
        sel = CHARTS.get(pid)
        ch = p.evaluate(CHART_OK, sel) if sel else None
        errs = [c for c in tab.console if c[0] in ("error", "pageerror")]
        check("no console or page errors", not errs, pid, vp, errs[:3], "T08")
        check("no failed API call", not tab.failed, pid, vp, tab.failed[:3], "T08")
        check("no horizontally clipped text", cl["n"] == 0, pid, vp, cl["items"][:5], "T08")
        check("no page-level horizontal overflow", cl["doc_overflow"] <= 1, pid, vp, f"overflow {cl['doc_overflow']} px", "T08")
        if ch is not None:
            check("charts drawn", ch["svgs"] > 0 and ch["drawn"] == ch["svgs"], pid, vp, ch, "T08")
        rows.append(dict(page=pid, viewport=vp, url=tab.url.split("/#", 1)[1], console=len(tab.console), errors=len(errs), failed_api=len(tab.failed),
                         clipped=cl["n"], doc_overflow_px=cl["doc_overflow"], charts=None if ch is None else f"{ch['drawn']}/{ch['svgs']}"))
        return tab
    except Exception:
        tab.close()
        raise


# ------------------------------------------------------------------ value checks (desktop)
def values_fleet(tab):
    _, f = tab.json["/api/sc/session"]
    tiles = tab.page.evaluate(TILES)
    c = f["counts"]
    pairs = {"Total UAVs": c["total"], "Available": c["available"], "Busy": c["busy"], "Charging": c["charging"],
             "Insufficient energy": c["insufficient_energy"], "Active missions": c["active_missions"], "Completed missions": c["completed_missions"],
             "Warnings": c["warnings"]}
    bad = {k: (tiles.get(k), v) for k, v in pairs.items() if num(tiles.get(k)) != v}
    check("fleet counters equal the session frame", not bad, "fleet", "desktop", bad, "T05")
    pol = tab.page.inner_text(".scenario-chip .policy")
    check("default policy shown is the frozen application default", pol == f["policy"]["label"] and f["policy"]["status"] == "APPLICATION_DEFAULT",
          "fleet", "desktop", f"{pol} / {f['policy']}", "T06")
    return f


def values_forecast(tab, sample):
    url, d = tab.json["/api/sc/session/{sid}/forecast"]
    if not d.get("available"):
        check("forecast available for the sampled UAV", False, "forecast", "desktop", d.get("reason"), "T05")
        return
    rows = tab.page.evaluate(TABLE, ".lab-table table")
    labels = {M["label"]: m for m, M in d["methods"].items()}
    bad, n = [], 0
    for r in rows:
        m = labels.get(r[0])
        if not m:
            continue
        for j, h in enumerate((1, 5, 10, 30, 60)):
            n += 1
            v = d["methods"][m]["horizons"][str(h)]["power_w"]
            if not same(r[1 + j], v, 1):
                bad.append((m, h, r[1 + j], v))
    check("forecast table equals the service forecast (power, 1-60 s)", n > 0 and not bad, "forecast", "desktop", bad[:5] or f"{n} cells", "T05")
    check("forecast origin is not after the latest observation (causal)", d["origin_k"] <= d["latest_observation_k"], "forecast", "desktop",
          f"origin {d['origin_k']} latest {d['latest_observation_k']}", "T05")
    check("matured truth only up to the replay pointer", d["matured"]["rows"] <= min(60, d["latest_observation_k"] - d["origin_k"]), "forecast",
          "desktop", f"matured {d['matured']['rows']}, age {d['forecast_age_s']}", "T05")
    sample.append(dict(uid=d["uid"], flight_id=d["flight_id"], direction=d["direction"], origin_k=d["origin_k"],
                       shown={r[0]: r[1:6] for r in rows if r[0] in labels},
                       labels={k: v for k, v in labels.items() if k in {r[0] for r in rows}}))   # methods shown in the table only


def values_energy(tab):
    _, d = tab.json["/api/sc/session/{sid}/budget"]
    if not d.get("available"):
        check("local budget available for the sampled UAV", False, "energy", "desktop", d.get("reason"), "T05")
        return
    rows = tab.page.evaluate(TABLE, ".budget-cards table")
    labels = {M["label"]: m for m, M in d["methods"].items()}
    bad, n = [], 0
    for r in rows:
        m = labels.get(r[0])
        if not m:
            continue
        M = d["methods"][m]
        n += 1
        ok = same(r[1], M["mean_power_w"], 0) and same(r[2], M["mean_speed_mps"], 2) and same(r[4], M["distance_m"], 0)
        ok &= same(r[3], M["tau_s"], 1) if M["crossed"] else r[3].startswith(">")
        if not ok:
            bad.append((m, r, M["tau_s"], M["distance_m"]))
    check("local energy-budget table equals the service output", n > 0 and not bad, "energy", "desktop", bad[:3] or f"{n} methods", "T05")


def values_mission(tab, name):
    _, res = tab.json["/api/sc/session/{sid}/plan"]
    rows = tab.page.evaluate(TABLE, ".cand-panel table")
    by = {c["uid"]: c for c in res["candidates"]}
    bad = []
    for r in rows:
        c = by.get(r[0])
        if c is None or not same(r[9], c.get("margin_wh"), 2) or r[11].lower().replace(" ", "_") != c["outcome"].lower() or not r[12]:
            bad.append((r[0], r[9], r[11], (c or {}).get("margin_wh"), (c or {}).get("outcome")))
    check(f"candidate table equals the service decision ({name})", len(rows) == len(res["candidates"]) and not bad, "mission", "desktop",
          bad[:3] or f"{len(rows)} candidates", "T06")
    check(f"every candidate has a reason ({name})", all(c.get("reason") for c in res["candidates"]), "mission", "desktop", "", "T06")
    shown = tab.page.inner_text(".decision-panel")
    return dict(scenario=name, outcome=res["decision"]["outcome"], uid=res["decision"].get("uid"), explanation=res["decision"].get("explanation"),
                candidates=len(res["candidates"]), available=sum(c["available"] for c in res["candidates"]),
                outcomes={k: int(v) for k, v in pd.Series([c["outcome"] for c in res["candidates"]]).value_counts().items()}, shown=shown[:300])


def values_charging(tab):
    _, d = tab.json["/api/sc/session/{sid}/charging"]
    text = tab.page.inner_text("main")
    st = d.get("stations", [])
    ok = len(st) > 0 and all(s["id"] in text for s in st)
    check("charging page shows every simulator station", ok, "charging", "desktop", [s["id"] for s in st], "T07")
    adv = d.get("advisories") or d.get("rth") or d.get("uavs") or []
    check("charging page shows advisories from the simulator", len(adv) > 0, "charging", "desktop", f"{len(adv)} rows; keys {list(d)[:12]}", "T07")


# ------------------------------------------------------------------ keyboard and motion (desktop)
def keyboard(browser, params):
    tab = Tab(browser, "desktop", "fleet", params)
    p = tab.page
    try:
        seen = []
        p.keyboard.press("Tab")
        for _ in range(40):
            a = p.evaluate("() => {const e = document.activeElement; return e ? (e.getAttribute('title') || e.innerText || e.getAttribute('aria-label') || e.tagName).trim() : ''}")
            seen.append(a)
            p.keyboard.press("Tab")
        reached = [lab for lab in NAV_LABELS if any(s.startswith(lab) for s in seen)]
        check("keyboard focus reaches every navigation item", len(reached) == len(NAV_LABELS), "all", "desktop",
              f"reached {len(reached)} of {len(NAV_LABELS)}", "T08")
        p.click("main")
        p.keyboard.press("2")
        p.wait_for_timeout(800)
        check("number key switches page", p.inner_text(".topbar h1") == NAV_LABELS[1], "all", "desktop", p.inner_text(".topbar h1"), "T08")
        mo = p.evaluate(MOTION)
        check("reduced motion removes transitions and animations", mo["max_transition_ms"] <= 1 and mo["max_animation_ms"] <= 1, "all", "desktop", mo, "T08")
    finally:
        tab.close()
    # the same elements animate without the reduced-motion preference (the check above is not vacuous)
    ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
    try:
        p = ctx.new_page()
        p.goto(f"{BASE}/#/fleet?" + "&".join(f"{k}={v}" for k, v in params.items()))
        p.wait_for_function("() => !document.querySelector('.loading')", timeout=120_000)
        p.wait_for_timeout(800)
        mo2 = p.evaluate(MOTION)
        check("transitions exist without the reduced-motion preference", mo2["max_transition_ms"] > 1, "all", "desktop", mo2, "T08")
    finally:
        ctx.close()


# ------------------------------------------------------------------ direct model re-run (T05)
def direct_rerun(sample):
    from energycast_smartcity.forecasters import COMMON3, CHANNELS, DirectionForecasters, trajectory
    from energycast_v5.experiment_data import frames_for
    rows, fcs = [], {}
    for s in sample:
        fr = frames_for([s["flight_id"]])[s["flight_id"]]
        o = s["origin_k"]
        x5 = fr[list(CHANNELS)].to_numpy(np.float32)[o - 29:o + 1][None]
        x3 = fr[list(COMMON3)].to_numpy(np.float32)[o - 29:o + 1][None]
        fc = fcs.setdefault(s["direction"], DirectionForecasters(s["direction"]))
        t0 = time.perf_counter()
        out = fc.predict(x5, x3)
        ms = 1000 * (time.perf_counter() - t0)
        for label, m in s["labels"].items():
            try:
                pw, _ = trajectory(out, m, rows=[0])
            except KeyError:
                rows.append(dict(uid=s["uid"], origin_k=o, method=m, horizon_s=None, shown=None, direct=None, agrees=None,
                                 note="not a direct model output (selection or anchored method; displayed from the forecast store)"))
                continue
            for j, h in enumerate((1, 5, 10, 30, 60)):
                v = float(pw[0][h - 1])
                shown = s["shown"][label][j]
                rows.append(dict(uid=s["uid"], origin_k=o, method=m, horizon_s=h, shown=shown, direct=round(v, 4), agrees=same(shown, v, 1),
                                 note=f"inference {ms:.0f} ms"))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "direct_rerun.csv", index=False)
    cmp = d[d.agrees.notna()]
    check("displayed forecasts equal a direct re-run of the frozen models (power, 1-60 s)", len(cmp) > 0 and bool(cmp.agrees.all()), "forecast",
          "desktop", f"{int(cmp.agrees.sum())} of {len(cmp)} cells agree over {d.uid.nunique()} UAVs/origins; "
                     f"{d[d.agrees.isna()].method.nunique()} methods not directly re-runnable", "T05")
    return d


def main():
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    log = RunLog("EXP85-application-validation", Path(__file__))
    try:
        bt = backend_tests()
        s = Server()
        pages, missions, sample = [], [], []
        try:
            d = s.scen["default"]
            for sc in QA_SCEN:
                sc["seed"] = sc["seed"] if sc["seed"] is not None else d["seed"]
                sc["beta"] = sc["beta"] if sc["beta"] is not None else d["beta"]
            with sync_playwright() as pw:
                b = pw.chromium.launch(executable_path=CHROME, headless=True)
                try:
                    for si, sc in enumerate(QA_SCEN):
                        base = {"stratum": sc["stratum"], "n": sc["n"], "seed": sc["seed"], "beta": sc["beta"], "t": sc["t"], "play": 0}
                        print(f"scenario {sc}", flush=True)
                        for vp in VIEWPORTS:
                            for pid in PAGES:
                                extra = {"eval": 1} if pid == "mission" else {"budget": 2} if pid == "energy" else {}
                                waits = {"mission": [".decision-panel .decision"], "forecast": [".lab-table table"], "energy": [".budget-cards table"],
                                         "charging": ["main .panel"]}.get(pid, [])
                                tab = page_qa(b, vp, pid, {**base, **extra}, waits, pages)
                                try:
                                    if vp == "desktop":
                                        if pid == "fleet":
                                            values_fleet(tab)
                                        elif pid == "forecast":
                                            values_forecast(tab, sample)
                                        elif pid == "energy":
                                            values_energy(tab)
                                        elif pid == "mission":
                                            missions.append(values_mission(tab, f"{sc['stratum']} nearby bridge"))
                                        elif pid == "charging":
                                            values_charging(tab)
                                finally:
                                    tab.close()
                        # limitation case: the distant corridor survey, default and risk-aware validated-horizon-only policies
                        for pol in (None, "RiskAware_Selected_validated_only"):
                            tab = Tab(b, "desktop", "mission", {**base, **({"policy": pol} if pol else {})})
                            try:
                                tab.page.get_by_role("button", name="Distant corridor (limitation case)").click()
                                tab.page.get_by_role("button", name="Evaluate candidates").click()
                                tab.page.wait_for_selector(".decision-panel .decision", timeout=60_000)
                                tab.page.wait_for_timeout(800)
                                missions.append(values_mission(tab, f"{sc['stratum']} distant corridor, {pol or 'default policy'}"))
                            finally:
                                tab.close()
                        if si == 0:
                            keyboard(b, base)
                finally:
                    b.close()
        finally:
            s.stop()
        rejections = [m for m in missions if m["outcome"] != "ASSIGN"]
        check("mission scenarios include a rejection or abstention", len(rejections) > 0, "mission", "desktop",
              [(m["scenario"], m["outcome"]) for m in missions], "T06")
        dr = direct_rerun(sample)
        qa = pd.DataFrame(CHECKS)
        qa.to_csv(OUT / "qa_checks.csv", index=False)
        pd.DataFrame(pages).to_csv(OUT / "pages.csv", index=False)
        pd.DataFrame(missions).to_csv(OUT / "mission_scenarios.csv", index=False)
        crit = {}
        for c in ("T05", "T06", "T07", "T08", "T09"):
            q = qa[qa.criterion == c]
            fails = q[~q.passed]
            if c == "T08":
                pages_failed = fails.page.nunique()
                crit[c] = "PASS" if fails.empty else ("PARTIAL" if fails.check.nunique() == 1 and pages_failed <= 2 else "FAIL")
            elif c == "T09":
                crit[c] = "PASS" if fails.empty and len(pages) else "PARTIAL"
            else:
                crit[c] = "PASS" if len(q) and fails.empty else "FAIL"
        summary = dict(experiment="EXP85", written_utc=utc_now(), criteria=crit, checks=len(qa), failed=int((~qa.passed).sum()),
                       backend_tests=bt, pages_checked=len(pages), viewports=list(VIEWPORTS), scenarios=QA_SCEN, missions=missions,
                       direct_rerun_cells=int(dr.agrees.notna().sum()), server_health=s.health, git=git_state(), environment=environment(),
                       script_sha256=sha256(Path(__file__)))
        write_json(OUT / "summary.json", summary)
        print(json.dumps(crit), flush=True)
        log.close("completed", rel(OUT), note=json.dumps(crit))
    except Exception as e:
        pd.DataFrame(CHECKS).to_csv(OUT / "qa_checks_partial.csv", index=False)
        log.close("failed", note=repr(e)[:300])
        raise


if __name__ == "__main__":
    main()
