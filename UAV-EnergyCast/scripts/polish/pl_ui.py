"""Polish phase: browser validation and genuine captures of the Smart City application (directive sections 2, 4, 5 and 6).

    python -E -s -X utf8 scripts/polish/pl_ui.py validate     browser QA of the redesigned interface -> results/EXP93_premium_ui_validation/
    python -E -s -X utf8 scripts/polish/pl_ui.py baseline     captures of the interface before the redesign (8 pages, dark and light at
                                                             1440 x 900, mobile 390 x 844) -> results/EXP90_polish_baseline_captures/
    python -E -s -X utf8 scripts/polish/pl_ui.py screens      full screens of the redesigned interface for Online Resource 4
                                                             -> manuscript/figures/smart_city_polished/screens/
    python -E -s -X utf8 scripts/polish/pl_ui.py figures      the application figures of the article: the city operations map with UAVs in
                                                             flight (one element capture, view set with the map's own controls), and the
                                                             forecasting and mission figures (element captures stacked without resampling)
                                                             -> manuscript/figures/smart_city_polished/

Every run starts its own uvicorn process (port 8046) serving the committed backend and the chosen frontend build (SC_FRONTEND), and
a fresh headless Chrome. Nothing is mocked, redrawn or typed into the page except the user actions listed per check. Numeric parity
is checked against the JSON the page itself received (Playwright response capture), so the comparison uses the same session.
The capture scenario is the one of the earlier figures (scripts/smart_city/sc_screenshots.py): AMOVFLY within-domain, 20 UAVs,
seed 2101, beta 0.6, t = 600 s, UAV V-10, forecast origin row 70; it is recorded with every capture.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from energycast_smartcity.common import environment, git_state, rel, sha256, utc_now, write_json  # noqa: E402

CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT = 8046
BASE = f"http://127.0.0.1:{PORT}"
SCEN = dict(stratum="AMOVFLY_within", n=20, seed=2101, beta=0.6, t=600)
UID, ORIGIN_K = "V-10", 70
PAGES = {"fleet": "Fleet Command Center", "mission": "Mission Intelligence", "charging": "Charging & Return-to-Home", "forecast": "AI Forecasting Lab",
         "energy": "Energy & Range Intelligence", "analytics": "Research Analytics", "performance": "System Performance", "methodology": "Methodology & Provenance"}
VAL = PROJECT / "results" / "EXP93_premium_ui_validation"
BASEL = PROJECT / "results" / "EXP90_polish_baseline_captures"
FIGS = PROJECT / "manuscript" / "figures" / "smart_city_polished"
TEXT_W_MM = 130.0
STATUS_TEXT = {"reached": "Threshold reached within 60 s", "truncated": "Threshold not reached — 60 s truncated path length", "unavailable": "Unavailable"}
EXTRAP = "Extrapolation (not validated)"


class Server:
    def __init__(self, frontend):
        if any(c.laddr and c.laddr.port == PORT and c.status == "LISTEN" for c in psutil.net_connections("tcp")):
            raise RuntimeError(f"port {PORT} already in use")
        self.log = open(PROJECT / "results" / f"_pl_ui_server_{frontend}.log", "w", encoding="utf-8")
        env = dict(os.environ, SC_FRONTEND=frontend)
        self.p = subprocess.Popen([sys.executable, "-E", "-s", "-X", "utf8", "-m", "uvicorn", "web.smart_city.backend.app:app", "--host", "127.0.0.1",
                                   "--port", str(PORT), "--log-level", "warning"], cwd=PROJECT, env=env, stdout=self.log, stderr=subprocess.STDOUT)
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
        self.prov = httpx.get(BASE + "/api/sc/provenance").json()
        if self.prov.get("frontend") != frontend:
            raise RuntimeError(f"server serves {self.prov.get('frontend')}, expected {frontend}")

    def stop(self):
        proc = psutil.Process(self.p.pid)
        tree = [proc] + proc.children(recursive=True)
        for q in reversed(tree):
            try:
                q.terminate()
            except psutil.Error:
                pass
        psutil.wait_procs(tree, timeout=20)
        self.log.close()
        Path(self.log.name).unlink(missing_ok=True)


def find_unavailable():
    """First UAV whose energy budget the backend itself declares unavailable (no complete causal window or not yet
    launched), searched at the reference time and then at earlier replay times. A warm-up UAV is not used: it still has
    an issued forecast. Returns (uid, t, reason) or (None, None, None)."""
    for t in (SCEN["t"], 120, 60, 30, 10, 0):
        fr = httpx.post(BASE + "/api/sc/session", json=dict(stratum=SCEN["stratum"], fleet_size=SCEN["n"], seed=SCEN["seed"], beta=SCEN["beta"], t=t), timeout=120).json()
        for u in fr["uavs"]:
            j = httpx.get(f"{BASE}/api/sc/session/{fr['session']}/budget", params={"uid": u["uid"]}, timeout=60).json()
            if not j.get("available"):
                return u["uid"], t, j.get("reason")
    return None, None, None


def q(extra=None, **over):
    s = {**SCEN, **over}
    p = {"stratum": s["stratum"], "n": s["n"], "seed": s["seed"], "beta": s["beta"], "t": s["t"], "play": 0}
    p.update(extra or {})
    return "&".join(f"{k}={v}" for k, v in p.items())


def url(page, extra=None, **over):
    return f"{BASE}/#/{page}?{q(extra, **over)}"


def settle(page, waits=(), ms=1200):
    page.wait_for_selector(".topbar h1", timeout=120_000)
    page.wait_for_function("() => !document.querySelector('.boot') && !document.querySelector('.state.loading')", timeout=120_000)
    for w in waits:
        page.wait_for_selector(w, timeout=120_000, state="visible")
    page.wait_for_timeout(ms)


def new_page(browser, w=1440, h=900, dsf=1, reduced=True, scheme="dark", accept_downloads=False):
    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=dsf, reduced_motion="reduce" if reduced else "no-preference",
                              color_scheme=scheme, accept_downloads=accept_downloads)
    page = ctx.new_page()
    page._console = []
    page.on("console", lambda m: page._console.append(f"{m.type}: {m.text[:240]}") if m.type == "error" else None)
    page.on("pageerror", lambda e: page._console.append(f"pageerror: {str(e)[:240]}"))
    page._json = []

    def keep(r):
        if "/api/sc/" in r.url and r.request.method in ("GET", "POST"):
            try:
                page._json.append((r.url, r.json()))
            except Exception:
                pass
    page.on("response", keep)
    return ctx, page


def last_json(page, pat):
    for u, j in reversed(page._json):
        if re.search(pat, u):
            return u, j
    return None, None


def num(s):
    m = re.search(r"[-+−]?\d+(?:\.\d+)?", (s or "").replace("−", "-").replace(",", ""))
    return float(m.group(0)) if m else None


# ====================================================================================== validation
class Checks:
    def __init__(self):
        self.rows = []

    def add(self, area, check, ok, expected="", observed="", note=""):
        self.rows.append(dict(id=f"V{len(self.rows) + 1:03d}", area=area, check=check, result="PASS" if ok else "FAIL",
                              expected=str(expected)[:300], observed=str(observed)[:300], note=note))
        print(("PASS " if ok else "FAIL ") + f"[{area}] {check}" + ("" if ok else f" | expected {str(expected)[:120]} | observed {str(observed)[:160]}"), flush=True)


def validate():
    VAL.mkdir(parents=True, exist_ok=True)
    C = Checks()
    srv = Server("premium")
    t0 = time.time()
    try:
        scen = httpx.get(BASE + "/api/sc/scenarios").json()
        ref = httpx.post(BASE + "/api/sc/session", json=dict(stratum=SCEN["stratum"], fleet_size=SCEN["n"], seed=SCEN["seed"], beta=SCEN["beta"], t=SCEN["t"]), timeout=120).json()
        un_uid, un_t, un_reason = find_unavailable()
        print("unavailable example:", un_uid, un_t, un_reason, flush=True)
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=CHROME, headless=True)
            # ---------------------------------------------------------------- A. every page, both themes, 1440 x 900
            for theme in ("dark", "light"):
                for pid, label in PAGES.items():
                    ctx, page = new_page(b, scheme=theme)
                    page.goto(url(pid, {"theme": theme, "uid": UID}))
                    settle(page)
                    h1 = page.inner_text(".topbar h1")
                    C.add("pages", f"{pid} ({theme}) loads with its title", h1 == label, label, h1)
                    C.add("pages", f"{pid} ({theme}) theme attribute", page.evaluate("document.documentElement.dataset.theme") == theme, theme,
                          page.evaluate("document.documentElement.dataset.theme"))
                    ov = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
                    C.add("responsive", f"{pid} ({theme}) 1440x900: no horizontal page overflow", ov <= 0, "<= 0 px", f"{ov} px")
                    C.add("console", f"{pid} ({theme}): no console or page errors", not page._console, "none", " | ".join(page._console))
                    txt = page.inner_text("main")
                    C.add("wording", f"{pid} ({theme}): no model called 'best'", not re.search(r"\bbest\b", txt, re.I), "absent",
                          re.findall(r".{30}\bbest\b.{30}", txt, re.I)[:2])
                    errs = page.locator(".state.error, .banner.error").count()
                    C.add("states", f"{pid} ({theme}): no error state shown", errs == 0, 0, errs)
                    ctx.close()
            # ---------------------------------------------------------------- B. responsive viewports
            for (w, h, name) in ((1920, 1080, "desktop 1920x1080"), (1024, 768, "tablet 1024x768"), (390, 844, "mobile 390x844")):
                for pid in PAGES:
                    ctx, page = new_page(b, w, h)
                    page.goto(url(pid, {"uid": UID}))
                    settle(page, ms=900)
                    ov = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
                    C.add("responsive", f"{pid} {name}: no horizontal page overflow", ov <= 0, "<= 0 px", f"{ov} px")
                    if w == 390 and pid == "fleet":
                        page.get_by_role("button", name="Open navigation").click()
                        page.wait_for_timeout(400)
                        vis = page.locator(".sidebar nav a").first.is_visible()
                        C.add("responsive", "mobile: navigation opens from the menu button", vis, True, vis)
                        page.locator(".sidebar nav a", has_text="Energy").click()
                        page.wait_for_timeout(700)
                        C.add("responsive", "mobile: navigation link changes the page", page.inner_text(".topbar h1") == PAGES["energy"], PAGES["energy"], page.inner_text(".topbar h1"))
                    C.add("console", f"{pid} {name}: no console errors", not page._console, "none", " | ".join(page._console))
                    ctx.close()
            # ---------------------------------------------------------------- C. Energy & Range Intelligence: parity and states
            ctx, page = new_page(b)
            page.goto(url("energy", {"uid": UID, "budget": 2}))
            settle(page, [".e-table table"])
            u_, J = last_json(page, r"/budget\?uid=V-10&budget_wh=2")
            C.add("energy", "page requested the backend calculation for 2 Wh", J is not None and J.get("budget_wh") == 2.0, 2.0, J and J.get("budget_wh"))
            lab = page.inner_text(".allowance-label").replace("\n", " ")
            C.add("energy", "exact allowance label", "Local energy allowance: 2.00 Wh (hypothetical, net of reserve)" in re.sub(r"\s+", " ", lab),
                  "Local energy allowance: 2.00 Wh (hypothetical, net of reserve)", lab)
            fig = [t.strip() for t in page.locator(".e-available .energy-figures b").all_inner_texts()]
            fr = next(u for u in ref["uavs"] if u["uid"] == UID)
            C.add("energy", "gross remaining shown = backend remaining", num(fig[0]) == round(J["remaining_wh"], 2), round(J["remaining_wh"], 2), fig[0])
            C.add("energy", "reserve shown = backend reserve", num(fig[1]) == round(J["reserve_wh"], 2), round(J["reserve_wh"], 2), fig[1])
            C.add("energy", "net above reserve = remaining - reserve (no double subtraction)", abs(num(fig[2]) - round(J["remaining_wh"] - J["reserve_wh"], 2)) < 0.011,
                  round(J["remaining_wh"] - J["reserve_wh"], 2), fig[2])
            C.add("energy", "frame and budget endpoint agree on remaining energy", abs(fr["remaining_wh"] - J["remaining_wh"]) < 1e-6, fr["remaining_wh"], J["remaining_wh"])
            rows = page.locator(".e-table tbody tr")
            ms = list(J["methods"])
            C.add("energy", "method table lists the backend methods in order", rows.count() == len(ms), len(ms), rows.count())
            want = ["Moving Average", "Power-CS", "CEM-Net", "ACEM-Net", "Reliability"]
            C.add("energy", "table covers MA, Power-CS, independent, CEM-Net, ACEM-Net, reliability-selected",
                  all(any(w_ in J["methods"][m]["label"] for m in ms) for w_ in want) and any("ndependent" in J["methods"][m]["label"] for m in ms), want, [J["methods"][m]["label"] for m in ms])
            bad = []
            for i, m in enumerate(ms):
                M = J["methods"][m]
                cells = [c.strip() for c in rows.nth(i).locator("td").all_inner_texts()]
                exp_status = STATUS_TEXT["reached" if M["crossed"] else "truncated"]
                if M["label"] not in cells[0]:
                    bad.append((m, "label", cells[0]))
                if abs(num(cells[1]) - M["mean_power_w"]) > 0.51:
                    bad.append((m, "power", cells[1], M["mean_power_w"]))
                if abs(num(cells[2]) - M["mean_speed_mps"]) > 0.0051:
                    bad.append((m, "speed", cells[2], M["mean_speed_mps"]))
                if M["crossed"] and abs(num(cells[3]) - M["tau_s"]) > 0.051:
                    bad.append((m, "tau", cells[3], M["tau_s"]))
                if not M["crossed"] and "> 60" not in cells[3]:
                    bad.append((m, "tau", cells[3]))
                if abs(num(cells[4]) - M["distance_m"]) > 0.51:
                    bad.append((m, "distance", cells[4], M["distance_m"]))
                if exp_status not in cells[5]:
                    bad.append((m, "status", cells[5], exp_status))
            C.add("energy", "every table cell equals the backend value (label, power, speed, crossing time, path length, status)", not bad, "no mismatch", bad)
            fm = J["methods"]["MovingAverage"]
            big = page.inner_text(".e-result .status-big")
            C.add("energy", "focus status (Moving Average) uses the backend crossing flag", STATUS_TEXT["reached" if fm["crossed"] else "truncated"] in big,
                  STATUS_TEXT["reached" if fm["crossed"] else "truncated"], big)
            # numeric input -> new backend request
            inp = page.locator(".num-input input")
            inp.fill("20")
            with page.expect_response(lambda r: "budget_wh=20" in r.url, timeout=30_000) as resp:
                inp.press("Enter")
            J20 = resp.value.json()
            page.wait_for_timeout(1200)
            lab20 = re.sub(r"\s+", " ", page.inner_text(".allowance-label"))
            C.add("energy", "numeric entry 20 Wh updates the label", "Local energy allowance: 20.00 Wh (hypothetical, net of reserve)" in lab20, "20.00 Wh", lab20)
            trunc = [m for m in J20["methods"] if J20["methods"][m]["truncated"]]
            tt = page.inner_text(".e-table tbody")
            C.add("energy", "20 Wh: truncated methods show the truncated status and the extrapolation label",
                  (not trunc) or (STATUS_TEXT["truncated"] in tt and EXTRAP in tt), f"{len(trunc)} truncated", tt[:200])
            C.add("energy", "20 Wh: allowance above the net energy is flagged as hypothetical", page.locator(".e-allowance .notice").count() == 1, 1, page.locator(".e-allowance .notice").count())
            # unavailable example
            C.add("energy", "an UAV with an unavailable budget exists in the reference scenario", un_uid is not None, "found", f"{un_uid} t={un_t} {un_reason}")
            if un_uid:  # a fresh page: a hash-only navigation keeps the running session and the current selection
                ctx_u, pu = new_page(b)
                pu.goto(url("energy", {"uid": un_uid, "t": un_t}))
                settle(pu, [".e-available"], ms=2500)
                uj = last_json(pu, rf"/budget\?uid={un_uid}")[1]
                res = pu.inner_text(".e-result")
                C.add("energy", f"{un_uid} at t={un_t} s: 'Unavailable' with the backend reason", (uj is not None and not uj.get("available")) and "Unavailable" in res and uj["reason"] in res,
                      f"Unavailable + {un_reason}", res[:160])
                C.add("console", "unavailable example: no console errors", not pu._console, "none", " | ".join(pu._console))
                ctx_u.close()
            C.add("console", "energy interactions: no console errors", not page._console, "none", " | ".join(page._console))
            ctx.close()
            # ---------------------------------------------------------------- D. AI Forecasting Lab: parity, causality, horizon chips
            ctx, page = new_page(b)
            page.goto(url("forecast", {"uid": UID, "origin": ORIGIN_K}))
            settle(page, [".lab-table table"])
            _, F = last_json(page, rf"/forecast\?uid={UID}&origin_k={ORIGIN_K}")
            C.add("forecast", "pinned origin requested and returned", F is not None and F["origin_k"] == ORIGIN_K, ORIGIN_K, F and F["origin_k"])
            C.add("forecast", "no future truth: matured rows <= forecast age", F["matured"]["rows"] <= max(0, F["forecast_age_s"]), f"<= {F['forecast_age_s']}", F["matured"]["rows"])
            trs = page.locator(".lab-table tbody tr")
            shown = [m for m in "MovingAverage,Power_CS,ACEM_Net,Reliability_Selected".split(",") if m in F["methods"]]
            bad = []
            dig = {"power_w": 1, "speed_mps": 2, "energy_wh": 3, "distance_m": 1}
            for i, m in enumerate(shown):
                cells = [c.strip() for c in trs.nth(i).locator("td").all_inner_texts()]
                for j, k in enumerate(("power_w", "speed_mps", "energy_wh", "distance_m")):
                    v = F["methods"][m]["horizons"]["60"][k]
                    if abs(num(cells[1 + j]) - round(v, dig[k])) > 10 ** -dig[k] * 0.51:
                        bad.append((m, k, cells[1 + j], v))
                    e = F["methods"][m]["matured_abs_error"].get("60")
                    if e and abs(num(cells[5 + j]) - round(e[k], dig[k])) > 10 ** -dig[k] * 0.51:
                        bad.append((m, "err_" + k, cells[5 + j], e[k]))
            C.add("forecast", "table at 60 s equals the backend forecasts and matured errors", not bad, "no mismatch", bad)
            page.get_by_role("radio", name="10 s").click()
            page.wait_for_timeout(500)
            t10 = page.inner_text(".lab-table h2")
            cells = [c.strip() for c in trs.nth(0).locator("td").all_inner_texts()]
            C.add("forecast", "horizon chip 10 s switches the table to 10 s values", t10 == "Forecasts at 10 s" and abs(num(cells[1]) - round(F["methods"][shown[0]]["horizons"]["10"]["power_w"], 1)) < 0.051,
                  F["methods"][shown[0]]["horizons"]["10"]["power_w"], (t10, cells[1]))
            C.add("forecast", "four charts drawn", page.locator(".lab-charts .chart svg").count() == 4, 4, page.locator(".lab-charts .chart svg").count())
            box = page.locator(".lab-charts .chart svg rect[fill=transparent]").first.bounding_box()
            page.mouse.move(box["x"] + box["width"] * 0.8, box["y"] + box["height"] / 2)
            page.wait_for_timeout(300)
            ncross = page.locator(".lab-charts .crosshair").count()
            C.add("forecast", "linked crosshair: hovering one chart draws the crosshair on all four", ncross == 4, 4, ncross)
            page.get_by_role("radio", name=re.compile("Latest issued")).click()
            page.wait_for_timeout(2000)
            _, F2 = last_json(page, rf"/forecast\?uid={UID}$")
            C.add("forecast", "latest origin: matured rows <= forecast age (truth only after it is observed)", F2 is not None and F2["matured"]["rows"] <= F2["forecast_age_s"],
                  F2 and f"<= {F2['forecast_age_s']}", F2 and F2["matured"]["rows"])
            C.add("console", "forecast interactions: no console errors", not page._console, "none", " | ".join(page._console))
            ctx.close()
            # ---------------------------------------------------------------- E. Mission Intelligence
            ctx, page = new_page(b)
            page.goto(url("mission", {"eval": 1}))
            settle(page, [".m-outcome .outcome"])
            _, P = last_json(page, r"/plan$")
            out = page.inner_text(".m-outcome")
            dec = P["decision"]
            C.add("mission", "default policy is Moving Average (application default)", P["policy"]["status"] == "APPLICATION_DEFAULT" and "application default" in out,
                  "APPLICATION_DEFAULT", P["policy"])
            C.add("mission", "nearby bridge: a genuine recommended UAV, the same as the backend decision", dec["outcome"] == "ASSIGN" and f"Recommended (advisory): {dec['uid']}" in out,
                  dec, out[:120])
            C.add("mission", "no 'guaranteed safe' wording; advisory disclaimer present", "not a guarantee of safe completion" in out and not re.search(r"guaranteed safe", out, re.I), True, out[-160:])
            av = [c for c in P["candidates"] if c["available"]]
            cards = page.locator(".cand-list li.cand")
            C.add("mission", "one breakdown row per available candidate", cards.count() == len(av), len(av), cards.count())
            badm = []
            for c in av:
                s = page.locator(".cand-list li.cand", has=page.locator(".uid", has_text=re.compile(rf"^{c['uid']}$"))).first.locator(".margin").inner_text()
                if c["margin_wh"] is not None and abs(num(s) - round(c["margin_wh"], 2)) > 0.0051:
                    badm.append((c["uid"], s, c["margin_wh"]))
            C.add("mission", "candidate margins equal the backend values", not badm, "no mismatch", badm)
            page.get_by_role("radio", name="Table").click()
            page.wait_for_timeout(300)
            C.add("mission", "table view lists every candidate", page.locator(".m-cands tbody tr").count() == len(P["candidates"]), len(P["candidates"]), page.locator(".m-cands tbody tr").count())
            page.get_by_role("button", name="Distant corridor (limitation case)").click()
            with page.expect_response(lambda r: r.url.endswith("/plan"), timeout=60_000) as resp:
                page.get_by_role("button", name="Evaluate candidates").click()
            P2 = resp.value.json()
            page.wait_for_timeout(600)
            out2 = page.inner_text(".m-outcome")
            C.add("mission", "distant corridor: genuine non-assignment shown with its backend reason", P2["decision"]["outcome"] != "ASSIGN" and "No UAV is recommended" in out2,
                  P2["decision"]["outcome"], out2[:160])
            # queue in simulation (commit) adds exactly one request
            with page.expect_response(lambda r: r.url.endswith("/plan"), timeout=60_000) as resp:
                page.get_by_role("button", name="Queue in simulation").click()
            P3 = resp.value.json()
            page.wait_for_timeout(1500)
            C.add("mission", "queue in simulation commits one user request", P3["request"]["id"].startswith("U-") and "Queued as" in page.inner_text(".m-config"), "U-001", P3["request"]["id"])
            C.add("console", "mission interactions: no console errors", not page._console, "none", " | ".join(page._console))
            ctx.close()
            exp_pol = next((k for k, v in scen["policies"].items() if v["status"] == "EVALUATED_FAIL"), None)
            if exp_pol:
                ctx, page = new_page(b)
                page.goto(url("mission", {"eval": 1, "policy": exp_pol}))
                settle(page, [".m-outcome .outcome"])
                out = page.inner_text(".m-outcome")
                ctxbar = page.inner_text(".contextbar")
                C.add("mission", f"experimental policy {exp_pol}: labelled as an experimental comparison that did not meet the criteria",
                      "Experimental comparison" in out and "did not meet" in out and "experimental comparison" in ctxbar, True, out[:200])
                ctx.close()
            # ---------------------------------------------------------------- F. analytics: folds, CSV export
            ctx, page = new_page(b, accept_downloads=True)
            page.goto(url("analytics"))
            settle(page, ["#an-folds svg"])
            _, A = last_json(page, r"/analytics$")
            sub = page.inner_text("#an-folds .card-sub")
            C.add("analytics", "fold summary reads LOUO 3/3 and LOSO 5/5 from the stored rows", "LOUO 3/3" in sub and "LOSO 5/5" in sub, "LOUO 3/3, LOSO 5/5", sub)
            nrows = page.locator("#an-folds .forest .forest-label").count()
            C.add("analytics", "forest plot shows the eight folds", nrows == 8, 8, nrows)
            with page.expect_download() as dl:
                page.locator("#an-folds .card-actions button", has_text="CSV").click()
            path = dl.value.path()
            data = list(csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8"))))
            C.add("analytics", "fold CSV export has every stored row and the same values", len(data) == len(A["folds"]["rows"]) and
                  all(abs(float(d["difference"]) - r["difference"]) < 1e-9 for d, r in zip(data, A["folds"]["rows"])), len(A["folds"]["rows"]), len(data))
            for sec in ("forecast", "budget", "intervals", "missions", "independent"):
                C.add("analytics", f"section {sec} present with its evidence label", page.locator(f"#an-{sec} .card-head .pill").count() >= 1, ">= 1", page.locator(f"#an-{sec} .card-head .pill").count())
            C.add("console", "analytics: no console errors", not page._console, "none", " | ".join(page._console))
            ctx.close()
            # ---------------------------------------------------------------- G. replay controls, themes, keyboard, motion, benchmark hook
            ctx, page = new_page(b, reduced=False)
            page.goto(url("fleet", {"play": 0}))
            settle(page, [".citymap svg"])
            clock = lambda: page.inner_text(".clock b")  # noqa: E731
            c0 = clock()
            page.wait_for_timeout(2500)
            C.add("replay", "paused: the clock does not advance", clock() == c0 == "10:00", "10:00", clock())
            page.get_by_role("button", name="Step one simulated second").click()
            page.wait_for_timeout(800)
            C.add("replay", "step advances one simulated second", clock() == "10:01", "10:01", clock())
            page.get_by_role("button", name="Resume replay").click()
            page.wait_for_timeout(4500)
            c2 = clock()
            C.add("replay", "resume: the clock advances at about 1 s per second", "10:03" <= c2 <= "10:07", "10:03-10:07", c2)
            C.add("benchmark", "window.__scLive measurement log is exposed while playing", page.evaluate("() => !!(window.__scLive && window.__scLive.log.recv.length > 0)"), True,
                  page.evaluate("() => window.__scLive ? window.__scLive.log.recv.length : null"))
            page.get_by_role("button", name="Pause replay").click()
            page.get_by_role("button", name="Restart the scenario from 0:00").click()
            page.wait_for_timeout(3000)
            C.add("replay", "restart seeks the deterministic replay to 0:00", clock() == "0:00", "0:00", clock())
            tl = page.locator(".timeline")
            tl.focus()
            for _ in range(3):
                tl.press("ArrowRight")
            page.wait_for_timeout(3500)
            C.add("replay", "timeline keyboard seek to 0:30", clock() == "0:30", "0:30", clock())
            th0 = page.evaluate("document.documentElement.dataset.theme")
            page.get_by_role("button", name="Toggle theme").click()
            th1 = page.evaluate("document.documentElement.dataset.theme")
            C.add("themes", "theme toggle switches dark <-> light", th0 != th1 and {th0, th1} == {"dark", "light"}, "dark->light", f"{th0}->{th1}")
            page.get_by_role("button", name="Reduced motion").click()
            C.add("motion", "reduced-motion toggle sets the root class", page.evaluate("document.documentElement.classList.contains('reduced-motion')"), True,
                  page.evaluate("document.documentElement.className"))
            tr = page.evaluate("() => getComputedStyle(document.querySelector('.ebar-fill') || document.querySelector('.uav')).transitionDuration")
            C.add("motion", "reduced motion disables marker transitions", tr in ("0s", "0s, 0s"), "0s", tr)
            page.locator("main#main").click(position={"x": 4, "y": 4})
            page.keyboard.press("5")
            page.wait_for_timeout(700)
            C.add("keyboard", "number key 5 opens Energy & Range Intelligence", page.inner_text(".topbar h1") == PAGES["energy"], PAGES["energy"], page.inner_text(".topbar h1"))
            page.keyboard.press("1")
            page.wait_for_timeout(700)
            C.add("keyboard", "number key 1 returns to the Fleet Command Center", page.inner_text(".topbar h1") == PAGES["fleet"], PAGES["fleet"], page.inner_text(".topbar h1"))
            C.add("console", "replay, theme and motion interactions: no console errors", not page._console, "none", " | ".join(page._console))
            ctx.close()
            ctx, page = new_page(b)
            page.goto(url("fleet"))
            settle(page, [".citymap svg"], ms=600)
            page.keyboard.press("Tab")
            foc = page.evaluate("() => document.activeElement.className + '|' + document.activeElement.textContent")
            C.add("keyboard", "first Tab reaches the skip link", foc.startswith("skip"), "skip|Skip to content", foc)
            page.keyboard.press("Tab")
            ol = page.evaluate("() => getComputedStyle(document.activeElement).outlineStyle")
            C.add("keyboard", "focused control has a visible focus outline", ol not in ("none", ""), "solid", ol)
            page.locator(".uav-list button", has_text="V-02").click()
            C.add("fleet", "selecting a UAV in the list updates the context bar", "V-02" in page.inner_text(".contextbar"), "V-02", page.inner_text(".contextbar")[:120])
            page.locator(".search input").fill("V-1")
            page.wait_for_timeout(300)
            names = page.locator(".uav-list .uid").all_inner_texts()
            C.add("fleet", "search filters the fleet list", names and all(n.startswith("V-1") for n in names), "V-1x only", names)
            page.locator(".search input").fill("")
            page.get_by_role("radio", name="Charging").click()
            page.wait_for_timeout(300)
            st = page.locator(".uav-list .pill").all_inner_texts()
            C.add("fleet", "state filter shows only charging UAVs", len(st) > 0 and all("Charging" in s for s in st), "Charging only (non-empty)", st)
            page.get_by_role("button", name="Fit to fleet").click()
            page.get_by_role("button", name="Zoom in").click()
            C.add("fleet", "map view controls respond (fit, zoom, reset enabled)", page.get_by_role("button", name="Reset map view").is_enabled(), True, False)
            C.add("console", "fleet list and map interactions: no console errors", not page._console, "none", " | ".join(page._console))
            ctx.close()
            ctx, page = new_page(b, reduced=True)
            page.goto(url("fleet"))
            settle(page)
            C.add("motion", "prefers-reduced-motion enables reduced motion by default", page.evaluate("document.documentElement.classList.contains('reduced-motion')"), True, False)
            ctx.close()
            ctx, page = new_page(b)
            page.goto(url("energy", {"present": 1, "uid": UID, "budget": 2}))
            settle(page)
            C.add("themes", "publication view uses the light theme and the present class", page.evaluate("document.documentElement.dataset.theme") == "light" and
                  page.evaluate("document.documentElement.classList.contains('present')"), "light + present", page.evaluate("document.documentElement.className"))
            ctx.close()
            # ---------------------------------------------------------------- H. error state with a real retry
            ctx, page = new_page(b)
            page.route("**/api/sc/analytics", lambda r: r.fulfill(status=503, body="service unavailable (injected by the test)"))
            page.goto(url("analytics"))
            page.wait_for_selector(".state.error", timeout=60_000)
            page.unroute("**/api/sc/analytics")
            page.get_by_role("button", name="Retry").click()
            page.wait_for_selector("#an-folds", timeout=60_000)
            C.add("states", "analytics error state shows a working Retry (request repeated)", page.locator("#an-folds").count() == 1, 1, page.locator("#an-folds").count())
            ctx.close()
            b.close()
    finally:
        srv.stop()
    rows = C.rows
    with open(VAL / "checks.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    dist = PROJECT / "web" / "smart_city" / "frontend_premium" / "dist"
    write_json(VAL / "summary.json", dict(created_utc=utc_now(), checks=len(rows), passed=sum(r["result"] == "PASS" for r in rows),
                                          failed=[r["id"] + " " + r["check"] for r in rows if r["result"] != "PASS"], scenario=SCEN, uid=UID, origin_k=ORIGIN_K,
                                          frontend_dist_sha256={rel(p): sha256(p) for p in sorted(dist.rglob("*")) if p.is_file()}, browser=CHROME,
                                          git=git_state(), environment=environment(), seconds=round(time.time() - t0, 1)))
    print(f"{sum(r['result'] == 'PASS' for r in rows)}/{len(rows)} PASS")


# ====================================================================================== captures
def png_info(path):
    im = Image.open(path)
    return im.width, im.height


def manifest_append(path, row):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def baseline():
    BASEL.mkdir(parents=True, exist_ok=True)
    man = BASEL / "capture_manifest.csv"
    man.unlink(missing_ok=True)
    srv = Server("classic")
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=CHROME, headless=True)
            for (w, h, theme, tag) in ((1440, 900, "dark", "desktop_dark"), (1440, 900, "light", "desktop_light"), (390, 844, "dark", "mobile_dark")):
                for pid in PAGES:
                    ctx, page = new_page(b, w, h, dsf=2 if w > 1000 else 3)
                    u = url(pid, {"theme": theme, "uid": UID})
                    page.goto(u)
                    page.wait_for_selector(".topbar h1", timeout=120_000)
                    page.wait_for_function("() => !document.querySelector('.loading')", timeout=120_000)
                    page.wait_for_timeout(2500)
                    out = BASEL / tag / f"{pid}.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(out), full_page=True)
                    ov = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
                    pw_, ph_ = png_info(out)
                    manifest_append(man, dict(file=rel(out), interface="classic (before the redesign)", page=pid, viewport=f"{w}x{h}", device_scale=2 if w > 1000 else 3,
                                              theme=theme, full_page=True, width_px=pw_, height_px=ph_, horizontal_overflow_px=ov, console_errors=len(page._console),
                                              url_hash=u.split("/#", 1)[1], clock=page.inner_text(".clock b"), sha256=sha256(out), captured_utc=utc_now()))
                    print(tag, pid, pw_, ph_, "overflow", ov, "console", len(page._console), flush=True)
                    ctx.close()
            b.close()
    finally:
        srv.stop()
    write_json(BASEL / "summary.json", dict(created_utc=utc_now(), interface="classic", scenario=SCEN, uid=UID, git=git_state(), environment=environment(),
                                            note="Baseline captures of the interface before the redesign (directive section 2). Not used as figures."))


SCREENS = [  # name, title, page, extra params, waits, clicks, theme
    ("01_fleet_command_center_dark", "Fleet Command Center (Dark Operations mode)", "fleet", {}, [".citymap svg", ".uav-list"], [], "dark"),
    ("02_fleet_command_center_light", "Fleet Command Center (Light Publication mode)", "fleet", {}, [".citymap svg"], [], "light"),
    ("03_ai_forecasting_lab", "AI Forecasting Lab, pinned origin with matured truth", "forecast", {"uid": UID, "origin": ORIGIN_K}, [".lab-table table"], [], "dark"),
    ("04_energy_range_intelligence_2wh", "Energy & Range Intelligence, 2 Wh local allowance", "energy", {"uid": UID, "budget": 2}, [".e-table table"], [], "light"),
    ("05_energy_truncated_20wh", "Energy & Range Intelligence, 20 Wh allowance: truncated path lengths and extrapolation label", "energy", {"uid": UID, "budget": 20},
     [".e-table table"], [], "dark"),
    ("06_energy_unavailable", "Energy & Range Intelligence, a UAV whose budget the backend declares unavailable (reason shown)", "energy", {"uid": "__UNAV__", "t": "__UNAV_T__"}, [".e-available"], [], "dark"),
    ("07_mission_recommended", "Mission Intelligence, nearby bridge: recommended UAV (Moving Average default)", "mission", {"eval": 1}, [".m-outcome .outcome"], [], "light"),
    ("08_mission_deferred", "Mission Intelligence, distant corridor: no feasible candidate", "mission", {}, [".m-outcome .outcome"],
     ["Distant corridor (limitation case)", "Evaluate candidates"], "dark"),
    ("09_mission_experimental_policy", "Mission Intelligence under the experimental risk-aware policy", "mission", {"eval": 1, "policy": "__EXP__"}, [".m-outcome .outcome"], [], "light"),
    ("10_charging_return_to_home", "Charging & Return-to-Home", "charging", {}, [".c-return table"], [], "dark"),
    ("11_research_analytics_folds", "Research Analytics, five horizons and LOUO/LOSO folds", "analytics", {}, ["#an-folds svg"], [], "light"),
    ("12_system_performance", "System Performance, live instrumentation and stored benchmark", "performance", {"play": 1}, [".perf-stored table"], [], "dark"),
    ("13_methodology_provenance", "Methodology & Provenance", "methodology", {}, [".mt-prov table"], [], "light"),
]


def screens():
    out_dir = FIGS / "screens"
    out_dir.mkdir(parents=True, exist_ok=True)
    man = FIGS / "screen_manifest.csv"
    man.unlink(missing_ok=True)
    srv = Server("premium")
    try:
        scen = httpx.get(BASE + "/api/sc/scenarios").json()
        ref = httpx.post(BASE + "/api/sc/session", json=dict(stratum=SCEN["stratum"], fleet_size=SCEN["n"], seed=SCEN["seed"], beta=SCEN["beta"], t=SCEN["t"]), timeout=120).json()
        un_uid, un_t, un_reason = find_unavailable()
        exp_pol = next(k for k, v in scen["policies"].items() if v["status"] == "EVALUATED_FAIL")
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=CHROME, headless=True)
            for name, title, pid, extra, waits, clicks, theme in SCREENS:
                extra = {k: ({"__UNAV__": un_uid, "__UNAV_T__": un_t, "__EXP__": exp_pol}.get(v, v) if isinstance(v, str) else v) for k, v in extra.items()}
                ctx, page = new_page(b, 1920, 1080, dsf=2, scheme=theme)
                u = url(pid, {"theme": theme, **extra})
                page.goto(u)
                settle(page, [] if clicks else waits, ms=2500 if not extra.get("play") else 20_000)
                for c in clicks:
                    page.get_by_role("button", name=c).click()
                    page.wait_for_timeout(500)
                if clicks:
                    settle(page, waits, ms=1500)
                stem = out_dir / name
                page.screenshot(path=str(stem.with_suffix(".png")), full_page=False)
                im = Image.open(stem.with_suffix(".png"))
                im.convert("RGB").save(stem.with_suffix(".jpg"), quality=92, subsampling=0, dpi=(300, 300))
                info = page.evaluate("() => ({clock: document.querySelector('.clock b')?.innerText, ctx: document.querySelector('.contextbar')?.innerText?.replace(/\\s+/g, ' ')})")
                manifest_append(man, dict(capture=name, title=title, file=rel(stem.with_suffix(".png")), jpeg=rel(stem.with_suffix(".jpg")), width_px=im.width, height_px=im.height,
                                          viewport_css="1920x1080", device_scale=2, theme=theme, page=pid, url_hash=u.split("/#", 1)[1], clicks=" > ".join(clicks),
                                          stratum=SCEN["stratum"], fleet_size=SCEN["n"], seed=SCEN["seed"], beta=SCEN["beta"], t_requested_s=extra.get("t", SCEN["t"]), clock_shown=info["clock"],
                                          context_bar=info["ctx"], uid=extra.get("uid", ""), policy=extra.get("policy", "default (Moving Average)"), console_errors=len(page._console),
                                          commit=git_state().get("commit"), sha256=sha256(stem.with_suffix(".png")), captured_utc=utc_now()))
                print(name, im.width, im.height, info["clock"], "console", len(page._console), flush=True)
                ctx.close()
            b.close()
    finally:
        srv.stop()


# ---------------------------------------------------------------- figures: element captures stacked, panel letters added in a margin
FIG_W, FIG_DSF, FIG_FS, FIG_CH = 1000, 4, 24, 240   # viewport (CSS px), device scale, UI font (CSS px), chart plot height in publication mode (CSS px)
FIG_LAB = 34                                     # left margin (CSS px) that carries the panel letters, so no letter covers captured content
# City operations map (owner request of 7 Dec 2026: a figure that shows the UAVs operating). Same scenario, at a simulated time with four UAVs
# in flight and no label hidden by the legend (chosen by reading the map at several times); the in-flight UAV V-11 is selected through the URL.
# The view is set only with the map's own controls: Fit to fleet, Zoom in until the scale is at most FLEET_MAX_MPP metres per CSS pixel
# (100-m scale bar), then drags of the map background that centre the stations and UAVs in the part of the map above the legend.
FLEET_T, FLEET_UID, FLEET_MAX_MPP = 790, "V-11", 0.66
MAP_SVG = ".citymap svg[role=application]"
MAP_MPP = """(svg) => {const s = document.querySelector(svg + ' .scalebar');
  return parseFloat(s.querySelector('text').textContent) / parseFloat(s.querySelector('line').getAttribute('x2'));}"""
MAP_CONTENT = """(svg) => {
  const s = document.querySelector(svg), m = s.getBoundingClientRect();
  const leg = document.querySelector('.map-legend').getBoundingClientRect();
  const rs = [...s.querySelectorAll('g.station rect, g.station text, g.uav circle.ring-bg, g.uav .uav-label')].map(e => e.getBoundingClientRect());
  const l = Math.min(...rs.map(r => r.left)), t = Math.min(...rs.map(r => r.top)), r = Math.max(...rs.map(r => r.right)), b = Math.max(...rs.map(r => r.bottom));
  return {cx: (l + r) / 2 - m.left, cy: (t + b) / 2 - m.top, w: r - l, h: b - t, W: m.width, usableH: leg.top - m.top, x: m.left, y: m.top};
}"""
MAP_FREE = """([svg, dx, dy]) => {
  const s = document.querySelector(svg), m = s.getBoundingClientRect();
  for (let sx = 40; sx < m.width - 40; sx += 15) for (let sy = 40; sy < m.height - 40; sy += 15) {
    const ex = sx + dx, ey = sy + dy;
    if (!(20 < ex && ex < m.width - 20 && 20 < ey && ey < m.height - 20)) continue;
    const e = document.elementFromPoint(m.left + sx, m.top + sy);
    if (e && e.closest('svg[role=application]') && !e.closest('.uav')) return [sx, sy];
  }
  return null;
}"""
MAP_CHECK = """(svg) => {
  // every UAV marker and label, station and destination label inside the map and clear of the legend and the map controls
  const R = r => ({l: r.left, t: r.top, r: r.right, b: r.bottom});
  const s = document.querySelector(svg), m = R(s.getBoundingClientRect());
  const covers = ['.map-legend', '.map-controls'].map(c => R(document.querySelector(c).getBoundingClientRect()));
  const inter = (a, b) => Math.max(0, Math.min(a.r, b.r) - Math.max(a.l, b.l)) * Math.max(0, Math.min(a.b, b.b) - Math.max(a.t, b.t));
  const els = [...s.querySelectorAll('g.station, g.uav circle.ring-bg, g.uav .uav-label, .dest-label')];
  const hidden = els.map(e => [e, R(e.getBoundingClientRect())]).filter(([e, a]) => a.l < m.l || a.r > m.r || a.t < m.t || a.b > m.b || covers.some(c => inter(a, c) > 4))
    .map(([e]) => e.closest('g.uav')?.getAttribute('aria-label') || e.textContent.slice(0, 20));
  return {hidden, uavs: s.querySelectorAll('g.uav').length, scale: s.querySelector('.scalebar text').textContent};
}"""


def place_map(page):
    """Set the map view with the user's controls; returns the actions, for the panel manifest."""
    acts = ["Fit to fleet"]
    page.get_by_role("button", name="Fit to fleet").click()
    page.wait_for_timeout(300)
    while page.evaluate(MAP_MPP, MAP_SVG) > FLEET_MAX_MPP:
        page.get_by_role("button", name="Zoom in").click()
        page.wait_for_timeout(200)
        acts.append("Zoom in")
    for _ in range(6):
        g = page.evaluate(MAP_CONTENT, MAP_SVG)
        dx, dy = g["W"] / 2 - g["cx"], g["usableH"] / 2 - g["cy"]
        if abs(dx) < 3 and abs(dy) < 3:
            break
        dx, dy = max(-300, min(300, dx)), max(-300, min(300, dy))
        st = page.evaluate(MAP_FREE, [MAP_SVG, dx, dy])
        assert st, "no free start point on the map background for the drag"
        page.mouse.move(g["x"] + st[0], g["y"] + st[1])
        page.mouse.down()
        for i in range(1, 9):
            page.mouse.move(g["x"] + st[0] + dx * i / 8, g["y"] + st[1] + dy * i / 8)
        page.mouse.up()
        page.wait_for_timeout(300)
        acts.append(f"drag map {dx:+.0f},{dy:+.0f} px")
    chk = page.evaluate(MAP_CHECK, MAP_SVG)
    assert not chk["hidden"] and chk["scale"] == "100 m", chk
    return acts


def element(page, sels, path):
    box = page.evaluate("""(sels) => {
      const rs = sels.map(s => document.querySelector(s).getBoundingClientRect());
      const x0 = Math.min(...rs.map(r => r.left)), y0 = Math.min(...rs.map(r => r.top));
      const x1 = Math.max(...rs.map(r => r.right)), y1 = Math.max(...rs.map(r => r.bottom));
      return {x: x0 + window.scrollX, y: y0 + window.scrollY, width: x1 - x0, height: y1 - y0};
    }""", sels)
    page.screenshot(path=str(path), clip=box, full_page=True)
    return box


def min_font(page, sel):
    return page.evaluate("""(sel) => {
      const root = document.querySelector(sel); let min = 1e9, txt = '';
      const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      while (w.nextNode()) { const t = w.currentNode; if (!t.textContent.trim()) continue; const el = t.parentElement; const cs = getComputedStyle(el);
        if (cs.display === 'none' || cs.visibility === 'hidden') continue; const b = el.getBoundingClientRect(); if (!b.width) continue;
        const px = parseFloat(cs.fontSize); if (px < min) {min = px; txt = t.textContent.trim().slice(0, 30);} }
      return {min_px: min, text: txt, width_css: root.getBoundingClientRect().width};
    }""", sel)


def stack(panels, out_png, letters=True):
    ims = [Image.open(p).convert("RGB") for p in panels]
    W = max(i.width for i in ims)
    gap = 12 * FIG_DSF
    lab = FIG_LAB * FIG_DSF if letters else 0
    H = sum(i.height for i in ims) + gap * (len(ims) - 1)
    canvas = Image.new("RGB", (W + lab, H), "white")
    y = 0
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 26 * FIG_DSF)
    except OSError:
        font = ImageFont.load_default()
    for k, im in enumerate(ims):
        canvas.paste(im, (lab, y))
        if letters:
            d.text((4 * FIG_DSF, y + 2 * FIG_DSF), "abcdef"[k], fill="black", font=font)
        y += im.height + gap
    canvas.save(out_png)
    eff = canvas.width / (TEXT_W_MM / 25.4)
    tif = Path(out_png).with_suffix(".tif")
    canvas.save(tif, compression="tiff_lzw", dpi=(round(eff), round(eff)))
    canvas.save(Path(out_png).with_suffix(".jpg"), quality=95, subsampling=0, dpi=(round(eff), round(eff)))
    return canvas.width, canvas.height, eff


def figures():
    FIGS.mkdir(parents=True, exist_ok=True)
    tmp = FIGS / "panels"
    tmp.mkdir(exist_ok=True)
    man = FIGS / "panel_manifest.csv"      # one row per captured panel; the figure-level manifest is written by pl_figmanifest.py
    man.unlink(missing_ok=True)
    srv = Server("premium")
    try:
        scen = httpx.get(BASE + "/api/sc/scenarios").json()
        exp_pol = next(k for k, v in scen["policies"].items() if v["status"] == "EVALUATED_FAIL")
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=CHROME, headless=True)
            rows = []

            def shot(name, pid, extra, sels, waits, clicks=(), act=None, over=None):
                ctx, page = new_page(b, FIG_W, 1400, dsf=FIG_DSF, scheme="light")
                u = url(pid, {"present": 1, "theme": "light", "nav": 0, "fs": FIG_FS, **extra}, **(over or {}))
                page.goto(u)
                settle(page, [] if clicks else waits, ms=2500)
                for c in clicks:
                    page.get_by_role("button", name=c).click()
                    page.wait_for_timeout(500)
                if clicks:
                    settle(page, waits, ms=1500)
                if act:
                    clicks = tuple(act(page))
                p = tmp / f"{name}.png"
                box = element(page, sels, p)
                mf = min(((min_font(page, s_), s_) for s_ in sels), key=lambda x: x[0]["min_px"])[0]
                # the API responses the captured page itself received (used for the captions; nothing is recomputed)
                api = {k: last_json(page, pat)[1] for k, pat in (("plan", r"/plan$"), ("budget", r"/budget\?"), ("forecast", r"/forecast\?"),
                                                                 ("frame", r"/api/sc/session$"))}
                write_json(tmp / f"{name}_api.json", api)
                info = page.evaluate("() => ({clock: document.querySelector('.clock b')?.innerText, ctx: document.querySelector('.contextbar')?.innerText?.replace(/\\s+/g, ' ')})")
                rows.append(dict(panel=name, file=rel(p), page=pid, url_hash=u.split("/#", 1)[1], selectors=" + ".join(sels), clicks=" > ".join(clicks),
                                 css_box=f"{box['width']:.0f}x{box['height']:.0f}", device_scale=FIG_DSF, ui_font_px=FIG_FS, min_font_css_px=mf["min_px"], min_font_text=mf["text"],
                                 clock_shown=info["clock"], context_bar=info["ctx"], console_errors=len(page._console), sha256=sha256(p)))
                print(name, box, mf, "console", len(page._console), flush=True)
                ctx.close()
                return p

            # City operations map with UAVs in flight (one panel, no letter), at its own simulated time
            fm_ = shot("figmapa_fleet", "fleet", {"uid": FLEET_UID}, [".map-card"], [MAP_SVG], act=place_map, over={"t": FLEET_T})
            wm, hm, effm = stack([fm_], FIGS / "SC_figmap_fleet_operations.png", letters=False)
            rows_map = [dict(figure="City operations map", file=rel(FIGS / "SC_figmap_fleet_operations.png"), width_px=wm, height_px=hm,
                             effective_dpi_at_130mm=round(effm))]
            # Fig. 9: (a) forecasting power and ground speed at the pinned origin, (b) cumulative energy against the 2-Wh local allowance and path length
            # at the latest origin (the context line of each panel states its own origin and age; they differ and are not synchronized)
            a = shot("fig9a_forecast", "forecast", {"uid": UID, "origin": ORIGIN_K, "charts": "power_w,speed_mps", "ch": FIG_CH}, [".lab-charts"], [".lab-charts svg"])
            bb = shot("fig9b_energy", "energy", {"uid": UID, "budget": 2, "ch": FIG_CH}, [".energy-charts"], [".energy-charts svg", ".e-table table"])
            w, h, eff = stack([a, bb], FIGS / "SC_fig9_forecasting_energy.png")
            rows_fig = rows_map + [dict(figure="Forecasting and energy", file=rel(FIGS / "SC_fig9_forecasting_energy.png"), width_px=w, height_px=h,
                                        effective_dpi_at_130mm=round(eff))]
            # Fig. 10: (a) recommended under the default, (b) deferred distant corridor, (c) the same nearby mission under the experimental policy
            d1 = shot("fig10a_recommended", "mission", {"eval": 1}, [".m-outcome"], [".m-outcome .outcome", ".m-cands .cand-list"])
            d2 = shot("fig10b_deferred", "mission", {}, [".m-outcome"], [".m-outcome .outcome"], ("Distant corridor (limitation case)", "Evaluate candidates"))
            d3 = shot("fig10c_experimental", "mission", {"eval": 1, "policy": exp_pol}, [".m-outcome"], [".m-outcome .outcome"])
            w2, h2, eff2 = stack([d1, d2, d3], FIGS / "SC_fig10_mission_evaluation.png")
            rows_fig.append(dict(figure="Mission evaluation", file=rel(FIGS / "SC_fig10_mission_evaluation.png"), width_px=w2, height_px=h2, effective_dpi_at_130mm=round(eff2)))
            b.close()
        for r in rows:
            manifest_append(man, {**r, "scenario": json.dumps(SCEN), "commit": git_state().get("commit"), "captured_utc": utc_now()})
        write_json(FIGS / "figures_summary.json", dict(created_utc=utc_now(), figures=rows_fig, panels=rows, scenario=SCEN, uid=UID, origin_k=ORIGIN_K, experimental_policy=exp_pol,
                                                      fleet_map=dict(t=FLEET_T, uid=FLEET_UID, max_m_per_css_px=FLEET_MAX_MPP),
                                                      viewport_css_width=FIG_W, device_scale=FIG_DSF, ui_font_px=FIG_FS, chart_height_css=FIG_CH,
                                                      letter_margin_css=FIG_LAB, text_width_mm=TEXT_W_MM, git=git_state()))
    finally:
        srv.stop()


if __name__ == "__main__":
    modes = {"validate": validate, "baseline": baseline, "screens": screens, "figures": figures}
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        raise SystemExit(__doc__)
    modes[sys.argv[1]]()
