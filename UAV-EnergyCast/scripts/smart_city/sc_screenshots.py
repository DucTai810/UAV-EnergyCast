"""Publication screenshots of the Smart City application (directive section 13), captured from the running local application.

    sc_screenshots.py explore T [T ...]   print the fleet state of the capture scenario at simulated times T (to choose the moment)
    sc_screenshots.py screens            the 11 required screens + the limitation state, 1920 x 1080 CSS px at device scale 2
                                         (3840 x 2160 px), viewport captures; PNG (lossless original) and LZW TIFF
    sc_screenshots.py figures            focused manuscript figures A-C: element captures at device scale FIG_DSF (5) in presentation mode with a
                                         larger UI text size (?fs=), panels stacked without resampling, panel letters added
    sc_screenshots.py all                screens, then figures

Every capture starts a fresh browser tab on a fresh session of the committed application (production frontend build) served by
its own uvicorn process on 127.0.0.1:8031; nothing is mocked or redrawn. The server logs every update it sends during capture
(capture_server_ticks.jsonl), kept apart from the EXP84 measurements. The scenario, page URL, selected UAV, forecast origin,
policy, simulated time shown, application commit and image dimensions of every capture are written to
manuscript/figures/smart_city_final/screenshot_manifest.csv; the figures add rows to figure_manifest.csv (shared with
sc_figures.py). Animations are disabled (prefers-reduced-motion) so that a capture shows a settled state.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import _scpath  # noqa: F401
import httpx
import pandas as pd
import psutil
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from energycast_smartcity.common import PROJECT, RESULTS, RunLog, git_state, rel, sha256, utc_now, write_json

CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT = 8031
BASE = f"http://127.0.0.1:{PORT}"
OUT = PROJECT / "manuscript" / "figures" / "smart_city_final"
SCREENS = OUT / "screens"
CROPS = OUT / "crops"
LOGDIR = RESULTS / "EXP85_smart_city_application_validation" / "capture"
DIST = PROJECT / "web" / "smart_city" / "frontend" / "dist"
TEXT_W_MM = 130.0          # printed width of a full-width figure (JINT text width 130.7 mm)
PT_MM = 25.4 / 72

# ------------------------------------------------------------------ capture scenario (chosen with `explore`; recorded per capture)
# Chosen on 5 Dec 2026 from `explore 300 600 900 1200` (default seed and allowance level of the application): at t = 600 s the fleet shows
# every state class at once (available, en route/executing, returning, charging, warm-up, telemetry unavailable, offline), completed,
# reassigned and refused missions, and no reserve violation; t = 300 s has 11 UAVs offline, t = 900-1200 s most recordings have ended.
SCEN = dict(stratum="AMOVFLY_within", n=20, seed=2101, beta=0.6, t=600)
# UAV of the forecasting and energy pages, by a rule fixed before looking at any forecast: the one UAV executing a mission at t = 600 s.
UID = "V-10"
# Forecast origin on the forecasting pages: pinned 60 s before the UAV's current row (130 at t = 600 s), so that the full 60-s horizon of
# ground truth has been observed by the displayed time (truth appears only after it is observed; nothing from the future is shown).
ORIGIN_K = 70
FIG_N = 10             # fleet size of the focused Fleet Command Center figure (labels stay legible at print size)


def scen_params(extra=None, **over):
    s = {**SCEN, **over}
    missing = [k for k, v in s.items() if v is None]
    if missing:
        raise SystemExit(f"capture scenario not chosen yet: {missing} (run `explore` first)")
    p = {"stratum": s["stratum"], "n": s["n"], "seed": s["seed"], "beta": s["beta"], "t": s["t"], "play": 0}
    p.update(extra or {})
    return p


def url(page, params):
    return f"{BASE}/#/{page}?" + "&".join(f"{k}={v}" for k, v in params.items())


# ------------------------------------------------------------------ server
class Server:
    def __init__(self):
        if any(c.laddr and c.laddr.port == PORT and c.status == "LISTEN" for c in psutil.net_connections("tcp")):
            raise RuntimeError(f"port {PORT} already in use")
        LOGDIR.mkdir(parents=True, exist_ok=True)
        self.ticks = LOGDIR / "capture_server_ticks.jsonl"
        self.ticks.unlink(missing_ok=True)
        env = dict(os.environ, SC_PERF_LOG=str(self.ticks))
        self.err = open(LOGDIR / "capture_server.log", "w", encoding="utf-8")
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
                raise RuntimeError("server did not start")
            time.sleep(0.5)
        self.health = httpx.get(BASE + "/api/sc/health").json()
        self.scenarios = httpx.get(BASE + "/api/sc/scenarios").json()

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


def app_version():
    g = git_state()
    idx = DIST / "index.html"
    return dict(commit=g.get("commit"), dirty_files=len(g.get("dirty_files", [])),
                dist_index_sha256=sha256(idx)[:16] if idx.exists() else None,
                dist_built_utc=datetime.fromtimestamp(idx.stat().st_mtime, timezone.utc).isoformat(timespec="seconds") if idx.exists() else None)


# ------------------------------------------------------------------ explore
def explore(times):
    s = Server()
    try:
        d = s.scenarios["default"]
        print("default scenario:", d)
        print("policies:", {k: v["status"] for k, v in s.scenarios["policies"].items()})
        for t in times:
            body = dict(stratum=SCEN["stratum"], fleet_size=SCEN["n"], seed=SCEN["seed"] if SCEN["seed"] is not None else d["seed"],
                        beta=SCEN["beta"] if SCEN["beta"] is not None else d["beta"], t=t)
            f = httpx.post(BASE + "/api/sc/session", json=body, timeout=120).json()
            print(f"\n--- t = {f['t']} s  spec {f['spec']}  counts {f['counts']}  totals {f['totals']}")
            print("pending", [(r["id"], r["kind"], r.get("last_reason")) for r in f["pending"]])
            print("recent", [(r["id"], r["outcome"], r.get("uid")) for r in f["recent_decisions"][:6]])
            for u in f["uavs"]:
                fc = u.get("forecast") or {}
                print(f"  {u['uid']:7s} {u['state']:20s} k={u['k']:5d}/{u['rows']:5d} rem={u['remaining_wh']} allow={u['allowance_wh']} "
                      f"origin={fc.get('origin_k')} age={fc.get('age_s')} regime={fc.get('regime')} mission={(u.get('mission') or {}).get('id')}")
    finally:
        s.stop()


# ------------------------------------------------------------------ capture helpers
DOM_INFO = """() => {
  const q = s => document.querySelector(s);
  const kv = {};
  document.querySelectorAll('.kv').forEach(e => {const k = e.querySelector('span')?.innerText?.trim(); const v = e.querySelector('b')?.innerText?.trim(); if (k) kv[k] = v;});
  return {clock: q('.clock b')?.innerText ?? null, policy: q('.scenario-chip .policy')?.innerText ?? null,
          chip: q('.scenario-chip')?.innerText?.replace(/\\s+/g, ' ') ?? null, title: q('.topbar h1')?.innerText ?? null,
          decision: q('.decision-panel .decision')?.innerText?.replace(/\\s+/g, ' ')?.slice(0, 400) ?? null,
          origin: kv['Forecast origin'] ?? kv['Forecast origin / age'] ?? null, uav_select: q('.lab-controls select, .budget-controls select')?.value ?? null,
          errors: [...document.querySelectorAll('.error')].map(e => e.innerText)};
}"""

# smallest rendered text inside an element, in CSS px; SVG text is scaled by its screen transform (charts and map use viewBox)
MIN_FONT = """(sel) => {
  const root = document.querySelector(sel); if (!root) return null;
  const r0 = root.getBoundingClientRect(); let min = 1e9, minText = '', n = 0;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const t = walker.currentNode; if (!t.textContent.trim()) continue;
    const el = t.parentElement; const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none' || el.closest('[aria-hidden="true"]') && !el.closest('svg')) continue;
    const b = el.getBoundingClientRect(); if (b.width === 0 || b.height === 0 || b.bottom < r0.top || b.top > r0.bottom) continue;
    let px = parseFloat(cs.fontSize);
    if (el instanceof SVGElement && el.getScreenCTM) {const m = el.getScreenCTM(); if (m) px *= Math.hypot(m.a, m.b);}
    n++; if (px < min) {min = px; minText = t.textContent.trim().slice(0, 40);}
  }
  return {min_px: min, text: minText, nodes: n, css_width: r0.width, css_height: r0.height};
}"""


UNION_BOX = """(sels) => {
  const rs = sels.map(s => document.querySelector(s).getBoundingClientRect());
  const x0 = Math.min(...rs.map(r => r.left)), y0 = Math.min(...rs.map(r => r.top));
  const x1 = Math.max(...rs.map(r => r.right)), y1 = Math.max(...rs.map(r => r.bottom));
  return {x: x0 + window.scrollX, y: y0 + window.scrollY, width: x1 - x0, height: y1 - y0};
}"""


def settle(page, wait_for, extra_ms=1500):
    page.wait_for_selector(".topbar h1", timeout=120_000)
    page.wait_for_function("() => !document.querySelector('.loading')", timeout=120_000)
    for w in wait_for:
        page.wait_for_selector(w, timeout=120_000, state="visible")
    page.wait_for_timeout(extra_ms)


def save_png_tiff(png_bytes, stem: Path, print_w_mm):
    stem.parent.mkdir(parents=True, exist_ok=True)
    png = stem.with_suffix(".png")
    png.write_bytes(png_bytes)
    im = Image.open(png)
    eff_dpi = im.width / (print_w_mm / 25.4)           # effective resolution at the stated printed width (not a metadata upscale)
    tif = stem.with_suffix(".tif")
    im.convert("RGB").save(tif, compression="tiff_lzw", dpi=(round(eff_dpi), round(eff_dpi)))
    return png, tif, im.width, im.height, eff_dpi


# ------------------------------------------------------------------ the 11 required screens and the limitation state
def screen_list():
    near = {}            # the mission form defaults to the nearby-bridge preset; evaluation runs on load (?eval=1)
    return [  # name, title, page, extra URL params, element to scroll to the top (None = page top), selectors to wait for, actions, play seconds
        ("01_fleet_command_center", "Complete Fleet Command Center", "fleet", {}, None, [".map-panel svg", ".uav-list"], [], 0),
        ("02_interactive_map", "Interactive map with multiple virtual UAVs", "fleet", {"nav": 0, "uid": UID}, ".map-panel", [".map-panel svg"], [], 0),
        ("03_ai_forecasting_lab", "AI Forecasting Lab", "forecast", {"uid": UID, "origin": ORIGIN_K}, None, [".chart-grid svg"], [], 0),
        ("04_multi_horizon_forecasting", "Multi-horizon power and speed forecasting", "forecast", {"uid": UID, "origin": ORIGIN_K, "nav": 0}, ".lab-charts",
         [".chart-grid svg", ".lab-table table"], [], 0),
        ("05_energy_distance_integration", "Energy and distance integration", "energy", {"uid": UID}, None, [".energy-charts svg"], [], 0),
        ("06_local_energy_budget", "Local Energy-Budget Distance Estimation", "energy", {"uid": UID, "nav": 0, "budget": 2}, ".budget-cards",
         [".budget-cards table", ".energy-charts svg"], [], 0),
        ("07_mission_planning", "Mission planning", "mission", {"eval": 1, **near}, None, [".decision-panel .decision", ".cand-panel table"], [], 0),
        ("08_candidate_comparison", "Candidate UAV comparison and decision explanation", "mission", {"eval": 1, "nav": 0, **near}, ".decision-panel",
         [".decision-panel .decision", ".cand-panel table"], [], 0),
        ("08b_mission_rejection", "Limitation state: a distant corridor survey with no feasible UAV", "mission", {"nav": 0}, ".decision-panel",
         [".decision-panel .decision"], ["Distant corridor (limitation case)", "Evaluate candidates"], 0),
        ("09_charging_return_to_home", "Charging and Return-to-Home", "charging", {}, None, [".panel table"], [], 0),
        ("10_research_analytics", "Research Analytics", "analytics", {}, None, [".panel table"], [], 0),
        ("11_system_performance", "System Performance", "performance", {"play": 1}, None, [".panel table"], [], 25),
    ]


def capture_screens(pw, log):
    rows = []
    b = pw.chromium.launch(executable_path=CHROME, headless=True)
    try:
        for name, title, pg, extra, scroll, waits, clicks, play_s in screen_list():
            ctx = b.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=2, reduced_motion="reduce", color_scheme="dark")
            page = ctx.new_page()
            console = []
            page.on("console", lambda m: console.append(f"{m.type}: {m.text[:200]}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: console.append(f"pageerror: {str(e)[:200]}"))
            params = scen_params(extra)
            u = url(pg, params)
            page.goto(u)
            settle(page, [] if clicks else waits)        # a click flow waits for its result only after the clicks
            for c in clicks:
                page.get_by_role("button", name=c).click()
                page.wait_for_timeout(400)
            if clicks:
                settle(page, waits)
            if play_s:
                page.wait_for_timeout(play_s * 1000)
            if scroll:
                page.eval_on_selector(scroll, "e => window.scrollTo(0, e.getBoundingClientRect().top + window.scrollY - (document.querySelector('.topbar')?.getBoundingClientRect().height ?? 0) - 12)")
                page.wait_for_timeout(600)
            info = page.evaluate(DOM_INFO)
            png, tif, w, h, dpi = save_png_tiff(page.screenshot(), SCREENS / name, TEXT_W_MM)
            crop = None
            if scroll:
                CROPS.mkdir(parents=True, exist_ok=True)
                crop = CROPS / f"{name}_crop.png"
                page.locator(scroll).screenshot(path=str(crop))
            rows.append(dict(capture=name, title=title, kind="screen", file=rel(png), tiff=rel(tif), crop=rel(crop) if crop else "", width_px=w, height_px=h,
                             viewport_css="1920x1080", device_scale=2, effective_dpi_at_130mm=round(dpi), page=pg, url_hash=u.split("/#", 1)[1],
                             stratum=params["stratum"], fleet_size=params["n"], seed=params["seed"], beta=params["beta"], t_requested_s=params["t"],
                             playing=bool(params["play"]), clicks=" > ".join(clicks), uid=params.get("uid", ""), sim_time_shown=info["clock"],
                             policy_shown=info["policy"], forecast_origin_shown=info["origin"] or "", decision_shown=info["decision"] or "",
                             ui_errors=" | ".join(info["errors"]), console=" | ".join(console), sha256=sha256(png), captured_utc=utc_now()))
            log.note(f"{name}: {w}x{h}, t={info['clock']}, policy={info['policy']}, console={len(console)}")
            ctx.close()
    finally:
        b.close()
    return rows


# ------------------------------------------------------------------ focused figures A-C
FIG_VIEW = dict(width=820, height=4000)       # CSS px; nav collapsed, single-column layout (the 1280-px breakpoint); tall enough that no
                                              # element capture scrolls (a scrolled capture would stitch the sticky top bar into the image)
FIG_FS = 20                                    # UI text size (px) for the figures; data and layout logic unchanged
FIG_DSF = 5                                    # native rendering at 5 device pixels per CSS px: 820 CSS px -> 3,520 px -> 688 dpi at
                                              # 130 mm, above the 600 dpi JINT asks of combination artwork (screenshots with lettering);
                                              # the layout in CSS px, and so the printed text size, is unchanged from device scale 4
MIN_DPI = 600                                  # JINT minimum for combination artwork
FIG_THEME = "light"                            # the application's light theme for print (the full screens keep the dark default)


def letter_font(px):
    for f in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            continue
    return ImageFont.load_default()


def stack(panels, out_png, letters=True):
    """Stack element captures vertically (same width, no resampling) with bold panel letters in a white margin above each."""
    ims = [Image.open(p).convert("RGB") for p in panels]
    w = max(i.width for i in ims)
    lab_h = int(w * 0.028) if letters and len(ims) > 1 else 0     # panel letter about 8 pt bold at the printed width
    gap = int(w * 0.012)
    H = sum(i.height + lab_h for i in ims) + gap * (len(ims) - 1)
    canvas = Image.new("RGB", (w, H), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    f = letter_font(int(lab_h * 0.8)) if lab_h else None
    for k, im in enumerate(ims):
        if lab_h:
            d.text((0, y + int(lab_h * 0.05)), f"({'abcdefgh'[k]})", fill="black", font=f)
            y += lab_h
        canvas.paste(im, (0, y))
        y += im.height + gap
    canvas.save(out_png, optimize=True)
    return canvas.size


def figure_specs():
    return [  # id, file stem, title, panels: (page, extra params, element selector, waits, clicks)
        ("A", "SC_fig_A_fleet_command", "Smart City Fleet Command Center",
         [("fleet", {"n": FIG_N}, ".fleet-grid > .tiles", [".map-panel svg"], []),
          ("fleet", {"n": FIG_N}, ".map-panel", [".map-panel svg"], [])]),
        ("B", "SC_fig_B_forecasting", "AI forecasting and local energy-budget distance",
         [("forecast", {"uid": UID, "origin": ORIGIN_K}, [".lab-charts > .legend", ".chart-grid > .panel:nth-child(1)", ".chart-grid > .panel:nth-child(2)"],
           [".chart-grid svg"], []),
          ("energy", {"uid": UID, "budget": 2}, ".budget-cards", [".budget-cards table"], [])]),
        ("C", "SC_fig_C_mission_evaluation", "Reliability-aware mission evaluation",
         [("mission", {"eval": 1, "policy": "RiskAware_Selected"}, ".decision-panel", [".decision-panel .decision"], []),
          ("mission", {"eval": 1, "policy": "RiskAware_Selected"}, ".cand-panel", [".cand-list"], []),
          ("mission", {"policy": "RiskAware_Selected"}, ".decision-panel", [".decision-panel .decision"],
           ["Distant corridor (limitation case)", "Evaluate candidates"])]),
    ]


def capture_figures(pw, log):
    rows, shots = [], []
    b = pw.chromium.launch(executable_path=CHROME, headless=True)
    try:
        for fid, stem, title, panels in figure_specs():
            files, fonts, infos = [], [], []
            for k, (pg, extra, sel, waits, clicks) in enumerate(panels):
                ctx = b.new_context(viewport=FIG_VIEW, device_scale_factor=FIG_DSF, reduced_motion="reduce", color_scheme=FIG_THEME)
                page = ctx.new_page()
                console = []
                page.on("console", lambda m: console.append(f"{m.type}: {m.text[:200]}") if m.type in ("error", "warning") else None)
                params = scen_params({"present": 1, "nav": 0, "fs": FIG_FS, "theme": FIG_THEME, **extra})
                u = url(pg, params)
                page.goto(u)
                settle(page, [] if clicks else waits)        # a click flow waits for its result only after the clicks
                for c in clicks:
                    page.get_by_role("button", name=c).click()
                    page.wait_for_timeout(400)
                if clicks:
                    settle(page, waits)
                info = page.evaluate(DOM_INFO)
                f = CROPS / f"{stem}_panel{k + 1}.png"
                CROPS.mkdir(parents=True, exist_ok=True)
                if isinstance(sel, list):          # several elements: the page cropped to their union (exact pixels, no resampling)
                    ms = [page.evaluate(MIN_FONT, x) for x in sel]
                    mf = min(ms, key=lambda x: x["min_px"])
                    box = page.evaluate(UNION_BOX, sel)
                    mf = dict(mf, css_width=box["width"])
                    page.screenshot(path=str(f), clip=box)
                    sel = " + ".join(sel)
                else:
                    mf = page.evaluate(MIN_FONT, sel)
                    page.locator(sel).screenshot(path=str(f))
                files.append(f)
                fonts.append(mf)
                infos.append(info)
                shots.append(dict(capture=f"{stem}_panel{k + 1}", title=f"{title}, panel {k + 1}", kind="figure panel", file=rel(f), tiff="", crop="",
                                  width_px=Image.open(f).width, height_px=Image.open(f).height, viewport_css=f"{FIG_VIEW['width']}x{FIG_VIEW['height']}",
                                  device_scale=FIG_DSF, effective_dpi_at_130mm="", page=pg, url_hash=u.split("/#", 1)[1], stratum=params["stratum"],
                                  fleet_size=params["n"], seed=params["seed"], beta=params["beta"], t_requested_s=params["t"], playing=False,
                                  clicks=" > ".join(clicks), uid=params.get("uid", ""), sim_time_shown=info["clock"], policy_shown=info["policy"],
                                  forecast_origin_shown=info["origin"] or "", decision_shown=info["decision"] or "", ui_errors=" | ".join(info["errors"]),
                                  console=" | ".join(console), sha256=sha256(f), captured_utc=utc_now()))
                ctx.close()
            out = OUT / f"{stem}.png"
            W, H = stack(files, out)
            css_w = max(m["css_width"] for m in fonts)
            min_px = min(m["min_px"] for m in fonts)
            min_pt = min_px * (TEXT_W_MM / css_w) / PT_MM
            body_pt = FIG_FS * (TEXT_W_MM / css_w) / PT_MM
            h_mm = TEXT_W_MM * H / W
            tif = out.with_suffix(".tif")
            Image.open(out).convert("RGB").save(tif, compression="tiff_lzw", dpi=(round(W / (TEXT_W_MM / 25.4)),) * 2)
            rows.append(dict(id=fid, figure=stem, file=out.name, title=title, width_px=W, height_px=H, width_mm=TEXT_W_MM, height_mm=round(h_mm, 1),
                             effective_dpi=round(W / (TEXT_W_MM / 25.4)), min_font_pt=round(min_pt, 2), body_font_pt=round(body_pt, 2),
                             min_font_text=" | ".join(m["text"] for m in fonts), panels=len(files), infos=infos))
            log.note(f"{stem}: {W}x{H} px -> {TEXT_W_MM:.0f} x {h_mm:.0f} mm, {W / (TEXT_W_MM / 25.4):.0f} dpi, min text {min_pt:.1f} pt, body {body_pt:.1f} pt")
    finally:
        b.close()
    return rows, shots


def clock_s(clock):
    """The application's mm:ss clock as seconds (the figures state seconds, not a clock reading)."""
    m, s = str(clock).split(":")
    return int(m) * 60 + int(s)


def caption(fid, r, scen):
    i = r["infos"]
    common = (f"{scen['stratum'].split('_')[0]} test recordings replayed as virtual UAVs (seed {scen['seed']}, allowance level "
              f"$\\beta={scen['beta']}$), simulated time {clock_s(i[0]['clock'])}~s; screenshots of the local research prototype in presentation mode, "
              f"captured in a browser from the running application (light theme). Advisory research prototype on recorded telemetry and synthetic missions")
    if fid == "A":
        return (f"Fleet Command Center with {FIG_N} virtual UAVs: (a) fleet counters; (b) city operations map, framed on the area in use, "
                f"with charging stations and their occupancy, UAV states, the remaining simulated allowance of each UAV as a ring and the "
                f"routes of active missions; UAVs on the ground are drawn in a row beside their station, and the city layout is synthetic. "
                f"{common}")
    if fid == "B":
        return (f"Forecasting and local energy-budget distance for UAV {UID}: (a) observed power and ground speed before a forecast origin "
                f"pinned 60~s before the displayed time, the 1--60-s forecasts issued at that origin, and the true values observed since "
                f"(the application shows a true value only once it has been observed); (b) the local energy-budget distance of each method "
                f"for a declared budget of 2~Wh from the latest origin at the displayed time, with the Power-CS energy interval. {common}")
    d3 = (i[2].get("decision") or "") if len(i) > 2 else ""
    how = "the decision is deferred" if d3.startswith("Defer") else "no candidate is feasible" if "No feasible" in d3 else "no UAV is recommended"
    return (f"Reliability-aware mission evaluation with the risk-aware, reliability-selected policy (a research comparison that did not "
            f"meet the frozen mission criteria; the application default is the moving-average policy): (a) the advisory decision for a "
            f"nearby bridge inspection; (b) the available candidate UAVs with forecast power and ground speed, risk factor, mission energy, "
            f"energy margin after the reserve and whether the plan lies within the validated 60-s horizon, with the unavailable UAVs "
            f"listed below; (c) a distant corridor survey for which no UAV is recommended ({how}). {common}")


def write_manifests(screen_rows, fig_rows):
    OUT.mkdir(parents=True, exist_ok=True)
    av = app_version()
    sm = OUT / "screenshot_manifest.csv"
    new = pd.DataFrame(screen_rows)
    for k, v in av.items():
        new[f"app_{k}"] = v
    if sm.exists():
        old = pd.read_csv(sm)
        old = old[~old.capture.isin(new.capture)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values("capture").to_csv(sm, index=False)
    if fig_rows:
        man = OUT / "figure_manifest.csv"
        old = pd.read_csv(man) if man.exists() else pd.DataFrame()
        fr = []
        for r in fig_rows:
            cap = caption(r["id"], r, SCEN)
            assert cap[-1:] not in ".,;:"
            fr.append(dict(figure=r["figure"], file=r["file"], title=r["title"], kind="screenshot", status="CAPTURED", origin=rel(Path(__file__)),
                           note=f"{r['panels']} element captures at device scale {FIG_DSF}, {r['width_px']}x{r['height_px']} px, {r['effective_dpi']} dpi "
                                f"at {TEXT_W_MM:.0f} mm; smallest text {r['min_font_pt']} pt ({r['min_font_text']}), body text {r['body_font_pt']} pt",
                           caption=cap, width_mm=r["width_mm"], height_mm=r["height_mm"], jint_size_ok=r["height_mm"] <= 234 and r["min_font_pt"] >= 7.0 and r["effective_dpi"] >= MIN_DPI,
                           min_font_pt=r["min_font_pt"], sources=rel(sm), source_sha256=sha256(sm)[:16], created_utc=utc_now()))
        fr = pd.DataFrame(fr)
        if len(old):
            old = old[~old.figure.isin(fr.figure)]
        pd.concat([old, fr], ignore_index=True).to_csv(man, index=False)
    write_json(LOGDIR / "capture_record.json", dict(scenario=SCEN, uid=UID, forecast_origin_k=ORIGIN_K, figure_fleet_size=FIG_N, figure_viewport=FIG_VIEW, figure_ui_font_px=FIG_FS, figure_theme=FIG_THEME,
                                                     figure_device_scale=FIG_DSF, app_version=av, screens=len(screen_rows), figures=len(fig_rows),
                                                     figures_detail=[{k: v for k, v in r.items() if k != "infos"} for r in fig_rows], written_utc=utc_now()))


def main(argv):
    what = argv[0] if argv else "all"
    if what == "explore":
        explore([int(x) for x in argv[1:]] or [120, 240, 360])
        return
    log = RunLog(f"sc_screenshots-{what}", Path(__file__))
    log.note = lambda m: print(f"{utc_now()} {m}", flush=True)
    s = Server()
    try:
        log.note(f"server up; health {json.dumps(s.health)[:300]}")
        with sync_playwright() as pw:
            screen_rows, fig_rows = [], []
            if what in ("screens", "all"):
                screen_rows += capture_screens(pw, log)
            if what in ("figures", "all"):
                f, shots = capture_figures(pw, log)
                fig_rows += f
                screen_rows += shots
        write_manifests(screen_rows, fig_rows)
        log.close("completed", rel(OUT), note=f"{len(screen_rows)} captures, {len(fig_rows)} figures")
    except Exception as e:
        log.close("failed", note=repr(e)[:300])
        raise
    finally:
        s.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
