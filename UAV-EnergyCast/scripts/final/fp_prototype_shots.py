"""Panel-level screenshots of the running local prototype for the final manuscript (directive section 17: 2-3 legible screenshots).

The prototype (web/v6, unchanged) is started exactly as in the EXP67 application QA (fresh uvicorn process, optimised service) and
replayed (browser viewport 2000 x 1000 CSS px, so that the candidate table is not clipped) on held-out AMOVFLY recordings with 20 virtual UAVs, a 20-Wh simulated budget and origin 150 s, then played for 8 s.
Each screenshot is one interface panel (section.panel, located by its heading), captured at device scale factor 2 so that text
stays legible at print width. Panels are chosen, not edited: no pixel is altered. Whole-page screenshots of the same run are
not taken; the EXP67 screenshots stay the record of the full pages.
Outputs: figures/final/prototype/<name>.png and prototype_shots.json (origin, fleet size, sha256 of every file).
Usage: python scripts/final/fp_prototype_shots.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v6"))
import _fppath  # noqa: E402,F401
import _v6path  # noqa: E402,F401
from exp67_benchmark import CHROME, Server  # noqa: E402  (unchanged V6 benchmark helpers)
from playwright.sync_api import sync_playwright  # noqa: E402

from energycast_final.common import PROJECT, sha256, utc_now, write_json  # noqa: E402

OUT = PROJECT / "figures" / "final" / "prototype"
FLEET, ORIGIN, DATASET, BUDGET = 20, 150, "AMOVFLY", 20
PANELS = [("v6command", "fleet_map", "Fleet map (schematic)"),
          ("v6command", "fleet_table", "Fleet energy states"),
          ("v6regime", "regime_timeline", "Proxy regime over the displayed history"),
          ("v6missions", "mission_create", "Create a mission"),
          ("v6missions", "candidate_evaluation", "Candidate evaluation"),
          ("v6range", "range_cards", "Conditional remaining distance")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    srv = Server("final_shots").start()
    try:
        srv.warmup(FLEET)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)
            page = browser.new_context(viewport=dict(width=2000, height=1000), device_scale_factor=2).new_page()
            page.goto(f"{srv.url}/#v6command", wait_until="domcontentloaded")
            page.wait_for_function("()=>window.__energycastV6Bench && window.__energycastV6Bench.state().connected && window.__energycastV6 && "
                                   "window.__energycastV6.fleet && window.__energycastV6.detail", timeout=180000, polling=500)
            page.get_by_label("V6 fleet size", exact=True).select_option(str(FLEET))
            page.wait_for_function(f"()=>window.__energycastV6.fleet.agents.length==={FLEET}", timeout=120000, polling=200)
            page.get_by_label("V6 budget", exact=True).select_option(str(BUDGET))
            page.wait_for_function(f"()=>window.__energycastV6.detail && window.__energycastV6.detail.simulated_budget && "
                                   f"window.__energycastV6.detail.simulated_budget.initial_wh==={BUDGET}", timeout=120000, polling=200)
            page.get_by_label("V6 origin", exact=True).fill(str(ORIGIN))
            page.wait_for_function("(o)=>window.__energycastV6.msg && window.__energycastV6.msg.origin_s===o && window.__energycastV6.detail.origin_s===o "
                                   "&& !window.__energycastV6Bench.state().pending", arg=ORIGIN, timeout=120000, polling=200)
            page.get_by_role("button", name="Play", exact=True).click()
            page.wait_for_timeout(8000)
            page.get_by_role("button", name="Pause", exact=True).click()
            page.wait_for_function("()=>!window.__energycastV6Bench.state().pending", timeout=60000, polling=200)
            page.wait_for_timeout(800)
            origin = page.evaluate("window.__energycastV6.msg.origin_s")
            for view, name, title in PANELS:
                page.evaluate(f"location.hash='#{view}'")
                page.wait_for_function(f"()=>location.hash==='#{view}'", timeout=10000)
                page.wait_for_timeout(1500)
                loc = page.locator("section.panel", has=page.locator("h2", has_text=title)).first
                if not loc.count():
                    rows.append(dict(name=name, view=view, title=title, status="NOT_FOUND"))
                    continue
                path = OUT / f"{name}.png"
                loc.screenshot(path=str(path))
                rows.append(dict(name=name, view=view, title=title, status="CREATED", file=path.name, sha256=sha256(path)))
                print("captured", name, flush=True)
            browser.close()
    finally:
        srv.stop()
    write_json(OUT / "prototype_shots.json", dict(created_utc=utc_now(), app="web.v6.backend.app:app (unchanged)", dataset=DATASET, fleet=FLEET,
                                                  budget_wh=BUDGET, origin_s=origin, device_scale_factor=2, panels=rows))


if __name__ == "__main__":
    main()
