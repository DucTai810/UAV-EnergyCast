"""Polish phase: matched end-to-end performance of the classic and the premium frontend (directive section 5). Results: EXP92.

    python -E -s -X utf8 scripts/polish/pl_performance.py <variant> <set>
        variant  classic (interface before the redesign) | premium (redesigned interface)
        set      short    request-response, WebSocket and browser runs at 1, 5, 10 and 20 virtual UAVs (120 s each), plus the
                          WebSocket headroom runs at 0.5-s and 0.2-s intervals
                 paced    browser runs of 5, 15 and 30 min at 20 UAVs
                 inference  in-process re-run of all frozen models for every forecastable UAV at each update (frontend-independent)
                 <run>    one run by name (rr_n05, br_n20, paced_15min, ...)

Matched comparison: the run functions, the scenario (AMOVFLY within-domain, seed 2101, beta 0.6, start at t = 600 s), warm-up,
durations, viewport and every summary definition are those of scripts/smart_city/exp84_performance.py and its frozen protocol
configs/smart_city/EXP84_performance_protocol.json, imported unchanged. Only three things differ: the output folder, the port
(8040), and the frontend the backend serves (SC_FRONTEND=classic|premium; the API and its values are identical). Every run starts
a fresh server process; finished runs are kept in runs.jsonl and skipped on resume. The EXP84 run log is not written.
Output: results/EXP92_premium_ui_performance/<variant>/ (runs.jsonl, all_runs.csv, api_summary.csv, browser_summary.csv,
paced_summary.csv, headroom_summary.csv, summary.json, raw/).
"""
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "smart_city"))
import exp84_performance as E  # noqa: E402  (importing runs nothing)
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
from energycast_smartcity.common import environment, git_state, rel, sha256, utc_now, write_json  # noqa: E402

VARIANTS = ("classic", "premium")


def configure(variant):
    if variant not in VARIANTS:
        raise SystemExit(f"variant must be one of {VARIANTS}")
    dist = PROJECT / "web" / "smart_city" / ("frontend" if variant == "classic" else "frontend_premium") / "dist"
    if not (dist / "index.html").exists():
        raise SystemExit(f"{rel(dist)} is not built")
    os.environ["SC_FRONTEND"] = variant          # inherited by every server process E.Server starts
    E.OUT = PROJECT / "results" / "EXP92_premium_ui_performance" / variant
    E.RAW = E.OUT / "raw"
    E.RAW.mkdir(parents=True, exist_ok=True)
    E.PORT = 8040
    E.BASE = f"http://127.0.0.1:{E.PORT}"
    return dist


def plan(which):
    C = E.CFG
    p = []
    if which == "short" or which.startswith(("rr_", "ws_", "br_")):
        for n in C["fleet_sizes"]:
            p += [(f"rr_n{n:02d}", lambda n=n: E.run_request_response(n)),
                  (f"ws_n{n:02d}", lambda n=n: E.run_ws(n, 1.0, C["runs"]["websocket"]["duration_s"], f"ws_n{n:02d}")),
                  (f"br_n{n:02d}", lambda n=n: E.run_browser(n, C["runs"]["browser"]["duration_s"], f"br_n{n:02d}"))]
        for iv in C["runs"]["headroom"]["interval_s"]:
            name = f"ws_headroom_{str(iv).replace('.', 'p')}s"
            p.append((name, lambda iv=iv, name=name: E.run_ws(C["runs"]["headroom"]["fleet_size"], iv, C["runs"]["headroom"]["duration_s"], name)))
    if which == "paced" or which.startswith("paced_"):
        for m in C["runs"]["paced"]["durations_min"]:
            p.append((f"paced_{m:02d}min", lambda m=m: E.run_browser(C["runs"]["paced"]["fleet_size"], 60 * m, f"paced_{m:02d}min", paced=True)))
    if which.startswith(("rr_", "ws_", "br_", "paced_")):
        p = [x for x in p if x[0] == which]
    return p


def main(variant, which):
    dist = configure(variant)
    rows_path = E.OUT / "runs.jsonl"
    done = {}
    if rows_path.exists():
        for x in rows_path.read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                done[r["run"]] = r
    t0 = time.time()
    for name, fn in plan(which):
        if name in done:
            print("skip (done)", name, flush=True)
            continue
        print(utc_now(), variant, "start", name, flush=True)
        r = fn()
        r.update(utc_end=utc_now(), frontend=variant)
        done[name] = r
        with rows_path.open("a", encoding="utf-8") as h:
            h.write(json.dumps(r, default=float) + "\n")
        print(utc_now(), "done", name, {k: r.get(k) for k in ("server_update_ms_p50", "server_update_ms_p99", "pipeline_ms_p99",
                                                           "browser_freshness_ms_p50", "browser_freshness_ms_p95", "deadline_misses",
                                                           "roundtrip_ms_p50")}, flush=True)
    if which == "inference":
        pd.DataFrame(E.run_online_inference()).to_csv(E.OUT / "online_inference.csv", index=False)
    rows = list(done.values())
    if rows:
        E.write_tables(rows)
    dist_files = sorted(p for p in dist.rglob("*") if p.is_file())
    write_json(E.OUT / "summary.json", dict(
        created_utc=utc_now(), variant=variant, frontend_dist=rel(dist),
        frontend_dist_sha256={rel(p): sha256(p) for p in dist_files},
        protocol=rel(E.CFG_PATH), protocol_sha256=sha256(E.CFG_PATH), port=E.PORT, runs=sorted(done),
        evaluation=E.evaluate(rows) if rows else None, environment=environment(), git=git_state(),
        host=dict(cpu=psutil.cpu_count(logical=False), logical=psutil.cpu_count(), ram_gb=psutil.virtual_memory().total / 2**30),
        seconds_this_invocation=time.time() - t0))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
