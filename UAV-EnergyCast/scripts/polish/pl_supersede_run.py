"""Polish phase: set aside one EXP92 benchmark run so that it can be repeated, keeping every byte of it (no deletion).

    python -E -s -X utf8 scripts/polish/pl_supersede_run.py <variant> <run> "<reason>" [<load_start_utc>]

The run's row moves from <variant>/runs.jsonl to <variant>/superseded_runs.jsonl (with the reason, the time and a per-5-minute
profile of its server update times), and its raw files move to <variant>/raw/superseded/<run>_<utc>/. pl_performance.py then sees
the run as not done and repeats it. The optional <load_start_utc> (ISO time) splits the profile into before/after a known external
load, so the record shows where the run stopped being comparable.
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
E92 = PROJECT / "results" / "EXP92_premium_ui_performance"


def profile(ticks_path, load_start):
    t = [json.loads(x) for x in ticks_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    w = np.array([x["wall"] for x in t])
    u = np.array([x["update_ms"] for x in t])
    out = []
    for lo in range(0, int(w[-1] - w[0]) + 1, 300):
        m = (w - w[0] >= lo) & (w - w[0] < lo + 300)
        if m.sum():
            out.append(dict(window_start_utc=datetime.fromtimestamp(w[0] + lo, timezone.utc).isoformat(timespec="seconds"), ticks=int(m.sum()),
                            update_ms_p50=float(np.percentile(u[m], 50)), update_ms_p99=float(np.percentile(u[m], 99)),
                            update_ms_max=float(u[m].max()), ticks_over_20ms=int((u[m] > 20).sum())))
    split = None
    if load_start:
        ls = datetime.fromisoformat(load_start).timestamp()
        split = {}
        for name, m in (("before_load", w < ls), ("after_load", w >= ls)):
            if m.sum():
                split[name] = dict(ticks=int(m.sum()), update_ms_p50=float(np.percentile(u[m], 50)),
                                   update_ms_p99=float(np.percentile(u[m], 99)), update_ms_max=float(u[m].max()))
    return out, split


def main(variant, run, reason, load_start=None):
    out = E92 / variant
    rows_path = out / "runs.jsonl"
    lines = [x for x in rows_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    keep, moved = [], None
    for x in lines:
        r = json.loads(x)
        if r["run"] == run and moved is None:
            moved = r
        else:
            keep.append(x)
    if moved is None:
        raise SystemExit(f"{run} not in {rows_path}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_files = sorted((out / "raw").glob(f"{run}_*"))
    dest = out / "raw" / "superseded" / f"{run}_{stamp}"
    ticks = out / "raw" / f"{run}_server_ticks.jsonl"
    prof, split = profile(ticks, load_start) if ticks.exists() else (None, None)
    dest.mkdir(parents=True, exist_ok=False)
    for p in raw_files:
        shutil.move(str(p), str(dest / p.name))
    rec = dict(superseded_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), reason=reason, external_load_start_utc=load_start,
               raw_moved_to=str(dest.relative_to(PROJECT)).replace("\\", "/"), raw_files=[p.name for p in raw_files],
               server_update_profile_5min=prof, before_after_load=split, row=moved)
    with (out / "superseded_runs.jsonl").open("a", encoding="utf-8") as h:
        h.write(json.dumps(rec, default=float) + "\n")
    rows_path.write_text("\n".join(keep) + "\n", encoding="utf-8")
    print("superseded", variant, run, "->", rec["raw_moved_to"])
    print(json.dumps(split, indent=1))


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
