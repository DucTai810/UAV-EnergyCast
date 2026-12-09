"""R1 (directive of completion, 9 Dec 2026, item A1): where the EXP77 audit table differs. Diagnostic run after the rerun of
scripts/r1/r1_31_exp77_rerun.py, whose decision (results/R1_exp77_rerun/decision.json: not_reproduced) stands unchanged.

That rerun matched four of the five output files at both commits and recorded, for controlled_audit.csv.gz, only the number of
differing cells, the first difference (column decision_ms_p50) and the largest difference. This script repeats the same run
at the same two commits, with the same inputs, environment, input checks and worktree procedure (the functions of r1_31), and
compares the audit table column by column with the stored file. It also compares the other four files again.

Wall-clock columns, fixed here before the run: decision_ms_p50 and decision_ms_p95, the median and 95th percentile of the time
each policy decision took, measured with time.perf_counter() in src/energycast_smartcity/policies.py; no other column of the
audit table is a wall-clock measurement (sim_seconds is simulated time). Result per commit:
  reproduced_except_wall_clock  every column other than the two wall-clock columns equal at the stored precision, and the
                                other four files equal as in r1_31;
  differs_beyond_wall_clock     any other column or file differs (then the work stops: rule R10).

Written: results/R1_exp77_audit_columns/ (new folder): columns.csv (one row per commit and audit column), files.csv (the other
four files), record.json (environment, inputs, runs, result). Nothing else in results/ changes; the worktrees are removed.

Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_32_exp77_audit_columns.py <WORKSPACE>/tmp_r1_exp77_columns
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_31_exp77_rerun as R  # noqa: E402

OUT = R.PROJECT / "results/R1_exp77_audit_columns"
AUDIT = "controlled_audit.csv.gz"
WALL_CLOCK = ("decision_ms_p50", "decision_ms_p95")


def columns(stored: bytes, rerun: bytes, commit: str) -> list[dict]:
    a = list(csv.reader(io.StringIO(gzip.decompress(stored).decode("utf-8"))))
    b = list(csv.reader(io.StringIO(gzip.decompress(rerun).decode("utf-8"))))
    assert a[0] == b[0] and len(a) == len(b), "header or row count differs"
    rows = []
    for j, col in enumerate(a[0]):
        diff, mx, first = 0, 0.0, ""
        for i in range(1, len(a)):
            ok, d = R.same_value(a[i][j], b[i][j])
            if d is not None:
                mx = max(mx, d)
            if not ok:
                diff += 1
                first = first or f"row {i}: stored {a[i][j]}, rerun {b[i][j]}"
        rows.append(dict(commit=commit, column=col, wall_clock=col in WALL_CLOCK, rows=len(a) - 1, cells_differing=diff,
                         max_abs_difference=mx, first_difference=first))
    return rows


def run(commit: str, tmp: Path, rule: dict, stored_record: dict, inputs: list[str]) -> tuple[dict, list, list]:
    wt = tmp / f"wt_{commit}"
    assert not wt.exists(), f"{wt} exists"
    R.git("worktree", "add", "--detach", str(wt), commit)
    try:
        proj = wt / "UAV-EnergyCast"
        res = dict(commit=commit, worktree_head=R.git("rev-parse", "HEAD", cwd=wt))
        res["copies"] = R.copy_missing(inputs, wt)
        exp66 = proj / "results/EXP66_robust_mission_decisions/mission_decisions.csv.gz"
        res["exp66_input_sha256_as_recorded"] = R.sha(exp66.read_bytes()) == stored_record["original_sha256"]
        out_dir = proj / "results/EXP77_mission_simulator_correction"
        res["outputs_present_before_run"] = [f for f in rule["outputs_compared"] if (out_dir / f).exists()]
        res["module_probe"] = R.module_probe(proj, wt)
        if not res["exp66_input_sha256_as_recorded"] or res["outputs_present_before_run"] or not res["module_probe"]["ok"]:
            res["exit_code"] = None
            return res, [], []
        cmd = [sys.executable, "-E", "-s", "-X", "utf8", R.SCRIPT]
        res["command"] = " ".join([Path(sys.executable).relative_to(R.PROJECT).as_posix(), *cmd[1:]])
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=proj, capture_output=True, text=True, timeout=R.TIMEOUT_S)
        res["seconds"], res["exit_code"] = round(time.perf_counter() - t0, 1), p.returncode
        (tmp / f"run_{commit}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        if p.returncode != 0:
            return res, [], []
        cols = columns((R.STORED / AUDIT).read_bytes(), (out_dir / AUDIT).read_bytes(), commit)
        files = []
        for f in rule["outputs_compared"]:
            if f == AUDIT:
                continue
            a, b = (R.STORED / f).read_bytes(), (out_dir / f).read_bytes()
            row = dict(commit=commit, file=f)
            if f.endswith(".json"):
                row.update(R.compare_record(a, b))
            else:
                if f.endswith(".gz"):
                    a, b = gzip.decompress(a), gzip.decompress(b)
                row.update(R.compare_csv(a, b))
            files.append(row)
        return res, cols, files
    finally:
        R.git("worktree", "remove", "--force", str(wt))


def main() -> None:
    tmp = Path(sys.argv[1]).resolve()
    assert R.JOURNAL != tmp and R.JOURNAL not in tmp.parents, "the temporary folder must lie outside the repository"
    assert not OUT.exists(), f"{OUT} exists; results are written once"
    tmp.mkdir(parents=True, exist_ok=True)
    rule = json.loads(R.RULE.read_bytes())
    stored_record = json.loads((R.STORED / "controlled_comparison_record.json").read_bytes())
    start = (datetime.fromisoformat(stored_record["created_utc"]) - timedelta(seconds=stored_record["seconds"])).timestamp()
    inputs, info = R.ignored_inputs(start)
    rec = dict(created_utc=R.utc(), script="UAV-EnergyCast/scripts/r1/r1_32_exp77_audit_columns.py",
               repository_head=R.git("rev-parse", "HEAD"), wall_clock_columns=list(WALL_CLOCK),
               decision_of_r1_31=json.loads((R.OUT / "decision.json").read_bytes())["outcome"],
               environment=dict(python=sys.version.split()[0], libraries={n: R.importlib.metadata.version(n) for n in R.LIBS}),
               input_checks=dict(forecast_store=R.store_check(), ignored_inputs=info), runs=[])
    cols, files = [], []
    if not rec["input_checks"]["forecast_store"]["differing_or_missing"]:
        for commit in rule["commits"]:
            r, c, f = run(commit, tmp, rule, stored_record, inputs)
            rec["runs"].append(r)
            cols += c
            files += f
            print(commit, r.get("exit_code"), r.get("seconds"), [(x["column"], x["cells_differing"]) for x in c if x["cells_differing"]],
                  [(x["file"], x["match"]) for x in f], flush=True)
    R.git("worktree", "prune")
    result = {}
    for commit in rule["commits"]:
        c = [x for x in cols if x["commit"] == commit]
        f = [x for x in files if x["commit"] == commit]
        if not c or len(f) != len(rule["outputs_compared"]) - 1:
            result[commit] = "failed_run"
        elif all(x["cells_differing"] == 0 for x in c if not x["wall_clock"]) and all(x["match"] for x in f):
            result[commit] = "reproduced_except_wall_clock"
        else:
            result[commit] = "differs_beyond_wall_clock"
    rec["result"] = result
    rec["columns_differing"] = {k: sorted({x["column"] for x in cols if x["commit"] == k and x["cells_differing"]}) for k in result}
    OUT.mkdir(parents=True)
    with (OUT / "columns.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["commit", "column", "wall_clock", "rows", "cells_differing", "max_abs_difference",
                                          "first_difference"], lineterminator="\n")
        w.writeheader()
        w.writerows(cols)
    fc = ["commit", "file", "method", "match", "rows", "cells_differing", "max_abs_difference", "first_difference"]
    with (OUT / "files.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=fc, lineterminator="\n")
        w.writeheader()
        w.writerows({k: x.get(k, "") for k in fc} for x in files)
    (OUT / "record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(dict(result=result, columns_differing=rec["columns_differing"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
