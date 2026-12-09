"""Clean-checkout reproduction record of the final phase (directive section 18; final register gate FG12).

In a fresh `git worktree` of one commit, outside the working tree, with the final-phase virtual environment:
  1. inputs   copy the untracked inputs a clean checkout lacks and verify every copy by SHA-256: data/, research/v5/raw/,
              checkpoints/ except checkpoints/final/, and every git-ignored file under results/ except logs and media (the
              prediction arrays *.npz, and the historical result files of the earlier stages, such as the flight splits,
              that the data pipeline reads); untracked files that are not ignored (work not yet committed) are not copied;
  2. probe    confirm that the worktree's code, not the working tree's editable install, is imported and that results
              resolve inside the worktree (the run stops otherwise, before anything is written);
  3. tests    unit-test suites tests/final, tests/v6 and tests/v5;
  4. refit    training reproduction of a subset: the seed-42 neural refit of the residual study (REPRO_E; its checkpoint
              SHA-256 is compared with the stored record) and the ridge fits of both directions (fits table and every
              prediction array compared with the stored ones);
  5. evaluate every final-phase evaluator re-run from the stored (or refitted) predictions, after deleting the
              created-once lock files it rewrites;
  6. compare  every tracked file the reruns wrote, against the committed version: byte-identical, equal after removing
              volatile fields (times, durations, latency, environment), numerically equal within a relative 1e-9, or a
              mismatch. A file the rerun should have recreated and did not is a mismatch.

Scope: numerical-core verification (tests; evaluators from stored predictions) is kept apart from training
reproduction (the refitted subset only). The other neural fits are not rerun, so the record states complete = false and
never describes the run as a full end-to-end reproduction.

Usage: fp_reproduce.py <commit> <worktree_dir> [--keep]
Writes results/EXP76_runtime_and_synthesis/clean_reproduction.json and clean_reproduction_files.csv, and
docs/final_phase/CLEAN_ENVIRONMENT_REPRODUCTION_REPORT.md, in the working tree.
"""
import argparse
import gzip
import io
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import _fppath  # noqa: F401
import numpy as np
import pandas as pd

from energycast_final.common import JOURNAL, PROJECT, RESULTS, RunLog, sha256, utc_now, write_json

PY = PROJECT / ".venv-final-clean" / "Scripts" / "python.exe"
OUT = RESULTS / "EXP76_runtime_and_synthesis"
REPORT = PROJECT / "docs" / "final_phase" / "CLEAN_ENVIRONMENT_REPRODUCTION_REPORT.md"
SUB = "UAV-EnergyCast"
RTOL, ATOL = 1e-9, 1e-12
VOLATILE = re.compile(r"utc|latency|seconds|_ms($|_)|^environment$|elapsed|duration", re.I)
SUITES = ("final", "v6", "v5")
REFITS = (("AMOVFLY_to_M100D", "REPRO_E"), ("AMOVFLY_to_M100D", "RIDGE"), ("M100D_to_AMOVFLY", "RIDGE"))
# (script, args, lock files deleted first so that the rerun recreates them, required decision file at the commit)
EVALUATORS = (
    ("exp70_evaluate.py", [], [], "results/EXP70_residual_forecasting/gate_R.json"),
    ("exp73_online.py", [], ["results/EXP73_online_adaptation/alpha_selection_lock.json"], "results/EXP73_online_adaptation/gate_O.json"),
    ("exp74_local_budget.py", [], ["results/EXP74_local_budget_range/budgets_lock.json"], "results/EXP74_local_budget_range/gate_C.json"),
    ("fp_all_horizons.py", [], ["results/final_phase/main_table_spec.json"], "results/final_phase/all_horizon_results.csv"),
    ("fp_mission_denominators.py", [], ["results/EXP75_mission_audit/reason_coded_flow.csv"], "results/EXP75_mission_audit/violation_estimators.csv"),
    ("exp71_evaluate.py", [], [], "results/EXP71_temporal_context/gate_T.json"),
    ("exp72_evaluate.py", [], [], "results/EXP72_multi_domain/gate_M.json"),
)
MEDIA = (".webm", ".mp4", ".png", ".svg", ".gif", ".jpg")


def run(cmd, cwd, timeout=7200):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.perf_counter() - t0


def git(*args, cwd=JOURNAL):
    code, out, err, _ = run(["git", *args], cwd)
    if code:
        raise RuntimeError(f"git {' '.join(args)}: {err.strip()}")
    return out


def py(args, cwd):
    """The final-phase interpreter without PYTHON* variables and user site-packages, in UTF-8 mode."""
    return run([str(PY), "-E", "-s", "-X", "utf8", *args], cwd)


# ---------------------------------------------------------------- inputs
def copy_inputs(wt):
    rows = []

    def one(src, dst, group):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        rows.append(dict(group=group, path=src.relative_to(JOURNAL).as_posix(), bytes=src.stat().st_size,
                         sha256_source=sha256(src), sha256_copy=sha256(dst)))

    for folder, group in (("data", "data"), ("research/v5/raw", "raw external-validation files")):
        for src in sorted((PROJECT / folder).rglob("*")):
            if src.is_file():
                one(src, wt / SUB / src.relative_to(PROJECT), group)
    for src in sorted((PROJECT / "checkpoints").rglob("*")):
        rel = src.relative_to(PROJECT / "checkpoints")
        if src.is_file() and rel.parts[0] != "final":
            one(src, wt / SUB / src.relative_to(PROJECT), "checkpoints (historical)")
    ignored = git("ls-files", "--others", "--ignored", "--exclude-standard", f"{SUB}/results").splitlines()
    for rel in sorted(r for r in ignored if not r.startswith(f"{SUB}/results/logs/") and not r.lower().endswith(MEDIA)):
        one(JOURNAL / rel, wt / rel, "prediction arrays" if rel.endswith(".npz") else "historical result files (untracked)")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- probe
PROBE = ("import json, sys; sys.path[:0] = ['src', 'scripts/v5', 'scripts/v6']\n"
         "import energycast_final.common as c, energycast_v5.common as v\n"
         "print(json.dumps(dict(energycast_final=c.__file__, energycast_v5=v.__file__, results=str(v.RESULTS), "
         "executable=sys.executable, version=sys.version)))")


def probe(wt):
    code, out, err, _ = py(["-c", PROBE], wt / SUB)
    if code:
        raise RuntimeError(f"probe failed: {err}")
    info = json.loads(out.strip().splitlines()[-1])
    root = str((wt / SUB).resolve()).lower()
    for k in ("energycast_final", "energycast_v5", "results"):
        if not str(Path(info[k]).resolve()).lower().startswith(root):
            raise RuntimeError(f"probe: {k} resolves outside the worktree ({info[k]}); nothing was run")
    code, freeze_out, _, _ = run([str(PY), "-m", "pip", "freeze", "--exclude-editable"], wt / SUB)
    info["pip_freeze"] = freeze_out.split()
    return info


# ---------------------------------------------------------------- tests
def unit_tests(wt):
    rows = []
    for suite in SUITES:
        code, out, err, secs = py(["-m", "unittest", "discover", "-s", f"tests/{suite}", "-p", "test_*.py"], wt / SUB)
        text = (out + err).strip().splitlines()
        ran = next((int(m.group(1)) for line in text if (m := re.match(r"Ran (\d+) tests?", line))), 0)
        last = next((line for line in reversed(text) if line.startswith(("OK", "FAILED"))), "")
        counts = {k: int(v) for k, v in re.findall(r"(failures|errors|skipped|expected failures)=(\d+)", last)}
        failed = [line for line in text if re.match(r"^(FAIL|ERROR): ", line)]
        rows.append(dict(suite=f"tests/{suite}", exit_code=code, ran=ran, ok=code == 0 and last.startswith("OK"),
                         failures=counts.get("failures", 0), errors=counts.get("errors", 0), skipped=counts.get("skipped", 0),
                         seconds=round(secs, 1), failed_tests=failed, summary_line=last))
    return rows


# ---------------------------------------------------------------- tracked-file snapshots and comparison
def tracked(wt):
    return [p for p in git("ls-files", SUB, cwd=wt).splitlines()]


def snapshot(wt, paths):
    out = {}
    for rel in paths:
        f = wt / rel
        out[rel] = (f.stat().st_mtime_ns, f.stat().st_size) if f.exists() else None
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not VOLATILE.search(k)}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def json_diff(a, b, path=""):
    """First difference between two JSON values, floats compared within RTOL/ATOL; None if equal."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path}: keys differ ({sorted(set(a) ^ set(b))[:5]})"
        for k in a:
            d = json_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = json_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return None if np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True) else f"{path}: {b} committed vs {a} rerun"
    return None if a == b else f"{path}: {str(b)[:60]} committed vs {str(a)[:60]} rerun"


def read_table(data, name):
    raw = gzip.decompress(data) if name.endswith(".gz") else data
    return pd.read_csv(io.BytesIO(raw), keep_default_na=True)


def table_diff(new, old):
    """('equal'|'numeric'|'mismatch', detail) after dropping volatile columns."""
    keep = [c for c in old.columns if not VOLATILE.search(str(c))]
    if list(new.columns) != list(old.columns):
        return "mismatch", f"columns differ ({sorted(set(new.columns) ^ set(old.columns))[:5]})"
    if new.shape != old.shape:
        return "mismatch", f"shape {new.shape} vs {old.shape} committed"
    new, old = new[keep], old[keep]
    exact, worst = True, 0.0
    for c in keep:
        a, b = new[c], old[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            x, y = a.to_numpy(float), b.to_numpy(float)
            if not np.array_equal(x, y, equal_nan=True):
                exact = False
                if not np.allclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True):
                    d = np.nanmax(np.abs(x - y)) if np.isfinite(x - y).any() else float("nan")
                    return "mismatch", f"column {c}: max |difference| {d:.3g}"
                worst = max(worst, float(np.nanmax(np.abs(x - y))))
        elif not a.astype(str).equals(b.astype(str)):
            i = int(np.argmax((a.astype(str) != b.astype(str)).to_numpy()))
            return "mismatch", f"column {c} row {i}: {str(b.iloc[i])[:40]} committed vs {str(a.iloc[i])[:40]} rerun"
    return ("equal", "") if exact else ("numeric", f"max |difference| {worst:.3g}")


def compare(wt, commit, rel, stage):
    f = wt / rel
    try:
        old = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=JOURNAL, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError:
        return dict(path=rel, stage=stage, status="new file", detail="")
    if not f.exists():
        return dict(path=rel, stage=stage, status="mismatch", detail="not recreated by the rerun")
    new = f.read_bytes()
    if new == old:
        return dict(path=rel, stage=stage, status="byte-identical", detail="")
    if rel.endswith("results/logs/final_run_log.csv"):
        return dict(path=rel, stage=stage, status="run log (rows appended)", detail="")
    if rel.endswith(".json"):
        a, b = json.loads(new.decode("utf-8")), json.loads(old.decode("utf-8"))
        d = json_diff(strip(a), strip(b))
        if d:
            return dict(path=rel, stage=stage, status="mismatch", detail=d)
        exact = json.dumps(strip(a), sort_keys=True) == json.dumps(strip(b), sort_keys=True)
        return dict(path=rel, stage=stage, status="equal without volatile fields" if exact else "numerically equal",
                    detail="" if exact else f"within relative {RTOL:g}")
    if rel.endswith((".csv", ".csv.gz")):
        status, detail = table_diff(read_table(new, rel), read_table(old, rel))
        return dict(path=rel, stage=stage, detail=detail,
                    status={"equal": "equal without volatile fields", "numeric": "numerically equal", "mismatch": "mismatch"}[status])
    return dict(path=rel, stage=stage, status="mismatch", detail="text differs")


def npz_compare(wt, rel):
    with np.load(wt / rel) as a, np.load(JOURNAL / rel) as b:
        if sorted(a.files) != sorted(b.files):
            return dict(path=rel, stage="refit", status="mismatch", detail="array names differ")
        worst, exact = 0.0, True
        for k in b.files:
            x, y = a[k], b[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                return dict(path=rel, stage="refit", status="mismatch", detail=f"{k}: shape or type differs")
            if not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
                exact = False
                if x.dtype.kind not in "fc":
                    return dict(path=rel, stage="refit", status="mismatch", detail=f"{k}: values differ")
                worst = max(worst, float(np.nanmax(np.abs(x.astype(float) - y.astype(float)))))
        if exact:
            return dict(path=rel, stage="refit", status="byte-identical arrays", detail="")
        ok = all(np.allclose(a[k].astype(float), b[k].astype(float), rtol=RTOL, atol=ATOL, equal_nan=True) for k in b.files if b[k].dtype.kind in "fc")
        return dict(path=rel, stage="refit", status="numerically equal" if ok else "mismatch", detail=f"max |difference| {worst:.3g}")


def fit_hours():
    log = pd.read_csv(RESULTS / "logs" / "final_run_log.csv")
    fits = log[log.run_id.str.match(r"EXP7[0-2]-fit-(?!anchors)") & (log.status == "completed")]
    secs = (pd.to_datetime(fits.utc_end) - pd.to_datetime(fits.utc_start)).dt.total_seconds()
    return int(len(fits)), round(float(secs.sum()) / 3600, 1)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("commit")
    ap.add_argument("worktree", type=Path)
    ap.add_argument("--keep", action="store_true", help="keep the worktree afterwards")
    args = ap.parse_args()
    commit = git("rev-parse", args.commit).strip()
    wt = args.worktree.resolve()
    if wt.exists():
        raise SystemExit(f"{wt} exists; give a new directory")
    if str(wt).lower().startswith(str(JOURNAL.resolve()).lower()):
        raise SystemExit("the worktree must lie outside the working tree")
    guarded = [f"{SUB}/results/{d}" for d in ("EXP70_residual_forecasting", "EXP73_online_adaptation", "EXP74_local_budget_range",
                                                "EXP75_mission_audit", "final_phase")]
    before = git("status", "--porcelain", "--", *guarded)
    log = RunLog("EXP76-clean-reproduction", Path(__file__), note=f"worktree of {commit[:12]}")
    t_all = time.perf_counter()
    try:
        git("worktree", "add", "--detach", str(wt), commit)
        print("worktree", wt, flush=True)
        inputs = copy_inputs(wt)
        inputs_ok = bool((inputs.sha256_source == inputs.sha256_copy).all())
        print(f"inputs: {len(inputs)} files, {inputs.bytes.sum() / 2**30:.2f} GiB, hashes match: {inputs_ok}", flush=True)
        info = probe(wt)
        print("probe:", info["energycast_final"], flush=True)
        paths = tracked(wt)
        files, stages = [], []

        snap = snapshot(wt, paths)
        tests = unit_tests(wt)
        for t in tests:
            print(f"tests {t['suite']}: ran {t['ran']}, {t['summary_line']}", flush=True)
        after = snapshot(wt, paths)
        files += [compare(wt, commit, p, "tests") for p in paths if after[p] != snap[p]]

        snap = snapshot(wt, paths)
        refit_rows = []
        for direction, job in REFITS:
            code, out, err, secs = py(["scripts/final/exp70_fit.py", direction, job], wt / SUB)
            refit_rows.append(dict(direction=direction, job=job, exit_code=code, seconds=round(secs, 1),
                                   stderr_tail=err.strip().splitlines()[-3:] if code else []))
            print(f"refit {direction} {job}: exit {code} in {secs:.0f} s", flush=True)
        after = snapshot(wt, paths)
        files += [compare(wt, commit, p, "refit") for p in paths if after[p] != snap[p]]
        for direction in ("AMOVFLY_to_M100D", "M100D_to_AMOVFLY"):
            if not any(r["direction"] == direction and r["job"] == "RIDGE" and r["exit_code"] == 0 for r in refit_rows):
                continue                     # a failed refit left the copied arrays in place: nothing to compare
            for s in ("validation", "calibration", "source_test", "target_test"):
                files.append(npz_compare(wt, f"{SUB}/results/EXP70_residual_forecasting/{direction}/pred_RIDGE_residual_{s}.npz"))

        for script, extra, locks, required in EVALUATORS:
            if subprocess.run(["git", "cat-file", "-e", f"{commit}:{SUB}/{required}"], cwd=JOURNAL).returncode:
                stages.append(dict(script=script, exit_code=None, seconds=0, note=f"not run: {required} is not in the commit"))
                print(f"evaluate {script}: not in the commit", flush=True)
                continue
            snap = snapshot(wt, paths)          # before the deletions: a lock that is not recreated shows as a mismatch
            for lock in locks:
                (wt / SUB / lock).unlink(missing_ok=True)
            code, out, err, secs = py([f"scripts/final/{script}", *extra], wt / SUB)
            stages.append(dict(script=script, exit_code=code, seconds=round(secs, 1), deleted_locks=locks,
                               stderr_tail=err.strip().splitlines()[-3:] if code else []))
            after = snapshot(wt, paths)
            changed = [p for p in paths if after[p] != snap[p]]
            files += [compare(wt, commit, p, script) for p in changed]
            print(f"evaluate {script}: exit {code} in {secs:.0f} s, {len(changed)} tracked files written", flush=True)
        new_untracked = [line[3:] for line in git("status", "--porcelain", "--untracked-files=all", SUB, cwd=wt).splitlines()
                         if line.startswith("??")]

        table = pd.DataFrame(files)
        counts = table.status.value_counts().to_dict()
        mismatches = table[table.status == "mismatch"].to_dict("records")
        tests_ok = all(t["ok"] for t in tests)
        runs_ok = all(r["exit_code"] == 0 for r in refit_rows) and all(s["exit_code"] in (0, None) for s in stages)
        not_run = [s["script"] for s in stages if s["exit_code"] is None]
        repro = table[table.path.str.endswith("repro_E_check.json")]
        repro_e = repro.status.iloc[0] if len(repro) else "not compared"
        n_fits, hours = fit_hours()
        all_match = bool(inputs_ok and tests_ok and runs_ok and not mismatches and not not_run)
        after_main = git("status", "--porcelain", "--", *guarded)
        if after_main != before:
            raise RuntimeError("tracked results of the working tree changed during the run")

        n_tests = sum(t["ran"] for t in tests)
        evaluated = [s["script"] for s in stages if s["exit_code"] == 0]
        failed_eval = [s["script"] for s in stages if s["exit_code"] not in (0, None)]
        repro_ok = any(r["job"] == "REPRO_E" and r["exit_code"] == 0 for r in refit_rows)
        ridge_failed = [r["direction"] for r in refit_rows if r["job"] == "RIDGE" and r["exit_code"]]
        compared = table[~table.status.isin(["run log (rows appended)", "new file"])]
        summary = (
            f"fresh checkout of commit {commit[:12]} with the final-phase virtual environment on the development machine "
            f"(not a separate machine or container); {len(inputs)} untracked input files supplied and verified by SHA-256. "
            f"Unit tests: {n_tests} in {len(tests)} suites, "
            + ("all passed. " if tests_ok else f"{sum(t['failures'] + t['errors'] for t in tests)} failed or errored. ")
            + f"Numerical core: {len(evaluated)} of {len(stages) - len(not_run)} evaluators completed from stored predictions"
            + (f" (failed: {', '.join(failed_eval)})" if failed_eval else "")
            + (f"; {len(not_run)} not in the commit ({', '.join(not_run)})" if not_run else "")
            + f"; {len(compared)} rewritten files or arrays compared: "
            + ", ".join(f"{v} {k}" for k, v in counts.items() if k not in ("run log (rows appended)", "new file"))
            + ". Training subset: "
            + ("the seed-42 neural refit of the residual study failed to run" if not repro_ok else
               "the seed-42 neural refit of the residual study gave " +
               {"equal without volatile fields": "the stored checkpoint SHA-256 (bit-identical weights)",
                "byte-identical": "the stored checkpoint SHA-256 (bit-identical weights)"}.get(repro_e, f"a {repro_e} result"))
            + (f"; the ridge refit failed ({', '.join(ridge_failed)})" if ridge_failed else "; the ridge fits were refitted in both directions")
            + f". Apart from these, the {n_fits} recorded fit runs of the "
            f"residual, history-length and pooled studies ({hours} process-hours by the run log) were not rerun, so this is not "
            f"a full end-to-end reproduction.")
        record = dict(
            created_utc=utc_now(), commit=commit, worktree=str(wt), seconds=round(time.perf_counter() - t_all),
            interpreter={k: v for k, v in info.items() if k != "pip_freeze"}, pip_freeze=info["pip_freeze"],
            inputs=dict(files=int(len(inputs)), bytes=int(inputs.bytes.sum()), all_hashes_match=inputs_ok,
                        groups=inputs.groupby("group").bytes.agg(["count", "sum"]).astype(int).to_dict("index")),
            unit_tests=tests, refits=refit_rows, evaluators=stages, comparison_counts=counts, mismatches=mismatches,
            new_untracked_files=new_untracked,
            scope=dict(numerical_core="unit tests and every final-phase evaluator re-run from stored predictions",
                       training="REPRO_E (one seed-42 neural fit) and the ridge fits of the residual study only",
                       not_rerun=f"{n_fits} recorded neural fit runs of the residual, history-length and pooled studies "
                                 f"({hours} process-hours by the run log); historical V5/V6 fits",
                       tolerance=f"floats equal within relative {RTOL:g} (absolute {ATOL:g}); volatile fields excluded: {VOLATILE.pattern}"),
            complete=False, all_match=all_match, summary=summary)
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / "clean_reproduction.json", record)
        table.to_csv(OUT / "clean_reproduction_files.csv", index=False)
        inputs.to_csv(OUT / "clean_reproduction_inputs.csv", index=False)
        write_report(record, table)
        print(summary, flush=True)
        log.close("completed", "results/EXP76_runtime_and_synthesis/clean_reproduction*.{json,csv}; "
                  "docs/final_phase/CLEAN_ENVIRONMENT_REPRODUCTION_REPORT.md", note=f"all_match={all_match}")
    except Exception as error:
        log.close("failed", note=repr(error)[:300])
        raise
    finally:
        if not args.keep and wt.exists():
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=JOURNAL)


def write_report(rec, table):
    t = ["# Clean-environment reproduction report", "",
         f"Generated by `scripts/final/fp_reproduce.py` from `results/EXP76_runtime_and_synthesis/clean_reproduction.json` "
         f"({rec['created_utc']}). Commit reproduced: `{rec['commit']}`.", "",
         "## Result", "", rec["summary"], "",
         f"- all rerun outputs match: **{rec['all_match']}**", f"- complete end-to-end reproduction: **{rec['complete']}**", "",
         "## Environment", "",
         f"- interpreter: `{rec['interpreter']['executable']}` ({rec['interpreter']['version'].split()[0]}), run with `-E -s -X utf8`",
         f"- code imported from the worktree: `{rec['interpreter']['energycast_final']}`",
         f"- packages (`pip freeze`): {len(rec['pip_freeze'])} pinned; listed in the JSON record", "",
         "## Inputs supplied to the clean checkout", "",
         "| group | files | bytes |", "|---|---:|---:|"]
    t += [f"| {g} | {v['count']} | {v['sum']} |" for g, v in rec["inputs"]["groups"].items()]
    t += ["", f"All copies verified by SHA-256: {rec['inputs']['all_hashes_match']}. Per-file hashes: `clean_reproduction_inputs.csv`.", "",
          "## Unit tests", "", "| suite | ran | failures | errors | skipped | seconds | result |", "|---|---:|---:|---:|---:|---:|---|"]
    t += [f"| {x['suite']} | {x['ran']} | {x['failures']} | {x['errors']} | {x['skipped']} | {x['seconds']} | {x['summary_line']} |" for x in rec["unit_tests"]]
    t += ["", "## Training subset", "", "| direction | job | exit | seconds |", "|---|---|---:|---:|"]
    t += [f"| {x['direction']} | {x['job']} | {x['exit_code']} | {x['seconds']} |" for x in rec["refits"]]
    t += ["", "## Evaluators", "", "| script | exit | seconds | note |", "|---|---:|---:|---|"]
    t += [f"| {x['script']} | {x['exit_code']} | {x['seconds']} | {x.get('note', '')} |" for x in rec["evaluators"]]
    t += ["", "## Compared outputs", "", "| status | files |", "|---|---:|"]
    t += [f"| {k} | {v} |" for k, v in rec["comparison_counts"].items()]
    if rec["mismatches"]:
        t += ["", "### Mismatches", "", "| path | stage | detail |", "|---|---|---|"]
        t += [f"| `{m['path']}` | {m['stage']} | {m['detail']} |" for m in rec["mismatches"]]
    t += ["", "## Scope", ""] + [f"- **{k.replace('_', ' ')}**: {v}" for k, v in rec["scope"].items()]
    t += ["", "Per-file results: `results/EXP76_runtime_and_synthesis/clean_reproduction_files.csv`.", ""]
    REPORT.write_text("\n".join(t), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
