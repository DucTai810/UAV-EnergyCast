"""R1 (answers of 9 Dec 2026 to PHASE_5_ANSWERS_2, item 2, option b): rerun the EXP77 controlled comparison at the two commits
named in configs/r1/R1_exp77_rerun_v2.json and compare its outputs with the stored files, by the rule fixed before the run
(configs/r1/R1_exp77_rerun.json, version 1; version 2 amends the procedure only, and this script checks that the question,
commits, files compared, comparison and decision of the two versions are identical).

Each commit is checked out as a detached git worktree under TMP (the argument; it must lie outside the repository). The
git-ignored inputs (every git-ignored file under data/, checkpoints/ and results/ last modified before the stored run started)
are copied in without overwriting a file the worktree has; a probe checks that the modules the script imports come from the
worktree; the stored script runs with this interpreter (the environment the stored record lists), and its five outputs are
compared with results/EXP77_mission_simulator_correction/: byte for byte (decompressed for .csv.gz), otherwise cell by cell at
the precision of the stored cell; for the run record every field but created_utc, environment, git and seconds. The worktrees
are removed afterwards; their run logs stay in TMP.

Written: results/R1_exp77_rerun/ (new folder): rerun_record.json (rule, commands, environment, input checks, runs),
comparison.csv (one row per commit and file) and decision.json (the rule applied). Nothing else in results/ changes.
Attempt 1 (version 1 of the rule, failed: an input under results/ was not copied) is kept in results/R1_exp77_rerun_failed_attempt1/.
Attempt 2 (version 2, not run: the module probe resolved the relative __file__ names of torch.classes and torch.ops, '_classes.py'
and '_ops.py', against the working copy and counted them as loaded from it; a name that is not an absolute path is now counted as
no_file_path) is kept in results/R1_exp77_rerun_failed_attempt2/.

Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_31_exp77_rerun.py <WORKSPACE>/tmp_r1_exp77
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
JOURNAL = PROJECT.parent
RULE_V1 = PROJECT / "configs/r1/R1_exp77_rerun.json"
RULE = PROJECT / "configs/r1/R1_exp77_rerun_v2.json"
SAME_AS_V1 = ("question", "script", "commits", "outputs_compared", "comparison", "decision")
STORED = PROJECT / "results/EXP77_mission_simulator_correction"
MANIFEST = STORED / "forecast_store_manifest.csv"
OUT = PROJECT / "results/R1_exp77_rerun"
SCRIPT = "scripts/smart_city/exp77_controlled_comparison.py"
COPY = ("UAV-EnergyCast/data", "UAV-EnergyCast/checkpoints", "UAV-EnergyCast/results")
PROBE = ("import json, sys\n"
         "sys.path.insert(0, 'scripts/smart_city')\n"
         "import _scpath\n"
         "import energycast_smartcity.common, energycast_smartcity.episodes, energycast_smartcity.policies, energycast_smartcity.simulator\n"
         "print(json.dumps({n: m.__file__ for n, m in sorted(sys.modules.items()) if getattr(m, '__file__', None)}))\n")
SKIP = {"created_utc", "environment", "git", "seconds"}
TIMEOUT_S = 2 * 3600
LIBS = ("numpy", "pandas", "scipy", "torch", "xgboost", "scikit-learn", "matplotlib")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args, cwd=JOURNAL) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def store_check() -> dict:
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    bad = [r["file"] for r in rows if not (JOURNAL / r["file"]).exists() or sha((JOURNAL / r["file"]).read_bytes()) != r["sha256"]]
    return dict(manifest=MANIFEST.relative_to(JOURNAL).as_posix(), files=len(rows), differing_or_missing=bad)


def ignored_inputs(start: float) -> tuple[list[str], dict]:
    """Git-ignored files under COPY (paths relative to JOURNAL): those last modified before START, and a count of the others."""
    out = subprocess.run(["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", *COPY],
                         cwd=JOURNAL, capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    keep, late, size = [], Counter(), 0
    for f in filter(None, out):
        st = (JOURNAL / f).stat()
        if st.st_mtime < start:
            keep.append(f)
            size += st.st_size
        else:
            late["/".join(f.split("/")[:4])] += 1
    info = dict(listed_by="git ls-files --others --ignored --exclude-standard -- " + " ".join(COPY),
                copied_if_modified_before_utc=datetime.fromtimestamp(start, timezone.utc).isoformat(timespec="milliseconds"),
                files_eligible=len(keep), bytes_eligible=size, by_folder=dict(Counter(f.split("/")[1] for f in keep)),
                not_copied_modified_later=dict(sorted(late.items())))
    return keep, info


def copy_missing(files: list[str], wt: Path) -> dict:
    copied, kept_same, kept_different = Counter(), Counter(), Counter()
    for f in files:
        src, t, top = JOURNAL / f, wt / f, f.split("/")[1]
        if t.exists():
            (kept_same if t.read_bytes() == src.read_bytes() else kept_different)[top] += 1
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, t)
        copied[top] += 1
    return dict(copied=dict(copied), already_in_worktree_same=dict(kept_same), already_in_worktree_different=dict(kept_different))


def module_probe(proj: Path, wt: Path) -> dict:
    p = subprocess.run([sys.executable, "-E", "-s", "-X", "utf8", "-c", PROBE], cwd=proj, capture_output=True, text=True)
    if p.returncode != 0:
        return dict(ok=False, error=p.stderr.strip().splitlines()[-3:])
    mods = json.loads(p.stdout.strip().splitlines()[-1])
    env_roots = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}   # the venv lies inside the repository folder

    def where(f: str) -> str:
        if not Path(f).is_absolute():       # attempt 2: torch.classes and torch.ops give '_classes.py' and '_ops.py', not paths
            return "no_file_path"
        r = Path(f).resolve()
        if wt.resolve() in r.parents:
            return "worktree"
        if env_roots & set(r.parents):
            return "environment"
        return "working_copy" if JOURNAL in r.parents else "other"
    loc = {n: where(f) for n, f in mods.items()}
    return dict(ok=not any(v == "working_copy" for v in loc.values()),
                modules=len(loc), count_by_location=dict(Counter(loc.values())),
                from_worktree=sorted(n for n, v in loc.items() if v == "worktree"),
                from_working_copy=sorted(n for n, v in loc.items() if v == "working_copy"))


def sig_digits(text: str) -> int:
    m = text.strip().lower().lstrip("+-").split("e")[0].replace(".", "").lstrip("0")
    return max(len(m), 1)


def same_value(stored: str, rerun: str) -> tuple[bool, float | None]:
    """Equal as text, or as numbers at the precision of the stored text; returns (same, absolute difference if numeric)."""
    if stored == rerun:
        return True, 0.0
    try:
        a, b = float(stored), float(rerun)
    except ValueError:
        return False, None
    if a == b:
        return True, 0.0
    n = sig_digits(stored)
    return f"{a:.{n - 1}e}" == f"{b:.{n - 1}e}", abs(a - b)


def compare_csv(a: bytes, b: bytes) -> dict:
    if a == b:
        n = sum(1 for _ in csv.reader(io.StringIO(a.decode("utf-8"))))
        return dict(method="bytes", match=True, rows=n - 1, cells_differing=0, first_difference="", max_abs_difference=0.0)
    ra = list(csv.reader(io.StringIO(a.decode("utf-8"))))
    rb = list(csv.reader(io.StringIO(b.decode("utf-8"))))
    if ra[:1] != rb[:1] or len(ra) != len(rb):
        return dict(method="cells", match=False, rows=len(ra) - 1, cells_differing=None,
                    first_difference=f"header or row count differs: stored {len(ra) - 1} rows, rerun {len(rb) - 1} rows; "
                                     f"same header: {ra[:1] == rb[:1]}", max_abs_difference=None)
    head, diff, first, mx = ra[0], 0, "", 0.0
    for i, (x, y) in enumerate(zip(ra[1:], rb[1:]), 1):
        for col, s, r in zip(head, x, y):
            ok, d = same_value(s, r)
            if d is not None:
                mx = max(mx, d)
            if not ok:
                diff += 1
                first = first or f"row {i}, column {col}: stored {s}, rerun {r}"
    return dict(method="cells", match=diff == 0, rows=len(ra) - 1, cells_differing=diff, first_difference=first, max_abs_difference=mx)


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        key = f"{pre}.{k}" if pre else k
        if isinstance(v, dict):
            out.update(flat(v, key))
        else:
            out[key] = v
    return out


def compare_record(a: bytes, b: bytes) -> dict:
    fa = {k: v for k, v in flat(json.loads(a)).items() if k.split(".")[0] not in SKIP}
    fb = {k: v for k, v in flat(json.loads(b)).items() if k.split(".")[0] not in SKIP}
    if set(fa) != set(fb):
        return dict(method="fields", match=False, rows=len(fa), cells_differing=None,
                    first_difference=f"fields differ: {sorted(set(fa) ^ set(fb))}", max_abs_difference=None)
    diff, first, mx = 0, "", 0.0
    for k in sorted(fa):
        s, r = fa[k], fb[k]
        num = isinstance(s, (int, float)) and not isinstance(s, bool) and isinstance(r, (int, float)) and not isinstance(r, bool)
        ok, d = same_value(repr(s), repr(r)) if num else (s == r, None)
        if d is not None:
            mx = max(mx, d)
        if not ok:
            diff += 1
            first = first or f"field {k}: stored {s!r}, rerun {r!r}"
    return dict(method="fields (all but " + ", ".join(sorted(SKIP)) + ")", match=diff == 0, rows=len(fa), cells_differing=diff,
                first_difference=first, max_abs_difference=mx)


def run_commit(commit: str, tmp: Path, rule: dict, stored_record: dict, inputs: list[str]) -> tuple[dict, list]:
    wt = tmp / f"wt_{commit}"
    assert not wt.exists(), f"{wt} exists"
    git("worktree", "add", "--detach", str(wt), commit)
    try:
        proj = wt / "UAV-EnergyCast"
        res = dict(commit=commit, worktree_head=git("rev-parse", "HEAD", cwd=wt), role=rule["commits"][commit])
        res["script_sha256"] = sha((proj / SCRIPT).read_bytes())
        t0 = time.perf_counter()
        res["copies"] = copy_missing(inputs, wt)
        res["copy_seconds"] = round(time.perf_counter() - t0, 1)
        exp66 = proj / "results/EXP66_robust_mission_decisions/mission_decisions.csv.gz"
        res["exp66_input_sha256_as_recorded"] = sha(exp66.read_bytes()) == stored_record["original_sha256"]
        out_dir = proj / "results/EXP77_mission_simulator_correction"
        res["outputs_present_before_run"] = [f for f in rule["outputs_compared"] if (out_dir / f).exists()]
        res["worktree_status_before_run"] = git("status", "--porcelain", cwd=wt).splitlines()
        res["module_probe"] = module_probe(proj, wt)
        if not res["exp66_input_sha256_as_recorded"] or res["outputs_present_before_run"] or not res["module_probe"]["ok"]:
            res["exit_code"] = None
            res["note"] = "input check failed; not run"
            return res, []
        cmd = [sys.executable, "-E", "-s", "-X", "utf8", SCRIPT]
        res["command"] = " ".join([Path(sys.executable).relative_to(PROJECT).as_posix(), *cmd[1:]])
        res["cwd"] = "<worktree>/UAV-EnergyCast"
        res["started_utc"] = utc()
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, cwd=proj, capture_output=True, text=True, timeout=TIMEOUT_S)
            code, text = p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired as e:
            code, text = "timeout", f"{e}"
        res["seconds"] = round(time.perf_counter() - t0, 1)
        res["exit_code"] = code
        (tmp / f"run_{commit}.log").write_text(text, encoding="utf-8")
        res["output_tail"] = text.strip().splitlines()[-3:]
        if code != 0:
            return res, []
        comps = []
        for f in rule["outputs_compared"]:
            a, b = (STORED / f).read_bytes(), (out_dir / f).read_bytes()
            row = dict(commit=commit, file=f, stored_sha256=sha(a), rerun_sha256=sha(b))
            if f.endswith(".json"):
                row.update(compare_record(a, b))
                rr = json.loads(b)
                res["rerun_record_provenance"] = dict(git_commit=rr["git"]["commit"], git_dirty_files=rr["git"]["dirty_files"],
                                                      environment=rr["environment"], seconds=rr["seconds"])
            else:
                if f.endswith(".gz"):
                    a, b = gzip.decompress(a), gzip.decompress(b)
                    row["decompressed_sha256_stored"], row["decompressed_sha256_rerun"] = sha(a), sha(b)
                row.update(compare_csv(a, b))
            comps.append(row)
        return res, comps
    finally:
        git("worktree", "remove", "--force", str(wt))


def main() -> None:
    tmp = Path(sys.argv[1]).resolve()
    assert JOURNAL != tmp and JOURNAL not in tmp.parents, "the temporary folder must lie outside the repository"
    assert not OUT.exists(), f"{OUT} exists; results are written once"
    tmp.mkdir(parents=True, exist_ok=True)
    rule_bytes, v1_bytes = RULE.read_bytes(), RULE_V1.read_bytes()
    rule, v1 = json.loads(rule_bytes), json.loads(v1_bytes)
    differ = [k for k in SAME_AS_V1 if rule[k] != v1[k]]
    assert not differ, f"version 2 changes {differ} of version 1"
    stored_record = json.loads((STORED / "controlled_comparison_record.json").read_bytes())
    start = (datetime.fromisoformat(stored_record["created_utc"]) - timedelta(seconds=stored_record["seconds"])).timestamp()
    inputs, inputs_info = ignored_inputs(start)
    env = dict(python=sys.version.split()[0], executable=Path(sys.executable).relative_to(PROJECT).as_posix(),
               platform=platform.platform(), processor=platform.processor(),
               libraries={n: importlib.metadata.version(n) for n in LIBS},
               all_distributions=sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()))
    rec = dict(created_utc=utc(), script="UAV-EnergyCast/scripts/r1/r1_31_exp77_rerun.py", rule=RULE.relative_to(JOURNAL).as_posix(),
               rule_sha256=sha(rule_bytes), rule_version_1=RULE_V1.relative_to(JOURNAL).as_posix(), rule_version_1_sha256=sha(v1_bytes),
               fields_identical_to_version_1=list(SAME_AS_V1), repository_head=git("rev-parse", "HEAD"), environment=env,
               stored_record_environment=stored_record["environment"],
               input_checks=dict(forecast_store=store_check(), ignored_inputs=inputs_info), runs=[])
    comps = []
    if not rec["input_checks"]["forecast_store"]["differing_or_missing"]:
        for commit in rule["commits"]:
            r, c = run_commit(commit, tmp, rule, stored_record, inputs)
            rec["runs"].append(r)
            comps += c
            print(commit, r.get("exit_code"), r.get("seconds"), [(x["file"], x["match"]) for x in c], flush=True)
    git("worktree", "prune")
    files = rule["outputs_compared"]
    ran = [r["commit"] for r in rec["runs"] if r.get("exit_code") == 0]
    repro = [c for c in ran if all(x["match"] for x in comps if x["commit"] == c) and len([x for x in comps if x["commit"] == c]) == len(files)]
    if len(ran) < len(rule["commits"]):
        outcome, text = "failed_run", rule["decision"]["failed_run"]
    elif repro:
        outcome, text = "reproduced", rule["decision"]["reproduced"]
    else:
        outcome, text = "not_reproduced", rule["decision"]["not_reproduced"]
    dec = dict(created_utc=utc(), rule=rec["rule"], rule_sha256=rec["rule_sha256"], rule_version_1=rec["rule_version_1"],
               rule_version_1_sha256=rec["rule_version_1_sha256"], outcome=outcome, reproduced_from=repro,
               commits_run=ran, rule_text=text,
               per_commit={c: {x["file"]: x["match"] for x in comps if x["commit"] == c} for c in rule["commits"]})
    OUT.mkdir(parents=True)
    (OUT / "rerun_record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    cols = ["commit", "file", "method", "match", "rows", "cells_differing", "max_abs_difference", "first_difference", "stored_sha256",
            "rerun_sha256", "decompressed_sha256_stored", "decompressed_sha256_rerun"]
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for x in comps:
            w.writerow({k: x.get(k, "") for k in cols})
    (OUT / "decision.json").write_text(json.dumps(dec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(dict(outcome=outcome, reproduced_from=repro), ensure_ascii=False))


if __name__ == "__main__":
    main()
