"""R1 (directive of completion, 9 Dec 2026, items A2 and A3): the git status lists (git.dirty_files) of the run records in
Online Resource 3, checked from the records, the run logs and the code at the commit each record names.

For every run record of the archive whose git.dirty_files list is not empty (and the repository original of the EXP84 summary,
whose packaged copy leaves the list out):
  1. When the list was taken. Primary evidence is time: the record's own time (created_utc or written_utc, set in the same
     statement as the list) placed inside its run from the run logs (results/logs/*_run_log.csv: utc_start, utc_end), or, with
     no run-log row, against the record's duration field. start: at most 1 s after the run started and at least 10 s before
     it ended; end: at most 3 s before the run ended and at least 8 s after it started (or written with the run's duration).
     For runs too short to tell (under 10 s) the code decides: the writing script at the record's commit takes the status
     within 3 lines of opening its run log (start), or in the statement that builds the record after the computation (end).
  2. What the list holds: each entry classified as configuration (configs/), code (.py, .js, .ts, .sh, ...), manuscript
     source (.tex, .bib, .cls, .bst) or other (drafts, figures, build tables, logs, notes, result folders).
  3. For a record whose list names code or configuration: whether the run used any of those files. The writing script at the
     record's commit and every repository module it imports (transitively, resolved against the files of that commit) are read;
     a listed file counts as used if it is one of those modules or if its name (stem) occurs in any of them (a call by
     subprocess, runpy, exec or a path). And whether the run's output is cited: the record or another file of its run folder
     named in the article, Online Resources 1 or 4 (.tex) or Online Resource 2 (source_file).
  4. Whether each packaged record is byte-identical to the repository file (from ESM_3.zip), so that the SHA-256 values that
     Online Resource 2 prints match.

Written: results/R1_dirty_files_audit/ (new folder): records.csv (one row per record), entries.csv (one row per code or
configuration entry), summary.json (counts that the README of Online Resource 3 states, each recomputed by its builder).

Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_33_dirty_files_audit.py
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import re
import subprocess
import zipfile
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
JOURNAL = PROJECT.parent
PAPER = JOURNAL / "Paper_JINT_refocused"
ZIP = PAPER / "ESM_3.zip"
OUT = PROJECT / "results/R1_dirty_files_audit"
R = "UAV-EnergyCast/results/"
EXP84 = "EXP84_end_to_end_performance/summary.json"
WRITER = {
    "EXP61_adaptive_energy_motion/failure_mechanism/provenance.json": "v6/exp61_failure_mechanism.py",
    "EXP61_adaptive_energy_motion/selection_lock_validation.json": "v6/exp61_62_evaluate.py",
    "EXP62_regime_aware_forecasting/diagnostics/provenance.json": "v6/exp62_domain_shift.py",
    "EXP62_regime_aware_forecasting/selection_lock_validation.json": "v6/exp61_62_evaluate.py",
    "EXP63_adaptive_range/AMOVFLY_to_M100D/policy_frozen.json": "v6/exp63_adaptive_range.py",
    "EXP63_adaptive_range/M100D_to_AMOVFLY/policy_frozen.json": "v6/exp63_adaptive_range.py",
    "EXP64_joint_uncertainty/gate_G.json": "v6/exp64_joint_uncertainty.py",
    "EXP65_independent_validation/protocol_frozen.json": "v6/exp65_independent.py",
    "EXP66_robust_mission_decisions/protocol.json": "v6/exp66_missions.py",
    "EXP68_final_synthesis/gate_A.json": "v6/exp68_synthesis.py",
    "EXP77_mission_simulator_correction/controlled_comparison_record.json": "smart_city/exp77_controlled_comparison.py",
    "EXP77_mission_simulator_correction/forecast_store_check.json": "smart_city/exp77_forecast_store.py",
    EXP84: "smart_city/exp84_performance.py",
    "EXP85_smart_city_application_validation/summary.json": "smart_city/exp85_app_validation.py",
    "EXP93_premium_ui_validation/summary.json": "polish/pl_ui.py",
}
CODE_EXT = (".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".sh", ".ps1", ".bat", ".css", ".html", ".ipynb", ".toml",
            ".yaml", ".yml", ".ini", ".cfg")
TEX_EXT = (".tex", ".bib", ".cls", ".bst")


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=JOURNAL, capture_output=True, text=True, check=True).stdout


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def kind(path: str) -> str:
    p = path.rstrip("/")
    if "/configs/" in "/" + p or p.startswith("configs/"):
        return "configuration"
    if p.endswith(CODE_EXT):
        return "code"
    if p.endswith(TEX_EXT):
        return "manuscript source"
    return "other"


def entry_path(e: str) -> str:
    return e[3:].strip().strip('"') if len(e) > 3 and e[2] == " " else e[2:].strip().strip('"')


def run_logs() -> list[dict]:
    rows = []
    for f in sorted((PROJECT / "results/logs").glob("*_run_log.csv")):
        for r in csv.DictReader(f.open(encoding="utf-8")):
            if r.get("utc_start") and r.get("utc_end"):
                rows.append(dict(r, log=f.name))
    return rows


def timing(rel: str, d: dict, logs: list[dict]) -> dict:
    c = ts(d.get("created_utc") or d.get("written_utc"))
    exp = rel.split("_")[0]
    runs = [r for r in logs if ts(r["utc_start"]) <= c <= ts(r["utc_end"]) + timedelta(seconds=1)
            and (exp in r["run_id"] or exp in r.get("outputs", "") or exp[:5] in r.get("script", ""))]
    out = dict(record_time=c.isoformat(timespec="seconds"), run_id="", run_log="", run_script="", seconds_after_start="", seconds_before_end="",
               duration_field="")
    dur = d.get("seconds") or d.get("seconds_this_invocation") or d.get("duration_s")
    if dur:
        out["duration_field"] = round(float(dur), 1)
    if len(runs) == 1:
        r = runs[0]
        a, b = (c - ts(r["utc_start"])).total_seconds(), (ts(r["utc_end"]) - c).total_seconds()
        out.update(run_id=r["run_id"], run_log=r["log"], run_script=r["script"], seconds_after_start=int(a), seconds_before_end=int(b))
        if a <= 1 and b >= 10:
            out.update(taken="start", evidence="time (run log)")
        elif b <= 3 and a >= 8:
            out.update(taken="end", evidence="time (run log)")
        else:
            out.update(taken="", evidence="run under 10 s: code")
    elif not runs and dur and float(dur) >= 10:
        out.update(taken="end", evidence="time (written with the run's duration field)")
    else:
        out.update(taken="", evidence=f"{len(runs)} run-log rows")
    return out


def code_timing(writer: str, commit: str) -> tuple[str, str]:
    src = git("show", f"{commit}:UAV-EnergyCast/scripts/{writer}").splitlines()
    gl = [i for i, s in enumerate(src) if "git_state()" in s and "import" not in s]
    assert gl, writer
    out = set()
    for g in gl:
        run = max((i for i in range(g + 1) if "RunLog(" in src[i]), default=None)
        out.add("start" if run is not None and g - run <= 3 else "end")
    taken = out.pop() if len(out) == 1 else ""
    return taken, f"code: git_state() at line(s) {', '.join(str(g + 1) for g in gl)} of scripts/{writer} at {commit[:7]}"


def closure(script: str, commit: str) -> tuple[set[str], dict[str, str]]:
    """Repository .py files that the script imports, transitively, at the commit (module names resolved by path suffix)."""
    files = [f for f in git("ls-tree", "-r", "--name-only", commit).splitlines() if f.endswith(".py")]
    by_suffix: dict[str, list[str]] = {}
    for f in files:
        parts = f[:-3].split("/")
        for k in range(1, len(parts) + 1):
            by_suffix.setdefault("/".join(parts[-k:]), []).append(f)
    seen, todo, text = set(), [script], {}
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        src = git("show", f"{commit}:{f}")
        text[f] = src
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        names = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                names += [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                names += [n.module] + [f"{n.module}.{a.name}" for a in n.names]
        for m in names:
            key = m.replace(".", "/")
            hits = by_suffix.get(key, []) + by_suffix.get(key + "/__init__", [])
            todo += [h for h in hits if h.startswith("UAV-EnergyCast/") and h not in seen]
    return seen, text


def code_words(src: str) -> str:
    """Import targets, names, attributes and non-docstring string constants of a module (comments and docstrings left out)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    docs = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body \
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            docs.add(id(n.body[0].value))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            out.append(n.value)
        elif isinstance(n, ast.Name):
            out.append(n.id)
        elif isinstance(n, ast.Attribute):
            out.append(n.attr)
        elif isinstance(n, ast.Import):
            out += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            out += [n.module or ""] + [a.name for a in n.names]
    return "\n".join(out)


def cited_texts() -> tuple[str, set[str], dict[str, set[str]]]:
    t = ""
    for f in ("uav_energycast_jint_refocused.tex", "ESM_1.tex", "ESM_4.tex"):
        t += (PAPER / f).read_text(encoding="utf-8").replace(r"\allowbreak{}", "").replace(r"\_", "_")
    src, hashed = set(), {}
    with (PAPER / "ESM_2.csv").open(encoding="utf-8", newline="") as h:
        for r in csv.DictReader(h):
            src |= {x.strip() for x in r["source_file"].split(";") if x.strip()}
            if r["source_sha256"]:
                hashed.setdefault(r["source_file"].strip(), set()).add(r["source_sha256"])
    return t, src, hashed


def main() -> None:
    assert not OUT.exists(), f"{OUT} exists; results are written once"
    z = zipfile.ZipFile(ZIP)
    zsha = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    readme = z.read("UAV-EnergyCast/README.md").decode("utf-8")
    zip_commit = re.search(r"^Repository commit: (\w+)", readme, re.M).group(1)
    recs = {}
    for n in z.namelist():
        if n.startswith(R) and n.endswith(".json"):
            b = z.read(n)
            if b"dirty_files" in b:
                d = json.loads(b)
                if isinstance(d, dict) and isinstance(d.get("git"), dict) and d["git"].get("dirty_files"):
                    recs[n[len(R):]] = (d, b == (JOURNAL / n).read_bytes(), "packaged")
    b84 = (PROJECT / "results" / EXP84).read_bytes()
    recs[EXP84] = (json.loads(b84), False, "packaged without the list")
    man = {r["path"]: r for r in csv.DictReader(io.StringIO(z.read("UAV-EnergyCast/MANIFEST.csv").decode("utf-8")))}
    logs = run_logs()
    text, src2, hashed = cited_texts()
    rows, entries = [], []
    for rel, (d, identical, how) in sorted(recs.items()):
        commit = d["git"]["commit"]
        t = timing(rel, d, logs)
        writer = t["run_script"].removeprefix("UAV-EnergyCast/").removeprefix("scripts/") or WRITER.get(rel)
        assert writer, rel
        if rel in WRITER and t["run_script"]:
            assert writer == WRITER[rel], (rel, writer)
        if not t["taken"]:
            t["taken"], t["evidence"] = code_timing(writer, commit)
        assert t["taken"] in ("start", "end"), (rel, t)
        lst = d["git"]["dirty_files"]
        kinds = Counter(kind(entry_path(e)) for e in lst)
        flagged = [entry_path(e) for e in lst if kind(entry_path(e)) in ("code", "configuration")]
        used_any, cited = False, ""
        if flagged:
            mods, srcs = closure(f"UAV-EnergyCast/scripts/{writer}", commit)
            folder = R + rel.split("/")[0] + "/"
            hit = sorted({p for p in src2 if p.startswith(folder)} | set(re.findall(re.escape(folder) + r"[A-Za-z0-9_./-]+", text)))
            cited = "; ".join(hit)
            for p in flagged:
                stem = Path(p).stem
                imported = [m for m in mods if m.endswith("/" + p.split("/")[-1]) and (m == p or m.endswith(p))]
                named = sorted(m for m, s in srcs.items() if re.search(rf"(?<![\w]){re.escape(stem)}(?![\w])", code_words(s)))
                used = bool(imported or named)
                used_any |= used
                entries.append(dict(record=rel, commit=commit[:7], entry=p, kind=kind(p), taken=t["taken"],
                                    writer=f"scripts/{writer}", modules_read=len(mods), imported_by_run=bool(imported),
                                    named_in_run_code="; ".join(named), used_by_run=used, run_output_cited=bool(hit)))
        full = R + rel
        prefixes = hashed.get(full, set())
        repo_sha = hashlib.sha256((JOURNAL / full).read_bytes()).hexdigest()
        zip_sha = hashlib.sha256(z.read(full)).hexdigest()
        rows.append(dict(record=rel, how_packaged=how, byte_identical_in_archive=identical,
                         local_paths_redacted=man[full]["local_paths_redacted"], field_removed=man[full]["field_removed"],
                         esm2_hashed_values=len(prefixes),
                         esm2_prefix_matches_archive_copy=all(zip_sha.startswith(x) for x in prefixes) if prefixes else "",
                         esm2_prefix_matches_repository_file=all(repo_sha.startswith(x) for x in prefixes) if prefixes else "",
                         commit=commit[:7], writer=f"scripts/{writer}",
                         **t, entries=len(lst), configuration=kinds["configuration"], code=kinds["code"],
                         manuscript_source=kinds["manuscript source"], other=kinds["other"],
                         code_or_configuration_used_by_run=used_any if flagged else "", run_output_cited=cited if flagged else ""))
    non77 = [r for r in rows if not r["record"].startswith("EXP77") and (r["code"] or r["configuration"])]
    summary = dict(
        created_utc=datetime.now().astimezone().isoformat(timespec="seconds"), archive=ZIP.relative_to(JOURNAL).as_posix(),
        archive_sha256=zsha, archive_commit=zip_commit, records=len(rows),
        taken_start=sum(r["taken"] == "start" for r in rows), taken_end=sum(r["taken"] == "end" for r in rows),
        start_records=sorted(r["record"] for r in rows if r["taken"] == "start"),
        records_with_code_or_configuration_outside_exp77=len(non77),
        entries_code_outside_exp77=sum(r["code"] for r in non77), entries_configuration_outside_exp77=sum(r["configuration"] for r in non77),
        entries_manuscript_source_outside_exp77=sum(r["manuscript_source"] for r in non77),
        used_by_run_outside_exp77=[e["entry"] for e in entries if e["used_by_run"] and not e["record"].startswith("EXP77")],
        exp77_entries={r["record"]: [entry_path(e) for e in recs[r["record"]][0]["git"]["dirty_files"]
                                     if kind(entry_path(e)) in ("code", "configuration")] for r in rows if r["record"].startswith("EXP77")},
        packaged_byte_identical=sum(1 for r in rows if r["how_packaged"] == "packaged" and r["byte_identical_in_archive"]),
        packaged=sum(1 for r in rows if r["how_packaged"] == "packaged"),
        packaged_not_identical=sorted(r["record"] for r in rows if r["how_packaged"] == "packaged" and not r["byte_identical_in_archive"]),
        records_hashed_in_esm2=sorted(r["record"] for r in rows if r["esm2_hashed_values"]),
        esm2_prefix_matches_archive_copy=sorted(r["record"] for r in rows if r["esm2_prefix_matches_archive_copy"] is True),
        esm2_prefix_matches_repository_only=sorted(r["record"] for r in rows if r["esm2_prefix_matches_repository_file"] is True
                                                   and r["esm2_prefix_matches_archive_copy"] is not True))
    OUT.mkdir(parents=True)
    for name, data in (("records.csv", rows), ("entries.csv", entries)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("start_records",)}, indent=1))
    for e in entries:
        print(e["record"], e["entry"], e["kind"], "used" if e["used_by_run"] else "not used", e["named_in_run_code"] or "", "cited" if e["run_output_cited"] else "")


if __name__ == "__main__":
    main()
