"""Shared V5 helpers: paths, hashing, run log, write-once result folders."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]          # UAV-EnergyCast
JOURNAL = PROJECT.parent                               # git repository root
RESULTS = PROJECT / "results"
RUN_LOG = RESULTS / "logs" / "v5_run_log.csv"
RUN_LOG_FIELDS = ("run_id", "utc_start", "utc_end", "script", "script_sha256", "status", "outputs", "note")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=JOURNAL, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as error:
            return f"unavailable: {error}"
    return dict(branch=run("branch", "--show-current"), commit=run("rev-parse", "HEAD"),
                dirty_files=[line for line in run("status", "--porcelain").splitlines() if line])


def environment() -> dict:
    info = dict(python=sys.version.split()[0], platform=platform.platform(),
                processor=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                logical_cpus=os.cpu_count())
    for name in ("numpy", "pandas", "scipy", "torch", "xgboost", "sklearn", "matplotlib"):
        try:
            info[name] = __import__(name).__version__
        except ImportError:
            info[name] = "not installed"
    return info


def new_result_dir(name: str, allow_existing: bool = False) -> Path:
    """V5 result folders are write-once unless a resumable step says otherwise."""
    if not (name.startswith("EXP5") or name.startswith("EXP60")):
        raise ValueError("V5 writes only EXP51-EXP60 result folders")
    root = RESULTS / name
    if root.exists() and not allow_existing:
        raise FileExistsError(f"{root} exists; preserve it and use a new version suffix")
    root.mkdir(parents=True, exist_ok=allow_existing)
    return root


class RunLog:
    """Append one row per run, success or failure; rows are never removed."""

    def __init__(self, run_id: str, script: Path, note: str = ""):
        self.row = dict(run_id=run_id, utc_start=utc_now(), utc_end="", script=Path(script).relative_to(PROJECT).as_posix(),
                        script_sha256=sha256(script), status="started", outputs="", note=note)

    def close(self, status: str, outputs: str = "", note: str | None = None):
        self.row.update(utc_end=utc_now(), status=status, outputs=outputs)
        if note is not None:
            self.row["note"] = note
        RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
        new = not RUN_LOG.exists()
        with RUN_LOG.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=RUN_LOG_FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(self.row)


def write_json(path: Path, payload) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
