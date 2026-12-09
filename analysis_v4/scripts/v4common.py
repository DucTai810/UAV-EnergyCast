"""Shared helpers for the v4 analyses: paths, input hashing, run log, bootstrap."""
from __future__ import annotations

import csv
import hashlib
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

JOURNAL = Path(__file__).resolve().parents[2]
V4 = JOURNAL / "analysis_v4"
PROJECT = JOURNAL / "UAV-EnergyCast"
RESULTS = PROJECT / "results"
DERIVED = RESULTS / "EXP33_data_feasibility_v1" / "derived_1hz"
OUT = V4 / "outputs"
RUN_LOG = V4 / "run_log.csv"
B = 10_000
SEED_BASE = 20261204
DIRECTIONS = ("AMOVFLY_to_MDFA", "MDFA_to_AMOVFLY")

sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Inputs:
    """Records every input file an analysis reads, with its SHA-256."""

    def __init__(self):
        self.rows = {}

    def __call__(self, path: Path) -> Path:
        path = Path(path)
        full = path.resolve()
        key = full.relative_to(JOURNAL).as_posix() if full.is_relative_to(JOURNAL) else "../" + full.relative_to(JOURNAL.parent).as_posix()
        if key not in self.rows:
            self.rows[key] = sha256(path)
        return path

    def write(self, folder: Path):
        pd.DataFrame(sorted(self.rows.items()), columns=["path", "sha256"]).to_csv(folder / "inputs_sha256.csv", index=False)


class CheckFailed(RuntimeError):
    pass


def check(condition: bool, message: str):
    if not condition:
        raise CheckFailed(message)
    print("CHECK OK:", message, flush=True)


def log_run(analysis, script, status, checks, outputs, reported, note=""):
    new = not RUN_LOG.exists()
    with open(RUN_LOG, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "analysis", "script", "script_sha256", "exit_status", "checks_passed", "outputs", "reported", "note"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), analysis,
                    Path(script).resolve().relative_to(JOURNAL).as_posix(), sha256(Path(script)),
                    status, checks, outputs, reported, note])


def run(analysis: str, script: str, main, reported="pending-gate"):
    """Run main(); log success or failure, including failed checks."""
    folder = OUT / analysis
    folder.mkdir(parents=True, exist_ok=True)
    try:
        note = main(folder) or ""
    except CheckFailed as exc:
        log_run(analysis, script, "stopped", "no", folder.relative_to(JOURNAL).as_posix(), "no", f"check failed: {exc}")
        raise
    except Exception as exc:
        log_run(analysis, script, "error", "n/a", folder.relative_to(JOURNAL).as_posix(), "no", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
    log_run(analysis, script, "ok", "yes", folder.relative_to(JOURNAL).as_posix(), reported, note)


def cluster_boot_index(n_units: int, seed: int, b: int = B) -> np.ndarray:
    """B x n matrix of resampled unit indices (with replacement)."""
    return np.random.default_rng(seed).integers(0, n_units, size=(b, n_units))


def macro_ci(per_unit: np.ndarray, idx: np.ndarray):
    """Mean over units and percentile 95% CI from a shared resampling index."""
    v = np.asarray(per_unit, float)
    draws = np.nanmean(v[idx], axis=1)
    return float(np.nanmean(v)), float(np.nanquantile(draws, .025)), float(np.nanquantile(draws, .975))


def ci_position(lo: float, hi: float, value: float = .9) -> str:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "n/a"
    if hi < value:
        return "below"
    if lo > value:
        return "above"
    return "contains"
