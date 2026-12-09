"""Final-phase shared helpers (directive docs/final_phase/FINAL_MASTER_PROMPT.md).

Hashing, time, git and environment helpers are reused unchanged from the frozen V5 package; the run log,
experiment registry and folders are the final phase's own. Experiment identifiers EXP69 onward were checked
free in the preflight (scripts/final/fp_preflight.py) before any of them was used.
"""
import csv
import json
from pathlib import Path

from energycast_v5.common import (JOURNAL, PROJECT, RESULTS, environment, git_state, sha256, utc_now,  # noqa: F401
                                  write_json)

RUN_LOG = RESULTS / "logs" / "final_run_log.csv"
RUN_LOG_FIELDS = ("run_id", "utc_start", "utc_end", "script", "script_sha256", "status", "outputs", "note")
CONFIGS = PROJECT / "configs" / "final"
CHECKPOINTS = PROJECT / "checkpoints" / "final"
DOCS = PROJECT / "docs" / "final_phase"
STATUS = RESULTS / "final_phase" / "status.json"
EXPERIMENTS = {
    "EXP69": "EXP69_final_preflight_audit",
    "EXP70": "EXP70_residual_forecasting",
    "EXP71": "EXP71_temporal_context",
    "EXP72": "EXP72_multi_domain",
    "EXP73": "EXP73_online_adaptation",
    "EXP74": "EXP74_local_budget_range",
    "EXP75": "EXP75_mission_audit",
    "EXP76": "EXP76_runtime_and_synthesis",
}


def result_dir(exp: str, suffix: str = "") -> Path:
    """Result folder of a final-phase experiment (a rerun uses a new suffix; the old folder stays)."""
    p = RESULTS / (EXPERIMENTS[exp] + suffix)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def freeze(path: Path, payload: dict) -> dict:
    """Write a protocol file once. If it exists it must be identical (a changed protocol needs a new file)."""
    path = Path(path)
    text = json.dumps(payload, indent=2, default=str)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"Frozen protocol {path} differs from the requested one; preserve it and version the change")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    shown = path.relative_to(PROJECT).as_posix() if PROJECT in path.resolve().parents else str(path)
    return dict(path=shown, sha256=sha256(path))


class RunLog:
    """Append one row per run, success or failure, to results/logs/final_run_log.csv; rows are never removed."""

    def __init__(self, run_id: str, script: Path, note: str = ""):
        self.row = dict(run_id=run_id, utc_start=utc_now(), utc_end="",
                        script=Path(script).resolve().relative_to(PROJECT).as_posix(),
                        script_sha256=sha256(Path(script)), status="started", outputs="", note=note)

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
