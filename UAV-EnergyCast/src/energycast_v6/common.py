"""V6 shared helpers. The hashing, time, git and environment helpers are reused from V5 unchanged
(src/energycast_v5/common.py is frozen); only the run log is V6's own."""
import csv
from pathlib import Path

from energycast_v5.common import (JOURNAL, PROJECT, RESULTS, environment, git_state, sha256, utc_now,  # noqa: F401
                                  write_json)

RUN_LOG = RESULTS / "logs" / "v6_run_log.csv"
RUN_LOG_FIELDS = ("run_id", "utc_start", "utc_end", "script", "script_sha256", "status", "outputs", "note")
CONFIGS = PROJECT / "configs" / "v6"
CHECKPOINTS = PROJECT / "checkpoints" / "v6"
DOCS = PROJECT / "docs"
V6_EXPERIMENTS = {  # provisional identifiers of Master Prompt V6 section 6; the preflight checks they are free
    "EXP61": "EXP61_adaptive_energy_motion",
    "EXP62": "EXP62_regime_aware_forecasting",
    "EXP63": "EXP63_adaptive_range",
    "EXP64": "EXP64_joint_uncertainty",
    "EXP65": "EXP65_independent_validation",
    "EXP66": "EXP66_robust_mission_decisions",
    "EXP67": "EXP67_runtime_application",
    "EXP68": "EXP68_final_synthesis",
}


def result_dir(exp: str, suffix: str = "") -> Path:
    """Result folder of a V6 experiment; write-once by convention (a rerun uses a new suffix, the old folder stays)."""
    p = RESULTS / (V6_EXPERIMENTS[exp] + suffix)
    p.mkdir(parents=True, exist_ok=True)
    return p


class RunLog:
    """Append one row per run, success or failure, to results/logs/v6_run_log.csv; rows are never removed."""

    def __init__(self, run_id: str, script: Path, note: str = ""):
        self.row = dict(run_id=run_id, utc_start=utc_now(), utc_end="", script=Path(script).resolve().relative_to(PROJECT).as_posix(),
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
