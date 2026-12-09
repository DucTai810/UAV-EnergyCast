"""Smart City final-phase helpers.

Hashing, time, git and environment helpers are reused unchanged from the frozen V5 package; the run log, experiment
registry, folders and write-once protocol helper are this phase's own. Experiment identifiers EXP77 onward were checked
free by scripts/smart_city/sc_preflight.py before any of them was used.
"""
import csv
import json
from pathlib import Path

from energycast_v5.common import (JOURNAL, PROJECT, RESULTS, environment, git_state, sha256, utc_now,  # noqa: F401
                                  write_json)

DIRECTIVE = PROJECT / "UAV_ENERGYCAST_FINAL_SMART_CITY_AND_SUBMISSION.md"
RUN_LOG = RESULTS / "logs" / "final_smart_city_run_log.csv"
RUN_LOG_FIELDS = ("run_id", "utc_start", "utc_end", "script", "script_sha256", "status", "outputs", "note")
CONFIGS = PROJECT / "configs" / "smart_city"
DOCS = PROJECT / "docs"
STATUS = RESULTS / "final_smart_city_completion_status.json"
STORE = PROJECT / "checkpoints" / "smart_city"          # derived arrays (git-ignored); their hashes are tracked
EXPERIMENTS = {  # descriptive group names of directive section 24
    "EXP77": "EXP77_mission_simulator_correction",
    "EXP78": "EXP78_mission_scenario_validity",
    "EXP79": "EXP79_reliability_aware_selection",
    "EXP80": "EXP80_local_budget_mission_integration",
    "EXP81": "EXP81_risk_aware_mission_allocation",
    "EXP82": "EXP82_mission_completion_risk",
    "EXP83": "EXP83_charging_and_reassignment",
    "EXP84": "EXP84_end_to_end_performance",
    "EXP85": "EXP85_smart_city_application_validation",
    "EXP86": "EXP86_manuscript_submission_audit",
}
GROUP_NAMES = {
    "EXP77": "Mission Simulator Correction", "EXP78": "Mission Scenario Validity", "EXP79": "Reliability-Aware Forecast Selection",
    "EXP80": "Local Energy-Budget Mission Integration", "EXP81": "Risk-Aware Mission Allocation",
    "EXP82": "Mission Completion-Risk Evaluation", "EXP83": "Charging and Reassignment Evaluation",
    "EXP84": "End-to-End Computational Performance", "EXP85": "Smart City Application Validation",
    "EXP86": "Scientific Manuscript and Submission Audit",
}
# paths created by this phase: excluded from its initial manifest of earlier artifacts (they are expected to change)
NEW_PATH_PREFIXES = ("UAV-EnergyCast/src/energycast_smartcity", "UAV-EnergyCast/scripts/smart_city", "UAV-EnergyCast/configs/smart_city",
                     "UAV-EnergyCast/tests/smart_city", "UAV-EnergyCast/web/smart_city", "UAV-EnergyCast/docs/smart_city_final",
                     "UAV-EnergyCast/manuscript", "UAV-EnergyCast/checkpoints/smart_city", "UAV-EnergyCast/results/final_smart_city",
                     "UAV-EnergyCast/results/logs/final_smart_city", "UAV-EnergyCast/reproducibility/smart_city",
                     "UAV-EnergyCast/docs/FINAL_SMART_CITY", "UAV-EnergyCast/docs/FINAL_SCREENSHOT", "UAV-EnergyCast/docs/FINAL_AUTHOR",
                     "UAV-EnergyCast/docs/FINAL_SUBMISSION", "UAV-EnergyCast/docs/FINAL_SMART", "UAV-EnergyCast/UAV_ENERGYCAST_FINAL_SMART_CITY",
                     "Paper_JINT_submission") + tuple(f"UAV-EnergyCast/results/{v}" for v in EXPERIMENTS.values())


def result_dir(exp: str, suffix: str = "") -> Path:
    """Result folder of a Smart City experiment (a rerun uses a new suffix; the old folder stays)."""
    p = RESULTS / (EXPERIMENTS[exp] + suffix)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    path = Path(path).resolve()
    return path.relative_to(JOURNAL).as_posix() if JOURNAL in path.parents else str(path)


def freeze(path: Path, payload: dict) -> dict:
    """Write a protocol file once. If it exists it must be identical (a changed protocol needs a new, versioned file)."""
    path = Path(path)
    text = json.dumps(payload, indent=2, default=str)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"Frozen protocol {path} differs from the requested one; preserve it and version the change")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return dict(path=rel(path), sha256=sha256(path))


class RunLog:
    """Append one row per run, success or failure, to results/logs/final_smart_city_run_log.csv; rows are never removed."""

    def __init__(self, run_id: str, script: Path, note: str = ""):
        self.row = dict(run_id=run_id, utc_start=utc_now(), utc_end="", script=rel(script), script_sha256=sha256(Path(script)),
                        status="started", outputs="", note=note)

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
