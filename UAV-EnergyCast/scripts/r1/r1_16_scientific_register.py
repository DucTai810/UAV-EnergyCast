"""R1 checkpoint B, answer 3: the file that Table S9 of Online Resource 1 and the article build read instead of the full register.

Reads results/final_phase/final_gate_registry.json (unchanged) and writes results/R1_register/scientific_decisions.json with the
pre-specified scientific decisions only. Every field of a kept entry is copied verbatim; nothing is written by hand. Two entries
concern the preparation of the article and are left out (FG11 and FG13); the full register stays
in the project repository. For the integrity entry (FG01) the file adds the one-sentence rationale of the checkpoint A answer,
generated here from the stored integrity finding (results/R1_integrity_check/integrity_finding.json); the recorded rationale
and decision are kept beside it.

Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_16_scientific_register.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
JOURNAL = PROJECT.parent
SRC = PROJECT / "results" / "final_phase" / "final_gate_registry.json"
INTEGRITY = PROJECT / "results" / "R1_integrity_check" / "integrity_finding.json"
OUT = PROJECT / "results" / "R1_register" / "scientific_decisions.json"
LEAVE_OUT = {"FG13": "concerns the preparation of the article (submission items)",       # by id, so that this packaged
             "FG11": "concerns the preparation of the article (novelty and literature audit of the manuscript)"}   # script holds no entry name


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return str(p.relative_to(JOURNAL)).replace("\\", "/")


def main():
    reg = json.loads(SRC.read_text(encoding="utf-8"))
    f = json.loads(INTEGRITY.read_text(encoding="utf-8"))
    ids = [g["id"] for g in reg["gates"]]
    assert len(ids) == len(set(ids)) == 13 and set(LEAVE_OUT) <= set(ids), ids
    assert f["depends_on_change"] is False and f["register"]["gate"] == "FG01" and f["register"]["sha256"] == sha(SRC)
    keep, out_ = [], []
    for g in reg["gates"]:
        if g["id"] in LEAVE_OUT:
            out_.append(dict(id=g["id"], reason=LEAVE_OUT[g["id"]]))   # ids only: the names stay in the full register
            continue
        e = dict(g)
        if g["id"] == f["register"]["gate"]:
            assert g["name"] == f["register"]["name"] and g["decision"] == f["register"]["decision"]
            c = f["changed_file"]
            e["rationale_revision"] = (
                f"One code file ({c['path'].removeprefix('UAV-EnergyCast/')}) changed {c['commit_of_edit']['minutes_after_inventory']:g} min "
                "after the inventory; the change affected only how file paths are displayed, and no reported number depends on it.")
            e["rationale_revision_source"] = rel(INTEGRITY)
        keep.append(e)
    doc = dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        written_by=rel(Path(__file__)),
        source=rel(SRC), source_sha256=sha(SRC), integrity_finding=rel(INTEGRITY), integrity_finding_sha256=sha(INTEGRITY),
        note=("Pre-specified scientific decisions of the final decision register, copied field by field from the source file. "
              "The full register, including the entries left out here, is kept unchanged in the project repository."),
        decisions_of_final_studies=reg["decisions_of_final_studies"],
        entries=keep, left_out=out_, entries_in_source=len(reg["gates"]),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(keep)} of {len(reg['gates'])} entries kept; left out: {[x['id'] for x in out_]}")


if __name__ == "__main__":
    main()
