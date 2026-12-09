"""EXP68 final synthesis: Gates V6-A, V6-L, V6-M and V6-N, and results/v6_completion_status.json.

Every gate rule is the one frozen in configs/v6/V6_gates.json (commit ce6d01e, before the first V6 fit).

    python exp68_synthesis.py integrity                  Gate V6-A: preserved artifacts against reproducibility/v6_initial_manifest.json
    python exp68_synthesis.py regenerate                 rebuild EXP63, EXP64 and EXP66 tables from their stored per-origin / decision
                                                         records with the original table code, and compare with the stored tables
    python exp68_synthesis.py freshenv <python> <log>    record a tests/v6 unittest run in a freshly built environment (V6-M (i))
    python exp68_synthesis.py status                     Gates V6-L, V6-M, V6-N and the completion status file

Writes results/EXP68_final_synthesis/ and results/v6_completion_status.json.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
import _v6path  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energycast_v6.common import JOURNAL, PROJECT, RESULTS, RunLog, git_state, sha256, utc_now, write_json  # noqa: E402

OUT = RESULTS / "EXP68_final_synthesis"
GATES = json.loads((PROJECT / "configs/v6/V6_gates.json").read_text(encoding="utf-8"))
PAPER = JOURNAL / "Paper_JIRS_v6"


def jl(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ------------------------------------------------------------------ V6-A
def integrity():
    log = RunLog("EXP68-integrity", Path(__file__), note="Gate V6-A")
    try:
        man = jl(PROJECT / "reproducibility/v6_initial_manifest.json")
        changed, missing = [], []
        for e in man["files"]:
            p = JOURNAL.parent / e["path"]
            if not p.exists():
                missing.append(e["path"])
            elif sha256(p) != e["sha256"]:
                changed.append(e["path"])
        ck = pd.read_csv(PROJECT / "reproducibility/v5_checkpoint_manifest.csv")
        pc = next(c for c in ck.columns if "path" in c.lower())
        hc = next(c for c in ck.columns if c.lower() in ("sha256", "file_sha256"))
        ck_bad = [r[pc] for _, r in ck.iterrows() if not (PROJECT / r[pc]).exists() or sha256(PROJECT / r[pc]) != r[hc]]
        rel = jl(PROJECT / "reproducibility/v5_release_manifest.json")
        z = PROJECT / "release/v5" / rel["archive"]
        release_ok = z.exists() and sha256(z) == rel["archive_sha256"]
        runlog = pd.read_csv(RESULTS / "logs/v6_run_log.csv")
        exp01_rerun = bool(runlog.run_id.astype(str).str.match(r"EXP01(?!\d)").any())
        neg = "Journal/UAV-EnergyCast/docs/V5_NEGATIVE_RESULTS.md"
        neg_entry = [e for e in man["files"] if e["path"] == neg]
        neg_ok = bool(neg_entry) and neg not in changed and neg not in missing
        checks = dict(manifest_files_unchanged=not changed and not missing, v5_checkpoints_unchanged=not ck_bad,
                      v5_release_archive_unchanged=release_ok, exp01_not_rerun=not exp01_rerun, v5_negative_results_unchanged=neg_ok)
        gate = dict(created_utc=utc_now(), rule=GATES["V6_A_historical_integrity"]["rule"], git=git_state(),
                    manifest="reproducibility/v6_initial_manifest.json", manifest_files=len(man["files"]),
                    changed=changed, missing=missing, v5_checkpoints_listed=len(ck), v5_checkpoints_mismatched=ck_bad,
                    v5_release_archive=rel["archive"], checks=checks, V6_A="PASS" if all(checks.values()) else "FAIL")
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / "gate_A.json", gate)
        print(gate["V6_A"], checks, len(changed), len(missing))
        log.close("completed", "results/EXP68_final_synthesis/gate_A.json", note=f"V6-A {gate['V6_A']}")
    except Exception as error:
        log.close("error", note=repr(error)[:400])
        raise


# ------------------------------------------------------------------ V6-M (ii): regeneration from stored records
def compare(new: pd.DataFrame, old: pd.DataFrame, keys: list[str], cols: list[str]) -> dict:
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    both = m[m["_merge"] == "both"]
    worst = {}
    for c in cols:
        a = pd.to_numeric(both[f"{c}_old"], errors="coerce").astype(float)
        b = pd.to_numeric(both[f"{c}_new"], errors="coerce").astype(float)
        same_nan = a.isna() & b.isna()
        d = (a - b).abs().where(~same_nan, 0.0)
        worst[c] = float(d.max()) if len(d) else 0.0
        if (a.isna() != b.isna()).any():
            worst[c] = float("inf")
    return dict(rows_old=len(old), rows_new=len(new), unmatched=int((m["_merge"] != "both").sum()), max_abs_difference=worst,
                identical=bool((m["_merge"] == "both").all() and all(v <= 1e-9 for v in worst.values())))


def regenerate():
    log = RunLog("EXP68-regenerate", Path(__file__), note="V6-M (ii) regeneration from stored records")
    try:
        import exp55_range as X55  # V5 range-table code, imported unchanged (as used by EXP63)
        import exp58_missions as X58  # V5 mission summary code, imported unchanged (as used by EXP66)
        out = dict(created_utc=utc_now(), scope="tables rebuilt from stored per-origin / per-decision records with the code that wrote them; "
                                                "model predictions themselves are not recomputed here", checks={})
        r63 = RESULTS / "EXP63_adaptive_range"
        o = pd.read_csv(r63 / "per_origin_tasks_B_C_D.csv.gz")
        new = X55.macro_table(X55.flight_table(o))
        old = pd.read_csv(r63 / "range_metrics_macro_flight.csv")
        keys = ["direction", "split", "budget_wh", "task", "combo"]
        cols = [c for c in ("mae", "bias", "over_rate", "optimistic_mean", "flights", "origins") if c in old.columns]
        out["checks"]["EXP63_range_metrics_macro_flight"] = compare(new, old, keys, cols)
        r66 = RESULTS / "EXP66_robust_mission_decisions"
        f = pd.read_csv(r66 / "mission_decisions.csv.gz")
        prim = f[f.mission_type.isin(X58.CFG["primary_mission_types"])]
        new = X58.episode_metrics(prim, ["scenario", "route", "mapping", "policy"])
        old = pd.read_csv(r66 / "primary_mission_summary.csv")
        cols = [c for c in ("requests", "assigned", "evaluable_assignments", "censored_assignments", "completion_rate_all",
                            "reserve_violation_rate_evaluable", "false_rejection_rate") if c in old.columns]
        out["checks"]["EXP66_primary_mission_summary"] = compare(new, old, ["scenario", "route", "mapping", "policy"], cols)
        rc = jl(r66 / "exp58_reproduction_recheck.json")
        out["checks"]["EXP58_decisions_reproduced_by_EXP66"] = dict(identical=bool(rc and rc["reproduced"]),
                                                                    source="results/EXP66_robust_mission_decisions/exp58_reproduction_recheck.json")
        out["not_regenerated"] = ["EXP61/EXP62 forecast metrics (need the raw telemetry windows; scored once, gate-before-score order recorded "
                                  "in score_verification.json)", "EXP64 interval metrics", "EXP65 KIOS metrics", "EXP67 timings (hardware-dependent)"]
        out["all_identical"] = all(v["identical"] for v in out["checks"].values())
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / "regeneration_checks.json", out)
        print(json.dumps({k: v["identical"] for k, v in out["checks"].items()}))
        log.close("completed", "results/EXP68_final_synthesis/regeneration_checks.json", note=f"all identical {out['all_identical']}")
    except Exception as error:
        log.close("error", note=repr(error)[:400])
        raise


# ------------------------------------------------------------------ V6-M (i): fresh environment
def freshenv(python: str, log_path: str):
    log = RunLog("EXP68-freshenv", Path(__file__), note=f"tests/v6 in {python}")
    try:
        # the tests are unittest modules (as in V5); pytest is not part of the locked environment
        r = subprocess.run([python, "-m", "unittest", "discover", "-s", "tests/v6"], cwd=PROJECT, capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()[-15:]
        ran = next((ln for ln in tail if ln.startswith("Ran ")), "")
        freeze = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        out = dict(created_utc=utc_now(), python=python, build_log=log_path, command="python -m unittest discover -s tests/v6",
                   returncode=r.returncode, tests_ran=ran, pytest_tail=tail,
                   passed=r.returncode == 0, pip_freeze_sha256=__import__("hashlib").sha256(freeze.encode()).hexdigest(),
                   lock_file="reproducibility/v6_environment_lock.txt")
        write_json(OUT / "fresh_environment_tests.json", out)
        print(out["passed"], tail[-1] if tail else "")
        log.close("completed", "results/EXP68_final_synthesis/fresh_environment_tests.json", note=f"passed {out['passed']}")
    except Exception as error:
        log.close("error", note=repr(error)[:400])
        raise


# ------------------------------------------------------------------ V6-L, V6-M, V6-N and completion status
def decision(path, key):
    d = jl(RESULTS / path)
    if d is None:
        return "MISSING"
    for k in key.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d or "MISSING"


GATE_SOURCES = {"V6-A": ("EXP68_final_synthesis/gate_A.json", "V6_A"), "V6-B": ("EXP61_adaptive_energy_motion/gates_B_C_D.json", "V6_B"),
                "V6-C": ("EXP61_adaptive_energy_motion/gates_B_C_D.json", "V6_C"), "V6-D": ("EXP61_adaptive_energy_motion/gates_B_C_D.json", "V6_D"),
                "V6-E": ("EXP62_regime_aware_forecasting/gate_E.json", "V6_E"), "V6-F": ("EXP63_adaptive_range/gate_F.json", "V6_F"),
                "V6-G": ("EXP64_joint_uncertainty/gate_G.json", "V6_G"), "V6-H": ("EXP65_independent_validation/independent_results.json", "V6_H"),
                "V6-I": ("EXP66_robust_mission_decisions/gate_I.json", "decision"),
                "V6-J": ("EXP67_runtime_application/gate_JK.json", "V6_J"), "V6-K": ("EXP67_runtime_application/gate_JK.json", "V6_K")}

DELIVERABLES = ["V6_PREFLIGHT_AUDIT.md", "V6_COMPLETION_TRACKER.md", "EXP61_ACEM_NET_METHOD.md", "EXP61_MULTI_TASK_COMPARISON.md",
                "EXP62_GENERALIZATION_REPORT.md", "EXP63_RANGE_ESTIMATION_REPORT.md", "EXP64_RANGE_CALIBRATION_REPORT.md",
                "EXP65_INDEPENDENT_VALIDATION_REPORT.md", "EXP66_SMART_CITY_POLICY_EVALUATION.md", "EXP67_CPU_BENCHMARK_REPORT.md",
                "EXP67_END_TO_END_APPLICATION_REPORT.md", "EXP68_FINAL_SCIENTIFIC_SYNTHESIS.md", "V6_LITERATURE_AND_NOVELTY_AUDIT.md",
                "V6_DATASET_PROVENANCE_AND_RIGHTS.md", "V6_CONTRIBUTION_MATRIX.md", "V6_NEGATIVE_RESULTS.md", "V6_LIMITATIONS.md",
                "V6_REPRODUCIBILITY_REPORT.md", "V6_JOURNAL_READINESS_REPORT.md", "V6_FINAL_PROJECT_REPORT.md", "V6_SUBMISSION_CHECKLIST.md",
                "V6_RELEASE_MANIFEST.md"]


def gate_L(dec):
    """Frozen rule: PASS needs a specific methodological distinction from the audit AND V6-B or V6-D PASS; PARTIAL if the supported
    contributions are empirical; FAIL if no finding beyond V5 is supported."""
    audit = (PROJECT / "docs/V6_LITERATURE_AND_NOVELTY_AUDIT.md").read_text(encoding="utf-8")
    method_distinction = "Genuinely new methodological contributions | **none claimed.**" not in audit
    b = jl(RESULTS / "EXP61_adaptive_energy_motion/gates_B_C_D.json")
    findings = []
    m = b["directions"]["M100D_to_AMOVFLY"]
    if m["B_full"]:
        r = m["B"]["B1_bootstrap"]
        findings.append(dict(id="F1", kind="empirical, within-domain", gate="V6-B (one direction)",
                             statement="trained on M100D, ACEM-Net lowered the source-validation 60-s distance error of the matched speed-only encoder",
                             evidence=f"ratio {r['ratio']:.3f}, difference CI [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] m, {r['n_flights']} flights"))
    if dec["V6-C"] == "PASS":
        findings.append(dict(id="F2", kind="empirical", gate="V6-C", statement="the adaptive model kept 60-s energy accuracy within the frozen limits",
                             evidence="gates_B_C_D.json C1/C2 ratios"))
    if m["D_success"]:
        r = m["D"]["ACEM_G_vs_ACEM_noR"]
        findings.append(dict(id="F3", kind="empirical, within-domain", gate="V6-D (one direction)",
                             statement="trained on M100D, regime-conditioned gates lowered the distance error relative to unconditioned gates",
                             evidence=f"ratio {r['ratio']:.3f}, CI [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] m"))
    findings.append(dict(id="F4", kind="empirical, negative", gate="V6-F, V6-G, V6-H, V6-I",
                         statement="adaptive range, joint range intervals, an untouched independent dataset and mission decisions did not support the method",
                         evidence=", ".join(f"{g} {dec[g]}" for g in ("V6-F", "V6-G", "V6-H", "V6-I"))))
    passes_method = method_distinction and (dec["V6-B"] == "PASS" or dec["V6-D"] == "PASS")
    beyond_v5 = len([f for f in findings if f["id"] in ("F1", "F3")]) > 0 or dec["V6-H"] in ("PASS", "FAIL")
    decision_ = "PASS" if passes_method else "PARTIAL" if beyond_v5 else "FAIL"
    return dict(rule=GATES["V6_L_scientific_distinction"]["rule"], methodological_distinction_in_audit=method_distinction,
                findings=findings, V6_L=decision_,
                note="the untouched KIOS 2024 evaluation (V6-H) is a finding beyond V5 even though it is negative")


def gate_M():
    fe = jl(OUT / "fresh_environment_tests.json")
    rg = jl(OUT / "regeneration_checks.json")
    tex = PAPER / "uav_energycast_jint_v6.tex"
    pdf = PAPER / "uav_energycast_jint_v6.pdf"
    logf = PAPER / "build_log.txt"
    compiled = pdf.exists() and tex.exists() and pdf.stat().st_mtime >= tex.stat().st_mtime and logf.exists() and \
        not re.search(r"^! ", logf.read_text(encoding="utf-8", errors="ignore"), re.M)
    rel = jl(PROJECT / "release/v6/release_manifest.json")
    checksums = False
    if rel:
        checksums = all((PROJECT / "release/v6" / f["file"]).exists() and sha256(PROJECT / "release/v6" / f["file"]) == f["sha256"] for f in rel["files"])
    i, ii, iii, iv = bool(fe and fe["passed"]), bool(rg and rg["all_identical"] and not rg.get("not_regenerated")), compiled, checksums
    ii_partial = bool(rg and rg["all_identical"])
    dec = "PASS" if (i and ii and iii and iv) else "PARTIAL" if (i and iv) else "FAIL"
    return dict(rule=GATES["V6_M_reproducibility"]["rule"], i_fresh_environment_tests=i, ii_tables_regenerate_identically=ii,
                ii_partial_regeneration_identical=ii_partial, ii_not_regenerated=(rg or {}).get("not_regenerated"),
                iii_manuscript_compiles=iii, iv_release_checksums_verify=iv, V6_M=dec,
                limitation="third-party reproduction needs AMOVFLY, M100D and KIOS from their original sources; they are not redistributed")


def gate_N():
    tex = PAPER / "uav_energycast_jint_v6.tex"
    pend = PAPER / "pending_keys.csv"
    claims = PAPER / "claim_checks.csv"
    technical = dict(final_build=tex.exists(), no_pending_keys=pend.exists() and len(pd.read_csv(pend)) == 0,
                     claims_hold=claims.exists() and bool(pd.read_csv(claims).holds.all()),
                     jint_checklist=(PAPER / "JINT_REQUIREMENTS_CHECKLIST.md").exists(),
                     data_rights_statement=tex.exists() and "Data availability" in tex.read_text(encoding="utf-8"))
    author_items = ["author names and affiliations", "corresponding author", "author contributions (CRediT)", "funding", "competing interests",
                    "ethics/institutional requirements", "AI-use disclosure wording", "dataset reuse rights (AMOVFLY, M100D)",
                    "conference-extension reuse permission", "code/data release (DOI, licence)", "final approval by all authors"]
    todo = tex.read_text(encoding="utf-8").count(r"\todo{") if tex.exists() else None
    dec = "FAIL" if not all(technical.values()) else "BLOCKED"
    return dict(rule=GATES["V6_N_journal_readiness"]["rule"], technical=technical, author_controlled_unconfirmed=author_items,
                todo_markers_in_manuscript=todo, V6_N=dec,
                note="BLOCKED never authorises submission; submission, publication and payment need the authors' explicit approval")


def status():
    log = RunLog("EXP68-status", Path(__file__), note="Gates V6-L, V6-M, V6-N; completion status")
    try:
        dec = {g: decision(*src) for g, src in GATE_SOURCES.items()}
        L, M, N = gate_L(dec), gate_M(), gate_N()
        dec.update({"V6-L": L["V6_L"], "V6-M": M["V6_M"], "V6-N": N["V6_N"]})
        OUT.mkdir(parents=True, exist_ok=True)
        for name, g in (("gate_L.json", L), ("gate_M.json", M), ("gate_N.json", N)):
            write_json(OUT / name, dict(created_utc=utc_now(), **g))
        docs = {d: (PROJECT / "docs" / d).exists() for d in DELIVERABLES}
        sci = {g: dec[g] for g in ("V6-B", "V6-C", "V6-D", "V6-E", "V6-F", "V6-G", "V6-H", "V6-I", "V6-L")}
        st = dict(created_utc=utc_now(), git=git_state(), gates=dec,
                  gate_rules="configs/v6/V6_gates.json (frozen before the first V6 fit)",
                  separation=dict(
                      technical_completion=dict(deliverable_docs=docs, all_docs_present=all(docs.values()),
                                                gates={g: dec[g] for g in ("V6-A", "V6-J", "V6-K", "V6-M")}),
                      scientific_confirmation=dict(gates=sci, adaptive_method_advanced=dec["V6-B"] == "PASS",
                                                   independent_confirmation=dec["V6-H"] == "PASS",
                                                   summary="no V6 method passed advancement; supported contributions are empirical (Gate V6-L)"),
                      journal_readiness=dict(gate=dec["V6-N"], manuscript="Journal/Paper_JIRS_v6/uav_energycast_jint_v6.pdf",
                                             never_submitted=True, never_published=True, no_payment=True)),
                  outcome_class="F with E (Master Prompt V6 section 22): the adaptive methods did not pass; findings are reported as a bounded "
                                "empirical investigation with negative results")
        write_json(RESULTS / "v6_completion_status.json", st)
        print(json.dumps(dec))
        log.close("completed", "results/v6_completion_status.json; results/EXP68_final_synthesis/gate_{L,M,N}.json", note=json.dumps(dec))
    except Exception as error:
        log.close("error", note=repr(error)[:400])
        raise


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "integrity":
        integrity()
    elif stage == "regenerate":
        regenerate()
    elif stage == "freshenv":
        freshenv(sys.argv[2], sys.argv[3])
    elif stage == "status":
        status()
    else:
        raise SystemExit(__doc__)
