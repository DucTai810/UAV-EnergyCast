"""EXP60 synthesis (Master Prompt 19, 23, 24): Gate J, the final method decision, and the V5 contribution matrix.

Usage (from the project root):
    python scripts/v5/exp60_synthesis.py decide    # Gate J and the Master Prompt 24 decision; needs Gates A-I
    python scripts/v5/exp60_synthesis.py matrix    # docs/V5_CONTRIBUTION_MATRIX.md from the gate and result files
    python scripts/v5/exp60_synthesis.py gate_k    # Gate K (journal readiness); run after the final manuscript and ESM build

Nothing here re-decides an earlier gate. Gate J applies the candidate-distinction-to-gate mapping and the FAIL rule
that docs/V5_LITERATURE_AND_NOVELTY_AUDIT.md fixed in commit 29b812e (2026-12-04 09:53 UTC), before Gate B was
evaluated (10:45 UTC). The PASS/PARTIAL boundary is not in that commit; it is fixed here, after Gates B-H were known,
and is reported as such."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from energycast_v5.common import utc_now, write_json  # noqa: E402

RES = ROOT / "results"
OUT = RES / "EXP60_synthesis"
DOCS = ROOT / "docs"
PAPER = ROOT.parent / "Paper_JIRS_v5"
AUDIT = "docs/V5_LITERATURE_AND_NOVELTY_AUDIT.md"
AUDIT_COMMIT = "29b812e"

GATE_FILES = {
    "A": ("EXP51_motion_audit/gate_A.json", "decision", "Motion-data validity"),
    "B": ("EXP52_speed_forecasting/gate_B.json", "overall", "Speed forecasting usefulness"),
    "C": ("EXP53_joint_energy_motion/gates_C_D.json", "gate_C_overall", "Joint learning benefit"),
    "D": ("EXP53_joint_energy_motion/gates_C_D.json", "gate_D_overall", "Energy forecasting preservation"),
    "E": ("EXP55_trajectory_range/gate_E.json", "overall", "Conditional range improvement"),
    "F": ("EXP56_joint_uncertainty/gate_F.json", "decision", "Uncertainty usefulness"),
    "G": ("EXP57_generalization/gate_G.json", "decision", "Generalization"),
    "H": ("EXP58_mission_decisions/gate_H.json", "decision", "Mission decision usefulness"),
    "I": ("EXP59_cpu_application/gate_I.json", "decision", "Computational feasibility"),
}

# Audit section 4.3 at commit 29b812e. "prefix" must occur verbatim in that version; it is checked at run time.
DISTINCTIONS = [
    dict(id="D1", kind="empirical", gates=["B", "E"],
         prefix="| Forecasting ground speed, instead of holding observed speed constant, improves distance and range estimates"),
    dict(id="D2", kind="methodological", gates=["C", "D"],
         prefix="| A shared causal encoder improves 60-s distance without degrading energy, against parameter-matched independent models"),
    dict(id="D3", kind="methodological", gates=["F"],
         prefix="| Joint, flight-grouped calibration of integrated energy **and** distance over 1–60 s"),
    dict(id="D4", kind="empirical", gates=["G"],
         prefix="| Generalization under leakage-safe splits, including a fully independent dataset (KIOS M300)"),
    dict(id="D5", kind="empirical", gates=["H"],
         prefix="| Decision value of motion-aware forecasts in a mission simulation"),
]
SHORT = {"D1": "Forecast speed instead of constant observed speed improves distance and range",
         "D2": "Shared causal encoder improves 60 s distance without degrading energy",
         "D3": "Joint flight-grouped calibration of energy and distance with joint coverage reported",
         "D4": "Generalization under leakage-safe splits, including an independent dataset",
         "D5": "Decision value of motion-aware forecasts in mission simulation"}

TITLES = {  # Master Prompt 19.1, verbatim
    "verified": "UAV-EnergyCast: Causal Joint Energy–Motion Forecasting for Uncertainty-Aware UAV Range Estimation and Smart City Mission Management",
    "mixed": "UAV-EnergyCast: Evaluating Joint Energy and Motion Forecasting for Conditional UAV Range and Fleet Decisions",
    "joint_fails": "Retain the V4 evidence-transfer research question and add the bounded motion-forecasting investigation as a negative or exploratory extension.",
}


def load(rel):
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def gate_values(required=tuple(GATE_FILES)):
    vals = {}
    for g, (path, key, _) in GATE_FILES.items():
        if not (RES / path).exists():
            if g in required:
                raise SystemExit(f"Gate {g} is not decided yet ({path} missing); nothing written")
            vals[g] = None
            continue
        vals[g] = load(path)[key]
    return vals


def audit_text_at_commit():
    r = subprocess.run(["git", "show", f"{AUDIT_COMMIT}:./{AUDIT}"], cwd=ROOT, capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"cannot read {AUDIT} at {AUDIT_COMMIT}: {r.stderr.decode()[:200]}")
    date = subprocess.run(["git", "show", "-s", "--format=%cI", AUDIT_COMMIT], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return r.stdout.decode("utf-8"), date


def literature_status():
    fr = pd.read_csv(ROOT / "research/v5/fulltext_review.csv", encoding="utf-8-sig")
    unread = fr.loc[fr.fulltext_read.str.lower() != "yes", "key"].tolist()
    lv = pd.read_csv(ROOT / "research/v5/literature_verified.csv", encoding="utf-8-sig")
    return dict(verified_references=int(len(lv)), high_closeness=int((lv.closeness == "high").sum()),
                closest_reviewed=int(len(fr)), closest_read_in_full=int(len(fr) - len(unread)), closest_unread=unread)


def scope_notes(g):
    """Restrictions recorded inside the gate files themselves."""
    notes = {}
    ge = load(GATE_FILES["E"][0])
    if ge.get("not_evaluable"):
        notes["E"] = [f"{d}: {ge['directions'][d].get('reason', 'not evaluable')}" for d in ge["not_evaluable"]]
    if g.get("G") is not None:
        gg = load(GATE_FILES["G"][0])
        notes["G"] = [f"G1 {'holds' if gg['G1']['passes'] else 'does not hold'}",
                      "G2 " + ", ".join(f"{k}: {'holds' if v else 'does not hold'}" for k, v in gg["G2"]["per_direction"].items()),
                      f"G3 {'holds' if gg['G3']['passes'] else 'does not hold'}; independent confirmation claimed: {gg['independent_confirmation_claimed']}"]
    return notes


def decide():
    g = gate_values()
    text, audit_date = audit_text_at_commit()
    for d in DISTINCTIONS:
        if d["prefix"] not in text:
            raise SystemExit(f"{d['id']} wording not found in {AUDIT} at {AUDIT_COMMIT}")
    if "If no candidate distinction in §4.3 is supported, Gate J fails" not in text:
        raise SystemExit("FAIL rule not found in the audit at the declared commit")
    gb = load(GATE_FILES["B"][0])["evaluated_utc"]
    lit = literature_status()
    notes = scope_notes(g)
    rows = []
    for d in DISTINCTIONS:
        status = {k: g[k] for k in d["gates"]}
        rows.append(dict(id=d["id"], kind=d["kind"], statement=SHORT[d["id"]], gates=status,
                         supported=all(v == "PASS" for v in status.values()),
                         scope_restrictions=[n for k in d["gates"] for n in notes.get(k, [])]))
    supported = [r for r in rows if r["supported"]]
    method_supported = [r for r in supported if r["kind"] == "methodological"]
    if not supported:
        decision = "FAIL"
    elif method_supported and not lit["closest_unread"]:
        decision = "PASS"
    else:
        decision = "PARTIAL"
    gate_j = dict(
        evaluated_utc=utc_now(),
        rule=dict(
            mapping_and_fail_rule=f"{AUDIT} section 4.3 and section 7 at commit {AUDIT_COMMIT} ({audit_date}); Gate B was evaluated at {gb}",
            supported="a candidate distinction is supported only if every gate mapped to it is PASS",
            FAIL="no candidate distinction is supported (declared in the audit before the experiments)",
            PASS="a methodological distinction (D2 or D3) is supported and every closest paper in research/v5/fulltext_review.csv was read in full (fixed in EXP60, after Gates B-H were known)",
            PARTIAL="otherwise (fixed in EXP60, after Gates B-H were known)",
            architecture="no architectural novelty is claimed in any case (audit section 4.1)"),
        distinctions=rows, literature=lit, decision=decision,
        manuscript_positioning=("controlled joint energy-motion forecasting framework and application-oriented empirical study "
                                "(audit section 4.3 default positioning)") if not method_supported else "method contribution")
    write_json(OUT / "gate_J.json", gate_j)

    # Master Prompt 24: final model-selection decision. Several outcomes can apply at once.
    gB, gC, gD, gE, gF, gH = (load(GATE_FILES[k][0]) for k in "BCDEFH")
    c1_rows = {d: dict(C1=v["C1"], reference=v["C1_reference"], ratio_J_to_reference=v["C1_ratio"])
               for d, v in gC["directions"].items()}
    simple_beaten = {d: bool(v["learned"]["B6"]) for d, v in gB["directions"].items()}
    outcomes = []
    if g["C"] == "PASS" and g["D"] == "PASS" and g["E"] == "PASS":
        outcomes.append(("A", "joint model succeeds: promote the joint framework"))
    if g["C"] != "PASS" and g["B"] == "PASS":
        outcomes.append(("B", "independent power and speed models are used; no multi-task advantage is claimed"))
    if g["B"] != "FAIL" and not all(simple_beaten.values()):
        outcomes.append(("C", "a simple motion predictor matches the neural one in at least one direction; use the simpler method there"))
    if g["E"] == "PASS" and g["F"] != "PASS":
        outcomes.append(("D", "point range estimates are integrated; uncertainty stays experimental and no uncalibrated range interval is displayed"))
    if g["E"] != "PASS":
        outcomes.append(("E", "no deployable motion method improves V4: V4 stays the principal result"))
    arms = {d: v["arms"]["GE_v5"] for d, v in gE["directions"].items()}
    method = dict(
        evaluated_utc=utc_now(), gates=g, outcomes=[dict(outcome=o, meaning=m) for o, m in outcomes],
        evidence=dict(C1_per_direction=c1_rows, learned_speed_beats_best_simple_B6=simple_beaten,
                      downstream_speed_method={d: v.get("downstream_speed_method") for d, v in gB["directions"].items()}),
        v5_method=dict(description="power from the single-task D_power_only encoder; speed from the Gate B downstream speed forecaster; "
                                   "energy and distance integrated over the forecast horizon",
                       gate_E_arm_per_direction=arms),
        application_default=("V5 method" if g["E"] == "PASS" and g["H"] == "PASS" else "V4 constant-speed method; the V5 method is shown as experimental"),
        range_intervals_displayed=g["F"] == "PASS",
        title_case=("verified" if any(o == "A" for o, _ in outcomes) else "joint_fails" if any(o == "E" for o, _ in outcomes) else "mixed"))
    method["title"] = TITLES[method["title_case"]]
    method["title_rule"] = ("Master Prompt 19.1: 'verified' when the joint model's benefit is verified (outcome A); 'joint_fails' when no "
                            "motion method improves V4 (outcome E), since then only a negative or exploratory extension remains; 'mixed' otherwise")
    write_json(OUT / "final_method_decision.json", method)
    print(json.dumps(dict(gate_J=decision, supported=[r["id"] for r in supported], outcomes=[o for o, _ in outcomes],
                          title_case=method["title_case"]), indent=1))


# ---------------------------------------------------------------- contribution matrix
def pct(x, d=1):
    return f"{x * 100:+.{d}f}%"


def ci(b, d=1):
    return f"[{b['ci95_low']:.{d}f}, {b['ci95_high']:.{d}f}]"


def matrix():
    for f in ("gate_J.json", "final_method_decision.json"):
        if not (OUT / f).exists():
            raise SystemExit(f"run 'decide' first ({f} missing)")
    gj, fm = json.loads((OUT / "gate_J.json").read_text(encoding="utf-8")), json.loads((OUT / "final_method_decision.json").read_text(encoding="utf-8"))
    g = fm["gates"]
    gB, gC, gE, gF, gG, gH, gI = (load(GATE_FILES[k][0]) for k in "BCEFGHI")
    ev = {}
    ev[1] = "; ".join(
        f"{d}: learned speed ({v['learned_candidate']}) 60 s distance MAE {v['learned']['distance60_mae']:.1f} m vs persistence "
        f"{v['learned']['persistence_distance60_mae']:.1f} m ({pct(v['learned']['relative_to_persistence'])}, CI of difference "
        f"{ci(v['learned']['bootstrap_vs_persistence'])} m)" for d, v in gB["directions"].items())
    ev[1] += "; power side: " + "; ".join(
        f"{d}: single-task D_power_only 60 s energy MAE {v['energy_mae_60s_wh']['D_power_only']:.3f} Wh vs V4 EXP24 StandardTCN "
        f"{v['energy_mae_60s_wh']['C_EXP24_StandardTCN']:.3f} Wh" for d, v in gC["directions"].items())
    ev[2] = "; ".join(f"{d}: J 60 s distance / {v['C1_reference']} = {v['C1_ratio']:.3f}, CI of difference {ci(v['C1_bootstrap'])} m; "
                      f"integrated-loss claim {'holds' if v['integrated_loss_claim'] else 'does not hold'} "
                      f"(G-F {pct(v['G_minus_F_distance_bootstrap']['relative'])}, CI {ci(v['G_minus_F_distance_bootstrap'], 2)} m)"
                      for d, v in gC["directions"].items())
    ev[3] = "; ".join(
        (f"{d}: Task C MAE {pct(v['endpoints']['C_distance_m']['relative'])} (difference {v['endpoints']['C_distance_m']['difference']:.1f} m, "
         f"CI {ci(v['endpoints']['C_distance_m'])} m), Task D MAE {pct(v['endpoints']['D_range_m']['relative'])} (difference "
         f"{v['endpoints']['D_range_m']['difference']:.1f} m, CI {ci(v['endpoints']['D_range_m'])} m) vs constant observed speed, "
         f"{v['eligible_validation_flights']} source-validation flights")
        if v["decision"] != "NOT_EVALUABLE" else f"{d}: not evaluable ({v['reason']})" for d, v in gE["directions"].items())
    fparts = []
    for d, v in gF["directions"].items():
        fh = v["fixed_horizon"]
        if v["range_evaluable"]:
            best = max(v["candidates"], key=lambda c: c["coverage"])
            failed = [k for k, ok in best["criteria"].items() if not ok]
            rng = (f"range intervals {'pass' if v['range_pass'] else 'fail'} (the highest-coverage candidate, {best['method']}, "
                   f"covers {best['coverage']:.3f} and fails {', '.join(failed) or 'no'} criteria)")
        else:
            rng = f"range intervals not evaluable ({v['validation_anchors_scored']} validation anchor)"
        fparts.append(f"{d}: {rng}; fixed-horizon 90% 60 s distance interval coverage {fh['coverage_macro']:.3f}, "
                      f"width/mean observed {fh['width_over_mean_observed']:.2f}, optimistic lower-bound rate "
                      f"{fh['optimistic_lower_rate']:.3f}: {'passes' if fh['passes'] else 'fails'}")
    ev[4] = "; ".join(fparts)
    ev[5] = (f"G1 {gG['G1']['folds_J_distance_better_than_E']}/{gG['G1']['folds']} folds J distance better than E, "
             f"{gG['G1']['folds_J_energy_within_105pct_of_D']}/{gG['G1']['folds']} folds energy within 1.05 x D; "
             + "G2 " + ", ".join(f"{k} {'holds' if v else 'does not hold'}" for k, v in gG["G2"]["per_direction"].items())
             + f"; G3 {'holds' if gG['G3']['passes'] else 'does not hold'} (KIOS confirmatory: "
             + f"{load('EXP57_generalization/independent/independent_results.json')['status']})")
    ev[6] = "; ".join(f"vs {k}: violation difference {v['violation_difference']:+.3f} (CI [{v['violation_ci95'][0]:.3f}, "
                      f"{v['violation_ci95'][1]:.3f}]), completion difference {v['completion_difference']:+.3f}"
                      for k, v in gH["references"].items())
    ev[7] = "; ".join(f"{r.get('duration_min')} min: deadline misses {r.get('deadline_misses')}, p99 {r.get('p99_ms', float('nan')):.1f} ms"
                      for r in gI.get("runs", []))
    qa = RES / "EXP59_cpu_application/application_qa/qa_steps.csv"
    if qa.exists():   # the interactive application is timed separately; Gate I does not cover it
        qs = pd.read_csv(qa)
        rp = qs[qs.name == "replay_20_uav_5_ticks"].iloc[0]
        ev[7] += (f"; benchmark pipeline only. Interactive prototype (browser QA with video recording): 20-UAV replay "
                  f"{rp.seconds_for_5_ticks:.1f} s for 5 one-second ticks, i.e. the one-second update was not kept")
    contribs = [
        (1, "A causal multi-horizon framework for jointly forecasting UAV electrical power and horizontal ground speed", "EXP52, EXP53", "B, D"),
        (2, "A controlled analysis of shared versus independent energy–motion learning", "EXP53, EXP54", "C"),
        (3, "An integrated trajectory-based approach to conditional remaining-range estimation", "EXP55", "E"),
        (4, "An empirical investigation of joint uncertainty propagation from power and motion to distance", "EXP56", "F"),
        (5, "Cross-domain and held-out UAV robustness analysis", "EXP57", "G"),
        (6, "Matched mission decision evaluation of motion-aware forecasts", "EXP58", "H"),
        (7, "A measured CPU-based Smart City research prototype", "EXP59", "I"),
    ]

    def status(n):
        gs = [x.strip() for x in contribs[n - 1][3].split(",")]
        vals = [g[x] for x in gs]
        if n == 1:   # the framework stands as two independent models when the shared one fails Gate C
            return ("Supported as an independent two-model framework; the shared model is not supported (Gate C "
                    f"{g['C']})") if g["B"] == "PASS" and g["D"] == "PASS" else f"Not supported (Gates {', '.join(f'{x} {g[x]}' for x in gs)})"
        if n == 2:
            return "Supported as a controlled analysis; its finding is negative (no shared-encoder benefit)" if g["C"] != "PASS" else "Supported; shared learning helps"
        if n == 7 and all(v == "PASS" for v in vals):
            return "Supported for the benchmark pipeline (Gate I); the interactive prototype's timings are reported separately"
        if all(v == "PASS" for v in vals):
            return "Supported" + (" (scope restricted, see evidence)" if n == 3 and gE.get("not_evaluable") else "")
        if any(v == "PARTIAL" for v in vals):
            return f"Partly supported (Gate {gs[0]} PARTIAL)"
        return f"Not supported (Gate {gs[0]} {vals[0]}); reported as a negative result"

    wording = {
        1: "Describe the framework as two causal single-task forecasters (power, speed) whose outputs are integrated; do not claim a multi-task advantage.",
        2: "Report the shared-versus-independent comparison as a negative finding, with the confidence intervals.",
        3: "Claim the improvement over constant observed speed for the evaluable direction only; label the other direction exploratory.",
        4: "Report marginal and joint coverage separately; do not present range intervals as calibrated if the gate did not pass.",
        5: "Report fold and cross-dataset results descriptively; do not claim independent confirmation unless G3 holds.",
        6: "Report the mission results as a negative or descriptive finding; no counterfactual energy savings.",
        7: "Report measured latency and memory of the benchmark pipeline on this CPU only; state that the interactive prototype did not keep the one-second update with 20 UAVs; no claim for other hardware.",
    }
    lines = ["# V5 contribution matrix", "",
             "Generated by `scripts/v5/exp60_synthesis.py matrix` from the gate and result files. The seven candidate contributions "
             "are those of Master Prompt §19.2; each is kept, restricted or dropped according to its gate.", "",
             f"Gate J (scientific distinction): **{gj['decision']}**. Final-method outcomes (Master Prompt §24): "
             + ", ".join(f"{o['outcome']} ({o['meaning']})" for o in fm["outcomes"]) + ".", "",
             "| # | Candidate contribution | Experiments | Gates | Status | Evidence (source validation unless stated) | Manuscript wording |",
             "|---|---|---|---|---|---|---|"]
    for n, text, exps, gs in contribs:
        gstr = ", ".join(f"{x.strip()} {g[x.strip()]}" for x in gs.split(","))
        lines.append(f"| {n} | {text} | {exps} | {gstr} | {status(n)} | {ev[n]} | {wording[n]} |")
    lines += ["", "## Candidate distinctions from the literature audit (Gate J)", "",
              "| Id | Kind | Distinction | Gates | Supported | Scope restrictions |", "|---|---|---|---|---|---|"]
    for r in gj["distinctions"]:
        lines.append(f"| {r['id']} | {r['kind']} | {r['statement']} | " + ", ".join(f"{k} {v}" for k, v in r["gates"].items())
                     + f" | {'yes' if r['supported'] else 'no'} | {'; '.join(r['scope_restrictions']) or '–'} |")
    lit = gj["literature"]
    lines += ["", f"Literature basis: {lit['verified_references']} verified references, {lit['closest_read_in_full']} of the "
                  f"{lit['closest_reviewed']} closest papers read in full; unread: {', '.join(lit['closest_unread']) or 'none'}. "
                  "No architectural novelty is claimed (audit §4.1).", "",
              "## Rule provenance", "", f"- Mapping and FAIL rule: {gj['rule']['mapping_and_fail_rule']}.",
              f"- PASS: {gj['rule']['PASS']}.", f"- PARTIAL: {gj['rule']['PARTIAL']}.", ""]
    (DOCS / "V5_CONTRIBUTION_MATRIX.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("wrote docs/V5_CONTRIBUTION_MATRIX.md")


# ---------------------------------------------------------------- Gate K
def gate_k():
    """Journal readiness (Master Prompt 23): manuscript completeness, data rights, reproducibility, contributions and
    author confirmations. FAIL if a technical item fails; BLOCKED if only author decisions are outstanding; PASS otherwise."""
    import re
    items = {}
    tex, pdf = PAPER / "uav_energycast_jint_v5.tex", PAPER / "uav_energycast_jint_v5.pdf"
    pend = PAPER / "pending_keys.csv"
    pending = pd.read_csv(pend) if pend.exists() else pd.DataFrame(columns=["key"])
    claims = pd.read_csv(PAPER / "claim_checks.csv")
    built = tex.exists() and pdf.exists() and pdf.stat().st_mtime >= tex.stat().st_mtime >= (PAPER / "main_template.tex").stat().st_mtime
    body = tex.read_text(encoding="utf-8") if tex.exists() else ""
    abstract = re.search(r"\\abstract\{(.*?)\}\n", body, re.S)
    words = len(re.sub(r"\\[a-zA-Z]+|[{}$~]", " ", abstract.group(1)).split()) if abstract else 0
    kw = re.search(r"\\keywords\{(.*?)\}", body)
    n_kw = len(kw.group(1).split(",")) if kw else 0
    pending_markers = body.count("pending:")
    items["manuscript_complete"] = dict(
        ok=bool(built and len(pending) == 0 and pending_markers == 0 and claims.holds.all() and 150 <= words <= 250 and 4 <= n_kw <= 6),
        built_pdf_newer_than_template=built, pending_keys=int(len(pending)), pending_markers_in_tex=pending_markers,
        claims=int(len(claims)), claims_failing=int((~claims.holds).sum()), abstract_words=words, keywords=n_kw)
    esm = PAPER / "ESM_1.pdf"
    esm_tex = (PAPER / "ESM_1.tex").read_text(encoding="utf-8") if (PAPER / "ESM_1.tex").exists() else ""
    items["supplementary_material"] = dict(ok=bool(esm.exists() and "pending:" not in esm_tex and (PAPER / "ESM_2.csv").exists()),
                                           esm_1_pdf=esm.exists(), esm_1_pending_markers=esm_tex.count("pending:"), esm_2_csv=(PAPER / "ESM_2.csv").exists())
    man = ROOT / "figures/v5/figure_manifest.csv"
    figs = pd.read_csv(man) if man.exists() else pd.DataFrame()
    made = figs[figs.status == "CREATED"] if len(figs) else figs
    items["figures"] = dict(ok=bool(len(made) == 20 and made.jint_size_ok.all()), created=int(len(made)),
                            size_ok=int(made.jint_size_ok.sum()) if len(made) else 0)
    rep = (DOCS / "V5_REPRODUCIBILITY_REPORT.md").read_text(encoding="utf-8")
    m = re.search(r"Summary: (\d+) logged runs; (\d+) with a script version not found in git; (\d+) configuration\(s\) changed after their run; "
                  r"(\d+) distinct recorded environment\(s\); (\d+) checkpoints with (\d+) hash mismatches(?:; tests (pass|FAIL))?", rep)
    items["reproducibility"] = dict(ok=bool(m and m.group(3) == "0" and m.group(4) == "1" and m.group(6) == "0" and m.group(7) == "pass"),
                                    source="docs/V5_REPRODUCIBILITY_REPORT.md", summary=m.group(0) if m else "summary line not found")
    gj = json.loads((OUT / "gate_J.json").read_text(encoding="utf-8"))
    items["scientific_contribution"] = dict(ok=gj["decision"] != "FAIL", gate_J=gj["decision"],
                                            supported=[r["id"] for r in gj["distinctions"] if r["supported"]])
    prov = (DOCS / "V5_DATASET_PROVENANCE.md").read_text(encoding="utf-8")
    amov_no_licence = "no licence" in prov.lower() or "no license" in prov.lower()
    items["data_rights"] = dict(ok=not amov_no_licence, author_decision=amov_no_licence,
                                note="AMOVFLY has no licence file; the authors must confirm reuse terms before submission (docs/V5_DATASET_PROVENANCE.md)"
                                if amov_no_licence else "all dataset licences recorded")
    todos = re.findall(r"\\todo\{([^}]*)\}", (PAPER / "main_template.tex").read_text(encoding="utf-8"))
    dec = (DOCS / "V5_USER_DECISIONS.md").read_text(encoding="utf-8")
    pend_rows = [l for l in dec.split("## Pending", 1)[1].splitlines() if l.startswith("| ") and not l.startswith("| Topic")] if "## Pending" in dec else []
    items["author_confirmations"] = dict(ok=not todos and not pend_rows, author_decision=bool(todos or pend_rows),
                                         todo_markers_in_template=len(todos), pending_user_decisions=len(pend_rows),
                                         pending=[r.split("|")[1].strip() for r in pend_rows])
    technical = ["manuscript_complete", "supplementary_material", "figures", "reproducibility", "scientific_contribution"]
    failed = [k for k in technical if not items[k]["ok"]]
    waiting = [k for k in ("data_rights", "author_confirmations") if items[k].get("author_decision")]
    decision = "FAIL" if failed else "BLOCKED" if waiting else "PASS"
    write_json(OUT / "gate_K.json", dict(evaluated_utc=utc_now(), rule=dict(
        FAIL="any technical item fails: manuscript completeness (final build, no pending keys, all claims hold, abstract 150-250 words, "
             "4-6 keywords), supplementary material, figures (20 created within JINT size), reproducibility report clean, Gate J not FAIL",
        BLOCKED="technical items pass but author decisions or confirmations are outstanding (data reuse terms, declarations, approvals)",
        PASS="everything passes and nothing awaits the authors"),
        items=items, technical_failures=failed, awaiting_authors=waiting, decision=decision,
        note="Gate K never authorises submission: submission, publication and any payment need the authors' explicit approval"))
    print(json.dumps(dict(gate_K=decision, failed=failed, waiting=waiting), indent=1))


if __name__ == "__main__":
    {"decide": decide, "matrix": matrix, "gate_k": gate_k}[sys.argv[1]]()
