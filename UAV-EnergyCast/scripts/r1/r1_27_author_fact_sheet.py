"""R1 checkpoint F (directive WP4.6): the fact sheet for the sections the authors write (Abstract, Introduction, Discussion,
Conclusion).

Reads stored results only (no model is fitted, rule R3) and writes one row per fact: statement, value, unit, 95% CI, number of
flights, adjustment, source file and selector. Nothing is computed beyond selecting rows; the values are those the article
prints (the article builder reads the same files).

Blocks:
  C   C1-C3 and answer 9, as approved at checkpoint E (results/R1_phase4_facts/facts.csv; validation rows are marked for
      Online Resource 1 only, as answer 2 decided).
  H   the two Holm families fixed at checkpoint B (results/R1_headline_family/family_F1.csv, family_F2_folds.csv).
  A   60-s accuracy on the source test flights, the rows of the article's Table 3 (results/final_phase/all_horizon_results.csv;
      PatchTST and the kinematic regression from results/R1_baselines/).
  X   60-s error relative to the MA on the source and on the other dataset's test flights, the values of the article's Fig. 6
      (results/R1_article_figures/fig_C_data.csv).

Writes results/R1_author_pack_final/{fact_sheet.csv, summary.json} and <AUTHORS_NOTES>/AUTHOR_FACT_SHEET.md. When the fact sheet it
computes equals the stored fact_sheet.csv, the two result files are left as they are (rule R2) and only the Markdown file is
written. Final directive of 10 Dec 2026, item E: the use column of the validation rows reads "Online Resource 1 only" (it read
"Online Resource 1 only (answer 2)" before), and the result files go to the new folder R1_author_pack_final; the earlier folder
results/R1_author_pack is kept as stored (rule R2). Every other cell of the two fact sheets is the same.

Also (answers of 9 Dec 2026 to PHASE_5_ANSWERS_REPORT, item 5): the sentence on how the references were checked, for the AI-use
statement of Section 5, counted from results/R1_reference_records_g1b/reference_records.csv (the records of the article's 67
works, which the README of Online Resource 3 also reads; the earlier R1_reference_records lacks the four works added at stop G),
with the number of the dataset repository from the article's .aux file. The README of Online Resource 3 has the same sentence (Paper_JINT_refocused/check_esm3_contents.py).
Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_27_author_fact_sheet.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RES = PROJECT / "results"
OUT = RES / "R1_author_pack_final"
EARLIER = RES / "R1_author_pack" / "fact_sheet.csv"     # kept as stored; the new sheet differs only in the use column
DOC = PROJECT / "<AUTHORS_NOTES>" / "AUTHOR_FACT_SHEET.md"
FACTS = RES / "R1_phase4_facts" / "facts.csv"
F1 = RES / "R1_headline_family" / "family_F1.csv"
F2 = RES / "R1_headline_family" / "family_F2_folds.csv"
ALLH = RES / "final_phase" / "all_horizon_results.csv"
KIN = RES / "R1_baselines" / "kinematic" / "metrics_all_horizons.csv"
PATCH = RES / "R1_baselines" / "transformer" / "metrics_all_horizons.csv"
FIGC = RES / "R1_article_figures" / "fig_C_data.csv"
REFS = RES / "R1_reference_records_g1b" / "reference_records.csv"
AUX = PROJECT.parent / "Paper_JINT_refocused" / "uav_energycast_jint_refocused.aux"


def reference_sentence() -> str:
    """How the references were checked (the same sentence and assertions as build_esm_concise.reference_check_sentence): a DOI
    record at Crossref or DataCite; without a DOI, an OpenAlex or arXiv record or the publisher's page; [59] checked to resolve."""
    import re
    rr = pd.read_csv(REFS, dtype=str, keep_default_na=False)
    cited = dict(re.findall(r"\\bibcite\{([^}]+)\}\{\{(\d+)\}", AUX.read_text(encoding="utf-8")))
    assert set(rr.key) == set(cited), "the reference records and the article's bibliography differ"
    doi = rr[rr.doi.str.strip() != ""]
    assert set(doi.registry) == {"Crossref", "DataCite"} and (doi.status == "VERIFIED").all(), "a work with a DOI was checked elsewhere"
    nodoi = rr[rr.doi.str.strip() == ""]
    repo, rest = nodoi[nodoi.registry == "repository page"], nodoi[nodoi.registry != "repository page"]
    assert len(repo) == 1 and (repo.status == "URL_RESOLVES").all(), "the repository page is not the only page checked to resolve"
    assert set(rest.registry) == {"OpenAlex", "arXiv", "publisher page"} and (rest.status == "VERIFIED").all(), set(rest.registry)
    return ("Every reference was checked against its DOI record (Crossref or DataCite) or, where the reference gives no DOI, "
            "against its OpenAlex or arXiv record or its publisher's page; the page of the dataset repository "
            f"[{cited[repo.key.iloc[0]]}] was checked to resolve.")
DIRS = {"AMOVFLY_to_M100D": "trained on AMOVFLY", "M100D_to_AMOVFLY": "trained on M100D"}
TARGET = {"power_w": ("60-s cumulative energy", "Wh"), "hspeed_mps": ("60-s path length", "m")}
# rows of the article's Table 3: (label, power model, speed model)
ACC = [("Persistence / constant speed", "Persistence", "Persistence"),
       ("MA", "Source-selected MA", "Source-selected MA"),
       ("Power-CS ensemble / selected speed model", "Power-CS ensemble", "Source-Selected Speed Model"),
       ("Power-TCN / Speed-TCN", "Power-TCN", "Speed-TCN"),
       ("CEM-Net", "CEM-Net (CEM-Integrated)", "CEM-Net (CEM-Integrated)"),
       ("ACEM-Net", "ACEM-Net", "ACEM-Net"),
       ("Residual TCN", "Residual TCN (selected MA anchor, local scale)", "Residual TCN (selected MA anchor, local scale)"),
       ("Direct TCN", "Direct TCN (global standardisation)", "Direct TCN (global standardisation)")]


def rel(p: Path) -> str:
    return p.relative_to(PROJECT).as_posix()


def one(df: pd.DataFrame, **kw) -> pd.Series:
    m = df
    for k, v in kw.items():
        m = m[m[k] == v]
    assert len(m) == 1, (kw, len(m))
    return m.iloc[0]


def kind(r) -> str:
    """What n_units counts in facts.csv: Holm tests of the missions permute episodes; mission counts and rates are over requests;
    every other fact is over flights (the mission intervals of the article are clustered by flight)."""
    if r.id in ("C3-H7", "C3-H8", "C3-H10"):
        return "episodes"
    if r.unit == "counts" or r.id.endswith("-completion"):
        return "requests"
    return "flights"


def block_c() -> list[dict]:
    f = pd.read_csv(FACTS)
    rows = []
    for r in f.itertuples():
        use = "Online Resource 1 only" if "-validation-" in r.id else "article"
        adj = "Holm, family F1" if r.id in ("C1-H5", "C1-H6", "C3-H7", "C3-H8", "C3-H10") else "not adjusted"
        rows.append(dict(block="C", id=r.id, statement=r.statement, value=r.value, unit=r.unit, ci_low=r.ci_low, ci_high=r.ci_high,
                         flights="" if pd.isna(r.n_units) else f"{int(r.n_units)} {kind(r)}", adjustment=adj, use=use, source_file=r.source_file, selector=r.selector))
    return rows


def block_h() -> list[dict]:
    rows = []
    for path, fam in ((F1, "F1"), (F2, "F2")):
        h = pd.read_csv(path)
        for r in h.itertuples():
            st = getattr(r, "statement", None)
            st = st if isinstance(st, str) else f"{r.candidate} minus {r.reference}, 60-s path length, fold {r.fold}"
            means = "" if pd.isna(r.candidate_mean) else f" (candidate {r.candidate_mean:.6g}, reference {r.reference_mean:.6g})"
            rows.append(dict(block="H", id=r.id, statement=f"{st}{means}",
                             value=r.difference, unit=r.unit if r.unit != "flight" and r.unit != "episode" else "",
                             ci_low=r.ci_low, ci_high=r.ci_high, flights=f"{int(r.n_units)} {r.unit}s",
                             adjustment=f"Holm, family {fam}: p_holm {r.p_holm:.4g}, {'survives' if r.survives_holm else 'does not survive'}",
                             use="article", source_file=rel(path), selector=f"id == {r.id}"))
    return rows


def block_a() -> list[dict]:
    a = pd.read_csv(ALLH)
    a = a[(a.split == "source_test") & (a.horizon_s == 60)]
    k = pd.read_csv(KIN)
    k = k[(k.split == "source_test") & (k.horizon_s == 60) & (k.source == "b_speed_tcn") & (k.target == "power_w")]
    p = pd.read_csv(PATCH)
    p = p[(p.split == "source_test") & (p.horizon_s == 60)]
    rows = []
    for d, dn in DIRS.items():
        for t, (tn, unit) in TARGET.items():
            items = [(lab, one(a, direction=d, target=t, model=pm if t == "power_w" else sm), rel(ALLH),
                      f"source_test, 60 s, model {pm if t == 'power_w' else sm}") for lab, pm, sm in ACC]
            items.append(("PatchTST", one(p, direction=d, target=t), rel(PATCH), "source_test, 60 s"))
            if t == "power_w":
                items.append(("Kinematic regression, Speed-TCN speed", one(k, direction=d), rel(KIN), "source_test, 60 s, source b_speed_tcn"))
            for lab, r, src, sel in items:
                rows.append(dict(block="A", id=f"A-{d[:5]}-{t}-{lab}", statement=f"{lab}: {tn} macro-flight MAE, {dn}, source test",
                                 value=r.cum_mae, unit=unit, ci_low=r.cum_mae_ci95_low, ci_high=r.cum_mae_ci95_high,
                                 flights=f"{int(r.flights)} flights", adjustment="interval per model (not a comparison)", use="article (Table 3)",
                                 source_file=src, selector=sel + ": cum_mae, cum_mae_ci95_low/high"))
    return rows


def block_x() -> list[dict]:
    c = pd.read_csv(FIGC)
    rows = []
    for r in c.itertuples():
        tn = TARGET[r.target][0]
        for split, nm in (("source_test", "source test"), ("target_test", "other dataset's test flights")):
            rows.append(dict(block="X", id=f"X-{r.direction[:5]}-{r.target}-{r.label}-{split}",
                             statement=f"{r.label}: {tn} MAE divided by the MA's, {DIRS[r.direction]}, {nm}",
                             value=getattr(r, f"{split}_ratio"), unit="ratio", ci_low=getattr(r, f"{split}_lo"),
                             ci_high=getattr(r, f"{split}_hi"), flights=f"{int(getattr(r, f'{split}_n'))} flights", adjustment="not adjusted",
                             use="article (Fig. 6)", source_file=rel(FIGC), selector=f"label {r.label}, {split}_ratio/_lo/_hi"))
    return rows


def fmt(v, unit) -> str:
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            return v
    if pd.isna(v):
        return ""
    d = {"Wh": 3, "m": 1, "ratio": 3, "share": 3, "rate": 3}.get(unit, 3)
    return f"{float(v):.{d}f}"


def main() -> None:
    rows = block_c() + block_h() + block_a() + block_x()
    fs = pd.DataFrame(rows)
    assert fs.id.is_unique
    checks = {
        "phase4_facts_checks_hold": bool(json.loads((RES / "R1_phase4_facts" / "summary.json").read_text(encoding="utf-8"))["all_checks_hold"]),
        "family_F1_has_10": int((fs.block == "H").sum() - len(pd.read_csv(F2))) == 10,
        "family_F2_has_8": len(pd.read_csv(F2)) == 8,
        "table3_cells": int((fs.block == "A").sum()) == 2 * (2 * (len(ACC) + 1) + 1),
        "one_flight_count_per_training_dataset_in_table3": all(
            fs[(fs.block == "A") & fs.id.str.startswith(f"A-{d[:5]}")].flights.nunique() == 1 for d in DIRS),
    }
    assert all(checks.values()), checks
    csv_text = fs.to_csv(index=False, lineterminator="\n")
    # item E of 10 Dec 2026: against the earlier sheet, only the wording of the use column of the validation rows changes
    old = EARLIER.read_text(encoding="utf-8").replace("Online Resource 1 only (answer 2)", "Online Resource 1 only")
    assert old == csv_text, "the fact sheet differs from the earlier one beyond the use column"
    OUT.mkdir(parents=True, exist_ok=True)
    stored = OUT / "fact_sheet.csv"
    if stored.exists() and stored.read_text(encoding="utf-8") == csv_text:
        print(f"fact sheet unchanged: {rel(OUT)} is left as stored")
    else:
        stored.write_text(csv_text, encoding="utf-8", newline="\n")
        (OUT / "summary.json").write_text(json.dumps(dict(
            written=datetime.now(timezone.utc).isoformat(timespec="seconds"), rows=len(fs),
            rows_per_block=fs.block.value_counts().sort_index().to_dict(), checks=checks, all_checks_hold=all(checks.values()),
            inputs=[rel(p) for p in (FACTS, F1, F2, ALLH, KIN, PATCH, FIGC)]), indent=1), encoding="utf-8", newline="\n")
    head = {"C": "C1-C3 and answer 9 (wording approved at checkpoint E)", "H": "Holm families (fixed at checkpoint B)",
            "A": "60-s accuracy on the source test flights (article Table 3)",
            "X": "60-s error relative to the MA, source and other dataset (article Fig. 6)"}
    md = ["# R1 fact sheet for the author-written sections (WP4.6)", "",
          "Generated by `scripts/r1/r1_27_author_fact_sheet.py` from stored result files; do not edit by hand. The same rows, at full "
          f"precision, are in `{rel(OUT)}/fact_sheet.csv`. Intervals are flight-bootstrap 95 % CIs (missions: clustered by "
          "flight); \"not adjusted\" means not adjusted for multiplicity. Rows marked \"Online Resource 1 only\" are not to be quoted "
          "in the article (checkpoint E, answer 2).", ""]
    for b in ("C", "H", "A", "X"):
        md += [f"## {head[b]}", "", "| id | statement | value | 95 % CI | units | adjustment | use | source |", "|---|---|---|---|---|---|---|---|"]
        for r in fs[fs.block == b].itertuples():
            ci = f"[{fmt(r.ci_low, r.unit)}, {fmt(r.ci_high, r.unit)}]" if not pd.isna(r.ci_low) else ""
            fl = r.flights
            md.append(f"| `{r.id}` | {r.statement} | {fmt(r.value, r.unit)} {r.unit} | {ci} | {fl} | {r.adjustment} | {r.use} | "
                      f"`{r.source_file}` ({r.selector}) |")
        md.append("")
    md += ["## How the references were checked (for the AI-use statement, Section 5)", "",
           f"Read from `{rel(REFS)}` (columns doi, registry and status; every assertion "
           "of the sentence is checked when it is written); the number of the dataset repository is read from the article's .aux "
           "file. The README of Online Resource 3 has the same sentence.", "",
           f"> {reference_sentence()}", ""]
    DOC.write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(f"{len(fs)} rows; checks: {checks}")


if __name__ == "__main__":
    main()
