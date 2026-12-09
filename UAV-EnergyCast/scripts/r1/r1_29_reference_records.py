"""R1, checkpoint F (answers 14 and 17, 8 Dec 2026): every reference of the article with its identifier and the bibliographic
registry record it was checked against, as a clean table for Online Resource 3.

The article says that every reference was checked against a bibliographic registry. The evidence in the repository was an
internal working log, which is not distributed. This script queries the registries again
and writes the evidence as a table: for each cited work, in the order of the article's reference list, the DOI (or arXiv
identifier or URL), the registry that holds the record, and the record's title, authors, dates and container, with the result
of comparing them with the bibliography entry (the rule of Paper_JINT_refocused/verify_references.py: VERIFIED when the
normalised titles agree, similarity at least 0.9, and a record year is within one year of the entry's year).

Registries, in order: Crossref (DOI), DataCite (dataset DOI), arXiv (arXiv identifier), OpenAlex by title (proceedings without
a DOI), the publisher's own page (JMLR, PMLR, NeurIPS, OpenReview) when an index returns another version, and the repository
page itself for a code repository. Requests carry a generic client name and no personal details; responses are parsed as data.

Output: results/R1_reference_records/reference_records.csv and summary.json. Nothing in results/ is rewritten (R2).
Run: .venv-final-clean/Scripts/python.exe -E -s -X utf8 scripts/r1/r1_29_reference_records.py [folder]
  folder (answers at stop G, part 1, 9 Dec 2026): a new folder under results/ whose name starts with R1_reference_records_, for the
  reference list of a later build; the stored folder of 8 Dec 2026 is then left as it is.
Crossref subtitle (9 Dec 2026, after the run into R1_reference_records_g1): Crossref keeps a subtitle in its own field (XGBoost:
"XGBoost" + "A Scalable Tree Boosting System"), so the title is compared both alone and as "title: subtitle", and the higher
similarity is used; record_title then shows the form that was used. The run into R1_reference_records_g1 is kept as it is.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import httpx
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
PAPER = PROJECT.parent / "Paper_JINT_refocused"
sys.path.insert(0, str(PAPER))
import verify_references as VR  # noqa: E402  (bibliography parser, title normaliser and client name; not edited)

OUT = PROJECT / "results" / "R1_reference_records"
if len(sys.argv) > 1:
    assert sys.argv[1].startswith("R1_reference_records_") and "/" not in sys.argv[1] and "\\" not in sys.argv[1], sys.argv[1]
    OUT = PROJECT / "results" / sys.argv[1]
    assert not OUT.exists(), f"{OUT} exists: results are never rewritten"
BBL, BIB = PAPER / "uav_energycast_jint_refocused.bbl", PAPER / "references.bib"
PUB_SITES = ("jmlr.org", "proceedings.mlr.press", "proceedings.neurips.cc", "openreview.net")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ymd(parts):
    p = (parts or [[None]])[0]
    return "-".join(f"{x:02d}" if i else str(x) for i, x in enumerate(p) if x is not None) if p and p[0] else ""


def crossref(c, doi):
    r = c.get(f"https://api.crossref.org/works/{doi}")
    if r.status_code != 200:
        return None
    m = r.json()["message"]
    dates = {k: ymd(m.get(k, {}).get("date-parts")) for k in ("published-print", "published-online", "issued")}
    years = sorted({int(v[:4]) for v in dates.values() if v})
    authors = "; ".join(", ".join(x for x in (a.get("family"), a.get("given")) if x) or a.get("name", "") for a in m.get("author", []))
    title, sub = " ".join(m.get("title") or []), " ".join(m.get("subtitle") or [])
    return dict(registry="Crossref", record_id=f"https://doi.org/{m.get('DOI', doi)}", title=title,
                alt_titles=[f"{title}: {sub}"] if sub else [],
                authors=authors, years=years, dates="; ".join(f"{k}: {v}" for k, v in dates.items() if v),
                container=" ".join(m.get("container-title") or []), record_type=m.get("type", ""))


def datacite(c, doi):
    r = c.get(f"https://api.datacite.org/dois/{doi}")
    if r.status_code != 200:
        return None
    a = r.json()["data"]["attributes"]
    y = a.get("publicationYear")
    return dict(registry="DataCite", record_id=f"https://doi.org/{a.get('doi', doi)}",
                title=(a.get("titles") or [{}])[0].get("title", ""), authors="; ".join(x.get("name", "") for x in a.get("creators", [])),
                years=[int(y)] if y else [], dates=f"publicationYear: {y}", container=a.get("publisher", "") if isinstance(a.get("publisher"), str)
                else (a.get("publisher") or {}).get("name", ""), record_type=(a.get("types") or {}).get("resourceTypeGeneral", ""))


def arxiv(c, aid):
    r = c.get(f"https://export.arxiv.org/api/query?id_list={aid}")
    if r.status_code != 200:
        return None
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = ElementTree.fromstring(r.text).find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return None
    pub = e.find("a:published", ns).text[:10]
    return dict(registry="arXiv", record_id=f"arXiv:{aid}", title=re.sub(r"\s+", " ", e.find("a:title", ns).text),
                authors="; ".join(a.find("a:name", ns).text for a in e.findall("a:author", ns)), years=[int(pub[:4])],
                dates=f"published: {pub}", container="arXiv", record_type="preprint")


def openalex(c, title):
    for wait in (0, 10, 30, 60):
        time.sleep(wait)
        r = c.get("https://api.openalex.org/works", params={"search": VR.norm(title), "per_page": 5})
        if r.status_code != 429:
            break
    if r.status_code != 200:
        return None
    best = None
    for w in r.json().get("results", []):
        sim = difflib.SequenceMatcher(None, VR.norm(title), VR.norm(w.get("display_name") or "")).ratio()
        if best is None or sim > best[0]:
            best = (sim, w)
    if not best:
        return None
    w = best[1]
    y = w.get("publication_year")
    return dict(registry="OpenAlex", record_id=w.get("id", ""), title=w.get("display_name", ""),
                authors="; ".join(((a.get("author") or {}).get("display_name", "")) for a in w.get("authorships", [])),
                years=[int(y)] if y else [], dates=f"publication_year: {y}; publication_date: {w.get('publication_date', '')}",
                container=((w.get("primary_location") or {}).get("source") or {}).get("display_name", "") or "",
                record_type=w.get("type", ""))


def publisher_page(c, url):
    r = c.get(url)
    if r.status_code != 200:
        return None
    pairs = re.findall(r'<meta\s+name="(citation_[a-z_]+)"\s+content="([^"]*)"', r.text)
    meta = dict(pairs)
    title = meta.get("citation_title")
    if not title:
        return None
    date = meta.get("citation_publication_date") or meta.get("citation_date") or meta.get("citation_online_date") or ""
    y = re.search(r"(19|20)\d{2}", date)
    return dict(registry="publisher page", record_id=url, title=title, authors="; ".join(v for k, v in pairs if k == "citation_author"),
                years=[int(y.group(0))] if y else [], dates=f"citation date: {date}",
                container=meta.get("citation_conference_title") or meta.get("citation_journal_title") or "", record_type="")


def cited_in_order():
    """Keys of the article's reference list in printed order (numbered style: order of first citation)."""
    keys = re.findall(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", BBL.read_text(encoding="utf-8"))
    assert len(keys) == len(set(keys)) and keys, "reference list of the built article"
    return keys


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    keys = cited_in_order()
    bib = VR.bib_entries(BIB.read_text(encoding="utf-8"))
    missing = [k for k in keys if k not in bib]
    assert not missing, missing
    rows = []
    with httpx.Client(headers=VR.UA, timeout=30, follow_redirects=True) as c:
        for n, k in enumerate(keys, 1):
            e = bib[k]
            doi = (e.get("doi") or "").strip()
            aid = (e.get("eprint") or "").strip() or (re.search(r"arXiv:(\d{4}\.\d{4,5})", e.get("howpublished", "") + e.get("journal", ""))
                                                       or [None, None])[1]
            url = e.get("url", "")
            rec, err = None, ""
            for attempt in range(3):
                try:
                    if doi:
                        rec = crossref(c, doi) or datacite(c, doi)
                    elif aid:
                        rec = arxiv(c, aid)
                    if rec is None and e.get("title") and e["kind"] in ("inproceedings", "article", "misc") and not url.startswith("https://github.com"):
                        rec = openalex(c, e["title"])
                    if rec is not None:
                        break
                except (httpx.HTTPError, ValueError, KeyError, ElementTree.ParseError) as x:
                    err = str(x)[:200]
                time.sleep(3)
            byear = int(re.sub(r"\D", "", e.get("year", "0"))[:4] or 0)
            if (rec is None or rec["registry"] == "OpenAlex" and not any(abs(y - byear) <= 1 for y in rec["years"])) \
                    and any(s in url for s in PUB_SITES):
                try:
                    rec = publisher_page(c, url) or rec
                except httpx.HTTPError as x:
                    err = str(x)[:200]
            if rec is None and url.startswith("https://github.com"):
                try:
                    r = c.get(url)
                    if r.status_code == 200:
                        rec = dict(registry="repository page", record_id=url, title="", authors="", years=[], dates="",
                                   container="", record_type="code repository")
                except httpx.HTTPError as x:
                    err = str(x)[:200]
            time.sleep(0.3)
            if rec is None:
                status, sim, note = "NOT_VERIFIED", None, f"no record returned{(': ' + err) if err else ''}"
            elif rec["registry"] == "repository page":
                status, sim, note = "URL_RESOLVES", None, "repository page resolves (a code repository has no bibliographic record)"
            else:
                sim, rec["title"] = max((difflib.SequenceMatcher(None, VR.norm(e.get("title")), VR.norm(t)).ratio(), t)
                                        for t in [rec["title"]] + rec.get("alt_titles", []))
                yok = any(abs(y - byear) <= 1 for y in rec["years"])
                status = "VERIFIED" if sim >= .9 and yok else "MISMATCH"
                note = "" if status == "VERIFIED" else f"title similarity {sim:.2f}; record years {rec['years']} against {byear}"
            rec = rec or {}
            rows.append(dict(number=n, key=k, entry_type=e["kind"], doi=doi, arxiv=aid or "", url=url if not (doi or aid) else "",
                             registry=rec.get("registry", ""), record_id=rec.get("record_id", ""), record_title=rec.get("title", ""),
                             record_authors=rec.get("authors", ""), record_years=";".join(str(y) for y in rec.get("years", [])),
                             record_dates=rec.get("dates", ""), record_container=rec.get("container", ""),
                             record_type=rec.get("record_type", ""), bib_title=re.sub(r"[{}]", "", e.get("title", "")), bib_year=byear,
                             title_similarity=None if sim is None else round(sim, 3), status=status, note=note))
            print(f"[{n:2d}] {k:32s} {status:12s} {rec.get('registry', '')} {note}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reference_records.csv", index=False, lineterminator="\n")
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), script="scripts/r1/r1_29_reference_records.py",
                   client=VR.UA["User-Agent"], works=len(df), by_status=df.status.value_counts().to_dict(),
                   by_registry=df.registry.value_counts().to_dict(),
                   rule="VERIFIED: normalised title similarity >= 0.9 and a record year within one year of the bibliography year",
                   inputs={str(p.relative_to(PROJECT.parent)).replace("\\", "/"): sha(p) for p in (BBL, BIB)})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(summary["by_status"], summary["by_registry"])


if __name__ == "__main__":
    main()
