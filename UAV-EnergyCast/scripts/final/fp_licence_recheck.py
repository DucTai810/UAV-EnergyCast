"""Read-only re-check of the public licence metadata of every dataset used (final phase; requested by the user on
5 December 2026). Nothing is downloaded but registry metadata; no telemetry, no contact with any data owner.

    python -I scripts/final/fp_licence_recheck.py

Queries, with a generic user agent and no personal details:
  GitHub REST API  /repos/{repo}, /repos/{repo}/license, /repos/{repo}/contents (root file names), /repos/{repo}/readme
                   for the AMOVFLY repository and the MDFA (M100D derivative) repository
  DataCite REST API  /dois/10.1184/R1/12683453 (original Matrice 100 collection on KiltHub)
  Zenodo REST API    /records/7643456 (KIOS 2023) and /records/13682870 (KIOS 2024)
Writes
  research/final_phase/licence_recheck_raw/<name>.json   raw response bodies (git-ignored; untrusted data)
  research/final_phase/licence_recheck_<date>.json       extracted licence fields, HTTP status, SHA-256 of every raw body, and
                                                         the comparison with the records of 3-4 December 2026
"""
import base64
import hashlib
import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RAW = PROJECT / "research" / "final_phase" / "licence_recheck_raw"
UA = {"User-Agent": "research-audit/1.0"}
REPOS = {"AMOVFLY": "YujiaoHu/AMOVFLY-Dataset", "M100D (MDFA derivative)": "zalzakarima/Multi-Dilated-Fourier-Autoformer"}
PREVIOUS = {  # what the records of 3-4 December 2026 state (docs/V5_DATASET_PROVENANCE.md, docs/V6_DATASET_PROVENANCE_AND_RIGHTS.md)
    "AMOVFLY": dict(licence=None, record="research/v5/registry_records/github_repository_licences_2026-12-04.json"),
    "M100D (MDFA derivative)": dict(licence=None, record="research/v5/registry_records/github_repository_licences_2026-12-04.json"),
    "Matrice 100 original (KiltHub)": dict(licence="cc-by-4.0", record="research/v5/registry_records/datacite_10.1184_r1_12683453.json"),
    "KIOS 2023": dict(licence="cc-by-4.0", record="research/v6/raw/v6_kios_record_7643456.json"),
    "KIOS 2024": dict(licence="cc-by-4.0", record="research/v6/raw/v6_kios_record_13682870.json"),
}
LICENCE_FILE = re.compile(r"^(licen[cs]e|copying|notice)(\.|$)", re.I)


def fetch(name, url, accept="application/json"):
    """GET url; keep the raw body under RAW/<name>.json; return (status, parsed JSON or None, sha256 of the body)."""
    req = urllib.request.Request(url, headers={**UA, "Accept": accept})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            status, body = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read()
    except urllib.error.URLError as e:
        return None, None, None, f"network error: {e.reason}"
    (RAW / f"{name}.json").write_bytes(body)
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        data = None
    return status, data, hashlib.sha256(body).hexdigest(), None


def github(label, repo):
    key = re.sub(r"\W+", "_", repo)
    s1, meta, h1, e1 = fetch(f"github_{key}_repo", f"https://api.github.com/repos/{repo}", "application/vnd.github+json")
    s2, lic, h2, e2 = fetch(f"github_{key}_license", f"https://api.github.com/repos/{repo}/license", "application/vnd.github+json")
    s3, root, h3, e3 = fetch(f"github_{key}_contents", f"https://api.github.com/repos/{repo}/contents", "application/vnd.github+json")
    s4, readme, h4, e4 = fetch(f"github_{key}_readme", f"https://api.github.com/repos/{repo}/readme", "application/vnd.github+json")
    names = [x.get("name") for x in root] if isinstance(root, list) else []
    lines = []
    if isinstance(readme, dict) and readme.get("encoding") == "base64":
        text = base64.b64decode(readme.get("content", "")).decode("utf-8", errors="replace")
        lines = [ln.strip()[:300] for ln in text.splitlines() if re.search(r"licen[cs]|copyright|terms of use|cc[- ]by|permission", ln, re.I)]
    spdx = ((meta or {}).get("license") or {}).get("spdx_id") if isinstance(meta, dict) else None
    detected = ((lic or {}).get("license") or {}).get("spdx_id") if isinstance(lic, dict) and s2 == 200 else None
    return dict(source=f"https://github.com/{repo}", method="GitHub REST API",
                http_status=dict(repo=s1, license=s2, contents=s3, readme=s4), errors=[e for e in (e1, e2, e3, e4) if e],
                licence=detected or spdx, repository_licence_field=spdx, licence_endpoint_spdx=detected,
                licence_like_files_in_root=[n for n in names if LICENCE_FILE.match(n or "")], root_files=names,
                readme_lines_mentioning_licence_or_terms=lines,
                pushed_at=(meta or {}).get("pushed_at") if isinstance(meta, dict) else None,
                archived=(meta or {}).get("archived") if isinstance(meta, dict) else None,
                raw_sha256=dict(repo=h1, license=h2, contents=h3, readme=h4))


def datacite(label, doi):
    s, d, h, e = fetch("datacite_" + re.sub(r"\W+", "_", doi), f"https://api.datacite.org/dois/{doi}")
    a = ((d or {}).get("data") or {}).get("attributes") or {} if isinstance(d, dict) else {}
    rights = a.get("rightsList") or []
    ids = [r.get("rightsIdentifier") for r in rights if r.get("rightsIdentifier")]
    return dict(source=f"https://doi.org/{doi}", method="DataCite REST API", http_status=s, errors=[e] if e else [],
                licence=ids[0].lower() if ids else None, rights_list=rights, updated=a.get("updated"), raw_sha256=h)


def zenodo(label, rec):
    s, d, h, e = fetch(f"zenodo_{rec}", f"https://zenodo.org/api/records/{rec}")
    m = (d or {}).get("metadata") or {} if isinstance(d, dict) else {}
    lic = m.get("license") or {}
    links = (d or {}).get("links") or {} if isinstance(d, dict) else {}
    return dict(source=f"https://zenodo.org/records/{rec}", method="Zenodo REST API", http_status=s, errors=[e] if e else [],
                licence=(lic.get("id") or "").lower() or None, title=m.get("title"), version=m.get("version"),
                updated=(d or {}).get("updated") if isinstance(d, dict) else None, latest=links.get("latest"),
                access_right=m.get("access_right"), raw_sha256=h)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    when = datetime.now(timezone.utc)
    items = {label: github(label, repo) for label, repo in REPOS.items()}
    items["Matrice 100 original (KiltHub)"] = datacite("Matrice 100 original (KiltHub)", "10.1184/R1/12683453")
    items["KIOS 2023"] = zenodo("KIOS 2023", "7643456")
    items["KIOS 2024"] = zenodo("KIOS 2024", "13682870")
    for label, it in items.items():
        prev = PREVIOUS[label]
        it["previous_record"] = prev["record"]
        it["previous_licence"] = prev["licence"]
        ok = not it["errors"] and (it["http_status"] if isinstance(it["http_status"], int) else it["http_status"].get("repo")) == 200
        it["comparison"] = ("not checked (request failed)" if not ok else
                            "unchanged" if it["licence"] == prev["licence"] else f"CHANGED: {prev['licence']} -> {it['licence']}")
    out = dict(checked_utc=when.isoformat(timespec="seconds"), user_agent=UA["User-Agent"],
               scope="read-only registry metadata; no telemetry downloaded; no data owner contacted",
               note="A licence of the original Matrice 100 collection does not by itself license the MDFA derivative files; "
                    "public access to a repository without licence metadata does not grant redistribution.",
               items=items)
    p = PROJECT / "research" / "final_phase" / f"licence_recheck_{when:%Y-%m-%d}.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for label, it in items.items():
        print(f"{label}: licence={it['licence']} | {it['comparison']}")
    print(f"written: {p.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
