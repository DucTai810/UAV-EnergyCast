"""Re-query the public licence metadata of the two author repositories used as V5 data sources (read-only).

Writes research/v5/registry_records/github_repository_licences_<date>.json. No telemetry is downloaded; only the
GitHub repository and licence endpoints are read, with a generic user agent.
"""
import json
import urllib.error
import urllib.request

import _v5path  # noqa: F401

from energycast_v5.common import PROJECT, utc_now

REPOS = {"AMOVFLY": "YujiaoHu/AMOVFLY-Dataset", "M100D (MDFA derivative)": "zalzakarima/Multi-Dilated-Fourier-Autoformer"}
UA = {"User-Agent": "research-audit/1.0", "Accept": "application/vnd.github+json"}


def get(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, None


def main():
    out = dict(checked_utc=utc_now(), method="GitHub REST API: GET /repos/{repo} and GET /repos/{repo}/license", repositories={})
    for name, repo in REPOS.items():
        s1, meta = get(f"https://api.github.com/repos/{repo}")
        s2, lic = get(f"https://api.github.com/repos/{repo}/license")
        out["repositories"][name] = dict(
            repository=f"https://github.com/{repo}", repo_status=s1, licence_endpoint_status=s2,
            licence_field=(meta or {}).get("license"), pushed_at=(meta or {}).get("pushed_at"), archived=(meta or {}).get("archived"),
            licence_detected=(lic or {}).get("license"),
            reading="no licence metadata; public access does not grant redistribution" if s2 == 404 and not (meta or {}).get("license")
            else "licence metadata present; read it before any reuse decision")
    p = PROJECT / f"research/v5/registry_records/github_repository_licences_{out['checked_utc'][:10]}.json"
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
