"""Collect verified reference metadata from OpenAlex for the manuscript.

Fetches author lists, years, titles, venues, volumes and pages for a fixed
set of DOI-verified works and writes them to a JSON file consumed by the
manuscript builder. Nothing is invented: every field comes from the API
response, except for a small set of manually declared non-DOI sources
(standards, reports, software) which are flagged as such.

Usage:
    python collect_references.py
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

MAILTO = "cryptoshield.research@example.org"
OUT = Path(__file__).resolve().parents[1] / "manuscript" / "springer" / "references_verified.json"

DOIS = [
    "10.48550/arXiv.1908.02591",
    "10.1145/2939672.2939785",
    "10.1023/A:1010933404324",
    "10.1109/LSP.2014.2337313",
    "10.2307/2531595",
    "10.1145/1102351.1102430",
    "10.48550/arXiv.1706.04599",
    "10.48550/arXiv.1705.07874",
    "10.1145/3409073.3409080",
    "10.1145/3409073.3409078",
    "10.1007/s11063-022-10904-8",
    "10.1038/s41598-025-95672-w",
    "10.1109/ACCESS.2021.3123894",
    "10.1016/j.patrec.2005.10.010",
    "10.1371/journal.pone.0118432",
    "10.1145/1143844.1143874",
    "10.1613/jair.953",
    "10.1093/oxfordjournals.pan.a004868",
    "10.1109/TKDE.2008.239",
    "10.1145/2523813",
    "10.1016/j.eswa.2020.113318",
    "10.3389/fphy.2020.00204",
    "10.1609/aaai.v34i04.5984",
    "10.1609/aaai.v29i1.9602",
    "10.1109/ISCAS45731.2020.9180815",
    "10.24963/ijcai.2020/621",
    "10.1109/TETC.2020.3010464",
    "10.1007/s11704-024-40474-y",
    "10.1109/COMST.2022.3205643",
    "10.1016/j.bcra.2024.100227",
    "10.1007/978-981-15-2777-7_40",
    "10.1145/3580305.3599803",
    "10.1016/j.cose.2020.101993",
]

# Non-DOI sources, declared manually (standard/report/software conventions).
MANUAL = [
    {
        "key": "nakamoto2008",
        "authors": [{"family": "Nakamoto", "given": "S"}],
        "year": "2008",
        "title": "Bitcoin: a peer-to-peer electronic cash system",
        "container": "White paper",
        "doi": None,
        "url": "https://bitcoin.org/bitcoin.pdf",
        "manual": True,
    },
    {
        "key": "pedregosa2011",
        "authors": [
            {"family": "Pedregosa", "given": "F"},
            {"family": "Varoquaux", "given": "G"},
            {"family": "Gramfort", "given": "A"},
            {"family": "Michel", "given": "V"},
            {"family": "Thirion", "given": "B"},
            {"family": "Grisel", "given": "O"},
            {"family": "Blondel", "given": "M"},
            {"family": "Prettenhofer", "given": "P"},
            {"family": "Weiss", "given": "R"},
            {"family": "Dubourg", "given": "V"},
            {"family": "Vanderplas", "given": "J"},
            {"family": "Passos", "given": "A"},
            {"family": "Cournapeau", "given": "D"},
            {"family": "Brucher", "given": "M"},
            {"family": "Perrot", "given": "M"},
            {"family": "Duchesnay", "given": "E"},
        ],
        "year": "2011",
        "title": "Scikit-learn: machine learning in Python",
        "container": "Journal of Machine Learning Research",
        "volume": "12",
        "pages": "2825--2830",
        "doi": None,
        "url": "https://jmlr.org/papers/v12/pedregosa11a.html",
        "manual": True,
    },
    {
        "key": "chainalysis2024",
        "authors": [{"family": "Chainalysis", "given": ""}],
        "year": "2024",
        "title": "The 2024 crypto crime report",
        "container": "Chainalysis",
        "doi": None,
        "url": "https://www.chainalysis.com/reports/",
        "manual": True,
    },
]

CONTAINER_OVERRIDE = {
    "10.48550/arXiv.1908.02591": ("arXiv preprint", "1908.02591"),
    "10.48550/arXiv.1706.04599": ("arXiv preprint", "1706.04599"),
    "10.48550/arXiv.1705.07874": ("arXiv preprint", "1705.07874"),
}


def slug(item: dict) -> str:
    auth = (item.get("authorships") or [{}])
    fam = ((auth[0].get("author") or {}).get("display_name") or "anon").split()[-1].lower()
    return f"{fam}{item.get('publication_year','')}"


def fetch(doi: str) -> dict:
    url = f"https://api.openalex.org/works/https://doi.org/{doi}?mailto={MAILTO}"
    req = urllib.request.Request(url, headers={"User-Agent": f"refcheck (mailto:{MAILTO})"})
    last = None
    for attempt in range(4):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=40).read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 + 2 * attempt)
    raise RuntimeError(str(last))


def to_record(doi: str) -> dict:
    d = fetch(doi)
    authors = []
    for a in d.get("authorships") or []:
        au = a.get("author") or {}
        name = au.get("display_name") or ""
        parts = name.split()
        if not parts:
            continue
        family = parts[-1]
        given = " ".join(p[0] for p in parts[:-1] if p)
        authors.append({"family": family, "given": given})
    loc = d.get("primary_location") or {}
    src = (loc.get("source") or {}).get("display_name")
    biblio = d.get("biblio") or {}
    if doi in CONTAINER_OVERRIDE:
        container, arxid = CONTAINER_OVERRIDE[doi]
        src = container
        biblio = {"first_page": arxid}
    return {
        "key": slug(d),
        "authors": authors,
        "year": str(d.get("publication_year") or ""),
        "title": d.get("title") or "",
        "container": src or "",
        "volume": biblio.get("volume") or "",
        "issue": biblio.get("issue") or "",
        "pages": (
            f"{biblio.get('first_page')}--{biblio.get('last_page')}"
            if biblio.get("first_page") and biblio.get("last_page")
            else (biblio.get("first_page") or "")
        ),
        "doi": doi,
        "url": f"https://doi.org/{doi}",
        "manual": False,
    }


def main() -> None:
    records = []
    for doi in DOIS:
        try:
            records.append(to_record(doi))
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {doi}: {exc}")
        time.sleep(0.6)
    records.extend(MANUAL)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(records)} references to {OUT}")
    for r in records:
        a0 = r["authors"][0]["family"] if r["authors"] else "?"
        print(f"  {r['key']:<22} {r['year']:<5} {a0:<14} {r['title'][:60]}")


if __name__ == "__main__":
    main()
