"""Add accepted-paper presets for venues published as a journal issue (e.g. ISSTA in PACMSE).

Since 2024, ISSTA and FSE papers appear in Proceedings of the ACM on Software Engineering
(PACMSE, ISSN 2994-970X), one issue per conference ("ISSTA", "FSE"). OpenAlex resolves only the
journal, so the venue cannot be separated there; Crossref records the issue tag. This script
pulls one year of the journal from the Crossref REST API, keeps the papers of one issue, and
writes a preset with titles, DOIs and abstracts through build_preset_catalog.write_catalog
(which keeps every other preset and refreshes manifest.json).

Example:
  python scripts/build_crossref_preset.py --venue ISSTA --issn 2994-970X --issue ISSTA --year 2025 2026
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import time
from html import unescape
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_preset_catalog", ROOT / "scripts" / "build_preset_catalog.py")
catalog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(catalog)

CROSSREF = "https://api.crossref.org"


def clean_abstract(text: str) -> str:
    text = unescape(re.sub(r"<[^>]+>", " ", text or ""))
    text = re.sub(r"^\s*abstract[:.\s]*", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def crossref_issue(issn: str, issue: str, year: int) -> list[dict]:
    """All works of ``issn`` published in ``year`` whose issue tag equals ``issue``."""
    items: list[dict] = []
    cursor = "*"
    while True:
        params = {
            "filter": f"from-pub-date:{year}-01-01,until-pub-date:{year}-12-31,type:journal-article",
            "rows": 1000,
            "cursor": cursor,
            "select": "DOI,title,issue,volume,abstract",
        }
        resp = requests.get(f"{CROSSREF}/journals/{issn}/works", params=params, headers=catalog.HEADERS, timeout=60)
        resp.raise_for_status()
        message = resp.json()["message"]
        batch = message.get("items") or []
        items.extend(batch)
        cursor = message.get("next-cursor")
        if not batch or not cursor or len(items) >= int(message.get("total-results", 0)):
            break
        time.sleep(1.0)
    want = issue.casefold()
    return [it for it in items if str(it.get("issue") or "").casefold() == want]


def preset_papers(venue: str, year: int, works: list[dict]) -> list[dict]:
    papers = []
    for w in works:
        title = catalog.clean_text((w.get("title") or [""])[0])
        doi = str(w.get("DOI") or "").lower()
        if not title or not doi:
            continue
        paper = {
            "id": f"{venue}{year}_{doi.rsplit('/', 1)[-1]}",
            "title": title,
            "tier": "main",
            "doi": doi,
            "pdf_url": f"https://dl.acm.org/doi/pdf/{doi}",
        }
        abstract = clean_abstract(w.get("abstract") or "")
        if abstract:
            paper["abstract"] = abstract
        papers.append(paper)
    return papers


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--venue", required=True, help="Venue acronym, e.g. ISSTA")
    ap.add_argument("--slug", default=None, help="Preset slug (default: lower-case venue)")
    ap.add_argument("--issn", required=True, help="Journal ISSN, e.g. 2994-970X for PACMSE")
    ap.add_argument("--issue", required=True, help="Crossref issue tag, e.g. ISSTA")
    ap.add_argument("--year", type=int, nargs="+", required=True)
    ap.add_argument("--domain", default="Software Engineering")
    args = ap.parse_args()
    slug = args.slug or args.venue.lower()
    presets = []
    for year in args.year:
        works = crossref_issue(args.issn, args.issue, year)
        papers = preset_papers(args.venue, year, works)
        if not papers:
            print(f"no {args.issue} papers in {args.issn} for {year}", file=sys.stderr)
            return 1
        source = f"{CROSSREF}/journals/{args.issn}/works (issue {args.issue}, {year})"
        presets.append((args.venue, slug, year, args.domain, source, papers))
        print(f"{args.venue} {year}: {len(papers)} papers ({sum('abstract' in p for p in papers)} with abstracts)")
    catalog.write_catalog(presets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
