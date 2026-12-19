"""Local accepted-paper catalogs and open-access PDF retrieval."""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import re
import tempfile
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.resources import bundled_path

_VENUES = {
    name.casefold(): name
    for name in (
        "NeurIPS", "ICLR", "ICML", "CVPR", "ICCV", "ECCV", "ACL", "EMNLP",
        "AAAI", "COLM", "KDD", "ISCA", "ASPLOS", "MICRO", "HPCA", "DAC",
        "OSDI", "SOSP", "SIGMOD", "CHI", "CCS", "MICCAI", "ISSTA",
    )
}
_FULL_LENGTH_VENUES = set(_VENUES.values()) - {"DAC"}
_VENUES.update({"nips": "NeurIPS", "asp-dac": "ASP-DAC", "date": "DATE", "iccad": "ICCAD"})
_VENUE_NAMES = {
    "ISCA": "symposium on computer architecture",
    "ASPLOS": "architectural support for programming languages and operating systems",
    "MICRO": "symposium on microarchitecture",
    "HPCA": "high performance computer architecture",
    "ICLR": "international conference on learning representations",
    "NeurIPS": "neural information processing systems",
    "ICML": "international conference on machine learning",
    "DAC": "design automation conference",
    "ASP-DAC": "asia and south pacific design automation conference",
    "DATE": "design automation and test in europe",
    "ICCAD": "international conference on computer aided design",
    "CVPR": "computer vision and pattern recognition",
    "ACL": "annual meeting of the association for computational linguistics",
    "EMNLP": "empirical methods in natural language processing",
    "ICCV": "international conference on computer vision",
    "ECCV": "european conference on computer vision",
    "COLM": "conference on language modeling",
    "AAAI": "aaai conference on artificial intelligence",
    "KDD": "sigkdd conference on knowledge discovery and data mining",
    "OSDI": "operating systems design and implementation",
    "SOSP": "symposium on operating systems principles",
    "SIGMOD": "international conference on management of data",
    "CHI": "human factors in computing systems",
    "CCS": "computer and communications security",
    "MICCAI": "medical image computing and computer assisted intervention",
    "ISSTA": "symposium on software testing and analysis",
}
_STUB = re.compile(
    r"\b(?:workshops?|findings|extended abstract|short paper|demo paper|poster abstract|tiny paper|[234] pages?)\b"
)
_ACCEPTANCE = re.compile(r"\b(?:camera ready|accepted (?:at|to|for|in)|to appear in|main track)\b")
_NAMED_ACCEPTANCE = re.compile(r"\b(?:accepted (?:at|to|for|in)|to appear in|camera ready (?:for|at)) [a-z]")
_PEER_SOURCE_PRIORITY = {"official_proceedings": 0, "arxiv_venue_verified": 0, "arxiv_preprint": 1}
_PEER_SIDECAR = "peer_provenance.json"
_ATOM = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_OPENREVIEW_HOSTS = ("openreview.net", "api2.openreview.net")
_OPENREVIEW_HEADERS = {
    "Accept": "application/pdf,*/*",
    "Referer": "https://openreview.net/",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
}
_FEATURED_TIERS = {"award", "oral", "spotlight"}
_HTTP_ERRORS = (OSError, ValueError, http.client.HTTPException)
_HEADERS = {"User-Agent": "P-Accept (academic research tool)"}


def _presets_dir() -> Path:
    override = os.environ.get("P_ACCEPT_PRESETS_DIR")
    if override:
        return Path(override).expanduser()
    return bundled_path("data", "presets")


def list_presets() -> list[dict]:
    """Read the available venue-year entries from the local catalog."""
    try:
        with (_presets_dir() / "manifest.json").open(encoding="utf-8") as manifest:
            return json.load(manifest)["presets"]
    except FileNotFoundError:
        return []


def normalize_venue_name(venue: str) -> str:
    """Return the canonical spelling for known venue acronyms."""
    venue = venue.strip()
    return _VENUES.get(venue.casefold(), venue)


def min_pages_for_venue(venue: str) -> int:
    """Return the minimum page count for a full-length peer."""
    return 7 if normalize_venue_name(venue) in _FULL_LENGTH_VENUES else 5


def resolve_preset(
    venue: str, target_year: int | None = None, ref_year: int | None = None
) -> dict | None:
    """Resolve the requested reference year against available catalogs."""
    name = normalize_venue_name(venue).casefold()
    entries = sorted(
        (entry for entry in list_presets() if normalize_venue_name(entry["venue"]).casefold() == name),
        key=lambda entry: int(entry["year"]),
    )
    if not entries:
        return None
    if ref_year is not None:
        return next((entry for entry in reversed(entries) if int(entry["year"]) <= ref_year), entries[0])
    if target_year is not None:
        return next((entry for entry in reversed(entries) if int(entry["year"]) < target_year), entries[0])
    return entries[-1]


def load_preset_papers(preset_entry: dict) -> list[dict]:
    """Decompress a catalog's paper records."""
    with gzip.open(_presets_dir() / preset_entry["filename"], "rt", encoding="utf-8") as papers:
        return json.load(papers)


def title_tokens(title: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", title).casefold()
    return set(re.findall(r"[^\W_]+", normalized))


def title_jaccard(first: set[str], second: set[str]) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def search_preset_peers(
    candidate_text: str,
    venue: str,
    *,
    target_year: int | None = None,
    ref_year: int | None = None,
    top_k: int = 25,
    candidate_title: str = "",
    balanced_tiers: bool = True,
    allowed_tiers: frozenset[str] | None = None,
) -> tuple[dict | None, list[dict]]:
    """Rank the accepted catalog by local TF-IDF cosine similarity."""
    preset = resolve_preset(venue, target_year=target_year, ref_year=ref_year)
    if preset is None or top_k <= 0:
        return preset, []
    papers = load_preset_papers(preset)
    if allowed_tiers is not None:
        # Filter before retrieval so a mostly-poster catalog cannot crowd out
        # top-tier oral/award/spotlight peers before top_k truncation.
        papers = [paper for paper in papers if str(paper.get("tier") or "").lower() in allowed_tiers]
    if not papers:
        return preset, []

    documents = []
    for paper in papers:
        title = paper.get("title") or ""
        keywords = paper.get("keywords") or ""
        if isinstance(keywords, list):
            keywords = " ".join(keywords)
        documents.append(f"{title} {title} {paper.get('area') or ''} {keywords}")
    query = f"{candidate_title} {candidate_title} {candidate_text[:3000]}"
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=25000)
    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        scores = np.zeros(len(papers))
    else:
        scores = (vectorizer.transform([query]) @ matrix.T).toarray().ravel()

    tiers = {str(paper.get("tier") or "").lower() for paper in papers}
    mixed_tiers = balanced_tiers and "poster" in tiers and bool(tiers & _FEATURED_TIERS)
    cap = max(3, int(round(0.30 * top_k))) if mixed_tiers else top_k
    min_feat = min(cap, max(1, int(round(0.20 * top_k)))) if (mixed_tiers and top_k >= 5) else 0
    candidate_tokens = title_tokens(candidate_title)

    ranked_pool: list[tuple[dict, float]] = []
    for i in np.argsort(-scores, kind="stable"):
        paper = papers[i]
        if candidate_tokens and title_jaccard(candidate_tokens, title_tokens(paper.get("title") or "")) >= 0.80:
            continue
        ranked_pool.append((paper, float(scores[i])))

    selected_idx: set[int] = set()
    featured = 0
    if min_feat > 0:
        for idx, (paper, sim) in enumerate(ranked_pool):
            if sim <= 0.0:
                continue
            if str(paper.get("tier") or "").lower() in _FEATURED_TIERS:
                selected_idx.add(idx)
                featured += 1
                if featured >= min_feat:
                    break

    for idx, (paper, _sim) in enumerate(ranked_pool):
        if len(selected_idx) >= top_k:
            break
        if idx in selected_idx:
            continue
        if str(paper.get("tier") or "").lower() in _FEATURED_TIERS:
            if featured >= cap:
                continue
            featured += 1
        selected_idx.add(idx)

    matches = [
        {**ranked_pool[idx][0], "similarity": round(ranked_pool[idx][1], 4)}
        for idx in sorted(selected_idx)
    ]
    return preset, matches


def _read_url(url: str, timeout: int) -> bytes:
    headers = _OPENREVIEW_HEADERS if urllib.parse.urlsplit(url).hostname in _OPENREVIEW_HOSTS else _HEADERS
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _normalized_words(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def _short_title_prefix(title: str) -> str:
    prefix, colon, _ = unicodedata.normalize("NFKC", title).partition(":")
    prefix = prefix.strip()
    if colon and len(prefix) <= 28 and len(prefix.split()) <= 3:
        return _normalized_words(prefix)
    return ""


def _entry_year(date: str) -> int | None:
    return int(date[:4]) if re.match(r"^\d{4}-\d{2}-\d{2}", date) else None


def _mentions_venue(text: str, venue: str) -> bool:
    names = [venue, _VENUE_NAMES.get(venue, "")]
    if venue == "NeurIPS":
        names.append("NIPS")
    names = [_normalized_words(name) for name in names if name]
    # A known venue whose acronym or full name ends in this one (ASP-DAC for DAC) is not a mention of it.
    text = f" {text} "
    for other in [*_VENUES.values(), *_VENUE_NAMES.values()]:
        longer = _normalized_words(other)
        if any(longer.endswith(f" {name}") for name in names):
            text = text.replace(f" {longer} ", " ")
    return any(f" {name} " in text for name in names)


def _arxiv_venue_confirmation(comment: str, journal_ref: str, venue: str) -> bool | None:
    """Return venue evidence, or None when the metadata identifies a stub."""
    # Check clauses independently so a workshop version can coexist with explicit
    # main-track acceptance of a later version. Keep commas within a clause.
    clauses = [
        _normalized_words(clause)
        for clause in re.split(r"[;.!\n]+|,\s*(?=accepted |to appear )", f"{comment};{journal_ref}", flags=re.I)
    ]
    stub = any(_STUB.search(clause) for clause in clauses)
    conflicting_venue = any(
        _mentions_venue(clause, other)
        for clause in clauses for other in _VENUES.values()
        if other != venue and not _mentions_venue(clause, venue)
    )
    confirmed = False
    for clause in clauses:
        if _STUB.search(clause):
            continue
        target = _mentions_venue(clause, venue)
        acceptance = _ACCEPTANCE.search(clause)
        if target and (not stub or acceptance):
            return True
        if acceptance and not conflicting_venue and (not venue or not _NAMED_ACCEPTANCE.search(clause)):
            confirmed = True
    return None if stub else confirmed


def resolve_arxiv_pdf_by_title(
    title: str, *, venue: str = "", ref_year: int | None = None, timeout: int = 12
) -> dict | None:
    """Resolve an accepted catalog title to a guarded latest-version arXiv PDF."""
    tokens = title_tokens(title)
    if not tokens:
        return None
    prefix = _short_title_prefix(title)
    venue = normalize_venue_name(venue)
    phrase = " ".join(re.findall(r"[^\W_]+", title))
    query = urllib.parse.urlencode({"search_query": f'ti:"{phrase}"', "max_results": 5})
    try:
        root = ET.fromstring(_read_url(f"https://export.arxiv.org/api/query?{query}", timeout))
    except _HTTP_ERRORS + (ET.ParseError,):
        return None

    candidates = []
    for entry in root.findall("atom:entry", _ATOM):
        candidate = entry.findtext("atom:title", "", _ATOM)
        score = title_jaccard(tokens, title_tokens(candidate))
        if score < 0.90 or (prefix and _short_title_prefix(candidate) != prefix):
            continue
        source = _arxiv_entry_source(entry, venue, ref_year)
        if source:
            updated = entry.findtext("atom:updated", "", _ATOM).strip()
            candidates.append(((source["venue_confirmed"], score, updated), source))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _arxiv_entry_source(entry: ET.Element, venue: str, ref_year: int | None) -> dict | None:
    published = _entry_year(entry.findtext("atom:published", "", _ATOM).strip())
    updated = _entry_year(entry.findtext("atom:updated", "", _ATOM).strip())
    if ref_year is not None and not any(
        year is not None and ref_year - 2 <= year <= ref_year + 1 for year in (published, updated)
    ):
        return None
    comment = entry.findtext("arxiv:comment", "", _ATOM).strip()
    journal_ref = entry.findtext("arxiv:journal_ref", "", _ATOM).strip()
    confirmed = _arxiv_venue_confirmation(comment, journal_ref, venue)
    if confirmed is None:
        return None
    identifier = entry.findtext("atom:id", "", _ATOM).strip().partition("/abs/")[2]
    match = re.fullmatch(r"(\d{4}\.\d{4,5}|[a-zA-Z.-]+/\d{7})(v\d+)?", identifier)
    if not match:
        return None
    base_id, version = match.groups()
    return {
        "arxiv_id": base_id,
        "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
        "provenance": "arxiv_venue_verified" if confirmed else "arxiv_preprint",
        "venue_confirmed": confirmed,
        "arxiv_version": version,
        "comment": comment,
        "published_year": published,
    }


def _normalize_doi(doi: str) -> str:
    doi = doi.strip().casefold().removeprefix("doi:")
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi).strip()


def _openalex_pdf_by_doi(doi: str, timeout: int) -> str | None:
    url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(_normalize_doi(doi))}"
    try:
        work = json.loads(_read_url(url, timeout))
    except _HTTP_ERRORS:
        return None
    for location in [work.get("best_oa_location"), *(work.get("locations") or [])]:
        if location and location.get("pdf_url") and location.get("is_oa", True):
            return location["pdf_url"]
    return None


def paper_identity_keys(paper: dict) -> set[tuple[str, str]]:
    """Build cross-provider keys from paper metadata and known PDF URLs."""
    keys = set()
    tokens = title_tokens(paper.get("title") or "")
    if tokens:
        keys.add(("title", " ".join(sorted(tokens))))
    doi = _normalize_doi(paper.get("doi") or "")
    if doi:
        keys.add(("doi", doi))
    if paper.get("arxiv_id"):
        keys.add(("arxiv", re.sub(r"v\d+$", "", paper["arxiv_id"])))
    for field in ("pdf_url", "download_url", "url"):
        if not paper.get(field):
            continue
        url = urllib.parse.urlsplit(paper[field])
        host = (url.hostname or "").removeprefix("www.")
        if host in {"arxiv.org", "export.arxiv.org"} and url.path.startswith(("/abs/", "/pdf/")):
            arxiv_id = url.path.split("/", 2)[2].removesuffix(".pdf")
            keys.add(("arxiv", re.sub(r"v\d+$", "", arxiv_id)))
        if host:
            keys.add(("url", urllib.parse.urlunsplit(("", host, url.path, url.query, ""))))
    return keys


def _pdf_page_count(data: bytes) -> int:
    if not data.startswith(b"%PDF-"):
        return 0
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return len(document) if not document.is_repaired else 0
    except (RuntimeError, ValueError):
        return 0


def is_valid_pdf(data: bytes, min_pages: int = 4) -> bool:
    """Check the PDF signature, integrity and page count."""
    return _pdf_page_count(data) >= min_pages


def peer_source_priority(source: str) -> int:
    """Prefer verified copies to preprints, then local PDFs of unknown provenance."""
    return _PEER_SOURCE_PRIORITY.get(source, 2)


def read_peer_provenance(directory: Path) -> dict[str, dict]:
    """Read source metadata keyed by PDF filename."""
    try:
        data = json.loads((directory / _PEER_SIDECAR).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {name: info for name, info in data.items() if isinstance(info, dict)} if isinstance(data, dict) else {}


def write_peer_provenance(directory: Path, provenance: dict[str, dict]) -> None:
    """Atomically replace the provenance sidecar."""
    _cache_pdf(
        directory / _PEER_SIDECAR,
        (json.dumps(provenance, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


def _official_pdf_urls(direct: str, oid: str | None = None) -> list[str]:
    parsed = urllib.parse.urlsplit(direct)
    openreview = (parsed.hostname or "").removeprefix("www.") in _OPENREVIEW_HOSTS
    if openreview and not oid:
        oid = (urllib.parse.parse_qs(parsed.query).get("id") or [None])[0]
    urls = []
    if oid:
        query = urllib.parse.urlencode({"id": oid})
        urls.extend(f"https://{host}/pdf?{query}" for host in _OPENREVIEW_HOSTS)
    if direct and not (openreview and oid) and not _is_arxiv_url(direct):
        urls.append(direct)
    return urls


def _pdf_candidates(paper: dict, venue: str, year: int, timeout: int):
    for url in _official_pdf_urls(paper.get("pdf_url") or "", paper.get("openreview_id")):
        yield {"source_url": url, "provenance": "official_proceedings"}
    if paper.get("doi"):
        url = _openalex_pdf_by_doi(paper["doi"], timeout)
        if url and not _is_arxiv_url(url):
            yield {"source_url": url, "provenance": "official_proceedings"}

    resolved = resolve_arxiv_pdf_by_title(paper.get("title") or "", venue=venue, ref_year=year, timeout=min(timeout, 12))
    if resolved:
        yield {**resolved, "source_url": resolved["pdf_url"]}


def _is_arxiv_url(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    return host == "arxiv.org" or host.endswith(".arxiv.org")


def _cache_path(paper: dict, cache_dir: Path) -> Path:
    identifier = str(paper.get("id") or paper.get("arxiv_id") or paper.get("doi") or paper.get("title") or "")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", identifier).strip("_")
    if not safe or safe != identifier or len(safe) > 160:
        digest = hashlib.sha256(identifier.encode()).hexdigest()[:12]
        safe = f"{safe[:150] or 'paper'}_{digest}"
    return cache_dir / f"{safe}.pdf"


def _cache_pdf(path: Path, data: bytes) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
            temp_path = Path(temporary.name)
            temporary.write(data)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def download_preset_peers(
    preset_entry: dict,
    matches: list[dict],
    *,
    k: int = 10,
    cache_dir: Path | None = None,
    max_attempts: int = 40,
    timeout: int = 25,
) -> dict:
    """Collect up to k unique full-length peers, preferring confirmed sources."""
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "p-accept" / "peers" / f"{preset_entry['slug']}_{preset_entry['year']}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    provenance = read_peer_provenance(cache_dir)
    venue, year = preset_entry["venue"], int(preset_entry["year"])
    min_pages = min_pages_for_venue(venue)
    confirmed = []
    preprints = []
    seen_confirmed = set()
    confirmed_paths = set()
    seen_preprints = set()
    preprint_paths = set()
    ranked = sorted(matches, key=lambda paper: paper.get("similarity", 0), reverse=True)
    has_non_featured = any(str(p.get("tier") or "").lower() not in _FEATURED_TIERS for p in ranked)
    if has_non_featured and k >= 5:
        min_feat = max(1, min(2, int(round(0.20 * k))))
        feat_head = [
            p for p in ranked
            if str(p.get("tier") or "").lower() in _FEATURED_TIERS and float(p.get("similarity", 0.0)) > 0.0
        ][:min_feat]
        head_ids = {id(p) for p in feat_head}
        attempt_list = feat_head + [p for p in ranked if id(p) not in head_ids]
    else:
        attempt_list = ranked
    for paper in attempt_list[:max(0, max_attempts)]:
        if len(confirmed) >= k:
            break
        dest = _cache_path(paper, cache_dir)
        if dest in confirmed_paths or paper_identity_keys(paper) & seen_confirmed:
            continue
        metadata = {
            "paper_id": paper.get("id"), "title": paper.get("title"),
            "venue": venue, "year": year, "tier": paper.get("tier"),
            "similarity": paper.get("similarity", 0),
        }
        if paper.get("award_name"):
            metadata["award_name"] = paper.get("award_name")
        cached = provenance.get(dest.name, {})
        data = None
        pages = 0
        identity = ("paper_id", "title", "venue", "year")
        if (
            str(cached.get("provenance")) in _PEER_SOURCE_PRIORITY and isinstance(cached.get("source_url"), str)
            and cached["source_url"]
            and all(cached.get(key) == metadata[key] for key in identity)
        ):
            try:
                pages = _pdf_page_count(dest.read_bytes())
            except OSError:
                pass
        if pages >= min_pages:
            source = cached
        else:
            tried = set()
            for source in _pdf_candidates(paper, venue, year, timeout):
                url = source["source_url"]
                if url in tried or paper_identity_keys({"download_url": url}) & seen_confirmed:
                    continue
                tried.add(url)
                try:
                    data = _read_url(url, timeout)
                except _HTTP_ERRORS:
                    continue
                pages = _pdf_page_count(data)
                if pages >= min_pages:
                    break
            else:
                continue

        metadata.update(
            provenance=source["provenance"], source_url=source["source_url"],
            arxiv_version=source.get("arxiv_version"), pages=pages,
        )
        record = {**paper, **metadata, "download_url": metadata["source_url"]}
        if source.get("arxiv_id"):
            record["arxiv_id"] = source["arxiv_id"]
        keys = paper_identity_keys(record)
        if keys & seen_confirmed:
            continue
        if metadata["provenance"] == "arxiv_preprint":
            if len(preprints) < k and dest not in preprint_paths and not keys & seen_preprints:
                preprints.append((dest, data, metadata, record))
                seen_preprints.update(keys)
                preprint_paths.add(dest)
        else:
            confirmed.append((dest, data, metadata, record))
            seen_confirmed.update(keys)
            confirmed_paths.add(dest)

    backfill = [
        peer for peer in preprints
        if peer[0] not in confirmed_paths and not paper_identity_keys(peer[3]) & seen_confirmed
    ]
    paths, records = [], []
    for dest, data, metadata, record in (confirmed + backfill)[:k]:
        if data is not None:
            _cache_pdf(dest, data)
        provenance[dest.name] = metadata
        paths.append(dest)
        records.append(record)
    write_peer_provenance(cache_dir, provenance)
    return {"preset": preset_entry, "pdf_paths": paths, "fetched_records": records, "suggestions": matches[:15]}
