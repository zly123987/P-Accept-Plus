"""Venue fit: does the target venue accept this kind of contribution?

Stages A-C rank a submission against papers the venue accepted. Those peers are in scope by
construction, so the ranking says how good the submission is *if* the venue treats it as in
scope; it says nothing about whether it does. A careful software-engineering study can outrank
off-topic NLP papers and still be rejected at an NLP venue as out of scope.

This stage estimates fit from two kinds of evidence:

1. Nominal scope: the venue's call for papers (``scope`` in configs/venues.yaml, or
   ``--scope-statement``).
2. Empirical scope: papers the venue accepted in earlier years (preset catalogs plus optional
   ``--scope-catalog`` files). Venues drift: ACL now accepts papers on code models, LLM agents
   and LLM safety, none of which a narrow reading of "computational linguistics" covers. A
   topic is in scope when accepted papers show the venue takes it.

Retrieval is local TF-IDF over the catalog, queried with the candidate's own text and with
neutral search phrases the model proposes for it. A blind judge then sorts the retrieved pool:
a *direct* precedent shares the submission's object of study and the element that made the
precedent fit the venue; a *partial* precedent shares the domain or method but not that
element; a paper that merely shares words is not a precedent. The judge assigns one of five
fit levels, and the level is clamped to what the cited precedents can support.

Fit enters P(Accept) as a mixture: with probability ``f`` the committee treats the paper as in
scope and the calibrated merit probability applies; otherwise it is rejected for scope
(``SCOPE_REJECT_FLOOR``). The factors per level are explicit priors, not fitted values; the
report shows them next to the merit probability so a reader can undo the adjustment.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.presets import list_presets, load_preset_papers, normalize_venue_name, title_jaccard, title_tokens
from p_accept.resources import bundled_path

FIT_LEVELS: tuple[str, ...] = ("out_of_scope", "weak", "emerging", "established", "core")  # ascending
FIT_LABELS: dict[str, str] = {
    "core": "Core",
    "established": "Established (expanded scope)",
    "emerging": "Emerging",
    "weak": "Weak",
    "out_of_scope": "Out of scope",
}
# Probability that the committee judges the paper on merit rather than rejecting it for scope.
# Priors chosen by hand, not fitted: override with --scope-factors.
DEFAULT_FIT_FACTORS: dict[str, float] = {
    "core": 1.00,
    "established": 0.90,
    "emerging": 0.60,
    "weak": 0.25,
    "out_of_scope": 0.05,
}
SCOPE_REJECT_FLOOR = 0.01
DEFAULT_POOL_SIZE = 40
DEFAULT_PHRASE_HITS = 6
MAX_POOL = 64
MAX_CITED_PRECEDENTS = 12
PROMPT_VERSION = "venue_fit_v3"

# Probability fields of a calibration result that the fit mixture rescales.
PROBABILITY_FIELDS: tuple[str, ...] = (
    "p_accept",
    "ci_low",
    "ci_high",
    "p_oracle",
    "oracle_ci_low",
    "oracle_ci_high",
    "p_single_shot",
    "single_shot_ci_low",
    "single_shot_ci_high",
)


# ---------------------------------------------------------------------------------- catalog
@dataclass
class CatalogPaper:
    """One paper the venue accepted."""

    pid: str
    title: str
    year: int | None = None
    tier: str = ""
    abstract: str = ""
    keywords: str = ""
    source: str = ""

    def document(self) -> str:
        return f"{self.title} {self.title} {self.keywords} {self.abstract[:1500]}".strip()


def _norm_title(title: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (title or "").lower()))


def _clean_abstract(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"^\s*abstract[:.\s]*", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def _paper_from_record(rec: dict[str, Any], *, venue: str, year: int | None, source: str) -> CatalogPaper | None:
    title = str(rec.get("title") or "").strip()
    if not title:
        return None
    keywords = rec.get("keywords") or ""
    if isinstance(keywords, list):
        keywords = " ".join(str(k) for k in keywords)
    area = rec.get("area") or rec.get("primary_area") or ""
    rec_year = rec.get("year")
    try:
        rec_year = int(rec_year) if rec_year not in (None, "") else year
    except (TypeError, ValueError):
        rec_year = year
    pid = str(rec.get("id") or rec.get("doi") or f"{venue}_{rec_year}_{_norm_title(title)[:40]}")
    return CatalogPaper(
        pid=pid,
        title=title,
        year=rec_year,
        tier=str(rec.get("tier") or ""),
        abstract=_clean_abstract(str(rec.get("abstract") or "")),
        keywords=f"{keywords} {area}".strip(),
        source=source,
    )


def _read_catalog_file(path: Path) -> list[dict[str, Any]]:
    """Read accepted papers from .json / .json.gz / .jsonl / .csv (title required)."""
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
        name = path.stem
    else:
        name = path.name
    text = raw.decode("utf-8")
    if name.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(text)))
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("papers") or data.get("items") or []
    return [d for d in data if isinstance(d, dict)]


def load_venue_catalog(
    venue: str,
    *,
    max_year: int | None = None,
    extra_paths: Iterable[str | Path] = (),
    exclude_title: str = "",
) -> list[CatalogPaper]:
    """Accepted papers of ``venue`` up to ``max_year`` from the presets and any extra catalogs.

    The candidate itself (title Jaccard >= 0.8 with ``exclude_title``) is dropped so a published
    paper cannot serve as its own precedent.
    """
    want = normalize_venue_name(venue).casefold()
    papers: list[CatalogPaper] = []
    for entry in list_presets():
        if normalize_venue_name(entry["venue"]).casefold() != want:
            continue
        year = int(entry["year"])
        if max_year is not None and year > max_year:
            continue
        for rec in load_preset_papers(entry):
            p = _paper_from_record(rec, venue=venue, year=year, source=f"preset:{entry['key']}")
            if p:
                papers.append(p)
    for path in extra_paths:
        path = Path(path)
        for rec in _read_catalog_file(path):
            p = _paper_from_record(rec, venue=venue, year=None, source=f"file:{path.name}")
            if p and (max_year is None or p.year is None or p.year <= max_year):
                papers.append(p)
    cand_tokens = title_tokens(exclude_title) if exclude_title else set()
    seen: set[str] = set()
    out: list[CatalogPaper] = []
    for p in papers:
        key = _norm_title(p.title)
        if not key or key in seen:
            continue
        if cand_tokens and title_jaccard(cand_tokens, title_tokens(p.title)) >= 0.80:
            continue
        seen.add(key)
        out.append(p)
    return out


# ---------------------------------------------------------------------------------- retrieval
@dataclass
class PoolEntry:
    paper: CatalogPaper
    score: float
    via: list[str] = field(default_factory=list)


def retrieve_precedents(
    catalog: list[CatalogPaper],
    main_query: str,
    phrases: Iterable[str] = (),
    *,
    k: int = DEFAULT_POOL_SIZE,
    phrase_hits: int = DEFAULT_PHRASE_HITS,
    max_pool: int = MAX_POOL,
) -> list[PoolEntry]:
    """Union of the top-k papers for the candidate text and the top hits for each search phrase."""
    if not catalog:
        return []
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=40000, sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform([p.document() for p in catalog])
    except ValueError:
        return []
    pool: dict[int, PoolEntry] = {}

    def add(query: str, top: int, tag: str) -> None:
        if not query.strip() or top <= 0:
            return
        scores = (vectorizer.transform([query]) @ matrix.T).toarray().ravel()
        for idx in np.argsort(-scores, kind="stable")[:top]:
            if scores[idx] <= 0.0:
                break
            entry = pool.setdefault(int(idx), PoolEntry(paper=catalog[int(idx)], score=0.0))
            entry.score = max(entry.score, float(scores[idx]))
            if tag not in entry.via:
                entry.via.append(tag)

    add(main_query, k, "text")
    for i, phrase in enumerate(p for p in phrases if p and p.strip()):
        add(phrase, phrase_hits, f"phrase{i + 1}")
    ranked = sorted(pool.values(), key=lambda e: (-len(e.via), -e.score, e.paper.title))
    return ranked[:max_pool]


# ---------------------------------------------------------------------------------- scope text
def venue_scope_statement(venue: str, venues_yaml: Path | None = None) -> str:
    """Nominal scope from configs/venues.yaml (``scope``), falling back to name and domain."""
    import yaml  # local import: optional at module import time

    path = venues_yaml or bundled_path("configs", "venues.yaml")
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except OSError:
        data = {}
    venues = data.get("venues") or {}
    want = normalize_venue_name(venue).casefold()
    for name, info in venues.items():
        if normalize_venue_name(str(name)).casefold() == want and isinstance(info, dict):
            if info.get("scope"):
                return str(info["scope"]).strip()
            parts = [str(info.get("full_name") or name)]
            if info.get("domain"):
                parts.append(f"(domain: {str(info['domain']).replace('_', ' ')})")
            return " ".join(parts)
    return f"{venue} (no scope statement on file; rely on the accepted papers)"


# ---------------------------------------------------------------------------------- prompts
DESCRIPTOR_SYSTEM = """You describe a research paper neutrally so that related published work can be found by a keyword search over paper titles.
Describe what the paper studies and contributes. Do not tailor the description to any venue, and do not judge quality.
Return one JSON object:
{
  "object_of_study": "what the paper studies (the thing measured, built, or analysed)",
  "research_question": "the main question the paper answers",
  "method": "how it answers it",
  "artifacts": "datasets, tools, or benchmarks it contributes (or empty)",
  "field": "the research field its main contribution advances",
  "search_phrases": ["6 to 8 short phrases (2-6 words) in the vocabulary a related paper's TITLE would use"]
}"""

JUDGE_SYSTEM = """You are a senior area chair deciding whether a submission is within the scope of a venue. You judge SCOPE ONLY, never quality: a weak paper can be in scope and an excellent one out of scope.

Evidence you get:
1. The venue's nominal scope (its call for papers).
2. A pool of papers the venue ACCEPTED in earlier years, retrieved by keyword similarity to the submission. Many pool papers are only lexical matches.

How venues work: scope drifts. When the venue has repeatedly accepted papers on a topic outside its traditional core, that topic is in scope today, whatever the call's wording suggests. When it has not, reviewers will question the fit even if the call's wording could be stretched to cover the paper.

Classify pool papers you rely on:
- "direct": the accepted paper shares the submission's object of study AND the element that made that paper fit the venue (for an NLP venue, language, text, or language models as object or method; for a program-analysis venue, programs and their analysis or testing). A direct precedent shows that this kind of contribution is accepted.
- "partial": shares the submission's specific problem, task, or kind of artifact, but the element that made it fit the venue is absent from the submission (e.g. at an NLP venue, an accepted paper applies language models to protein structure prediction, while the submission predicts protein structure with a physics simulation).
- Not precedents, do not cite them: papers that share only words with the submission (a paper on social bias in language models is not a precedent for one on the bias of statistical estimators); papers that share only a general-purpose technology such as LLMs, deep learning, or statistics, applied to a different problem; papers that share only a broad area such as security, education, or health.

Fit levels:
- "core": the main contribution falls squarely within the nominal scope.
- "established": outside the traditional core, but at least two direct precedents show the venue accepts this kind of contribution.
- "emerging": one direct precedent, or several partial precedents plus a credible venue-relevant element; reviewers may question the fit.
- "weak": only partial precedents; the submission lacks the element that made those precedents fit.
- "out_of_scope": no genuine precedent and outside the nominal scope.

Return one JSON object:
{
  "object_of_study": "...",
  "main_contribution_field": "...",
  "nominal_scope_match": true or false,
  "nominal_scope_evidence": "which listed area, if any, covers the MAIN contribution, and why",
  "venue_element": "what in the submission ties it to the venue's subject, or 'none'",
  "precedents": [{"id": "P07", "strength": "direct" or "partial", "why": "one sentence"}],
  "fit_level": "core" | "established" | "emerging" | "weak" | "out_of_scope",
  "rationale": "2-4 sentences grounded in the cited precedents and the nominal scope",
  "raise_fit": ["concrete changes to the submission that would make it fit this venue (empty if core)"]
}
Cite at most 12 precedents, using only IDs from the pool."""


def _candidate_block(view: dict[str, Any]) -> str:
    lines = [f"Title: {view.get('title') or '(untitled)'}"]
    for key, label in (
        ("research_area", "Research area (from a separate technical audit)"),
        ("core_claim", "Core claim (from a separate technical audit)"),
        ("contribution_type", "Contribution type"),
    ):
        if view.get(key):
            lines.append(f"{label}: {view[key]}")
    lines.append("Excerpt (blinded; abstract and introduction first):")
    lines.append(str(view.get("excerpt") or "")[:8000])
    return "\n".join(lines)


def descriptor_prompt(view: dict[str, Any]) -> str:
    return "SUBMISSION\n" + _candidate_block(view)


def judge_prompt(venue: str, scope_statement: str, view: dict[str, Any], pool: list[tuple[str, PoolEntry]]) -> str:
    rows = []
    for pid, entry in pool:
        p = entry.paper
        meta = ", ".join(x for x in (str(p.year or ""), p.tier) if x)
        row = f"{pid} [{meta}] {p.title}"
        if p.abstract:
            row += f" -- {p.abstract[:280]}"
        rows.append(row)
    return (
        f"VENUE: {venue}\n\nNOMINAL SCOPE:\n{scope_statement}\n\n"
        f"ACCEPTED-PAPER POOL ({len(pool)} papers the venue accepted earlier; keyword-retrieved):\n"
        + "\n".join(rows)
        + "\n\nSUBMISSION\n"
        + _candidate_block(view)
    )


# ---------------------------------------------------------------------------------- evaluation
def _cached_call(evaluator: Any, ckpt: Any, stage: str, system: str, user: str, max_tokens: int) -> dict[str, Any]:
    from p_accept.evaluators.base import CheckpointStore

    key = CheckpointStore.make_key(
        PROMPT_VERSION, stage, *CheckpointStore.evaluator_key_parts(evaluator),
        hashlib.sha256((system + "\n" + user).encode("utf-8")).hexdigest(),
    )
    if ckpt is not None:
        hit = ckpt.get(key)
        if hit and isinstance(hit.get("parsed"), dict):
            return hit["parsed"]
    resp = evaluator.complete_json(system, user, temperature=0.0, max_tokens=max_tokens)
    parsed = resp.parsed if isinstance(resp.parsed, dict) else {}
    if ckpt is not None and parsed:
        ckpt.put(key, {"stage": f"venue_fit:{stage}", "model": f"{resp.provider}:{resp.model}",
                       "parsed": parsed, "latency_s": resp.latency_s})
    return parsed


def _level_index(level: str) -> int:
    return FIT_LEVELS.index(level) if level in FIT_LEVELS else 0


def reconcile_level(judged: str, *, direct: int, partial: int, nominal_match: bool) -> tuple[str, list[str]]:
    """Clamp the judged level to what the cited evidence supports; return (level, notes)."""
    notes: list[str] = []
    if judged not in FIT_LEVELS:
        notes.append(f"unparseable level {judged!r} treated as weak")
        judged = "weak"
    if nominal_match:
        upper = "core"
    elif direct >= 2:
        upper = "established"
    elif direct == 1 or partial >= 2:
        upper = "emerging"
    elif partial == 1:
        upper = "weak"
    else:
        upper = "out_of_scope"
    if direct >= 2:
        lower = "established"
    elif direct == 1 or nominal_match:
        lower = "emerging"
    elif partial >= 1:
        lower = "weak"
    else:
        lower = "out_of_scope"
    if _level_index(lower) > _level_index(upper):
        lower = upper
    level = judged
    if _level_index(level) > _level_index(upper):
        notes.append(f"judged '{judged}' exceeds what the cited precedents support; capped at '{upper}'")
        level = upper
    if _level_index(level) < _level_index(lower):
        notes.append(f"judged '{judged}' is below what the cited precedents imply; raised to '{lower}'")
        level = lower
    return level, notes


def parse_factors(spec: str | None) -> dict[str, float]:
    """Parse 'core=1,established=0.9,...' over the defaults."""
    factors = dict(DEFAULT_FIT_FACTORS)
    if not spec:
        return factors
    for part in spec.split(","):
        if not part.strip():
            continue
        name, _, value = part.partition("=")
        name = name.strip()
        if name not in factors:
            raise ValueError(f"unknown fit level {name!r}; expected one of {', '.join(FIT_LEVELS)}")
        v = float(value)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"fit factor for {name} must lie in [0, 1]")
        factors[name] = v
    return factors


def run_venue_fit(
    evaluator: Any,
    *,
    venue: str,
    candidate_view: dict[str, Any],
    catalog: list[CatalogPaper],
    scope_statement: str,
    ckpt: Any = None,
    runs: int = 2,
    seed: int = 42,
    factors: dict[str, float] | None = None,
    pool_size: int = DEFAULT_POOL_SIZE,
) -> dict[str, Any] | None:
    """Run descriptor + judge calls and return a JSON-serializable fit record.

    A judge response without a valid fit level is discarded, never read as "out of scope".
    Returns None when no judge run produced a usable answer.
    """
    factors = factors or dict(DEFAULT_FIT_FACTORS)
    descriptor = _cached_call(evaluator, ckpt, "descriptor", DESCRIPTOR_SYSTEM, descriptor_prompt(candidate_view), 1200)
    phrases = [str(p) for p in (descriptor.get("search_phrases") or []) if isinstance(p, str)][:8]
    main_query = " ".join(
        str(x) for x in (
            candidate_view.get("title"), candidate_view.get("title"),
            descriptor.get("object_of_study"), descriptor.get("research_question"),
            str(candidate_view.get("excerpt") or "")[:3000],
        ) if x
    )
    pool = retrieve_precedents(catalog, main_query, phrases, k=pool_size)
    run_records: list[dict[str, Any]] = []
    invalid_runs = 0
    for r in range(max(1, runs)):
        order = list(pool)
        random.Random(seed + r).shuffle(order)
        labelled = [(f"P{i + 1:02d}", e) for i, e in enumerate(order)]
        by_id = {pid: e for pid, e in labelled}
        parsed = _cached_call(
            evaluator, ckpt, f"judge{r}", JUDGE_SYSTEM,
            judge_prompt(venue, scope_statement, candidate_view, labelled), 2500,
        )
        cited: list[dict[str, Any]] = []
        for item in (parsed.get("precedents") or [])[:MAX_CITED_PRECEDENTS]:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id") or "").strip()
            strength = str(item.get("strength") or "").strip().lower()
            if pid not in by_id or strength not in ("direct", "partial"):
                continue
            p = by_id[pid].paper
            cited.append({"title": p.title, "year": p.year, "tier": p.tier, "strength": strength,
                          "why": str(item.get("why") or "")})
        direct = sum(1 for c in cited if c["strength"] == "direct")
        partial = sum(1 for c in cited if c["strength"] == "partial")
        nominal = bool(parsed.get("nominal_scope_match") is True)
        judged = str(parsed.get("fit_level") or "").strip().lower()
        if judged not in FIT_LEVELS:
            invalid_runs += 1
            continue
        level, notes = reconcile_level(judged, direct=direct, partial=partial, nominal_match=nominal)
        run_records.append({
            "judged_level": judged or None,
            "level": level,
            "factor": factors[level],
            "reconcile_notes": notes,
            "nominal_scope_match": nominal,
            "nominal_scope_evidence": str(parsed.get("nominal_scope_evidence") or ""),
            "venue_element": str(parsed.get("venue_element") or ""),
            "object_of_study": str(parsed.get("object_of_study") or ""),
            "main_contribution_field": str(parsed.get("main_contribution_field") or ""),
            "direct_precedents": direct,
            "partial_precedents": partial,
            "precedents": cited,
            "rationale": str(parsed.get("rationale") or ""),
            "raise_fit": [str(x) for x in (parsed.get("raise_fit") or []) if isinstance(x, str)],
        })
    if not run_records:
        return None
    levels = [rec["level"] for rec in run_records]
    factor = float(np.mean([rec["factor"] for rec in run_records]))
    lo, hi = min(levels, key=_level_index), max(levels, key=_level_index)
    years = sorted({p.year for p in catalog if p.year})
    return {
        "prompt_version": PROMPT_VERSION,
        "venue": venue,
        "scope_statement": scope_statement,
        "catalog_papers": len(catalog),
        "catalog_years": years,
        "catalog_sources": sorted({p.source for p in catalog}),
        "descriptor": descriptor,
        "pool": [{"title": e.paper.title, "year": e.paper.year, "tier": e.paper.tier,
                  "similarity": round(e.score, 4), "via": e.via} for e in pool],
        "runs": run_records,
        "invalid_runs": invalid_runs,
        "fit_level": lo if lo == hi else f"{lo}..{hi}",
        "fit_level_label": FIT_LABELS[lo] if lo == hi else f"{FIT_LABELS[lo]} to {FIT_LABELS[hi]}",
        "runs_agree": lo == hi,
        "fit_factor": round(factor, 4),
        "factors": factors,
        "scope_reject_floor": SCOPE_REJECT_FLOOR,
    }


def mix(p: float, factor: float, floor: float = SCOPE_REJECT_FLOOR) -> float:
    """P(accept) when the committee judges merit with probability ``factor``, else rejects for scope."""
    return float(factor * p + (1.0 - factor) * floor)


def apply_fit_to_calibration(cal_pred: dict[str, Any], fit: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``cal_pred`` with every probability field mixed by the fit factor.

    The in-scope (merit) values are kept under ``merit`` so the adjustment can be undone.
    Positioning must be recomputed by the caller from the new probabilities.
    """
    out = dict(cal_pred)
    factor = float(fit["fit_factor"])
    floor = float(fit.get("scope_reject_floor", SCOPE_REJECT_FLOOR))
    out["merit"] = {k: cal_pred[k] for k in PROBABILITY_FIELDS if isinstance(cal_pred.get(k), (int, float))}
    out["merit"]["positioning"] = cal_pred.get("positioning")
    for k in PROBABILITY_FIELDS:
        if isinstance(cal_pred.get(k), (int, float)):
            out[k] = mix(float(cal_pred[k]), factor, floor)
    out["venue_fit_factor"] = factor
    return out


def candidate_view(title: str, excerpt: str, dossier: dict[str, Any] | None = None) -> dict[str, Any]:
    """Assemble the candidate fields the fit prompts use (Stage A fields when available)."""
    view: dict[str, Any] = {"title": title, "excerpt": excerpt}
    if isinstance(dossier, dict):
        view["research_area"] = dossier.get("research_area") or ""
        view["core_claim"] = dossier.get("paper_core_claim") or dossier.get("core_claim") or ""
        routing = dossier.get("routing_hypotheses") or {}
        if isinstance(routing, dict):
            view["contribution_type"] = routing.get("contribution_type") or ""
    return view


def format_fit_markdown(fit: dict[str, Any], merit: dict[str, Any] | None = None) -> str:
    """Markdown section for the report."""
    lines = ["## Venue Fit (Scope)", ""]
    lines.append(
        f"- **Fit level:** **{fit['fit_level_label']}** · fit factor `{fit['fit_factor']:.2f}` "
        f"(probability the committee judges the paper on merit rather than rejecting it for scope; "
        f"hand-set priors {', '.join(f'{k} {v:.2f}' for k, v in fit['factors'].items())})"
    )
    if merit and isinstance(merit.get("p_accept"), (int, float)):
        lines.append(
            f"- **P(Accept | in scope)** (Stages A–D merit) = **{100 * merit['p_accept']:.1f}%** → "
            f"scope-adjusted P(Accept) = **{100 * mix(merit['p_accept'], fit['fit_factor'], fit['scope_reject_floor']):.1f}%**"
        )
    years = fit.get("catalog_years") or []
    lines.append(
        f"- **Evidence:** nominal scope + {fit['catalog_papers']:,} accepted papers"
        + (f" ({years[0]}–{years[-1]})" if years else "")
        + f"; {len(fit.get('pool') or [])} retrieved for review; {len(fit['runs'])} independent judge run(s)"
        + ("" if fit["runs_agree"] else " **(runs disagree)**")
    )
    lines.append("")
    lines.append(f"> **Nominal scope:** {fit['scope_statement']}")
    lines.append("")
    for i, run in enumerate(fit["runs"], 1):
        lines.append(
            f"**Run {i}: {FIT_LABELS.get(run['level'], run['level'])}** "
            f"(judged `{run['judged_level']}`; {run['direct_precedents']} direct / {run['partial_precedents']} partial precedents; "
            f"nominal scope match: {'yes' if run['nominal_scope_match'] else 'no'})"
        )
        if run["reconcile_notes"]:
            lines.append(f"- Evidence check: {'; '.join(run['reconcile_notes'])}")
        if run["main_contribution_field"]:
            lines.append(f"- Main contribution field: {run['main_contribution_field']}")
        if run["venue_element"]:
            lines.append(f"- Venue-relevant element: {run['venue_element']}")
        if run["rationale"]:
            lines.append(f"- Rationale: {run['rationale']}")
        lines.append("")
    best = max(fit["runs"], key=lambda r: len(r["precedents"]))
    if best["precedents"]:
        lines += ["| Accepted precedent | Year | Strength | Why |", "| :--- | :---: | :---: | :--- |"]
        for c in best["precedents"]:
            why = c["why"].replace("|", "/")
            lines.append(f"| {c['title']} | {c['year'] or ''} | {c['strength']} | {why} |")
        lines.append("")
    raise_fit = []
    for run in fit["runs"]:
        for item in run["raise_fit"]:
            if item not in raise_fit:
                raise_fit.append(item)
    if raise_fit:
        lines.append("**What would raise the fit:**")
        lines += [f"{i}. {item}" for i, item in enumerate(raise_fit[:6], 1)]
        lines.append("")
    return "\n".join(lines)


def to_json(fit: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(fit, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o)))
