"""Command-line interface for P-Accept: fetch-refs, blind, evaluate, calibrate, report."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import chain, islice
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from p_accept.blind import (
    RawPaper,
    _strip_preamble_keep_from_abstract,
    blind_paper,
    blind_pdf_file,
    compute_equalized_cohort_budget,
    create_sealed_pool,
    render_blind_page_montages,
)
from p_accept.calibration import (
    DEFAULT_FORWARD_YEAR_RECENCY_OFFSET,
    FEATURE_COLUMNS_V2,
    V41_FEATURE_COLUMNS,
    MonotoneBordaCalibrator,
    PriorAdjustedCalibrator,
    apply_stage2_strong_accept_gate,
    bayes_optimal_decision,
    check_calibration_support,
    classify_positioning,
    compute_vh_contribution_features,
    load_calibrator,
    predict_v41_fused_with_ci,
)
from p_accept.dossier import (
    TechnicalDossier,
    aggregate_stage_a_veto_and_champion,
    extract_dossier,
)
from p_accept.evaluators import (
    BaseOfflineEvaluator,
    CheckpointStore,
    EXIT_SUBAGENT_PENDING,
    SubagentTasksPending,
    create_evaluator,
    export_subagent_tasks,
    resolve_evaluator_spec,
    submit_subagent_results,
)
from p_accept.evaluators.cli_adapters import CODEX_REASONING_EFFORTS
from p_accept.fetchers import (
    extract_candidate_topic_query,
    fetch_arxiv_references,
    fetch_openalex_references,
    fetch_venue_references,
    iter_local_pdfs,
    load_local_pdf_dir,
    suggest_same_field_papers,
)
from p_accept.oral import (
    AWARD_QUOTA,
    ORAL_K,
    STAGE2_RECENCY_MULTIPLIER,
    classify_oral_standing,
    cohort_tier_summary,
    eligible as oral_eligible,
    format_basket_mix,
    oral_references,
    recency_adjusted_score,
    search_oral_peers,
)
from p_accept.venue_fit import (
    apply_fit_to_calibration,
    candidate_view,
    format_fit_markdown,
    load_venue_catalog,
    parse_factors,
    run_venue_fit,
    venue_scope_statement,
)
from p_accept.presets import (
    download_preset_peers,
    list_presets,
    min_pages_for_venue,
    normalize_venue_name,
    peer_source_priority,
    read_peer_provenance,
    resolve_preset,
    search_preset_peers,
)
from p_accept.ranking import (
    DIMENSIONS,
    DIMENSIONS_V2,
    V41_CORE_DIMENSIONS,
    V41_SAVE_DIM_PERMS,
    ComparativeRankResult,
    DirectPairwiseResult,
    aggregate_pairwise_results,
    aggregate_rank_results,
    compute_symmetric_borda,
    run_comparative_ranking,
    run_direct_pairwise_verification,
    select_stratified_pairwise_anchors,
    should_escalate_v41_stage_c,
)
from p_accept.protocol import (
    DEFAULT_TOKEN_MODE,
    LOW_TOKEN_MODE_PERMUTATIONS,
    MIN_MODE_K,
    MIN_PEER_PAGES,
    PoolAuditResult,
    STANDARD_MIN_K,
    STANDARD_MIN_PERMUTATIONS,
    TOKEN_MODES,
    audit_reference_pool,
    build_protocol_receipt,
    default_k_for_token_mode,
    default_permutations_for_token_mode,
    format_protocol_block_error,
    normalize_token_mode,
    validate_protocol_args,
)
from p_accept.report import format_report_markdown
from p_accept.resources import bundled_path
from p_accept.rubric import (
    V41_PROMPT_VERSION,
    reconcile_v41_fatal_flaw_severity,
)
from p_accept.sanity import (
    build_peer_entries_from_stage,
    classify_evaluator_model,
    compute_peer_alignment,
    enrich_peer_tiers_from_presets,
    evaluate_peer_sanity_check,
    validate_model_gate,
)

DEFAULT_VENUES_YAML = bundled_path("configs", "venues.yaml")
DEFAULT_WEIGHTS_V2_JSON = bundled_path("configs", "calibration_weights_v2_codex_gpt-6.2-sol.json")
DEFAULT_WEIGHTS_PW_JSON = bundled_path("configs", "calibration_weights_v25_pairwise_sol.json")
DEFAULT_WEIGHTS_V41_LW_JSON = bundled_path("configs", "calibration_weights_v41_lw.json")
DEFAULT_WEIGHTS_V41_PW_JSON = bundled_path("configs", "calibration_weights_v41_pw.json")
DEFAULT_WEIGHTS_JSON = DEFAULT_WEIGHTS_V41_LW_JSON


def _lookup_venue_entry(
    venue: str, year: int | None = None, venues_yaml: Path = DEFAULT_VENUES_YAML
) -> tuple[str | None, dict[str, Any], dict[str, Any]]:
    """Resolve canonical venue name, venue dict, and optional year override dict."""
    if not venues_yaml.exists():
        return None, {}, {}
    cfg = yaml.safe_load(venues_yaml.read_text(encoding="utf-8")) or {}
    venues = cfg.get("venues") or {}
    key_map = {k.lower(): k for k in venues}
    canon = key_map.get(normalize_venue_name(venue).lower())
    if not canon:
        return None, {}, {}
    vinfo = venues[canon] if isinstance(venues[canon], dict) else {}
    yinfo: dict[str, Any] = {}
    if year is not None and isinstance(vinfo.get("by_year"), dict):
        raw_y = vinfo["by_year"].get(year) or vinfo["by_year"].get(str(year))
        if isinstance(raw_y, dict):
            yinfo = raw_y
    return canon, vinfo, yinfo


def lookup_venue_params(
    venue: str, year: int | None = None, venues_yaml: Path = DEFAULT_VENUES_YAML, *, warn: bool = False
) -> tuple[float, float | None, float | None]:
    """Resolve (accept_rate pi_v, noise_ratio_v, n_reviewers) from configs/venues.yaml."""
    canon, vinfo, yinfo = _lookup_venue_entry(venue, year=year, venues_yaml=venues_yaml)
    if not canon:
        if warn:
            print(
                f"WARNING: {venue.strip()} has no entry in {venues_yaml.name}, so P(Accept) uses acceptance rate 0.25 "
                "without venue noise scaling. Pass --accept-rate to set the rate.",
                file=sys.stderr,
            )
        return 0.25, None, None
    pi_v = float(vinfo.get("default_accept_rate", 0.25))
    noise_v = float(vinfo["noise_ratio_v"]) if "noise_ratio_v" in vinfo else None
    n_rev = float(vinfo["n_reviewers"]) if "n_reviewers" in vinfo else None
    if "accept_rate" in yinfo:
        pi_v = float(yinfo["accept_rate"])
    if "noise_ratio_v" in yinfo:
        noise_v = float(yinfo["noise_ratio_v"])
    if "n_reviewers" in yinfo:
        n_rev = float(yinfo["n_reviewers"])
    return pi_v, noise_v, n_rev


def lookup_venue_page_limit(
    venue: str, year: int | None = None, venues_yaml: Path = DEFAULT_VENUES_YAML
) -> int | None:
    """Resolve main-body page limit for target venue/year from configs/venues.yaml."""
    canon, vinfo, yinfo = _lookup_venue_entry(venue, year=year, venues_yaml=venues_yaml)
    if not canon:
        return None
    raw = yinfo.get("main_body_page_limit", vinfo.get("main_body_page_limit"))
    return int(raw) if raw is not None else None


_VENUE_META_SIDECAR = "venue_meta.json"


def _pin_venue_page_limit(directory: Path, venue: str, year: int | None, limit: int) -> None:
    """Persist the resolved target venue/year main-body page limit tag in a ref directory."""
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / _VENUE_META_SIDECAR
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, ValueError):
            pass
    meta.update(
        {
            "venue": normalize_venue_name(venue),
            "year": int(year) if year is not None else None,
            "main_body_page_limit": int(limit),
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _read_pinned_venue_page_limit(
    directory: Path | None, *, venue: str | None = None, year: int | None = None
) -> int | None:
    """Read a pinned main-body page limit tag from refs_dir/venue_meta.json if it matches venue/year."""
    if directory is None:
        return None
    meta_path = directory / _VENUE_META_SIDECAR
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if venue and data.get("venue") and normalize_venue_name(str(data["venue"])).lower() != normalize_venue_name(venue).lower():
        return None
    if year is not None and data.get("year") is not None:
        try:
            if int(data["year"]) > int(year):
                return None
        except (TypeError, ValueError):
            return None
    raw = data.get("main_body_page_limit")
    return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else None


def lookup_venue_accept_rate(venue: str, year: int | None = None, venues_yaml: Path = DEFAULT_VENUES_YAML) -> float:
    """Resolve historical venue acceptance rate pi_v from configs/venues.yaml."""
    return lookup_venue_params(venue, year=year, venues_yaml=venues_yaml)[0]


def _first_line_title(text: str) -> str:
    return next((line.strip().lstrip("# ").strip() for line in text.splitlines() if line.strip()), "")


def _load_candidate(path: Path) -> RawPaper:
    if path.suffix.lower() == ".pdf":
        return blind_pdf_file(path, paper_id=f"CAND_{path.stem}", label="candidate")
    text = path.read_text(encoding="utf-8")
    title = _first_line_title(text) if path.suffix.lower() in {".txt", ".md"} else ""
    return RawPaper(
        paper_id=f"CAND_{path.stem}",
        title=title or path.stem,
        raw_text=text,
        source_path=str(path),
        label="candidate",
    )


def cmd_presets(args: argparse.Namespace) -> int:
    entries = list_presets()
    if args.venue:
        venue = normalize_venue_name(args.venue).casefold()
        entries = [entry for entry in entries if entry["venue"].casefold() == venue]
    if args.json:
        print(json.dumps(entries, ensure_ascii=False, indent=2))
    else:
        print(f"{'Venue':<10} {'Year':>4}  {'Domain':<28} {'Papers':>7} {'Direct PDFs':>11}")
        for entry in entries:
            print(
                f"{entry['venue']:<10} {entry['year']:>4}  {entry['domain']:<28} "
                f"{entry['count']:>7} {entry['direct_pdf_count']:>11}"
            )
    return 0


def cmd_search_peers(args: argparse.Namespace) -> int:
    path = Path(args.candidate)
    candidate = _load_candidate(path)
    title = candidate.title
    query_text = candidate.abstract or candidate.raw_text
    if path.suffix.lower() == ".pdf" and not candidate.abstract:
        abstract, _, _ = _strip_preamble_keep_from_abstract(candidate.raw_text, title=title)
        query_text = abstract or candidate.raw_text
    elif path.suffix.lower() in {".txt", ".md"}:
        title = _first_line_title(candidate.raw_text)
    if getattr(args, "oral_only", False):
        preset, matches, _ = search_oral_peers(
            candidate,
            args.venue,
            target_year=args.year,
            ref_year=args.ref_year,
            top_k=args.top,
            allow_spotlight_fallback=False,
            min_required=1,
        )
    else:
        preset, matches = search_preset_peers(
            query_text, args.venue, target_year=args.year, ref_year=args.ref_year,
            top_k=args.top, candidate_title=title,
        )
    paths = []
    if preset is not None and matches and args.download_dir is not None:
        result = download_preset_peers(preset, matches, k=args.k, cache_dir=args.download_dir)
        paths = result["pdf_paths"]
    page_limit = getattr(args, "main_page_limit", None) or lookup_venue_page_limit(args.venue, year=args.year)
    if page_limit is not None and args.download_dir is not None:
        _pin_venue_page_limit(args.download_dir, args.venue, args.year, page_limit)

    if args.json:
        print(json.dumps({
            "preset": preset, "main_body_page_limit": page_limit,
            "matches": matches, "pdf_paths": [str(pdf) for pdf in paths],
        }, ensure_ascii=False, indent=2))
    elif preset is None:
        print(f"No preset catalog found for {args.venue}.")
    elif not matches and getattr(args, "oral_only", False):
        print(f"No tagged oral or award peers found for {args.venue} {preset['year']}.")
    else:
        print(f"{preset['venue']} {preset['year']} accepted peers")
        print(f"{'Rank':>4} {'Similarity':>10}  {'Tier':<10}  Title / PDF or DOI")
        for rank, paper in enumerate(matches, start=1):
            link = paper.get("pdf_url") or paper.get("doi") or ""
            print(f"{rank:>4} {paper['similarity']:>10.4f}  {paper.get('tier', ''):<10}  {paper['title']}")
            if link:
                print(f"                             {link}")
        if args.download_dir is not None:
            print(f"Downloaded or reused {len(paths)} PDF(s)")
            for pdf in paths:
                print(pdf)
        if page_limit is not None:
            print(f"[Step 1] Venue main_body_page_limit={page_limit} ({args.venue}{f' {args.year}' if args.year else ''})")
    return 0


def cmd_fetch_refs(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    page_limit = getattr(args, "main_page_limit", None) or lookup_venue_page_limit(args.venue, year=args.year)
    if page_limit is not None:
        _pin_venue_page_limit(out_dir, args.venue, args.year, page_limit)
        print(f"[Step 1] Pinned venue tag: main_body_page_limit={page_limit}")
    if args.source == "auto":
        saved = fetch_venue_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Auto-fetched {len(saved)} verified {args.venue} {args.year} PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "openalex":
        saved = fetch_openalex_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Downloaded {len(saved)} OpenAlex PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "arxiv":
        saved = fetch_arxiv_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Downloaded {len(saved)} arXiv PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "local":
        src = Path(args.local_dir)
        pdfs = sorted(src.glob("*.pdf"))[: args.count]
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in pdfs:
            dest = out_dir / p.name
            if not dest.exists():
                dest.symlink_to(p.resolve())
        print(f"Linked {len(pdfs)} local PDFs into {out_dir}")
        return 0
    print(f"Unsupported source: {args.source}", file=sys.stderr)
    return 1


def cmd_blind(args: argparse.Namespace) -> int:
    cand = _load_candidate(Path(args.candidate))
    refs = load_local_pdf_dir(Path(args.refs_dir), venue=args.venue or "", limit=args.k)
    if not refs:
        print(f"No PDF reference papers found in {args.refs_dir}", file=sys.stderr)
        return 1

    pool = create_sealed_pool(
        cand,
        refs,
        max_body_chars=args.max_chars,
        include_title=False,
        strict=True,
        preserve_technical_appendix=True,
    )
    arena, manifest = pool.save(args.out_dir, args.sealed_dir)
    print(f"Blinded & shuffled {len(pool.papers)} papers (ALL passed automated leakage audit).")
    print(f"  Blind arena (safe for offline evaluator): {arena}")
    print(f"  Sealed key map (DO NOT pass to evaluator): {manifest}")
    return 0


def _run_single_model_stages(
    model_spec: str,
    cand: RawPaper,
    cand_blind_text: str,
    cand_imgs: list[str] | None,
    refs: list[RawPaper],
    ref_blind_texts: list[str],
    ref_imgs_list: list[list[str] | None],
    *,
    prompt_ver: str,
    permutations: int,
    seed: int,
    workers: int,
    ckpt: CheckpointStore | None,
    independent_dims: bool = True,
    evaluator: BaseOfflineEvaluator | None = None,
    visibility_by_pid: dict[str, dict[str, Any]] | None = None,
    active_dims: tuple[str, ...] | None = None,
    dim_perm_limits: dict[str, int] | None = None,
) -> tuple[TechnicalDossier, list[TechnicalDossier], Any]:
    """Run parallel Stage A dossiers and Stage B blind multi-permutation ranking for one evaluator."""
    ev = evaluator if evaluator is not None else create_evaluator(model_spec)
    ev_vision = bool(getattr(ev, "supports_vision", True))
    all_jobs: list[tuple[str, str, list[str] | None]] = [
        (cand.paper_id, cand_blind_text, cand_imgs if ev_vision else None)
    ]
    for r, r_txt, r_imgs in zip(refs, ref_blind_texts, ref_imgs_list):
        all_jobs.append((r.paper_id, r_txt, r_imgs if ev_vision else None))

    def _run_stage_a_job(job: tuple[str, str, list[str] | None]) -> TechnicalDossier:
        pid, txt, imgs = job
        return extract_dossier(
            pid,
            txt,
            ev,
            checkpoint=ckpt,
            prompt_version=prompt_ver,
            image_paths=imgs,
            visibility_override=(visibility_by_pid or {}).get(pid),
        )

    dossiers_by_id: dict[str, TechnicalDossier] = {}
    if workers <= 1 or len(all_jobs) <= 1:
        for job in all_jobs:
            dossiers_by_id[job[0]] = _run_stage_a_job(job)
    else:
        fanout_jobs = all_jobs
        # Warm up Stage A shared system-prompt KV prefix on the candidate before parallel peers.
        if getattr(ev, "supports_kv_cache", True):
            dossiers_by_id[all_jobs[0][0]] = _run_stage_a_job(all_jobs[0])
            fanout_jobs = all_jobs[1:]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_stage_a_job, job): job[0] for job in fanout_jobs}
            for fut in as_completed(futs):
                pid = futs[fut]
                dossiers_by_id[pid] = fut.result()

    cand_dossier = dossiers_by_id[cand.paper_id]
    ref_dossiers = [dossiers_by_id[r.paper_id] for r in refs]
    if getattr(ev, "is_host_subagent", False) and ev.pending_tasks:
        pending = ev.consume_pending_tasks()
        stages = {str(t.get("stage") or "stage_a") for t in pending}
        pending_stage = next(iter(stages)) if len(stages) == 1 else "stage_a"
        raise SubagentTasksPending(pending_stage, pending)
    rank_res = run_comparative_ranking(
        cand_dossier,
        ref_dossiers,
        ev,
        n_permutations=permutations,
        seed=seed,
        checkpoint=ckpt,
        prompt_version=prompt_ver,
        workers=workers,
        independent_dims=independent_dims,
        active_dims=active_dims,
        dim_perm_limits=dim_perm_limits,
    )
    return cand_dossier, ref_dossiers, rank_res


def _evaluate_cohort_sanity(
    *,
    references: list[Any],
    peer_audits: list[Any] | None,
    ensemble_rank: Any,
    per_model_results: list[tuple[str, Any, Any]],
    models_to_run: list[str],
    strict_gate: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute pooled and per-model peer alignment and exact-permutation sanity check."""
    pooled_entries = build_peer_entries_from_stage(references, peer_audits, ensemble_rank)
    pooled_align = compute_peer_alignment(pooled_entries)
    pooled_sanity = evaluate_peer_sanity_check(
        pooled_align,
        model_specs=models_to_run,
        strict_gate=strict_gate,
    )

    per_model_checks: list[dict[str, Any]] = []
    if len(per_model_results) > 1:
        for m_spec, _, r_res in per_model_results:
            m_entries = build_peer_entries_from_stage(references, peer_audits, r_res)
            m_align = compute_peer_alignment(m_entries)
            m_sanity = evaluate_peer_sanity_check(
                m_align,
                model_specs=[m_spec],
                strict_gate=strict_gate,
            )
            per_model_checks.append(
                {
                    "model": m_spec,
                    "status": m_sanity["status"],
                    "verdict": m_sanity.get("verdict"),
                    "passed": m_sanity["passed"],
                    "verified": m_sanity["verified"],
                    "blocked": m_sanity["blocked"],
                    "summary": m_sanity["summary"],
                    "summary_zh": m_sanity["summary_zh"],
                    "alignment": m_align,
                }
            )
        pooled_sanity["per_model"] = per_model_checks
        failing = [m for m in per_model_checks if m["status"] == "fail"]
        warning = [m for m in per_model_checks if m["status"] == "warn"]
        if failing and pooled_sanity["status"] != "fail":
            worst = failing[0]
            pooled_sanity.update(
                {
                    "status": "fail",
                    "passed": False,
                    "verified": False,
                    "blocked": bool(strict_gate),
                    "summary": f"Ensemble member '{worst['model']}' failed sanity check: {worst['summary']}",
                    "summary_zh": f"集成成员 '{worst['model']}' 未通过分辨力门禁：{worst['summary_zh']}",
                }
            )
        elif warning and pooled_sanity["status"] == "pass":
            worst = warning[0]
            pooled_sanity.update(
                {
                    "status": "warn",
                    "verified": False,
                    "summary": f"Ensemble member '{worst['model']}' had borderline alignment: {worst['summary']}",
                    "summary_zh": f"集成成员 '{worst['model']}' 的 Peer 对齐度偏低：{worst['summary_zh']}",
                }
            )
    return pooled_align, pooled_sanity


class _SanityGateBlocked(Exception):
    """Internal control-flow signal raised right after Stage B when runtime sanity check fails."""

    def __init__(self, sanity: dict[str, Any]) -> None:
        self.sanity = sanity
        super().__init__(sanity.get("summary") or "Sanity check failed")


def _run_blind_cohort_pipeline(
    *,
    cand: RawPaper,
    cand_path: Path,
    refs: list[RawPaper],
    venue: str,
    models_to_run: list[str],
    primary_model: str,
    use_v2: bool,
    prompt_ver: str,
    max_chars: int,
    use_vision: bool,
    use_indep: bool,
    use_pairwise: bool,
    use_bidir: bool,
    permutations: int,
    seed: int,
    workers: int,
    ckpt: CheckpointStore | None,
    stage_prefix: str = "",
    strict_pairwise: bool = True,
    post_stage_b_sanity: dict[str, Any] | None = None,
    codex_reasoning_effort: str | None = None,
    token_mode: str = DEFAULT_TOKEN_MODE,
) -> tuple[TechnicalDossier, Any, list[tuple[str, TechnicalDossier, Any]], DirectPairwiseResult | None]:
    """Run blind Stage A + Stage B + Stage C over (candidate + K reference peers)."""
    import secrets as _secrets

    all_raw_items: list[tuple[bool, RawPaper, Path | None]] = [(True, cand, cand_path)]
    for r in refs:
        all_raw_items.append((False, r, Path(r.source_path) if r.source_path else None))
    _rng_blind = _secrets.SystemRandom()
    _rng_blind.shuffle(all_raw_items)

    evaluators_by_spec: dict[str, BaseOfflineEvaluator] = {}
    for m_spec in models_to_run:
        if m_spec in evaluators_by_spec:
            continue
        if codex_reasoning_effort and m_spec.lower().startswith(("codex:", "codex-cli:")):
            evaluators_by_spec[m_spec] = create_evaluator(m_spec, reasoning_effort=codex_reasoning_effort)
        else:
            evaluators_by_spec[m_spec] = create_evaluator(m_spec)

    want_vision = use_vision and cand_path.suffix.lower() == ".pdf"
    eff_vision = want_vision and any(
        getattr(ev, "supports_vision", True) for ev in evaluators_by_spec.values()
    )
    if want_vision and not eff_vision:
        print(
            f"{stage_prefix}[0.5/4] Vision disabled automatically: selected evaluator(s) do not support image inputs."
        )
    is_v41 = prompt_ver == V41_PROMPT_VERSION
    norm_token_mode = normalize_token_mode(token_mode)
    is_low_token_mode = norm_token_mode in ("save", "min")
    dim_perm_limits = dict(V41_SAVE_DIM_PERMS) if (is_v41 and use_indep and is_low_token_mode and permutations > 1) else None
    use_diag_triangle = bool(is_v41 and norm_token_mode == "standard")
    c1_c2_cand_only = bool(is_v41 and is_low_token_mode)
    eff_max_chars, eff_max_montages = compute_equalized_cohort_budget(
        refs, max_body_chars=max_chars, max_montages=3, preserve_technical_appendix=is_v41
    )
    if eff_max_chars < max_chars or eff_max_montages < 3:
        print(
            f"{stage_prefix}[0.5/4] Equalized cohort budget to {eff_max_chars:,} chars & {eff_max_montages} montage(s) "
            f"to match {venue} reference page format."
        )

    blind_by_pid: dict[str, str] = {}
    slot_by_pid: dict[str, int] = {}
    visibility_by_pid: dict[str, dict[str, Any]] = {}
    for slot_idx, (_, raw_p, _) in enumerate(all_raw_items, start=1):
        bp = blind_paper(
            raw_p,
            f"Paper_{slot_idx:02d}",
            max_body_chars=eff_max_chars,
            include_title=False,
            strict=True,
            preserve_technical_appendix=is_v41,
        )
        blind_by_pid[raw_p.paper_id] = bp.blind_text
        slot_by_pid[raw_p.paper_id] = slot_idx
        visibility_by_pid[raw_p.paper_id] = bp.visibility

    cand_blind_text = blind_by_pid[cand.paper_id]
    ref_blind_texts = [blind_by_pid[r.paper_id] for r in refs]
    ref_blind_map = {r.paper_id: blind_by_pid[r.paper_id] for r in refs}

    print(
        f"{stage_prefix}[1/4] Extracting blind Stage A technical dossiers ({1 + len(refs)} papers, "
        f"pipeline={'v2.5' if use_pairwise else ('v2' if use_v2 else 'v1')}, vision={eff_vision}, workers={workers})..."
    )
    with tempfile.TemporaryDirectory(prefix="p_accept_montages_") as mdir:
        imgs_by_pid: dict[str, list[str] | None] = {}
        for _, raw_p, src_p in all_raw_items:
            slot_idx = slot_by_pid[raw_p.paper_id]
            if eff_vision and src_p is not None and src_p.suffix.lower() == ".pdf" and src_p.exists():
                m_paths = render_blind_page_montages(
                    src_p, Path(mdir) / f"doc_{slot_idx:02d}", max_montages=eff_max_montages
                )
                imgs_by_pid[raw_p.paper_id] = [str(mp) for mp in m_paths]
            else:
                imgs_by_pid[raw_p.paper_id] = None

        cand_imgs = imgs_by_pid[cand.paper_id]
        ref_imgs_list = [imgs_by_pid[r.paper_id] for r in refs]

        dim_mode = (
            ("KV-cached 6-dim aspect forks (1-perm clarity/veto)" if dim_perm_limits else "KV-cached 6-dim aspect forks")
            if use_indep
            else "joint 6-dim"
        )
        print(
            f"{stage_prefix}[2/4] Running Stage B blind multi-permutation ranking "
            f"(K={len(refs)}, M={permutations}, {dim_mode}, workers={workers})..."
        )
        per_model_results: list[tuple[str, TechnicalDossier, Any]] = []
        primary_ref_dossiers: list[TechnicalDossier] = []
        for m_spec in models_to_run:
            c_dos, r_dossiers, r_res = _run_single_model_stages(
                m_spec,
                cand,
                cand_blind_text,
                cand_imgs,
                refs,
                ref_blind_texts,
                ref_imgs_list,
                prompt_ver=prompt_ver,
                permutations=permutations,
                seed=seed,
                workers=workers,
                ckpt=ckpt,
                independent_dims=use_indep,
                evaluator=evaluators_by_spec[m_spec],
                visibility_by_pid=visibility_by_pid,
                dim_perm_limits=dim_perm_limits,
            )
            per_model_results.append((m_spec, c_dos, r_res))
            if not primary_ref_dossiers:
                primary_ref_dossiers = r_dossiers

    primary_dossier = per_model_results[0][1]
    ensemble_rank = aggregate_rank_results([r for _, _, r in per_model_results])

    if post_stage_b_sanity is not None:
        _, pre_c_sanity = _evaluate_cohort_sanity(
            references=refs,
            peer_audits=post_stage_b_sanity.get("peer_audits"),
            ensemble_rank=ensemble_rank,
            per_model_results=per_model_results,
            models_to_run=models_to_run,
            strict_gate=bool(post_stage_b_sanity.get("strict_gate", True)),
        )
        post_stage_b_sanity["result"] = pre_c_sanity
        if (
            pre_c_sanity["status"] == "fail"
            and pre_c_sanity["blocked"]
            and not post_stage_b_sanity.get("weak_override")
        ):
            raise _SanityGateBlocked(pre_c_sanity)

    pairwise_res: DirectPairwiseResult | None = None
    if use_pairwise:
        canon_ref_ids = sorted([r.paper_id for r in refs if r.paper_id in ref_blind_map])
        pw_seed = int(
            hashlib.sha256(
                f"pw_anchor:{seed}:{cand.paper_id}:{','.join(canon_ref_ids)}".encode("utf-8")
            ).hexdigest()[:16],
            16,
        )
        stratum_sizes: list[int] | None = None
        if is_v41:
            ordered_ref_ids = [
                rk for rk in (getattr(ensemble_rank, "ref_ordered_keys", None) or []) if rk in ref_blind_map
            ]
            if len(ordered_ref_ids) < len(canon_ref_ids):
                seen_ids = set(ordered_ref_ids)
                ordered_ref_ids.extend(rk for rk in canon_ref_ids if rk not in seen_ids)
            anchors, stratum_sizes = select_stratified_pairwise_anchors(
                ordered_ref_ids,
                ref_blind_map,
                n_anchors=3,
                seed=pw_seed,
            )
            anchor_label = "stratified anchors" if stratum_sizes else "accepted anchors"
        else:
            anchors, stratum_sizes = select_stratified_pairwise_anchors(
                canon_ref_ids,
                ref_blind_map,
                n_anchors=3,
                seed=pw_seed,
            )
            anchor_label = "stratified anchors"

        locked_meta_map: dict[str, str] | None = {primary_dossier.paper_key: primary_dossier.locked_routing_header()}
        for rd in primary_ref_dossiers:
            locked_meta_map[rd.paper_key] = rd.locked_routing_header()
        v41_brief_map: dict[str, str] | None = None
        v41_claims_context_map: dict[str, str] | None = None
        cohort_vis: list[dict[str, Any]] = []
        if is_v41:
            v41_brief_map = {primary_dossier.paper_key: primary_dossier.render_v41_stage_c_brief()}
            v41_claims_context_map = {primary_dossier.paper_key: primary_dossier.render_v41_claims_context()}
            for rd in primary_ref_dossiers:
                v41_brief_map[rd.paper_key] = rd.render_v41_stage_c_brief()
                v41_claims_context_map[rd.paper_key] = rd.render_v41_claims_context()
            cohort_vis = [visibility_by_pid.get(cand.paper_id, {})] + [
                visibility_by_pid.get(r.paper_id, {}) for r in refs
            ]

        duel_mode = "bidirectional A/B+B/A" if use_bidir else "single-order"
        if is_v41:
            c1_c2_scope = "cand-only" if c1_c2_cand_only else "all-4"
            tri_tag = " + triangle" if use_diag_triangle else ""
            stage_c_desc = f"isolated V/H verification (C1->C2[{c1_c2_scope}] -> C3 Judge{tri_tag}"
        else:
            stage_c_desc = "parallel direct pairwise verification"
        print(
            f"{stage_prefix}[3/4] Running Stage C {stage_c_desc}, "
            f"{len(anchors)} {anchor_label}, {duel_mode}, models={len(models_to_run)}, workers={workers})..."
        )
        pw_prompt_ver = V41_PROMPT_VERSION if is_v41 else prompt_ver
        pw_results: list[DirectPairwiseResult] = []
        for m_spec in models_to_run:
            r_pw = run_direct_pairwise_verification(
                cand.paper_id,
                cand_blind_text,
                anchors,
                evaluators_by_spec[m_spec],
                seed=seed,
                checkpoint=ckpt,
                prompt_version=pw_prompt_ver,
                bidirectional=use_bidir,
                workers=workers,
                strict=strict_pairwise,
                k_refs=len(refs),
                binary_only=True,
                locked_meta_map=locked_meta_map,
                v41_brief_map=v41_brief_map,
                v41_claims_context_map=v41_claims_context_map,
                isolated_v41_arbitration=is_v41,
                v41_c1_c2_candidate_only=c1_c2_cand_only,
                diagnostic_triangle=use_diag_triangle,
                stratum_sizes=stratum_sizes,
            )
            pw_results.append(r_pw)
        pairwise_res = aggregate_pairwise_results(pw_results)
        if is_v41:
            _, post_esc_reasons = should_escalate_v41_stage_c(
                ensemble_rank, pairwise_res, visibilities=cohort_vis
            )
            mode_reason = "v41_c1_c2_candidate_only" if c1_c2_cand_only else "v41_full_3step_arbitration"
            esc_reasons = [mode_reason, *post_esc_reasons]
            pairwise_res.escalated = True
            pairwise_res.escalation_reasons = list(esc_reasons)
            for r_pw in pw_results:
                r_pw.escalated = True
                r_pw.escalation_reasons = list(esc_reasons)
    else:
        print(f"{stage_prefix}[3/4] Skipping Stage C direct pairwise verification (--no-pairwise).")

    return primary_dossier, ensemble_rank, per_model_results, pairwise_res


def _resolve_permutations(args: Any, token_mode: str | None = None) -> int:
    """Resolve effective blind permutation count M from CLI args and token_mode."""
    mode = normalize_token_mode(
        getattr(args, "token_mode", DEFAULT_TOKEN_MODE) if token_mode is None else token_mode
    )
    raw_m = getattr(args, "permutations", None)
    return int(raw_m) if raw_m is not None else default_permutations_for_token_mode(mode)


def _run_stage2_oral_cohort(
    *,
    args: argparse.Namespace,
    cand: RawPaper,
    cand_path: Path,
    stage1_refs: list[RawPaper],
    refs_dir: Path,
    prior_yr: int,
    cal_pred: dict[str, Any],
    models_to_run: list[str],
    use_v2: bool,
    prompt_ver: str,
    max_chars: int,
    use_vision: bool,
    use_indep: bool,
    use_pairwise: bool,
    use_bidir: bool,
    workers: int,
    ckpt: CheckpointStore | None,
    recency_offset: float = 0.0,
) -> dict[str, Any]:
    """Run parallel Stage-2 top-tier cohort standing when Stage 1 reaches Accept or Strong Accept.

    Reuses the exact Stage-1 blind cohort methodology against K disjoint Oral / Award (or Spotlight
    fallback) peers. Does NOT recalibrate or modify Stage 1's P(Accept) or Positioning Verdict.
    """
    pos = cal_pred.get("positioning") or {}
    if not oral_eligible(pos):
        return {"status": "below_threshold"}
    if getattr(args, "no_oral", False):
        return {"status": "disabled"}

    raw_oral_k = getattr(args, "oral_k", None)
    token_mode = normalize_token_mode(getattr(args, "token_mode", DEFAULT_TOKEN_MODE))
    default_oral_k = default_k_for_token_mode(token_mode, standard_k=ORAL_K)
    eff_permutations = _resolve_permutations(args, token_mode)
    oral_k = max(3, int(raw_oral_k) if (raw_oral_k is not None and int(raw_oral_k) > 0) else default_oral_k)
    award_quota = max(0, int(getattr(args, "oral_awards", AWARD_QUOTA) if getattr(args, "oral_awards", None) is not None else AWARD_QUOTA))
    explicit = getattr(args, "oral_refs_dir", None)
    oral_dir = Path(explicit) if explicit else refs_dir / "oral"
    fetch = not (explicit or getattr(args, "refs_dir", None))

    p_pct = float(cal_pred.get("p_accept", 0.0)) * 100.0
    tier_label = str(pos.get("label") or "Accept")
    print(
        f"\n[Stage 2] Your paper has a strong chance of acceptance ({tier_label}, P(Accept) = {p_pct:.1f}%).\n"
        f"          Taking a little extra time to assess its standing among accepted papers by benchmarking\n"
        f"          it in parallel against {oral_k} disjoint top-tier {args.venue} {prior_yr} peers "
        f"(targeting up to {award_quota} Best/Award + {max(0, oral_k - award_quota)} Oral/Spotlight)..."
    )
    try:
        pool, cohort_tier = oral_references(
            cand,
            stage1_refs,
            args.venue,
            prior_yr,
            directory=oral_dir,
            fetch=fetch,
            k=oral_k,
            award_quota=award_quota,
            allow_spotlight_fallback=True,
        )
        if len(pool.valid_refs) < oral_k or pool.low_relevance:
            print(
                f"[Stage 2] Only {len(pool.valid_refs)}/{oral_k} relevant disjoint top-tier peers available "
                f"for {args.venue} {prior_yr}; keeping Stage 1 report without Stage 2 standing.",
                file=sys.stderr,
            )
            return {
                "status": "unavailable",
                "n_valid": len(pool.valid_refs),
                "required_k": oral_k,
                "issues": pool.issues,
            }

        oral_refs = pool.valid_refs[:oral_k]
        oral_audits = pool.peer_audits[:oral_k]
        tier_counts: dict[str, int] = {}
        for r in oral_refs:
            t = str(r.label or "oral").lower()
            tier_counts[t] = tier_counts.get(t, 0) + 1
        cohort_tier, label_en, label_zh = cohort_tier_summary([r.label for r in oral_refs])
        mix_en = format_basket_mix(tier_counts, zh=False)
        mix_zh = format_basket_mix(tier_counts, zh=True)
        _, oral_rank, oral_per_model, oral_pw = _run_blind_cohort_pipeline(
            cand=cand,
            cand_path=cand_path,
            refs=oral_refs,
            venue=f"{args.venue} {label_en}",
            models_to_run=models_to_run,
            primary_model=models_to_run[0],
            use_v2=use_v2,
            prompt_ver=prompt_ver,
            max_chars=max_chars,
            use_vision=use_vision,
            use_indep=use_indep,
            use_pairwise=use_pairwise,
            use_bidir=use_bidir,
            permutations=eff_permutations,
            seed=int(args.seed) + 1000,
            workers=workers,
            ckpt=ckpt,
            stage_prefix="[Stage 2] ",
            post_stage_b_sanity=None,
            strict_pairwise=True,
            codex_reasoning_effort=getattr(args, "codex_reasoning_effort", None),
            token_mode=token_mode,
        )
    except SubagentTasksPending:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"[Stage 2] Top-tier cohort assessment failed ({type(exc).__name__}: {exc}). "
            "Keeping Stage 1 report unchanged.",
            file=sys.stderr,
        )
        return {"status": "failed", "error_type": type(exc).__name__}

    overall_pct = float(oral_rank.dim_percentiles.get("overall", 0.5))
    accepted_score = recency_adjusted_score(overall_pct, recency_offset)
    overall_rank = float(oral_rank.dim_mean_ranks.get("overall", (len(oral_refs) + 2) / 2))
    standing = classify_oral_standing(accepted_score, cohort_tier)
    ref_ranks = getattr(oral_rank, "ref_mean_ranks_overall", None) or {}
    award_ids = [r.paper_id for r in oral_refs if str(r.label or "").lower() == "award"]
    awards_beaten = sum(1 for pid in award_ids if pid in ref_ranks and overall_rank < float(ref_ranks[pid]))
    awards_tied = sum(1 for pid in award_ids if pid in ref_ranks and abs(overall_rank - float(ref_ranks[pid])) < 1e-6)
    award_standing = {
        "n_awards": len(award_ids),
        "beaten": awards_beaten,
        "tied": awards_tied,
    }
    aw_note = f" · outranked {awards_beaten}/{len(award_ids)} Best/Award" if award_ids else ""
    stage2_offset = recency_offset * STAGE2_RECENCY_MULTIPLIER  # the offset recency_adjusted_score applied
    rec_note = (
        f" · raw {overall_pct * 100:.0f}%, prior-yr adj {stage2_offset:+.2f}"
        if abs(stage2_offset) > 1e-6
        else ""
    )
    print(
        f"[Stage 2] Complete: #{overall_rank:.1f}/{len(oral_refs) + 1} "
        f"(Accepted Score {accepted_score * 100:.0f}% among {mix_en}{aw_note}{rec_note})."
    )
    s2_refs_payload = [
        {
            **p.to_dict(),
            "tier": None if r.metadata.get("tier_unverified") else r.label,
            **({"award_name": r.metadata["award_name"]} if r.metadata.get("award_name") else {}),
            **({"blind_mean_rank": float(ref_ranks[r.paper_id])} if r.paper_id in ref_ranks else {}),
        }
        for p, r in zip(oral_audits, oral_refs)
    ]
    s2_alignment, s2_sanity = _evaluate_cohort_sanity(
        references=s2_refs_payload,
        peer_audits=None,
        ensemble_rank=oral_rank,
        per_model_results=oral_per_model,
        models_to_run=models_to_run,
        strict_gate=False,
    )
    if s2_alignment.get("available"):
        print(f"[Stage 2 Sanity Check] {s2_sanity['summary']}")
    return {
        "status": "scored",
        "methodology": "stage1_cohort_reuse",
        "cohort_tier": cohort_tier,
        "cohort_label": label_en,
        "cohort_label_zh": label_zh,
        "tier_counts": tier_counts,
        "basket_mix": mix_en,
        "basket_mix_zh": mix_zh,
        "award_standing": award_standing,
        "k_refs": len(oral_refs),
        "ref_year": prior_yr,
        "source": "preset" if fetch else "local_manifest",
        "mean_topic_similarity": pool.mean_topic_similarity,
        "overall_percentile": round(overall_pct, 4),
        "accepted_score": round(accepted_score, 4),
        "recency_logit_offset": round(float(stage2_offset), 4),
        "overall_mean_rank": round(overall_rank, 3),
        "standing": standing,
        "ranking": oral_rank.to_dict(),
        **({"ensemble_rankings": [r.to_dict() for _, _, r in oral_per_model]} if len(oral_per_model) > 1 else {}),
        "pairwise": oral_pw.to_dict() if oral_pw is not None else None,
        "peer_alignment": s2_alignment,
        "sanity_check": s2_sanity,
        "references": [
            {
                **p.to_dict(),
                "tier": r.label,
                **({"award_name": r.metadata["award_name"]} if r.metadata.get("award_name") else {}),
                **({"blind_mean_rank": float(ref_ranks[r.paper_id])} if r.paper_id in ref_ranks else {}),
            }
            for p, r in zip(oral_audits, oral_refs)
        ],
    }


def _load_stage1_pool(
    candidate: RawPaper,
    refs_dir: Path,
    *,
    venue: str,
    k: int,
    ref_selection: str,
    seed: int,
    auto_fetched: bool,
) -> PoolAuditResult:
    """Use spare papers for selection only, then audit the exact Stage 1 cohort."""
    provenance = read_peer_provenance(refs_dir)
    min_pages = min_pages_for_venue(venue) if auto_fetched else MIN_PEER_PAGES
    query = f"{candidate.title}\n{candidate.abstract or candidate.raw_text[:2500]}".strip()

    def audit(peers: list[RawPaper]) -> PoolAuditResult:
        return audit_reference_pool(
            candidate, peers, required_k=k, ref_selection=ref_selection,
            min_pages=min_pages, peer_provenance=provenance,
        )

    # Start with the usual five spares. Parse more only if rejections exhaust them.
    batch_size = k + 5
    candidates = iter_local_pdfs(
        refs_dir, venue=venue, initial_limit=batch_size, strategy=ref_selection, seed=seed,
        candidate_text=query if ref_selection == "topic_matched" else "",
        prefer_verified=auto_fetched, provenance=provenance,
    )
    shortlist = list(islice(candidates, batch_size))
    pool = audit(shortlist)
    if len(shortlist) <= k:
        return pool
    while len(pool.valid_refs) < k:
        more = list(islice(candidates, len(shortlist)))
        if not more:
            return pool
        shortlist.extend(more)
        pool = audit(shortlist)

    eligible = list(zip(pool.valid_refs, pool.peer_audits))
    if ref_selection == "topic_matched":
        eligible.sort(key=lambda pair: (
            peer_source_priority(pair[1].provenance) if auto_fetched else 0,
            -pair[1].topic_similarity,
            pair[1].sha256_short,
        ))
        if auto_fetched and k >= 5 and len(eligible) > k:
            _feat_set = {"award", "oral", "spotlight"}
            def _is_feat(pair_item: tuple[RawPaper, Any]) -> bool:
                sp = pair_item[0].source_path
                tier = str((provenance.get(Path(sp).name, {}) if sp else {}).get("tier") or "").lower()
                return tier in _feat_set
            head = eligible[:k]
            tail = eligible[k:]
            min_feat = max(1, min(2, int(round(0.20 * k))))
            cur_feat = sum(1 for item in head if _is_feat(item))
            if cur_feat < min_feat:
                spare_feat = [item for item in tail if _is_feat(item)]
                needed = min(min_feat - cur_feat, len(spare_feat))
                if needed > 0:
                    head_set = set(range(len(head)))
                    replace_pos = [idx for idx in range(len(head) - 1, -1, -1) if not _is_feat(head[idx])][:needed]
                    promoted = spare_feat[:needed]
                    promoted_ids = {id(it) for it in promoted}
                    new_head = [it for idx, it in enumerate(head) if idx in head_set and idx not in set(replace_pos)] + promoted
                    remaining_tail = [it for idx, it in enumerate(head) if idx in set(replace_pos)] + [it for it in tail if id(it) not in promoted_ids]
                    eligible = new_head + remaining_tail

    # TF-IDF depends on the corpus. Refit on K, replacing any newly detected
    # near-identical copy of the candidate with the next eligible peer.
    ranked = chain((paper for paper, _ in eligible), candidates)
    pool = audit(list(islice(ranked, k)))
    while len(pool.valid_refs) < k:
        replacements = list(islice(ranked, k - len(pool.valid_refs)))
        if not replacements:
            break
        pool = audit(pool.valid_refs + replacements)
    return pool


def _perm_std_borda(rank_res: Any) -> float:
    vals = getattr(rank_res, "per_perm_borda_means", None) or []
    if len(vals) > 1:
        return float(np.std(vals, ddof=1))
    return float(getattr(rank_res, "perm_std_overall", 0.0))


def _score_stage_d(
    cal: PriorAdjustedCalibrator | MonotoneBordaCalibrator,
    *,
    primary_rank: Any,
    per_model_results: list[tuple[str, TechnicalDossier, Any]],
    pairwise_res: DirectPairwiseResult | None,
    pi_v: float,
    noise_v: float | None,
    n_rev: float | None,
    n_refs: int,
    args: argparse.Namespace,
    prompt_ver: str = V41_PROMPT_VERSION,
    ref_year: int | None = None,
) -> tuple[dict[str, Any], float]:
    """Run Stage D probability calibration (weighted PriorAdjusted default or explicit Borda)."""
    if len(per_model_results) == 1:
        borda_mean = float(primary_rank.borda_mean)
        perm_std = float(primary_rank.perm_std_overall)
        borda_perm_std = _perm_std_borda(primary_rank)
    else:
        borda_mean = float(np.mean([r.borda_mean for _, _, r in per_model_results]))
        perm_std = float(np.mean([r.perm_std_overall for _, _, r in per_model_results]))
        borda_perm_std = float(np.mean([_perm_std_borda(r) for _, _, r in per_model_results]))

    if isinstance(cal, MonotoneBordaCalibrator):
        print("[4/4] Applying Firth-Jeffreys monotone calibration on symmetric Borda sufficient statistics...")
        raw_proto_off = getattr(args, "protocol_offset", None)
        proto_offset = float(raw_proto_off) if raw_proto_off is not None else None
        cal_pred = cal.predict_with_ci(
            borda_mean,
            target_prior=pi_v,
            perm_std=borda_perm_std,
            n_permutations=_resolve_permutations(args),
            protocol_offset=proto_offset,
        )
        return cal_pred, 0.0

    print("[4/4] Applying OpenReview-calibrated Bayesian prior-odds & venue-noise model...")

    def _extract_feat(rk: Any) -> dict[str, float]:
        if "r_veto_resistance" in cal.feature_names:
            return rk.feature_dict_v2()
        if prompt_ver == V41_PROMPT_VERSION or "u_vh_harm" in cal.feature_names:
            return compute_vh_contribution_features(rk.feature_dict_v2())
        return rk.feature_dict()

    if len(per_model_results) == 1:
        feat_dict = _extract_feat(primary_rank)
    else:
        fdicts = [_extract_feat(r) for _, _, r in per_model_results]
        feat_dict = {k: float(np.mean([fd[k] for fd in fdicts])) for k in fdicts[0]}

    raw_rec_off = getattr(args, "recency_offset", None)
    eff_ref_year = ref_year if ref_year is not None else getattr(args, "ref_year", None)
    if raw_rec_off is not None:
        recency_offset = float(raw_rec_off)
    elif args.year is not None and eff_ref_year is not None and int(eff_ref_year) >= int(args.year):
        recency_offset = 0.0
    else:
        recency_offset = DEFAULT_FORWARD_YEAR_RECENCY_OFFSET

    if getattr(args, "pairwise_weights", None):
        pw_weights_path = Path(args.pairwise_weights)
    else:
        pw_weights_path = DEFAULT_WEIGHTS_V41_PW_JSON
    if pairwise_res is not None and pw_weights_path.exists():
        cal_pw = PriorAdjustedCalibrator.load(pw_weights_path)
        cal_pred = predict_v41_fused_with_ci(
            cal,
            cal_pw,
            feat_dict,
            {"pw_win_rate": pairwise_res.pw_win_rate, "pw_margin_mean": pairwise_res.pw_margin_mean},
            venue_accept_rate=pi_v,
            alpha_pw=float(getattr(args, "pairwise_alpha", 0.35)),
            venue_noise_ratio=noise_v,
            venue_n_reviewers=n_rev,
            recency_logit_offset=recency_offset,
            k_refs=n_refs,
            perm_std_overall=perm_std,
            swap_consistency_rate=pairwise_res.swap_consistency_rate,
            cycle_diagnostics=getattr(primary_rank, "cycle_diagnostics", None),
            escalated=bool(getattr(pairwise_res, "escalated", False)),
            escalation_reasons=getattr(pairwise_res, "escalation_reasons", None),
            seed=args.seed,
        )
    else:
        cal_pred = cal.predict_with_ci(
            feat_dict,
            venue_accept_rate=pi_v,
            venue_noise_ratio=noise_v,
            venue_n_reviewers=n_rev,
            recency_logit_offset=recency_offset,
            k_refs=n_refs,
            perm_std_overall=perm_std,
            seed=args.seed,
        )
        if prompt_ver == V41_PROMPT_VERSION:
            vh_only = compute_vh_contribution_features(feat_dict)
            sup_meta = (cal.metadata or {}).get("feature_support")
            cal_pred.update(
                {
                    "expected_scientific_contribution": round(vh_only["u_vh_harm"], 4),
                    "value_percentile": round(vh_only["r_V"], 4),
                    "credibility_percentile": round(vh_only["r_H"], 4),
                    "value_credibility_gap": round(vh_only["value_credibility_gap"], 4),
                    "support_warnings": check_calibration_support(vh_only, sup_meta),
                }
            )

    eff_v = cal.train_noise_ratio if noise_v is None else float(noise_v)
    eff_m = cal.train_n_reviewers if n_rev is None else float(n_rev)
    reconciled_dossiers: list[TechnicalDossier] = []
    def_by_paper = getattr(pairwise_res, "defender_by_paper", None) if pairwise_res is not None else None
    for _, d_obj, _ in per_model_results:
        if prompt_ver == V41_PROMPT_VERSION:
            rec_sev, rec_reason = reconcile_v41_fatal_flaw_severity(
                d_obj.dossier, def_by_paper, paper_key=d_obj.paper_key
            )
            d_copy = copy.deepcopy(d_obj.dossier)
            d_copy["fatal_flaw_severity"] = rec_sev
            d_copy["fatal_flaw_reason"] = rec_reason
            reconciled_dossiers.append(TechnicalDossier(paper_key=d_obj.paper_key, model=d_obj.model, dossier=d_copy))
        else:
            reconciled_dossiers.append(d_obj)
    agg_flaw, agg_champ = aggregate_stage_a_veto_and_champion(reconciled_dossiers)
    cal_pred["positioning"] = classify_positioning(
        cal_pred["p_accept"],
        pi_v,
        fatal_flaw_severity=agg_flaw,
        champion_strength=agg_champ,
        p_single_shot=cal_pred.get("p_single_shot"),
        venue_noise_ratio=eff_v,
        venue_n_reviewers=eff_m,
        ai_noise_var=cal.ai_noise_var,
    )
    cal_pred.setdefault("borda_mean", round(borda_mean, 6))
    cal_pred.setdefault("bayes_decision", bayes_optimal_decision(float(cal_pred["p_accept"])))
    cal_pred["positioning_inputs"] = {
        "fatal_flaw_severity": agg_flaw,
        "champion_strength": agg_champ,
        "venue_noise_ratio": eff_v,
        "venue_n_reviewers": eff_m,
        "ai_noise_var": cal.ai_noise_var,
    }
    return cal_pred, recency_offset


def _auto_fetch_ref_year(venue: str, requested_year: int) -> int:
    """Return the reference year auto-fetch will actually draw peers from.

    The preset-first pipeline resolves a missing catalog year to the newest
    older catalog (e.g. CVPR 2026 -> cvpr_2025). Labelling that cohort with
    the requested year would misstate the peer provenance in the refs folder,
    receipt, JSON payload and Stage 2 label, so the whole auto-fetch cohort
    (preset plus OpenAlex/arXiv fill) uses the catalog year instead. Venues
    without a preset catalog keep the requested year for the online sources.
    """
    preset = resolve_preset(venue, ref_year=requested_year)
    if preset is not None and int(preset["year"]) < requested_year:
        return int(preset["year"])
    return requested_year


def cmd_evaluate(args: argparse.Namespace) -> int:
    raw_pipeline = str(getattr(args, "pipeline", "v2") or "v2").strip()
    raw_prompt_ver = str(getattr(args, "prompt_version", "auto") or "auto").strip()
    if raw_pipeline != "v2":
        print(
            f"Disabled review route: '--pipeline {raw_pipeline}' is closed; only v4_1 ('--pipeline v2') is active.",
            file=sys.stderr,
        )
        return 2
    if raw_prompt_ver not in ("auto", V41_PROMPT_VERSION):
        print(
            f"Disabled review route: '--prompt-version {raw_prompt_ver}' is closed; only '{V41_PROMPT_VERSION}' is active.",
            file=sys.stderr,
        )
        return 2

    if bool(getattr(args, "joint_dims", False)):
        print(
            "Disabled review route: '--joint-dims' is incompatible with v4_1 V/H channel isolation.",
            file=sys.stderr,
        )
        return 2

    override_reason = (getattr(args, "allow_nonstandard_protocol", None) or "").strip()
    weak_override_reason = (getattr(args, "allow_weak_model", None) or "").strip()
    arg_deviations = validate_protocol_args(args)
    non_model_devs = [d for d in arg_deviations if not d.startswith("--model ")]
    model_devs = [d for d in arg_deviations if d.startswith("--model ")]
    # Strict scope isolation: --allow-nonstandard-protocol does NOT authorize weak models,
    # and --allow-weak-model does NOT authorize pool/flag shortcuts.
    blocked_non_model = non_model_devs if not override_reason else []
    blocked_model = model_devs if not weak_override_reason else []
    if blocked_non_model or blocked_model:
        next_steps: list[str] = [
            "Run with Standard Protocol defaults (K>=10, M>=3, topic_matched, vision ON, independent aspect forks ON, bidirectional pairwise ON) and a frontier evaluator model.",
        ]
        if blocked_non_model:
            next_steps.append(
                'For protocol flag/pool deviations ONLY after explicit user approval: --allow-nonstandard-protocol "<reason>"'
            )
        if blocked_model:
            next_steps.append(
                'For weak/lightweight model overrides ONLY after explicit user approval: --allow-weak-model "<reason>"'
            )
        print(
            format_protocol_block_error(
                title="Non-standard P-Accept evaluation flags or weak model detected.",
                violations=blocked_non_model + blocked_model,
                next_steps=next_steps,
            ),
            file=sys.stderr,
        )
        return 2

    use_v2 = True
    prompt_ver = V41_PROMPT_VERSION
    max_chars = args.max_chars if args.max_chars is not None else 70000
    use_vision = use_v2 and not getattr(args, "no_vision", False)
    use_pairwise = use_v2 and not getattr(args, "no_pairwise", False)
    workers = max(1, int(getattr(args, "workers", 6)))

    try:
        token_mode = normalize_token_mode(getattr(args, "token_mode", DEFAULT_TOKEN_MODE))
    except ValueError as exc:
        print(f"Invalid {exc}.", file=sys.stderr)
        return 2
    raw_k = getattr(args, "k", None)
    min_k_req = default_k_for_token_mode(token_mode)
    eff_k = int(raw_k) if raw_k is not None else min_k_req
    eff_permutations = _resolve_permutations(args, token_mode)

    cand_path = Path(args.candidate)
    cand = _load_candidate(cand_path)
    ref_selection = getattr(args, "ref_selection", "topic_matched")
    prior_yr = int(getattr(args, "ref_year", None) or ((args.year - 1) if args.year else 2025))
    required_k = max(min_k_req, eff_k) if not override_reason else max(3, eff_k)

    explicit_limit = getattr(args, "main_page_limit", None)
    refs_dir_hint = Path(args.refs_dir) if args.refs_dir else None
    pinned_limit = explicit_limit or _read_pinned_venue_page_limit(
        refs_dir_hint, venue=args.venue, year=args.year
    )
    if pinned_limit is None and not args.refs_dir:
        pinned_limit = lookup_venue_page_limit(args.venue, year=args.year)
    cand_main_pages = cand.metadata.get("main_body_pages") if cand_path.suffix.lower() == ".pdf" else None
    if pinned_limit is not None and cand_main_pages is not None and int(cand_main_pages) < int(pinned_limit) - 2:
        return _emit_page_limit_reject(
            args=args,
            cand=cand,
            cand_path=cand_path,
            cand_main_pages=int(cand_main_pages),
            main_page_limit=int(pinned_limit),
            prior_yr=prior_yr,
            ref_selection=ref_selection,
            prompt_ver=prompt_ver,
            token_mode=token_mode,
        )

    auto_fetched = False
    if args.refs_dir:
        refs_dir = Path(args.refs_dir)
    else:
        auto_fetched = True
        catalog_yr = _auto_fetch_ref_year(args.venue, prior_yr)
        if catalog_yr != prior_yr:
            print(
                f"[0/4] No {args.venue} {prior_yr} preset catalog; using the {catalog_yr} "
                f"catalog as the reference year."
            )
            prior_yr = catalog_yr
        safe_v = "".join(ch if ch.isalnum() else "_" for ch in args.venue.strip()) or "venue"
        refs_dir = Path(f"./refs_{safe_v}_{prior_yr}")
        eff_topic = (getattr(args, "ref_topic", "") or "").strip()
        if not eff_topic and ref_selection == "topic_matched":
            eff_topic = extract_candidate_topic_query(cand, max_terms=5)
        print(
            f"[0/4] Auto-fetching {required_k} same-field prior-year accepted {args.venue} ({prior_yr}) papers "
            f"(subfield: {eff_topic or 'venue-wide'}) via presets, OpenAlex, or arXiv into {refs_dir}..."
        )
        fetch_venue_references(
            venue=args.venue,
            year=prior_yr,
            out_dir=refs_dir,
            count=required_k,
            topic=eff_topic,
            candidate_text=(cand.abstract or cand.raw_text) if ref_selection == "topic_matched" else "",
            candidate_title=cand.title,
            seed=args.seed,
        )
        if pinned_limit is not None:
            _pin_venue_page_limit(refs_dir, args.venue, args.year, pinned_limit)

    pool_audit = _load_stage1_pool(
        cand, refs_dir, venue=args.venue, k=max(0, eff_k), ref_selection=ref_selection,
        seed=args.seed, auto_fetched=auto_fetched,
    )
    refs = pool_audit.valid_refs
    enrich_peer_tiers_from_presets(
        pool_audit.peer_audits, args.venue, ref_year=prior_yr, target_year=args.year
    )
    tier_by_pid = {pa.paper_id: pa.tier for pa in pool_audit.peer_audits if pa.tier}
    for r in refs:
        if r.paper_id in tier_by_pid and not r.metadata.get("tier"):
            r.metadata["tier"] = tier_by_pid[r.paper_id]

    pool_blocked = (len(refs) < required_k) or (pool_audit.low_relevance and not override_reason)
    if pool_blocked:
        eff_topic = (getattr(args, "ref_topic", "") or "").strip() or extract_candidate_topic_query(cand, max_terms=5)
        suggestions = suggest_same_field_papers(
            args.venue,
            prior_yr,
            topic=eff_topic,
            candidate_text=cand.abstract or cand.raw_text,
            candidate_title=cand.title,
            limit=max(required_k, 10),
        )
        violations = list(pool_audit.issues) or [
            f"Only {len(refs)}/{required_k} valid same-field prior-year accepted peers available for {args.venue} {prior_yr}."
        ]
        next_steps = [
            f"Download at least {required_k} same-field accepted {args.venue} {prior_yr} PDFs into {refs_dir} and re-run with --refs-dir {refs_dir}.",
            'Or, ONLY if the user explicitly approves a smaller or non-same-field reference pool, re-run with --allow-nonstandard-protocol "<user-approved reason>".',
        ]
        print(
            format_protocol_block_error(
                title=f"Reference pool audit failed for {args.venue} {prior_yr} (subfield: '{eff_topic}').",
                violations=violations,
                next_steps=next_steps,
            ),
            file=sys.stderr,
        )
        if suggestions:
            refs_dir.mkdir(parents=True, exist_ok=True)
            sug_md = [f"# Suggested {args.venue} {prior_yr} Same-Field Papers to Download\n"]
            print(f"\nClosest same-field {args.venue} {prior_yr} accepted papers:", file=sys.stderr)
            for idx_s, s in enumerate(suggestions, start=1):
                line = f"  {idx_s}. {s['title']} — {s['url']}"
                print(line, file=sys.stderr)
                sug_md.append(f"{idx_s}. **{s['title']}** — {s['url']}")
            sug_file = refs_dir / "SUGGESTED_PAPERS_TO_DOWNLOAD.md"
            sug_file.write_text("\n".join(sug_md) + "\n", encoding="utf-8")
            print(f"\nSaved download list to: {sug_file}", file=sys.stderr)
        return 2

    out_raw = Path(args.out) if args.out else Path(f"./{cand_path.stem}_p_accept_report.pdf")
    subagent_dir = (
        Path(args.subagent_dir)
        if getattr(args, "subagent_dir", None)
        else (out_raw.parent / ".p_accept_subagent")
    )

    primary_spec, primary_reason = resolve_evaluator_spec(getattr(args, "model", "auto"))
    if str(getattr(args, "model", "auto")).strip().lower() in ("auto", "host", "host:auto", "subagent", "subagent:auto") or primary_spec.lower().startswith(("host", "subagent")):
        print(f"[0/4] Offline evaluator backend: {primary_spec} ({primary_reason}).")

    models_to_run = [primary_spec]
    if getattr(args, "ensemble_model", None):
        ens_spec, _ = resolve_evaluator_spec(args.ensemble_model)
        models_to_run.append(ens_spec)

    resolved_model_devs = validate_model_gate(models_to_run)
    if resolved_model_devs:
        if not weak_override_reason:
            print(
                format_protocol_block_error(
                    title="Evaluator model failed pre-flight capability gate (Sanity Check).",
                    violations=resolved_model_devs,
                    next_steps=[
                        "Use a recommended frontier model (e.g., codex:gpt-6.3-astra, codex:gpt-6.2-sol, gemini:gemini-2.5-pro, or an equivalent frontier reasoning model).",
                        'Or, ONLY after explicit user approval, re-run with: --allow-weak-model "<user-approved reason>"',
                    ],
                ),
                file=sys.stderr,
            )
            return 2
        for d in resolved_model_devs:
            if d not in arg_deviations:
                arg_deviations.append(d)

    for m_spec in models_to_run:
        m_info = classify_evaluator_model(m_spec)
        if m_info["tier"] == "unverified":
            print(f"[0/4] Sanity Check notice: {m_info['reason']}.")

    default_w = DEFAULT_WEIGHTS_V41_LW_JSON
    weights_path = Path(args.weights) if args.weights else default_w
    if not weights_path.exists():
        print(f"Calibration weights not found at {weights_path}. Run calibration first.", file=sys.stderr)
        return 1
    if getattr(args, "pairwise_weights", None) and not Path(args.pairwise_weights).exists():
        print(f"Pairwise calibration weights not found at {args.pairwise_weights}.", file=sys.stderr)
        return 1
    cal = load_calibrator(weights_path)
    if not override_reason and (
        isinstance(cal, MonotoneBordaCalibrator) or tuple(cal.feature_names) != V41_FEATURE_COLUMNS
    ):
        print(
            "Disabled review route: non-v4_1 listwise calibrator requires explicit '--allow-nonstandard-protocol' approval.",
            file=sys.stderr,
        )
        return 2
    yaml_pi, noise_v, n_rev = lookup_venue_params(args.venue, year=args.year, warn=args.accept_rate is None)
    pi_v = float(args.accept_rate) if args.accept_rate is not None else yaml_pi
    if getattr(args, "no_noise_scaling", False):
        noise_v, n_rev = None, None

    is_host_subagent_run = any(_is_host_subagent_spec(m) for m in models_to_run)
    ckpt = _resolve_checkpoint(
        no_cache=bool(getattr(args, "no_cache", False)),
        checkpoint_arg=getattr(args, "checkpoint", None),
        is_host_subagent=is_host_subagent_run,
        subagent_dir=subagent_dir,
    )

    def _handle_pending_subagent(pending: SubagentTasksPending) -> int:
        assert ckpt is not None
        return _emit_pending_subagent_instructions(
            pending,
            subagent_dir=subagent_dir,
            checkpoint_path=ckpt.path,
            model_spec=primary_spec,
            resume_cmd="p-accept evaluate ...",
        )

    use_indep = not getattr(args, "joint_dims", False)
    use_bidir = not getattr(args, "no_swap_pairwise", False)
    sanity_ctx: dict[str, Any] = {
        "peer_audits": pool_audit.peer_audits,
        "strict_gate": True,
        "weak_override": bool(weak_override_reason),
    }
    try:
        primary_dossier, primary_rank, per_model_results, pairwise_res = _run_blind_cohort_pipeline(
            cand=cand,
            cand_path=cand_path,
            refs=refs,
            venue=args.venue,
            models_to_run=models_to_run,
            primary_model=primary_spec,
            use_v2=use_v2,
            prompt_ver=prompt_ver,
            max_chars=max_chars,
            use_vision=use_vision,
            use_indep=use_indep,
            use_pairwise=use_pairwise,
            use_bidir=use_bidir,
            permutations=eff_permutations,
            seed=args.seed,
            workers=workers,
            ckpt=ckpt,
            stage_prefix="",
            strict_pairwise=True,
            post_stage_b_sanity=sanity_ctx,
            codex_reasoning_effort=getattr(args, "codex_reasoning_effort", None),
            token_mode=token_mode,
        )
    except SubagentTasksPending as pending:
        return _handle_pending_subagent(pending)
    except _SanityGateBlocked as blocked_exc:
        print(
            format_protocol_block_error(
                title="Runtime Peer-Tier Sanity Check FAILED (statistically significant tier inversion).",
                violations=[blocked_exc.sanity["summary"]],
                next_steps=[
                    "Re-run with a stronger frontier evaluator (e.g., GPT 6.3 Astra, GPT 6.2 Sol, Gemini 4 Neon/Carbon, or Opus 5.5).",
                    'Or, ONLY after explicit user approval, pass: --allow-weak-model "<user-approved reason>"',
                ],
            ),
            file=sys.stderr,
        )
        return 2

    cal_pred, recency_offset = _score_stage_d(
        cal,
        primary_rank=primary_rank,
        per_model_results=per_model_results,
        pairwise_res=pairwise_res,
        pi_v=pi_v,
        noise_v=noise_v,
        n_rev=n_rev,
        n_refs=len(refs),
        args=args,
        prompt_ver=prompt_ver,
        ref_year=prior_yr,
    )

    venue_fit: dict[str, Any] | None = None
    if getattr(args, "venue_fit", "on") != "off":
        if is_host_subagent_run:
            print("[Venue Fit] skipped: host-subagent evaluators are not supported by the scope stage yet.", file=sys.stderr)
        else:
            venue_fit = _run_venue_fit_stage(
                args, cand=cand, dossier=primary_dossier.dossier, model_spec=primary_spec, ckpt=ckpt, prior_yr=prior_yr
            )
            if venue_fit is not None:
                cal_pred = _apply_venue_fit(cal_pred, venue_fit, pi_v)

    actual_vision_used = bool(
        use_vision
        and cand_path.suffix.lower() == ".pdf"
        and any(getattr(d, "vision_used", False) for _, d, _ in per_model_results)
    )
    if "result" in sanity_ctx:
        stage1_sanity = sanity_ctx["result"]
        stage1_alignment = stage1_sanity["alignment"]
    else:
        stage1_alignment, stage1_sanity = _evaluate_cohort_sanity(
            references=refs,
            peer_audits=pool_audit.peer_audits,
            ensemble_rank=primary_rank,
            per_model_results=per_model_results,
            models_to_run=models_to_run,
            strict_gate=True,
        )
        if stage1_sanity["status"] == "fail" and stage1_sanity["blocked"] and not weak_override_reason:
            print(
                format_protocol_block_error(
                    title="Runtime Peer-Tier Sanity Check FAILED (statistically significant tier inversion).",
                    violations=[stage1_sanity["summary"]],
                    next_steps=[
                        "Re-run with a stronger frontier evaluator (e.g., GPT 6.3 Astra, GPT 6.2 Sol, Gemini 4 Neon/Carbon, or Opus 5.5).",
                        'Or, ONLY after explicit user approval, pass: --allow-weak-model "<user-approved reason>"',
                    ],
                ),
                file=sys.stderr,
            )
            return 2
    if stage1_sanity["status"] in {"warn", "fail"}:
        print(f"[Sanity Check] WARNING: {stage1_sanity['summary']}", file=sys.stderr)
    else:
        print(f"[Sanity Check] {stage1_sanity['summary']}")

    protocol_receipt = build_protocol_receipt(
        deviations=arg_deviations,
        override_reason=override_reason or None,
        weak_model_override_reason=weak_override_reason or None,
        k_refs=len(refs),
        permutations=eff_permutations,
        pipeline="v2.5" if pairwise_res is not None else "v2",
        ref_selection=ref_selection,
        ref_source="auto_openalex_arxiv" if auto_fetched else f"local:{refs_dir.name}",
        ref_year=prior_yr,
        vision=actual_vision_used,
        independent_dims=use_indep,
        pairwise=pairwise_res is not None,
        bidirectional_pairwise=bool(pairwise_res is not None and not getattr(args, "no_swap_pairwise", False)),
        noise_scaling=not getattr(args, "no_noise_scaling", False),
        blinding_audit_passed=True,
        pool_audit=pool_audit,
        offline_isolation_mode="host_subagent" if is_host_subagent_run else "hard_sandbox",
        sanity_check=stage1_sanity,
        token_mode=token_mode,
    )

    try:
        oral_comparison = _run_stage2_oral_cohort(
            args=args,
            cand=cand,
            cand_path=cand_path,
            stage1_refs=refs,
            refs_dir=refs_dir,
            prior_yr=prior_yr,
            cal_pred=cal_pred,
            models_to_run=models_to_run,
            use_v2=use_v2,
            prompt_ver=prompt_ver,
            max_chars=max_chars,
            use_vision=use_vision,
            use_indep=use_indep,
            use_pairwise=use_pairwise,
            use_bidir=use_bidir,
            workers=workers,
            ckpt=ckpt,
            recency_offset=recency_offset,
        )
    except SubagentTasksPending as pending:
        return _handle_pending_subagent(pending)
    if cal_pred.get("calibrator_type") != "monotone_borda":
        cal_pred["positioning"] = apply_stage2_strong_accept_gate(
            cal_pred["positioning"], oral_comparison
        )

    display_title = cand.title.strip() if (cand.title and cand.title.strip()) else cand_path.name
    report_dossier = copy.deepcopy(primary_dossier.dossier)
    if prompt_ver == V41_PROMPT_VERSION:
        def_by_paper = getattr(pairwise_res, "defender_by_paper", None) if pairwise_res is not None else None
        rec_sev, rec_reason = reconcile_v41_fatal_flaw_severity(
            report_dossier, def_by_paper, paper_key=primary_dossier.paper_key
        )
        report_dossier["fatal_flaw_severity"] = rec_sev
        report_dossier["fatal_flaw_reason"] = rec_reason
    report_md = format_report_markdown(
        display_title,
        args.venue,
        primary_rank,
        cal_pred,
        report_dossier,
        pairwise_res=pairwise_res,
        ensemble_models=[r.model for _, _, r in per_model_results] if len(per_model_results) > 1 else None,
        venue_noise_info=(noise_v, n_rev),
        protocol_audit=protocol_receipt,
        oral_comparison=oral_comparison,
        venue_fit=venue_fit,
    )
    payload: dict[str, Any] = {
        "candidate": str(cand_path),
        "candidate_title": display_title,
        "venue": args.venue,
        "year": args.year,
        "ref_year": prior_yr,
        "pipeline": "v2.5" if pairwise_res is not None else "v2",
        "prompt_version": prompt_ver,
        "token_mode": token_mode,
        "venue_noise_info": {"noise_ratio_v": noise_v, "n_reviewers": n_rev},
        "protocol_audit": protocol_receipt,
        "sanity_check": stage1_sanity,
        "peer_alignment": stage1_alignment,
        "reference_pool": protocol_receipt["references"],
        "calibration": cal_pred,
        "ranking": primary_rank.to_dict(),
        "dossier": report_dossier,
        "oral_comparison": oral_comparison,
        "venue_fit": venue_fit,
    }
    if pairwise_res is not None:
        payload["pairwise"] = pairwise_res.to_dict()
    if len(per_model_results) > 1:
        payload["ensemble_rankings"] = [r.to_dict() for _, _, r in per_model_results]
    return _write_evaluation_outputs(args=args, cand_path=cand_path, report_md=report_md, payload=payload)


# ------------------------------------------------------------------ venue fit (scope)
def _venue_fit_inputs(args: argparse.Namespace, cand: RawPaper, prior_yr: int | None) -> tuple[list[Any], str, str, int | None]:
    """Catalog, scope statement, blinded excerpt and catalog cut-off year for the scope stage."""
    max_year = getattr(args, "scope_max_year", None)
    if max_year is None:
        max_year = (int(args.year) - 1) if getattr(args, "year", None) else prior_yr
    catalog = load_venue_catalog(
        args.venue,
        max_year=max_year,
        extra_paths=getattr(args, "scope_catalog", None) or [],
        exclude_title=cand.title or "",
    )
    statement = getattr(args, "scope_statement", None) or venue_scope_statement(args.venue)
    try:
        excerpt = blind_paper(cand, "CANDIDATE", max_body_chars=6000, include_title=True, strict=False).blind_text
    except Exception:  # noqa: BLE001 - fall back to the raw head of the text
        excerpt = (cand.abstract or "") + "\n" + (cand.raw_text or "")[:6000]
    return catalog, statement, excerpt, max_year


def _run_venue_fit_stage(
    args: argparse.Namespace,
    *,
    cand: RawPaper,
    dossier: dict[str, Any] | None,
    model_spec: str,
    ckpt: Any,
    prior_yr: int | None,
) -> dict[str, Any] | None:
    catalog, statement, excerpt, max_year = _venue_fit_inputs(args, cand, prior_yr)
    if not catalog:
        print(
            f"[Venue Fit] skipped: no accepted-paper catalog for {args.venue}"
            f"{f' up to {max_year}' if max_year else ''}; pass --scope-catalog to supply one.",
            file=sys.stderr,
        )
        return None
    effort = getattr(args, "codex_reasoning_effort", None)
    evaluator = (
        create_evaluator(model_spec, reasoning_effort=effort)
        if effort and model_spec.lower().startswith(("codex:", "codex-cli:"))
        else create_evaluator(model_spec)
    )
    runs = int(getattr(args, "scope_runs", 2) or 2)
    window = f"<= {max_year}" if max_year else "all years"
    print(f"[Venue Fit] scope judge over {len(catalog):,} accepted {args.venue} papers ({window}), {runs} run(s)...")
    try:
        fit = run_venue_fit(
            evaluator,
            venue=args.venue,
            candidate_view=candidate_view(cand.title or "", excerpt, dossier),
            catalog=catalog,
            scope_statement=statement,
            ckpt=ckpt,
            runs=runs,
            seed=int(getattr(args, "seed", 42) or 42),
            factors=parse_factors(getattr(args, "scope_factors", None)),
        )
    except SubagentTasksPending:
        raise
    except Exception as exc:  # noqa: BLE001 - a scope failure must not discard the merit evaluation
        print(f"[Venue Fit] skipped: scope judge failed ({exc}); P(Accept) is reported without scope adjustment.",
              file=sys.stderr)
        return None
    if fit is None:
        print("[Venue Fit] skipped: no judge run returned a valid fit level; P(Accept) is reported without scope "
              "adjustment.", file=sys.stderr)
        return None
    print(f"[Venue Fit] {fit['fit_level_label']} (factor {fit['fit_factor']:.2f})")
    return fit


def _apply_venue_fit(cal_pred: dict[str, Any], fit: dict[str, Any], pi_v: float) -> dict[str, Any]:
    """Mix the calibrated merit probabilities with the scope-reject floor and recompute the tier."""
    adjusted = apply_fit_to_calibration(cal_pred, fit)
    inputs = dict(cal_pred.get("positioning_inputs") or {})
    adjusted["positioning"] = classify_positioning(
        adjusted["p_accept"],
        pi_v,
        p_single_shot=adjusted.get("p_single_shot"),
        **inputs,
    )
    adjusted["bayes_decision"] = bayes_optimal_decision(float(adjusted["p_accept"]))
    return adjusted


def cmd_venue_fit(args: argparse.Namespace) -> int:
    """Scope stage only: judge venue fit from the nominal scope and the venue's accepted papers."""
    cand_path = Path(args.candidate)
    cand = _load_candidate(cand_path)
    if getattr(args, "dossier_json", None):
        report = json.loads(Path(args.dossier_json).read_text(encoding="utf-8"))
        dossier = report.get("dossier") if isinstance(report, dict) and "dossier" in report else report
    else:
        dossier = None
    spec, reason = resolve_evaluator_spec(getattr(args, "model", "auto"))
    if _is_host_subagent_spec(spec):
        print("venue-fit needs an offline CLI/API evaluator (host-subagent mode is not supported).", file=sys.stderr)
        return 2
    ckpt = None if getattr(args, "no_cache", False) else CheckpointStore(
        getattr(args, "checkpoint", None) or (Path.home() / ".cache" / "p-accept" / "eval_cache.jsonl")
    )
    fit = _run_venue_fit_stage(args, cand=cand, dossier=dossier, model_spec=spec, ckpt=ckpt, prior_yr=None)
    if fit is None:
        return 1
    out = Path(args.out) if getattr(args, "out", None) else cand_path.with_suffix(".venue_fit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(format_fit_markdown(fit) + "\n", encoding="utf-8")
    print(f"Wrote {out} and {md}")
    return 0


def _write_evaluation_outputs(
    *,
    args: argparse.Namespace,
    cand_path: Path,
    report_md: str,
    payload: dict[str, Any],
) -> int:
    """Write Markdown, JSON, and optional Dashboard PDF outputs for an evaluation result."""
    out_raw = Path(args.out) if args.out else Path(f"./{cand_path.stem}_p_accept_report.pdf")
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    md_out = out_raw.with_suffix(".md") if out_raw.suffix.lower() in {".pdf", ".json"} else out_raw
    json_out = md_out.with_suffix(".json")
    pdf_out = out_raw if out_raw.suffix.lower() == ".pdf" else md_out.with_suffix(".pdf")

    md_out.write_text(report_md, encoding="utf-8")
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    saved_msg = f"Saved report to {md_out} and JSON to {json_out}"
    if not getattr(args, "no_pdf", False):
        from p_accept.pdf_report import render_report_pdf

        pdf_lang = str(getattr(args, "lang", "en") or "en")
        engine = render_report_pdf(payload, pdf_out, lang=pdf_lang)
        saved_msg += f" and PDF ({engine}, {pdf_lang}) to {pdf_out}"
    print(saved_msg)
    print("\n" + report_md)
    return 0


def _emit_page_limit_reject(
    *,
    args: argparse.Namespace,
    cand: RawPaper,
    cand_path: Path,
    cand_main_pages: int,
    main_page_limit: int,
    prior_yr: int,
    ref_selection: str,
    prompt_ver: str,
    token_mode: str,
) -> int:
    """Directly reject manuscripts whose main body is more than 2 pages below the venue limit (0 LLM tokens)."""
    yaml_pi, noise_v, n_rev = lookup_venue_params(
        args.venue, year=args.year, warn=getattr(args, "accept_rate", None) is None
    )
    pi_v = float(args.accept_rate) if getattr(args, "accept_rate", None) is not None else yaml_pi
    display_title = cand.title.strip() if (cand.title and cand.title.strip()) else cand_path.name
    reason = (
        f"Main-body page count ({cand_main_pages}) is below threshold {main_page_limit - 2} "
        f"(venue main_body_page_limit={main_page_limit} for {args.venue}"
        f"{f' {args.year}' if args.year else ''})."
    )
    print(f"[Page Limit Gate] Direct Reject (0 LLM tokens): {reason}")
    reject_pos = classify_positioning(
        0.005,
        pi_v,
        fatal_flaw_severity="fatal",
        champion_strength="none",
        p_single_shot=0.005,
        venue_noise_ratio=noise_v,
        venue_n_reviewers=n_rev,
    )
    cal_pred: dict[str, Any] = {
        "p_accept": 0.005,
        "ci_low": 0.005,
        "ci_high": 0.005,
        "p_oracle": 0.005,
        "oracle_ci_low": 0.005,
        "oracle_ci_high": 0.005,
        "p_single_shot": 0.005,
        "single_shot_ci_low": 0.005,
        "single_shot_ci_high": 0.005,
        "venue_accept_rate": pi_v,
        "positioning": reject_pos,
        "bayes_decision": "Reject",
        "page_limit_rejected": True,
        "main_body_pages": cand_main_pages,
        "main_body_page_limit": main_page_limit,
    }
    primary_rank = ComparativeRankResult(
        candidate_key=cand.paper_id,
        model="rule:page_limit_gate",
        k_refs=0,
        n_permutations=0,
        dim_percentiles={},
        dim_mean_ranks={},
        borda_mean=0.0,
        candidate_rationales=[reason],
    )
    report_dossier: dict[str, Any] = {
        "paper_core_claim": (cand.abstract[:300].strip() if cand.abstract else reason),
        "fatal_flaw_severity": "fatal",
        "fatal_flaw_reason": reason,
        "key_strengths": [],
        "key_weaknesses_and_gaps": [reason],
        "champion_strength": "none",
        "champion_reason": "Rejected by pre-evaluation main-body page limit gate.",
    }
    protocol_receipt: dict[str, Any] = {
        "status_label": "PAGE LIMIT REJECT",
        "compliant": True,
        "k_refs": 0,
        "permutations": 0,
        "vision": False,
        "pairwise": False,
        "bidirectional_pairwise": False,
        "ref_selection": ref_selection,
        "offline_isolation_mode": "hard_sandbox",
        "main_body_pages": cand_main_pages,
        "main_body_page_limit": main_page_limit,
        "references": [],
    }
    report_md = format_report_markdown(
        display_title,
        args.venue,
        primary_rank,
        cal_pred,
        report_dossier,
        venue_noise_info=(noise_v, n_rev),
        protocol_audit=protocol_receipt,
    )
    payload: dict[str, Any] = {
        "candidate": str(cand_path),
        "candidate_title": display_title,
        "venue": args.venue,
        "year": args.year,
        "ref_year": prior_yr,
        "pipeline": "v2",
        "prompt_version": prompt_ver,
        "token_mode": token_mode,
        "venue_noise_info": {"noise_ratio_v": noise_v, "n_reviewers": n_rev},
        "protocol_audit": protocol_receipt,
        "reference_pool": [],
        "calibration": cal_pred,
        "ranking": primary_rank.to_dict(),
        "dossier": report_dossier,
        "oral_comparison": None,
    }
    return _write_evaluation_outputs(args=args, cand_path=cand_path, report_md=report_md, payload=payload)


def _is_host_subagent_spec(spec: str) -> bool:
    low = spec.strip().lower()
    return low.startswith(("host:", "host-subagent:", "subagent:")) or low in ("host", "subagent")


def _resolve_checkpoint(
    *,
    no_cache: bool,
    checkpoint_arg: str | Path | None,
    is_host_subagent: bool,
    subagent_dir: Path,
) -> CheckpointStore | None:
    if no_cache and not is_host_subagent:
        return None
    if checkpoint_arg:
        return CheckpointStore(checkpoint_arg)
    if is_host_subagent and no_cache:
        return CheckpointStore(subagent_dir / "eval_cache.jsonl")
    return CheckpointStore(Path.home() / ".cache" / "p-accept" / "eval_cache.jsonl")


def _emit_pending_subagent_instructions(
    pending: SubagentTasksPending,
    *,
    subagent_dir: Path,
    checkpoint_path: Path,
    model_spec: str,
    resume_cmd: str,
) -> int:
    tasks_path = export_subagent_tasks(
        pending.tasks,
        subagent_dir=subagent_dir,
        stage=pending.stage,
        checkpoint_path=checkpoint_path,
        model_spec=model_spec,
    )
    resp_hint = subagent_dir / "responses.json"
    print(
        f"\n[HOST-SUBAGENT PENDING — {pending.stage.upper()}] Exported {len(pending.tasks)} isolated blind task(s) to:\n"
        f"  {tasks_path}\n\n"
        f"Next steps for the host agent (strict anti-leakage):\n"
        f"  • If `run_workflow` tool is detected (AGY): launch ONE background `run_workflow` script "
        f"(.agents/skills/p-accept/scripts/host_subagent_workflow.py with Semaphore(3~4) driving "
        f"A -> B -> C1 -> C2 -> C3 -> finalize and Stage A disk validation); do NOT manually loop `invoke_subagent`.\n"
        f"  • If `run_workflow` is unavailable: if conversation context is heavy, advise starting a fresh "
        f"conversation or `/compact` first, then run small isolated batches (<= 3-4 concurrent subagents), "
        f"persist/validate Stage A JSON to disk (avoid truncated outputs) -> {resp_hint},\n"
        f"    run `p-accept submit-subagent-results --tasks {tasks_path} --responses {resp_hint}`, and re-run `{resume_cmd}` until exit 0."
    )
    return EXIT_SUBAGENT_PENDING


def cmd_rubric(args: argparse.Namespace) -> int:
    """Disabled standalone diagnostic route; only v4_1 ('p-accept evaluate') is active."""
    print(
        "Disabled review route: standalone 'p-accept rubric' is closed; only 'p-accept evaluate' (v4_1) is active.",
        file=sys.stderr,
    )
    return 2


def cmd_calibrate(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.features_json).read_text(encoding="utf-8"))
    rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
    y = np.array([int(r["y_accept"]) for r in rows], dtype=int)

    if getattr(args, "calibrator", "prior_adjusted") == "borda":
        scores: list[float] = []
        for r in rows:
            if "borda_mean" in r:
                scores.append(float(r["borda_mean"]))
            elif isinstance(r.get("dim_percentiles"), dict):
                dims = DIMENSIONS_V2 if "veto_resistance" in r["dim_percentiles"] else DIMENSIONS
                scores.append(compute_symmetric_borda(r["dim_percentiles"], dims=dims).mean_score)
            else:
                raise KeyError("Calibration row missing both 'borda_mean' and 'dim_percentiles'.")
        cal_borda = MonotoneBordaCalibrator.fit(
            scores,
            y,
            denom=int(getattr(args, "denom", 180)),
            mode=str(getattr(args, "mode", "firth")),
            protocol_offset=float(getattr(args, "protocol_offset", 0.0)),
            metadata={"source": args.features_json},
        )
        cal_borda.save(args.out)
        print(
            f"Fitted MonotoneBordaCalibrator (N={len(y)}, mode={cal_borda.mode}, b={cal_borda.b:.4f}, "
            f"s={cal_borda.s:.4f}, prev={cal_borda.train_prevalence:.3f}) -> {args.out}"
        )
        return 0

    req_pipe = str(getattr(args, "pipeline", "auto") or "auto").strip()
    if req_pipe == "v4_1" or (
        req_pipe == "auto" and rows and ("u_vh_harm" in rows[0] or "r_V" in rows[0] or "u_vh_harm" in (rows[0].get("features_v2") or {}))
    ):
        cols = V41_FEATURE_COLUMNS
    else:
        cols = FEATURE_COLUMNS_V2

    def _get(row: dict[str, Any], col: str) -> float:
        if col in row:
            return float(row[col])
        if "features_v2" in row and col in row["features_v2"]:
            return float(row["features_v2"][col])
        raise KeyError(f"Missing feature {col!r} in calibration row")

    def _features(row: dict[str, Any]) -> list[float]:
        feats = {c: _get(row, c) for c in cols}
        if "r_min_core" in feats:
            # Fit the damped r_min_core that ComparativeRankResult.feature_dict_v2 serves.
            # Stored feature rows (e.g. results/v26) hold the strict min.
            low, second, _ = sorted(_get(row, k) for k in ("r_novelty", "r_methodology", "r_experiments"))
            feats["r_min_core"] = 0.5 * low + 0.5 * second
        return [feats[c] for c in cols]

    X = np.array([_features(r) for r in rows], dtype=float)
    cal = PriorAdjustedCalibrator.fit(X, y, cols, metadata={"source": args.features_json})
    cal.save(args.out)
    print(f"Fitted PriorAdjustedCalibrator (N={len(y)}, d={len(cols)}, prev={cal.train_prevalence:.3f}, C={cal.c_reg}) -> {args.out}")
    return 0


def cmd_render_pdf(args: argparse.Namespace) -> int:
    from p_accept.pdf_report import render_report_pdf

    in_path = Path(args.input_json)
    if not in_path.exists():
        print(f"Input JSON not found: {in_path}", file=sys.stderr)
        return 1
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    if args.title:
        payload["candidate_title"] = args.title
    out_pdf = Path(args.out) if args.out else in_path.with_suffix(".pdf")
    engine = render_report_pdf(payload, out_pdf, engine=args.engine, lang=args.lang)
    print(f"Rendered editorial PDF ({engine}, {args.lang}) -> {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")
    return 0


def cmd_wizard(args: argparse.Namespace) -> int:
    """Interactive terminal walkthrough for running P-Accept without memorizing flags."""
    print("=== P-Accept Interactive Evaluation Wizard ===\n")
    cand = input("1. Candidate PDF or Markdown path: ").strip()
    if not cand:
        print("Aborted: candidate path is required.", file=sys.stderr)
        return 1
    venue = input("2. Target venue [e.g. ICLR, NeurIPS, ICML, CVPR, ACL, ISCA, ASPLOS] (default: ICLR): ").strip() or "ICLR"
    year_s = input("3. Target year (default: 2026): ").strip() or "2026"
    year = int(year_s) if year_s.isdigit() else None
    ref_choice = input("4. Reference source — [A]uto-fetch from arXiv or [L]ocal PDF folder? (A/l, default: A): ").strip().lower()

    refs_dir: Path | None = None  # None lets `evaluate` fetch peers that match the candidate's topic
    if ref_choice.startswith("l"):
        refs_s = input("   Path to local folder of prior-year accepted PDFs: ").strip()
        refs_dir = Path(refs_s)

    model = input("5. Offline evaluator model (default: auto): ").strip() or "auto"
    ens = input("6. Optional 2nd model for ensemble (press Enter to skip, e.g. codex:gpt-6.2-astra): ").strip() or None
    out_p = input("7. Output report path (default: ./p_accept_report.pdf): ").strip() or "./p_accept_report.pdf"

    ns = argparse.Namespace(
        candidate=cand,
        refs_dir=str(refs_dir) if refs_dir else None,
        oral_refs_dir=None,
        oral_k=ORAL_K,
        oral_awards=AWARD_QUOTA,
        no_oral=False,
        ref_year=None,
        ref_topic="",
        ref_selection="topic_matched",
        venue=venue,
        year=year,
        accept_rate=None,
        k=10,
        token_mode=DEFAULT_TOKEN_MODE,
        permutations=None,
        model=model,
        codex_reasoning_effort=None,
        subagent_dir=None,
        ensemble_model=ens,
        pipeline="v2",
        prompt_version=V41_PROMPT_VERSION,
        no_vision=False,
        joint_dims=False,
        no_pairwise=False,
        no_swap_pairwise=False,
        pairwise_alpha=0.35,
        pairwise_weights=None,
        no_noise_scaling=False,
        recency_offset=None,
        protocol_offset=None,
        weights=None,
        max_chars=None,
        workers=6,
        seed=42,
        checkpoint="./p_accept_cache.jsonl",
        no_cache=False,
        no_pdf=False,
        lang="en",
        allow_nonstandard_protocol=None,
        allow_weak_model=None,
        out=out_p,
    )
    print("\nStarting blind P-Accept v4.1 evaluation...\n")
    return cmd_evaluate(ns)


def cmd_install_skill(args: argparse.Namespace) -> int:
    """Install the P-Accept Agent Skill into Codex, Claude Code, Gemini/Antigravity, and/or Cursor."""
    src_skill = bundled_path(".agents", "skills", "p-accept")
    if not src_skill.exists():
        print(f"Skill directory not found at {src_skill}", file=sys.stderr)
        return 1

    home = Path(args.home).expanduser() if args.home else Path.home()
    targets_map: dict[str, list[tuple[str, Path, bool]]] = {
        "codex": [("Codex CLI", home / ".codex" / "skills" / "p-accept", True)],
        "claude": [("Claude Code", home / ".claude" / "skills" / "p-accept", True)],
        "gemini": [
            ("Gemini CLI / Antigravity", home / ".gemini" / "skills" / "p-accept", True),
            ("Open Agent Skills (~/.agents)", home / ".agents" / "skills" / "p-accept", True),
        ],
        "cursor": [("Cursor Rule", home / ".cursor" / "rules" / "p-accept.mdc", False)],
    }
    selected = list(targets_map.keys()) if args.agent == "all" else [args.agent]
    for agent_key in selected:
        for label, dest, is_dir in targets_map[agent_key]:
            if is_dir:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(src_skill, dest)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_skill / "SKILL.md", dest)
            print(f"Installed P-Accept skill for {label} -> {dest}")
    print("\nDone! In Codex, Claude Code, Gemini, Antigravity, or Cursor, just ask:")
    print('  "Use P-Accept to evaluate my draft paper for ICLR 2026."')
    return 0


def _accept_rate(value: str) -> float:
    rate = float(value)
    if not 0.0 < rate < 1.0:
        raise argparse.ArgumentTypeError(f"must be a fraction in (0,1), e.g. 0.25 for 25%; got {value}")
    return rate


def _add_venue_fit_args(parser: argparse.ArgumentParser, *, with_switch: bool) -> None:
    """Flags shared by `evaluate` and `venue-fit` for the scope stage."""
    if with_switch:
        parser.add_argument(
            "--venue-fit",
            choices=["on", "off"],
            default="on",
            help="Scope stage: judge venue fit from the call for papers and the venue's accepted papers, "
            "and mix it into P(Accept) (default: on)",
        )
    parser.add_argument(
        "--scope-catalog",
        action="append",
        default=None,
        help="Extra catalog of the venue's accepted papers (.json/.json.gz/.jsonl/.csv with title[, abstract, year, tier]); repeatable",
    )
    parser.add_argument("--scope-statement", default=None, help="Override the venue's nominal scope text (configs/venues.yaml `scope`)")
    parser.add_argument("--scope-runs", type=int, default=2, help="Independent scope-judge runs on shuffled precedent pools (default: 2)")
    parser.add_argument(
        "--scope-factors",
        default=None,
        help="Override fit factors, e.g. 'core=1,established=0.9,emerging=0.6,weak=0.25,out_of_scope=0.05'",
    )
    parser.add_argument(
        "--scope-max-year",
        type=int,
        default=None,
        help="Latest catalog year used as precedent (default: target year - 1, else the reference year)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="p-accept", description="Blind peer-anchored calibrated paper acceptance estimator")
    sub = p.add_subparsers(dest="command", required=True)

    p_presets = sub.add_parser("presets", help="List local accepted-paper catalogs")
    p_presets.add_argument("--venue", help="Filter by conference acronym")
    p_presets.add_argument("--json", action="store_true", help="Print JSON")
    p_presets.set_defaults(func=cmd_presets)

    p_search = sub.add_parser("search-peers", help="Find same-field accepted papers in a local catalog")
    p_search.add_argument("--candidate", required=True, help="Candidate PDF, text, or Markdown file")
    p_search.add_argument("--venue", required=True, help="Target conference acronym")
    p_search.add_argument("--year", type=int, help="Target submission year")
    p_search.add_argument("--ref-year", type=int, help="Preferred reference year")
    p_search.add_argument("--top", type=int, default=15, help="Number of ranked matches")
    p_search.add_argument("--download-dir", type=Path, help="Download verified PDFs into this directory")
    p_search.add_argument("--k", type=int, default=10, help="Maximum number of PDFs to download")
    p_search.add_argument("--oral-only", action="store_true", help="Restrict matches to tagged Oral / Award papers")
    p_search.add_argument("--main-page-limit", type=int, default=None, help="Optional target-year main-body page limit tag to pin into --download-dir")
    p_search.add_argument("--json", action="store_true", help="Print JSON")
    p_search.set_defaults(func=cmd_search_peers)

    p_fetch = sub.add_parser("fetch-refs", help="Assemble a reference pool of prior-year accepted papers")
    p_fetch.add_argument("--venue", required=True, help="Target conference acronym (e.g., ICLR, ISCA, ASPLOS)")
    p_fetch.add_argument("--year", type=int, required=True, help="Prior year to fetch accepted papers from")
    p_fetch.add_argument("--count", type=int, default=10, help="Number of reference papers (default: 10)")
    p_fetch.add_argument("--source", choices=["auto", "openalex", "arxiv", "local"], default="auto")
    p_fetch.add_argument("--local-dir", help="Local directory of PDFs when --source local")
    p_fetch.add_argument("--topic", default="", help="Optional topic keyword filter for arXiv")
    p_fetch.add_argument("--main-page-limit", type=int, default=None, help="Optional target-year main-body page limit tag to pin into --out-dir")
    p_fetch.add_argument("--out-dir", required=True, help="Output folder for reference PDFs")
    p_fetch.set_defaults(func=cmd_fetch_refs)

    p_blind = sub.add_parser("blind", help="Sanitize, shuffle, and audit a candidate + reference pool")
    p_blind.add_argument("--candidate", required=True, help="Path to candidate PDF or Markdown")
    p_blind.add_argument("--refs-dir", required=True, help="Directory of reference accepted PDFs")
    p_blind.add_argument("--venue", default="", help="Venue name")
    p_blind.add_argument("--k", type=int, default=10, help="Number of reference papers")
    p_blind.add_argument("--max-chars", type=int, default=70000)
    p_blind.add_argument("--out-dir", required=True, help="Output directory for blind papers")
    p_blind.add_argument("--sealed-dir", default=None, help="Directory for sealed identity map")
    p_blind.set_defaults(func=cmd_blind)

    p_eval = sub.add_parser("evaluate", help="Run full blind peer-anchored evaluation & calibrated P(Accept)")
    p_eval.add_argument("--candidate", required=True, help="Path to candidate PDF or Markdown")
    p_eval.add_argument("--refs-dir", default=None, help="Directory of prior-year accepted PDFs (if omitted, auto-fetches via presets, OpenAlex, or arXiv!)")
    p_eval.add_argument("--oral-refs-dir", default=None, help="Optional local folder of top-tier Oral/Award PDFs for Stage 2 standing (defaults to <refs-dir>/oral or preset auto-fetch)")
    p_eval.add_argument("--oral-k", type=int, default=None, help=f"Number of disjoint top-tier peers for Stage 2 standing (default: {ORAL_K}, or {MIN_MODE_K} under --token-mode min)")
    p_eval.add_argument("--oral-awards", type=int, default=AWARD_QUOTA, help=f"Target number of official Best/Award ceiling peers in Stage 2 basket (default: {AWARD_QUOTA})")
    p_eval.add_argument("--no-oral", action="store_true", help="Skip Stage 2 top-tier Oral/Award cohort standing even when Stage 1 reaches Accept or Strong Accept")
    p_eval.add_argument("--ref-year", type=int, default=None, help="Prior year for auto-fetched references (default: year - 1)")
    p_eval.add_argument("--ref-topic", default="", help="Optional topic keyword override (auto-extracted from draft by default)")
    p_eval.add_argument("--ref-selection", choices=["topic_matched", "random"], default="topic_matched", help="Peer selection strategy: topic_matched (same subfield, default) or random (venue-wide)")
    p_eval.add_argument("--venue", required=True, help="Target venue name (e.g., ICLR, NeurIPS, ICML, CVPR, ISCA, or any custom venue)")
    p_eval.add_argument("--year", type=int, default=None, help="Optional target venue year")
    p_eval.add_argument("--main-page-limit", type=int, default=None, help="Pinned target-year main-body page limit from Step 1; rejects main bodies with < limit - 2 pages at 0 LLM tokens")
    p_eval.add_argument("--accept-rate", type=_accept_rate, default=None, help="Override historical acceptance rate pi_v in (0,1)")
    p_eval.add_argument("--k", type=int, default=None, help=f"Reference pool size K (default: {STANDARD_MIN_K}, or {MIN_MODE_K} under --token-mode min)")
    p_eval.add_argument(
        "--token-mode",
        choices=list(TOKEN_MODES),
        default=DEFAULT_TOKEN_MODE,
        help=(
            f"Token budget mode: save (default; 6-dim M={LOW_TOKEN_MODE_PERMUTATIONS}, candidate-only C1/C2, no triangle, K={STANDARD_MIN_K}), "
            f"standard (full 6-dim M={STANDARD_MIN_PERMUTATIONS}, 4-paper C1/C2, triangle, K={STANDARD_MIN_K}), or min (save + K={MIN_MODE_K})"
        ),
    )
    p_eval.add_argument(
        "--permutations",
        type=int,
        default=None,
        help=(
            f"Number of blind permutations M (default: {LOW_TOKEN_MODE_PERMUTATIONS} under --token-mode save/min, "
            f"or {STANDARD_MIN_PERMUTATIONS} under --token-mode standard)"
        ),
    )
    p_eval.add_argument(
        "--model",
        default="auto",
        help=(
            "Offline evaluator (default: auto). Use host for isolated subagents or a specific "
            "backend such as codex:gpt-6.2-sol. Auto prefers host for detected non-Codex agents "
            "or P_ACCEPT_HOST_MODEL, otherwise Codex, API keys, Claude, Ollama, then host."
        ),
    )
    p_eval.add_argument(
        "--codex-reasoning-effort",
        choices=CODEX_REASONING_EFFORTS,
        help="Reasoning effort for Codex CLI evaluations (default: medium, ignores user config)",
    )
    p_eval.add_argument(
        "--subagent-dir",
        default=None,
        help="Directory for isolated host-subagent tasks/assets (default: <out_dir>/.p_accept_subagent)",
    )
    p_eval.add_argument("--ensemble-model", default=None, help="Optional second offline evaluator for 2-model ensembling (e.g., codex:gpt-6.2-astra)")
    p_eval.add_argument("--pipeline", choices=["v2"], default="v2", help="Pipeline version: v2 only (v4_1 70k + vision + V/H isolation + full Stage C 3-step + noise scaling)")
    p_eval.add_argument(
        "--prompt-version",
        choices=["auto", V41_PROMPT_VERSION],
        default="auto",
        help="Stage A/B/C prompt engine: v4_1 only (auto resolves to v4_1; legacy routes are disabled)",
    )
    p_eval.add_argument("--no-vision", action="store_true", help="Disable blind-masked PDF page images")
    p_eval.add_argument("--joint-dims", action="store_true", help="Legacy non-isolated ranking flag (blocked under v4_1)")
    p_eval.add_argument("--no-pairwise", action="store_true", help="Disable Stage C 3-anchor V/H E[H · ΔV] pairwise verification")
    p_eval.add_argument("--no-swap-pairwise", action="store_true", help="Run single-order instead of bidirectional A/B+B/A swapped pairwise duels in Stage C")
    p_eval.add_argument("--pairwise-alpha", type=float, default=0.35, help="Fusion weight on direct pairwise LLR (default: 0.35)")
    p_eval.add_argument("--pairwise-weights", default=None, help="Path to standalone pairwise calibrator JSON")
    p_eval.add_argument("--no-noise-scaling", action="store_true", help="Disable Arbuzov et al. (2026) venue committee-noise slope scaling")
    p_eval.add_argument("--recency-offset", type=float, default=None, help="Logit recency-drift penalty vs prior-year peers (default: -0.45; 0.0 for same-year pools)")
    p_eval.add_argument("--protocol-offset", type=float, default=None, help="Optional paired unlabeled bridge offset delta for MonotoneBordaCalibrator weights")
    p_eval.add_argument("--weights", default=None, help="Path to listwise calibration_weights.json (default: v4_1 listwise weights)")
    p_eval.add_argument("--max-chars", type=int, default=None, help="Max body chars (default: 70000)")
    p_eval.add_argument("--workers", type=int, default=6, help="Parallel workers for Stage A/B/C calls (default: 6)")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--checkpoint", default=None, help="Optional JSONL cache file (default: ~/.cache/p-accept/eval_cache.jsonl)")
    p_eval.add_argument("--no-cache", action="store_true", help="Disable persistent content-hashed dossier/ranking cache")
    p_eval.add_argument("--no-pdf", action="store_true", help="Skip automatic PDF report generation alongside Markdown/JSON")
    p_eval.add_argument("--lang", choices=["en", "zh"], default="en", help="PDF report language: en (English, default) or zh (Simplified Chinese)")
    p_eval.add_argument(
        "--allow-nonstandard-protocol",
        default=None,
        metavar="REASON",
        help="Explicit user-approved reason required to deviate from Standard Protocol (K>=10, M>=3, topic_matched, vision, independent dims, bidirectional pairwise)",
    )
    p_eval.add_argument(
        "--allow-weak-model",
        default=None,
        metavar="REASON",
        help="Explicit user-approved reason required to use a lightweight/weak evaluator model or bypass a failed runtime peer-tier sanity check",
    )
    p_eval.add_argument("--out", default=None, help="Output report path (.md or .pdf; writes .md, .json, and dashboard .pdf)")
    _add_venue_fit_args(p_eval, with_switch=True)
    p_eval.set_defaults(func=cmd_evaluate)

    p_fit = sub.add_parser(
        "venue-fit",
        help="Scope stage only: judge whether the venue accepts this kind of paper (call for papers + accepted papers)",
    )
    p_fit.add_argument("--candidate", required=True, help="Candidate PDF or Markdown")
    p_fit.add_argument("--venue", required=True, help="Target venue (preset catalog name, or any venue with --scope-catalog)")
    p_fit.add_argument("--year", type=int, default=None, help="Target year (catalog years before it are used)")
    p_fit.add_argument("--model", default="auto", help="Offline evaluator spec (e.g. claude:claude-opus-5-5, codex:gpt-6.2-sol)")
    p_fit.add_argument("--dossier-json", default=None, help="Optional evaluate report.json whose Stage A dossier enriches the judge input")
    p_fit.add_argument("--checkpoint", default=None, help="JSONL cache file (default: ~/.cache/p-accept/eval_cache.jsonl)")
    p_fit.add_argument("--no-cache", action="store_true")
    p_fit.add_argument("--seed", type=int, default=42)
    p_fit.add_argument("--codex-reasoning-effort", choices=list(CODEX_REASONING_EFFORTS), default=None)
    p_fit.add_argument("--out", default=None, help="Output JSON path (a .md summary is written beside it)")
    _add_venue_fit_args(p_fit, with_switch=False)
    p_fit.set_defaults(func=cmd_venue_fit)

    p_pdf = sub.add_parser("render-pdf", help="Render an existing P-Accept evaluation JSON into a dashboard PDF report")
    p_pdf.add_argument("input_json", help="Path to an evaluation .json report")
    p_pdf.add_argument("--out", default=None, help="Output PDF path (default: <input_json>.pdf)")
    p_pdf.add_argument("--title", default=None, help="Optional display title override")
    p_pdf.add_argument("--engine", choices=["auto", "chrome", "matplotlib"], default="auto", help="PDF rendering engine (default: auto)")
    p_pdf.add_argument("--lang", choices=["en", "zh"], default="en", help="PDF report language: en (English, default) or zh (Simplified Chinese)")
    p_pdf.set_defaults(func=cmd_render_pdf)

    p_cal = sub.add_parser("calibrate", help="Fit prior-odds weighted or monotone Firth-Jeffreys Borda calibration weights")
    p_cal.add_argument("--features-json", required=True)
    p_cal.add_argument("--calibrator", choices=["prior_adjusted", "borda"], default="prior_adjusted", help="Calibrator type: prior_adjusted (weighted Core6/V2, default) or borda (2D Firth/MLE)")
    p_cal.add_argument("--pipeline", choices=["auto", "v4_1", "v2"], default="auto", help="Feature set to fit for prior_adjusted (auto detects v4_1 vs legacy v2)")
    p_cal.add_argument("--mode", choices=["firth", "mle"], default="firth", help="Estimator mode for borda calibrator: firth (default) or mle")
    p_cal.add_argument("--denom", type=int, default=180, help="Sufficient-statistic bin grid denominator G for borda calibrator (default: 180)")
    p_cal.add_argument("--protocol-offset", type=float, default=0.0, help="Paired unlabeled protocol bridge offset delta for borda calibrator (default: 0.0)")
    p_cal.add_argument("--out", required=True)
    p_cal.set_defaults(func=cmd_calibrate)

    p_wiz = sub.add_parser("wizard", help="Interactive terminal wizard for guided P-Accept evaluation")
    p_wiz.set_defaults(func=cmd_wizard)

    p_skill = sub.add_parser("install-skill", help="Install the P-Accept Agent Skill for Codex, Claude, Gemini/Antigravity, or Cursor")
    p_skill.add_argument(
        "--agent",
        choices=["all", "codex", "claude", "gemini", "cursor"],
        default="all",
        help="Target AI coding agent(s) (default: all)",
    )
    p_skill.add_argument("--home", default=None, help="Optional custom home directory override (useful for testing)")
    p_skill.set_defaults(func=cmd_install_skill)

    p_sub = sub.add_parser(
        "submit-subagent-results",
        help="Validate isolated host-subagent JSON responses and import them into CheckpointStore",
    )
    p_sub.add_argument("--tasks", required=True, help="Path to tasks.json exported by host-subagent evaluate")
    p_sub.add_argument("--responses", required=True, help="Path to responses.json keyed by cache_key or task_id")
    p_sub.add_argument("--checkpoint", default=None, help="Optional CheckpointStore JSONL override")
    p_sub.set_defaults(
        func=lambda a: (
            print(
                f"Submitted {submit_subagent_results(a.tasks, a.responses, checkpoint_path=a.checkpoint)} "
                "subagent response(s) to checkpoint."
            )
            or 0
        )
    )

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
