"""Venue-fit (scope) stage: catalog, retrieval, evidence checks, mixture, caching and CLI wiring."""

from __future__ import annotations

import json
import re

import pytest

from p_accept import cli
from p_accept.evaluators.base import CheckpointStore, EvalResponse
from p_accept.venue_fit import (
    DEFAULT_FIT_FACTORS,
    SCOPE_REJECT_FLOOR,
    apply_fit_to_calibration,
    candidate_view,
    format_fit_markdown,
    load_venue_catalog,
    mix,
    parse_factors,
    reconcile_level,
    retrieve_precedents,
    run_venue_fit,
    venue_scope_statement,
)

CATALOG_ROWS = [
    {"title": "Benchmarking LLM Agents for Vulnerability Detection in Code Repositories", "year": 2025},
    {"title": "Vulnerability of Language Models to Vertically Aligned Text", "year": 2025},
    {"title": "Neural Machine Translation for Low-Resource Languages", "year": 2024},
    {"title": "Instruction Tuning Code Language Models for Secure Code Generation", "year": 2024},
    {"title": "A Corpus of Privacy Policies with Multi-Class Labels", "year": 2024},
    {"title": "Future Paper Outside The Window", "year": 2027},
]


def _write_catalog(tmp_path, rows=CATALOG_ROWS):
    path = tmp_path / "venue.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_catalog_filters_year_and_excludes_the_candidate(tmp_path):
    path = _write_catalog(tmp_path)
    papers = load_venue_catalog(
        "NOVENUE", max_year=2026, extra_paths=[path],
        exclude_title="Benchmarking LLM Agents for Vulnerability Detection in Code Repositories",
    )
    titles = {p.title for p in papers}
    assert "Future Paper Outside The Window" not in titles
    assert not any(t.startswith("Benchmarking LLM Agents") for t in titles)
    assert len(papers) == 4


def test_catalog_reads_csv_and_dedupes(tmp_path):
    path = tmp_path / "venue.csv"
    path.write_text("title,abstract,year\nA Study of Parsing,About parsing.,2024\nA study of parsing,,2024\n", encoding="utf-8")
    papers = load_venue_catalog("NOVENUE", extra_paths=[path])
    assert [p.title for p in papers] == ["A Study of Parsing"]
    assert papers[0].abstract == "About parsing."


def test_phrase_queries_reach_papers_the_text_query_misses(tmp_path):
    papers = load_venue_catalog("NOVENUE", max_year=2026, extra_paths=[_write_catalog(tmp_path)])
    text_only = retrieve_precedents(papers, "commit labels for just-in-time defect data", k=2)
    assert not any("Secure Code Generation" in e.paper.title for e in text_only)
    with_phrase = retrieve_precedents(papers, "commit labels for just-in-time defect data", ["secure code generation"], k=2)
    hit = [e for e in with_phrase if "Secure Code Generation" in e.paper.title]
    assert hit and hit[0].via == ["phrase1"]


@pytest.mark.parametrize(
    "judged, direct, partial, nominal, expected",
    [
        ("core", 0, 0, True, "core"),
        ("core", 0, 1, False, "weak"),            # no nominal match: core is not supported
        ("established", 1, 0, False, "emerging"),  # established needs two direct precedents
        ("out_of_scope", 2, 0, False, "established"),  # two direct precedents contradict out_of_scope
        ("out_of_scope", 0, 1, False, "weak"),
        ("emerging", 0, 0, False, "out_of_scope"),
        ("nonsense", 0, 1, False, "weak"),
    ],
)
def test_reconcile_level(judged, direct, partial, nominal, expected):
    level, notes = reconcile_level(judged, direct=direct, partial=partial, nominal_match=nominal)
    assert level == expected
    if judged != expected:
        assert notes


def test_parse_factors_overrides_and_validates():
    f = parse_factors("weak=0.3, core=1")
    assert f["weak"] == 0.3 and f["emerging"] == DEFAULT_FIT_FACTORS["emerging"]
    with pytest.raises(ValueError):
        parse_factors("unknown=0.5")
    with pytest.raises(ValueError):
        parse_factors("weak=1.5")


def test_mixture_keeps_merit_and_rescales_every_probability():
    cal = {"p_accept": 0.8, "ci_low": 0.6, "ci_high": 0.9, "p_single_shot": 0.7, "venue_accept_rate": 0.2,
           "positioning": {"tier_key": "strong_accept"}}
    out = apply_fit_to_calibration(cal, {"fit_factor": 0.25, "scope_reject_floor": SCOPE_REJECT_FLOOR})
    assert out["merit"]["p_accept"] == 0.8 and out["merit"]["positioning"] == {"tier_key": "strong_accept"}
    assert out["p_accept"] == pytest.approx(mix(0.8, 0.25))
    assert out["ci_low"] < out["p_accept"] < out["ci_high"]
    assert out["venue_accept_rate"] == 0.2
    assert cal["p_accept"] == 0.8  # input untouched


class FakeEvaluator:
    provider = "fake"
    model = "judge"

    def __init__(self, level="weak", strengths=None, bogus_id=True):
        self.calls = 0
        self.level = level
        self.strengths = strengths or {"Benchmarking LLM Agents": "partial", "Vulnerability of Language Models": "partial"}
        self.bogus_id = bogus_id

    def complete_json(self, system, user, **_):
        self.calls += 1
        if "search_phrases" in system:
            parsed = {"object_of_study": "vulnerability-introducing commit labels",
                      "search_phrases": ["vulnerability detection", "commit labels"]}
        else:
            ids = dict(re.findall(r"^(P\d\d) \[[^\]]*\] (.+?)(?: -- |$)", user, flags=re.M))
            cited = [{"id": pid, "strength": s, "why": "test"}
                     for pid, title in ids.items() for prefix, s in self.strengths.items() if title.startswith(prefix)]
            if self.bogus_id:
                cited.append({"id": "P99", "strength": "direct", "why": "not in the pool"})
            parsed = {"fit_level": self.level, "nominal_scope_match": False, "precedents": cited,
                      "rationale": "test rationale", "raise_fit": ["add a language-model evaluation"]}
        return EvalResponse(model=self.model, provider=self.provider, raw_text=json.dumps(parsed), parsed=parsed)


def _view():
    return candidate_view("When Vulnerability Labels Disagree", "We audit vulnerability-introducing commit labels.",
                          {"research_area": "JIT vulnerability prediction label validity"})


def test_run_venue_fit_validates_citations_clamps_and_caches(tmp_path):
    papers = load_venue_catalog("NOVENUE", max_year=2026, extra_paths=[_write_catalog(tmp_path)])
    ckpt = CheckpointStore(tmp_path / "cache.jsonl")
    ev = FakeEvaluator(level="established")
    fit = run_venue_fit(ev, venue="NOVENUE", candidate_view=_view(), catalog=papers,
                        scope_statement="Natural language processing.", ckpt=ckpt, runs=2)
    assert ev.calls == 3  # descriptor + two judge runs
    for run in fit["runs"]:
        assert run["direct_precedents"] == 0  # the bogus P99 citation is dropped
        assert run["partial_precedents"] == 2
        assert run["level"] == "emerging"  # 'established' is capped: no direct precedent
        assert run["reconcile_notes"]
    assert fit["fit_factor"] == pytest.approx(DEFAULT_FIT_FACTORS["emerging"])
    assert fit["runs_agree"] and fit["catalog_papers"] == 5
    again = run_venue_fit(ev, venue="NOVENUE", candidate_view=_view(), catalog=papers,
                          scope_statement="Natural language processing.", ckpt=CheckpointStore(tmp_path / "cache.jsonl"), runs=2)
    assert ev.calls == 3 and again["fit_factor"] == fit["fit_factor"]
    md = format_fit_markdown(fit, {"p_accept": 0.74})
    assert "Venue Fit (Scope)" in md and "| Accepted precedent |" in md and "add a language-model evaluation" in md
    assert "74.0%" in md


def test_scope_statement_from_yaml_and_fallback():
    assert "Computational linguistics" in venue_scope_statement("acl")
    assert "software testing" in venue_scope_statement("ISSTA").lower()
    assert "no scope statement" in venue_scope_statement("NOVENUE")


def test_issta_presets_are_available():
    papers = load_venue_catalog("ISSTA", max_year=2026)
    assert len(papers) > 300 and sum(bool(p.abstract) for p in papers) > 300


def test_apply_venue_fit_recomputes_positioning():
    cal = {"p_accept": 0.744, "ci_low": 0.44, "ci_high": 0.93, "p_oracle": 0.744, "oracle_ci_low": 0.44,
           "oracle_ci_high": 0.93, "p_single_shot": 0.571, "single_shot_ci_low": 0.375, "single_shot_ci_high": 0.756,
           "venue_accept_rate": 0.215, "positioning": {"tier_key": "strong_accept"},
           "positioning_inputs": {"fatal_flaw_severity": "minor", "champion_strength": "solid",
                                  "venue_noise_ratio": None, "venue_n_reviewers": None, "ai_noise_var": 0.8}}
    weak = cli._apply_venue_fit(cal, {"fit_factor": DEFAULT_FIT_FACTORS["weak"], "scope_reject_floor": SCOPE_REJECT_FLOOR}, 0.215)
    assert weak["positioning"]["tier_index"] < 4
    assert weak["merit"]["positioning"] == {"tier_key": "strong_accept"}
    core = cli._apply_venue_fit(cal, {"fit_factor": 1.0, "scope_reject_floor": SCOPE_REJECT_FLOOR}, 0.215)
    assert core["p_accept"] == pytest.approx(0.744)


def test_parsers_accept_scope_flags():
    parser = cli.build_parser()
    args = parser.parse_args(["evaluate", "--candidate", "x.pdf", "--venue", "ACL", "--venue-fit", "off",
                              "--scope-catalog", "a.jsonl", "--scope-catalog", "b.csv", "--scope-runs", "3"])
    assert args.venue_fit == "off" and args.scope_catalog == ["a.jsonl", "b.csv"] and args.scope_runs == 3
    args = parser.parse_args(["venue-fit", "--candidate", "x.pdf", "--venue", "ACL", "--year", "2027"])
    assert args.func is cli.cmd_venue_fit and args.scope_runs == 2


def test_pdf_note_reports_both_probabilities():
    from p_accept.pdf_report import venue_fit_note

    payload = {"venue_fit": {"fit_factor": 0.25, "fit_level_label": "Weak"},
               "calibration": {"p_accept": 0.1935, "merit": {"p_accept": 0.744}}}
    note = venue_fit_note(payload)
    assert "Weak" in note and "74.4%" in note and "19.4%" in note
    assert "74.4%" in venue_fit_note(payload, lang="zh")
    assert venue_fit_note({"calibration": {"p_accept": 0.5}}) == ""
