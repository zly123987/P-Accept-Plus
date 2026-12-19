"""Tests for P-Accept v4.1 blind retention, protocol guards, V/H isolation, Hodge/Stage C arbitration, and calibration."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

from p_accept import cli as cli_mod
from p_accept import ranking as ranking_mod
from p_accept.blind import RawPaper, blind_paper, blind_pdf_file
from p_accept.calibration import (
    PriorAdjustedCalibrator,
    check_calibration_support,
    compute_v41_toy_guard,
    compute_vh_contribution_features,
    fuse_v41_llrs,
    predict_v41_fused_with_ci,
)
from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse
from p_accept.evaluators.subagent import EXIT_SUBAGENT_PENDING, submit_subagent_results
from p_accept.pdf_report import build_report_html
from p_accept.protocol import validate_protocol_args, verify_frozen_prior_snapshot
from p_accept.ranking import _head_tail_excerpt, _stage_b_template_digest, hodge_decompose
from p_accept.rubric import V41_PROMPT_VERSION, reconcile_v41_fatal_flaw_severity


def _make_v41_pdf(path: Path, body: str, n_pages: int = 5) -> Path:
    doc = pymupdf.open()
    for i in range(n_pages):
        page = doc.new_page()
        txt = body if i == 0 else f"Section {i + 1}\nAnalysis block {i + 1}: {body.splitlines()[1] if len(body.splitlines()) > 1 else body}"
        page.insert_text((72, 72), txt, fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def _sample_v41_stage_a_payload(
    *,
    tag: str = "CAND",
    ctype: str = "strict_novelty_ruler",
    paradigm: str = "empirical",
    compute: str = "light_or_medium_compute",
) -> dict:
    return {
        "research_area": f"efficient systems ({tag})",
        "paper_core_claim": f"{tag} solves bandwidth bottlenecks using fused scheduling.",
        "routing_hypotheses": {
            "is_benchmark_paper": False,
            "contribution_type": ctype,
            "evidence_paradigm": paradigm,
            "compute_regime": compute,
            "rationale": "Factual hypothesis from core empirical measurements.",
            "overridable_with_evidence": True,
        },
        "prior_baseline_context": {
            "prior_intuition": "Static block eviction without runtime dispatch feedback.",
            "claimed_breakthrough_delta": f"{tag} reduces HBM stall traffic by 2.4x.",
        },
        "claims": [
            {
                "id": "C1",
                "statement": f"{tag} reduces memory traffic by 2.4x vs HBM baseline.",
                "scope": "7B and 14B models up to 128k tokens on PCIe Gen5.",
                "assumptions": ["Stationary KV sparsity distribution"],
                "dependencies": [],
                "source_spans": ["Sec. 4", "Table 1"],
            }
        ],
        "internal_counterfactual_comparisons": [
            {
                "claim_id": "C1",
                "baseline_type": "naive_one_line",
                "baseline_description": "Greedy FIFO eviction",
                "matched_constraints": "3.2 GB VRAM, 3 seeds, identical 128k eval",
                "metric": "throughput_tps",
                "baseline_value": "41.2",
                "proposed_value": "48.6",
                "net_delta_summary": "+18.0% (+7.4 tok/s) at equal VRAM",
                "pareto_axes": {
                    "quality_delta": "+0.2 pp",
                    "latency_log_ratio": "1.18x faster",
                    "compute_delta": "0.0%",
                    "memory_delta": "0.0 GB",
                    "robustness_delta": "+1.1 pp",
                    "voi_exclusion_note": "N/A",
                },
                "source_spans": ["Table 2"],
            }
        ],
        "assumption_perturbation_audit": {
            "applicable": True,
            "strictest_assumptions": ["Bounded request batch size <= 64"],
            "origin": "exogenous_reality",
            "relaxation_delta_vs_baseline": "Relaxing batch sync by 5% retains 98% speedup; FIFO baseline unchanged.",
            "boundary_scientific_value": "Exposes hardware HBM saturation boundary cleanly.",
        },
        "causal_replacement_ablations": [
            {
                "claim_id": "C1",
                "target": "fused feedback gate",
                "replacement_baseline": "static threshold gate",
                "equivalent_budget_preserved": "yes",
                "observed_delta": "latency 12.1 ms -> 28.9 ms when replaced",
                "status": "supported",
                "source_spans": ["Table 4"],
            }
        ],
        "hype_and_scope_alignment": [
            {
                "claim_in_abstract": "2.4x traffic reduction",
                "supported_scope": "Single-node 7B/14B models",
                "gap_evidence": "Multi-node scaling untested",
                "status": "scope_limited",
            }
        ],
        "technical_validity_audit": {
            "proof_and_logic_status": "Latency bounds verified cleanly in Sec 3.",
            "baseline_fairness_status": "Official FlashAttention-3 & vLLM tuned on equal compute.",
            "leakage_or_circularity_check": "None observed",
            "compute_and_artifact_status": "4x H100, public_repo",
            "evidence_gaps": [
                {
                    "claim_id": "C1",
                    "status": "scope_limited",
                    "causal_path": "Single-node testbed -> C1 interconnect generality",
                    "detail": "Multi-node NVLink scaling unverified in Sec 5.",
                    "source_spans": ["Sec. 5"],
                }
            ],
        },
        "visibility": {
            "body_truncated": False,
            "appendix_available": False,
            "appendix_included": False,
        },
    }


def test_v41_blind_wrapped_appendix_and_real_icml_recovery() -> None:
    text = (
        "1 Introduction\n"
        "We analyze tight certificate bounds on validation metrics.\n"
        "5.1 Main Asymptotic Behavior\n"
        "Full regularity derivations are deferred to\n"
        "Appendix\n"
        "F. Empirically we observe sharp finite-sample concentration.\n"
        "6 Conclusion\n"
        "The certificate stabilizes across all tested distribution shifts.\n"
        "References\n"
        "[1] Author A, Paper One, 2024.\n"
        "A Technical Proofs\n"
        "Theorem 2 (Upper Bound). Under Assumption 1, convergence holds in O(n^{-1/2}).\n"
    )
    paper = RawPaper(paper_id="WRAP1", title="Wrapped App Test", abstract="Abstract text.", raw_text=text)
    bp = blind_paper(paper, "Paper_01", max_body_chars=10000, preserve_technical_appendix=True)
    assert bp.audit_passed
    assert "6 Conclusion" in bp.blind_text
    assert "## Technical Appendix (Sanitized Proofs & Extended Results)" in bp.blind_text
    assert "Theorem 2 (Upper Bound)" in bp.blind_text
    assert "[1] Author A" not in bp.blind_text
    assert bp.visibility["body_truncated"] is False
    assert bp.visibility["appendix_chars_kept"] > 0

    ex = _head_tail_excerpt(bp.blind_text, head_chars=1800, tail_chars=700, preserve_technical_appendix=True)
    assert "## Technical Appendix (Sanitized Proofs & Extended Results)" in ex

    real_pdf = Path("/Users/admin/Desktop/Research/Unverified/Trial1/02_AUROC_Certificates/refs_ICML_2026/ICML2026_DUmWdZetqZ.pdf")
    if real_pdf.is_file():
        raw_real = blind_pdf_file(real_pdf, paper_id="DUmWdZetqZ")
        bp_real = blind_paper(raw_real, "Paper_02", max_body_chars=70000, preserve_technical_appendix=True)
        assert bp_real.audit_passed
        assert bp_real.visibility["body_chars_kept"] > 30000
        assert bp_real.visibility["appendix_chars_kept"] > 5000


def test_v41_protocol_ref_year_guard_and_frozen_prior_verification() -> None:
    future_args = type("Args", (), {
        "year": 2025, "ref_year": 2026, "k": 10, "permutations": 3, "pipeline": "v2",
        "ref_selection": "topic_matched", "no_vision": False, "joint_dims": False,
        "no_pairwise": False, "no_swap_pairwise": False, "model": "codex:gpt-6.2-sol",
    })()
    devs_future = validate_protocol_args(future_args)
    assert any("--ref-year 2026 > --year 2025" in d for d in devs_future)

    same_year_args = type("Args", (), {
        "year": 2025, "ref_year": 2025, "k": 10, "permutations": 3, "pipeline": "v2",
        "ref_selection": "topic_matched", "no_vision": False, "joint_dims": False,
        "no_pairwise": False, "no_swap_pairwise": False, "model": "codex:gpt-6.2-sol",
    })()
    assert not any("--ref-year" in d for d in validate_protocol_args(same_year_args))

    cutoff = 1700000000
    records = [
        {"paper_id": "ok_prior", "first_public_timestamp": cutoff - 1000, "title": "Unrelated Vision Tokenizer", "abstract": "Patch merging for vision transformers."},
        {"paper_id": "late_rec", "first_public_timestamp": cutoff + 100, "title": "Prior Art", "abstract": "Post cutoff paper."},
        {"paper_id": "leak_rec", "first_public_timestamp": cutoff - 500, "title": "Graph Bandwidth Optimizer", "abstract": "Dynamic eviction for sparse LLMs"},
    ]
    accepted, rejected = verify_frozen_prior_snapshot(
        records,
        cutoff_ts=cutoff,
        candidate_title="Graph Bandwidth Optimizer",
        candidate_abstract="Dynamic eviction for sparse LLMs",
    )
    assert [r["paper_id"] for r in accepted] == ["ok_prior"]
    assert "late_rec:post_cutoff" in rejected
    assert any(r.startswith("leak_rec:candidate_similarity") for r in rejected)


def test_v41_stage_b_cache_bust_and_physical_vh_channel_isolation(monkeypatch) -> None:
    d_base = _stage_b_template_digest(V41_PROMPT_VERSION, "novelty")
    monkeypatch.setitem(ranking_mod.DIM_RUBRICS, "novelty", ranking_mod.DIM_RUBRICS["novelty"] + " EXTRA")
    d_rubric = _stage_b_template_digest(V41_PROMPT_VERSION, "novelty")
    assert d_rubric != d_base

    class _MockV41(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=_sample_v41_stage_a_payload())

    dos = extract_dossier(
        "CAND_ISO",
        "Blind manuscript text.",
        _MockV41(),
        prompt_version=V41_PROMPT_VERSION,
        visibility_override={"body_chars_kept": 1200, "body_chars_raw": 1200, "body_truncated": False, "appendix_chars_kept": 0},
    )
    v_txt = dos.render_for_comparison("Paper_01", aspect="novelty")
    assert "Prior Baseline Consensus:" in v_txt
    assert "Internal Counterfactual Deltas vs B*" in v_txt
    assert "Tracked Evidence Gaps" not in v_txt
    assert "Multi-node NVLink scaling unverified" not in v_txt

    h_txt = dos.render_for_comparison("Paper_01", aspect="methodology")
    assert "Tracked Evidence Gaps" in h_txt
    assert "Cost Locus & Scenario Proportionality:" in h_txt
    assert "Multi-node NVLink scaling unverified" in h_txt
    assert "Cost Locus & Scenario Proportionality:" not in v_txt

    from p_accept.rubric import V41_PROMPT_FILENAMES, load_v41_prompt_text, render_v41_stage_a_prompts

    a_sys, a_usr = render_v41_stage_a_prompts("Test $\\frac{\\gamma}{2}$ and {paper_text}.", use_vision=True)
    assert "same-constraint" in a_sys.lower() and "diagnostic controls" in a_sys.lower()
    assert "non-real-time/one-off/high-assurance" in a_sys.lower() and "proofs of concept" in a_sys.lower()
    assert "Test $\\frac{\\gamma}{2}$ and {paper_text}." in a_usr
    for key in V41_PROMPT_FILENAMES:
        assert len(load_v41_prompt_text(key)) > 1000


def test_v41_hodge_decomposition_and_stage_b_cycles() -> None:
    cardinal = hodge_decompose([(0, 1, 1.0), (1, 2, 1.0), (0, 2, 2.0)], 3)
    assert cardinal["curl_energy_ratio"] < 1e-9 and cardinal["condorcet_3cycles"] == 0

    binary_trans = hodge_decompose([(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)], 3)
    assert abs(binary_trans["curl_energy_ratio"] - (1.0 / 9.0)) < 1e-4 and binary_trans["condorcet_3cycles"] == 0

    cyc = hodge_decompose([(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)], 3)
    assert abs(cyc["curl_energy_ratio"] - 1.0) < 1e-9
    assert cyc["grad_energy_ratio"] < 1e-9 and cyc["condorcet_3cycles"] == 1


def test_v41_calibration_vh_antitoy_support_and_conflict() -> None:
    cal_lw = PriorAdjustedCalibrator.load(cli_mod.DEFAULT_WEIGHTS_V41_LW_JSON)
    cal_pw = PriorAdjustedCalibrator.load(cli_mod.DEFAULT_WEIGHTS_V41_PW_JSON)

    toy = {
        "r_overall": 0.80, "r_novelty": 0.10, "r_methodology": 1.00,
        "r_experiments": 1.00, "r_veto_resistance": 1.00, "pl_margin": 1.00,
    }
    real = {
        "r_overall": 0.65, "r_novelty": 0.80, "r_methodology": 0.60,
        "r_experiments": 0.60, "r_veto_resistance": 0.60, "pl_margin": 0.60,
    }
    res_toy = predict_v41_fused_with_ci(
        cal_lw, cal_pw, toy, {"pw_win_rate": 1.0}, venue_accept_rate=0.317,
        venue_noise_ratio=3.15, venue_n_reviewers=3.7, seed=42,
    )
    res_real = predict_v41_fused_with_ci(
        cal_lw, cal_pw, real, {"pw_win_rate": 0.67}, venue_accept_rate=0.317,
        venue_noise_ratio=3.15, venue_n_reviewers=3.7, seed=42,
    )
    assert res_toy["toy_guard_factor"] < 0.5
    assert res_real["p_accept"] > res_toy["p_accept"]
    assert res_real["expected_scientific_contribution"] > res_toy["expected_scientific_contribution"]

    vh_corner = compute_vh_contribution_features({
        "r_overall": 1.0, "r_novelty": 0.99, "r_methodology": 0.99,
        "r_experiments": 0.99, "pl_margin": 3.92,
    })
    warns = check_calibration_support(vh_corner, (cal_lw.metadata or {}).get("feature_support"))
    assert len(warns) == 1 and "pl_margin=3.920" in warns[0]

    clean_res = predict_v41_fused_with_ci(
        cal_lw, cal_pw, real, {"pw_win_rate": 0.67}, venue_accept_rate=0.317,
        swap_consistency_rate=1.0, cycle_diagnostics={"overall": {"condorcet_3cycles": 0}}, seed=42,
    )
    conf_res = predict_v41_fused_with_ci(
        cal_lw, cal_pw, real, {"pw_win_rate": 0.00}, venue_accept_rate=0.317,
        swap_consistency_rate=0.33, cycle_diagnostics={"overall": {"condorcet_3cycles": 2}}, seed=42,
    )
    assert (conf_res["ci_high"] - conf_res["ci_low"]) > (clean_res["ci_high"] - clean_res["ci_low"])
    assert conf_res["conflict_diagnostics"]["ci_inflation_factor"] > 1.2


def _make_v41_cohort(tmp_path: Path) -> tuple[Path, Path]:
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir(exist_ok=True)
    cand_pdf = _make_v41_pdf(tmp_path / "cand.pdf", "Candidate Paper\nCAND_HBM_TOK sparse quantization kernel\n")
    for i in range(10):
        _make_v41_pdf(refs_dir / f"peer_{i:02d}.pdf", f"Peer {i}\nPEER_TOK_{i:02d} sparse quantization kernel method\n")
    return cand_pdf, refs_dir


def test_v41_cli_e2e_triggered_isolated_c_mock(tmp_path: Path, monkeypatch) -> None:
    cand_pdf, refs_dir = _make_v41_cohort(tmp_path)

    parser = cli_mod.build_parser()

    class _V41EscalatingMock(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            if "Evidence-Bound Manuscript Defender" in system_prompt:
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={
                        "resolutions": [{"charge_id": "Q1", "verification_status": "supported", "evidence_span": "Table 2", "affected_claims": ["C1"], "resolution_note": "Proven on real hardware."}],
                        "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                    },
                )
            if "Blind Evidence Prosecutor" in system_prompt:
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "trivial_vs_naive_baseline", "manuscript_span": "Sec 2", "challenge": "Check baseline."}]},
                )
            if "[Paper_A]" in user_prompt:
                cand_in_prompt = "CAND_HBM_TOK" in user_prompt
                cand_first = cand_in_prompt and (
                    "PEER_TOK_" not in user_prompt or user_prompt.index("CAND_HBM_TOK") < user_prompt.index("PEER_TOK_")
                )
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={
                        "value_comparison": "A introduces new kernel coupling." if cand_first else "B introduces new kernel coupling.",
                        "credibility_comparison": "Both verify claims cleanly.",
                        "routing_override_note": "No override needed.",
                        "winner": ("A" if (cand_first or not cand_in_prompt) else "B"),
                        "verdict_reason": "Clear winner on value and verification.",
                    },
                )
            if "routing_hypotheses" in user_prompt or "MANUSCRIPT TEXT:" in user_prompt:
                m_peer = re.search(r"PEER_TOK_(\d+)", user_prompt)
                tag = "CAND" if "CAND_HBM_TOK" in user_prompt else f"PEER_{int(m_peer.group(1)) if m_peer else 9:02d}"
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=_sample_v41_stage_a_payload(tag=tag))

            is_val_channel = "Internal Counterfactual Deltas vs B*" in user_prompt and "Tracked Evidence Gaps" not in user_prompt
            blocks = []
            for chunk in user_prompt.split("[Paper_")[1:]:
                aid = "Paper_" + chunk[:2]
                if "CAND" in chunk:
                    sc = 100 if is_val_channel else 45
                elif (m_p := re.search(r"PEER_(\d+)", chunk)):
                    sc = 80 - int(m_p.group(1))
                else:
                    sc = 10
                blocks.append((aid, sc))
            order = [a for a, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
            out = {"ranking": order}
            if "OVERALL MERIT" in user_prompt:
                out["brief_rationales"] = {order[0]: "Top ranked peer."}
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=out)

    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, **kw: _V41EscalatingMock())
    out_mock = tmp_path / "mock_v41.md"
    mock_argv = [
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--no-oral",
        "--venue", "ICLR", "--year", "2026", "--ref-year", "2025", "--k", "10", "--permutations", "3",
        "--token-mode", "standard", "--prompt-version", "v4_1", "--model", "mock:gpt-6.2-sol", "--no-cache", "--no-pdf", "--out", str(out_mock),
    ]
    assert cli_mod.cmd_evaluate(parser.parse_args(mock_argv)) == 0
    mock_payload = json.loads(out_mock.with_suffix(".json").read_text(encoding="utf-8"))
    assert mock_payload["prompt_version"] == "v4_1"
    assert mock_payload["pairwise"]["escalated"] is True
    assert any("value_credibility_gap" in r for r in mock_payload["pairwise"]["escalation_reasons"])
    assert "diagnostic_edge" in mock_payload["pairwise"]["cycle_diagnostics"]
    assert mock_payload["pairwise"]["pw_win_rate"] == pytest.approx(1.0)
    assert "expected_scientific_contribution" in mock_payload["calibration"]
    md_txt = out_mock.read_text(encoding="utf-8")
    assert "Stage A Factual Skeleton Audit (`v4_1`)" in md_txt
    assert "+18.0% (+7.4 tok/s) at equal VRAM" in md_txt
    assert "Context-Isolated 3-Step Arbitration" in md_txt


def test_v41_cli_e2e_host_subagent_conflict_escalation(tmp_path: Path) -> None:
    cand_pdf, refs_dir = _make_v41_cohort(tmp_path)
    parser = cli_mod.build_parser()

    sub_dir = tmp_path / "sub_v41"
    ckpt_sub = tmp_path / "sub_v41.jsonl"
    out_sub = tmp_path / "sub_v41.md"
    sub_argv = [
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--no-oral",
        "--venue", "ICLR", "--year", "2026", "--ref-year", "2025", "--k", "10", "--permutations", "3",
        "--token-mode", "standard", "--prompt-version", "v4_1", "--model", "host:subagent",
        "--subagent-dir", str(sub_dir), "--checkpoint", str(ckpt_sub), "--no-pdf", "--out", str(out_sub),
    ]

    assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == EXIT_SUBAGENT_PENDING
    b1 = json.loads((sub_dir / "tasks.json").read_text(encoding="utf-8"))
    assert b1["stage"] == "stage_a_v41" and len(b1["tasks"]) == 11
    r1 = {}
    for t in b1["tasks"]:
        up = t["user_prompt"]
        m_peer = re.search(r"PEER_TOK_(\d+)", up)
        tag = "CAND" if "CAND_HBM_TOK" in up else f"PEER_{int(m_peer.group(1)) if m_peer else 9:02d}"
        r1[t["cache_key"]] = _sample_v41_stage_a_payload(tag=tag)
    (tmp_path / "r1.json").write_text(json.dumps(r1), encoding="utf-8")
    assert submit_subagent_results(sub_dir / "tasks.json", tmp_path / "r1.json") == 11

    assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == EXIT_SUBAGENT_PENDING
    b2 = json.loads((sub_dir / "tasks.json").read_text(encoding="utf-8"))
    assert b2["stage"] == "stage_b" and len(b2["tasks"]) == 18
    r2 = {}
    for t in b2["tasks"]:
        blocks = []
        for chunk in t["user_prompt"].split("[Paper_")[1:]:
            aid = "Paper_" + chunk[:2]
            is_cred = t["record_template"].get("dim") == "credibility"
            cand_sc = 20 if is_cred else 100
            sc = cand_sc if "CAND" in chunk else (80 - int(re.search(r"PEER_(\d+)", chunk).group(1)) if re.search(r"PEER_(\d+)", chunk).group(1) else 10)
            blocks.append((aid, sc))
        order = [a for a, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
        ans = {"ranking": order}
        if t["record_template"].get("dim") == "overall":
            ans["brief_rationales"] = {order[0]: "Strongest."}
        r2[t["cache_key"]] = ans
    (tmp_path / "r2.json").write_text(json.dumps(r2), encoding="utf-8")
    assert submit_subagent_results(sub_dir / "tasks.json", tmp_path / "r2.json") == 18

    for expected_stage, expected_count in [("stage_c_isolated_pd", 4), ("stage_c_isolated_pd", 4), ("stage_c", 6), ("stage_c", 2)]:
        assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == EXIT_SUBAGENT_PENDING
        b = json.loads((sub_dir / "tasks.json").read_text(encoding="utf-8"))
        assert b["stage"] == expected_stage and len(b["tasks"]) == expected_count
        resp = {}
        for t in b["tasks"]:
            st = t["stage"]
            if st == "stage_c_prosecutor":
                resp[t["cache_key"]] = {"charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "trivial_vs_naive_baseline", "manuscript_span": "Sec 1", "challenge": "Check scope."}]}
            elif st == "stage_c_defender":
                resp[t["cache_key"]] = {
                    "resolutions": [{"charge_id": "Q1", "verification_status": "supported", "evidence_span": "Sec 4", "affected_claims": ["C1"], "resolution_note": "Proven."}],
                    "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                }
            else:
                up = t["user_prompt"]
                cand_first = ("CAND_HBM_TOK" in up) and ("PEER_TOK_" not in up or up.index("CAND_HBM_TOK") < up.index("PEER_TOK_"))
                resp[t["cache_key"]] = {
                    "value_comparison": "A leads value." if cand_first else "B leads value.",
                    "credibility_comparison": "A verified." if cand_first else "B verified.",
                    "routing_override_note": "None.",
                    "winner": "A" if cand_first else "B",
                    "verdict_reason": "Stronger candidate.",
                }
        rp = tmp_path / f"resp_{expected_stage}_{expected_count}.json"
        rp.write_text(json.dumps(resp), encoding="utf-8")
        assert submit_subagent_results(sub_dir / "tasks.json", rp) == expected_count

    assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == 0
    sub_payload = json.loads(out_sub.with_suffix(".json").read_text(encoding="utf-8"))
    html_sub = build_report_html(sub_payload)
    assert sub_payload["prompt_version"] == "v4_1" and len(html_sub) > 500


def test_v41_ieee_subsection_and_wrapped_appendix_prose_guards() -> None:
    """IEEE main-body lettered subsections before References & wrapped prose must not split Main Body."""
    from p_accept.blind import compute_equalized_cohort_budget

    ieee_text = (
        "1. Introduction\nWe study distributed inference with strict latency bounds.\n"
        "IV. Experiments\nResults span four workloads.\n"
        "A. Experimental Setup\nWe use 8 GPUs and identical batch schedules across all baselines.\n"
        "B. Main Results\nTable 1 shows consistent 2.1x speedup across benchmarks.\n"
        "V. Conclusion\nSummary of findings.\n"
        "References\n[1] Doe et al., 2023.\n"
        "A. Technical Proofs\nTheorem 1. Convergence holds under bounded variance.\n"
    )
    bp = blind_paper(
        RawPaper(paper_id="IEEE1", title="Dist Paper", abstract="Short abs.", raw_text=ieee_text),
        "Paper_01",
        max_body_chars=10000,
        preserve_technical_appendix=True,
    )
    assert "A. Experimental Setup" in bp.blind_text.split("## Technical Appendix")[0]
    assert "## Technical Appendix" in bp.blind_text
    assert "Theorem 1" in bp.blind_text.split("## Technical Appendix")[1]
    assert "[1] Doe" not in bp.blind_text

    # Wrapped prose like "in\nAppendix B.1." and "in\nAppendix G. For example, ..." must be ignored
    wrapped_text = (
        "1. Introduction\n" + ("Main content sentence with details. " * 25) + "\n"
        "4. Analysis\nRegularity derivations are given in\nAppendix B.1.\nMore details appear in\n"
        "Appendix G. For example, we sweep hyper-parameters across five regimes.\n"
        "5. Conclusion\nFinal takeaway holds globally.\n"
        "References\n[1] Smith 2022.\n"
        "Appendix A: Additional Experimental Tables\nTable 9 reports extended numbers.\n"
    )
    bp_wrap = blind_paper(
        RawPaper(paper_id="WRAP2", title="Wrap Case", abstract="Abs.", raw_text=wrapped_text),
        "Paper_02",
        max_body_chars=12000,
        preserve_technical_appendix=True,
    )
    main_sec, app_sec = bp_wrap.blind_text.split("## Technical Appendix")
    assert "Appendix B.1." in main_sec
    assert "Appendix G. For example," in main_sec
    assert "Table 9 reports extended numbers" in app_sec
    assert bp_wrap.visibility["mid_sentence_guard_triggered"] is True

    # Cohort budget with preserve_technical_appendix=True respects body_chars_raw headroom
    refs_no_app = [
        RawPaper(paper_id=f"R{i}", title=f"T{i}", abstract="Abs", raw_text="1. Intro\n" + ("w " * 18000))
        for i in range(5)
    ]
    eff_c, _ = compute_equalized_cohort_budget(refs_no_app, max_body_chars=70000, preserve_technical_appendix=True)
    assert eff_c >= 44000


def test_v41_main_body_first_budget_and_excerpt_priority() -> None:
    """Appending Technical Appendix never steals budget from an untruncated Main Body."""
    main_body = "1. Intro\n" + ("Method result sentence. " * 200)  # ~4800 chars
    app_body = "\nReferences\n[1] Ref.\nAppendix A: Extra\n" + ("Extra proof detail. " * 250)  # ~5000 chars
    bp = blind_paper(
        RawPaper(paper_id="MBF1", title="Main Body First", abstract="Short abs.", raw_text=main_body + app_body),
        "Paper_01",
        max_body_chars=6000,
        preserve_technical_appendix=True,
    )
    assert bp.visibility["body_truncated"] is False
    assert bp.visibility["body_chars_kept"] == bp.visibility["body_chars_raw"]

    # Stage C _head_tail_excerpt obeys Main-Body-First and hard total budget
    ex = _head_tail_excerpt(bp.blind_text, head_chars=2400, tail_chars=1200, preserve_technical_appendix=True)
    assert len(ex) <= 3600
    assert "[... middle text omitted" in ex
    assert "## Technical Appendix" not in ex


def test_v41_value_channel_completeness_impact_and_dossier_isolation() -> None:
    """V-channel preserves P1[6+], matched_constraints, P2b, supported_scope, and gap impact."""
    from p_accept.dossier import TechnicalDossier
    from p_accept.rubric import validate_v41_defender_payload, validate_v41_stage_a_payload, v41_to_dossier

    p = _sample_v41_stage_a_payload()
    p["internal_counterfactual_comparisons"] = [
        {
            "claim_id": "C1",
            "baseline_type": "strong_prior",
            "baseline_description": f"Prior_{i}",
            "matched_constraints": "Equal compute on 4 tasks",
            "metric": "Score",
            "baseline_value": "70",
            "proposed_value": f"{71 + i}",
            "net_delta_summary": f"+{1 + i}.0",
            "pareto_axes": {"quality_delta": f"+{1 + i}.0", "latency_log_ratio": "N/A", "compute_delta": "N/A", "memory_delta": "N/A", "robustness_delta": "N/A", "voi_exclusion_note": "N/A"},
            "source_spans": [f"Table {i + 1}"],
        }
        for i in range(6)
    ] + [
        {
            "claim_id": "C1",
            "baseline_type": "naive_one_line",
            "baseline_description": "Simple 1-line threshold",
            "matched_constraints": "Frozen binary small subset",
            "metric": "AUROC",
            "baseline_value": "0.800",
            "proposed_value": "0.801",
            "net_delta_summary": "+0.10 pp",
            "pareto_axes": {"quality_delta": "+0.10 pp", "latency_log_ratio": "N/A", "compute_delta": "N/A", "memory_delta": "N/A", "robustness_delta": "N/A", "voi_exclusion_note": "N/A"},
            "source_spans": ["Table 7"],
        }
    ]
    p["hype_and_scope_alignment"][0]["supported_scope"] = "Evaluated only on frozen small binary benchmarks."
    p["technical_validity_audit"]["evidence_gaps"] = [
        {
            "claim_id": "C1",
            "status": "contradicted",
            "impact": "localized_caveat",
            "causal_path": "Transfer sweep -> Sec 5.4",
            "detail": "Secondary cross-architecture transfer needed re-tuning one threshold.",
            "source_spans": ["Sec 5.4"],
        },
        {
            "claim_id": "C1",
            "status": "unobservable",
            "impact": "none",
            "causal_path": "Truncated table",
            "detail": "Appendix Table 9 omitted.",
            "source_spans": ["App B"],
        },
    ]
    val = validate_v41_stage_a_payload(p)
    dos_dict = v41_to_dossier(val)
    assert dos_dict["fatal_flaw_severity"] == "minor"

    dos = TechnicalDossier(paper_key="P1", model="m", dossier=dos_dict)
    v_txt = dos.render_for_comparison("Paper_01", aspect="novelty")
    assert "Simple 1-line threshold" in v_txt
    assert "Frozen binary small subset" in v_txt
    assert "Natural-Regime Relaxation Behavior (P2b)" in v_txt
    assert "Evaluated only on frozen small binary benchmarks." in v_txt
    assert "Secondary cross-architecture transfer" not in v_txt

    brief = dos.render_v41_stage_c_brief(stage_c_truncated=True)
    assert "Simple 1-line threshold" in brief
    assert "LOCALIZED_CAVEAT" in brief.upper()
    assert "stage_c_truncated=True" in brief

    # Pure unobservable -> severity "none"; thesis_fatal -> "fatal"
    p_unobs = _sample_v41_stage_a_payload()
    p_unobs["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "unobservable", "causal_path": "Trunc", "detail": "Omitted table.", "source_spans": ["Sec 5"]}
    ]
    assert v41_to_dossier(validate_v41_stage_a_payload(p_unobs))["fatal_flaw_severity"] == "none"

    p_fatal = _sample_v41_stage_a_payload()
    p_fatal["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "contradicted", "impact": "thesis_fatal", "causal_path": "Leakage", "detail": "Test labels leaked.", "source_spans": ["Sec 4"]}
    ]
    assert v41_to_dossier(validate_v41_stage_a_payload(p_fatal))["fatal_flaw_severity"] == "fatal"

    # Defender impact validation rejects unknown impact values
    with pytest.raises(ValueError, match="impact"):
        validate_v41_defender_payload(
            {"resolutions": [{"charge_id": "Q1", "verification_status": "contradicted", "impact": "bogus", "evidence_span": "Sec 2", "affected_claims": ["C1"], "resolution_note": "No."}]}
        )


def test_v41_stage_c_brief_cache_resolutions_reasons_and_subagent_dups(tmp_path: Path) -> None:
    """C1 hashes brief, forwards >6 Defender resolutions by impact, logs AB/BA reasons, and rejects dups."""
    assert "soft routing" in ranking_mod.RANKING_V41_OVERALL_SUFFIX.lower()
    assert "locked" not in ranking_mod.RANKING_V41_DIM_SUFFIX.lower()

    from p_accept.evaluators.base import CheckpointStore

    calls: list[tuple[str, str]] = []

    class _StageCInspectMock(BaseOfflineEvaluator):
        provider = "mock"
        model = "m1"

        def complete_json(self, sys_p: str, usr_p: str, **_kw):
            calls.append((sys_p, usr_p))
            if "Blind Evidence Prosecutor" in sys_p:
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text="{}",
                    parsed={
                        "charges": [
                            {"charge_id": f"Q{i}", "claim_id": "C1", "charge_type": "hype_overreach", "manuscript_span": f"Sec {i}", "challenge": f"Check {i}."}
                            for i in range(1, 8)
                        ]
                    },
                )
            if "Evidence-Bound Manuscript Defender" in sys_p:
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text="{}",
                    parsed={
                        "resolutions": [
                            {
                                "charge_id": f"Q{i}",
                                "verification_status": "contradicted" if i == 7 else "supported",
                                "impact": "thesis_fatal" if i == 7 else "none",
                                "evidence_span": f"Sec {i}",
                                "affected_claims": ["C1"],
                                "resolution_note": f"Finding {i}.",
                            }
                            for i in range(1, 8)
                        ],
                        "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                    },
                )
            # Position-biased Judge to trigger TIE and verify both AB/BA reasons are kept
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "value_comparison": "V",
                    "credibility_comparison": "H",
                    "routing_override_note": "None.",
                    "winner": "A",
                    "verdict_reason": "Paper_A slot won because order.",
                },
            )

    ckpt = CheckpointStore(tmp_path / "ckpt.sqlite")
    pw_res = ranking_mod.run_direct_pairwise_verification(
        "CAND",
        "## Abstract\nCand.",
        [("REF1", "## Abstract\nRef.")],
        _StageCInspectMock(),
        checkpoint=ckpt,
        prompt_version=V41_PROMPT_VERSION,
        bidirectional=True,
        v41_brief_map={"CAND": "Brief v1", "REF1": "Ref v1"},
        isolated_v41_arbitration=True,
    )
    assert pw_res.anchor_details[0]["outcome"] == "TIE"
    assert pw_res.anchor_details[0]["winner_ab"] == "A" and pw_res.anchor_details[0]["winner_ba"] == "A"
    assert "A-first:" in pw_res.anchor_details[0]["verdict_reason"] and "B-first:" in pw_res.anchor_details[0]["verdict_reason"]
    # Defender Q7 (thesis_fatal) sorted first and NOT dropped by [:6]
    judge_user_prompts = [u for s, u in calls if "Head-to-Head Adjudication" in s]
    assert judge_user_prompts and "[CONTRADICTED | thesis_fatal] `Q7`" in judge_user_prompts[0]

    # Updating brief_map MUST bust Prosecutor checkpoint cache
    n_pros_before = sum(1 for s, _ in calls if "Blind Evidence Prosecutor" in s)
    ranking_mod.run_direct_pairwise_verification(
        "CAND",
        "## Abstract\nCand.",
        [("REF1", "## Abstract\nRef.")],
        _StageCInspectMock(),
        checkpoint=ckpt,
        prompt_version=V41_PROMPT_VERSION,
        bidirectional=True,
        v41_brief_map={"CAND": "Brief v2 updated", "REF1": "Ref v1"},
        isolated_v41_arbitration=True,
    )
    n_pros_after = sum(1 for s, _ in calls if "Blind Evidence Prosecutor" in s)
    assert n_pros_after == n_pros_before + 1

    # Duplicate subagent keys rejected
    tp = tmp_path / "t.json"
    rp = tmp_path / "r.json"
    tp.write_text(json.dumps({"checkpoint_path": str(tmp_path / "c2.sqlite"), "tasks": [{"task_id": "t01", "cache_key": "ck1", "stage": "stage_a"}]}))
    rp.write_text(json.dumps([{"task_id": "t01", "response": {"ok": 1}}, {"task_id": "t01", "response": {"ok": 2}}]))
    with pytest.raises(ValueError, match="Duplicate subagent"):
        submit_subagent_results(tp, rp)


def test_v41_stratified_anchors_exact_ci_and_pre_escalation_skip(tmp_path: Path, monkeypatch) -> None:
    """Stratified 3-anchor estimator is unbiased, CI covers true q >= 1-alpha, and pre-Stage-C escalation skips redundant judge."""
    import itertools

    ordered = [f"P{i:02d}" for i in range(1, 11)]
    bmap = {k: f"Text {k}" for k in ordered}
    anchors, sizes = ranking_mod.select_stratified_pairwise_anchors(ordered, bmap, n_anchors=3, seed=7)
    assert sizes == [3, 4, 3] and len(anchors) == 3
    assert anchors[0][0] in ordered[:3] and anchors[1][0] in ordered[3:7] and anchors[2][0] in ordered[7:]

    # Exact finite-population unbiasedness over all 3*4*3 = 36 possible stratified draws
    pop = [1.0, 0.5, 1.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0]
    true_q = sum(pop) / 10.0
    s0, s1, s2 = pop[:3], pop[3:7], pop[7:10]
    q_hats = [
        ranking_mod.summarize_stage_c([u0, u1, u2], 10, stratum_sizes=[3, 4, 3])["q_hat"]
        for u0 in s0 for u1 in s1 for u2 in s2
    ]
    assert abs(sum(q_hats) / len(q_hats) - true_q) < 1e-12

    # Finite-population exact stratified CI achieves >= 1-alpha=0.90 coverage across arbitrary populations
    for test_pop in (
        [1, 1, 1, 1, 0, 0, 1, 0, 0, 0],
        [1, 0.5, 0, 1, 0.5, 0, 0, 0.5, 0, 0],
    ):
        tq = sum(test_pop) / 10.0
        covered = 0
        draws = list(itertools.product(test_pop[:3], test_pop[3:7], test_pop[7:10]))
        for dvec in draws:
            ci = ranking_mod.exact_stratified_ci(dvec, [3, 4, 3], alpha=0.10)
            if ci["ci_low"] - 1e-12 <= tq <= ci["ci_high"] + 1e-12:
                covered += 1
        assert covered / len(draws) >= 0.90 - 1e-12

    # Also verify run_comparative_ranking strips candidate 0 before computing ref_mean_ranks_overall
    class _StageBMock(BaseOfflineEvaluator):
        provider, model = "mock", "m1"

        def complete_json(self, sys_p: str, usr_p: str, **_kw):
            ids = re.findall(r"^### \[(Paper_\d+)\]", usr_p, flags=re.M)
            # Candidate is Paper_01 in perm 0? Put CAND first so all peers follow CAND
            cand = [aid for aid in ids if "(CAND)" in usr_p.split(f"### [{aid}]")[1].split("### [")[0].split("INDEPENDENT SINGLE-ASPECT")[0]]
            rest = [x for x in ids if x not in cand]
            order = cand + rest
            out = {"ranking": order}
            if "OVERALL MERIT" in usr_p:
                out["brief_rationales"] = {order[0]: "Best overall."}
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=out)

    from p_accept.dossier import TechnicalDossier
    from p_accept.rubric import validate_v41_stage_a_payload, v41_to_dossier

    cand_dos = TechnicalDossier(paper_key="CAND", model="mock:m1", dossier=v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag="CAND"))))
    ref_doses = [
        TechnicalDossier(paper_key=f"PEER_{i:02d}", model="mock:m1", dossier=v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag=f"PEER_{i:02d}"))))
        for i in range(10)
    ]
    rk_res = ranking_mod.run_comparative_ranking(
        cand_dos, ref_doses, _StageBMock(), n_permutations=2, prompt_version=V41_PROMPT_VERSION, independent_dims=True
    )
    assert all(1.0 <= v <= 10.0 for v in rk_res.ref_mean_ranks_overall.values())
    assert len(rk_res.ref_ordered_keys) == 10

    # Pre-Stage-C deterministic escalation saves 6 redundant un-isolated Judge calls
    cand_pdf, refs_dir = _make_v41_cohort(tmp_path)
    judge_calls = {"pros": 0, "def": 0, "judge": 0}

    class _PreEscMock(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"

        def complete_json(self, sys_p: str, usr_p: str, **_kw):
            if "Evidence-Bound Manuscript Defender" in sys_p:
                judge_calls["def"] += 1
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={
                        "resolutions": [{"charge_id": "Q1", "verification_status": "supported", "impact": "none", "evidence_span": "Table 2", "affected_claims": ["C1"], "resolution_note": "Checked."}],
                        "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                    },
                )
            if "Blind Evidence Prosecutor" in sys_p:
                judge_calls["pros"] += 1
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 3", "challenge": "Check."}]},
                )
            if "[Paper_A]" in usr_p:
                judge_calls["judge"] += 1
                cand_in = "CAND_HBM_TOK" in usr_p
                cand_first = cand_in and ("PEER_TOK_" not in usr_p or usr_p.index("CAND_HBM_TOK") < usr_p.index("PEER_TOK_"))
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"value_comparison": "V", "credibility_comparison": "H", "routing_override_note": "None.", "winner": ("A" if (cand_first or not cand_in) else "B"), "verdict_reason": "Winner clearly ahead."},
                )
            if "routing_hypotheses" in usr_p or "MANUSCRIPT TEXT:" in usr_p:
                m_peer = re.search(r"PEER_TOK_(\d+)", usr_p)
                tag = "CAND" if "CAND_HBM_TOK" in usr_p else f"PEER_{int(m_peer.group(1)) if m_peer else 9:02d}"
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=_sample_v41_stage_a_payload(tag=tag))
            is_val = "Internal Counterfactual Deltas vs B*" in usr_p and "Tracked Evidence Gaps" not in usr_p
            blocks = []
            for chunk in usr_p.split("[Paper_")[1:]:
                aid = "Paper_" + chunk[:2]
                if "CAND" in chunk:
                    sc = 100 if is_val else 45
                elif (m_p := re.search(r"PEER_(\d+)", chunk)):
                    sc = 80 - int(m_p.group(1))
                else:
                    sc = 10
                blocks.append((aid, sc))
            order = [a for a, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
            out = {"ranking": order}
            if "OVERALL MERIT" in usr_p:
                out["brief_rationales"] = {order[0]: "Top ranked peer."}
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=out)

    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, **_kw: _PreEscMock())
    monkeypatch.setattr(cli_mod, "lookup_venue_params", lambda *_a, **_kw: (0.25, 2.5, 3.0))
    out = tmp_path / "pre_esc.md"
    parser = cli_mod.build_parser()
    assert cli_mod.cmd_evaluate(
        parser.parse_args([
            "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--no-oral",
            "--venue", "ICML", "--year", "2026", "--ref-year", "2025", "--k", "10", "--permutations", "3",
            "--token-mode", "standard", "--prompt-version", "v4_1", "--model", "mock:gpt-6.2-sol", "--no-cache", "--no-pdf", "--out", str(out),
        ])
    ) == 0
    # 3 anchors * 2 directions + 1*2 diagnostic triangle = 8 isolated Judge calls (NO 6 redundant pre-escalation calls)
    assert judge_calls["pros"] == 4 and judge_calls["def"] == 4 and judge_calls["judge"] == 8


def test_presets_award_and_featured_floor(tmp_path: Path, monkeypatch) -> None:
    """Featured tier ('award', 'oral', 'spotlight') floor prevents 10/10 poster skew when relevant featured peers exist."""
    import gzip
    from p_accept import presets

    papers = [
        {"id": f"pos_{i}", "title": f"Neural graph diffusion model {i}", "area": "diffusion graphs", "tier": "poster", "pdf_url": f"https://ex.org/pos_{i}.pdf"}
        for i in range(15)
    ] + [
        {"id": "aw_1", "title": "Diffusion model theoretical convergence bound", "area": "diffusion", "tier": "award", "pdf_url": "https://ex.org/aw_1.pdf"},
        {"id": "sp_1", "title": "Graph diffusion scaling properties", "area": "graphs", "tier": "spotlight", "pdf_url": "https://ex.org/sp_1.pdf"},
    ]
    cat_dir = tmp_path / "presets"
    cat_dir.mkdir(parents=True)
    slug = "icml_2025"
    with gzip.open(cat_dir / f"{slug}.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(papers, gz)
    (cat_dir / "manifest.json").write_text(
        json.dumps({"presets": [{"slug": slug, "venue": "ICML", "year": 2025, "filename": f"{slug}.json.gz", "count": len(papers)}]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("P_ACCEPT_PRESETS_DIR", str(cat_dir))

    preset, matches = presets.search_preset_peers("neural graph diffusion scaling", "ICML", ref_year=2025, top_k=10, balanced_tiers=True)
    assert preset is not None and len(matches) == 10
    feat_tiers = [p["tier"] for p in matches if p["tier"] in presets._FEATURED_TIERS]
    assert len(feat_tiers) >= 2 and "award" in feat_tiers

    # Verify download_preset_peers prioritizes those featured matches even when posters score higher
    pdf_bytes = Path(tmp_path / "dummy.pdf")
    _make_v41_pdf(pdf_bytes, "1. Introduction\n" + ("Method details. " * 80), n_pages=6)
    raw_pdf = pdf_bytes.read_bytes()
    monkeypatch.setattr(presets, "_read_url", lambda _url, _to: raw_pdf)
    monkeypatch.setattr(presets, "min_pages_for_venue", lambda _v: 4)

    _, wide_matches = presets.search_preset_peers("neural graph diffusion scaling", "ICML", ref_year=2025, top_k=15, balanced_tiers=True)
    res = presets.download_preset_peers(preset, wide_matches, k=10, cache_dir=tmp_path / "cache")
    dl_tiers = [r["tier"] for r in res["fetched_records"]]
    assert len(dl_tiers) == 10
    assert sum(t in presets._FEATURED_TIERS for t in dl_tiers) >= 2


def test_v41_severity_invariant_dedup_and_defender_reconciliation() -> None:
    """Only verified contradicted+thesis_fatal is fatal; unsupported clamps, dups dedup, and Defender reconciles safely."""
    from p_accept.rubric import validate_v41_defender_payload, validate_v41_stage_a_payload, v41_to_dossier

    p = _sample_v41_stage_a_payload()
    p["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "unsupported", "impact": "thesis_fatal", "causal_path": "Ablation", "detail": "Secondary ablation missing.", "source_spans": ["Sec 5"]},
        {"claim_id": "C1", "status": "unsupported", "impact": "thesis_fatal", "causal_path": "Ablation", "detail": "Secondary ablation missing.", "source_spans": ["Sec 5"]},
        {"claim_id": "C1", "status": "scope_limited", "impact": "thesis_fatal", "causal_path": "Subset", "detail": "Tested on subset.", "source_spans": ["Sec 5"]},
    ]
    dos = v41_to_dossier(validate_v41_stage_a_payload(p))
    # Unsupported/scope_limited + thesis_fatal clamp to localized_caveat -> minor, never fatal
    assert dos["fatal_flaw_severity"] == "minor"
    for g in dos["technical_validity_audit"]["evidence_gaps"]:
        assert g["impact"] == "localized_caveat"

    # Undetermined contradiction caps at major (not fatal), and duplicate undetermined unsupported stays minor
    p_dup = _sample_v41_stage_a_payload()
    p_dup["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "unsupported", "causal_path": "P1", "detail": "Control missing.", "source_spans": ["Sec 4"]},
        {"claim_id": "C1", "status": "unsupported", "causal_path": "P1", "detail": "Control missing.", "source_spans": ["Sec 4"]},
    ]
    assert v41_to_dossier(validate_v41_stage_a_payload(p_dup))["fatal_flaw_severity"] == "minor"

    p_und_contra = _sample_v41_stage_a_payload()
    p_und_contra["technical_validity_audit"]["evidence_gaps"] = [
        {"claim_id": "C1", "status": "contradicted", "causal_path": "Math", "detail": "Aux constant unproved.", "source_spans": ["App A"]},
    ]
    assert v41_to_dossier(validate_v41_stage_a_payload(p_und_contra))["fatal_flaw_severity"] == "major"

    # Unique charge_id check and unsupported clamp in Defender payload
    with pytest.raises(ValueError, match="duplicate"):
        validate_v41_defender_payload(
            {
                "resolutions": [
                    {"charge_id": "Q1", "verification_status": "supported", "impact": "none", "evidence_span": "T1", "affected_claims": ["C1"], "resolution_note": "Ok."},
                    {"charge_id": "Q1", "verification_status": "supported", "impact": "none", "evidence_span": "T1", "affected_claims": ["C1"], "resolution_note": "Dup."},
                ]
            }
        )

    def_payload = validate_v41_defender_payload(
        {
            "resolutions": [
                {"charge_id": "Q1", "verification_status": "unsupported", "impact": "thesis_fatal", "evidence_span": "Sec 4", "affected_claims": ["C1"], "resolution_note": "Extra sweep omitted."}
            ]
        }
    )
    assert def_payload["resolutions"][0]["impact"] == "localized_caveat"

    # Candidate isolation: peer fatal never contaminates candidate; candidate verified contradiction escalates without mutating Stage A dict
    base_sev = dos["fatal_flaw_severity"]
    anchor_only = {"ANCHOR_1": [{"charge_id": "Q1", "verification_status": "contradicted", "impact": "thesis_fatal", "evidence_span": "Sec 2", "affected_claims": ["C1"], "resolution_note": "Broken anchor."}]}
    sev_iso, _ = reconcile_v41_fatal_flaw_severity(dos, anchor_only, paper_key="CAND")
    assert sev_iso == base_sev == "minor"
    cand_fatal = {"CAND": [{"charge_id": "Q2", "verification_status": "contradicted", "impact": "thesis_fatal", "evidence_span": "Sec 3", "affected_claims": ["C1"], "resolution_note": "Leaked labels."}]}
    sev_up, reason_up = reconcile_v41_fatal_flaw_severity(dos, cand_fatal, paper_key="CAND")
    assert sev_up == "fatal" and "Leaked labels" in reason_up
    assert dos["fatal_flaw_severity"] == "minor"


def test_v41_physical_aspect_isolation_and_balanced_selection(tmp_path: Path) -> None:
    """Stage B aspect renders must isolate all 5 dimensions, preserve strong_prior/supported items, and update visibility on cache hits."""
    from p_accept.evaluators.base import CheckpointStore
    from p_accept.rubric import validate_v41_stage_a_payload, v41_to_dossier

    p = _sample_v41_stage_a_payload(tag="ISO")
    p["novelty_lenses"] = {
        "problem_necessity_and_consequence": "Targets genuine system bandwidth limit.",
        "paradigm_and_structural_coupling": "Couples cache eviction with runtime scheduling.",
        "pre_paper_insight_and_cross_synthesis": "Breaks static policy trade-off before this paper.",
        "stress_frontier_vs_sandbox": "Tested up to 128k contexts under tail skew.",
    }
    p["technical_validity_audit"]["clarity_and_spec_status"] = "Full pseudocode and exact KV kernel params."
    p["internal_counterfactual_comparisons"] = [
        {
            "claim_id": "C1", "baseline_type": "naive_one_line", "baseline_description": f"Naive_{i}",
            "matched_constraints": f"Constraint_{i}", "metric": "TPS", "baseline_value": "10", "proposed_value": "99",
            "net_delta_summary": f"+990%_{i}", "pareto_axes": {"quality_delta": "+990%", "latency_log_ratio": "N/A", "compute_delta": "N/A", "memory_delta": "N/A", "robustness_delta": "N/A", "voi_exclusion_note": "N/A"},
            "source_spans": ["Table 1"],
        }
        for i in range(12)
    ] + [
        {
            "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": "StrongSOTA",
            "matched_constraints": "Equal VRAM 32GB", "metric": "TPS", "baseline_value": "80", "proposed_value": "99",
            "net_delta_summary": "+23.8%", "pareto_axes": {"quality_delta": "+1.0 pp", "latency_log_ratio": "N/A", "compute_delta": "N/A", "memory_delta": "N/A", "robustness_delta": "N/A", "voi_exclusion_note": "N/A"},
            "source_spans": ["Table 2"],
        }
    ]
    p["causal_replacement_ablations"] = [
        {
            "claim_id": "C1", "target": f"Neg_{i}", "replacement_baseline": "Base", "equivalent_budget_preserved": "yes",
            "observed_delta": "0", "status": "unsupported", "source_spans": ["Sec 4"],
        }
        for i in range(8)
    ] + [
        {
            "claim_id": "C1", "target": "CoreSupportedGate", "replacement_baseline": "StaticGate", "equivalent_budget_preserved": "yes",
            "observed_delta": "+14.2 TPS", "status": "supported", "source_spans": ["Table 5"],
        }
    ]
    dos = TechnicalDossier(paper_key="ISO1", model="mock:m", dossier=v41_to_dossier(validate_v41_stage_a_payload(p)))
    views = {d: dos.render_for_comparison("Paper_01", aspect=d) for d in ("novelty", "methodology", "experiments", "clarity", "veto_resistance")}
    assert len(set(views.values())) == 5
    # strong_prior must not be truncated behind 12 naive_one_line entries
    assert "StrongSOTA" in views["novelty"]
    assert "Human Multi-Angle Novelty Lenses" in views["novelty"]
    # experiments must strip Pareto delta spin while keeping match constraints and supported P3
    assert "+990%_0" not in views["experiments"]
    assert "Prior Baseline Consensus:" not in views["experiments"]
    assert "CoreSupportedGate" in views["experiments"]
    # clarity renders clarity specs without headline delta hype
    assert "Full pseudocode and exact KV kernel params." in views["clarity"]
    assert "+990%_0" not in views["clarity"]

    # Cache hit reapplies fresh visibility_override without reusing stale flags
    ckpt = CheckpointStore(tmp_path / "dos_vis.sqlite")

    class _MockVis(BaseOfflineEvaluator):
        provider, model = "mock", "m"
        def complete_json(self, sys_p, usr_p, **kw):
            return EvalResponse(model="m", provider="mock", raw_text="{}", parsed=_sample_v41_stage_a_payload(tag="VIS"))

    extract_dossier("V1", "Blind text.", _MockVis(), checkpoint=ckpt, prompt_version=V41_PROMPT_VERSION, visibility_override={"body_truncated": False})
    d2 = extract_dossier("V1", "Blind text.", _MockVis(), checkpoint=ckpt, prompt_version=V41_PROMPT_VERSION, visibility_override={"body_truncated": True, "appendix_included": True})
    assert d2.dossier["visibility"]["body_truncated"] is True and d2.dossier["visibility"]["appendix_included"] is True


def test_v41_weighted_pl_joint_dims_guard_and_stage_c_hardening(tmp_path: Path) -> None:
    """Weighted PL honors priority order, joint_dims is forbidden under v4_1, and Stage C marks omitted appendices + persists Defender."""
    from p_accept.evaluators.base import CheckpointStore
    from p_accept.rubric import validate_v41_stage_a_payload, v41_to_dossier

    w = ranking_mod.V41_PL_DIM_WEIGHTS
    assert w["novelty"] > w["overall"] > w["methodology"] > w["experiments"] > w["clarity"] > w["veto_resistance"]

    # Preference inversion test: A leads novelty (idx 0), B leads other dims (idx 1)
    r_a_first = [0, 1, 2]
    r_b_first = [1, 0, 2]
    th_weighted = ranking_mod.fit_plackett_luce(
        [r_a_first, r_b_first, r_b_first], 3, weights=[0.60, 0.20, 0.20]
    )
    assert th_weighted[0] > th_weighted[1]
    with pytest.raises(ValueError, match="length"):
        ranking_mod.fit_plackett_luce([r_a_first], 3, weights=[1.0, 1.0])
    with pytest.raises(ValueError, match="non-negative"):
        ranking_mod.fit_plackett_luce([r_a_first], 3, weights=[-0.5])

    bad_args = type("Args", (), {
        "year": 2026, "ref_year": 2025, "k": 10, "permutations": 3, "pipeline": "v2",
        "ref_selection": "topic_matched", "no_vision": False, "joint_dims": True, "prompt_version": "v4_1",
        "no_pairwise": False, "no_swap_pairwise": False, "model": "codex:gpt-6.2-sol",
    })()
    assert any("--joint-dims" in d for d in validate_protocol_args(bad_args))

    d_c = TechnicalDossier("CAND", "mock:m", v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag="CAND"))))
    d_r = TechnicalDossier("REF1", "mock:m", v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag="REF1"))))

    class _DummyEv(BaseOfflineEvaluator):
        provider, model = "mock", "m"
        def complete_json(self, *args, **kwargs):
            raise RuntimeError("Should not run")

    with pytest.raises(ValueError, match="independent_dims=True"):
        ranking_mod.run_comparative_ranking(d_c, [d_r], _DummyEv(), prompt_version=V41_PROMPT_VERSION, independent_dims=False)

    # Appendix omission marker when main body leaves <200 chars for appendix
    long_main = "## 1 Introduction\n" + ("Main text sentence. " * 200)
    full_txt = f"{long_main}\n\n## Technical Appendix (Sanitized Proofs & Extended Results)\n" + ("Proof details. " * 80)
    ex = _head_tail_excerpt(full_txt, head_chars=2000, tail_chars=1000, preserve_technical_appendix=True)
    assert "[... technical appendix omitted for Stage C budget ...]" in ex

    # Stage C persists defender_by_paper across aggregate_pairwise_results and feeds neutral CLAIMS & VISIBILITY CONTEXT
    def_prompts: list[str] = []

    class _MockStageC(BaseOfflineEvaluator):
        provider, model = "mock", "m"
        def complete_json(self, sys_p, usr_p, **_kw):
            if "Blind Evidence Prosecutor" in sys_p:
                return EvalResponse(model="m", provider="mock", raw_text="{}", parsed={"charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 2", "challenge": "Check."}]})
            if "Evidence-Bound Manuscript Defender" in sys_p:
                def_prompts.append(usr_p)
                return EvalResponse(model="m", provider="mock", raw_text="{}", parsed={
                    "resolutions": [{"charge_id": "Q1", "verification_status": "supported", "impact": "none", "evidence_span": "Table 1", "affected_claims": ["C1"], "resolution_note": "Verified."}],
                    "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                })
            return EvalResponse(model="m", provider="mock", raw_text="{}", parsed={"value_comparison": "V", "credibility_comparison": "H", "routing_override_note": "None", "winner": "A", "verdict_reason": "A better."})

    ckpt = CheckpointStore(tmp_path / "c_def.sqlite")
    pw = ranking_mod.run_direct_pairwise_verification(
        "CAND", full_txt, [("REF1", full_txt)], _MockStageC(), checkpoint=ckpt, prompt_version=V41_PROMPT_VERSION,
        bidirectional=True, v41_brief_map={"CAND": "B1", "REF1": "B2"},
        v41_claims_context_map={
            "CAND": "- Manuscript Visibility: body_truncated=False, appendix_available=True, appendix_included=True\n- Operational Claims: Claim C1 neutral",
            "REF1": "- Manuscript Visibility: body_truncated=False, appendix_available=True, appendix_included=True\n- Operational Claims: Ref C1 neutral",
        },
        isolated_v41_arbitration=True,
    )
    assert "CAND" in pw.defender_by_paper and pw.defender_by_paper["CAND"][0]["verification_status"] == "supported"
    assert any("CLAIMS & VISIBILITY CONTEXT:" in dp and "Claim C1 neutral" in dp for dp in def_prompts)
    # Long truncated Stage C excerpt (when candidate exceeds 42k) injects stage_c_truncated=True into C2 context too
    very_long = "## 1 Introduction\n" + ("Main text sentence. " * 2600)
    def_prompts.clear()
    ranking_mod.run_direct_pairwise_verification(
        "CAND_TRUNC", very_long, [("REF1", very_long)], _MockStageC(), checkpoint=ckpt, prompt_version=V41_PROMPT_VERSION,
        bidirectional=False, v41_brief_map={"CAND_TRUNC": "B1", "REF1": "B2"},
        v41_claims_context_map={
            "CAND_TRUNC": "- Manuscript Visibility: body_truncated=False, appendix_available=False, appendix_included=False\n- Operational Claims: Claim C1",
            "REF1": "- Manuscript Visibility: body_truncated=False, appendix_available=False, appendix_included=False\n- Operational Claims: Ref C1",
        },
        isolated_v41_arbitration=True,
    )
    assert def_prompts and all("stage_c_truncated=True" in dp for dp in def_prompts)
    agg = ranking_mod.aggregate_pairwise_results([pw, pw])
    assert "CAND" in agg.defender_by_paper


def test_v41_hermite_toy_guard_continuity_and_mc_propagation() -> None:
    """Hermite scissor toy_guard is continuous at thresholds and strictly damps high-H low-V Safe-Toys."""
    assert compute_v41_toy_guard(0.55, 0.99) == pytest.approx(1.0)
    assert compute_v41_toy_guard(0.70, 1.00) == pytest.approx(1.0)
    assert compute_v41_toy_guard(0.20, 0.40) == pytest.approx(1.0)  # r_H - r_V = 0.20 <= 0.25
    g_mid = compute_v41_toy_guard(0.37, 0.954)
    assert 0.25 < g_mid < 0.65
    # Borderline smoothness around r_V = 0.55
    assert compute_v41_toy_guard(0.5499, 1.0) > 0.9999

    # Continuity at raw_fused = 0 and suppression of One_Order-like scissor case vs intact real paper
    lf_pos, lp_eff, g_oo = fuse_v41_llrs(0.8, 1.2, r_V=0.37, r_H=0.954, alpha_pw_eff=0.35)
    assert g_oo == pytest.approx(g_mid)
    assert lp_eff < 1.2 and lf_pos < 0.8 * 0.65 + 1.2 * 0.35
    lf_neg, lp_neg_eff, _ = fuse_v41_llrs(-1.0, -0.8, r_V=0.20, r_H=0.95, alpha_pw_eff=0.35)
    assert lp_neg_eff == pytest.approx(-0.8) and lf_neg < 0.0

    # MC propagation across independent V/H noise near the guard transition stays finite and ordered
    cal_lw = PriorAdjustedCalibrator.load(cli_mod.DEFAULT_WEIGHTS_V41_LW_JSON)
    cal_pw = PriorAdjustedCalibrator.load(cli_mod.DEFAULT_WEIGHTS_V41_PW_JSON)
    oo_feat = {"r_overall": 0.65, "r_novelty": 0.37, "r_methodology": 0.93, "r_experiments": 1.0, "r_veto_resistance": 0.93, "pl_margin": 1.80}
    res_oo = predict_v41_fused_with_ci(cal_lw, cal_pw, oo_feat, {"pw_win_rate": 1.0}, venue_accept_rate=0.269, venue_noise_ratio=2.85, venue_n_reviewers=3.5, n_mc=300, seed=42)
    assert 0.0 < res_oo["ci_low"] <= res_oo["ci_high"] < 1.0
    assert res_oo["toy_guard_factor"] < 0.5


def test_v41_cli_always_runs_full_3step_stage_c_even_without_conflict(tmp_path: Path, monkeypatch) -> None:
    """Even with zero V/H gap and 100% swap consistency, p-accept evaluate runs full C1->C2->C3 + triangle."""
    cand_pdf, refs_dir = _make_v41_cohort(tmp_path)
    calls = {"pros": 0, "def": 0, "judge": 0}

    class _NoConflictMock(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"

        def complete_json(self, sys_p: str, usr_p: str, **_kw):
            if "Evidence-Bound Manuscript Defender" in sys_p:
                calls["def"] += 1
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={
                        "resolutions": [{"charge_id": "Q1", "verification_status": "supported", "impact": "none", "evidence_span": "Table 1", "affected_claims": ["C1"], "resolution_note": "Verified."}],
                        "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                    },
                )
            if "Blind Evidence Prosecutor" in sys_p:
                calls["pros"] += 1
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 2", "challenge": "Check baseline."}]},
                )
            if "[Paper_A]" in usr_p:
                calls["judge"] += 1
                cand_in = "CAND_HBM_TOK" in usr_p
                cand_first = cand_in and ("PEER_TOK_" not in usr_p or usr_p.index("CAND_HBM_TOK") < usr_p.index("PEER_TOK_"))
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"value_comparison": "V", "credibility_comparison": "H", "routing_override_note": "None.", "winner": ("A" if (cand_first or not cand_in) else "B"), "verdict_reason": "Consistent."},
                )
            if "routing_hypotheses" in usr_p or "MANUSCRIPT TEXT:" in usr_p:
                m_peer = re.search(r"PEER_TOK_(\d+)", usr_p)
                tag = "CAND" if "CAND_HBM_TOK" in usr_p else f"PEER_{int(m_peer.group(1)) if m_peer else 9:02d}"
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=_sample_v41_stage_a_payload(tag=tag))
            blocks = []
            for chunk in usr_p.split("[Paper_")[1:]:
                aid = "Paper_" + chunk[:2]
                if "CAND" in chunk:
                    sc = 76
                elif (m_p := re.search(r"PEER_(\d+)", chunk)):
                    sc = 85 - 2 * int(m_p.group(1))
                else:
                    sc = 10
                blocks.append((aid, sc))
            order = [a for a, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
            out = {"ranking": order}
            if "OVERALL MERIT" in usr_p:
                out["brief_rationales"] = {order[0]: "Top peer."}
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=out)

    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, **_kw: _NoConflictMock())
    monkeypatch.setattr(cli_mod, "lookup_venue_params", lambda *_a, **_kw: (0.25, 2.5, 3.0))
    parser = cli_mod.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate", "--candidate", str(cand_pdf), "--venue", "ICML", "--no-escalate-c"])
    out = tmp_path / "full_c.md"
    assert cli_mod.cmd_evaluate(
        parser.parse_args([
            "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--no-oral",
            "--venue", "ICML", "--year", "2026", "--ref-year", "2025", "--k", "10", "--permutations", "3",
            "--token-mode", "standard", "--model", "mock:gpt-6.2-sol", "--no-cache", "--no-pdf", "--out", str(out),
        ])
    ) == 0
    payload = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["prompt_version"] == "v4_1"
    assert payload["pairwise"]["escalated"] is True
    assert "v41_full_3step_arbitration" in payload["pairwise"]["escalation_reasons"]
    assert any("stage_b_c_disagreement" in r for r in payload["pairwise"]["escalation_reasons"])
    assert "diagnostic_edge" in payload["pairwise"]["cycle_diagnostics"]
    assert calls == {"pros": 4, "def": 4, "judge": 8}


def test_v41_hardening_prefixed_appendix_drop_defender_completeness_and_calibrator_guard(tmp_path: Path) -> None:
    """Verify prefixed non-technical appendices drop, Defender covers Prosecutor charges, and legacy calibrators block."""
    from p_accept.blind import split_body_and_technical_appendix
    from p_accept.evaluators.base import CheckpointStore

    body_text = (
        "1 Introduction\nMethod summary.\n" + ("Main text paragraph.\n" * 60)
        + "\nReferences\n[1] Prior work.\n"
        + "\nAppendix A. Author Contributions\nJane Doe wrote code.\n"
        + "\nAppendix B: Acknowledgments\nFunded by Grant 123.\n"
        + "\nAppendix: Funding\nSecret lab grant.\n"
        + "\nAppendix C. Proof of Theorem 1\nLet x > 0.\n"
    )
    _main_b, tech_app, _ = split_body_and_technical_appendix(body_text)
    assert "Jane Doe" not in tech_app
    assert "Grant 123" not in tech_app
    assert "Secret lab grant" not in tech_app
    assert "Proof of Theorem 1" in tech_app

    class _DroppingDefenderEval(BaseOfflineEvaluator):
        provider, model = "mock", "m1"

        def complete_json(self, sys_p: str, usr_p: str, **_kw):
            if "Blind Evidence Prosecutor" in sys_p:
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 2", "challenge": "Missing."}]},
                )
            if "Evidence-Bound Manuscript Defender" in sys_p:
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"resolutions": [], "routing_override": {"override": False}},
                )
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed={})

    with pytest.raises(ValueError, match="omitted resolution"):
        ranking_mod.run_direct_pairwise_verification(
            "CAND", "Main text", [("REF1", "Ref text")], _DroppingDefenderEval(),
            checkpoint=CheckpointStore(tmp_path / "drop_def.sqlite"),
            prompt_version=V41_PROMPT_VERSION, isolated_v41_arbitration=True,
        )

    cand_pdf, refs_dir = _make_v41_cohort(tmp_path)
    parser = cli_mod.build_parser()
    legacy_w = Path(__file__).resolve().parents[1] / "configs" / "calibration_weights_v4_ruler_lw.json"
    assert cli_mod.cmd_evaluate(
        parser.parse_args([
            "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--venue", "ICML",
            "--weights", str(legacy_w), "--no-pdf", "--no-cache",
        ])
    ) == 2
    assert cli_mod.cmd_evaluate(
        parser.parse_args([
            "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--venue", "ICML",
            "--joint-dims", "--allow-nonstandard-protocol", "test", "--no-pdf", "--no-cache",
        ])
    ) == 2


def test_v41_skip_joint_prerender_and_kv_prefix_warmup(tmp_path: Path, monkeypatch) -> None:
    """v4_1 skips unused joint dossiers_block pre-rendering and warms Stage A/C3 KV prefixes when enabled."""
    from p_accept.rubric import validate_v41_stage_a_payload, v41_to_dossier

    d_c = TechnicalDossier("CAND", "mock:m", v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag="CAND"))))
    d_r1 = TechnicalDossier("REF1", "mock:m", v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag="REF1"))))
    d_r2 = TechnicalDossier("REF2", "mock:m", v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag="REF2"))))

    render_aspects: list[str | None] = []
    orig_render = TechnicalDossier.render_for_comparison

    def _spy_render(self, anon_id: str, *, aspect: str | None = None) -> str:
        render_aspects.append(aspect)
        return orig_render(self, anon_id, aspect=aspect)

    monkeypatch.setattr(TechnicalDossier, "render_for_comparison", _spy_render)

    class _KvMockEval(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"
        supports_kv_cache = True

        def __init__(self) -> None:
            self.c3_first_slots: list[str] = []

        def complete_json(self, sys_p: str, usr_p: str, **_kw):
            if "[Paper_A]" in usr_p:
                slot_a = usr_p.split("[Paper_A Manuscript Excerpt]")[1].split("[Paper_B]")[0]
                self.c3_first_slots.append("CAND" if "CAND_TEXT" in slot_a else "REF")
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={
                        "value_comparison": "V", "credibility_comparison": "H",
                        "routing_override_note": "None", "winner": "A", "verdict_reason": "A ahead.",
                    },
                )
            ids = re.findall(r"^### \[(Paper_\d+)\]", usr_p, flags=re.M)
            out = {"ranking": ids}
            if "OVERALL MERIT" in usr_p:
                out["brief_rationales"] = {ids[0]: "Top."}
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=out)

    ev = _KvMockEval()
    rk = ranking_mod.run_comparative_ranking(
        d_c, [d_r1, d_r2], ev, n_permutations=2, prompt_version=V41_PROMPT_VERSION,
        independent_dims=True, workers=3, active_dims=ranking_mod.V41_CORE_DIMENSIONS,
    )
    assert set(rk.dim_percentiles) == set(ranking_mod.V41_CORE_DIMENSIONS)
    # None (joint block) must NEVER be rendered for v4_1 + independent_dims; only per-aspect renders run
    # Core 4 dims (novelty, methodology, experiments, overall) * 2 perms * 3 papers
    assert render_aspects.count(None) == 0
    assert render_aspects.count("overall") == 2 * 3

    pw = ranking_mod.run_direct_pairwise_verification(
        "CAND", "CAND_TEXT", [("REF1", "REF1_TEXT"), ("REF2", "REF2_TEXT")],
        ev, prompt_version=V41_PROMPT_VERSION, bidirectional=True, workers=4,
        isolated_v41_arbitration=False, diagnostic_triangle=False,
    )
    assert ev.c3_first_slots[0] == "CAND"
    assert pw.anchor_details[0]["winner_ab"] == "A" and pw.anchor_details[0]["winner_ba"] == "A"
    assert pw.anchor_details[0]["outcome"] == "TIE"


def test_v41_save_and_min_modes_e2e_and_cross_validation(tmp_path: Path, monkeypatch) -> None:
    """Verify save/min token modes, host:subagent batching, Stage 2, and directional cross-validation vs standard."""
    cand_pdf, refs_dir = _make_v41_cohort(tmp_path)
    monkeypatch.setattr(cli_mod, "lookup_venue_params", lambda *_a, **_kw: (0.25, 2.5, 3.0))

    class _CrossValEval(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"

        def __init__(self, *, cand_strong: bool = True) -> None:
            self.cand_strong = cand_strong
            self.stage_a = 0
            self.stage_b = 0
            self.c1 = 0
            self.c2 = 0
            self.c3 = 0
            self.c1_targets: list[str] = []
            self.stage_a_order: list[str] = []
            self.stage_b_dims: list[str] = []

        def complete_json(self, sys_p: str, usr_p: str, **_kw):
            if "Blind Evidence Prosecutor" in sys_p:
                self.c1 += 1
                self.c1_targets.append("CAND" if "CAND_HBM_TOK" in usr_p else "PEER")
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 2", "challenge": "Check."}]},
                )
            if "Evidence-Bound Manuscript Defender" in sys_p:
                self.c2 += 1
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={
                        "resolutions": [{"charge_id": "Q1", "verification_status": "supported" if self.cand_strong else "contradicted", "impact": "none" if self.cand_strong else "thesis_fatal", "evidence_span": "Table 1", "affected_claims": ["C1"], "resolution_note": "Checked."}],
                        "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                    },
                )
            if "[Paper_A]" in usr_p:
                self.c3 += 1
                txt_a = usr_p.split("[Paper_A Manuscript Excerpt]")[1].split("[Paper_B]")[0]
                cand_a = "CAND_HBM_TOK" in txt_a
                win = ("A" if cand_a else "B") if self.cand_strong else ("B" if cand_a else "A")
                return EvalResponse(
                    model=self.model, provider=self.provider, raw_text="{}",
                    parsed={"value_comparison": "V", "credibility_comparison": "H", "routing_override_note": "None.", "winner": win, "verdict_reason": "Consistent."},
                )
            if "routing_hypotheses" in usr_p or "MANUSCRIPT TEXT:" in usr_p:
                self.stage_a += 1
                m_peer = re.search(r"PEER_TOK_(\d+)", usr_p)
                tag = "CAND" if "CAND_HBM_TOK" in usr_p else f"PEER_{int(m_peer.group(1)) if m_peer else 9:02d}"
                self.stage_a_order.append(tag)
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=_sample_v41_stage_a_payload(tag=tag))
            self.stage_b += 1
            if "OVERALL MERIT" in usr_p:
                self.stage_b_dims.append("overall")
            elif (m_dim := re.search(r"on `([a-z_]+)` ONLY", usr_p)):
                self.stage_b_dims.append(m_dim.group(1))
            blocks = []
            for chunk in usr_p.split("[Paper_")[1:]:
                aid = "Paper_" + chunk[:2]
                if "CAND" in chunk:
                    sc = 95 if self.cand_strong else 5
                elif (m_p := re.search(r"PEER_(\d+)", chunk)):
                    sc = 80 - 2 * int(m_p.group(1))
                else:
                    sc = 10
                blocks.append((aid, sc))
            order = [a for a, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
            out = {"ranking": order}
            if "OVERALL MERIT" in usr_p:
                out["brief_rationales"] = {order[0]: "Top peer."}
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=out)

    parser = cli_mod.build_parser()
    # Cross-validate standard vs save vs min for both strong and weak candidates
    results_by_mode: dict[tuple[str, str], dict] = {}
    for cand_label, cand_strong in (("strong", True), ("weak", False)):
        for mode in ("standard", "save", "min"):
            ev = _CrossValEval(cand_strong=cand_strong)
            monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, _e=ev, **_kw: _e)
            out_p = tmp_path / f"{cand_label}_{mode}.md"
            rc = cli_mod.cmd_evaluate(
                parser.parse_args([
                    "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--no-oral",
                    "--venue", "ICML", "--year", "2026", "--ref-year", "2025", "--token-mode", mode,
                    "--model", "mock:gpt-6.2-sol", "--no-cache", "--no-pdf", "--out", str(out_p),
                    "--venue-fit", "off",  # stage-call counts below cover Stages A-C only
                ])
            )
            assert rc == 0
            payload = json.loads(out_p.with_suffix(".json").read_text(encoding="utf-8"))
            results_by_mode[(cand_label, mode)] = payload
            if mode == "standard":
                assert (ev.stage_a, ev.stage_b, ev.c1, ev.c2, ev.c3) == (11, 18, 4, 4, 8)
                assert ev.stage_a_order[0] == "CAND"
                assert "diagnostic_edge" in payload["pairwise"]["cycle_diagnostics"]
                assert payload["protocol_audit"]["compliant"] is True
                assert list(payload["ranking"]["dim_percentiles"]) == list(ranking_mod.DIMENSIONS_V2)
            elif mode == "save":
                from collections import Counter

                assert (ev.stage_a, ev.stage_b, ev.c1, ev.c2, ev.c3) == (11, 6, 1, 1, 6)
                assert Counter(ev.stage_b_dims) == {
                    "overall": 1, "novelty": 1, "methodology": 1, "experiments": 1, "clarity": 1, "veto_resistance": 1
                }
                assert ev.stage_a_order[0] == "CAND"
                assert ev.c1_targets == ["CAND"]
                assert payload["pairwise"]["cycle_diagnostics"] == {}
                assert payload["protocol_audit"]["compliant"] is True
                assert payload["protocol_audit"]["token_mode"] == "save"
                assert payload["protocol_audit"]["permutations"] == 1
                assert list(payload["ranking"]["dim_percentiles"]) == list(ranking_mod.DIMENSIONS_V2)
                assert payload["ranking"]["n_permutations"] == 1
                assert payload["protocol_audit"]["k_refs"] == 10
            else:
                from collections import Counter

                assert (ev.stage_a, ev.stage_b, ev.c1, ev.c2, ev.c3) == (7, 6, 1, 1, 6)
                assert Counter(ev.stage_b_dims) == {
                    "overall": 1, "novelty": 1, "methodology": 1, "experiments": 1, "clarity": 1, "veto_resistance": 1
                }
                assert ev.stage_a_order[0] == "CAND"
                assert ev.c1_targets == ["CAND"]
                assert payload["pairwise"]["cycle_diagnostics"] == {}
                assert payload["pairwise"]["stratum_sizes"] == [2, 2, 2]
                assert payload["protocol_audit"]["token_mode"] == "min"
                assert payload["protocol_audit"]["permutations"] == 1
                assert payload["protocol_audit"]["k_refs"] == 6
                assert list(payload["ranking"]["dim_percentiles"]) == list(ranking_mod.DIMENSIONS_V2)
                assert payload["ranking"]["n_permutations"] == 1

            html_txt = build_report_html(payload)
            assert len(html_txt) > 500
            if not cand_strong:
                assert payload["dossier"]["fatal_flaw_severity"] == "fatal"

        # Strong candidate strictly beats weak candidate in all 3 modes
        assert results_by_mode[(cand_label, "standard")]["calibration"]["p_accept"] > 0.0
    for mode in ("standard", "save", "min"):
        assert results_by_mode[("strong", mode)]["calibration"]["p_accept"] > results_by_mode[("weak", mode)]["calibration"]["p_accept"] + 0.30
        assert results_by_mode[("strong", mode)]["calibration"]["expected_scientific_contribution"] > 0.70

    # Verify default CLI (omitting --token-mode and --permutations) uses save mode with M=1
    from collections import Counter

    ev_def = _CrossValEval(cand_strong=True)
    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, **_kw: ev_def)
    out_def = tmp_path / "default_save.md"
    assert cli_mod.cmd_evaluate(
        parser.parse_args([
            "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--no-oral",
            "--venue", "ICML", "--year", "2026", "--ref-year", "2025",
            "--model", "mock:gpt-6.2-sol", "--no-cache", "--no-pdf", "--out", str(out_def),
            "--venue-fit", "off",  # stage-call counts below cover Stages A-C only
        ])
    ) == 0
    def_payload = json.loads(out_def.with_suffix(".json").read_text(encoding="utf-8"))
    assert def_payload["token_mode"] == "save"
    assert (ev_def.stage_a, ev_def.stage_b, ev_def.c1, ev_def.c2, ev_def.c3) == (11, 6, 1, 1, 6)
    assert Counter(ev_def.stage_b_dims) == {
        "overall": 1, "novelty": 1, "methodology": 1, "experiments": 1, "clarity": 1, "veto_resistance": 1
    }
    assert def_payload["ranking"]["n_permutations"] == 1
    assert list(def_payload["ranking"]["dim_percentiles"]) == list(ranking_mod.DIMENSIONS_V2)

    # min mode still blocks K < 6 without --allow-nonstandard-protocol
    assert cli_mod.cmd_evaluate(
        parser.parse_args([
            "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
            "--venue", "ICML", "--token-mode", "min", "--k", "3", "--no-pdf", "--no-cache",
        ])
    ) == 2

    # Restore real create_evaluator before testing host:subagent E2E under save mode: 11 -> 6 -> 1 -> 1 -> 6 -> 0
    monkeypatch.undo()
    monkeypatch.setattr(cli_mod, "lookup_venue_params", lambda *_a, **_kw: (0.25, 2.5, 3.0))
    sub_dir = tmp_path / "sub_save"
    ckpt_sub = tmp_path / "sub_save.jsonl"
    out_sub = tmp_path / "sub_save.md"
    sub_argv = [
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir), "--no-oral",
        "--venue", "ICML", "--year", "2026", "--ref-year", "2025", "--token-mode", "save",
        "--model", "host:subagent", "--subagent-dir", str(sub_dir), "--checkpoint", str(ckpt_sub),
        "--no-pdf", "--out", str(out_sub),
    ]
    for expected_stage, expected_count in [
        ("stage_a_v41", 11), ("stage_b", 6), ("stage_c_isolated_pd", 1), ("stage_c_isolated_pd", 1), ("stage_c", 6)
    ]:
        assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == EXIT_SUBAGENT_PENDING
        b = json.loads((sub_dir / "tasks.json").read_text(encoding="utf-8"))
        assert b["stage"] == expected_stage and len(b["tasks"]) == expected_count
        resp = {}
        for t in b["tasks"]:
            st = t["stage"]
            if st in ("stage_a", "stage_a_v41"):
                up = t["user_prompt"]
                m_p = re.search(r"PEER_TOK_(\d+)", up)
                tag = "CAND" if "CAND_HBM_TOK" in up else f"PEER_{int(m_p.group(1)) if m_p else 9:02d}"
                resp[t["cache_key"]] = _sample_v41_stage_a_payload(tag=tag)
            elif st == "stage_b":
                blocks = []
                for chunk in t["user_prompt"].split("[Paper_")[1:]:
                    aid = "Paper_" + chunk[:2]
                    sc = 95 if "CAND" in chunk else (80 - int(re.search(r"PEER_(\d+)", chunk).group(1)))
                    blocks.append((aid, sc))
                order = [a for a, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
                ans = {"ranking": order}
                if t["record_template"].get("dim") == "overall":
                    ans["brief_rationales"] = {order[0]: "Strong."}
                resp[t["cache_key"]] = ans
            elif st == "stage_c_prosecutor":
                resp[t["cache_key"]] = {"charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 1", "challenge": "Check."}]}
            elif st == "stage_c_defender":
                resp[t["cache_key"]] = {
                    "resolutions": [{"charge_id": "Q1", "verification_status": "supported", "impact": "none", "evidence_span": "Sec 4", "affected_claims": ["C1"], "resolution_note": "Verified."}],
                    "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                }
            else:
                up = t["user_prompt"]
                cand_first = ("CAND_HBM_TOK" in up) and ("PEER_TOK_" not in up or up.index("CAND_HBM_TOK") < up.index("PEER_TOK_"))
                resp[t["cache_key"]] = {
                    "value_comparison": "V", "credibility_comparison": "H",
                    "routing_override_note": "None.", "winner": "A" if cand_first else "B", "verdict_reason": "Ahead.",
                }
        rp = tmp_path / f"sub_save_{expected_stage}_{expected_count}.json"
        rp.write_text(json.dumps(resp), encoding="utf-8")
        assert submit_subagent_results(sub_dir / "tasks.json", rp) == expected_count
    assert cli_mod.cmd_evaluate(parser.parse_args(sub_argv)) == 0
    sub_payload = json.loads(out_sub.with_suffix(".json").read_text(encoding="utf-8"))
    assert sub_payload["token_mode"] == "save"
    assert list(sub_payload["ranking"]["dim_percentiles"]) == list(ranking_mod.DIMENSIONS_V2)

    # Verify Stage 2 under min mode uses oral_k=6 and 6 dims with M=1
    oral_dir = tmp_path / "oral_refs"
    oral_dir.mkdir(exist_ok=True)
    for i in range(6):
        _make_v41_pdf(oral_dir / f"oral_{i:02d}.pdf", f"Oral {i}\nPEER_TOK_{i:02d} sparse quantization kernel oral method\n")
    ev_s2 = _CrossValEval(cand_strong=True)
    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, **_kw: ev_s2)
    out_s2 = tmp_path / "min_stage2.md"
    assert cli_mod.cmd_evaluate(
        parser.parse_args([
            "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
            "--oral-refs-dir", str(oral_dir),
            "--venue", "ICML", "--year", "2026", "--ref-year", "2025", "--token-mode", "min",
            "--model", "mock:gpt-6.2-sol", "--no-cache", "--no-pdf", "--out", str(out_s2),
            "--venue-fit", "off",  # stage-call counts below cover Stages A-C only
        ])
    ) == 0
    s2_payload = json.loads(out_s2.with_suffix(".json").read_text(encoding="utf-8"))
    assert s2_payload["oral_comparison"]["status"] == "scored"
    assert s2_payload["oral_comparison"]["k_refs"] == 6
    assert s2_payload["oral_comparison"]["ranking"]["n_permutations"] == 1
    assert list(s2_payload["oral_comparison"]["ranking"]["dim_percentiles"]) == list(ranking_mod.DIMENSIONS_V2)
    # Stage 1 (7+6+1+1+6=21) + Stage 2 (7+6+1+1+6=21) = 42 calls total
    assert (ev_s2.stage_a, ev_s2.stage_b, ev_s2.c1, ev_s2.c2, ev_s2.c3) == (14, 12, 2, 2, 12)


def test_v41_active_dims_validation() -> None:
    from p_accept.rubric import validate_v41_stage_a_payload, v41_to_dossier

    class _DummyEval(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"

        def complete_json(self, system_prompt: str, user_prompt: str, **kw):
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed={})

    cand_dos = TechnicalDossier("CAND", "mock:m", v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag="CAND"))))
    ref_dos = TechnicalDossier("REF1", "mock:m", v41_to_dossier(validate_v41_stage_a_payload(_sample_v41_stage_a_payload(tag="REF1"))))
    for bad_dims in (("overall", "overall"), ("overall",)):
        with pytest.raises(ValueError, match="active_dims"):
            ranking_mod.run_comparative_ranking(
                cand_dos, [ref_dos], _DummyEval(),
                prompt_version=ranking_mod.V41_PROMPT_VERSION,
                active_dims=bad_dims,
            )


    # Early-stopped screening result containing only 'overall' must not raise KeyError in feature_dict_v2()
    partial_rk = ranking_mod.ComparativeRankResult(
        candidate_key="C", model="m", k_refs=6, n_permutations=3,
        dim_percentiles={"overall": 0.65}, dim_mean_ranks={"overall": 3.1},
        pl_theta_candidate=0.1, pl_margin=0.05, rel_score_candidate=6.0,
        rel_score_ref_mean=5.8, rel_score_ref_std=1.0, rel_score_z=0.2, perm_std_overall=0.0,
    )
    assert partial_rk.feature_dict_v2()["r_novelty"] == 0.65


def test_v41_c1_c2_candidate_only_no_leak_and_truncation() -> None:
    class _LeakAndTruncEval(BaseOfflineEvaluator):
        provider, model = "mock", "gpt-6.2-sol"
        supports_kv_cache = True

        def __init__(self) -> None:
            self.c2_prompts: list[str] = []
            self.c3_prompts: list[str] = []

        def complete_json(self, system_prompt: str, user_prompt: str, **kw):
            if "Blind Evidence Prosecutor" in system_prompt:
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed={
                    "charges": [{"charge_id": "Q1", "claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 2", "challenge": "Check."}],
                })
            if "Evidence-Bound Manuscript Defender" in system_prompt:
                self.c2_prompts.append(user_prompt)
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed={
                    "resolutions": [{"charge_id": "Q1", "verification_status": "supported", "impact": "none", "evidence_span": "Sec 3", "affected_claims": ["C1"], "resolution_note": "Verified."}],
                    "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                })
            self.c3_prompts.append(user_prompt)
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed={
                "value_comparison": "V", "credibility_comparison": "H", "routing_override_note": "None.", "winner": "A", "verdict_reason": "A leads.",
            })

    long_cand = "Abstract\nMethod\n" + ("C" * 50000) + "\nAppendix Proof\n" + ("D" * 1000)
    long_ref = "Abstract\nMethod\n" + ("R" * 50000) + "\nAppendix Proof\n" + ("E" * 1000)
    leak_ev = _LeakAndTruncEval()
    pw_res = ranking_mod.run_direct_pairwise_verification(
        candidate_key="cand_k",
        candidate_blind_text=long_cand,
        anchor_refs=[("ref_k", long_ref)],
        evaluator=leak_ev,
        bidirectional=True,
        workers=2,
        prompt_version=ranking_mod.V41_PROMPT_VERSION,
        v41_brief_map={
            "cand_k": "- **Manuscript Visibility:** full_text=True, stage_c_truncated=False",
            "ref_k": "- **Manuscript Visibility:** full_text=True, stage_c_truncated=False",
        },
        v41_claims_context_map={
            "cand_k": "- Manuscript Visibility: full_text=True, stage_c_truncated=False\nC1: claim",
        },
        isolated_v41_arbitration=True,
        v41_c1_c2_candidate_only=True,
    )
    assert len(leak_ev.c2_prompts) == 1
    assert "stage_c_truncated=True" in leak_ev.c2_prompts[0]
    assert "stage_c_truncated=False" not in leak_ev.c2_prompts[0]
    assert len(leak_ev.c3_prompts) == 2
    for c3_p in leak_ev.c3_prompts:
        assert "[Isolated Defender Verification Table]" not in c3_p
        assert "stage_c_truncated=True" in c3_p
        assert "stage_c_truncated=False" not in c3_p
    assert pw_res.defender_by_paper["cand_k"][0]["verification_status"] == "supported"


def test_v41_protocol_receipt_token_modes_and_oral_k_fallback(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from p_accept.protocol import build_protocol_receipt

    payload_base = json.loads(Path("examples/example_report_ICLR2025_Oral.json").read_text(encoding="utf-8"))
    save_rcpt = build_protocol_receipt(
        deviations=[], override_reason=None, k_refs=10, permutations=3, pipeline="v2",
        ref_selection="topic_matched", ref_source="local:refs", ref_year=2025,
        vision=True, independent_dims=True, pairwise=True, bidirectional_pairwise=True,
        noise_scaling=True, blinding_audit_passed=True, token_mode="save",
    )
    assert save_rcpt["compliant"] is True
    parsed_def = cli_mod.build_parser().parse_args(["evaluate", "--candidate", "a.pdf", "--venue", "ICML"])
    assert parsed_def.token_mode == "save"
    assert parsed_def.permutations is None
    assert "Save Mode" in build_report_html({**payload_base, "protocol_audit": save_rcpt}, lang="en")
    min_k10_rcpt = build_protocol_receipt(
        deviations=[], override_reason=None, k_refs=10, permutations=3, pipeline="v2",
        ref_selection="topic_matched", ref_source="local:refs", ref_year=2025,
        vision=True, independent_dims=True, pairwise=True, bidirectional_pairwise=True,
        noise_scaling=True, blinding_audit_passed=True, token_mode="min",
    )
    assert min_k10_rcpt["compliant"] is False
    assert min_k10_rcpt["override_reason"] == "--token-mode min"
    assert "Non-Standard Override" in build_report_html({**payload_base, "protocol_audit": min_k10_rcpt}, lang="en")
    from p_accept.pdf_report import render_report_pdf
    min_pdf = tmp_path / "min_mpl.pdf"
    render_report_pdf({**payload_base, "protocol_audit": min_k10_rcpt}, min_pdf, engine="matplotlib")
    with pymupdf.open(str(min_pdf)) as doc:
        assert "NON-STANDARD OVERRIDE" in " ".join(p.get_text() for p in doc).upper()

    for bad_mode in ("mni", "", "   "):
        with pytest.raises(ValueError, match="--token-mode"):
            build_protocol_receipt(
                deviations=[], override_reason=None, k_refs=10, permutations=3, pipeline="v2",
                ref_selection="topic_matched", ref_source="local:refs", ref_year=2025,
                vision=True, independent_dims=True, pairwise=True, bidirectional_pairwise=True,
                noise_scaling=True, blinding_audit_passed=True, token_mode=bad_mode,
            )

    seen_oral_k: list[int] = []

    def _fake_oral_refs(cand, refs, venue, prior_yr, *, k=10, **_kw):
        seen_oral_k.append(int(k))
        raise FileNotFoundError("stop_after_capturing_k")

    monkeypatch.setattr(cli_mod, "oral_references", _fake_oral_refs)
    monkeypatch.setattr(cli_mod, "oral_eligible", lambda _pos: True)
    cand_raw = RawPaper("cand_dup", "Candidate", "Abstract\nMethod\n" + ("word " * 100))
    ref_raw = RawPaper("ref_dup", "Peer", "Abstract\nMethod\n" + ("word " * 100))
    args_0 = SimpleNamespace(
        oral_k=0, token_mode="min", no_oral=False, oral_awards=None,
        oral_refs_dir=None, refs_dir=None, venue="ICLR",
    )
    res_s2 = cli_mod._run_stage2_oral_cohort(
        args=args_0, cand=cand_raw, cand_path=tmp_path / "cand.pdf", stage1_refs=[ref_raw],
        refs_dir=tmp_path, prior_yr=2025, cal_pred={"p_accept": 0.9, "positioning": {"label": "Accept"}},
        models_to_run=["mock:gpt-6.2-sol"], use_v2=True, prompt_ver="v4_1", max_chars=10000,
        use_vision=True, use_indep=True, use_pairwise=True, use_bidir=True, workers=1, ckpt=None,
    )
    assert seen_oral_k == [6]
    assert res_s2["status"] == "failed"


def test_v41_subagent_blind_order_and_defender_coverage(tmp_path: Path) -> None:
    from p_accept.evaluators.subagent import export_subagent_tasks

    sub_b2 = tmp_path / "b2_sub"
    tasks_in = [
        {"cache_key": f"ck_{i}_{side}", "stage": "stage_c", "result_field": "parsed", "system_prompt": "s", "user_prompt": side, "record_template": {"cand_side": side}}
        for i in range(6)
        for side in ("A", "B")
    ]
    tf = export_subagent_tasks(tasks_in, subagent_dir=sub_b2, stage="stage_c", checkpoint_path=tmp_path / "b2.sqlite", model_spec="host:subagent")
    exported_sides = [t["record_template"]["cand_side"] for t in json.loads(tf.read_text(encoding="utf-8"))["tasks"]]
    assert len(exported_sides) == 12
    assert exported_sides != ["A", "B"] * 6

    sub_b3 = tmp_path / "b3_sub"
    def_tf = export_subagent_tasks(
        [{
            "cache_key": "ck_def", "stage": "stage_c_defender", "result_field": "parsed",
            "system_prompt": "d", "user_prompt": "u", "record_template": {"expected_charge_ids": ["Q1"]},
        }],
        subagent_dir=sub_b3, stage="stage_c_isolated_pd", checkpoint_path=tmp_path / "b3.sqlite", model_spec="host:subagent",
    )
    bad_empty = tmp_path / "bad_empty.json"
    bad_empty.write_text(json.dumps({"ck_def": {"resolutions": [], "routing_override": {"override": False}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="omitted resolution"):
        submit_subagent_results(def_tf, bad_empty)
    bad_extra = tmp_path / "bad_extra.json"
    bad_extra.write_text(json.dumps({
        "ck_def": {
            "resolutions": [
                {"charge_id": "Q1", "verification_status": "supported", "impact": "none", "evidence_span": "Sec 1", "affected_claims": ["C1"], "resolution_note": "ok"},
                {"charge_id": "Q999", "verification_status": "contradicted", "impact": "thesis_fatal", "evidence_span": "Sec 2", "affected_claims": ["C1"], "resolution_note": "fake"},
            ],
            "routing_override": {"override": False},
        }
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected charge_id.*'Q999'"):
        submit_subagent_results(def_tf, bad_extra)


def test_v41_explicit_unique_charge_ids() -> None:
    from p_accept.rubric import validate_v41_defender_payload, validate_v41_prosecutor_payload

    with pytest.raises(ValueError, match="duplicate prosecutor charge_id"):
        validate_v41_prosecutor_payload({
            "charges": [
                {"charge_id": "Q1", "claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 1", "challenge": "A."},
                {"charge_id": "Q1", "claim_id": "C1", "charge_type": "hype_overreach", "manuscript_span": "Sec 2", "challenge": "B."},
            ]
        })
    with pytest.raises(ValueError, match="charge_id"):
        validate_v41_prosecutor_payload({
            "charges": [{"claim_id": "C1", "charge_type": "unablated_confounder", "manuscript_span": "Sec 1", "challenge": "A."}]
        })
    with pytest.raises(ValueError, match="charge_id"):
        validate_v41_defender_payload({
            "resolutions": [{"verification_status": "supported", "impact": "none", "evidence_span": "Sec 1", "affected_claims": ["C1"], "resolution_note": "ok"}]
        })


def test_step1_page_limit_pinning_and_direct_reject(tmp_path: Path, monkeypatch) -> None:
    """Step 1 pins main_body_page_limit into venue_meta.json and rejects < limit - 2 at 0 LLM tokens."""
    from p_accept.blind import count_main_body_pages_from_pages

    # Build a 7-page PDF with 4 pages of main body, Impact Statement + References at p.4 bottom, and p.6-7 Appendix
    short_main_pdf = tmp_path / "short_main_7p.pdf"
    doc = pymupdf.open()
    page_texts = [
        "1. Introduction\n" + ("Main body argument and theorem setup. " * 25),
        "2. Theory\n" + ("Theorem derivation details and proof steps. " * 25),
        "3. Algorithm\n" + ("Adaptive procedure and convergence analysis. " * 25),
        "4. Experiments\n" + ("Single dataset table and results. " * 18) + "\nImpact Statement\nBrief statement.\nReferences\n[1] Doe 2020.",
        "[2] Smith 2021.\n[3] Lee 2022.",
        "Appendix A\nAdditional proofs and tables.",
        "Appendix B\nHyperparameters and seeds.",
    ]
    for txt in page_texts:
        pg = doc.new_page()
        pg.insert_textbox(pymupdf.Rect(72, 72, 540, 720), txt)
    doc.save(str(short_main_pdf))
    doc.close()

    cand_raw = blind_pdf_file(short_main_pdf, paper_id="SHORT4P")
    assert cand_raw.metadata["main_body_pages"] == 4
    assert count_main_body_pages_from_pages(page_texts) == 4
    assert cli_mod.lookup_venue_page_limit("ICML", year=2026) == 8

    # Step 1 local fetch-refs pins venue_meta.json (0 LLM tokens)
    src_refs = tmp_path / "src_refs"
    src_refs.mkdir()
    for i in range(10):
        _make_v41_pdf(src_refs / f"peer_{i:02d}.pdf", f"Peer {i}\nPEER_TOK_{i:02d} sampled ranks.", n_pages=8)
    refs_dir = tmp_path / "refs_icml"
    parser = cli_mod.build_parser()
    assert cli_mod.cmd_fetch_refs(
        parser.parse_args(["fetch-refs", "--venue", "ICML", "--year", "2026", "--source", "local", "--local-dir", str(src_refs), "--out-dir", str(refs_dir)])
    ) == 0
    assert (refs_dir / "venue_meta.json").is_file()
    assert json.loads((refs_dir / "venue_meta.json").read_text(encoding="utf-8"))["main_body_page_limit"] == 8

    # Direct reject BEFORE Stage A/B/C: create_evaluator must NEVER be called
    def _fail_if_called(*_a, **_kw):
        raise AssertionError("Evaluator must not be called when main_body_pages < limit - 2")

    monkeypatch.setattr(cli_mod, "create_evaluator", _fail_if_called)
    out_rej = tmp_path / "short_reject.md"
    assert cli_mod.cmd_evaluate(
        parser.parse_args([
            "evaluate", "--candidate", str(short_main_pdf), "--refs-dir", str(refs_dir),
            "--venue", "ICML", "--year", "2026", "--no-pdf", "--out", str(out_rej),
        ])
    ) == 0
    rej_payload = json.loads(out_rej.with_suffix(".json").read_text(encoding="utf-8"))
    rej_md = out_rej.read_text(encoding="utf-8")
    assert rej_payload["calibration"]["positioning"]["tier_key"] == "reject"
    assert rej_payload["calibration"]["page_limit_rejected"] is True
    assert rej_payload["calibration"]["main_body_pages"] == 4
    assert rej_payload["calibration"]["main_body_page_limit"] == 8
    assert "vision `OFF`" in rej_md and "pairwise `OFF`" in rej_md
    assert "#0.5" not in build_report_html(rej_payload, lang="en")
    assert cli_mod._read_pinned_venue_page_limit(refs_dir, venue="ISCA", year=2026) is None
    assert cli_mod._read_pinned_venue_page_limit(refs_dir, venue="ICML", year=2026) == 8
    # Prior-year fetch-refs (2025) still enforces the gate when evaluating for target year 2026
    refs_2025 = tmp_path / "refs_icml_2025"
    assert cli_mod.cmd_fetch_refs(
        parser.parse_args(["fetch-refs", "--venue", "ICML", "--year", "2025", "--source", "local", "--local-dir", str(src_refs), "--out-dir", str(refs_2025)])
    ) == 0
    assert cli_mod._read_pinned_venue_page_limit(refs_2025, venue="ICML", year=2026) == 8

    # 6-page main body (>= 8 - 2) passes the gate and reaches evaluator creation
    ok_6p = _make_v41_pdf(tmp_path / "ok_6p.pdf", "1. Introduction\nSubstantive content.", n_pages=6)
    reached = {"called": False}

    def _mark_called(*_a, **_kw):
        reached["called"] = True
        raise RuntimeError("stop after gate")

    monkeypatch.setattr(cli_mod, "create_evaluator", _mark_called)
    with pytest.raises(RuntimeError, match="stop after gate"):
        cli_mod.cmd_evaluate(
            parser.parse_args([
                "evaluate", "--candidate", str(ok_6p), "--refs-dir", str(refs_dir),
                "--venue", "ICML", "--year", "2026", "--no-pdf", "--out", str(tmp_path / "ok.md"),
            ])
        )
    assert reached["called"] is True
