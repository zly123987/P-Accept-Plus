"""Editorial print PDF renderer for P-Accept reports (Part I: Review Card, Part II: Review Feedback).

Designed with classical print typography (Bitstream Charter / Noto Serif paired
with Lato and tabular numerals), clean hairline rules, asymmetric editorial grids,
and a minimalist Tufte dot-plot — intentionally avoiding generic SaaS cards,
pill overload, and cluttered KPI strips.

Primary engine: self-contained HTML/CSS + inline SVG via headless Chrome/Chromium.
Automatic fallback: pure-Python Matplotlib (`PdfPages`) when Chromium is absent.
"""

from __future__ import annotations

from contextlib import ExitStack
from datetime import date
import html
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from p_accept.calibration import (
    apply_stage2_strong_accept_gate,
    classify_positioning,
    oracle_merit_probability,
)
from p_accept.protocol import format_peer_provenance
from p_accept.ranking import DIMENSIONS, DIMENSIONS_V2
from p_accept.report import oral_summary, order_margins, veto_cap_note

# Restrained archival print ink palette (pure paper, rich ink, hairline gray, 1 quiet accent)
INK = {
    "paper": "#FFFFFF",
    "tint": "#FAF9F6",
    "black": "#141413",
    "body": "#262523",
    "muted": "#5C5852",
    "light": "#847F77",
    "rule": "#D8D4CC",
    "rule_soft": "#EAE7E0",
    "green": "#1B5E3F",
    "navy": "#1C3F60",
    "ochre": "#925D16",
    "crimson": "#8E2424",
}


def _find_chrome_binary() -> str | None:
    for cand in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        found = shutil.which(cand)
        if found:
            return found
        if cand.startswith("/") and Path(cand).exists():
            return cand
    if os.name == "nt":
        for root in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if not os.environ.get(root):
                continue
            for exe in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                path = Path(os.environ[root]) / exe
                if path.is_file():
                    return str(path)
    return None


def _clean_peer_name(ref_key: str) -> str:
    s = str(ref_key or "").strip()
    s = re.sub(r"\.pdf$", "", s, flags=re.IGNORECASE)
    m = re.match(r"^([A-Z]+[-_]\d{4}[-_]\d+)[-_](.+)$", s)
    if m:
        code, rest = m.group(1), m.group(2)
        rest_clean = rest.replace("_", " ").strip()
        if len(rest_clean) > 52:
            rest_clean = rest_clean[:51].rstrip() + "…"
        return f"{rest_clean} ({code})"
    s_clean = s.replace("_", " ").strip()
    if len(s_clean) > 62:
        s_clean = s_clean[:61].rstrip() + "…"
    return s_clean


def _clean_model_name(model_str: str) -> str:
    return re.sub(
        r"^(codex-cli|codex|openai|anthropic|gemini|deepseek|ollama|host-subagent|host):", "", str(model_str or "")
    ).strip() or "offline-model"


def _extract_normalized_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    cal = payload.get("calibration") or {}
    rk = payload.get("ranking") or {}
    dos = payload.get("dossier") or {}
    pw = payload.get("pairwise")
    audit = payload.get("protocol_audit")

    venue = str(payload.get("venue") or "Venue")
    year = payload.get("year")
    venue_label = f"{venue} {year}" if year else venue
    pi_v = float(cal.get("venue_accept_rate", 0.25))

    vn = payload.get("venue_noise_info") or {}
    noise_v = vn.get("noise_ratio_v")
    n_rev = vn.get("n_reviewers")

    is_borda = cal.get("calibrator_type") == "monotone_borda"
    if is_borda:
        p_main = float(cal.get("p_accept", pi_v))
        lo_main = float(cal.get("ci_low", p_main))
        hi_main = float(cal.get("ci_high", p_main))
        p_ss = p_main
        ss_lo = lo_main
        ss_hi = hi_main
    elif "p_single_shot" in cal:
        p_main = float(cal["p_accept"])
        lo_main = float(cal["ci_low"])
        hi_main = float(cal["ci_high"])
        p_ss = float(cal["p_single_shot"])
        ss_lo = float(cal.get("single_shot_ci_low", lo_main))
        ss_hi = float(cal.get("single_shot_ci_high", hi_main))
    elif "p_oracle" in cal:
        p_main = float(cal["p_oracle"])
        lo_main = float(cal.get("oracle_ci_low", cal["ci_low"]))
        hi_main = float(cal.get("oracle_ci_high", cal["ci_high"]))
        p_ss = float(cal["p_accept"])
        ss_lo = float(cal["ci_low"])
        ss_hi = float(cal["ci_high"])
    else:
        p_ss = float(cal.get("p_accept", pi_v))
        ss_lo = float(cal.get("ci_low", p_ss))
        ss_hi = float(cal.get("ci_high", p_ss))
        p_main = oracle_merit_probability(p_ss, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev)
        lo_main = oracle_merit_probability(ss_lo, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev)
        hi_main = oracle_merit_probability(ss_hi, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev)

    oral = payload.get("oral_comparison") or {}
    pos = cal.get("positioning") or classify_positioning(
        p_main,
        pi_v,
        fatal_flaw_severity=None if is_borda else dos.get("fatal_flaw_severity"),
        champion_strength=None if is_borda else dos.get("champion_strength"),
        p_single_shot=None if is_borda else p_ss,
        venue_noise_ratio=None if is_borda else noise_v,
        venue_n_reviewers=None if is_borda else n_rev,
    )
    if not is_borda:
        pos = apply_stage2_strong_accept_gate(pos, oral)

    cand_raw = str(payload.get("candidate_title") or "").strip()
    if not cand_raw:
        cand_raw = Path(str(payload.get("candidate") or "Manuscript")).name.removesuffix(".pdf")
    if len(cand_raw) > 135:
        cand_raw = cand_raw[:132].rstrip() + "…"

    k_refs = int(rk.get("k_refs") or (audit.get("k_refs") if audit else 10))
    n_perm = int(rk.get("n_permutations") or (audit.get("permutations") if audit else 3))
    model_name = _clean_model_name(str(rk.get("model") or "offline-evaluator"))
    ens = payload.get("ensemble_rankings") or []
    if len(ens) > 1:
        model_name = " + ".join(_clean_model_name(str(x.get("model", ""))) for x in ens if x.get("model"))

    dim_pcts = rk.get("dim_percentiles") or {}
    dim_ranks = rk.get("dim_mean_ranks") or {}
    active_dims = [
        d for d in (DIMENSIONS_V2 if "veto_resistance" in dim_pcts else DIMENSIONS) if d in dim_pcts
    ]
    overall_rank = float(dim_ranks.get("overall", (k_refs + 1) / 2.0))
    overall_pct = float(dim_pcts.get("overall", 0.5))

    return {
        "title": cand_raw,
        "venue": venue,
        "year": year,
        "venue_label": venue_label,
        "model": model_name,
        "pi_v": pi_v,
        "p_main": p_main,
        "lo_main": lo_main,
        "hi_main": hi_main,
        "p_ss": p_ss,
        "ss_lo": ss_lo,
        "ss_hi": ss_hi,
        "is_borda": is_borda,
        "borda_mean": float(cal.get("borda_mean", rk.get("borda_mean", overall_pct))),
        "pos": pos,
        "k_refs": k_refs,
        "n_perm": n_perm,
        "active_dims": active_dims,
        "dim_pcts": dim_pcts,
        "dim_ranks": dim_ranks,
        "overall_rank": overall_rank,
        "overall_pct": overall_pct,
        "pairwise": pw,
        "dossier": dos,
        "audit": audit,
        "oral": payload.get("oral_comparison") or {},
        "sanity": (audit or {}).get("sanity_check") or payload.get("sanity_check") or {},
        "recency_offset": float(cal.get("recency_logit_offset") or 0.0),
        "support_warnings": list(cal.get("support_warnings") or []),
    }


def _verdict_color(tier_idx: int) -> str:
    if tier_idx >= 4:
        return INK["green"]
    if tier_idx == 3:
        return INK["navy"]
    if tier_idx in (1, 2):
        return INK["ochre"]
    return INK["crimson"]


_ZH_TIER_LABELS = {
    "Reject": "拒稿风险高",
    "Borderline Reject": "边缘拒稿",
    "Borderline Accept": "边缘录用",
    "Accept": "建议录用",
    "Strong Accept": "强烈推荐",
}

_ZH_TIER_SUMMARIES = {
    0: "与往年录用论文存在明显差距，建议进行较大幅度的技术或实验重构后再投稿。",
    1: "略低于往年录用论文中位数，建议按下方修改优先级针对性补强后再投。",
    2: "处于目标会议录用分数线附近，审稿人匹配度与 Rebuttal 表现将起关键作用。",
    3: "稳健高于目标会议往年平均录用门槛，具备较强竞争力。",
    4: "显著领先往年录用论文，具备冲击 Oral / Spotlight / Best Paper 的潜力。",
}

_ZH_DIM_LABELS = {
    "novelty": "创新性",
    "methodology": "方法严谨度",
    "experiments": "实验充分度",
    "clarity": "表达清晰度",
    "veto_resistance": "抗拒稿韧性",
    "overall": "综合评价",
}

_ZH_CHAMP_LABELS = {
    "strong_champion": "强力支持",
    "solid": "稳健支持",
    "moderate": "中等支持",
    "weak": "支持偏弱",
}

_ZH_FLAW_LABELS = {
    "none": "无明显硬伤",
    "minor": "轻微问题",
    "major": "较大风险",
    "fatal": "致命缺陷",
}

_ZH_AWARD_NAMES = {
    "best paper": "最佳论文",
    "best paper nominee": "最佳论文提名",
    "best paper nomination": "最佳论文提名",
    "outstanding paper": "杰出论文",
}


def _zh_award_name(award_name: str) -> str:
    """Translate a peer's award name for the Chinese PDF, keeping unlisted awards in English."""
    low = award_name.lower()
    if "mention" in low or "runner" in low:
        return "荣誉提名"
    return _ZH_AWARD_NAMES.get(low, award_name)


def _render_positioning_scurve_svg(
    p_main_pct: float,
    lo_pct: float,
    hi_pct: float,
    pi_pct: float,
    cutoffs: dict[str, float],
    accent: str,
    *,
    s2_score_pct: float | None = None,
    lang: str = "en",
) -> str:
    """Characteristic 2-stage S-curve: Paper Quality (x) -> P(Accept) (y).

    Clearly separates:
      - Stage 1 (left brace): red flat Reject floor + steep Borderline cliff -> P(Accept)
      - Stage 2 (right brace): long flat Saturated Plateau -> Accepted -> Top-Tier -> Best Paper
    """
    del lo_pct, hi_pct
    zh = lang == "zh"
    w, h = 364, 282
    x0, x1 = 44.0, 352.0
    y0, y1 = 44.0, 224.0
    pw, ph = x1 - x0, y1 - y0
    font_fam = (
        "'Noto Sans CJK SC','Source Han Sans SC','PingFang SC','Lato',sans-serif"
        if zh
        else "'Lato','Liberation Sans',sans-serif"
    )
    mono_fam = "'Liberation Mono',Consolas,monospace"

    def _px(u: float) -> float:
        return x0 + max(0.0, min(1.0, u)) * pw

    def _py(p_01: float) -> float:
        return y1 - max(0.0, min(1.0, p_01)) * ph

    def _expit(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    def _top_brace(xl: float, xr: float, y_bot: float, bh: float = 8.0) -> str:
        """Smooth horizontal curly brace (⏞) spanning [xl, xr] pointing upward."""
        xm = (xl + xr) / 2.0
        ym = y_bot - bh * 0.50
        yt = y_bot - bh
        r = min(7.0, (xr - xl) * 0.08)
        return (
            f"M {xl:.1f},{y_bot:.1f} "
            f"Q {xl:.1f},{ym:.1f} {xl + r:.1f},{ym:.1f} "
            f"L {xm - r:.1f},{ym:.1f} "
            f"Q {xm:.1f},{ym:.1f} {xm:.1f},{yt:.1f} "
            f"Q {xm:.1f},{ym:.1f} {xm + r:.1f},{ym:.1f} "
            f"L {xr - r:.1f},{ym:.1f} "
            f"Q {xr:.1f},{ym:.1f} {xr:.1f},{y_bot:.1f}"
        )

    pi_01 = max(0.05, min(0.55, pi_pct / 100.0))
    p_01 = max(0.01, min(0.99, p_main_pct / 100.0))

    # Characteristic 3-zone x geometry:
    #   [0.00, 0.22] Red flat Reject floor
    #   [0.22, 0.44] Steep Borderline cliff (Stage 1)
    #   [0.44, 1.00] Long flat Saturated Plateau (Stage 2)
    u_rej = 0.22
    u_acc = 0.44

    k_sat = 1.55
    if s2_score_pct is not None:
        s2_01 = max(0.0, min(1.0, s2_score_pct / 100.0))
        u_star = u_acc + 0.04 + (0.96 - u_acc - 0.04) * s2_01
        t_star = (u_star - u_acc) / (1.0 - u_acc)
        # Higher saturated slope so Best Paper ceiling cleanly reaches ~86-96%
        # and the curve passes strictly through (u_star, p_01) with zero gap.
        y_ceil = max(0.86, min(0.985, p_01 + max(0.035, 0.16 * (1.0 - s2_01))))
        sat_frac_default = 1.0 - math.exp(-k_sat * t_star)
        denom = max(0.18, 1.0 - sat_frac_default)
        y_knee = max(pi_01 + 0.22, min(p_01 - 0.03, (p_01 - y_ceil * sat_frac_default) / denom))
        y_knee = max(0.48, min(0.76, y_knee))
        if p_01 <= y_knee:
            y_knee = max(0.42, p_01 - 0.025)
        target_frac = max(0.04, min(0.96, (p_01 - y_knee) / max(1e-4, y_ceil - y_knee)))
        k_sat = max(0.65, min(6.0, -math.log(1.0 - target_frac) / max(0.05, t_star)))
    else:
        acc_cut = float((cutoffs or {}).get("accept") or max(0.56, min(0.72, pi_01 + 0.32)))
        y_knee = max(pi_01 + 0.18, min(0.74, acc_cut))
        y_ceil = max(0.86, min(0.97, max(y_knee + 0.22, p_01 + 0.04)))
        u_star = 0.33

    y_floor = 0.025
    u_mid = 0.325
    k_steep = 21.0
    s_0 = _expit(k_steep * (0.0 - u_mid))
    s_acc = _expit(k_steep * (u_acc - u_mid))

    def _curve_p(u: float) -> float:
        if u <= u_acc:
            frac = (_expit(k_steep * (u - u_mid)) - s_0) / max(1e-6, s_acc - s_0)
            return y_floor + (y_knee - y_floor) * frac
        t = (u - u_acc) / (1.0 - u_acc)
        return y_knee + (y_ceil - y_knee) * (1.0 - math.exp(-k_sat * t))

    if s2_score_pct is None:
        if p_01 <= y_floor + 0.005:
            u_star = 0.08
        elif p_01 <= y_knee:
            frac = max(0.01, min(0.99, (p_01 - y_floor) / max(1e-6, y_knee - y_floor)))
            s_val = max(1e-5, min(1.0 - 1e-5, s_0 + frac * (s_acc - s_0)))
            u_star = max(0.04, min(u_acc, u_mid + math.log(s_val / (1.0 - s_val)) / k_steep))
        else:
            frac = max(0.0, min(0.96, (p_01 - y_knee) / max(1e-6, y_ceil - y_knee)))
            t_inv = -math.log(max(0.04, 1.0 - frac)) / 1.55
            u_star = min(0.96, u_acc + (1.0 - u_acc) * t_inv)

    # Split curve into 3 clean visual segments: Reject (red) -> Borderline (charcoal) -> Plateau (navy)
    rej_pts = [(_px(u_rej * i / 18), _py(_curve_p(u_rej * i / 18))) for i in range(19)]
    bor_pts = [(_px(u_rej + (u_acc - u_rej) * i / 24), _py(_curve_p(u_rej + (u_acc - u_rej) * i / 24))) for i in range(25)]
    s2_pts = [(_px(u_acc + (1.0 - u_acc) * i / 36), _py(_curve_p(u_acc + (1.0 - u_acc) * i / 36))) for i in range(37)]
    rej_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in rej_pts)
    bor_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in bor_pts)
    s2_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in s2_pts)
    s2_area = s2_d + f" L {x1:.1f},{y1:.1f} L {_px(u_acc):.1f},{y1:.1f} Z"

    x_s = _px(u_star)
    y_s = _py(p_01)
    x_rej = _px(u_rej)
    x_acc = _px(u_acc)
    y_pi = _py(pi_01)

    rej_color = INK["crimson"]
    s1_color = "#57534E"
    s2_color = INK["navy"]

    lbl_s1_top = "第一阶段 · 录用概率" if zh else "Stage 1 · P(Accept)"
    lbl_s2_top = "第二阶段 · 饱和高分区" if zh else "Stage 2 · Saturated Plateau"
    lbl_rej = "拒稿区" if zh else "Reject"
    lbl_bor = "边缘区" if zh else "Borderline"
    lbl_acc = "录用" if zh else "Accept"
    lbl_top = "高分" if zh else "Top-Tier"
    lbl_best = "最佳论文" if zh else "Best Paper"
    lbl_avg = f"均值 {pi_pct:.0f}%" if zh else f"Avg {pi_pct:.0f}%"
    lbl_x = "论文质量  →" if zh else "Paper Quality  →"
    lbl_y = "录用概率" if zh else "P(Accept)"

    s1_tag = f"阶段1 {p_main_pct:.1f}%" if zh else f"Stage 1: {p_main_pct:.1f}%"
    s2_tag = f"阶段2 {s2_score_pct:.0f}%" if (zh and s2_score_pct is not None) else (
        f"Stage 2: {s2_score_pct:.0f}%" if s2_score_pct is not None else ""
    )

    parts = [
        f'<svg width="100%" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:{font_fam};">',
        # Soft red Reject zone band + soft navy Stage-2 saturated plateau band
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x_rej - x0:.1f}" height="{ph:.1f}" '
        f'fill="{rej_color}" opacity="0.068"/>',
        f'<rect x="{x_acc:.1f}" y="{y0:.1f}" width="{x1 - x_acc:.1f}" height="{ph:.1f}" '
        f'fill="{s2_color}" opacity="0.055"/>',
        # Top curly braces {} clearly grouping Stage 1 and Stage 2
        f'<path d="{_top_brace(x0 + 2.0, x_acc - 4.0, y0 - 6.0, 9.0)}" fill="none" stroke="{s1_color}" stroke-width="1.4" stroke-linecap="round"/>',
        f'<text x="{(x0 + x_acc) / 2:.1f}" y="{y0 - 20.5:.1f}" text-anchor="middle" font-size="11.2" '
        f'font-weight="700" fill="{s1_color}">{html.escape(lbl_s1_top)}</text>',
        f'<path d="{_top_brace(x_acc + 4.0, x1 - 2.0, y0 - 6.0, 9.0)}" fill="none" stroke="{s2_color}" stroke-width="1.5" stroke-linecap="round"/>',
        f'<text x="{(x_acc + x1) / 2:.1f}" y="{y0 - 20.5:.1f}" text-anchor="middle" font-size="11.2" '
        f'font-weight="700" fill="{s2_color}">{html.escape(lbl_s2_top)}</text>',
        # Subtle horizontal gridlines
        f'<line x1="{x0:.1f}" y1="{_py(0.5):.1f}" x2="{x1:.1f}" y2="{_py(0.5):.1f}" stroke="{INK["rule_soft"]}" stroke-width="0.9"/>',
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y0:.1f}" stroke="{INK["rule_soft"]}" stroke-width="0.9"/>',
        # Regime vertical separators
        f'<line x1="{x_rej:.1f}" y1="{y0:.1f}" x2="{x_rej:.1f}" y2="{y1:.1f}" stroke="{rej_color}" stroke-width="0.9" stroke-dasharray="2.5,3" opacity="0.40"/>',
        f'<line x1="{x_acc:.1f}" y1="{y0:.1f}" x2="{x_acc:.1f}" y2="{y1:.1f}" stroke="{s2_color}" stroke-width="1.05" stroke-dasharray="3,2.5" opacity="0.48"/>',
        # Venue average horizontal guide
        f'<line x1="{x0:.1f}" y1="{y_pi:.1f}" x2="{x1:.1f}" y2="{y_pi:.1f}" stroke="{INK["muted"]}" stroke-width="0.95" stroke-dasharray="2.5,2.5" opacity="0.62"/>',
        f'<text x="{x0 + 5:.1f}" y="{y_pi - 5.0:.1f}" text-anchor="start" font-size="10.4" font-weight="600" fill="{INK["muted"]}">{html.escape(lbl_avg)}</text>',
        # Three-segment characteristic S-curve (Red reject floor -> Charcoal borderline cliff -> Navy plateau)
        f'<path d="{s2_area}" fill="{s2_color}" opacity="0.035"/>',
        f'<path d="{rej_d}" fill="none" stroke="{rej_color}" stroke-width="2.5" stroke-linecap="round"/>',
        f'<path d="{bor_d}" fill="none" stroke="{s1_color}" stroke-width="2.5" stroke-linecap="round"/>',
        f'<path d="{s2_d}" fill="none" stroke="{s2_color}" stroke-width="2.7" stroke-linecap="round"/>',
        # Axes
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" stroke="#8C877D" stroke-width="1.2"/>',
        f'<line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#8C877D" stroke-width="1.2"/>',
        # Y-axis ticks & title (bold, high-legibility typography)
        f'<text x="{x0 - 6:.1f}" y="{y1 + 4.0:.1f}" text-anchor="end" font-size="11.0" font-weight="600" fill="{INK["muted"]}" font-family="{mono_fam}">0%</text>',
        f'<text x="{x0 - 6:.1f}" y="{_py(0.5) + 4.0:.1f}" text-anchor="end" font-size="11.0" font-weight="600" fill="{INK["muted"]}" font-family="{mono_fam}">50%</text>',
        f'<text x="{x0 - 6:.1f}" y="{y0 + 4.0:.1f}" text-anchor="end" font-size="11.0" font-weight="600" fill="{INK["muted"]}" font-family="{mono_fam}">100%</text>',
        f'<text x="11" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="11.8" font-weight="700" '
        f'fill="{INK["body"]}" transform="rotate(-90 11 {(y0 + y1) / 2:.1f})">{html.escape(lbl_y)}</text>',
        # X-axis regime labels (larger + bold key zones)
        f'<text x="{(x0 + x_rej) / 2:.1f}" y="{y1 + 19:.1f}" text-anchor="middle" font-size="11.0" font-weight="700" fill="{rej_color}">{html.escape(lbl_rej)}</text>',
        f'<text x="{(x_rej + x_acc) / 2:.1f}" y="{y1 + 19:.1f}" text-anchor="middle" font-size="10.8" font-weight="700" fill="{INK["body"]}">{html.escape(lbl_bor)}</text>',
        f'<text x="{x_acc + 3:.1f}" y="{y1 + 19:.1f}" text-anchor="start" font-size="10.6" font-weight="700" fill="{s2_color}">{html.escape(lbl_acc)}</text>',
        f'<text x="{(x_acc + x1) / 2:.1f}" y="{y1 + 19:.1f}" text-anchor="middle" font-size="10.4" font-weight="600" fill="{INK["muted"]}">{html.escape(lbl_top)}</text>',
        f'<text x="{x1:.1f}" y="{y1 + 19:.1f}" text-anchor="end" font-size="10.8" font-weight="700" fill="{s2_color}">{html.escape(lbl_best)}</text>',
        f'<text x="{(x0 + x1) / 2:.1f}" y="{h - 7:.1f}" text-anchor="middle" font-size="11.8" font-weight="700" fill="{INK["body"]}">{html.escape(lbl_x)}</text>',
        # Clean crosshairs showing Stage 1 (horizontal -> Y) and Stage 2 (vertical -> X), zero error bar
        f'<line x1="{x0:.1f}" y1="{y_s:.1f}" x2="{x_s:.1f}" y2="{y_s:.1f}" stroke="{s1_color}" stroke-width="1.15" stroke-dasharray="3,2.5" opacity="0.74"/>',
        f'<line x1="{x_s:.1f}" y1="{y_s:.1f}" x2="{x_s:.1f}" y2="{y1:.1f}" stroke="{s2_color}" stroke-width="1.2" stroke-dasharray="3,2.5" opacity="0.80"/>',
    ]

    # Clear separate axis callouts (larger bold font)
    s1_lbl_x = x0 + 6.0 if x_s > x0 + 124.0 else x_s + 9.0
    s1_lbl_y = y_s - 7.0 if y_s > y0 + 24.0 else y_s + 15.0
    parts.append(
        f'<text x="{s1_lbl_x:.1f}" y="{s1_lbl_y:.1f}" text-anchor="start" font-size="11.0" '
        f'font-weight="700" fill="{s1_color}" font-family="{mono_fam}" '
        f'paint-order="stroke" stroke="#FFFFFF" stroke-width="3.6" stroke-linejoin="round">{html.escape(s1_tag)}</text>'
    )
    if s2_tag:
        s2_anc = "end" if x_s > x1 - 96.0 else "start"
        s2_tx = x_s - 7.0 if s2_anc == "end" else x_s + 7.0
        parts.append(
            f'<text x="{s2_tx:.1f}" y="{y1 - 10.0:.1f}" text-anchor="{s2_anc}" font-size="11.0" '
            f'font-weight="700" fill="{s2_color}" font-family="{mono_fam}" '
            f'paint-order="stroke" stroke="#F4F6F8" stroke-width="3.6" stroke-linejoin="round">{html.escape(s2_tag)}</text>'
        )

    # Clean unified marker directly on the curve (no error bar)
    parts.extend(
        [
            f'<circle cx="{x_s:.1f}" cy="{y_s:.1f}" r="8.0" fill="{accent}" opacity="0.18"/>',
            f'<circle cx="{x_s:.1f}" cy="{y_s:.1f}" r="5.2" fill="{accent}" stroke="#FFFFFF" stroke-width="1.7"/>',
            "</svg>",
        ]
    )
    return "\n".join(parts)


def _render_hex_profile_svg(vm: dict[str, Any], accent: str, *, lang: str = "en") -> str:
    """Bold, generously sized 6-axis Peer-Anchored Hexagonal Profile with concentric hex-bin bands."""
    zh = lang == "zh"
    dim_pcts = vm["dim_pcts"]
    dim_ranks = vm["dim_ranks"]
    n_total = vm["k_refs"] + 1
    hex_dims = [d for d in ("overall", "novelty", "methodology", "experiments", "clarity", "veto_resistance") if d in dim_pcts]
    n_sides = len(hex_dims)
    if n_sides < 5:
        return _render_dotplot_svg(vm, accent, lang=lang, compact=True)

    w, h = 344, 282
    cx, cy = 172.0, 136.0
    radius = 86.0
    font_fam = (
        "'Noto Sans CJK SC','Source Han Sans SC','PingFang SC','Lato',sans-serif"
        if zh
        else "'Lato','Liberation Sans',sans-serif"
    )
    mono_fam = "'Liberation Mono',Consolas,monospace"
    short_en = {
        "overall": "Overall",
        "novelty": "Novelty",
        "methodology": "Method",
        "experiments": "Experiments",
        "clarity": "Clarity",
        "veto_resistance": "Veto Resist.",
    }
    short_zh = {
        "overall": "综合评价",
        "novelty": "创新性",
        "methodology": "方法严谨",
        "experiments": "实验验证",
        "clarity": "写作清晰",
        "veto_resistance": "抗拒稿力",
    }

    angles = [math.radians(-90.0 + (360.0 / n_sides) * i) for i in range(n_sides)]

    def _pt(r: float, ang: float) -> tuple[float, float]:
        return cx + r * math.cos(ang), cy + r * math.sin(ang)

    def _hex_poly(r: float) -> str:
        return " ".join(f"{_pt(r, a)[0]:.1f},{_pt(r, a)[1]:.1f}" for a in angles)

    parts = [
        f'<svg width="100%" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:{font_fam};">',
    ]

    ring_specs = [
        (1.00, "#FAF9F6", "#CFCAC0", "1.15", ""),
        (0.75, "#F2EFE9", "#DDD8CE", "0.9", ""),
        (0.50, "#FAF9F6", "#78716C", "1.25", ' stroke-dasharray="3.5,2.5"'),
        (0.25, "#F2EFE9", "#E5E0D6", "0.8", ""),
    ]
    for frac, fill_c, stroke_c, sw, dash in ring_specs:
        parts.append(
            f'<polygon points="{_hex_poly(radius * frac)}" fill="{fill_c}" '
            f'stroke="{stroke_c}" stroke-width="{sw}"{dash}/>'
        )

    for i in range(n_sides):
        x_out, y_out = _pt(radius, angles[i])
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_out:.1f}" y2="{y_out:.1f}" '
            f'stroke="#DDD8CE" stroke-width="0.9"/>'
        )
        mx, my = _pt(radius * 0.50, angles[i])
        nx, ny = _pt(radius * 0.50, angles[(i + 1) % n_sides])
        parts.append(
            f'<line x1="{(mx + nx) / 2:.1f}" y1="{(my + ny) / 2:.1f}" '
            f'x2="{(_pt(radius, angles[i])[0] + _pt(radius, angles[(i + 1) % n_sides])[0]) / 2:.1f}" '
            f'y2="{(_pt(radius, angles[i])[1] + _pt(radius, angles[(i + 1) % n_sides])[1]) / 2:.1f}" '
            f'stroke="#E6E2DA" stroke-width="0.75"/>'
        )

    x50, y50 = _pt(radius * 0.50, math.radians(-60.0))
    parts.append(
        f'<text x="{x50:.1f}" y="{y50 + 3:.1f}" text-anchor="middle" font-size="9.4" font-weight="600" '
        f'fill="{INK["muted"]}" font-family="{mono_fam}">50%</text>'
    )

    data_pts: list[tuple[float, float, float, str]] = []
    for i, dim in enumerate(hex_dims):
        pct = max(0.0, min(1.0, float(dim_pcts[dim])))
        r_val = radius * pct
        vx, vy = _pt(r_val, angles[i])
        data_pts.append((vx, vy, pct, dim))

    poly_str = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in data_pts)
    parts.append(
        f'<polygon points="{poly_str}" fill="{accent}" fill-opacity="0.16" '
        f'stroke="{accent}" stroke-width="2.3" stroke-linejoin="round"/>'
    )

    for vx, vy, pct, dim in data_pts:
        if pct < 0.25:
            dc = INK["crimson"]
        elif pct < 0.40:
            dc = INK["ochre"]
        elif dim == "overall" or pct >= 0.70:
            dc = accent
        else:
            dc = INK["black"]
        parts.append(f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="4.6" fill="{dc}" stroke="#FFFFFF" stroke-width="1.4"/>')

    for i, dim in enumerate(hex_dims):
        pct_int = int(round(max(0.0, min(1.0, float(dim_pcts[dim]))) * 100.0))
        mr = float(dim_ranks.get(dim, 0.0))
        lbl = short_zh[dim] if zh else short_en[dim]
        sub_lbl = f"#{mr:.1f} · {pct_int}%"
        ox, oy = _pt(radius, angles[i])
        cos_a, sin_a = math.cos(angles[i]), math.sin(angles[i])
        if abs(cos_a) < 0.20 and sin_a < 0:  # top
            tx, ty, anc = cx, oy - 24.0, "middle"
        elif abs(cos_a) < 0.20 and sin_a > 0:  # bottom
            tx, ty, anc = cx, oy + 18.0, "middle"
        elif cos_a > 0:  # right
            tx, ty, anc = ox + 8.5, oy - 3.0, "start"
        else:  # left
            tx, ty, anc = ox - 8.5, oy - 3.0, "end"

        is_weak = float(dim_pcts[dim]) < 0.40
        lbl_col = INK["ochre"] if is_weak else INK["black"]
        parts.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-size="12.2" '
            f'font-weight="700" fill="{lbl_col}">{html.escape(lbl)}</text>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{ty + 14.0:.1f}" text-anchor="{anc}" font-size="10.6" font-weight="600" '
            f'fill="{INK["muted"]}" font-family="{mono_fam}">{html.escape(sub_lbl)}</text>'
        )

    leg_txt = (
        f"虚线六边形 = 录用中位数 (50%) · {n_total - 1} 篇同行"
        if zh
        else f"Dashed hex = Accepted Median (50%) · {n_total - 1} peers"
    )
    parts.append(
        f'<text x="{cx:.1f}" y="{h - 7:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{INK["muted"]}">{html.escape(leg_txt)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_scale_svg(
    p_main_pct: float,
    lo_pct: float,
    hi_pct: float,
    pi_pct: float,
    cutoffs: dict[str, float],
    accent: str,
    *,
    lang: str = "en",
) -> str:
    """Minimalist 0%-100% number line: endpoints, venue average, soft 90% CI band, and exact draft marker."""
    del cutoffs
    w, h = 660, 52
    pad_l, pad_r = 22, 22
    span = w - pad_l - pad_r
    y_line = 26.0
    font_fam = (
        "'Noto Sans CJK SC','Source Han Sans SC','PingFang SC','Lato',sans-serif"
        if lang == "zh"
        else "'Lato','Liberation Sans',sans-serif"
    )
    mono_fam = "'Liberation Mono',Consolas,monospace"

    def _x(pct: float) -> float:
        return pad_l + (max(0.0, min(100.0, pct)) / 100.0) * span

    p_clamped = max(0.0, min(100.0, p_main_pct))
    lo_clamped = max(0.0, min(100.0, lo_pct))
    hi_clamped = max(0.0, min(100.0, hi_pct))
    x_p = _x(p_clamped)
    x_lo = _x(lo_clamped)
    x_hi = _x(hi_clamped)
    x_pi = _x(pi_pct)

    avg_lbl = f"会议均值 {pi_pct:.0f}%" if lang == "zh" else f"Venue avg {pi_pct:.0f}%"
    avg_x = max(pad_l + 44, min(w - pad_r - 44, x_pi))
    val_x = max(pad_l + 24, min(w - pad_r - 24, x_p))

    parts = [
        f'<svg width="100%" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:{font_fam};">',
        f'<line x1="{pad_l}" y1="{y_line:.1f}" x2="{w - pad_r}" y2="{y_line:.1f}" stroke="{INK["rule"]}" stroke-width="2" stroke-linecap="round"/>',
        f'<line x1="{pad_l}" y1="{y_line - 4:.1f}" x2="{pad_l}" y2="{y_line + 4:.1f}" stroke="#B8B3A9" stroke-width="1.2"/>',
        f'<line x1="{w - pad_r}" y1="{y_line - 4:.1f}" x2="{w - pad_r}" y2="{y_line + 4:.1f}" stroke="#B8B3A9" stroke-width="1.2"/>',
        f'<text x="{pad_l}" y="{y_line + 18:.1f}" text-anchor="start" font-size="9" fill="{INK["light"]}" font-family="{mono_fam}">0%</text>',
        f'<text x="{w - pad_r}" y="{y_line + 18:.1f}" text-anchor="end" font-size="9" fill="{INK["light"]}" font-family="{mono_fam}">100%</text>',
        f'<line x1="{x_pi:.1f}" y1="{y_line - 6.5:.1f}" x2="{x_pi:.1f}" y2="{y_line + 6.5:.1f}" stroke="{INK["muted"]}" stroke-width="1.2" stroke-dasharray="2.2,2.2"/>',
        f'<text x="{avg_x:.1f}" y="{y_line + 18:.1f}" text-anchor="middle" font-size="8.8" fill="{INK["muted"]}">{avg_lbl}</text>',
    ]

    if x_hi - x_lo > 2.0:
        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{y_line:.1f}" x2="{x_hi:.1f}" y2="{y_line:.1f}" '
            f'stroke="{accent}" stroke-width="5.5" stroke-linecap="round" opacity="0.24"/>'
        )

    parts.append(
        f'<text x="{val_x:.1f}" y="{y_line - 10.5:.1f}" text-anchor="middle" font-size="10.2" '
        f'font-weight="700" fill="{accent}" font-family="{mono_fam}">{p_main_pct:.1f}%</text>'
    )
    parts.append(f'<circle cx="{x_p:.1f}" cy="{y_line:.1f}" r="5.2" fill="{accent}"/>')
    parts.append(f'<circle cx="{x_p:.1f}" cy="{y_line:.1f}" r="2.0" fill="#FFFFFF"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def _render_oral_numberline_svg(pct_0_100: float, accent: str, *, cohort_lbl: str = "", lang: str = "en") -> str:
    """Minimalist 0%-100% accepted-score number line: endpoints, 50% tick, stem, and exact draft marker."""
    del cohort_lbl
    w, h = 440, 44
    pad_l, pad_r = 16, 16
    span = w - pad_l - pad_r
    y_line = 22.0
    font_fam = (
        "'Noto Sans CJK SC','Source Han Sans SC','PingFang SC','Lato',sans-serif"
        if lang == "zh"
        else "'Lato','Liberation Sans',sans-serif"
    )
    mono_fam = "'Liberation Mono',Consolas,monospace"

    def _x(val: float) -> float:
        return pad_l + (max(0.0, min(100.0, val)) / 100.0) * span

    v = max(0.0, min(100.0, pct_0_100))
    x_v = _x(v)
    x50 = _x(50.0)
    val_x = max(pad_l + 18, min(w - pad_r - 18, x_v))

    parts = [
        f'<svg width="100%" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:{font_fam};">',
        f'<line x1="{pad_l}" y1="{y_line:.1f}" x2="{w - pad_r}" y2="{y_line:.1f}" stroke="{INK["rule"]}" stroke-width="2" stroke-linecap="round"/>',
        f'<line x1="{pad_l}" y1="{y_line:.1f}" x2="{x_v:.1f}" y2="{y_line:.1f}" stroke="{accent}" stroke-width="2.8" stroke-linecap="round" opacity="0.55"/>',
        f'<line x1="{pad_l}" y1="{y_line - 3.5:.1f}" x2="{pad_l}" y2="{y_line + 3.5:.1f}" stroke="#B8B3A9" stroke-width="1.1"/>',
        f'<line x1="{x50:.1f}" y1="{y_line - 3.5:.1f}" x2="{x50:.1f}" y2="{y_line + 3.5:.1f}" stroke="#B8B3A9" stroke-width="1.1"/>',
        f'<line x1="{w - pad_r}" y1="{y_line - 3.5:.1f}" x2="{w - pad_r}" y2="{y_line + 3.5:.1f}" stroke="#B8B3A9" stroke-width="1.1"/>',
        f'<text x="{pad_l}" y="{y_line + 16:.1f}" text-anchor="start" font-size="8.6" fill="{INK["light"]}" font-family="{mono_fam}">0%</text>',
        f'<text x="{x50:.1f}" y="{y_line + 16:.1f}" text-anchor="middle" font-size="8.6" fill="{INK["light"]}" font-family="{mono_fam}">50%</text>',
        f'<text x="{w - pad_r}" y="{y_line + 16:.1f}" text-anchor="end" font-size="8.6" fill="{INK["light"]}" font-family="{mono_fam}">100%</text>',
        f'<text x="{val_x:.1f}" y="{y_line - 9:.1f}" text-anchor="middle" font-size="9.6" font-weight="700" fill="{accent}" font-family="{mono_fam}">{v:.0f}%</text>',
        f'<circle cx="{x_v:.1f}" cy="{y_line:.1f}" r="4.6" fill="{accent}"/>',
        f'<circle cx="{x_v:.1f}" cy="{y_line:.1f}" r="1.8" fill="#FFFFFF"/>',
        "</svg>",
    ]
    return "\n".join(parts)


def _oral_stage2_html(
    oral: dict[str, Any],
    *,
    venue: str,
    tier_label: str,
    accent: str,
    zh: bool,
    section: int,
) -> tuple[str, str, float | None, str]:
    """Render Stage-2 Accepted Score hero block, Part-II breakdown, score pct, and S-curve caption."""
    if oral.get("status") != "scored":
        return "", "", None, ""

    cohort_lbl = str(oral.get("cohort_label_zh" if zh else "cohort_label") or ("口头报告" if zh else "Oral"))
    refs = oral.get("references") or []
    k_refs = int(oral.get("k_refs") or len(refs) or 10)
    ref_year = oral.get("ref_year")
    venue_ref = f"{venue} {ref_year}" if ref_year else venue

    pw = oral.get("pairwise") or {}
    details = pw.get("anchor_details") or []
    wins = sum(1 for d in details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
    ties = sum(1 for d in details if d.get("outcome") == "TIE")
    losses = len(details) - wins - ties

    mr = 0.0
    if oral.get("accepted_score") is not None or oral.get("overall_percentile") is not None:
        raw_pct = float(oral.get("overall_percentile") if oral.get("overall_percentile") is not None else oral["accepted_score"]) * 100.0
        pct_100 = float(oral.get("accepted_score") if oral.get("accepted_score") is not None else oral["overall_percentile"]) * 100.0
        mr = float(oral.get("overall_mean_rank") or 0.0)
        meta_bits = [f"#{mr:.1f}/{k_refs + 1}"]
    else:
        raw_pct = float(oral.get("raw_score") or 0.0) * 100.0
        pct_100 = raw_pct
        meta_bits = []
    if details:
        meta_bits.append(f"{wins} 胜 {ties} 平 {losses} 负" if zh else f"{wins}W {ties}T {losses}L")
    meta_str = " · ".join(meta_bits)

    rec_off = float(oral.get("recency_logit_offset") or 0.0)
    eye = "第二阶段 · 录用论文内得分" if zh else "Stage 2 · Accepted Score"
    mix = str(oral.get("basket_mix_zh" if zh else "basket_mix") or "")
    mix_clause = f"（{mix}）" if (zh and mix) else (f" ({mix})" if mix else "")
    aw_st = oral.get("award_standing") or {}
    n_aw = int(aw_st.get("n_awards") or 0)
    aw_beat = int(aw_st.get("beaten") or 0)
    if n_aw > 0:
        hero_line1 = f"超过 {aw_beat}/{n_aw} 篇最佳论文" if zh else f"Beat {aw_beat} of {n_aw} Best Papers"
        hero_line2 = (
            f"顶档同行排名第 {mr:.1f}/{k_refs + 1}"
            if zh
            else f"Rank #{mr:.1f} of {k_refs + 1} top peers"
        )
    else:
        hero_line1 = f"第 {mr:.1f}/{k_refs + 1} 名" if zh else f"Rank #{mr:.1f} of {k_refs + 1}"
        hero_line2 = f"对比 {k_refs} 篇 {venue_ref} {cohort_lbl}" if zh else f"vs. {k_refs} {venue_ref} {cohort_lbl} peers"
    cap = (
        "数据显示 AI 辅助科研拉高了近年投稿质量，第二阶段得分越高越稳健（不改变上方录用概率）。"
        if zh
        else "Data shows AI-assisted research has raised recent draft quality — a higher Stage 2 score means a safer margin (Acceptance Probability unchanged)."
    )
    card_block = f"""
      <div class="card-divider"></div>
      <div class="stage2-box">
        <div class="stage2-eye">{html.escape(eye)}</div>
        <div class="stage2-big">{pct_100:.0f}%</div>
        <div class="stage2-meta">
          <strong>{html.escape(hero_line1)}</strong><br/>
          {html.escape(hero_line2)}
        </div>
      </div>
    """

    # Part II — Detailed breakdown (6-aspect table + #2/#5/#8 duels + peer list)
    rk = oral.get("ranking") or {}
    dim_pcts = rk.get("dim_percentiles") or {}
    dim_ranks = rk.get("dim_mean_ranks") or {}
    dim_html = ""
    if dim_pcts:
        o_dims = [d for d in (DIMENSIONS_V2 if "veto_resistance" in dim_pcts else DIMENSIONS) if d in dim_pcts]
        dim_cells = []
        for d in o_dims:
            dlbl = _ZH_DIM_LABELS.get(d, d.replace("_", " ").title()) if zh else d.replace("_", " ").title()
            dpct = int(round(float(dim_pcts[d]) * 100.0))
            dmr = float(dim_ranks.get(d, 0.0))
            dim_cells.append(
                f'<div class="s2-dim-cell"><span>{html.escape(dlbl)}</span>'
                f'<strong>#{dmr:.1f}/{k_refs + 1} · {dpct}%</strong></div>'
            )
        dim_html = f'<div class="s2-dim-grid">{"".join(dim_cells)}</div>'

    def _peer_tier_badge(rmeta: dict[str, Any]) -> str:
        t_raw = str(rmeta.get("tier") or cohort_lbl).lower()
        aw_nm = str(rmeta.get("award_name") or "").strip()
        if t_raw == "award":
            if zh:
                return "最佳/获奖" if not aw_nm else _zh_award_name(aw_nm)
            return aw_nm or "Best / Award"
        if zh:
            return {"oral": "口头报告", "spotlight": "Spotlight"}.get(t_raw, cohort_lbl)
        return t_raw.title()

    duel_html = ""
    if details:
        ref_by_id = {str(r.get("paper_id") or ""): r for r in refs}
        cols = ("高分对照论文", "类别", "本稿在前 / 在后", "结果") if zh else ("Top-Tier Anchor", "Tier", "Draft first / second", "Result")
        hdr = "".join(f"<th>{c}</th>" for c in cols)
        rows = []
        for idx_o, duel in enumerate(details):
            rkey = str(duel.get("ref_key") or "")
            rmeta = ref_by_id.get(rkey) or (refs[idx_o] if idx_o < len(refs) else {})
            rtitle = html.escape(_clean_peer_name(str(rmeta.get("title") or rkey or f"Peer #{idx_o + 1}")))
            rtier = _peer_tier_badge(rmeta)
            out_raw = str(duel.get("outcome") or ("WIN" if duel.get("cand_won") else "LOSS")).upper()
            res_lbl = {"WIN": "胜", "TIE": "平", "LOSS": "负"}.get(out_raw, out_raw) if zh else out_raw.title()
            res_col = INK["green"] if out_raw == "WIN" else (INK["crimson"] if out_raw == "LOSS" else INK["ochre"])
            rows.append(
                f'<tr><td>{rtitle}</td><td>{html.escape(rtier)}</td>'
                f'<td>{order_margins(duel)}</td><td style="color:{res_col};">{res_lbl}</td></tr>'
            )
        duel_html = f'<table class="oral-table"><thead><tr>{hdr}</tr></thead><tbody>{"".join(rows)}</tbody></table>'

    peer_list_html = ""
    if refs:
        peer_items = []
        for i, r in enumerate(refs, start=1):
            t_badge = _peer_tier_badge(r)
            is_aw = str(r.get("tier") or "").lower() == "award"
            rk_str = f" · #{float(r['blind_mean_rank']):.1f}" if r.get("blind_mean_rank") is not None else ""
            tag_html = (
                f' <strong style="color:{INK["navy"]};font-size:8pt;">[{html.escape(t_badge)}{rk_str}]</strong>'
                if is_aw
                else (f' <span style="color:{INK["light"]};font-size:8pt;">[{html.escape(t_badge)}{rk_str}]</span>')
            )
            peer_items.append(
                f'<li><span class="ref-n">{i:02d}</span><span>{html.escape(_clean_peer_name(str(r.get("title") or r.get("paper_id") or "")))}{tag_html}</span></li>'
            )
        peer_hdr = (
            f"第二阶段 {k_refs} 篇独立高分参考论文{mix_clause}"
            if zh
            else f"Stage 2 disjoint top-tier cohort ({mix or f'{k_refs} peers'})"
        )
        peer_list_html = f'<div class="s2-peers-head">{html.escape(peer_hdr)}</div><ol class="ref-list">{"".join(peer_items)}</ol>'

    sec_title = f"{cohort_lbl}高分站位" if zh else f"Stage 2 · {cohort_lbl} Standing"
    sec_sub = (
        f"并行对比 {k_refs} 篇独立{cohort_lbl}论文<br/>重用第一阶段盲审框架"
        if zh
        else f"Benchmarked vs. {k_refs} disjoint {cohort_lbl} peers<br/>Same blind Stage A+B+C protocol"
    )
    detail_section = f"""
    <section class="ed-row">
      <div class="ed-left">
        <div class="ed-num">{section:02d}</div>
        <div class="ed-title">{html.escape(sec_title)}</div>
        <div class="ed-sub">{sec_sub}</div>
      </div>
      <div class="ed-right">
        {dim_html}
        {duel_html}
        {peer_list_html}
      </div>
    </section>
    """
    return card_block, detail_section, pct_100, cap


def _render_dotplot_svg(vm: dict[str, Any], accent: str, *, lang: str = "en", compact: bool = False) -> str:
    """Understated Tufte-style hairline dot plot across 6 dimensions vs. accepted peer median."""
    dims = vm["active_dims"]
    dim_pcts = vm["dim_pcts"]
    dim_ranks = vm["dim_ranks"]
    n_total = vm["k_refs"] + 1

    ordered = [d for d in dims if d != "overall"] + (["overall"] if "overall" in dims else [])
    row_h = 26 if compact else 33
    top_pad = 20 if compact else 26
    extra_gap = (8 if compact else 12) if "overall" in ordered and len(ordered) > 1 else 0
    total_h = top_pad + len(ordered) * row_h + extra_gap + 6

    w = 660
    label_w = 136
    x0 = label_w + 14
    plot_w = 376
    x_end = x0 + plot_w
    x50 = x0 + 0.50 * plot_w
    x75 = x0 + 0.75 * plot_w
    val_x = x_end + 18
    y_bot = total_h - 4

    font_fam = (
        "'Noto Sans CJK SC','Source Han Sans SC','PingFang SC','Lato',sans-serif"
        if lang == "zh"
        else "'Lato','Liberation Sans',sans-serif"
    )
    med_lbl = "录用中位数" if lang == "zh" else "Accepted Median"
    top_lbl = "前 25%" if lang == "zh" else "Top 25%"

    parts = [
        f'<svg width="100%" viewBox="0 0 {w} {total_h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:{font_fam};">',
        f'<text x="{x0}" y="13" font-size="9" fill="{INK["light"]}">0%</text>',
        f'<text x="{x50:.1f}" y="13" text-anchor="middle" font-size="9.2" font-weight="700" fill="{INK["muted"]}">{med_lbl}</text>',
        f'<text x="{x75:.1f}" y="13" text-anchor="middle" font-size="9" fill="{INK["light"]}">{top_lbl}</text>',
        f'<text x="{x_end}" y="13" text-anchor="end" font-size="9" fill="{INK["light"]}">100%</text>',
        f'<line x1="{x50:.1f}" y1="20" x2="{x50:.1f}" y2="{y_bot}" stroke="#C7C2B8" stroke-width="1" stroke-dasharray="2.5,3"/>',
        f'<line x1="{x75:.1f}" y1="20" x2="{x75:.1f}" y2="{y_bot}" stroke="#DFDCD4" stroke-width="1" stroke-dasharray="2.5,3"/>',
    ]

    cur_y = top_pad
    for dim in ordered:
        if dim == "overall" and extra_gap:
            parts.append(f'<line x1="0" y1="{cur_y + 2}" x2="{w}" y2="{cur_y + 2}" stroke="{INK["rule"]}" stroke-width="0.9"/>')
            cur_y += extra_gap

        pct = max(0.0, min(1.0, float(dim_pcts[dim])))
        mr = float(dim_ranks.get(dim, 0.0))
        lbl = _ZH_DIM_LABELS.get(dim, dim.replace("_", " ").title()) if lang == "zh" else dim.replace("_", " ").title()
        is_overall = dim == "overall"
        cy = cur_y + row_h / 2.0
        dot_x = x0 + pct * plot_w

        # Sharp fine baseline track + subtle stem from 0 to dot
        parts.append(f'<line x1="{x0}" y1="{cy:.1f}" x2="{x_end}" y2="{cy:.1f}" stroke="{INK["rule_soft"]}" stroke-width="2"/>')
        stem_color = accent if is_overall else ("#44403C" if pct >= 0.50 else "#A8A29E")
        parts.append(f'<line x1="{x0}" y1="{cy:.1f}" x2="{dot_x:.1f}" y2="{cy:.1f}" stroke="{stem_color}" stroke-width="{2.4 if is_overall else 1.8}"/>')

        # Rounded data dot
        if is_overall:
            parts.append(f'<circle cx="{dot_x:.1f}" cy="{cy:.1f}" r="6.2" fill="{accent}"/>')
        else:
            dot_c = accent if pct >= 0.75 else (INK["black"] if pct >= 0.50 else INK["crimson"] if pct < 0.30 else INK["ochre"])
            parts.append(f'<circle cx="{dot_x:.1f}" cy="{cy:.1f}" r="4.8" fill="{dot_c}"/>')

        # Dimension label
        parts.append(
            f'<text x="0" y="{cy + 4:.1f}" font-size="11.2" font-weight="{"700" if is_overall else "400"}" fill="{INK["black"]}">{html.escape(lbl)}</text>'
        )

        # Clean right-aligned tabular rank & percentile (no heavy box border)
        pct_int = int(round(pct * 100))
        parts.append(
            f'<text x="{val_x}" y="{cy + 4:.1f}" font-size="10.2" font-weight="{"700" if is_overall else "600"}" '
            f'fill="{INK["black"]}" font-family="\'Liberation Mono\',Consolas,monospace">#{mr:.1f}/{n_total}</text>'
        )
        parts.append(
            f'<text x="{w}" y="{cy + 4:.1f}" text-anchor="end" font-size="10" font-weight="{"700" if is_overall else "400"}" '
            f'fill="{INK["muted"]}" font-family="\'Liberation Mono\',Consolas,monospace">{pct_int}%</text>'
        )
        cur_y += row_h

    parts.append("</svg>")
    return "\n".join(parts)


def _render_mini_margin_svg(margin: float, outcome: str, *, scale: float = 3.0) -> str:
    """Delicate inline hairline margin indicator scaled cleanly by max magnitude."""
    cap = max(float(scale), 1.0)
    m = max(-cap, min(cap, float(margin)))
    w, h = 92, 16
    pad = 6
    inner = w - 2 * pad
    mid = w / 2.0
    cy = h / 2.0
    c = INK["green"] if outcome == "WIN" else (INK["crimson"] if outcome == "LOSS" else INK["ochre"])
    dot_x = mid + (m / cap) * (inner / 2.0)
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="vertical-align:middle;">'
        f'<line x1="{pad}" y1="{cy}" x2="{w - pad}" y2="{cy}" stroke="{INK["rule"]}" stroke-width="1.2"/>'
        f'<line x1="{mid}" y1="3" x2="{mid}" y2="{h - 3}" stroke="{INK["black"]}" stroke-width="1.1"/>'
        f'<line x1="{mid}" y1="{cy}" x2="{dot_x:.1f}" y2="{cy}" stroke="{c}" stroke-width="2.4"/>'
        f'<circle cx="{dot_x:.1f}" cy="{cy}" r="3.4" fill="{c}"/>'
        f'</svg>'
    )


def venue_fit_note(payload: dict[str, Any], *, lang: str = "en") -> str:
    """One sentence on the scope adjustment, or "" when the venue-fit stage did not run."""
    fit = payload.get("venue_fit")
    cal = payload.get("calibration") or {}
    merit = cal.get("merit") or {}
    if not isinstance(fit, dict) or fit.get("fit_factor") is None or not isinstance(merit.get("p_accept"), (int, float)):
        return ""
    p_in = 100 * float(merit["p_accept"])
    p_adj = 100 * float(cal.get("p_accept", merit["p_accept"]))
    label = str(fit.get("fit_level_label") or fit.get("fit_level") or "")
    if lang == "zh":
        return (f"会议契合度：{label}（系数 {float(fit['fit_factor']):.2f}）；"
                f"在范围内的录用概率 {p_in:.1f}%，按范围调整后为 {p_adj:.1f}%。")
    return (f"Venue fit: {label} (factor {float(fit['fit_factor']):.2f}); "
            f"P(Accept | in scope) {p_in:.1f}% becomes {p_adj:.1f}% after the scope adjustment.")


def build_report_html(payload: dict[str, Any], *, lang: str = "en") -> str:
    """Build print-ready 2-part editorial HTML/CSS/SVG (Part I: Review Card, Part II: Review Feedback)."""
    is_zh = str(lang or "en").lower().startswith("zh")
    lang_code = "zh" if is_zh else "en"
    vm = _extract_normalized_metrics(payload)
    pos = vm["pos"]
    tier_idx = int(pos["tier_index"])
    tier_label_en = str(pos["label"])
    tier_label = _ZH_TIER_LABELS.get(tier_label_en, tier_label_en) if is_zh else tier_label_en
    accent = _verdict_color(tier_idx)

    p_main = vm["p_main"] * 100.0
    lo_main = vm["lo_main"] * 100.0
    hi_main = vm["hi_main"] * 100.0
    p_ss = vm["p_ss"] * 100.0
    is_borda = bool(vm.get("is_borda", False))
    borda_m = float(vm.get("borda_mean", 0.5))
    pi_pct = vm["pi_v"] * 100.0
    lift = float(pos["lift_vs_prior"])
    n_total = vm["k_refs"] + 1

    # Subtle protocol verification text (no loud SaaS pill!)
    audit = vm["audit"]
    override_note = ""
    if audit is None:
        proto_ok = vm["k_refs"] >= 10 and vm["n_perm"] >= 3
        status_dot = INK["green"] if proto_ok else INK["muted"]
        if is_zh:
            status_txt = f"标准流程核验 · {vm['k_refs']} 篇同行" if proto_ok else f"基准评测 · {vm['k_refs']} 篇同行"
        else:
            status_txt = f"Verified · {vm['k_refs']} peers" if proto_ok else f"Benchmark · {vm['k_refs']} peers"
    elif audit.get("status_label") == "PAGE LIMIT REJECT":
        status_dot = INK["crimson"]
        status_txt = "正文页数不足直接拒稿 · 0 LLM tokens" if is_zh else "Page Limit Gate Reject · 0 LLM tokens"
    elif audit.get("compliant", True):
        status_dot = INK["green"]
        mode_tag = str(audit.get("token_mode") or "standard").strip().lower()
        mode_suffix_zh = "（省量模式）" if mode_tag == "save" else ""
        mode_suffix_en = " [Save Mode]" if mode_tag == "save" else ""
        if is_zh:
            status_txt = f"标准流程核验{mode_suffix_zh} · {audit['k_refs']} 篇同行 · {audit['permutations']} 轮"
        else:
            status_txt = f"Verified{mode_suffix_en} · {audit['k_refs']} peers, {audit['permutations']} runs"
    else:
        status_dot = INK["crimson"]
        reason = html.escape(str(audit.get("override_reason") or ("自定义流程覆盖" if is_zh else "Custom override")))
        if is_zh:
            status_txt = f"非标准流程覆盖（{audit['k_refs']} 篇同行）"
            override_note = f'<div class="override-note"><strong>非标准流程覆盖：</strong>{reason}</div>'
        else:
            status_txt = f"Non-Standard Override ({audit['k_refs']} peers)"
            override_note = f'<div class="override-note"><strong>Non-Standard Protocol Override:</strong> {reason}</div>'

    sanity = vm.get("sanity") or {}
    sanity_align = sanity.get("alignment") or {}
    sanity_status = str(sanity.get("status") or "").lower()
    if sanity_status in {"warn", "fail"}:
        banner_msg = html.escape(str(sanity.get("summary_zh" if is_zh else "summary") or ""))
        if banner_msg:
            b_col = INK["crimson"] if sanity_status == "fail" else INK["ochre"]
            b_lbl = (
                ("分辨力门禁未通过（已覆盖）：" if sanity_status == "fail" else "分辨力提示：")
                if is_zh
                else ("Sanity Check FAILED (Overridden):" if sanity_status == "fail" else "Sanity Check Notice:")
            )
            override_note += (
                f'<div class="override-note" style="border-color:{b_col};color:{b_col};">'
                f"<strong>{b_lbl}</strong> {banner_msg}</div>"
            )
    if vm.get("support_warnings"):
        sw_msg = html.escape("; ".join(str(w) for w in vm["support_warnings"]))
        sw_lbl = "外推告警：" if is_zh else "Calibration Support Warning:"
        override_note += (
            f'<div class="override-note" style="border-color:{INK["ochre"]};color:{INK["ochre"]};">'
            f"<strong>{sw_lbl}</strong> {sw_msg}</div>"
        )

    fit_note = venue_fit_note(payload, lang="zh" if is_zh else "en")
    if fit_note:
        override_note += (
            f'<div class="override-note" style="border-color:{INK["ochre"]};color:{INK["ochre"]};">'
            f"{html.escape(fit_note)}</div>"
        )

    # Brief, human-readable 2-sentence Review Card summary
    pw = vm["pairwise"]
    has_pw = bool(pw and pw.get("anchor_details"))
    pw_clause = ""
    if has_pw:
        details = pw["anchor_details"]
        wins = sum(1 for d in details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
        ties = sum(1 for d in details if d.get("outcome") == "TIE")
        losses = len(details) - wins - ties
        if is_zh:
            pw_clause = f"在直接同行两两对抗中取得 {wins} 胜 {ties} 平 {losses} 负。" if ties else f"在直接同行两两对抗中赢下 {wins}/{len(details)} 场。"
        else:
            pw_clause = f" In direct head-to-head comparisons against accepted peers, it finished {wins}–{ties}–{losses}." if ties else f" In direct head-to-head comparisons, it won {wins} of {len(details)} matchups against accepted peers."

    is_page_limit_reject = bool((payload.get("calibration") or {}).get("page_limit_rejected"))
    if is_page_limit_reject:
        card_summary = (
            "稿件未通过预检正文页数门控（0 LLM token 直接拒稿），未执行同行排名与学术评审。"
            if is_zh
            else "Rejected by the pre-evaluation main-body page-limit gate (0 LLM tokens); no peer ranking or scientific evaluation was performed."
        )
    elif is_zh:
        base_sum = _ZH_TIER_SUMMARIES.get(tier_idx, str(pos.get("summary", "")))
        s2_gate = f"{pos['stage2_gate_note_zh']}" if (pos.get("stage2_capped") and pos.get("stage2_gate_note_zh")) else ""
        card_summary = (
            f"{base_sum}与 {vm['k_refs']} 篇 {vm['venue']} 往年录用论文匿名对比后，"
            f"本稿综合排名第 {vm['overall_rank']:.1f}/{n_total} 位"
            f"（约为该会议 {pi_pct:.1f}% 历史录用率的 {lift:.2f} 倍）。{pw_clause}{s2_gate}{veto_cap_note(pos, lang='zh')}"
        )
    else:
        s2_gate = f" {pos['stage2_gate_note']}" if (pos.get("stage2_capped") and pos.get("stage2_gate_note")) else ""
        veto_note = f" {veto_cap_note(pos)}" if pos.get("veto_capped") else ""
        card_summary = (
            f"{pos.get('summary', '')} "
            f"Evaluated blindly against {vm['k_refs']} accepted {vm['venue']} papers, this manuscript ranks "
            f"#{vm['overall_rank']:.1f} of {n_total} ({lift:.2f}× the venue's {pi_pct:.1f}% acceptance rate).{pw_clause}{s2_gate}{veto_note}"
        )
    s2_status = "" if is_page_limit_reject else (oral_summary(vm["oral"], lang=lang_code) if vm["oral"].get("status") != "scored" else "")
    if s2_status:
        card_summary += s2_status if is_zh else f" {s2_status}"

    # Part II — Strengths & Revisions
    dos = vm["dossier"]
    strengths = list(dos.get("key_strengths") or [])[:4]
    weaknesses = list(dos.get("key_weaknesses_and_gaps") or [])[:4]
    strength_li = "".join(f'<li>{html.escape(str(s))}</li>' for s in strengths) or (
        f"<li>{'暂无记录的相对优势项。' if is_zh else 'No specific peer-advantage highlights recorded.'}</li>"
    )
    weakness_li = "".join(
        f'<li><span class="rev-num">{i}.</span><span>{html.escape(str(w))}</span></li>'
        for i, w in enumerate(weaknesses, start=1)
    ) or f'<li><span class="rev-num">1.</span><span>{"暂无记录的优先修改项。" if is_zh else "No priority revisions recorded."}</span></li>'

    # Committee Forecast (clean editorial prose, NO boxes or left stripes!)
    champ_raw = str(dos.get("champion_strength") or "")
    champ_s = _ZH_CHAMP_LABELS.get(champ_raw, champ_raw or "—") if is_zh else (champ_raw.replace("_", " ").title() or "—")
    champ_r = html.escape(str(dos.get("champion_reason") or ("暂无支持意见记录。" if is_zh else "No champion assessment recorded.")))
    flaw_raw = str(dos.get("fatal_flaw_severity") or "")
    flaw_s = _ZH_FLAW_LABELS.get(flaw_raw, flaw_raw or "—") if is_zh else (flaw_raw.replace("_", " ").title() or "—")
    flaw_r = html.escape(str(dos.get("fatal_flaw_reason") or ("未发现明显致命方法缺陷。" if is_zh else "No major methodological veto identified.")))

    # Head-to-Head Peer Comparisons (Part II Section 04, clean editorial layout)
    pw_section_html = ""
    if has_pw:
        details = pw["anchor_details"]
        peer_labels = {
            str(r["paper_id"]): f"{i:02d} · {_clean_peer_name(str(r['title']))}"
            for i, r in enumerate((audit or {}).get("references", []), start=1)
            if r.get("paper_id") and r.get("title")
        }
        wins = sum(1 for d in details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
        ties = sum(1 for d in details if d.get("outcome") == "TIE")
        losses = len(details) - wins - ties
        if is_zh:
            rec_sub = f"{wins} 胜 · {ties} 平 · {losses} 负"
            order_sub = "双向 A/B 与 B/A 换位裁决"
        else:
            rec_sub = f"{wins} wins · {ties} tie · {losses} losses" if ties == 1 else f"{wins} wins · {ties} ties · {losses} losses"
            order_sub = "Both A/B &amp; B/A orders"
        duel_blocks = []
        for idx_d, d in enumerate(details):
            out_raw = d.get("outcome")
            if out_raw == "TIE":
                out_key, out_lbl, out_c = "TIE", ("平" if is_zh else "Tie"), INK["ochre"]
            elif out_raw == "WIN" or (out_raw is None and d.get("cand_won")):
                out_key, out_lbl, out_c = "WIN", ("胜" if is_zh else "Win"), INK["green"]
            else:
                out_key, out_lbl, out_c = "LOSS", ("负" if is_zh else "Loss"), INK["crimson"]
            has_margin_scale = bool(pw.get("has_margin_scale", True))
            margin = float(d.get("cand_margin", 0.0))
            if not has_margin_scale:
                margin = 1.0 if out_key == "WIN" else (-1.0 if out_key == "LOSS" else 0.0)
            ref_key = str(d.get("ref_key", f"Peer #{idx_d+1}"))
            peer_lbl = peer_labels.get(ref_key) or _clean_peer_name(ref_key)
            reason = html.escape(str(d.get("verdict_reason", "")).strip())
            mini_svg = _render_mini_margin_svg(margin, out_key, scale=3.0 if has_margin_scale else 1.0)
            vs_prefix = "对比 " if is_zh else "vs. "
            duel_val_lbl = f"{out_lbl} ({margin:+.1f})" if has_margin_scale else out_lbl
            duel_blocks.append(
                f'<div class="duel-item">'
                f'  <div class="duel-head">'
                f'    <span class="duel-peer">{vs_prefix}{html.escape(peer_lbl)}</span>'
                f'    <span class="duel-score">'
                f'      {mini_svg}'
                f'      <strong style="color:{out_c};">{duel_val_lbl}</strong>'
                f'    </span>'
                f'  </div>'
                f'  <p class="duel-body">{reason}</p>'
                f'</div>'
            )
        pw_section_html = f"""
        <section class="ed-row">
          <div class="ed-left">
            <div class="ed-num">04</div>
            <div class="ed-title">{"同行两两对抗" if is_zh else "Peer Duels"}</div>
            <div class="ed-sub">{html.escape(rec_sub)}<br/>{order_sub}</div>
          </div>
          <div class="ed-right">
            {"".join(duel_blocks)}
          </div>
        </section>
        """

    next_sec = 5 if has_pw else 4
    stage2_card_html, stage2_detail_html, s2_score_pct, stage2_cap = _oral_stage2_html(
        vm["oral"],
        venue=vm["venue"],
        tier_label=tier_label,
        accent=accent,
        zh=is_zh,
        section=next_sec,
    )

    # Quiet Reference Pool section (when present in audit)
    ref_section_html = ""
    if audit and audit.get("references"):
        sec_num = f"{next_sec + (1 if stage2_detail_html else 0):02d}"
        sources = format_peer_provenance(audit.get("provenance_counts") or {}, lang=lang_code)
        align_sub = ""
        if sanity_align.get("available"):
            conc_pct = float(sanity_align["concordance"]) * 100.0
            d_val = float(sanity_align["somers_d"])
            tied_cnt = int(sanity_align.get("tied_pairs") or 0)
            exp_c = sanity_align.get("expected_concordance")
            p_u = sanity_align.get("p_value_upper")
            p_l = sanity_align.get("p_value_lower")
            if is_zh:
                pair_s = (
                    f"{sanity_align['concordant_pairs']}/{sanity_align['n_pairs']} 胜、{tied_cnt} 平"
                    if tied_cnt > 0
                    else f"{sanity_align['concordant_pairs']}/{sanity_align['n_pairs']} 对"
                )
                extra_s = (
                    f"，会议噪声预期 ~{float(exp_c)*100:.0f}%"
                    if exp_c
                    else (
                        f"，p_low={float(p_l):.4f}"
                        if sanity_status == "fail" and p_l is not None
                        else (f"，p_up={float(p_u):.4f}" if p_u is not None else "")
                    )
                )
                align_sub = f"同行层级对齐度 {conc_pct:.0f}%（D={d_val:+.2f}，{pair_s}{extra_s}）"
            else:
                pair_s = (
                    f"{sanity_align['concordant_pairs']}/{sanity_align['n_pairs']}, {tied_cnt} ties"
                    if tied_cnt > 0
                    else f"{sanity_align['concordant_pairs']}/{sanity_align['n_pairs']} pairs"
                )
                extra_s = (
                    f", venue-noise expectation ~{float(exp_c)*100:.0f}%"
                    if exp_c
                    else (
                        f", perm p_lower={float(p_l):.4f}"
                        if sanity_status == "fail" and p_l is not None
                        else (f", perm p_upper={float(p_u):.4f}" if p_u is not None else "")
                    )
                )
                align_sub = f"Peer Alignment {conc_pct:.0f}% (D={d_val:+.2f}, {pair_s}{extra_s})"
        elif sanity:
            align_sub = (
                "同行层级对齐度：未验证（参考池层级对比不足）"
                if is_zh
                else "Peer Alignment: N/A (insufficient tier contrast; runtime gate unverified)"
            )
        ref_items = "".join(
            f'<li><span class="ref-n">{i:02d}</span><span>{html.escape(_clean_peer_name(str(r.get("title") or r.get("paper_id") or "")))}'
            + (f' <em>[{html.escape(str(r["tier"]).title())}]</em>' if r.get("tier") else "")
            + "</span></li>"
            for i, r in enumerate(audit["references"], start=1)
        )
        ref_meta_line = " · ".join(part for part in (sources, align_sub) if part)
        ref_section_html = f"""
        <section class="ed-row ed-row-keep">
          <div class="ed-left">
            <div class="ed-num">{sec_num}</div>
            <div class="ed-title">{"参考论文清单" if is_zh else "Reference Pool"}</div>
            <div class="ed-sub">{f"{len(audit['references'])} 篇同领域往年录用论文" if is_zh else f"{len(audit['references'])} same-field accepted papers"}</div>
          </div>
          <div class="ed-right">
            {f'<p class="ed-sub">{html.escape(ref_meta_line)}</p>' if ref_meta_line else ""}
            <ol class="ref-list">{ref_items}</ol>
          </div>
        </section>
        """

    today_str = date.today().strftime("%Y-%m-%d") if is_zh else date.today().strftime("%d %b %Y")
    has_stage2 = bool(stage2_card_html)
    rec_off = float(vm.get("recency_offset") or 0.0)
    scurve_svg = _render_positioning_scurve_svg(
        p_main,
        lo_main,
        hi_main,
        pi_pct,
        pos.get("venue_cutoffs") or {},
        accent,
        s2_score_pct=s2_score_pct,
        lang=lang_code,
    )
    hex_profile_svg = _render_hex_profile_svg(vm, accent, lang=lang_code)
    rec_foot = (
        (f" · 跨年校正 {rec_off:+.2f}" if is_zh else f" · Prior-yr adj {rec_off:+.2f}")
        if abs(rec_off) > 1e-6
        else ""
    )
    scurve_cap = stage2_cap or (
        f"纵轴为第一阶段校准录用概率（{vm['venue']} 均值 {pi_pct:.0f}%）；横轴在跨过录用线后进入饱和高分区。"
        if is_zh
        else f"Vertical axis shows Stage-1 calibrated P(Accept) (venue avg {pi_pct:.0f}%); papers above Accept enter the saturated Stage-2 plateau."
    )

    serif_font = (
        "'Noto Serif CJK SC', 'Source Han Serif SC', 'Songti SC', 'Bitstream Charter', Georgia, serif"
        if is_zh
        else "'Bitstream Charter', 'Noto Serif', Georgia, serif"
    )
    display_font = (
        "'Noto Serif CJK SC', 'Source Han Serif SC', 'Songti SC', 'Noto Serif Display', Georgia, serif"
        if is_zh
        else "'Noto Serif Display', 'Bitstream Charter', Georgia, serif"
    )
    sans_font = (
        "'Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'Lato', sans-serif"
        if is_zh
        else "'Lato', 'Liberation Sans', -apple-system, BlinkMacSystemFont, sans-serif"
    )

    align_foot_zh = ""
    align_foot_en = ""
    if sanity_align.get("available"):
        conc_pct = float(sanity_align["concordance"]) * 100.0
        d_val = float(sanity_align["somers_d"])
        st_tag = f" [{sanity_status.upper()}]" if sanity_status in {"warn", "fail"} else ""
        align_foot_zh = f" · 层级对齐 {conc_pct:.0f}% (D={d_val:+.2f}){st_tag}"
        align_foot_en = f" · Peer Alignment: {conc_pct:.0f}% (D={d_val:+.2f}){st_tag}"
    elif sanity_status == "insufficient_tiers":
        align_foot_zh = " · 层级对齐：未验证（单层参考池）"
        align_foot_en = " · Peer Alignment: Unverified (no tier contrast)"
    txt = (
        {
            "html_lang": "zh-CN",
            "doc_title": f"P-Accept 评审报告 — {vm['title']}",
            "part1": "第一部分 &nbsp;·&nbsp; 评审概览卡",
            "part2": "第二部分 &nbsp;·&nbsp; 详细评审意见",
            "verdict_eye": "综合定位",
            "prob_eye": "录用概率",
            "range_lbl": "90% 置信区间：",
            "ss_lbl": "Borda 均分：" if is_borda else "单次抽签：",
            "venue_avg_lbl": "历史录用率：",
            "profile_h2": "多维度同行站位",
            "profile_sub": f"{vm['k_refs']} 篇往年录用同行",
            "curve_h2": "综合定位曲线",
            "curve_sub": "第一 + 第二阶段" if has_stage2 else "第一阶段",
            "card_foot": f"P-Accept 盲审评估 · 评审模型：{vm['model']}{align_foot_zh}{rec_foot} · {today_str}",
            "s1_t": "相对优势",
            "s1_s": "领先往年录用论文的亮点",
            "s2_t": "优先修改项",
            "s2_s": "投稿前最值得补强的关键点",
            "s3_t": "委员会讨论预测",
            "s3_s": "支持理由与核心拒稿风险",
            "champ_h": "支持理由",
            "flaw_h": "核心拒稿风险",
            "fb_note": (
                f"说明：“录用概率”估计论文通过 {vm['venue']} 共识质量门槛的概率（基于该会议 {pi_pct:.1f}% 历史录用率校准）；"
                f"“单次抽签概率”则包含人工审稿人随机分配带来的单次投稿波动。所有作者、单位与会议标识均在离线打分前自动脱敏清除。"
            ),
        }
        if is_zh
        else {
            "html_lang": "en",
            "doc_title": f"P-Accept Review — {vm['title']}",
            "part1": "Part I &nbsp;·&nbsp; Review Card",
            "part2": "Part II &nbsp;·&nbsp; Review Feedback",
            "verdict_eye": "Standing Verdict",
            "prob_eye": "Acceptance Probability",
            "range_lbl": "90% range: ",
            "ss_lbl": "Borda mean: " if is_borda else "Single-shot odds: ",
            "venue_avg_lbl": "Venue avg: ",
            "profile_h2": "Peer-Anchored Profile",
            "profile_sub": f"{vm['k_refs']} accepted peers",
            "curve_h2": "Positioning Curve",
            "curve_sub": "Stage 1 + Stage 2" if has_stage2 else "Stage 1",
            "card_foot": f"P-Accept Blind Review · Evaluator: {vm['model']}{align_foot_en}{rec_foot} · {today_str}",
            "s1_t": "Strengths",
            "s1_s": "Where this draft outperforms accepted peers",
            "s2_t": "Priority Revisions",
            "s2_s": "Highest-leverage changes before submission",
            "s3_t": "Committee Forecast",
            "s3_s": "Likely advocate defense and rejection risk",
            "champ_h": "Champion Case",
            "flaw_h": "Primary Rejection Risk",
            "fb_note": (
                f"Acceptance Probability estimates whether the manuscript clears {vm['venue']}'s consensus quality bar "
                f"(calibrated to its {pi_pct:.1f}% historical acceptance rate), while Single-Shot Odds reflects the noisier "
                f"outcome of a single submission after human reviewer randomness. All author and venue identifiers were stripped before offline scoring."
            ),
        }
    )

    return f"""<!DOCTYPE html>
<html lang="{txt['html_lang']}">
<head>
<meta charset="utf-8" />
<title>{html.escape(txt['doc_title'])}</title>
<style>
  @page {{
    size: Letter;
    margin: 0.48in 0.62in 0.48in 0.62in;
    @bottom-right {{
      content: counter(page, decimal-leading-zero);
      font: 8.5pt {sans_font};
      color: {INK['light']};
    }}
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: {INK['paper']};
    color: {INK['body']};
    font-family: {sans_font};
    font-size: 10.6pt;
    line-height: 1.52;
    font-variant-numeric: tabular-nums;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  .page-break {{
    page-break-before: always;
    break-before: page;
  }}

  /* =========================================================
     PART I — THE REVIEW CARD (Clean, Brief, Editorial)
     ========================================================= */
  .top-rule {{
    border-top: 1.8px solid {INK['black']};
    padding-top: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: {"12px" if has_stage2 else "22px"};
  }}
  .part-tag {{
    font-size: 8.6pt;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {INK['muted']};
  }}
  .top-right {{
    font-size: 9pt;
    color: {INK['muted']};
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .venue-strong {{
    font-weight: 700;
    color: {INK['black']};
    letter-spacing: 0.04em;
  }}
  .status-dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
  }}

  .override-note {{
    border-top: 1px solid {INK['crimson']};
    border-bottom: 1px solid {INK['crimson']};
    padding: 7px 0;
    margin-bottom: 18px;
    font-size: 9.5pt;
    color: {INK['crimson']};
  }}

  .paper-title {{
    font-family: {serif_font};
    font-size: {"16pt" if has_stage2 else "18pt"};
    font-weight: 700;
    line-height: 1.24;
    letter-spacing: -0.01em;
    color: {INK['black']};
    margin-bottom: {"11px" if has_stage2 else "18px"};
    overflow-wrap: anywhere;
  }}

  /* Single subtle editorial card frame with refined 6px radius */
  .review-card {{
    background: {INK['tint']};
    border: 1px solid {INK['rule']};
    border-radius: 6px;
    padding: {"14px 20px 12px 20px" if has_stage2 else "20px 24px 18px 24px"};
    margin-bottom: {"13px" if has_stage2 else "22px"};
  }}
  .card-hero {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: {"12px" if has_stage2 else "16px"};
    border-bottom: 1px solid {INK['rule']};
    margin-bottom: {"10px" if has_stage2 else "14px"};
  }}
  .card-left {{
    flex: {"0.88" if has_stage2 else "1.25"};
    min-width: 0;
  }}
  .eyebrow {{
    font-size: 8.1pt;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    white-space: nowrap;
    color: {INK['light']};
    margin-bottom: 6px;
  }}
  .verdict-display {{
    font-family: {display_font};
    font-size: {"29pt" if has_stage2 else "31pt"};
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.02em;
  }}
  .card-divider {{
    width: 1px;
    align-self: stretch;
    min-height: 76px;
    background: {INK['rule']};
  }}
  .card-right {{
    flex: {"1.28" if has_stage2 else "0.95"};
    min-width: 0;
  }}
  .prob-display {{
    font-family: 'Lato', 'Liberation Sans', sans-serif;
    font-size: {"40pt" if has_stage2 else "44pt"};
    font-weight: 700;
    line-height: 0.94;
    letter-spacing: -0.03em;
    color: {INK['black']};
    margin-bottom: 6px;
  }}
  .prob-meta {{
    font-size: {"8.9pt" if has_stage2 else "9.4pt"};
    color: {INK['muted']};
    line-height: 1.48;
    white-space: nowrap;
  }}
  .prob-meta strong {{
    color: {INK['black']};
    font-weight: 600;
  }}

  .scale-wrap {{
    margin-bottom: {"8px" if has_stage2 else "14px"};
  }}

  .card-summary {{
    font-family: {serif_font};
    font-size: {"9.5pt" if has_stage2 else "10.6pt"};
    line-height: {"1.42" if has_stage2 else "1.55"};
    color: {INK['body']};
    padding-top: {"8px" if has_stage2 else "12px"};
    border-top: 1px solid {INK['rule_soft']};
  }}

  /* Minimalist Tufte Profile Block */
  .profile-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid {INK['black']};
    padding-bottom: 5px;
    margin-bottom: {"8px" if has_stage2 else "13px"};
  }}
  .profile-head h2 {{
    font-size: 9.4pt;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: {INK['black']};
  }}
  .profile-head span {{
    font-size: 9.2pt;
    color: {INK['muted']};
  }}

  .card-footer {{
    margin-top: {"9px" if has_stage2 else "22px"};
    padding-top: 7px;
    border-top: 1px solid {INK['rule']};
    display: flex;
    justify-content: space-between;
    font-size: 8.4pt;
    color: {INK['light']};
  }}

  /* =========================================================
     PART II — REVIEW FEEDBACK (Asymmetric Swiss Print Grid)
     ========================================================= */
  .part-two .top-rule {{
    margin-bottom: 14px;
  }}
  .fb-lead {{
    font-family: {serif_font};
    font-size: 13.5pt;
    font-weight: 700;
    color: {INK['black']};
    margin-bottom: 12px;
    line-height: 1.3;
  }}

  .ed-row {{
    display: flex;
    gap: 24px;
    padding: 9px 0;
    border-top: 1px solid {INK['rule']};
  }}
  .ed-row-keep {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .ed-row:first-of-type {{
    border-top: 1.4px solid {INK['black']};
  }}
  .ed-left {{
    width: 142px;
    flex-shrink: 0;
  }}
  .ed-num {{
    font-family: 'Liberation Mono', Consolas, monospace;
    font-size: 9pt;
    font-weight: 700;
    color: {INK['light']};
    margin-bottom: 2px;
  }}
  .ed-title {{
    font-family: {serif_font};
    font-size: 12pt;
    font-weight: 700;
    color: {INK['black']};
    line-height: 1.28;
    margin-bottom: 4px;
  }}
  .ed-sub {{
    font-size: 8.8pt;
    line-height: 1.4;
    color: {INK['light']};
  }}
  .ed-right {{
    flex: 1;
    min-width: 0;
  }}

  .ed-bullets {{
    list-style: none;
  }}
  .ed-bullets li {{
    position: relative;
    padding-left: 16px;
    margin-bottom: 5px;
    font-size: 9.9pt;
    line-height: 1.48;
  }}
  .ed-bullets li::before {{
    content: "—";
    position: absolute;
    left: 0;
    color: {INK['light']};
  }}
  .ed-bullets li:last-child {{ margin-bottom: 0; }}

  .rev-list {{
    list-style: none;
  }}
  .rev-list li {{
    display: flex;
    gap: 10px;
    margin-bottom: 5px;
    font-size: 9.9pt;
    line-height: 1.48;
  }}
  .rev-list li:last-child {{ margin-bottom: 0; }}
  .rev-num {{
    font-family: 'Liberation Mono', Consolas, monospace;
    font-weight: 700;
    color: {INK['black']};
    flex-shrink: 0;
  }}

  .committee-block {{
    margin-bottom: 9px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .committee-block:last-child {{ margin-bottom: 0; }}
  .committee-head {{
    font-size: 10.1pt;
    font-weight: 700;
    color: {INK['black']};
    margin-bottom: 2px;
  }}
  .committee-tag {{
    font-weight: 400;
    color: {INK['muted']};
    font-style: {"normal" if is_zh else "italic"};
    margin-left: 4px;
  }}
  .committee-body {{
    font-size: 9.9pt;
    line-height: 1.48;
    color: {INK['body']};
  }}

  .duel-item {{
    padding-bottom: 11px;
    margin-bottom: 11px;
    border-bottom: 1px solid {INK['rule_soft']};
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .duel-item:last-child {{
    border-bottom: none;
    padding-bottom: 0;
    margin-bottom: 0;
  }}
  .duel-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
  }}
  .duel-peer {{
    font-size: 10pt;
    font-weight: 700;
    color: {INK['black']};
  }}
  .duel-score {{
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 9.2pt;
    white-space: nowrap;
  }}
  .duel-body {{
    font-size: 9.8pt;
    line-height: 1.48;
    color: {INK['body']};
  }}

  .ref-list {{
    list-style: none;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px 16px;
  }}
  .ref-list li {{
    display: flex;
    gap: 7px;
    font-size: 8.9pt;
    line-height: 1.38;
    color: {INK['muted']};
  }}
  .ref-n {{
    font-family: 'Liberation Mono', Consolas, monospace;
    color: {INK['light']};
    flex-shrink: 0;
  }}

  .fb-note {{
    break-inside: avoid;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid {INK['rule']};
    font-size: 8.6pt;
    line-height: 1.48;
    color: {INK['light']};
  }}

  /* Stage 2 Accepted Score inside Hero + Two-Column Page-1 Visual Deck */
  .stage2-box {{
    flex: 0.92;
    min-width: 0;
  }}
  .stage2-eye {{
    font-size: 7.7pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    white-space: nowrap;
    color: {INK['navy']};
    margin-bottom: 5px;
  }}
  .stage2-big {{
    font-family: 'Lato', 'Liberation Sans', sans-serif;
    font-size: 31pt;
    font-weight: 700;
    line-height: 0.95;
    letter-spacing: -0.025em;
    color: {INK['navy']};
    margin-bottom: 6px;
  }}
  .stage2-meta {{
    font-size: 8.8pt;
    color: {INK['muted']};
    line-height: 1.45;
  }}
  .stage2-meta strong {{
    color: {INK['black']};
    font-weight: 600;
  }}
  .visual-grid {{
    display: grid;
    grid-template-columns: 1.058fr 1fr;
    gap: 18px;
    align-items: start;
    margin-top: 8px;
  }}
  .visual-panel {{
    min-width: 0;
  }}
  .scurve-cap {{
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid {INK['rule_soft']};
    font-size: 9.1pt;
    line-height: 1.45;
    color: {INK['muted']};
  }}
  .s2-dim-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 5px 22px;
    margin-bottom: 11px;
    padding-bottom: 9px;
    border-bottom: 1px solid {INK['rule_soft']};
  }}
  .s2-dim-cell {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 8.8pt;
    color: {INK['muted']};
    gap: 6px;
  }}
  .s2-dim-cell strong {{
    font-family: 'Liberation Mono', Consolas, monospace;
    font-size: 8.5pt;
    color: {INK['black']};
    white-space: nowrap;
  }}
  .oral-table {{
    width: 100%;
    font-size: 9pt;
    border-collapse: collapse;
    margin-bottom: 10px;
  }}
  .oral-table th {{
    color: {INK['muted']};
    font-size: 8.1pt;
    font-weight: 600;
    text-align: left;
  }}
  .oral-table td, .oral-table th {{
    border-bottom: 1px solid {INK['rule_soft']};
    padding: 5px 0;
  }}
  .oral-table :is(td, th):not(:first-child) {{
    white-space: nowrap;
    padding-left: 10px;
    text-align: center;
  }}
  .oral-table :is(td, th):last-child {{
    text-align: right;
    font-weight: 700;
  }}
  .s2-peers-head {{
    font-size: 8.2pt;
    font-weight: 700;
    color: {INK['muted']};
    margin: 8px 0 4px;
    letter-spacing: 0.03em;
  }}
</style>
</head>
<body>

<!-- ==================== PART I: REVIEW CARD ==================== -->
<div class="part-one">
  <header class="top-rule">
    <span class="part-tag">{txt['part1']}</span>
    <span class="top-right">
      <span class="venue-strong">{html.escape(vm['venue_label'])}</span>
      <span><span class="status-dot" style="background:{status_dot};"></span>{html.escape(status_txt)}</span>
    </span>
  </header>

  {override_note}

  <h1 class="paper-title">{html.escape(vm['title'])}</h1>

  <section class="review-card">
    <div class="card-hero">
      <div class="card-left">
        <div class="eyebrow">{txt['verdict_eye']}</div>
        <div class="verdict-display" style="color:{accent};">{html.escape(tier_label)}</div>
      </div>
      <div class="card-divider"></div>
      <div class="card-right">
        <div class="eyebrow">{txt['prob_eye']}</div>
        <div class="prob-display">{p_main:.1f}%</div>
        <div class="prob-meta">
          {txt['range_lbl']}<strong>{lo_main:.1f}%–{hi_main:.1f}%</strong><br/>
          {txt['ss_lbl']}<strong>{f"{borda_m:.3f}" if is_borda else f"{p_ss:.1f}%"}</strong> &nbsp;·&nbsp; {txt['venue_avg_lbl']}{pi_pct:.1f}%
        </div>
      </div>
      {stage2_card_html}
    </div>

    <p class="card-summary">{html.escape(card_summary)}</p>
  </section>

  <section class="visual-grid">
    <div class="visual-panel">
      <div class="profile-head">
        <h2>{txt['curve_h2']}</h2>
        <span>{html.escape(txt['curve_sub'])}</span>
      </div>
      {scurve_svg}
    </div>
    <div class="visual-panel">
      <div class="profile-head">
        <h2>{txt['profile_h2']}</h2>
        <span>{html.escape(txt['profile_sub'])}</span>
      </div>
      {hex_profile_svg}
    </div>
  </section>
  <p class="scurve-cap">{html.escape(scurve_cap)}</p>

  <footer class="card-footer">
    <span>{html.escape(txt['card_foot'])}</span>
  </footer>
</div>

<!-- ==================== PART II: REVIEW FEEDBACK ==================== -->
<div class="part-two page-break">
  <header class="top-rule">
    <span class="part-tag">{txt['part2']}</span>
    <span class="top-right">
      <span class="venue-strong">{html.escape(vm['venue_label'])}</span>
      <span>{today_str}</span>
    </span>
  </header>

  <div class="fb-lead">{html.escape(vm['title'])}</div>

  <section class="ed-row">
    <div class="ed-left">
      <div class="ed-num">01</div>
      <div class="ed-title">{txt['s1_t']}</div>
      <div class="ed-sub">{txt['s1_s']}</div>
    </div>
    <div class="ed-right">
      <ul class="ed-bullets">{strength_li}</ul>
    </div>
  </section>

  <section class="ed-row">
    <div class="ed-left">
      <div class="ed-num">02</div>
      <div class="ed-title">{txt['s2_t']}</div>
      <div class="ed-sub">{txt['s2_s']}</div>
    </div>
    <div class="ed-right">
      <ol class="rev-list">{weakness_li}</ol>
    </div>
  </section>

  <section class="ed-row ed-row-keep">
    <div class="ed-left">
      <div class="ed-num">03</div>
      <div class="ed-title">{txt['s3_t']}</div>
      <div class="ed-sub">{txt['s3_s']}</div>
    </div>
    <div class="ed-right">
      <div class="committee-block">
        <div class="committee-head">{txt['champ_h']} <span class="committee-tag">({html.escape(champ_s)})</span></div>
        <p class="committee-body">{champ_r}</p>
      </div>
      <div class="committee-block">
        <div class="committee-head">{txt['flaw_h']} <span class="committee-tag">({html.escape(flaw_s)})</span></div>
        <p class="committee-body">{flaw_r}</p>
      </div>
    </div>
  </section>

  {pw_section_html}
  {stage2_detail_html}
  {ref_section_html}

  <footer class="fb-note">
    {html.escape(txt['fb_note'])}
  </footer>
</div>

</body>
</html>
"""


def _render_via_chrome(html_str: str, out_pdf: Path, chrome_bin: str) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="p_accept_pdf_") as td:
        hp = Path(td) / "report.html"
        hp.write_text(html_str, encoding="utf-8")
        generated = Path(td) / "printed.pdf"
        cmd = [
            chrome_bin,
            "--headless=new",
            "--disable-gpu",
            "--disable-extensions",
            "--disable-background-networking",
            f"--user-data-dir={Path(td) / 'profile'}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={generated}",
        ]
        if os.name != "nt":
            cmd.insert(3, "--no-sandbox")
        cmd.append(hp.as_uri())
        subprocess.run(
            cmd,
            check=True,
            timeout=60,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not generated.is_file() or not generated.read_bytes().startswith(b"%PDF-"):
            raise OSError("Browser did not produce a valid PDF.")
        shutil.copyfile(generated, out_pdf)


_CJK_RE = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")


def _cjk_font_properties() -> Any:
    """FontProperties for the first installed CJK font the Matplotlib fallback knows, or None."""
    from matplotlib.font_manager import FontProperties, findfont

    for name in ("Noto Sans CJK SC", "Arial Unicode MS", "STHeiti", "PingFang SC"):
        try:
            return FontProperties(fname=findfont(name, fallback_to_default=False))
        except ValueError:
            continue
    return None


def _wrap_to_width(text: str, fits: Callable[[str], bool], max_lines: int = 2) -> list[str]:
    """Wrap text so fits(line) holds for each line, ending the last line with an ellipsis when text is cut.

    Lines break at the last space that fits, or between any two characters when there is none (CJK text).
    """
    lines: list[str] = []
    rest = " ".join(text.split())
    while rest and len(lines) < max_lines:
        n = 1
        while n < len(rest) and fits(rest[: n + 1]):
            n += 1
        cut = rest.rfind(" ", 0, n + 1) if n < len(rest) else -1
        if cut > 0:
            n = cut
        lines.append(rest[:n].rstrip())
        rest = rest[n:].lstrip()
    if rest and lines:
        last = lines[-1]
        while last and not fits(last + "…"):
            last = last[:-1].rstrip()
        lines[-1] = last + "…"
    return lines


def _render_via_matplotlib(payload: dict[str, Any], out_pdf: Path, *, lang: str = "en") -> None:
    """Pure-Python Matplotlib PdfPages fallback (2-part editorial layout, no Chromium required)."""
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle, FancyBboxPatch
    from matplotlib.textpath import TextToPath

    vm = _extract_normalized_metrics(payload)
    pos = vm["pos"]
    tier_idx = int(pos["tier_index"])
    accent = _verdict_color(tier_idx)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as resources:
        # Before Matplotlib 3.11, Type 3 draws characters outside Latin-1
        # (including the ellipsis) as paths, so PDF readers lose the text.
        if matplotlib.__version_info__[:2] < (3, 11):
            resources.enter_context(matplotlib.rc_context({"pdf.fonttype": 42}))

        cjk_title = bool(_CJK_RE.search(vm["title"]))
        font_cjk = None
        if cjk_title or lang == "zh":
            font_cjk = _cjk_font_properties()
            # Type 42 needs TrueType outlines. A CJK collection with CFF
            # outlines can yield selectable text but a blank rendered title.
            if font_cjk is None or (
                matplotlib.rcParams["pdf.fonttype"] == 42
                and Path(font_cjk.get_file()).suffix.lower() != ".ttf"
            ):
                import pymupdf

                font_dir = resources.enter_context(tempfile.TemporaryDirectory())
                font_path = Path(font_dir) / "cjk.ttf"
                font_path.write_bytes(pymupdf.Font("cjk").buffer)
                font_cjk = FontProperties(fname=font_path)

        # PdfPages embeds fonts at close, before the temporary font is removed.
        pdf = resources.enter_context(PdfPages(str(out_pdf)))
        # Part I: Review Card
        fig = plt.figure(figsize=(8.5, 11.0), facecolor=INK["paper"])
        ax = fig.add_axes([0, 0, 1, 1], facecolor=INK["paper"])
        ax.set_xlim(0, 8.5)
        ax.set_ylim(0, 11.0)
        ax.axis("off")

        ax.plot([0.68, 7.82], [10.35, 10.35], color=INK["black"], linewidth=1.6)
        ax.text(0.68, 10.12, "PART I  ·  REVIEW CARD", fontsize=8.5, fontweight="bold", color=INK["muted"])
        ax.text(7.82, 10.12, f"{vm['venue_label']}  ·  {vm['k_refs']} accepted peers", fontsize=9, fontweight="bold", color=INK["black"], ha="right")

        title_font = font_cjk.copy() if cjk_title else FontProperties(family="serif")
        title_font.set_size(16)
        title_font.set_weight("bold")
        text_to_path = TextToPath()
        title_lines = _wrap_to_width(
            vm["title"],
            lambda s: text_to_path.get_text_width_height_descent(s, title_font, ismath=False)[0] <= (7.82 - 0.68) * 72,
        )
        ax.text(0.68, 9.75, "\n".join(title_lines), fontproperties=title_font, color=INK["black"], va="top")

        # Subtle rounded Review Card frame
        ax.add_patch(FancyBboxPatch((0.68, 6.25), 7.14, 2.75, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=INK["tint"], edgecolor=INK["rule"], linewidth=0.9))
        ax.text(0.95, 8.74, "STANDING VERDICT", fontsize=8, fontweight="bold", color=INK["light"])
        ax.text(0.95, 8.12, str(pos["label"]), fontsize=26, fontweight="bold", family="serif", color=accent)
        ax.plot([4.55, 4.55], [7.88, 8.82], color=INK["rule"], linewidth=0.9)
        ax.text(4.82, 8.74, "ACCEPTANCE PROBABILITY", fontsize=8, fontweight="bold", color=INK["light"])
        ax.text(4.82, 8.15, f"{vm['p_main']*100:.1f}%", fontsize=30, fontweight="bold", color=INK["black"])
        sub_prob_line = (
            f"90% CI: {vm['lo_main']*100:.1f}%–{vm['hi_main']*100:.1f}%  |  Borda: {vm['borda_mean']:.3f}"
            if vm.get("is_borda")
            else f"90% range: {vm['lo_main']*100:.1f}%–{vm['hi_main']*100:.1f}%  |  Single-shot: {vm['p_ss']*100:.1f}%"
        )
        ax.text(4.82, 7.82, sub_prob_line, fontsize=8.4, color=INK["muted"])
        ax.plot([0.95, 7.55], [7.55, 7.55], color=INK["rule_soft"], linewidth=0.8)

        if payload.get("calibration", {}).get("page_limit_rejected"):
            summary_txt = "Rejected by the pre-evaluation main-body page-limit gate (0 LLM tokens); no peer ranking or scientific evaluation was performed."
        else:
            s2_gate = f" {pos['stage2_gate_note']}" if (pos.get("stage2_capped") and pos.get("stage2_gate_note")) else ""
            veto_note = f" {veto_cap_note(pos)}" if pos.get("veto_capped") else ""
            s2_status = oral_summary(vm["oral"])
            if s2_status:
                s2_status = f" Stage 2 {s2_status}." if vm["oral"].get("status") == "scored" else f" {s2_status}"
            summary_txt = f"{pos['summary']} Ranked #{vm['overall_rank']:.1f} of {vm['k_refs']+1} against accepted {vm['venue']} papers ({pos['lift_vs_prior']:.2f}x the {vm['pi_v']*100:.1f}% venue rate).{s2_gate}{veto_note}{s2_status}"
            fit_note = venue_fit_note(payload)
            if fit_note:
                summary_txt += f" {fit_note}"
        summary = textwrap.fill(summary_txt, width=84)
        summary_fs, summary_ls = 10, 1.45
        if summary.count("\n") > 4:  # cap and Stage 2 notes: smaller type keeps the summary inside the card frame
            summary = textwrap.fill(summary_txt, width=94)
            summary_fs, summary_ls = 9, 1.35
        ax.text(0.95, 7.34, summary, fontsize=summary_fs, family="serif", color=INK["body"], va="top", linespacing=summary_ls)

        # Minimalist dot-plot
        ax.text(0.68, 5.75, "PEER-ANCHORED PROFILE", fontsize=9.2, fontweight="bold", color=INK["black"])
        ax.plot([0.68, 7.82], [5.62, 5.62], color=INK["black"], linewidth=1.0)
        dims = [d for d in vm["active_dims"] if d != "overall"] + (["overall"] if "overall" in vm["active_dims"] else [])
        x0, plen = 2.25, 4.15
        ax.plot([x0 + 0.5 * plen] * 2, [2.15, 5.30], color="#C7C2B8", linestyle="--", linewidth=0.9)
        ax.text(x0 + 0.5 * plen, 5.38, "Accepted Median", fontsize=8.2, ha="center", color=INK["muted"])
        y_cur = 5.02
        for dim in dims:
            pct = max(0.0, min(1.0, float(vm["dim_pcts"][dim])))
            mr = float(vm["dim_ranks"].get(dim, 0.0))
            is_ov = dim == "overall"
            dx = x0 + pct * plen
            ax.text(0.68, y_cur, dim.replace("_", " ").title(), fontsize=10, fontweight=("bold" if is_ov else "normal"), va="center", color=INK["black"])
            ax.plot([x0, x0 + plen], [y_cur, y_cur], color=INK["rule_soft"], linewidth=2.0)
            ax.plot([x0, dx], [y_cur, y_cur], color=(accent if is_ov else "#57534E"), linewidth=(2.2 if is_ov else 1.5))
            ax.add_patch(Circle((dx, y_cur), radius=(0.085 if is_ov else 0.065), facecolor=(accent if is_ov else INK["black"]), edgecolor="none"))
            ax.text(6.62, y_cur, f"#{mr:.1f}/{vm['k_refs']+1}", fontsize=9, family="monospace", va="center", color=INK["black"])
            ax.text(7.82, y_cur, f"{int(round(pct*100))}%", fontsize=9, family="monospace", va="center", ha="right", color=INK["muted"])
            y_cur -= 0.48

        audit = payload.get("protocol_audit") or {}
        sources = format_peer_provenance(audit.get("provenance_counts") or {}, lang=lang)
        font_foot = font_cjk if lang == "zh" else None
        if sources:
            label = "参考论文来源" if lang == "zh" else "Reference Pool Sources"
            ax.text(0.68, 1.48, f"{label} · {sources}", fontproperties=font_foot, fontsize=8.5, color=INK["muted"])

        ax.plot([0.68, 7.82], [1.15, 1.15], color=INK["rule"], linewidth=0.8)
        s_obj = vm.get("sanity") or {}
        s_align = s_obj.get("alignment") or {}
        s_st = str(s_obj.get("status") or "").lower()
        st_tag = f" [{s_st.upper()}]" if s_st in {"warn", "fail"} else ""
        if s_align.get("available"):
            align_mpl = (
                f" · 层级对齐 {float(s_align['concordance'])*100:.0f}% (D={float(s_align['somers_d']):+.2f}){st_tag}"
                if lang == "zh"
                else f" · Peer Alignment: {float(s_align['concordance'])*100:.0f}% (D={float(s_align['somers_d']):+.2f}){st_tag}"
            )
        elif s_st == "insufficient_tiers":
            align_mpl = " · 层级对齐：未验证" if lang == "zh" else " · Peer Alignment: Unverified"
        else:
            align_mpl = ""
        if audit and not audit.get("compliant", True):
            ov_txt = str(audit.get("override_reason") or "Override")
            ov_lbl = f"非标准流程覆盖: {ov_txt}" if lang == "zh" else f"NON-STANDARD OVERRIDE: {ov_txt}"
            ax.text(0.68, 1.30, ov_lbl[:96], fontproperties=font_foot, fontsize=8.0, color=INK["crimson"])
        elif s_st in {"warn", "fail"}:
            s_note = str(s_obj.get("summary_zh" if lang == "zh" else "summary") or "")
            ax.text(0.68, 1.30, s_note[:96], fontproperties=font_foot, fontsize=8.0, color=(INK["crimson"] if s_st == "fail" else INK["ochre"]))
        ax.text(0.68, 0.90, f"P-Accept Blind Review · Evaluator: {vm['model']}{align_mpl}", fontproperties=font_foot, fontsize=8.5, color=INK["light"])
        ax.text(7.82, 0.90, "01", fontsize=8.5, color=INK["light"], ha="right")
        pdf.savefig(fig, facecolor=INK["paper"])
        plt.close(fig)

        # Part II: Review Feedback
        fig2 = plt.figure(figsize=(8.5, 11.0), facecolor=INK["paper"])
        ax2 = fig2.add_axes([0, 0, 1, 1], facecolor=INK["paper"])
        ax2.set_xlim(0, 8.5)
        ax2.set_ylim(0, 11.0)
        ax2.axis("off")

        ax2.plot([0.68, 7.82], [10.35, 10.35], color=INK["black"], linewidth=1.6)
        ax2.text(0.68, 10.12, "PART II  ·  REVIEW FEEDBACK", fontsize=8.5, fontweight="bold", color=INK["muted"])
        ax2.text(7.82, 10.12, vm["venue_label"], fontsize=9, fontweight="bold", color=INK["black"], ha="right")

        def _fit(f, a, y, txt):
            if y - 0.16 * (txt.count("\n") + 1) >= 0.6:
                return f, a, y
            pdf.savefig(f, facecolor=INK["paper"])
            plt.close(f)
            f = plt.figure(figsize=(8.5, 11.0), facecolor=INK["paper"])
            a = f.add_axes([0, 0, 1, 1], facecolor=INK["paper"])
            a.set_xlim(0, 8.5)
            a.set_ylim(0, 11.0)
            a.axis("off")
            return f, a, 10.2

        dos = vm["dossier"]
        y2 = 9.65
        ax2.plot([0.68, 7.82], [y2, y2], color=INK["black"], linewidth=1.1)
        y2 -= 0.25
        ax2.text(0.68, y2, "01  Strengths", fontsize=10.5, fontweight="bold", family="serif", color=INK["black"], va="top")
        for s in (dos.get("key_strengths") or [])[:4]:
            st = textwrap.fill(f"—  {s}", width=74)
            fig2, ax2, y2 = _fit(fig2, ax2, y2, st)
            ax2.text(2.35, y2, st, fontsize=9.2, color=INK["body"], va="top")
            y2 -= 0.21 * (st.count("\n") + 1) + 0.10

        y2 -= 0.14
        ax2.plot([0.68, 7.82], [y2, y2], color=INK["rule"], linewidth=0.9)
        y2 -= 0.24
        ax2.text(0.68, y2, "02  Priority\nRevisions", fontsize=10.5, fontweight="bold", family="serif", color=INK["black"], va="top")
        for i, w in enumerate((dos.get("key_weaknesses_and_gaps") or [])[:4], start=1):
            wt = textwrap.fill(f"{i}.  {w}", width=74)
            fig2, ax2, y2 = _fit(fig2, ax2, y2, wt)
            ax2.text(2.35, y2, wt, fontsize=9.2, color=INK["body"], va="top")
            y2 -= 0.21 * (wt.count("\n") + 1) + 0.10

        y2 -= 0.14
        ax2.plot([0.68, 7.82], [y2, y2], color=INK["rule"], linewidth=0.9)
        y2 -= 0.24
        ax2.text(0.68, y2, "03  Committee\nForecast", fontsize=10.5, fontweight="bold", family="serif", color=INK["black"], va="top")
        ct = textwrap.fill(f"Champion Case ({dos.get('champion_strength', '—')}): {dos.get('champion_reason', '—')}", width=74)
        fig2, ax2, y2 = _fit(fig2, ax2, y2, ct)
        ax2.text(2.35, y2, ct, fontsize=9.2, color=INK["body"], va="top")
        y2 -= 0.21 * (ct.count("\n") + 1) + 0.14
        ft = textwrap.fill(f"Primary Rejection Risk ({dos.get('fatal_flaw_severity', '—')}): {dos.get('fatal_flaw_reason', '—')}", width=74)
        fig2, ax2, y2 = _fit(fig2, ax2, y2, ft)
        ax2.text(2.35, y2, ft, fontsize=9.2, color=INK["body"], va="top")

        pdf.savefig(fig2, facecolor=INK["paper"])
        plt.close(fig2)


def render_report_pdf(
    payload: dict[str, Any],
    out_pdf: str | Path,
    *,
    engine: str = "auto",
    lang: str = "en",
) -> str:
    """Render an evaluation report payload into a 2-part editorial print PDF ('en' or 'zh')."""
    out_path = Path(out_pdf)
    chrome_bin = _find_chrome_binary() if engine in ("auto", "chrome") else None
    if engine == "chrome" and not chrome_bin:
        raise RuntimeError("Requested engine='chrome' but no Chrome/Chromium binary was found on PATH.")
    if chrome_bin and engine in ("auto", "chrome"):
        html_str = build_report_html(payload, lang=lang)
        try:
            _render_via_chrome(html_str, out_path, chrome_bin)
        except (OSError, subprocess.SubprocessError):
            if engine == "chrome":
                raise
        else:
            return "chrome"
    _render_via_matplotlib(payload, out_path, lang=lang)
    return "matplotlib"
