---
name: p-accept
description: >-
  Estimate a research paper's calibrated acceptance probability P(Accept) at a
  target academic conference (ICLR, NeurIPS, ICML, ISCA, ASPLOS, MICRO, HPCA,
  CVPR, ACL, OSDI, SOSP, MICCAI, etc.) using blind, offline, peer-anchored comparative
  ranking against ~10 prior-year accepted papers. Trigger whenever the user asks
  to estimate acceptance probability, predict whether a paper will get accepted,
  benchmark a draft against a venue's bar, or run a blind peer-anchored review.
---

# P-Accept v4.1: Calibrated Paper Acceptance Verification

Estimate a manuscript's **calibrated acceptance probability $P(\text{Accept})$** at any target academic venue by eliminating the three failure modes of naive LLM-as-a-Reviewer:
1. **Model Scoring Bias** → neutralized via **Peer-Anchored Comparative Ranking** against $K=10$ same-field prior-year accepted papers plus **Scoreless Bidirectional Pairwise Verification** (`E[H · ΔV]`) against 3 stratified accepted anchors (with full `C1 Prosecutor → C2 Defender → C3 Judge` isolation).
2. **Ownership & Sycophancy Bias** → eliminated via **Strict Blind Preprocessing** (70k full-paper text + blind-masked interior page montages stripping Page 0, headers/footers, author blocks, venues, copyright, awards, URLs, and terminal sections) + **Strict Offline Isolation** (zero web search / zero external lookups).
3. **Uncalibrated Probability Distributions & Cross-Venue Noise** → grounded via an **OpenReview-Calibrated Bayesian Prior-Odds + Arbuzov et al. (2026) Venue Review-Noise Model** reporting de-noised **Oracle Consensus Merit $P(\text{Accept})$** alongside the noisy Single-Shot Committee Lottery $P_{\text{1-shot}}$.

---

## MANDATORY PROTOCOL — DO NOT MODIFY WITHOUT EXPLICIT USER PERMISSION

AI agents executing this skill **MUST** follow the Standard Protocol verbatim. The CLI enforces these rules programmatically (exiting with code `2` on any unauthorized deviation) and stamps a tamper-visible **Protocol Compliance Receipt** onto Page 1 of every PDF, Markdown, and JSON report.

**Standard Protocol Requirements (all required by default):**
- **Reference Pool Size:** **`K >= 10`** unique, valid (`>= 4` pages) accepted papers from the target venue's prior year (never duplicate PDFs, never include the candidate).
- **Same-Field Relevance:** **`--ref-selection topic_matched`** — you MUST actively search for and select **same-field** prior-year accepted papers matching the candidate's subfield (validated by TF-IDF relevance audit).
- **Full Pipeline Integrity:** **`M >= 3`** blind permutations (`--permutations 3`), **`--pipeline v2`**, **vision ON**, **independent KV-cached aspect forks ON**, **bidirectional `A/B + B/A` pairwise verification ON**, **Arbuzov venue noise scaling ON**, and **strict offline blinding ON**.
- **Output Deliverable:** Always generate and present the **Dashboard PDF Review Report** (`<out>.pdf`, created automatically alongside `.md` and `.json`).

**Strictly Forbidden Agent Shortcuts:**
1. **NEVER** reduce `K < 10` or `M < 3`, or pass `--no-vision`, `--no-pairwise`, `--no-swap-pairwise`, `--joint-dims`, `--pipeline v1`, `--ref-selection random`, or `--no-noise-scaling` without asking the user first and receiving explicit approval.
2. **NEVER** skip searching for same-field accepted papers, and **NEVER** fill `--refs-dir` with random arXiv preprints, workshop papers, unverified drafts, or off-topic papers just to satisfy `K = 10`.
3. **NEVER** pass `--allow-nonstandard-protocol` or `--allow-weak-model` on your own initiative. Those flags are strictly scoped and require explicit user approval (`--allow-nonstandard-protocol` covers pool/protocol deviations; `--allow-weak-model` covers weak-model or failed runtime sanity overrides), with reasons printed at the top of the report.
4. **NEVER** hand-estimate or fabricate `P(Accept)`, percentiles, or pairwise outcomes outside `p-accept evaluate`.
5. **STOP AND ASK when blocked:** If auto-fetching or local search yields fewer than 10 verified same-field accepted papers (or `p-accept evaluate` exits with code `2` and `[PROTOCOL GUARD — USER PERMISSION REQUIRED]`), **STOP immediately**, show the user how many verified peers were found vs. missing along with `SUGGESTED_PAPERS_TO_DOWNLOAD.md`, and wait for the user's decision before proceeding.

---

## Prerequisites

Ensure the `p-accept` Python package is installed in the workspace (or run from the repository root):

```bash
uv pip install -e .
```

Honor the user's evaluator choice. In Claude Code, Gemini/Antigravity, Cursor and other non-Codex hosts, **replace `--model auto` in Step 2 with `--model host`** by default, even if the shell hides agent session markers. Use `--model host:<model>` when you know the isolated subagent's model name. If isolated subagents are unavailable, ask before using another provider's CLI or API quota.

`--model auto` uses isolated host subagents when `P_ACCEPT_HOST_MODEL` is set or a supported non-Codex agent session is detected. Otherwise it tries Codex, configured API keys, Claude CLI and local Ollama in order, then falls back to `host:subagent`.
- **Recommended frontier evaluator models:** **GPT 6.3 Astra**, **GPT 6.2 Sol**, **Gemini 4 Neon**, **Gemini 4 Carbon**, **Opus 5.5**, and **Fable 5.2**.
- `codex:<model>` — Codex CLI with your ChatGPT login (e.g., `codex:gpt-6.3-astra` or `codex:gpt-6.2-sol`). Runs in an empty read-only temp dir with web search disabled, user config ignored and `--codex-reasoning-effort medium` by default.
- `openai:<model>`, `gemini:<model>`, `deepseek:<model>` — set `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `DEEPSEEK_API_KEY`
- `ollama:<model>` — local model
- `host:<model>` — isolated host subagents. Warn the user if the host session uses a lightweight/fast model.

The active `v4_1` calibrators (`references/calibration_weights_v41_lw.json` Core-V×H listwise calibrator with `r_overall, r_V, u_vh_harm, r_experiments, pl_margin` + `references/calibration_weights_v41_pw.json` pairwise calibrator) are fitted on ICLR 2023 out-of-fold splits and transfer zero-shot across models and venues via prior-odds + Arbuzov noise scaling and the $C^1$ Hermite Safe-Toy guard (`PROOF.md`). Legacy routes (`--pipeline v1`, `v3_full_veto`, `v4_rubric`, `v4_ruler`, and `p-accept rubric`) are closed at the CLI entrypoint.

---

## 3-Step Workflow

### Step 1 — Assemble the Target Venue Reference Pool (~10 Prior-Year Accepted Papers)

Ask the user for:
- **Candidate manuscript path** (PDF or Markdown)
- **Target venue and year** (e.g., `ICLR 2026`, `ISCA 2026`, `ASPLOS 2026`, `NeurIPS 2025`)
- **Reference papers source** (choose the cleanest option available):

1. **Option A — Preset-First Automatic Same-Field Peer Fetching (Default & Recommended!):**
   P-Accept ships a verified, metadata-only **Preset Conference Catalog** (`data/presets/`, **38 conference-years / 56,105 verified accepted main-track papers** across `ICLR`, `NeurIPS`, `ICML`, `COLM`, `AAAI`, `CVPR`, `ICCV`, `ECCV`, `ACL`, `EMNLP`, `KDD`, `ISCA`, `ASPLOS`, `MICRO`, `HPCA`, `DAC`, `OSDI`, `SOSP`, `SIGMOD`, `CHI`, `CCS`, `MICCAI`, `ISSTA`).
   - Check bundled presets or inspect top-matched verified prior-year peers **before** downloading:
     ```bash
     p-accept presets
     p-accept search-peers --candidate /path/to/my_paper.pdf --venue ICLR --year 2027 --top 15
     # Optionally download the top 10 verified PDFs directly:
     p-accept search-peers --candidate /path/to/my_paper.pdf --venue ICLR --year 2027 --download-dir ./refs_ICLR_2026 --k 10
     ```
   - Or simply omit `--refs-dir` when calling `p-accept evaluate` (or run `p-accept fetch-refs --source auto --venue <V> --year <PRIOR_YEAR> --count 10 --out-dir ./refs_<V>_<PRIOR_YEAR>`): P-Accept **searches our local preset catalog first** via TF-IDF (excluding candidate self-matches and balancing Poster/Spotlight/Oral tiers), fetches **official camera-ready proceedings PDFs first** (`CVF`, `ACL Anthology`, `AAAI`, `USENIX`, `OpenReview` / `api2.openreview.net`), and applies **4 strict arXiv version guards** when falling back to arXiv (title Jaccard $\ge 0.90$ + colon-prefix lock, date-window check, workshop/stub comment rejection with venue-confirmation priority, and venue-aware minimum page count $\ge 7$ pages for full papers / $\ge 5$ for 6-page EDA), stamping each peer's source provenance (`Official PDF` / `arXiv Verified` / `arXiv Preprint` / `Local PDF`) onto the report and Protocol Compliance Receipt before locking into strict offline mode.
   - **Important:** If fewer than 10 open-access same-field PDFs exist online (e.g., paywalled IEEE/ACM venues), P-Accept **stops and asks the user to download them**, printing the exact top-matched prior-year accepted paper titles & DOI links from the preset catalog into `SUGGESTED_PAPERS_TO_DOWNLOAD.md` instead of silently substituting off-topic papers!
   - *(Pass `--ref-selection random` only if you explicitly want venue-wide random peers instead of same-field peers.)*

2. **Option B — Local PDF folder (for paywalled / closed-proceedings venues with few open-access PDFs):**
   ```bash
   p-accept fetch-refs --source local --local-dir /path/to/prior_year_pdfs \
     --venue ISCA --year 2025 --count 10 --out-dir ./refs_ISCA_2025
   ```
   *(For any custom venue not in `references/venues.yaml`, pass `--accept-rate <0.XX>` to `p-accept evaluate`!)*

3. **Option C — Guided Agent Gathering (proceedings sites / DBLP / OpenReview):**
   Gather 10 accepted papers from the target venue's previous year into `./refs_<VENUE>_<PRIOR_YEAR>/*.pdf` **before** entering the offline evaluation step.

> **Important:** Download/collect all reference papers in Step 1 **before** Step 2 begins. Never access the internet during Step 2. When gathering `<Venue> <Year>` online in Step 1, also check and return the target year's `main_body_page_limit` tag (zero extra evaluation tokens) and pin it via `--main-page-limit <N>` (or `venue_meta.json` via `fetch-refs` / `search-peers`); `p-accept evaluate` directly rejects drafts whose main-body page count is `< main_body_page_limit - 2` before running any LLM calls.

---

### Step 2 — Run Strict Blind Preprocessing & Offline Standard-Protocol Evaluation

Run the end-to-end P-Accept pipeline (this automatically generates the Markdown report, JSON payload, and **Dashboard PDF Review Report**):

```bash
p-accept evaluate \
  --candidate /path/to/my_paper.pdf \
  --refs-dir ./refs_<VENUE>_<PRIOR_YEAR> \
  --venue <VENUE> \
  --year <YEAR> \
  --k 10 \
  --permutations 3 \
  --model auto \
  --out ./p_accept_report.pdf
```

*(Passing `--out ./p_accept_report.pdf` or `--out ./p_accept_report.md` writes all three files: `.pdf`, `.md`, and `.json`. Default `--token-mode` is `save` [6-dim M=1, candidate-only C1/C2, `K=10`]; pass `--token-mode standard` for full 6-dim M=3 + diagnostic triangle or `--token-mode min` for `K=6` with M=1. Pass `--lang zh` whenever the user prefers a Chinese PDF report. Only the active `v4_1` pipeline via `--pipeline v2 --prompt-version auto|v4_1` is permitted; legacy routes including `p-accept rubric`, `--pipeline v1`, `v3_full_veto`, `v4_rubric`, and `v4_ruler` are disabled. Add a second evaluator such as `--ensemble-model codex:gpt-6.2-astra` only if the user chose that backend for an ensemble. Do **not** pass shortcut/downgrade flags or `--allow-nonstandard-protocol` unless the user explicitly approves.)*

**If `p-accept evaluate` runs in `host-subagent` mode (exit code `3`):**
1. Never evaluate directly inside the main chat session, and **never** expose candidate filenames, `refs_dir` paths, reference titles, or `sealed_manifest.json` to any subagent.
2. **Branch on `run_workflow` availability:**
   - **When the `run_workflow` tool is available (Antigravity / AGY):** Launch **ONE background `run_workflow` script** (`ScriptPath`: `.agents/skills/p-accept/scripts/host_subagent_workflow.py`, `Args={"evaluate_args": [...], "concurrency": 3}`) using a bounded `asyncio.Semaphore(3~4)` that drives **all waves sequentially (`A -> B -> C1 -> C2 -> C3 -> Stage 2 -> finalize`)** with **Stage A disk-write + schema validation (`_validate_subagent_payload`) to prevent truncation**. **FORBIDDEN** from calling `invoke_subagent` manually in a loop from the main chat turn.
   - **When `run_workflow` is NOT available (e.g., Claude Code, Cursor, or restricted hosts):** If the current conversation already carries substantial context, **first advise the user to open a new conversation or run `/compact`**, then proceed in small batches (`<= 3–4` isolated subagents per batch). For each batch, read `<subagent_dir>/tasks.json` and pass ONLY that task's `system_prompt`, `user_prompt`, and staged masked `image_paths` (zero web search, zero non-task file reads). Have each subagent write pretty-printed multi-line JSON directly cleanly (avoiding minified escaped inline `finish(...)` strings that truncate nested braces), validate and save responses keyed by `cache_key` to `<subagent_dir>/responses.json`, run `p-accept submit-subagent-results --tasks <subagent_dir>/tasks.json --responses <subagent_dir>/responses.json`, and re-run `p-accept evaluate` until exit code `0`.

**What P-Accept enforces automatically:**
- **Hard Protocol Guard & Reference Pool Audit (`protocol.py`):** Refuses to run with `< 10` unique valid peers, `< 3` permutations, random/off-topic reference pools, or disabled vision/pairwise/aspect-fork checks unless the user explicitly approves `--allow-nonstandard-protocol "<reason>"`. Rejects duplicate PDFs, `< 4`-page non-papers, and candidate self-inclusion, and embeds a tamper-visible **Protocol Compliance Receipt** into every `.pdf`, `.md`, and `.json` output.
- **Evaluator Sanity Check & Peer Alignment (`sanity.py`):** Pre-flight checks block known lightweight, distilled, or `<30B` models (requiring explicit user `--allow-weak-model "<reason>"` to override) and tag uncatalogued/opaque specs `unverified`. Right after Stage B (before Stage C), runtime scoring computes blind concordance $C_{\text{tier}}$, Somers' $D$, and a permutation $p$-value over available `Award > Oral > Spotlight > Poster/Main` pairs while leaving Stage 1 sampling untouched: Stage 1 concordance `<35%` ($\ge 6$ pairs) halts before Stage C, `<55%` warns, single-tier pools report `insufficient_tiers` (`UNVERIFIED`), and Stage 2 alignment is advisory.
- **Zero-Leakage Shuffled Blinding & Cohort Length Equalization (`blind.py`):** Cryptographically shuffles candidate + references into identical opaque `Paper_01..Paper_N` IDs and `doc_01..doc_N/page_m*.jpg` montage paths, automatically caps text & visual page-montage budgets to the target venue's reference format (so a 13-page draft never overwhelms 6-page DAC/ASP-DAC peers), enforces PDF/Markdown modality symmetry, and runs an **automated leakage audit** plus Stage A runtime guards.
- **Strict Offline Isolation & Content-Hashed Cache:** Zero tools, web search disabled, `:online` rejected; unchanged peer dossiers are cached by SHA-256 content hash (`~/.cache/p-accept/eval_cache.jsonl`) while revised drafts auto-invalidate.
- **Four-Stage Comparative Architecture (`v4_1`):**
  - *Stage A (Scoreless Factual Skeleton Extraction):* Full-paper (up to 70k equalized cohort budget with `preserve_technical_appendix=True`) + blind-masked 2×2 interior visual audit extracting soft overridable `routing_hypotheses`, Q1–Q4 epistemic lenses, P1–P3 counterfactuals, and 6-state + orthogonal `impact` evidence gaps with zero numeric evaluator scores.
  - *Stage B (Physically Isolated V/H + Overall KV-Cached Ranking):* $M=3$ shuffled cohorts; each permutation warms the KV cache with anonymized skeletons then runs physically separated Value (`novelty`), Credibility (`methodology`, `experiments`, `clarity`, `veto_resistance`), and `overall` aspect forks without numeric scores, aggregated via novelty-weighted Plackett-Luce (`V41_PL_DIM_WEIGHTS`) plus discrete Hodge 3-cycle diagnostics (`hodge_decompose`).
  - *Stage C (Stratified Bidirectional `A/B + B/A` Pairwise + Full 3-Step Isolated Arbitration):* Stratified peer anchors (`select_stratified_pairwise_anchors`) always run through context-isolated **C1 Blind Prosecutor → C2 Evidence-Bound Defender → C3 Judge** + peer triangle curl checks (`E[H · ΔV]` `A/B + B/A` binary duels with exact finite-population stratified CIs `exact_stratified_ci`) while clamping `unsupported`/`scope_limited` defects below `thesis_fatal`.
  - *Stage D (Supermodular $V × H$, $C^1$ Hermite Safe-Toy Guard & Oracle De-Attenuation):* Evaluates `(r_overall, r_V, u_vh_harm, r_experiments, pl_margin)` alongside `pw_win_rate`, attenuates high-rigor low-novelty toys cleanly via the $C^1$ cubic Hermite Safe-Toy guard (`compute_v41_toy_guard`), adjusts LLRs by Arbuzov multiplier $\gamma_v$ across built-in `references/venues.yaml` (or `--accept-rate`) with forward-year recency correction, propagates swap/conflict/finite-$K$/bootstrap uncertainty into a 90% CI, and reports de-noised **Oracle Consensus Merit $P(\text{Accept})$** alongside Single-Shot Lottery $P_{\text{1-shot}}$.
  - *Venue Fit (Scope):* After Stage D, an offline judge compares the candidate with the venue's nominal scope (`scope` in `references/venues.yaml`) and its accepted papers before the target year (bundled presets plus `--scope-catalog`). It labels retrieved papers as direct or partial precedents, assigns `core / established / emerging / weak / out_of_scope` (capped by the cited precedents), and mixes P(Accept) as `f * P_merit + (1 - f) * 0.01` with hand-set factors (`--scope-factors`). The report keeps P(Accept | in scope) next to the adjusted value. Disabled in host-subagent mode; `--venue-fit off` skips it; `p-accept venue-fit` runs it alone.
  - *Stage 2 (Automatic Parallel Best-Paper + Oral / Nominees Standing — Only for `Accept` / `Strong Accept`):* Whenever Stage 1 ends at **Accept** or **Strong Accept**, tell the user clearly: *"Your paper has a strong chance of acceptance, so we are taking a little extra time in parallel to assess its standing among 10 top-tier papers from `<Venue> <PriorYear>`."* P-Accept automatically reuses the exact same parallel blind Stage A+B+C protocol against `K = 10` disjoint top-tier peers—reserving up to `--oral-awards 3` slots for verified official Best / Outstanding / Honorable Mention papers + `7` same-field Orals/Spotlights on AI venues, or expanding up to `6` verified Best Papers & Best Paper Nominees + disjoint same-field accepted peers on award-only architecture/systems venues (`ISCA`, `MICRO`, `ASPLOS`, `HPCA`, `OSDI`, `SOSP`)—reporting the draft's **Accepted Score** and blind standing vs. the Best Papers **without recalibrating or changing Stage 1's $P(\text{Accept})$**. When Stage 2 is scored, retaining the **Strong Accept** positioning label also requires **Stage 2 Accepted Score > 50%** (papers clearing the Stage 1 Strong Accept probability bar with Stage 2 score $\le 50\%$ are capped at **Accept**, with $P(\text{Accept})$ untouched). If Stage 2 is `unavailable`, `disabled` or `failed`, the Stage 1 label is kept and the report shows the Stage 2 status in place of a score. Use `--oral-refs-dir` for a local folder (local PDFs are auto-matched against bundled preset awards/nominees) or `--no-oral` to skip.

---

### Step 3 — Deliver the Two-Part PDF Report & Actionable Diagnostics

Read the generated `p_accept_report.md` (and `.json`), verify that `p_accept_report.pdf` was generated (or re-render anytime with `p-accept render-pdf p_accept_report.json --lang en|zh --out p_accept_report.pdf`; if the user asked in Chinese, pass `--lang zh` and optionally translate the Part II dossier/pairwise prose into natural Chinese in a localized JSON before rendering so the entire PDF reads in cohesive Chinese), and present to the user:
1. **Dashboard PDF Review Report:** Link prominently to the generated `p_accept_report.pdf` (plus `.md` and `.json`), confirm the **Protocol Compliance Receipt** (`STANDARD PROTOCOL VERIFIED`, exact `K`, `M`, and mean same-field similarity), and report the **Peer Alignment (Sanity Check)** result (concordance, Somers' $D$, permutation $p$-value, or `UNVERIFIED` when no tier contrast exists, plus any `WARN`/`FAIL` banner).
2. **Positioning Verdict & Calibrated Acceptance Probability:** Present the 5-tier venue-calibrated positioning band (**Reject → Borderline Reject → Borderline Accept → Accept → Strong Accept**), headline Oracle Consensus Merit $P(\text{Accept})$ with 90% CI and base-rate lift ratio (plotted directly on the Page-1 `0% → 100%` number line), alongside the Single-Shot Committee Lottery $P_{\text{1-shot}}$, listwise/pairwise breakdown, and Arbuzov noise multiplier $\gamma_v$. When Stage 2 ran, also report the draft's **Accepted Score** (percentile, mean rank `#X.X/11`, exact basket mix e.g. `3 Best/Award + 7 Oral`, blind standing vs. the Best Papers, and `#2/#5/#8` top-tier anchor duels) while keeping Stage 1's $P(\text{Accept})$ untouched.
3. **Peer-Anchored Dimension Profile:** Mean rank and peer percentile vs. prior-year accepted papers across **Novelty, Methodology, Experiments, Clarity, Veto Resistance, and Overall Merit**.
4. **Direct Head-to-Head Pairwise Verdicts:** Win/tie/loss outcomes and `E[H · ΔV]` verdict summaries against the stratified accepted anchors (plus C1/C2/C3 isolated Prosecutor/Defender findings).
5. **Actionable Revision Priorities:** Concrete strengths where the draft beats accepted peers, the specific technical/empirical gaps hurting its standing, and the **top 3 highest-leverage revisions** before submission.

---

## Honest Limits (tell the user)

- Peer review itself has substantial irreducible noise near the decision cutoff (Arbuzov et al., 2026: even top-10% ICLR papers face ~15–25% single-shot rejection). A strong paper realistically lands in the **45%–75%** range rather than 95%+.
- On held-out ICLR 2023 out-of-fold validation (`results/v41/v41_cv_summary.json`), `v4_1` achieves `ROC-AUC = 0.824` (`95% CI [0.743, 0.897]`) fused ($N=120$) and `0.778` listwise ($N=200$, `ECE = 0.042`). On clean held-out ICLR 2025 ($N=60$ ensemble), `v4_1` separates tiers monotonically from `Withdrawn 6.7%` and `Desk-Rej 20.8%` through `Reject 30.4%`, `Poster 33.7%`, `Spotlight 38.4%`, up to `Oral 72.5%` (Spearman rating $\rho = 0.494$, $p = 6.0 \times 10^{-5}$ for `sol_1shot`; inter-model Spearman $\rho = 0.937$), with `0%` inversions (`0/243`) on the Safe-Toy stress test.
- On zero-shot Computer Architecture (`ISCA/ASPLOS/MICRO/HPCA`, $N=45$), `v4_1` separates Best Papers from regular accepted papers at **`ROC-AUC 0.778`** (`95% CI [0.611, 0.912]`, Mann-Whitney $p = 0.00136$; `0.707` on 2026 post-cutoff papers, $n=20$) with zero architecture retraining.
- The venue-fit factors are hand-set priors, not fitted on decisions; report the fit level, its precedents, and P(Accept | in scope) alongside the adjusted P(Accept).
- Treat the output as a calibrated, peer-anchored second opinion with a 90% confidence interval—not an oracle verdict.
