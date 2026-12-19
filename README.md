<div align="center">

# P-Accept v4.1

### Know where your paper stands — *before* you wait months for reviews.

**Compare your draft with real papers accepted at your target conference. Get an acceptance estimate and a review you can use to revise it.**

[English](README.md) · [简体中文](README_CN.md) · [Quick start](#quick-start) · [Example report](examples/example_report_ICLR2025_Oral.pdf) · [Results](RESULTS.md)

[![Version](https://img.shields.io/badge/version-v4.1-0f172a.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20Cursor-15803d.svg)](#quick-start)

</div>

[![P-Accept v4.1 benchmarks. ICLR 2025 acceptance AUC 0.723, rank correlation 0.937 between evaluators, and architecture award AUC 0.778 compared with 0.529 for direct GPT scoring.](figures/v41_benchmarks.svg)](RESULTS.md)

**An AI reviewer gives your paper 7/10. How would it score the papers that got in?**

By default, P-Accept finds ten related papers accepted at your target conference the year before, removes identifying details, and shuffles your draft in with them.

## What's new in v4.1?

### Can a well-written paper fool an AI reviewer?

**Paper A** solves a long-standing problem with a simple idea and two convincing experiments.

**Paper B** introduces elaborate mathematics and pages of experiments. Its advantage disappears as soon as a baseline is allowed to use a standard technique.

Even v3.0 could give Paper B a high score. In v4.1 the reviewer considers two questions separately.

| | What the reviewer asks |
|---|---|
| **Scientific value** | If the claims hold, what can we do or understand today that we couldn't before? |
| **Credibility** | Do the proofs, experiments, and comparisons support those claims? |

That distinction matters when you revise. If the idea is strong but the evidence is thin, a well-chosen experiment could help. If a simpler method already solves the problem, adding more tables may do little.

[![In 243 simulated comparisons the lower-novelty profile tied or won 220 times with v2.7, 182 times with v4 ruler, and zero times with v4.1.](figures/v41_novelty.svg)](results/v41/v41_cv_summary.json)

[This simulation](experiments/cv_v41_validation.py) pairs 27 polished, low-novelty score profiles with 9 more original profiles with weaker execution. It tests the scoring rule. Recognizing novelty in a real manuscript is a separate challenge.

[See the novelty prompt](prompts/v41_stage_b_value_system.md) · [Help us catch mistakes](#can-you-fool-p-accept)

## Quick start

You'll need Python 3.10+ and access to an AI model. These commands install the v4.1 development branch on macOS or Linux.

```bash
git clone --branch feat/dev4.0 https://github.com/mikutyan4/P-Accept.git
cd P-Accept
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Use your AI agent

```bash
p-accept install-skill --agent codex
```

Replace `codex` with `claude`, `gemini`, `cursor`, or `all` as needed. Open your agent in the folder containing your draft. Try this prompt.

> Use P-Accept to review `draft.pdf` for ICLR 2027. Generate a PDF report and tell me which revision would make the biggest difference.

### Or run it from the terminal

```bash
p-accept evaluate --candidate ./draft.pdf --venue ICLR --year 2027 --out ./report.pdf
```

Prefer a guided setup? Run `p-accept wizard`. For a Chinese PDF, add `--lang zh` to the evaluation command.

**Before reviewing an unpublished draft**, check your model provider. Automatic selection can use a configured API and consume paid quota. Blinding happens locally, but a cloud evaluator receives manuscript content, which can include page images. You can select a provider explicitly with `--model`.

## What you get

P-Accept writes a **PDF review**, a Markdown report, and a JSON result. Start with the reviewer's explanation of the biggest weakness. Use the rankings to see whether the same issue shows up across comparisons.

Kinetix ranked second for novelty but closer to fifth for experiments. The [review summary](figures/v41_overview.svg) suggests testing whether the agent can handle tasks unlike those it trained on.

[![Kinetix v3.0 review card showing a 91.3% acceptance estimate and peer rankings.](figures/report_pdf_preview.png)](examples/example_report_ICLR2025_Oral.pdf)

*Kinetix · ICLR 2025 · v3.0 example*   [Open the full PDF](examples/example_report_ICLR2025_Oral.pdf) · [中文 PDF](examples/example_report_ICLR2025_Oral_zh.pdf)

| Example from v3.0 | Target | Estimated P(Accept) | Verdict |
|---|---|---:|---|
| [Kinetix · PDF](examples/example_report_ICLR2025_Oral.pdf) | ICLR | 91.3% | Strong Accept |
| [Context Language Models · PDF](examples/example_report_CLM_ICLR2027.pdf) | ICLR | 86.9% | Strong Accept |
| [RPU · PDF](examples/example_report_RPU_vs_ISCA2025.pdf) | ISCA | 17.7% | Borderline Reject |

> **Short drafts**
>
> When a main-text page limit is available, this branch automatically assigns **Reject (0.5%)** to PDFs more than two pages short of that limit. For an eight-page limit, five pages trigger the rule and six pass it. A `PAGE LIMIT REJECT` report contains no scientific review or novelty score.

## Choose a token mode

**Save is the default.** All three modes evaluate novelty, methodology, experiments, clarity, potential reasons for rejection, and overall contribution.

| Mode | Papers compared with your draft | How it works |
|---|---:|---|
| **Save** (`save`) | 10 | One run for all six dimensions |
| **Standard** (`standard`) | 10 | Three runs for all six dimensions, plus extra checks on the reference papers |
| **Min** (`min`) | 6 | The same review schedule as Save, with a smaller comparison group |

Ask your agent to use **Min** for a first look or add `--token-mode standard` for a more thorough check. Actual token use depends on the papers, model, and cache. Strong submissions can trigger a second comparison with award or oral papers. Add `--no-oral` to skip it.

## How it works

[![Match ten papers, hide identities, compare value and evidence, and produce a review.](figures/v41_workflow.svg)](prompts/README.md)

1. **Find comparable papers.** P-Accept searches 56,105 paper records across 23 conferences and retrieves available PDFs. Preview the matches with `p-accept search-peers --candidate ./draft.pdf --venue ICLR --year 2027`.
2. **Blind the review.** The program removes identifying cues, checks for remaining identifiers, and shuffles the papers. The evaluator reviews the supplied material without web search.
3. **Rank and challenge.** Reviewers compare papers in different orders, check selected pairs in both directions, and look for evidence that supports or rules out serious objections.
4. **Estimate acceptance.** P-Accept combines the comparisons with historical review data and the venue's acceptance rate. The report includes an uncertainty interval.
5. **Check venue fit.** The comparison papers are in scope by construction, so the ranking alone cannot tell whether the venue takes your kind of paper. A separate judge reads the venue's call for papers and the papers it accepted in earlier years, and decides how well the submission fits. A poor fit lowers P(Accept); the report shows both values.

### Can I use this outside AI?

Yes. For example, use `--venue MICRO` for computer architecture. Run `p-accept presets` to see available conference years. For a custom venue, supply relevant accepted PDFs and the historical acceptance rate. This example uses a 25% rate.

```bash
p-accept evaluate --candidate ./draft.pdf --refs-dir ./accepted_papers \
  --venue MyConference --year 2027 --accept-rate 0.25 --out ./report.pdf
```

The comparison papers change with the field. The novelty prompt is shared across disciplines, so check whether its reasoning fits your field.

### Does the venue take this kind of paper?

A software-engineering study can outrank off-topic NLP papers and still be rejected at ACL for scope. Venues also drift: ACL now accepts papers on code models, LLM agents, and LLM safety, which a narrow reading of its call would exclude. P-Accept judges fit from both sources:

- the call for papers (`scope` in `configs/venues.yaml`, or `--scope-statement`);
- the papers the venue accepted before the target year (the bundled presets plus any `--scope-catalog` file in JSON, JSONL, or CSV with at least a `title` column).

The judge sorts the retrieved accepted papers into **direct** precedents (same object of study and the element that made them fit the venue), **partial** precedents (same domain or method without that element), and word-only matches, which do not count. It then assigns a fit level, which is capped by the precedents it cites:

| Fit level | Meaning | Default factor |
|---|---|---:|
| Core | Within the call for papers | 1.00 |
| Established | Outside the traditional core; two or more direct precedents | 0.90 |
| Emerging | One direct precedent, or several partial ones plus a venue-relevant element | 0.60 |
| Weak | Only partial precedents | 0.25 |
| Out of scope | No precedent, outside the call | 0.05 |

The factor is the probability that the committee reviews the paper on merit rather than rejecting it for scope: P(Accept) = factor × P(Accept | in scope) + (1 − factor) × 1%. The factors are priors set by hand, not fitted values. Change them with `--scope-factors core=1,weak=0.3`, or turn the stage off with `--venue-fit off`. To check fit alone, without a full evaluation, run:

```bash
p-accept venue-fit --candidate ./draft.pdf --venue ACL --year 2026 --model claude:claude-opus-5-5
```

## How reliable is it?

In the opening figure, the left panel shows GPT-6.2-Sol estimates for 60 ICLR papers. Each dot in the middle is one of those papers, ranked by both Sol and Astra. The right panel compares direct GPT-6.2-Sol scores with the P-Accept ensemble on the same 45 accepted architecture papers. The chart below averages the two evaluators’ estimates for the 60 ICLR papers.

[![Mean estimates on 60 ICLR 2025 papers ranged from 30.4% for rejects to 33.7% for posters, 38.4% for spotlights, and 72.5% for oral papers.](figures/v41_outcomes.svg)](results/v41/v41_cv_summary.json)

Oral papers stand out. Rejected papers and posters were only **3.3 percentage points** apart on average. Near the cutoff, pay particular attention to the specific concerns in the review.

| v4.1 evaluation | Papers | Result |
|---|---:|---|
| ICLR 2023, cross-validation | 120 | ROC-AUC 0.824 |
| ICLR 2025, held-out set, single model | 60 | ROC-AUC 0.723 |
| Architecture, award winners vs. regular accepted papers | 45 | ROC-AUC 0.778 |
| Initial blind test, four strong and four negative examples | 8 | All eight classified on the expected side of the acceptance threshold |

ROC-AUC measures how well a system ranks two groups. A random ranking scores 0.5 and a perfect ranking scores 1.0. The architecture test compared papers that were **already accepted**. The eight-paper test is an early check. We still need more independent examples to measure how often polished but weak work slips through.

In an [earlier test](results/gemini_reduced_analysis.json), GPT-6.2-Sol and Gemini 4 Neon reviewed the same 115 papers. Their acceptance estimates differed by 16.4 percentage points on average when asked directly and 10.2 points with P-Accept. This measures agreement between models.

[![On the same 115 papers, the average absolute gap between two models fell from 16.4 to 10.2 percentage points.](figures/v41_agreement.svg)](RESULTS.md)

[Results and confidence intervals](RESULTS.md) · [Mathematical details](PROOF.md) · [v3.0 technical report](docs/P_Accept_Technical_Report.pdf)

## What counts as novelty in your field?

Does a new hardware design change what fits within a power budget? Does a shorter proof remove an assumption everyone thought was necessary?

Help us improve the [novelty prompt](prompts/v41_stage_b_value_system.md). [Open a public issue](https://github.com/mikutyan4/P-Accept/issues/new) with your field, a public or invented example, and the question you wish the reviewer had asked. A pair of examples that should score differently is especially useful.

## Can you fool P-Accept?

Did an AI-generated paper get a high score for a trivial idea? Did we miss a genuinely original contribution? We care about the quality of the idea, regardless of who wrote the paper.

**Keep private material out of GitHub issues and pull requests.** Never share a manuscript you received in confidence as a reviewer.

**[Upload a PDF or leave a message](https://docs.google.com/forms/d/e/1FAIpQLSdqP-5tZoQCueEXCd4qZYNE1FvcNoQRaAaaH6etKGUVtW-NAA/viewform?usp=header)**

Both fields are optional. Attach one PDF (up to 100 MB), tell us what the review missed, or do both. Google requires sign-in and records your account name, email, and photo when you upload a file. Share only material you have permission to share.

Only the project owner reviews submissions. We use them to improve P-Accept and delete them within 90 days. We never publish your paper or identity. We’ll ask separately before using external AI or sharing anonymized findings. For early deletion, use the same form and mention the filename and submission date.

## Contributing

We welcome new venues, model adapters, reproducible tests, and ways to reduce token use. See the [contributing guide](CONTRIBUTING.md), [prompt library](prompts/README.md), and [data sources](DATA_SOURCES.md).

Released under the [MIT License](LICENSE).
