<div align="center">

# P-Accept v4.1

### 不用等几个月才拿到审稿意见。投稿前，先看看你的论文处在什么水平。

**把你的稿件和目标会议真正录用的论文放在一起盲评，估算录用概率，找出最值得修改的地方。**

[English](README.md) · [简体中文](README_CN.md) · [快速上手](#快速上手) · [中文报告示例](examples/example_report_ICLR2025_Oral_zh.pdf) · [实验结果](RESULTS.md)

[![版本](https://img.shields.io/badge/version-v4.1-0f172a.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![MIT 许可证](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20Cursor-15803d.svg)](#快速上手)

</div>

[![P-Accept v4.1 基准测试。ICLR 2025 录用预测 AUC 为 0.723，两个模型的排名相关系数为 0.937。体系结构获奖论文识别 AUC 为 0.778，GPT 直接打分为 0.529。](figures/v41_benchmarks_zh.svg)](RESULTS.md)

**AI 给你的论文打了 7 分。那去年中稿的论文能得几分？**

P-Accept 默认从目标会议上一年录用的论文中找出十篇相关工作，隐去身份信息，再把你的稿件混入其中，打乱顺序进行盲评。

## v4.1 有什么新变化？

### 论文写得漂亮，能骗过 AI 审稿人吗？

**论文 A** 用一个简单的想法解决了一个长期难题，只做了两个实验，就把关键问题讲清楚了。

**论文 B** 有复杂的数学推导和好几页实验。可一旦允许基线方法使用一种常规技巧，它的优势就消失了。

这样的论文 B，连 v3.0 也可能给出高分。到了 v4.1，我们把两个问题分开来问。

| | 审稿人要回答的问题 |
|---|---|
| **科学价值** | 假设论文的结论成立，我们现在能做到或理解哪些过去做不到、想不明白的事？ |
| **可信度** | 论文给出的证明、实验和对比，能支撑它的核心结论吗？ |

这两个问题的答案会直接影响你怎么改论文。如果想法有价值，但证据还不够，一个设计得当的实验就可能很有帮助。如果更简单的方法已经能解决同一个问题，再加几张表格又能带来多少价值？

[![243 组模拟比较中，创新性较低的方案打平或胜出的次数分别为 v2.7 的 220 次、v4 ruler 的 182 次和 v4.1 的 0 次。](figures/v41_novelty_zh.svg)](results/v41/v41_cv_summary.json)

[这项模拟测试](experiments/cv_v41_validation.py)把 27 组创新性较低、完成度高的评分与 9 组创新性较高、完成度略低的评分两两比较。它检验的是评分规则。能否从真实论文中识别创新性，还要用独立样本验证。

[查看创新性评估提示词](prompts/v41_stage_b_value_system.md) · [帮我们发现误判](#你的论文能骗过-p-accept-吗)

## 快速上手

你需要 Python 3.10 或更高版本，以及一个可用的 AI 模型。以下命令适用于 macOS 和 Linux，会安装 v4.1 开发分支。

```bash
git clone --branch feat/dev4.0 https://github.com/mikutyan4/P-Accept.git
cd P-Accept
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### 直接交给 AI 助手

```bash
p-accept install-skill --agent codex
```

如果使用其他助手，把 `codex` 换成 `claude`、`gemini`、`cursor` 或 `all`。在稿件所在目录打开助手，试试下面这句话。

> 用 P-Accept 帮我评估 `draft.pdf` 投稿 ICLR 2027 的录用概率，生成一份中文 PDF 报告，告诉我优先改哪一点最有帮助。

### 也可以使用命令行

```bash
p-accept evaluate --candidate ./draft.pdf --venue ICLR --year 2027 --lang zh --out ./report.pdf
```

想跟着向导一步步操作？运行 `p-accept wizard`。如果需要英文 PDF，去掉 `--lang zh` 即可。

**评估未公开的稿件前，请先确认使用哪个模型。** 自动选择模型时，程序可能调用已配置的 API 并产生费用。匿名化在本地完成，使用云端模型时，稿件内容仍会发送给服务商，其中可能包括页面图片。可通过 `--model` 指定模型。

## 你会拿到什么？

P-Accept 会生成 **PDF 评审报告**、Markdown 报告和 JSON 结果。建议先看审稿人认为最关键的问题，再对照各项排名，判断这个问题是否在多次比较中反复出现。

Kinetix 在创新性上排第 2，实验排名则接近第 5。[评审速览](figures/v41_overview_zh.svg)指出，模型在熟悉的任务上表现不错，但面对结构不同的新任务，还能做得一样好吗？

[![Kinetix 的 v3.0 中文评审报告首页，估计录用概率为 91.3%，含各维度排名。](figures/report_pdf_preview_zh.png)](examples/example_report_ICLR2025_Oral_zh.pdf)

*Kinetix · ICLR 2025 · v3.0 报告示例*　[查看完整中文 PDF](examples/example_report_ICLR2025_Oral_zh.pdf) · [英文 PDF](examples/example_report_ICLR2025_Oral.pdf)

| v3.0 报告示例 | 目标会议 | 估计录用概率 | 评估结论 |
|---|---|---:|---|
| [Kinetix · 中文 PDF](examples/example_report_ICLR2025_Oral_zh.pdf) | ICLR | 91.3% | Strong Accept |
| [Context Language Models · PDF](examples/example_report_CLM_ICLR2027.pdf) | ICLR | 86.9% | Strong Accept |
| [RPU · PDF](examples/example_report_RPU_vs_ISCA2025.pdf) | ISCA | 17.7% | Borderline Reject |

> **短稿提醒**　当程序读到正文页数上限时，如果 PDF 的正文比上限至少少三页，当前分支会直接给出 **Reject（0.5%）**。例如，上限为八页时，五页会触发规则，六页可以通过。标有 `PAGE LIMIT REJECT` 的报告没有经过学术评审，也没有创新性评分。

## 如何选择 Token 模式？

**默认使用 Save。** 三种模式都会评估创新性、研究方法、实验、表达清晰度、可能导致拒稿的关键问题和整体贡献。

| 模式 | 参评论文数（不含你的稿件） | 评估方式 |
|---|---:|---|
| **Save**（`save`） | 10 | 六个维度各排一次 |
| **Standard**（`standard`） | 10 | 六个维度各排三次，并对参评论文做额外的一致性检查 |
| **Min**（`min`） | 6 | 与 Save 的评估方式相同，减少参评论文数量 |

初稿想先看个大概，可以让助手使用 **Min**。投稿前想做更完整的检查，可以加上 `--token-mode standard`。实际消耗取决于论文长度、模型和缓存命中情况。表现较好的稿件还可能进入第二轮，与获奖论文或口头报告论文比较。加上 `--no-oral` 可以跳过第二轮。

## 工作原理

[![将稿件与十篇论文一同匿名化，打乱顺序，分别评估价值和证据，再给出录用概率与修改建议。](figures/v41_workflow_zh.svg)](prompts/README.md)

1. **寻找可比的论文。** P-Accept 从 23 个会议的 56,105 条论文记录中检索相关工作，获取可下载的 PDF。运行 `p-accept search-peers --candidate ./draft.pdf --venue ICLR --year 2027` 可以预览匹配结果。
2. **匿名盲评。** 程序去除身份线索，检查是否有遗漏，再打乱论文顺序。评审期间，模型只能依据提供的材料判断，不能联网检索。
3. **多轮比较与质疑。** 审稿人按不同顺序阅读并排名，选取部分论文交换顺序做两两比较，再查找能够证实或排除重大质疑的证据。
4. **估算录用概率。** 程序结合比较结果、历史评审数据和目标会议录用率给出估计值，报告中也会提供不确定性区间。
5. **检查会议范围。** 参评论文本身都在会议范围之内，所以排名无法说明会议是否接收这类论文。另一个评审步骤会对照会议征稿范围和往年已录用论文，判断稿件是否契合该会议。契合度低会降低录用概率，报告同时列出调整前后的数值。

### AI 以外的领域也可以用吗？

可以。例如，体系结构论文可以用 `--venue MICRO`。运行 `p-accept presets` 查看已收录的会议及年份。对于自定义会议，请提供同领域已录用论文的 PDF 和历史录用率。下面的例子假设录用率为 25%。

```bash
p-accept evaluate --candidate ./draft.pdf --refs-dir ./accepted_papers \
  --venue MyConference --year 2027 --accept-rate 0.25 --lang zh --out ./report.pdf
```

参评论文会随领域变化。目前各领域共用一套创新性评估提示词，请结合所在领域的实际标准判断评审意见是否合理。

### 会议接收这类论文吗？

一篇软件工程研究可能在排名上胜过不相关的 NLP 论文，却仍因超出范围被 ACL 拒稿。会议范围也会扩展：ACL 如今接收代码模型、LLM 智能体和 LLM 安全方面的论文，而按字面理解它的征稿范围并不包括这些方向。P-Accept 依据两类证据判断契合度：

- 征稿范围（`configs/venues.yaml` 中的 `scope`，或 `--scope-statement`）；
- 目标年份之前该会议录用的论文（内置预设，加上 `--scope-catalog` 提供的 JSON、JSONL 或含 `title` 列的 CSV 文件）。

评审模型把检索到的已录用论文分为**直接先例**（研究对象相同，且具备使其契合该会议的要素）、**部分先例**（领域或方法相同，但缺少该要素）和仅词语重合的论文（不计入），再给出契合等级。等级不能超过所引先例能支持的上限：

| 契合等级 | 含义 | 默认系数 |
|---|---|---:|
| Core | 属于征稿范围 | 1.00 |
| Established | 超出传统核心，但有两篇以上直接先例 | 0.90 |
| Emerging | 一篇直接先例，或多篇部分先例且稿件含有与会议相关的要素 | 0.60 |
| Weak | 只有部分先例 | 0.25 |
| Out of scope | 无先例，且不在征稿范围内 | 0.05 |

系数表示程序委员会按质量评审、而不因范围拒稿的概率：P(Accept) = 系数 × P(Accept | 在范围内) + (1 − 系数) × 1%。这些系数是人工设定的先验值，并非拟合结果。可用 `--scope-factors core=1,weak=0.3` 修改，或用 `--venue-fit off` 关闭该步骤。只检查契合度、不做完整评估时运行：

```bash
p-accept venue-fit --candidate ./draft.pdf --venue ACL --year 2026 --model claude:claude-opus-5-5
```

## 结果有多可靠？

首页基准测试图的左侧是 GPT-6.2-Sol 对 60 篇 ICLR 论文的预测。中图每个点代表其中一篇论文，越接近虚线，Sol 和 Astra 给出的排名就越接近。右图比较了直接用 GPT-6.2-Sol 打分与 P-Accept 双模型评估在同一组 45 篇体系结构录用论文上的表现。下图展示两个模型对 60 篇 ICLR 论文的平均预测。

[![在 60 篇 ICLR 2025 论文中，拒稿、海报、亮点报告和口头报告组的平均录用概率估计分别为 30.4%、33.7%、38.4% 和 72.5%。](figures/v41_outcomes_zh.svg)](results/v41/v41_cv_summary.json)

口头报告组的平均得分明显更高，但拒稿组与海报组平均只差 **3.3 个百分点**。在录用线附近，建议优先看评审指出的具体问题。

| v4.1 评估任务 | 论文数 | 结果 |
|---|---:|---|
| ICLR 2023，交叉验证 | 120 | ROC-AUC 0.824 |
| ICLR 2025，独立测试集，单模型 | 60 | ROC-AUC 0.723 |
| 体系结构，获奖论文与普通录用论文 | 45 | ROC-AUC 0.778 |
| 初步盲测，四篇高质量论文与四篇负样本 | 8 | 八篇均落在预期的录用或拒稿区间 |

ROC-AUC 衡量系统对两组论文的排序能力。随机排序为 0.5，完美排序为 1.0。体系结构实验中的论文**都已被录用**。八篇论文的盲测只是初步结果。要知道有多少包装精美但贡献有限的论文能蒙混过关，还需要更多独立样本。

在 [v4.1 之前的实验](results/gemini_reduced_analysis.json)中，GPT-6.2-Sol 和 Gemini 4 Neon 分别评估了同样的 115 篇论文。采用 P-Accept 后，两个模型对同一篇论文的录用概率估计平均相差 10.2 个百分点，直接提问时相差 16.4 个百分点。这个实验衡量模型之间的一致性。

[![同样的 115 篇论文，直接提问与 P-Accept 的模型间平均绝对差分别为 16.4 和 10.2 个百分点。](figures/v41_agreement_zh.svg)](RESULTS.md)

[实验结果与置信区间](RESULTS.md) · [数学原理](PROOF.md) · [v3.0 技术报告](docs/P_Accept_Technical_Report.pdf)

## 你的领域如何判断创新性？

新的硬件设计能否让过去超出功耗预算的任务跑起来？一份更短的证明，是否去掉了大家一直以为必不可少的假设？

欢迎一起改进[创新性评估提示词](prompts/v41_stage_b_value_system.md)。你可以[提交公开 Issue](https://github.com/mikutyan4/P-Accept/issues/new)，写明研究领域，给出公开或虚构的例子，再告诉我们审稿人应该多问哪一个问题。如果能提供一对理应得到不同评价的例子，就更有帮助了。

## 你的论文能骗过 P-Accept 吗？

AI 生成的论文想法平平，却拿到了高分？一个真正有新意的工作反而被低估了？无论谁写了这篇论文，我们都想知道系统在哪里判断错了。

**请勿在公开 Issue 或 PR 中上传私密材料。** 请勿提交你以审稿人身份收到的保密稿件。

**[上传 PDF 或留言](https://docs.google.com/forms/d/e/1FAIpQLSdqP-5tZoQCueEXCd4qZYNE1FvcNoQRaAaaH6etKGUVtW-NAA/viewform?usp=header)**

表单只有两项，均可选。一份 PDF（最多 100 MB），以及一段说明误判原因的留言。Google 表单要求登录。上传时会记录账号姓名、邮箱和头像。请只分享有权提供的材料。

仅项目负责人可查看反馈，材料只用于改进 P-Accept，90 天内删除。我们不会公开稿件或身份信息。使用外部 AI 或公开匿名结论前，我们会另行征得同意。如需提前删除，请在同一表单中留言告知文件名和提交日期。

## 参与贡献

欢迎补充会议数据、适配新模型、设计可复现的测试，或帮助减少 Token 消耗。详见[贡献指南](CONTRIBUTING.md)、[评审提示词](prompts/README.md)和[数据来源](DATA_SOURCES.md)。

本项目采用 [MIT 许可证](LICENSE)。
