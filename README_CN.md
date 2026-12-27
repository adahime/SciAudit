# SciAudit (`v1.1.0`)

[![SciAudit CI](https://github.com/adahime/SciAudit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adahime/SciAudit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/Dependencies-stdlib_%2B_NumPy-0f766e.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24752563.svg)](https://doi.org/10.5281/zenodo.24752563)
[![Interactive Portal](https://img.shields.io/badge/交互式台账-196_篇顶刊实锤-047857.svg)](https://adahime.github.io/)

[English](README.md) | **简体中文** | [196 篇交互式检索官网](https://adahime.github.io/) | [尽调咨询与出版商合作](PUBLISHER_INTEGRATION.md) | [版本更新历程](CHANGELOG.md)

**面向科研代码、`.xlsx`/`.csv` 源数据附表（含底层公式）与论文手稿全文（`.pdf`/`.docx`/`.xml`/`.html`）的确定性静态核验引擎，完全基于 Python 标准库与 NumPy 构建。**

> **零不可信代码执行 · 零大模型调用 · 零重型第三方依赖 · 纯 CPU 离线秒级运行（标准模式中位 ~2.7s / Fast-Gate 更快） · 开源协议 `Apache-2.0`**

> [!IMPORTANT]
> **安装提示与同名包消歧义：** 请**不要**直接执行 `pip install sciaudit`，PyPI 上的 `sciaudit` 属于一个更早发布的无关 Python 轻量级 ML 检查工具（`lbhoffnung/SciAudit`，`v0.1.0`，2026 年 3 月发布）。本仓库（`adahime/SciAudit`）为独立开发的全栈科研静态核验引擎，覆盖多语言代码（`Python`、`R`、`MATLAB`、`Stata`、`Jupyter`、`R Markdown`）、`.xlsx`/`.csv` 源数据附表（数值与底层公式）、论文手稿全文（`.pdf`、`.docx`、`.xml`、`.html`）及 `.zip` 补充材料包，与前述 PyPI 包无任何隶属关系。请直接从 GitHub 安装本仓库（**无需安装 Git** 也可直接装）：
> ```bash
> # 免 Git 一行安装（如需解析 .pdf 手稿可在末尾追加 pdfplumber pypdf）：
> pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip"
> # 或通过 Git 安装：
> pip install "git+https://github.com/adahime/SciAudit.git"
> ```

SciAudit 可在不运行用户脚本的前提下，直接静态检查 Python、R、R Markdown、Jupyter Notebook、MATLAB、Stata、多工作表 Excel/CSV 源数据附表、论文手稿全文（`.pdf`、`.docx`、JATS `.xml`、`.html`）以及未解压的 `.zip` 补充材料包，在同行评审开始前揪出可复现的机械性缺陷：划分前全局归一化或过采样泄露、拿测试集早停或调参、漏掉患者/空间站点/分子骨架分组隔离、`.xlsx` 底层公式与缓存数值矛盾或汇总漏行、正文统计检验量与 P 值复算不拢，以及论文声明、正表与代码或源数据之间的前后矛盾。

### 这款软件可以用来：
- 扫描科研论文代码仓库（`Python`、`R`、`MATLAB`、`Stata`、`Jupyter`、`R Markdown`）
- 直接核查论文手稿全文（`.pdf`、`.docx`、`.xml`、`.html`）里的检验统计量、P 值、置信区间与百分比算术，哪怕既没开源代码也没附表也能审
- 核验出版商托管的 `.xlsx` / `.csv` 源数据附表（含底层公式与 `.zip` 压缩包直扫），并与论文正表及 Methods 声明自动交叉对账
- 在投稿或审稿前 3 秒揪出训练与测试集泄露、统计公式乌龙与违背物理常识的越界数值，拯救审稿人与编辑部凌晨两点肉眼硬啃三千行分析脚本的发际线

### 这款软件不能用来：
- 检测论文 AI 率
- 帮您写论文
- 给二号审稿人祈福保佑直接 Accept、预测下期双色球号码，或者拿来扫描 `SciAudit` 自己的源码



> **开源版边界与商业尽调 / 机构合作：** 本开源仓库面向投稿前自查与日常同行评审，聚焦代码数据流、表格公式与统计一致性核验。针对源数据篡改鉴定的深层取证模块（如 OpenXML 编辑溯源、仪器量化步长核查与跨工作簿尾数比对）为避免被针对性规避，在独立闭源库中维护。如需生物医药投资尽调（Biotech Due Diligence）、机构或律所独立复核、课题组投前私密核查或出版商流水线对接，请参阅 [`PUBLISHER_INTEGRATION.md`](PUBLISHER_INTEGRATION.md) 或直接发信至 `takuru1048596@gmail.com`。

### v1.1.0 更新速览（[查看完整更新历程](CHANGELOG.md)）
- 新增 `.xlsx` 底层公式与缓存值核验（`CORE-STAT-006`），无需额外依赖即可检查公式计算结果是否与显示数值矛盾，并识别拖拽错列或汇总区间漏行。
- 强化按列赋值、拼接切片与切分辅助函数的数据流追踪，揪出隐藏更深的切分前特征泄露，同时自动放行未使用的缩放副本与掩码切片。
- 升级全文 JATS XML 与多级表头解析，支持内嵌表格隔离、双列分离点估计与置信区间配对、科学计数法上标折叠及跨行跨列表头对齐，完整保留 `.zip` 免解压直扫、`DOC-STAT-006` 检验复算与 `--sarif` 报告跳转能力。

---

## 实证研究亮点与公开实锤台账

- **七大顶刊无脱敏实证台账（`196` 篇人工逐条核验正式出版版 VoR，2026 年 12 月）：** 完整无脱敏双卷 PDF 与配套可机读主表 Excel 已永久归档于 CERN Zenodo（[doi:10.5281/zenodo.24752563](https://doi.org/10.5281/zenodo.24752563)），并同步上线交互式检索官网 **[adahime.github.io](https://adahime.github.io/)**（`167` 篇无既有勘误、`29` 篇无关勘误未修；内含 `152` 条官方直达文件/PMC/代码仓库链接；严格依据最终正式出版版核验，零 NIHMS 稿件）：
  - **CNS 三大顶刊（`68` 篇）：** *Nature*（`45`）、*Cell*（`14`）、*Science*（`9`），累计 `19,248` 次 OpenAlex 引用（`Tier 1: 8`、`Tier 2: 36`、`Tier 3: 24`；`58` 篇无勘误 + `10` 篇未修），涵盖直接拿测试集训练的 `lda.fit(X_test, y_test)`（*Science* 2023）、`17,286` 条标称非配对 BH-FDR 实际为配对 `T.TEST(..., 2, 1)` 且重算后 `1,876` 个显著单元格崩塌至仅剩 `1` 个（*Nature* 2022）、变量覆盖画重 ROC 曲线（*Cell* 2023）以及 100 次随机种子 `=TTEST` 伪重复（*Nature* 2025）等硬伤。
  - **医学四大刊均匀随机抽样（`128 / 3,500` 篇 = `3.66%`；共 `208` 项独立错误 / `214` 格）：** 每刊均匀随机抽样 `875` 篇正式出版版——*The BMJ* `63/875`（`7.20%`）、*The Lancet* `30/875`（`3.43%`）、*JAMA* `22/875`（`2.51%`）、*NEJM* `13/875`（`1.49%`）（`Tier 1: 9`、`Tier 2: 73`、`Tier 3: 46`；`109` 篇无勘误 + `19` 篇未修）。
- **早期跨七大学科 Q1 大规模审计（`8,572` 篇论文）：** 跨 72 本期刊与顶会逐行人工复核确认 `216` 例可复现缺陷（`0 / 215` 篇在刊论文此前带有纠错通告；总加盐存证库见 [doi:10.5281/zenodo.24581040](https://doi.org/10.5281/zenodo.24581040)）。
- **早期三大顶刊代码执行技术公报（`advisory-2026-11-28/`，*Nature*、*Science*、*Cell* 正刊 `34` 例）：** 直接内置于 [`advisory-2026-11-28/`](advisory-2026-11-28/) 并归档于 CERN Zenodo（[doi:10.5281/zenodo.24617211](https://doi.org/10.5281/zenodo.24617211)）：
  - [`01_CNS_34_Empirical_Register_CN.pdf`](advisory-2026-11-28/01_CNS_34_Empirical_Register_CN.pdf)（[EN](advisory-2026-11-28/01_CNS_34_Empirical_Register_EN.pdf) | [CSV](advisory-2026-11-28/01_CNS_34_Empirical_Register.csv)）：纯客观实证记录（OpenAlex 被引 `12,670` 次 / Crossref 被引 `10,394` 次；`0 / 34` 既有纠错通告），含 **3** 例完全公开的可复现基准（`CNS-01`–`CNS-03`）与 **31** 例 COPE 保密托管 256 位加盐 SHA-256 承诺（`CNS-04`–`CNS-34`）。
  - [`02_Position_Note_Automated_Verification_CN.pdf`](advisory-2026-11-28/02_Position_Note_Automated_Verification_CN.pdf)（[EN](advisory-2026-11-28/02_Position_Note_Automated_Verification_EN.pdf)）：两页技术倡议书《给 AI 时代的科研套上马鞍：关于建立自动化代码与源数据投前核验机制的技术倡议》。
  - [`reproduce_3_exemplars.py`](advisory-2026-11-28/reproduce_3_exemplars.py) 与 [`verify_salted_commitment.py`](advisory-2026-11-28/verify_salted_commitment.py)：零依赖独立验真脚本。
- **闭源与开源论文缺陷率等价：** 对不开源代码的临床论文出版商 `.xlsx` 附表进行核验，检出缺陷率与开源论文完全一致（`2.07%` 对比 `2.20%`，Fisher 精确检验 *P* = 1.000）。
- **药物—靶点亲和力（DTA）六年基准谱系溯源：** [doi:10.5281/zenodo.24594135](https://doi.org/10.5281/zenodo.24594135)（追踪 `12` 个仓库、累计 `2,489` 次引用）。
- **建设性修复实例：** 向临床风险计算器 `CKMAIcalc` 团队私下提交逐行性别编码反转与 `abs()` 吞符号报告后，对方在 6 小时内完成验证并上线代码热修复（[doi:10.5281/zenodo.24527280](https://doi.org/10.5281/zenodo.24527280)）。

---

## 零基础手把手使用指南（无需编程基础，3 分钟上手）

不管您是准备投稿的硕博生、临床医生、湿实验研究者，还是需要核查稿件的审稿人与期刊编辑，都不需要阅读源码或编写配置。只要电脑里有 **Python 3.10 或更高版本**，无需独立显卡、无需申请任何大模型 API Key，**扫描全程 100% 本地断网离线运行，您的未发表手稿、患者数据表与代码绝不会离开本地电脑半步。**

### 第一步：安装环境（仅首次需要，约 1 分钟）

1. 如果电脑尚未安装 Python，前往 [python.org](https://www.python.org/downloads/) 下载安装 Python 3.10+（**Windows 用户请在安装界面底部勾选 `Add python.exe to PATH`**；已安装 Anaconda / Miniconda 的用户可直接使用 Anaconda Prompt）。
2. 打开终端（Windows 按 `Win + R` 输入 `powershell` 回车；macOS 打开「终端 / Terminal」），复制粘贴下面这一行命令并回车（一次性装好主程序、NumPy 与 PDF 解析支持，无需安装 Git）：

```bash
pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip" pdfplumber pypdf
```

<details>
<summary>其他安装方式（Git 安装 / 本地源码可编辑安装）</summary>

```bash
# 方式 B：通过 Git 安装（切勿执行 `pip install sciaudit`，那是 PyPI 上的无关同名旧包）
pip install "git+https://github.com/adahime/SciAudit.git" pdfplumber pypdf

# 方式 C：克隆完整仓库到本地安装（包含内置的 advisory/ 顶刊公报与 tests/ 测试集）
git clone https://github.com/adahime/SciAudit.git
cd SciAudit
pip install -e ".[pdf]"
```
</details>

> **命令调用小贴士：** 安装完成后，直接输入 `sciaudit <路径>` 或 `python -m sciaudit <路径>` 效果完全相同。如果在 Windows 下遇到提示 `'sciaudit' 不是内部或外部命令`，无需折腾环境变量，直接把下文的 `sciaudit` 换成 `python -m sciaudit` 即可顺畅运行。

---

### 第二步：日常最常用的四种核查方式

SciAudit 会自动识别文件格式与所属学科，您不需要记忆复杂的学科参数，手头有什么材料就直接传什么路径。

> **免打字技巧（直接拖拽文件）：** 在终端窗口里先敲入 `sciaudit `（注意末尾敲一个空格），然后用鼠标把电脑里的 **PDF 论文、Excel 表格、`.zip` 压缩包或整个文件夹直接拖进终端窗口**，文件路径会自动填好，按回车即可出结果！

#### 场景 1：单审一篇论文文档（`.pdf` / `.docx` / `.xml` / `.html`）
适合手头只有论文稿件、没有代码的情况。自动提取并独立复算正文里的 `t`、`F`、`χ²`、`Z`、`r`、`Q` 六类检验统计量与 P 值是否自洽（`DOC-STAT-006`），同时检查置信区间上下界写反、有界指标越界（如 AUROC > 1）、样本分子/分母与括号百分比算错等问题：
```bash
sciaudit "D:\论文自查\manuscript.pdf"
```

#### 场景 2：单审源数据表格（`.xlsx` / `.csv` / `.tsv`）
即使论文不开源代码，只要期刊附带了 Source Data 表格即可直接核查（无需电脑安装 Excel 或 `pandas`），自动排查 `.xlsx` 底层公式与显示缓存数值矛盾、公式拖拽错列或汇总区间漏行（`CORE-STAT-006`）、概率/P 值越界、零宽度假置信区间、未清除的公式报错符（`#REF!` / `#DIV/0!`）以及多工作表同模型数据前后矛盾：
```bash
sciaudit "D:\论文自查\Source_Data_Fig2.xlsx"
```

#### 场景 3：直接审未解压的补充材料压缩包（`.zip`）
从期刊官网、Zenodo 或 GitHub 下载的补充材料包**无需手动解压**，直接传入 `.zip` 文件即可自动扫描压缩包内的代码、表格与论文文档，并在结果中清晰标出压缩包内的具体文件位置：
```bash
sciaudit "D:\Downloads\supplementary_code_and_data.zip"
```

#### 场景 4：全套稿件联合对账（论文 + 代码 + 源数据放进同一文件夹）
推荐在投稿前终审或深度同行评审时使用。新建一个文件夹，把论文（PDF/Word/XML）、分析代码（Python/R/MATLAB/Stata/Jupyter）以及带表号的源数据表（如 `Source_Data_Table2.xlsx`）放在一起扫描：
```bash
sciaudit "D:\审稿复核\Submission_2026_08"
```
当这三类材料同处一个目录时，SciAudit 除分别核查外，还会自动开启**跨材料交叉对账**：
- 若论文 Methods 明确声明按患者切分或折内插补，而代码实际使用了随机切分或切分前全量插补，自动触发 `CONTRACT-VIOLATION`；
- 若论文正表 `Table 2` 报告的指标点估计或 95% 置信区间与源数据表 `Table 2` 对不上，自动触发 `TRI-MODAL-002`。

---

### 第三步：真实输出示例与报告逐行解读

扫描通常在 0.5–3 秒内完成。下面展示两种典型屏幕输出，帮您一眼看懂每一行代表什么：

#### 示例 A：未检出异常（干净通过）
```text
SciAudit v1.1.0 | Target: D:\论文自查\clean_study
Active profiles : clinical
Files scanned   : 6 (skipped: 0, ignored dirs: 0, runtime: 184.2 ms)
Alerts          : 0 total (CRITICAL=0, HIGH=0, MEDIUM=0, LOW=0)
Priority triage : P0=0, P1=0, P2=0 (high-confidence P0+P1=0)
```
看到 `Alerts : 0 total` 即表示在当前扫描范围内未发现机械性数据泄露或统计越界。

#### 示例 B：检出具体问题（含代码数据泄露 + 论文正文 P 值复算矛盾）
```text
SciAudit v1.1.0 | Target: D:\审稿复核\Submission_2026_08
Active profiles : clinical, doc_axioms
Files scanned   : 4 (skipped: 0, ignored dirs: 0, runtime: 412.6 ms)
Alerts          : 2 total (CRITICAL=2, HIGH=0, MEDIUM=0, LOW=0)
Priority triage : P0=2, P1=0, P2=0 (high-confidence P0+P1=2)

  [CRITICAL/P0] CORE-TAINT-001 (core): Pre-split preprocessing/resampling leakage before split boundary
      at D:\审稿复核\Submission_2026_08\train_model.py (line 27)
      `StandardScaler` was fitted/applied to `X_all` at line 24 BEFORE `train_test_split()` at line 27, leaking held-out statistics into training.

  [CRITICAL/P0] DOC-STAT-006 (doc_axioms): Reported test statistic and p-value are mathematically inconsistent
      at D:\审稿复核\Submission_2026_08\manuscript.pdf (page 7, line 14)
      Reported `t(73) = -0.84, P = 0.0403` contradicts exact two-sided recalculation `P = 0.4037` (rounding-tolerant bounds: [0.4009, 0.4064]), flipping statistical significance at α = 0.05.
```

#### 怎么根据报警等级处理？

| 屏幕标记 | 含义（直白解读） | 建议您的下一步动作 |
|---|---|---|
| **`[CRITICAL/P0]`** | **确定性硬伤**。数学公式算不拢（如 P 值差了一个数量级、置信区间反置）、切分前对全量数据做了预处理泄露、或同表号正表与源数据不一致。 | 直接看下一行 `at ... (line X / page X)` 指出的文件名与行号/页码，打开原文件核对，绝大多数情况下需要修正代码重跑或核改文内数字。 |
| **`[HIGH/P1]`** | **高风险方法学疑点**。静态分析发现强烈疑似漏洞（例如纵向临床/多试次数据未见受试者级分组隔离、疑似用测试集挑选模型权重）。 | 翻到提示的具体代码行，结合论文 Methods 原文人工确认是否存在真实跨集混分或调参泄露。 |
| **`[MEDIUM/P2]`** | **一般提示项**。探索性规则命中，可能受特殊实验设计影响。 | 赶时间初筛时可忽略；投稿前精细打磨代码时可顺带看一眼。 |

---

### 第四步：平时最实用的三个可选参数（与扫描模式选择）

绝大多数日常场景直接运行 `sciaudit <路径>` 即可；如需进一步控制输出，只需记住以下三个常用后缀：

```bash
# 1. 快筛模式：只看铁证如山的 P0 硬伤，自动过滤全部 P1/P2 探索性提示（最适合审稿初筛）
sciaudit "D:\审稿复核\Submission_2026_08" --mode fast-gate

# 2. 保存详细报告：把每条报警的完整证据链保存为 JSON 文件留档
sciaudit "D:\审稿复核\Submission_2026_08" --out audit_report.json

# 3. 跳转看源码：导出 SARIF 报告，拖进安装了 SARIF Viewer 插件的 VS Code 即可点击报错直接跳到对应代码行
sciaudit "D:\审稿复核\Submission_2026_08" --sarif audit_report.sarif
```

| 扫描模式 | 适用人群与场景 | 实际行为说明 |
|---|---|---|
| `--mode standard` *(默认)* | **论文作者投前自查、审稿人细审** | 启用对应学科全部检测规则（100% 召回），列出 `P0` 硬伤与 `P1`/`P2` 待核实疑点，方便逐行对照 Methods 排查。 |
| `--mode fast-gate` *(别名 `strict-ci`)* | **期刊编辑初筛、大批量筛查、代码门禁** | 仅输出确定性 `P0` 硬伤，屏蔽探索性提示（在 1,200 个真实未见 Q1 仓库上约 94.8% 无打扰直接通过）。 |
| `--mode full` | **深度代码取证与历史遗留仓库摸底** | 在 `standard` 基础上保留未调用的辅助函数及内嵌第三方子目录中的告警，不做调用链剪枝。 |

---

### 第五步：新手常见问题排障（FAQ）

- **问：把未发表的在审论文或医院临床数据表喂给它安全吗？会不会后台上传？**
  **答：完全安全。** SciAudit 只是本地静态分析脚本，不含任何联网遥测或大模型接口调用。您可以直接断开电脑 Wi-Fi / 网线运行，速度与结果分毫不差。
- **问：提示 `No supported files were scanned`（扫描文件数为 0）是怎么回事？**
  **答：** 最常见有两种原因：① 表格是二十年前的旧版 Excel 97–2003 `.xls` 格式，用 Excel 或 WPS 打开「另存为」现代 `.xlsx` 格式即可；② PDF 是纯图片影印件（鼠标无法选中文字），需先做文字识别（OCR），或直接扫描原 Word `.docx` / `.xml` 稿件。
- **问：手头暂时没有现成论文或代码包，怎么马上试一下装没装好？**
  **答：** 如果克隆了本仓库源码，可运行 `python -m unittest discover -s tests` 跑一遍内置的 169 项自检测试；或者复制下面两行拉取公开顶刊案例（*Science* 2020, `CNS-01`）现场体验秒级检出效果：
  ```bash
  git clone --depth 1 https://github.com/emergent-epidemics/covid19_npi_china.git ../cns01_demo
  python -m sciaudit scan ../cns01_demo --mode fast-gate
  ```

---

## 七大学科模块说明 (`--profiles`)

默认情况下，`--profiles auto` 会在约 0.05 秒内扫描仓库的导入包、特征文件后缀（如 `.h5ad`、`.cif`、`.nc`、`.fits`、`.dcm` 等）与表头字段，自动激活匹配的学科模块；若不属于特定细分学科，则自动启用通用机器学习核心规则（`general_ml`）兜底，平时无需死记模块名。

想先看一眼自动识别出了哪个学科？
```bash
python -m sciaudit profile ../paper-repo
```

想手动锁定单一学科，或针对交叉学科论文（例如多组学联合临床预后）叠加多个模块，用逗号连接即可：
```bash
# 指定单个学科模块
python -m sciaudit scan ../paper-repo --profiles clinical

# 交叉学科研究：同时启用多个模块
python -m sciaudit scan ../paper-repo --profiles omics_bio,clinical

# 传入自定义的学科配置 YAML
python -m sciaudit scan ../paper-repo --profiles ./my_custom_profile.yaml
```

### 七大模块检查重点速查

> **通用支持说明：** 所有模块均直接审计 `.xlsx`、`.csv`、`.tsv` 表格；下表标注 **Python** 的模块均原生解析 `.py` 与 `.ipynb`（Jupyter Notebook），标注 **R** 的模块均原生解析 `.R` 与 `.Rmd`。*(若单独扫描不含代码文件的纯表格或纯 `.jsonl` 目录，且希望启用 `general_ml` 之外的特定学科物理边界或数据集去重规则，建议显式加上 `--profiles <模块名>`。)*

| 模块 ID | 面向领域 | 核心帮你盯住哪些典型坑 | 直接审计的代码与特例文件 | 调用示例 |
|---|---|---|---|---|
| `clinical` | 临床 AI、生存分析、医学风险评分与生物统计 | 临床评分（`SOFA`、`MELD`、`CHA2DS2-VASc` 等）先二值化再算 AUC/校准；决策曲线 DCA 变成常数直线或数值越界；拿 `0/1` 硬分类结果算 Brier 校准；KM/Cox 生存分析混入基线后暴露造成永生时间偏倚；风险公式 `abs(coef)` 吞正负号、编码反转，以及漏掉 `patient_id` 患者级切分隔离。 | Python、R | `python -m sciaudit scan ../repo --profiles clinical` |
| `materials_chem` | 材料科学、化学信息学、QSAR/ADMET、催化与晶体 | 随机切分把同一分子、Murcko 骨架、多晶型或化学式（`SMILES`、`InChI`、`mp_id`）同时分进训练与测试集；切分前做全局归一化或描述符筛选；拿测试集调参或早停；带隙、密度、晶胞体积为负或转化效率超 100% 等违背物理常识的数值（自动放行形成能、`logP` 等合法负值）。 | Python | `python -m sciaudit scan ../repo --profiles materials_chem` |
| `omics_bio` | 单细胞测序、多组学、GWAS/EWAS、蛋白组与生物序列 | 同一供体或患者（`donor_id`、TCGA 编号）的细胞或样本跨集泄露；切分前做批次校正（带结局变量的 `ComBat`、`Harmony`、`Seurat` 整合）；在全队列上跑差异表达 DEG 或火山图提前筛特征；训练与测试集之间存在未按同源聚类的重复或近源序列。 | Python、R，外加配对 `.fasta`/`.fa`/`.faa`/`.fna` 序列文件 | `python -m sciaudit scan ../repo --profiles omics_bio` |
| `geo_env_ts` | 气候、遥感、水文、生态与时间序列预测 | 忽略观测站点、流域或空间网格（`station_id`、`basin_id`）直接随机划分；时序穿越泄露（切分前在全序列上跑 `VMD`/`EMD`/`STL` 分解、随机打乱重叠滑动窗口）；测试集早停调参；水文与遥感物理边界越界（`NSE > 1`、`KGE > 1`、`NDVI` 超出 `[-1, 1]`、负降水或负径流）。 | Python、R、MATLAB (`.m`) | `python -m sciaudit scan ../repo --profiles geo_env_ts` |
| `neuro_psych_econ` | 脑电/磁共振神经影像、心理学与计量经济学/因果推断 | 同一被试或面板个体（`subject_id`、`firm_id`）的多轮试次或面板期数跨集泄露；EEG/fMRI 预处理泄露；心理学报告统计量算术自洽核验（离散量表均值/标准差粒度核验与检验统计量 p 值精确重算）；计量面板与因果推断常见数据泄露模式。 | Python、R、Stata (`.do`)、MATLAB (`.m`) | `python -m sciaudit scan ../repo --profiles neuro_psych_econ` |
| `ai_cv_nlp` | 深度学习、计算机视觉、NLP/大模型、图神经网络与语音 | 切分前做 `SMOTE`/过采样、全集拟合分词器或 `TF-IDF` 词表、离线图像或音频增强后再划分；拿测试集挑最佳权重或将验证集直接指向测试集（`val = test`）；跨集混入重复图文或音频克隆样本；评价指标越界（`BLEU`、`ROUGE`、`mIoU`、`Top-K`）。 | Python，外加 `.jsonl`/`.ndjson` 数据集文件 | `python -m sciaudit scan ../repo --profiles ai_cv_nlp` |
| `physics_compmath` | 物理、天体物理、量子机器学习、分子动力学与 PDE/PINN | 同一条分子动力学轨迹的帧或同一天体源（`traj_id`、`gaia_id`）跨集泄露；PINN 与神经算子求解泄露；量子与 MCMC 约束违规（保真度超 1、负纠缠熵、`CHSH` 超出 Tsirelson 界 `2*sqrt(2)`）；基础物理定律违背（负开尔文温度、透射率或反照率越界、相对论速度 `abs(v/c) > 1`）。 | Python | `python -m sciaudit scan ../repo --profiles physics_compmath` |

---

## 常用进阶参数

```bash
# 直接向标准输出打印完整 JSON（适合脚本调用与批处理流水线）
python -m sciaudit scan ../paper-repo --mode fast-gate --json

# 用作 CI 门禁（命中任一 CRITICAL 告警即返回退出码 2）
python -m sciaudit scan ../paper-repo --mode fast-gate --fail-on CRITICAL

# 挂载自定义声明式 YAML 规则包（内置 *_builtin.yaml 仍自动生效）
python -m sciaudit scan ../paper-repo --rules sciaudit/rules/example_extensible_rules.yaml

# 对照轻量 Methods 契约 JSON 核验代码与论文正文声称是否一致
# 例如 contract.json 内容为: {"split_level": "patient", "group_column": "patient_id", "scaling_scope": "train_only"}
python -m sciaudit scan ../paper-repo --contract contract.json

# 默认跳过 tests/ 目录；如需包含测试目录或仅扫顶层文件可使用以下开关
python -m sciaudit scan ../paper-repo --include-tests
python -m sciaudit scan ../paper-repo --no-recursive
```

---

## 核心架构 (`v1.1.0`)

1. **模块化七大学科与文档静态内核 (`sciaudit/`)：**
   - 覆盖 `clinical`、`materials_chem`、`omics_bio`、`geo_env_ts`、`neuro_psych_econ`、`ai_cv_nlp`、`physics_compmath` 与 `doc_axioms`，共拆分为 71 个模块化 Python 文件（全库单文件均严格低于 1,600 行，核心零重依赖，原生支持直接扫描 `.zip` 压缩包）。
   - 内置 `O(1)` 内存占用的流式 `ET.iterparse()` XML 解析器与分级 `.xlsx` 熔断保护（Fast-Gate 仓库扫描上限 `8 MB`，标准/独立源数据核验上限 `18 MB`），无需安装 `openpyxl` 或 `pandas` 即可直接解析多工作表 Excel/CSV 及底层公式（`CORE-STAT-006`）。
2. **声明式 YAML 规则引擎与多语言结构化词法器 (`sciaudit/core/rule_dsl.py` + `sciaudit/core/script_ast.py`)：**
   - 为 R、MATLAB、Stata 提供区分矩阵转置、跨行括号/续行拼接与块注释剥离的结构化词法与函数级作用域数据流追踪（`tabular_bound`、`ast_call`、`source_sink`、`lang_pattern`、`lang_binding`）。
   - 自动加载内置规则包（`scientific_axioms_builtin.yaml`、`ml_leakage_builtin.yaml`），并支持通过 `--rules` 挂载外部规则。
3. **纯数学统计检验复算、方法契约证伪与三模态互证：**
   - **论文表面统计与六大检验复算 (`DOC-STAT-001`–`006`)：** 支持 `.pdf`、`.xml`/`.nxml`/`.jats`、`.docx`、`.html`，内置无需 `scipy` 的纯标准库精确分布计算（`t`、`F`、`χ²`、`Q`、`Z`、`r` 尾概率复算与舍入区间保护）。
   - **严格证伪导向的方法契约与锁表号三模态对账 (`sciaudit/core/contract.py` + `sciaudit/core/tri_modal.py`) 与 SARIF 2.1.0 (`--sarif`)：** 仅在代码/数据与论文方法声明发生确定性矛盾时触发 `CONTRACT-VIOLATION`，对明确共享表号的正文表格与源数据表执行点估计及置信区间对账（`TRI-MODAL-002`），并支持导出标准 SARIF 2.1.0 报告（`action.yml`）。
4. **跨文件符号表 v2 (`sciaudit/core/symbol_table.py`) 与 AST 缓存 (`sciaudit/core/ast_utils.py`)：**
   - 追踪跨文件导入、类继承、`returns_split_tuple` / `returns_presplit_scaled` 函数摘要、`PROVEN_VAL` 与 `PROVEN_TEST` 语义消歧、配置开关及未引用第三方子仓库剪枝，大型多百文件仓库扫描提速 `6.7×`。
5. **双阶段编辑部快筛 (`--mode fast-gate`，别名 `--mode strict-ci`)：**
   - 显式呈现精确率—召回率权衡：`--mode fast-gate` 在执行前短路非确定性通道，对未见 Q1 仓库实现 **94.8%** 自动绿灯放行（误报量下降 `-91.0%`，野生盲测召回率 **51.9%** = `27 / 52`，受控精确率 **47.4%**）；`--mode standard` 则保留 **100.0% 召回率**（未见 Q1 盲测 `52 / 52`，归档集 `243 / 243`，中位耗时 `2.67s`），供逐行对照 Methods 深入复核。

---

## 验证记分牌

| 验证套件 | 结果 |
|---|---|
| 单元测试套件 (`tests/`) | **169 / 169 PASS**（`0` 失败；含 `CORE-STAT-006` 公式核验、跨列/辅助函数污点追踪、`DOC-STAT-006`、`TRI-MODAL-002`、`.zip` 直扫、SARIF 与模块化门禁） |
| 六大学科合成回归基准 (`benchmarks/run_*_benchmark.py`) | **2,400 / 2,400 (`F1 = 1.0000`, 0 FP, 0 FN)** |
| 真实归档仓库回归基线 (`benchmarks/REGRESSION_BASELINE_v1.0.1.json`) | **257 / 257（100.0% 归档一致性，0 崩溃；53 个多语言仓库逐条差分 `336 vs 336 = 0 漂移`）** |
| 1,200 个真实未见 Q1 仓库消融 (`standard` 模式) | **0 崩溃**，**`52 / 52`（100.0% 野生召回）**，**`86.7%`** 自动放行，误报 **`-61.0%`**，中位耗时 **`2.67s`** |
| 1,200 个真实未见 Q1 仓库消融 (`fast-gate` / `strict-ci`) | **`94.8%`** 自动放行，误报 **`-91.0%`**，**`27 / 52`（51.9% 野生召回）**，**`47.4%`** 受控精确率 |

在本地复现全部 6 套 400 例学科合成回归基准：

```bash
python benchmarks/run_aicv_benchmark.py
python benchmarks/run_geo_benchmark.py
python benchmarks/run_matchem_benchmark.py
python benchmarks/run_npe_benchmark.py
python benchmarks/run_omics_benchmark.py
python benchmarks/run_phys_benchmark.py
```

---

## 早期前身项目

- **ClinAudit**（早期纯临床原型）：https://github.com/adahime/ClinAudit

---

## 致谢与开放协作呼吁

作为一名独立研究者，能够在短周期内构建、重构并验证这套跨七大学科的静态审计体系，离不开新一代智能体工程工具的加持。谨向打造 **Google Antigravity** 与 **Gemini 4 Neon** 的 Google DeepMind 团队致以诚挚谢意，它们极大地加速了本项目的软件开发、多模块重构、单元测试编写与文档整理。*(注：SciAudit 所有扫描全程仅基于 Python 标准库与 NumPy 离线运行，零大模型推理；全部方法学判断与逐行源码核验均由作者本人独立完成并承担全部责任。)*

诚挚欢迎元科学、统计审计与学术出版基础设施领域的研究者审视、批评、拓展并共同打磨这一框架——面向代码与源数据的轻量级通用投前核验标准已触手可及。

---

## 开源许可、商业尽调与出版商合作

- **宽松开源 (`Apache-2.0`)：** SciAudit 采用 **Apache License 2.0** 协议开源（见 [`LICENSE`](LICENSE)），高校课题组、企业工作站与学术出版流水线均可自由安装、评估、修改与集成，无任何传染性限制。
- **生科投资尽调、技术咨询与出版商对接：** 提供保密协议（NDA）下的生物医药投融资源数据尽调、机构与律所独立取证核查、出版商投稿系统集成，以及在审加盐案例的无条件免费 COPE 核验档案；详情请参阅 [`PUBLISHER_INTEGRATION.md`](PUBLISHER_INTEGRATION.md)。

## 负责任使用声明

静态分析告警——尤其是 `--mode standard` 下的探索性候选项——属于工程诊断信号，绝非对学术不端或作者主观意图的自动裁定。在公开发布任何结论或联系期刊前，请务必对照已发表论文的 Methods 原文与实际执行路径逐行人工复核，并对在审稿件严格遵守 COPE 保密规范。

**作者：** Xingyu Zhang · 独立研究者 · ORCID: [0009-0005-6181-7465](https://orcid.org/0009-0005-6181-7465)
