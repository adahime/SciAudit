# SciAudit

[![CI](https://github.com/adahime/SciAudit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adahime/SciAudit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24752563.svg)](https://doi.org/10.5281/zenodo.24752563)

[English](README.md) | **简体中文** | [在线核验](https://adahime.github.io/audit.html) | [公开实证台账](https://adahime.github.io/) | [出版商与机构对接](PUBLISHER_INTEGRATION.md) | [更新日志](CHANGELOG.md)

[![在线一键核验](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E4%B8%80%E9%94%AE%E6%A0%B8%E9%AA%8C-%E6%B5%8F%E8%A7%88%E5%99%A8%E7%BA%AF%E6%9C%AC%E5%9C%B0%E6%8B%96%E6%8B%BD%E8%BF%90%E8%A1%8C-059669?style=for-the-badge)](https://adahime.github.io/audit.html)

SciAudit 是面向科研代码、补充材料数据表（`.xlsx`、`.csv`）与论文稿件（`.pdf`、`.docx`、JATS `.xml`）的静态核验工具。工具基于 Python 3.10+ 标准库与 NumPy 构建，可在投稿自查与同行评审阶段静态排查分析脚本、电子表格底层公式及正文统计表中的机械性错误。所有检测均在本地离线执行，支持完全断网环境运行，全程零数据外传、不执行外部不可信代码、不调用任何大模型。本项目基于 Apache-2.0 协议宽松开源，支持通过声明式 [YAML 规则包](sciaudit/rules/example_extensible_rules.yaml) 自由定制或增删规则模块，并在保留原署名与版权声明的前提下进行任意二次开发与集成。

## 快速开始

**免安装在线试用：** 打开 **[adahime.github.io/audit.html](https://adahime.github.io/audit.html)** 直接拖入论文稿件、`.xlsx` 源数据、代码或 `.zip` 压缩包即可一键检测并导出双语报告（通过浏览器 WebAssembly 本地沙盒执行，文件始终保留在您的设备本地，不发送至任何外部服务器）。

或在本地通过 GitHub 安装命令行版（如需解析 PDF 稿件，一并安装 `pdfplumber` 与 `pypdf`）：

```bash
pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip" pdfplumber pypdf
```

> 注：请通过上方 GitHub 地址安装；PyPI 上的 `sciaudit` 为无关的第三方旧项目，且本仓库与外部 AI 自动打标榜单（如 `scienceaudit.ai`）无任何关联。作者坚决反对批量散布未经核实的 AI 告警噪声，这本质上是对学术界与编辑部核查带宽的 DDoS 攻击。

传入单篇稿件、Source Data 表格、未解压的 `.zip` 补充材料包或整套投稿目录即可运行：

```console
$ sciaudit ./submission_bundle
SciAudit v1.2.0 | Target: ./submission_bundle
Active profiles : clinical, doc_axioms
Files scanned   : 5 (skipped: 0, ignored dirs: 0, runtime: 348.4 ms)
Alerts          : 3 total (CRITICAL=3, HIGH=0, MEDIUM=0, LOW=0)
Priority triage : P0=3, P1=0, P2=0 (high-confidence P0+P1=3)

  [CRITICAL/P0] CORE-STAT-006 (core): Spreadsheet cached value contradicts live cell formula (stale/unrecalculated cache)
      at ./submission_bundle/Source_Data_Fig2.xlsx (Sheet1!G14)
      Cached display value `1.000` disagrees with underlying formula `=AVERAGE(G4:G13)` recalculation (`1.284`).

  [CRITICAL/P0] CORE-TAINT-001 (core): Pre-split preprocessing/resampling leakage before split boundary
      at ./submission_bundle/train_model.py (line 27)
      `StandardScaler` was fitted/applied to `X_all` at line 24 BEFORE `train_test_split()` at line 27, leaking held-out statistics into training.

  [CRITICAL/P0] DOC-STAT-006 (doc_axioms): Reported test statistic and p-value are mathematically inconsistent
      at ./submission_bundle/manuscript.pdf (page 7, line 14)
      Reported `t(73) = -0.84, P = 0.0403` contradicts exact two-sided recalculation `P = 0.4037` (rounding-tolerant bounds: [0.4009, 0.4064]), flipping statistical significance at α = 0.05.
```

<p align="center">
  <img src="docs/assets/sample_report_zh.png" alt="SciAudit PDF 报告示例" width="100%">
  <br>
  <sub><em><code>sciaudit batch</code> 在本地导出的 PDF 报告示例（基于合成演示包）。</em></sub>
</p>

## 核查范围

* **源数据电子表格（`.xlsx`、`.csv`、`.tsv`）** — 无需安装 Excel 或 `pandas`，直接流式解析 OOXML 单元格底层公式与显示缓存值，识别数值修改后未重算的缓存矛盾、同行同列公式拖拽错位或区间截断、汇总漏算末尾补录行、残留公式报错符（`#REF!`、`#DIV/0!`）以及越界概率与置信区间。

* **论文稿件与统计表（`.pdf`、`.docx`、JATS `.xml`、`.html`）** — 独立复算正文中的 `t`、`F`、`χ²`、`Z`、`r`、`Q` 检验统计量与报告 *P* 值是否一致，检查置信区间上下界反置、有界指标越界及 `k/N (%)` 比例算术。

* **科研分析脚本（`Python`、`R`、`MATLAB`、`Stata`、`Jupyter`、`R Markdown`）** — 静态追踪训练/测试集切分前的全局归一化、特征预筛或过采样泄露，测试集调参或早停，以及纵向/分组数据缺失受试者或实体级隔离键。

* **跨文件对账、嵌套压缩包直扫与原生报告导出** — 原生支持直接扫描未解压的 `.zip`/`.tar.gz` 补充材料包，并一键编译三向校核的中英双语 `.xlsx` 台账、`.html` 报告与纯标准库 `.pdf` 卷宗。当稿件、代码与编号源数据表（如 `Source_Data_Table2.xlsx`）位于同一目录时，自动比对代码实现与 Methods 声明（`CONTRACT-VIOLATION`）以及正文表格与源数据表数值（`TRI-MODAL-002`）。

### 学科规则集

默认模式（`--profiles auto`）会根据导入库、特征文件后缀与表头字段自动识别所属学科并启用对应规则集，也支持在命令行通过 `--profiles` 手动指定单个或多个学科（如 `--profiles omics_bio,clinical`）：

| 规则集 | 适用领域 | 典型检查项 | 
| ----- | ----- | ----- | 
| `clinical` | 临床建模、生存分析、生物统计 | 受试者级切分隔离（`patient_id`）、计算 AUC 前将风险评分二值化、永生时间偏倚、`abs(coef)` 抹除系数符号 | 
| `omics_bio` | 单细胞与批量组学、GWAS、生物序列 | 供体/TCGA 样本隔离、切分前 `ComBat`/`Harmony`/`Seurat` 批次整合、全队列差异表达预筛、`.fasta` 同源序列跨集泄露 | 
| `materials_chem` | 化学信息学、QSAR、催化与晶体材料 | 分子/Murcko 骨架/多晶型切分隔离（`SMILES`、`InChI`、`mp_id`）、带隙/密度/晶胞体积等物理边界 | 
| `geo_env_ts` | 地学、水文、遥感与时间序列 | 站点/流域空间隔离（`station_id`、`basin_id`）、切分前 `VMD`/`EMD`/`STL` 前瞻性泄露、`NSE`/`KGE`/`NDVI` 边界 | 
| `neuro_psych_econ` | 神经影像、心理学、计量经济学 | 被试/面板个体隔离（`subject_id`、`firm_id`）、离散量表均值与标准差粒度核验、检验统计量复算 | 
| `ai_cv_nlp` | 计算机视觉、自然语言处理、语音与图学习 | 切分前 `SMOTE`、全集拟合分词器/`TF-IDF` 词表、切分前离线数据增强、`.jsonl` 跨集重复样本 | 
| `physics_compmath` | 物理、分子动力学、量子机器学习、PINN | 轨迹/天体源隔离（`traj_id`、`gaia_id`）、量子保真度与 `CHSH` 界、热力学与相对论物理边界 | 

## 命令行与 CI 集成

```bash
# 启动交互式拖拽控制台（或直接双击 SciAudit_Console.bat / .command）
sciaudit shell

# 一键批量导出中英双语 .xlsx 台账、.html 报告、.pdf 卷宗与 SARIF
sciaudit batch ./submission_bundle --out-dir ./reports --lang both

# 投稿前初筛检查（输出 PASS / HOLD_FOR_REVIEW / BLOCK_P0_DETERMINISTIC）
sciaudit precheck ./submission_bundle

# 快速初筛 / CI 模式：仅输出 P0 级高优先级告警
sciaudit ./submission_bundle --mode fast-gate

# 显式指定单个或多个学科规则集
sciaudit ./submission_bundle --profiles omics_bio,clinical

# 导出结构化 JSON 或 SARIF 2.1.0（供 VS Code SARIF Viewer / GitHub Code Scanning 跳转定位）
sciaudit ./submission_bundle --out report.json
sciaudit ./submission_bundle --sarif report.sarif

# CI 门禁：命中指定严重度时返回退出码 2
sciaudit ./submission_bundle --mode fast-gate --fail-on CRITICAL

# 对照自定义 Methods 契约文件或外部 YAML 规则包核验
sciaudit ./submission_bundle --contract contract.json
sciaudit ./submission_bundle --rules custom_rules.yaml
```

### GitHub Actions

```yaml
- name: Run SciAudit
  uses: adahime/SciAudit@main
  with:
    path: "."
    mode: "fast-gate"
    fail-on: "CRITICAL"
    sarif-output: "sciaudit.sarif"
```

## 版本边界与商业对接

本仓库提供面向投稿前自查、日常审稿与 CI 流水线的开源核验引擎（`Apache-2.0`）。

针对发表后数据篡改审计的底层取证扩展模块（包括原始 OpenXML 元数据溯源与多维数值扰动探针）为防止对抗性规避而独立闭源维护。期刊投稿系统集成、历史库批量排查或标准 COPE 渠道保密核验档案申请，请参阅 [PUBLISHER_INTEGRATION.md](PUBLISHER_INTEGRATION.md)。

## 公开实证记录

* [**196 篇顶刊实证台账**](https://adahime.github.io/)（[Zenodo 10.5281/zenodo.24752563](https://doi.org/10.5281/zenodo.24752563)）— 人工逐项复核的正式出版版（VoR）缺陷记录，涵盖 *Nature*、*Science*、*Cell* 正刊 68 篇，以及 *NEJM*、*JAMA*、*The Lancet*、*The BMJ* 四大医学顶刊 3,500 篇均匀随机抽样中的 128 篇（`3.66%`）。

* [**跨七大学科 Q1 审计**](https://doi.org/10.5281/zenodo.24581040) **与 [CNS 34 例代码公报](advisory-2026-11-28/)** — 8,572 篇已发表研究中的 216 例可复现缺陷及配套独立验真脚本。

* [**临床工具修复记录**](https://doi.org/10.5281/zenodo.24527280) — 向临床风险计算器 `CKMAIcalc` 私下披露性别编码反转与 `abs()` 符号抹除缺陷，原作者团队于 6 小时内确认并完成热修复。

## 开发透明度说明

本项目的软件工程实现、多模块重构与单元测试编写过程中使用了智能体编程工具（Google Antigravity / Gemini 4 Neon）辅助提速。在运行阶段，SciAudit 严格基于 Python 标准库与 NumPy 本地离线执行，不含任何大模型或 AI 推理调用；所有规则定义与核验逻辑均由作者独立设计与审定。

## 开源协议与免责声明

本项目基于 [Apache License 2.0](LICENSE) 开源，按<strong>现状（"AS IS"）</strong>提供，不附带任何形式的明示或默示担保或责任承担。静态分析告警（尤其是 `standard` 模式下的启发式 `P1`/`P2` 提示）仅作为工程排查提示，可能存在假阳性。

**任何第三方使用者运行本软件所得出的全部结果、解读、结论及后续行为，均由使用者自行承担责任，与本人及维护者毫无关联。** 同时，严禁在未经独立人工逐项对照论文 Methods 原文与源文件核实的情况下，直接将本软件生成的原始审计记录或告警标记公开发布。

维护者：Xingyu Zhang（[ORCID 0009-0005-6181-7465](https://orcid.org/0009-0005-6181-7465)）。