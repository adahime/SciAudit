# Changelog / 版本更新历程

All notable user-facing improvements between releases are documented here in plain language.

---

## `v1.0.1` — 2026-12-01

### English Summary
- **Direct `.zip` archive support:** Now scans unextracted `.zip` supplementary bundles directly via both `sciaudit <bundle.zip>` and `sciaudit profile <bundle.zip>` — automatically unwrapping nested folders, reporting archive-relative file paths (`bundle.zip::path`), and gracefully catching corrupted or password-protected archives.
- **Full manuscript test-statistic recalculation (`DOC-STAT-006`):** Now independently recalculates inline `t`, `F`, `χ²`, `Z`, `r`, and `Q` test statistics against reported *P*-values across `.pdf`, `.docx`, `.xml`/`.nxml`/`.jats`, and `.html` manuscripts using pure Python standard-library math (zero `scipy` dependency), including APA leading-dot decimals (`-.84`) while avoiding false alarms on integer ion charge states (`Z = 2`).
- **Automatic manuscript + code + Source Data cross-checking:** Placing a manuscript, analysis scripts, and numbered Source Data sheets (such as `Source_Data_Table2.xlsx`) into one folder now automatically flags code that contradicts explicit Methods claims (`CONTRACT-VIOLATION`) and manuscript tables whose point estimates or 95% confidence intervals disagree with their matching Source Data table (`TRI-MODAL-002`).
- **Broader document & table format compatibility:** Added native decoding for UTF-16 `.tsv`/`.csv` exports, percentage-formatted confidence interval rows, plural `95% CIs` headers, PDF-only folder diagnostics, and multi-column PDF `p=` adhesion guards.
- **SARIF 2.1.0 & GitHub Code Scanning (`--sarif`):** Added `--sarif <file>` output (`AuditReport.to_sarif()`), a reusable GitHub Action (`action.yml`), PEP 561 `py.typed` typing marker, and a 12-job cross-OS CI matrix (`Linux`, `macOS`, `Windows` × `Python 3.10–3.13`).
- **Cleaner multi-language & modular engine:** Added a block-comment- and string-aware structural lexer for `R`, `MATLAB`, and `Stata` (`sciaudit/core/script_ast.py`, verified with `0` alert drift across 53 multi-language repositories), decomposed all internal modules strictly below 1,600 lines, and rewrote the step-by-step beginner guide in `README.md` and `README_CN.md`.

### 中文更新摘要
- **支持直接扫描 `.zip` 压缩包：** 现在无需手动解压，直接传入补充材料 `.zip` 即可执行 `sciaudit` 核查与 `sciaudit profile` 学科识别，自动剥离外层嵌套目录、精确标注包内路径，并对带密码或损坏的压缩包给出清晰提示。
- **完整支持论文正文六类统计检验复算（`DOC-STAT-006`）：** 无需安装 `scipy`，仅用 Python 标准库即可对 `.pdf`、`.docx`、`.xml`/`.nxml`/`.jats`、`.html` 正文报告的 `t`、`F`、`χ²`、`Z`、`r`、`Q` 统计量与 P 值做独立复算（兼容省略前导零的 `.04` 格式，自动避开质谱整数电荷态 `Z = 2`）。
- **支持论文 + 代码 + 源数据同目录自动对账：** 将论文、代码与带表号的源数据表（如 `Source_Data_Table2.xlsx`）放进同一文件夹扫描时，自动揪出代码违背论文 Methods 声明的泄露（`CONTRACT-VIOLATION`）以及正表与源数据表的数值/置信区间矛盾（`TRI-MODAL-002`）。
- **兼容更多真实出版表格与 PDF 版式：** 原生支持 UTF-16 编码的 `.tsv`/`.csv` 表格、带百分号的置信区间表、`95% CIs` 复数表头及多栏 PDF 跨列防粘连解析。
- **支持 SARIF 2.1.0 跳转报告与 GitHub Action：** 新增 `--sarif` 输出（支持在 VS Code 中点击报错直达代码行），配套提供 `action.yml` 与横跨 Windows / macOS / Linux（Python 3.10–3.13）的 12 路自动化测试流水线。
- **多语言词法升级与代码瘦身模块化 + 零基础上手教程：** 为 `R`、`MATLAB`、`Stata` 补齐块注释剥离与函数级作用域解析（53 个多语言真实仓库回归对比 `0` 漂移），全库 69 个模块单文件均控制在 1,600 行以内，并重写了面向非编程读者的中英文手把手使用指南。

---

## `v1.0.0-beta` — 2026-11-28

- **Initial public open-source release (`Apache-2.0`):** Seven-discipline static analysis kernel (`clinical`, `materials_chem`, `omics_bio`, `geo_env_ts`, `neuro_psych_econ`, `ai_cv_nlp`, `physics_compmath`) + native surface statistical axioms (`DOC-STAT-001`–`005`) for `.xlsx`/`.csv` Source Data, `Python`, `R`, `MATLAB`, `Stata`, `Jupyter`, and manuscript documents, released alongside the 34-case *Nature* / *Science* / *Cell* empirical advisory (`advisory-2026-11-28/`).
- **首个公开开源版本（`Apache-2.0`）：** 发布覆盖七大学科的代码与 `.xlsx`/`.csv` 源数据静态核验内核及文档表面统计公理模块（`DOC-STAT-001`–`005`），同步公开 34 例三大顶刊正刊实证公报与独立复现脚本（`advisory-2026-11-28/`）。
