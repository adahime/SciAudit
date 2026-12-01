# Changelog / 版本更新历程

## v1.0.1 (2026-12-01)

Changes since v1.0.0-beta:

- Direct .zip archive support: pass supplementary .zip files directly to `sciaudit` or `sciaudit profile` without extracting first. Nested wrapper folders are unwrapped automatically, and password-protected or corrupted archives return a clean error message.
- Inline manuscript test recalculation (DOC-STAT-006): recalculates t, F, chi-square, Z, r, and Q test statistics against reported P-values in .pdf, .docx, .xml, and .html files using only the Python standard library (no scipy dependency).
- Cross-file checks for bundled submissions: when a manuscript, code scripts, and numbered Source Data tables (such as Source_Data_Table2.xlsx) are placed in the same folder, SciAudit checks code against explicit Methods claims (CONTRACT-VIOLATION) and checks manuscript table values and 95% CIs against Source Data (TRI-MODAL-002).
- Format compatibility fixes: supports UTF-16 .tsv/.csv files, percentage confidence interval tables, plural 95% CIs headers, and cleaner multi-column PDF parsing.
- SARIF 2.1.0 and CI integration: adds `--sarif <file>` output, `action.yml` for GitHub Code Scanning, `py.typed`, and cross-platform CI across Linux, macOS, and Windows (Python 3.10-3.13).
- Multi-language lexer and modular cleanup: adds comment- and string-aware parsing for R, MATLAB, and Stata (`sciaudit/core/script_ast.py`), keeps all 69 internal modules under 1,600 lines, and expands the step-by-step user guide in README.md and README_CN.md.

更新内容（对比 v1.0.0-beta）：

- 支持直接扫描未解压的 .zip 压缩包，自动剥离外层嵌套文件夹，遇到带密码或损坏的压缩包时直接给出清晰提示。
- 新增论文正文统计检验独立复算（DOC-STAT-006），无需安装 scipy 即可复算 .pdf、.docx、.xml、.html 中的 t、F、卡方、Z、r、Q 统计量与 P 值是否一致。
- 支持将论文、代码与带表号的源数据表放在同一文件夹自动交叉核对（CONTRACT-VIOLATION 与 TRI-MODAL-002）。
- 兼容 UTF-16 编码表格、百分号置信区间表、95% CIs 复数表头及多栏 PDF 解析。
- 新增 `--sarif` 报告输出、GitHub Action 配置与跨三系统自动化测试，重写了面向零基础用户的中英文上手说明。

## v1.0.0-beta (2026-11-28)

- Initial public open-source release (Apache-2.0): seven-discipline static analysis kernel (`clinical`, `materials_chem`, `omics_bio`, `geo_env_ts`, `neuro_psych_econ`, `ai_cv_nlp`, `physics_compmath`) and document statistical checks (DOC-STAT-001 to 005), released alongside the 34-case Nature / Science / Cell empirical advisory (`advisory-2026-11-28/`).
- 首个公开开源版本（Apache-2.0）：包含覆盖七大学科的代码与 .xlsx/.csv 源数据静态核验内核、文档统计检查模块，以及 34 例三大顶刊正刊实证公报与复现脚本（`advisory-2026-11-28/`）。
