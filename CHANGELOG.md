# Changelog / 版本更新历程

## [1.2.0] - 2027-01-01

### Added
- Native verification report compiler (`sciaudit.core.dual_track_compiler`, `dual_track_renderers`, `translation_vault`) generating 3-way round-trip-verified `.xlsx` ledgers, self-contained `.html` reports, and pure-stdlib `.pdf` dossiers in English and slot-locked Chinese (`sciaudit batch` / `sciaudit export-pack` / `sciaudit scan --export-dir`).
- Multi-file, multi-folder, and nested `.zip`/`.tar.gz` workspace staging (`audit_targets`, `nargs="+"` CLI targets) plus interactive drag-and-drop TUI console (`sciaudit shell`, `SciAudit_Console.bat`, `SciAudit_Console.command`) and `sciaudit precheck` gate decisions.
- Column-footprint closure invariant in `_split_stacked_blocks` (`sciaudit/io_utils.py`) to separate narrow stacked sub-tables from wider multi-column panels without keyword coupling.

## v1.1.0 (2026-12-02)

Changes since v1.0.1:

- Live Excel formula verification (CORE-STAT-006): streams OOXML cell formulas and expands shared-formula ranges in .xlsx files using only the Python standard library, catching stale or manually overwritten cached values, drifted or truncated peer ranges across rows and columns, and newly inserted revision rows omitted from summary totals.
- Column-level and helper-function taint tracking: tracks pre-split statistical reductions and feature transformations across DataFrame column assignments, concat-then-slice pipelines, and same-file splitting helpers, while ignoring unused scaled copies, variable reassignments, and boolean mask indexing to prevent false alarms.
- Manuscript XML and table parser hardening: isolates nested JATS XML tables inside body paragraphs, pairs adjacent point-estimate and bracketed confidence-interval columns, folds scientific-notation superscripts in XML and HTML, aligns multi-row rowspan and colspan headers, and suppresses false alarms on downward directional prose paired with negative intervals.
- Engine hardening and test suite expansion: aligns Excel exponentiation and unary minus precedence with native spreadsheet semantics, protects deterministic P0 formula alerts from domain keyword suppression, and expands the built-in test suite from 157 to 169 tests across 71 modules (all strictly under 1,600 lines).

更新内容（对比 v1.0.1）：

- 新增 Excel 底层公式与缓存值一致性核验（CORE-STAT-006），仅依赖 Python 标准库流式解析 .xlsx 内的公式节点并自动展开共享公式，直接揪出人工改数后未重算的陈旧缓存值、同行同列公式拖拽错位或区间截断，以及返修补录数据行漏进汇总公式的问题。
- 升级按列归约、表格拼接切片与同文件切分辅助函数的数据流追踪，覆盖按列均值插补、先合并训练测试集再切片训练及封装函数内的切分前特征泄露，同时自动忽略未使用的缩放副本、变量重赋值与布尔掩码索引以减少误报。
- 强化全文 XML 与复杂统计表格解析，支持隔离段落内嵌 JATS XML 表格、自动配对相邻两列分离的点估计与括号置信区间、折叠 XML 与 HTML 科学计数法上标、对齐跨行跨列多级表头，并消除正文负向下降表述配负值区间时的误报。
- 补齐算术细节与测试覆盖，对齐原生电子表格的乘方与负号运算优先级，为确定性公式告警增加学科通配词免抑制保护，内置自检测试由 157 项扩充至 169 项（共 71 个模块，单文件均低于 1,600 行）。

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
