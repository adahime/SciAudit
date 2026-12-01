# SciAudit (`v1.0.0-beta`)

[English](README.md) | **简体中文**

**面向科研机器学习代码与 `.xlsx`/`.csv` 源数据附表（Source Data）的确定性静态核验引擎——完全基于 Python 标准库与 NumPy 构建。**

> **零不可信代码执行 · 零大模型调用 · 零重型第三方依赖 · 纯 CPU 离线秒级运行（标准模式中位 ~2.7s / Fast-Gate 更快） · 开源协议 `Apache-2.0`**

> [!IMPORTANT]
> **安装提示与同名包消歧义：** 请**不要**直接执行 `pip install sciaudit`——PyPI 上的 `sciaudit` 属于一个更早发布的无关 Python 轻量级 ML 检查工具（`lbhoffnung/SciAudit`，`v0.1.0`，2026 年 3 月发布）。本仓库（`adahime/SciAudit`）为独立开发的多语言（`Python`、`R`、`MATLAB`、`Stata` 及 `.xlsx`/`.csv` 源数据附表）静态核验引擎，与前述 PyPI 包无任何隶属关系。请直接从 GitHub 安装本仓库（**无需安装 Git** 也可直接装）：
> ```bash
> # 免 Git 一行安装（推荐 Windows / Anaconda 用户）：
> pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip"
> # 或通过 Git 安装：
> pip install "git+https://github.com/adahime/SciAudit.git"
> ```

SciAudit 可在不运行用户脚本的前提下，直接静态检查 Python、R、R Markdown、Jupyter Notebook、MATLAB、Stata 以及多工作表 Excel/CSV 源数据文件，在同行评审开始前揪出可复现的机械性缺陷：划分前全局归一化/SMOTE 泄露、拿测试集早停或调参、漏掉患者/空间站点/分子骨架分组隔离、`order()` 误代 `rank()` 等指标替换错误，以及违背数学或物理定律的统计量与置信区间越界。

### 这款软件可以用来：
- 扫描科研论文代码仓库（`Python`、`R`、`MATLAB`、`Stata`、`Jupyter`、`R Markdown`）
- 核验出版商托管的 `.xlsx` / `.csv` 源数据附表（哪怕论文没开源代码也能查）
- 在投稿或审稿前 3 秒揪出训练—测试集泄露、统计公式乌龙与违背物理常识的越界数值
- 拯救审稿人与编辑部凌晨两点肉眼硬啃三千行分析脚本的发际线

### 这款软件不能用来：
- 检测论文 AI 率
- 帮您写论文
- 给二号审稿人祈福保佑直接 Accept、预测下期双色球号码，或者拿来扫描 `SciAudit` 自己的源码

---

## 实证研究亮点与配套技术公报 (`advisory-2026-11-28/`)

- **跨七大学科 Q1 大规模审计（`8,572` 篇论文）：** 跨 72 本期刊与顶会逐行人工复核确认 `216` 例可复现缺陷（`0 / 215` 篇在刊论文此前带有纠错通告；总加盐存证库见 [doi:10.5281/zenodo.24581040](https://doi.org/10.5281/zenodo.24581040)）。
- **三大顶刊正刊实证台账（*Nature*、*Science*、*Cell* 正刊 `34` 例）：** 直接内置于 [`advisory-2026-11-28/`](advisory-2026-11-28/) 并永久归档于 CERN Zenodo（[doi:10.5281/zenodo.24617211](https://doi.org/10.5281/zenodo.24617211)）：
  - [`01_CNS_34_Empirical_Register_CN.pdf`](advisory-2026-11-28/01_CNS_34_Empirical_Register_CN.pdf)（[EN](advisory-2026-11-28/01_CNS_34_Empirical_Register_EN.pdf) | [CSV](advisory-2026-11-28/01_CNS_34_Empirical_Register.csv)）——纯客观实证记录（OpenAlex 被引 `12,670` 次 / Crossref 被引 `10,394` 次；`0 / 34` 既有纠错通告），含 **3** 例完全公开的可复现基准（`CNS-01`–`CNS-03`）与 **31** 例 COPE 保密托管 256 位加盐 SHA-256 承诺（`CNS-04`–`CNS-34`）。
  - [`02_Position_Note_Automated_Verification_CN.pdf`](advisory-2026-11-28/02_Position_Note_Automated_Verification_CN.pdf)（[EN](advisory-2026-11-28/02_Position_Note_Automated_Verification_EN.pdf)）——两页技术倡议书：《给 AI 时代的科研套上马鞍：关于建立自动化代码与源数据投前核验机制的技术倡议》。
  - [`reproduce_3_exemplars.py`](advisory-2026-11-28/reproduce_3_exemplars.py) 与 [`verify_salted_commitment.py`](advisory-2026-11-28/verify_salted_commitment.py)——零依赖独立验真脚本。
- **闭源与开源论文缺陷率等价：** 对不开源代码的临床论文出版商 `.xlsx` 附表进行核验，检出缺陷率与开源论文完全一致（`2.07%` 对比 `2.20%`，Fisher 精确检验 *P* = 1.000）。
- **药物—靶点亲和力（DTA）六年基准谱系溯源：** [doi:10.5281/zenodo.24594135](https://doi.org/10.5281/zenodo.24594135)（追踪 `12` 个仓库、累计 `2,489` 次引用）。
- **建设性修复实例：** 向临床风险计算器 `CKMAIcalc` 团队私下提交逐行性别编码反转与 `abs()` 吞符号报告后，对方在 6 小时内完成验证并上线代码热修复（[doi:10.5281/zenodo.24527280](https://doi.org/10.5281/zenodo.24527280)）。

---

## 快速上手（30 秒跑起来）

仅需 **Python 3.10+** 与 **NumPy >= 1.24**。无需显卡、无需配置 API Key，扫描全程离线运行。

### 1. 安装
```bash
# 方式 1：免 Git 直接一行安装（最适合没装 Git 的 Windows / Anaconda 用户）
pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip"

# 方式 2：通过 Git 一行安装（请勿执行 `pip install sciaudit`，那是 PyPI 上的无关同名包）
pip install "git+https://github.com/adahime/SciAudit.git"

# 方式 3：克隆到本地可编辑安装（推荐，同时包含内置的 advisory/ 公报与 tests/ 单元测试）
git clone https://github.com/adahime/SciAudit.git
cd SciAudit
pip install -e .

# 可选：若系统未安装 `pdftotext` 且需要直接扫描 `.pdf` 论文/附录，可附加安装纯 Python PDF 解析后端
pip install -e ".[pdf]"
```
*(安装后直接输入 `sciaudit ...` 或 `python -m sciaudit ...` 均可；下方示例统一使用 `python -m sciaudit`，在 Windows、macOS 和 Linux 下都不挑 PATH 环境变量。)*

### 2. 扫描待审论文仓库、单个脚本、源数据附表或论文文档
将目标路径指向**待核验的论文代码目录（如 `../paper-repo`）、单个 `.py`/`.R`/`.Rmd`/`.ipynb` 脚本、`.xlsx`/`.csv`/`.tsv` 源数据附表，或 `.xml`/`.nxml`/`.docx`/`.html`/`.pdf` 论文正文与静态附录（内置 `DOC-STAT-001`–`005` 表面统计公理核查）**：

```bash
# 首次快速体检：快筛模式（仅输出高确定性 P0 红灯告警）
python -m sciaudit scan ../paper-repo --mode fast-gate

# 投稿前自查 / 审稿细核：标准全召回模式 + 导出完整结构化 JSON 报告
python -m sciaudit scan ../paper-repo --mode standard --out report.json

# 论文未开源代码？直接传入出版商托管的 Excel/CSV 附表，或 JATS XML / DOCX / PDF 论文文档即可核验
python -m sciaudit scan ../Source_Data_Fig2.xlsx
python -m sciaudit scan ../manuscript_or_supplement.xml --mode fast-gate
```

> **小贴士：** 请将扫描路径指向**待核验的论文仓库、分析脚本、数据表或论文文档**（例如 `../paper-repo`），无需指向当前 `SciAudit` 工具目录本身。

### 3. 手头暂时没有论文仓库？直接复制下面两条试手
```bash
# 方式 A：运行内置的 145 项单元测试，验证本地安装无误
python -m unittest discover -s tests

# 方式 B：拉取公开基准案例（Science 2020, CNS-01）到并列目录实战体验
git clone --depth 1 https://github.com/emergent-epidemics/covid19_npi_china.git ../cns01_demo
python -m sciaudit scan ../cns01_demo --mode fast-gate
python advisory-2026-11-28/reproduce_3_exemplars.py --case CNS-01 --repo ../cns01_demo
```

---

## 三种扫描模式怎么选

| 模式 | 适用场景 | 实际行为（直白版） |
|---|---|---|
| `--mode fast-gate` *(别名 `strict-ci`)* | 期刊投稿初筛、大批量体检、CI 门禁 | 仅输出高确定性 P0 红灯，过滤探索性提示（在 1,200 个未见 Q1 仓库上约 94.8% 直接绿灯放行）。 |
| `--mode standard` *(默认)* | 作者投稿前自查、同行评审逐项核对 | 启用当前学科全部规则（100% 召回），适合对照论文 Methods 正文逐行排查。 |
| `--mode full` | 深度代码取证与历史脚本摸底 | 在 `standard` 基础上保留跨文件未调用函数、废弃类及内嵌第三方子目录中的告警，不做可达性剪枝。 |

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
| `neuro_psych_econ` | 脑电/磁共振神经影像、心理学与计量经济学/因果推断 | 同一被试或面板个体（`subject_id`、`firm_id`）的多轮试次或面板期数跨集泄露；EEG/fMRI 预处理泄露；心理学报告统计量算术自洽核验（`GRIM`、`GRIMMER` 与 `statcheck` p 值重算）；计量面板与因果推断常见数据泄露模式。 | Python、R、Stata (`.do`)、MATLAB (`.m`) | `python -m sciaudit scan ../repo --profiles neuro_psych_econ` |
| `ai_cv_nlp` | 深度学习、计算机视觉、NLP/大模型、图神经网络与语音 | 切分前做 `SMOTE`/过采样、全集拟合分词器或 `TF-IDF` 词表、离线图像或音频增强后再划分；拿测试集挑最佳权重或将验证集直接指向测试集（`val = test`）；跨集混入重复图文或音频克隆样本；评价指标越界（`BLEU`、`ROUGE`、`mIoU`、`Top-K`）。 | Python，外加 `.jsonl`/`.ndjson` 数据集文件 | `python -m sciaudit scan ../repo --profiles ai_cv_nlp` |
| `physics_compmath` | 物理、天体物理、量子机器学习、分子动力学与 PDE/PINN | 同一条分子动力学轨迹的帧或同一天体源（`traj_id`、`gaia_id`）跨集泄露；PINN 与神经算子求解泄露；量子与 MCMC 约束违规（保真度超 1、负纠缠熵、`CHSH` 超出 Tsirelson 界 `2*sqrt(2)`）；基础物理定律违背（负开尔文温度、透射率或反照率越界、相对论速度 `|v/c| > 1`）。 | Python | `python -m sciaudit scan ../repo --profiles physics_compmath` |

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

## 核心架构 (`v1.0.0-beta`)

1. **模块化七大学科静态内核 (`sciaudit/`)：**
   - 覆盖 `clinical`、`materials_chem`、`omics_bio`、`geo_env_ts`、`neuro_psych_econ`、`ai_cv_nlp` 与 `physics_compmath`，共拆分为 37 个职责清晰的独立子模块（单个领域子模块均不超过 1,850 行）。
   - 内置 `O(1)` 内存占用的流式 `ET.iterparse()` XML 解析器与分级 `.xlsx` 熔断保护（Fast-Gate 仓库扫描上限 `8 MB`，标准/独立源数据核验上限 `18 MB`），无需安装 `openpyxl` 或 `pandas` 即可直接解析多工作表 Excel/CSV。
2. **声明式 YAML 规则引擎 (`sciaudit/core/rule_dsl.py` + `sciaudit/rules/`)：**
   - 支持 `tabular_bound`、`ast_call`、函数级作用域 `source_sink`、`lang_pattern` 以及流敏感文件内 `lang_binding` 数据流规则（覆盖 Python、R、MATLAB、Stata——含不依赖特定变量名的 R 语言 `order()` 传入 `cor()` 追踪、循环 `set.seed()` 择优扫描、`exp(se)`/`exp(rmse)` 直接指数回算及标准差减常数检测）。
   - 自动加载内置规则包（`scientific_axioms_builtin.yaml`、`ml_leakage_builtin.yaml`），并支持通过 `--rules` 挂载外部规则。
3. **跨文件符号表 v2 (`sciaudit/core/symbol_table.py`) 与 AST 缓存 (`sciaudit/core/ast_utils.py`)：**
   - 追踪跨文件导入、类继承、`returns_split_tuple` / `returns_presplit_scaled` 函数摘要、`PROVEN_VAL` 与 `PROVEN_TEST` 语义消歧、配置开关及未引用第三方子仓库剪枝，大型多百文件仓库扫描提速 `6.7×`。
4. **双阶段编辑部快筛 (`--mode fast-gate`，别名 `--mode strict-ci`)：**
   - 显式呈现精确率—召回率权衡：`--mode fast-gate` 在执行前短路非确定性通道，对未见 Q1 仓库实现 **94.8%** 自动绿灯放行（误报量下降 `-91.0%`，野生盲测召回率 **51.9%** = `27 / 52`，受控精确率 **47.4%**）；`--mode standard` 则保留 **100.0% 召回率**（未见 Q1 盲测 `52 / 52`，归档集 `243 / 243`，中位耗时 `2.67s`），供逐行对照 Methods 深入复核。

---

## 验证记分牌

| 验证套件 | 结果 |
|---|---|
| 单元测试套件 (`tests/`) | **140 / 140 PASS**（`0` 失败；含无变量名硬编码 R 绑定、负对照及自扫守卫） |
| 六大学科合成回归基准 (`benchmarks/run_*_benchmark.py`) | **2,400 / 2,400 (`F1 = 1.0000`, 0 FP, 0 FN)** |
| 七大学科 + CNS 真实案例召回下限 (`standard`) | **209 / 209 + 34 / 34 = 243 / 243（100.0% 召回，0 崩溃）** |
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

## 开源许可与出版商对接

- **宽松开源 (`Apache-2.0`)：** SciAudit 采用 **Apache License 2.0** 协议开源（见 [`LICENSE`](LICENSE)），高校课题组、企业工作站与学术出版流水线均可自由安装、评估、修改与集成，无任何传染性限制。
- **出版商试点与 COPE 保密披露：** 如需投稿系统流水线集成、学科规则定制校准，或通过标准 COPE 渠道无条件免费获取在审加盐案例的逐行核验档案，请参阅 [`PUBLISHER_INTEGRATION.md`](PUBLISHER_INTEGRATION.md)。

## 负责任使用声明

静态分析告警——尤其是 `--mode standard` 下的探索性候选项——属于工程诊断信号，绝非对学术不端或作者主观意图的自动裁定。在公开发布任何结论或联系期刊前，请务必对照已发表论文的 Methods 原文与实际执行路径逐行人工复核，并对在审稿件严格遵守 COPE 保密规范。

**作者：** Xingyu Zhang · 独立研究者 · ORCID: [0009-0005-6181-7465](https://orcid.org/0009-0005-6181-7465)
