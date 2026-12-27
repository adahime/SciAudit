# SciAudit (`v1.1.0`)

[![SciAudit CI](https://github.com/adahime/SciAudit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adahime/SciAudit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/Dependencies-stdlib_%2B_NumPy-0f766e.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24752563.svg)](https://doi.org/10.5281/zenodo.24752563)
[![Interactive Portal](https://img.shields.io/badge/Interactive_Register-196_Flagship_VoRs-047857.svg)](https://adahime.github.io/)

**English** | [简体中文](README_CN.md) | [Interactive 196-Article Portal](https://adahime.github.io/) | [Due Diligence & Consulting](PUBLISHER_INTEGRATION.md) | [Changelog](CHANGELOG.md)

**Deterministic static analyzer for scientific code, supplementary `.xlsx`/`.csv` Source Data (including live formulas), and full-text manuscripts (`.pdf`/`.docx`/`.xml`/`.html`), built strictly on the Python standard library and NumPy.**

> **Zero untrusted code execution · Zero LLM calls · Zero heavy dependencies · Offline CPU-only (~2.7s median standard / faster Fast-Gate) · Open Source (`Apache-2.0`)**

> [!IMPORTANT]
> **Install & Package Name Disambiguation:** Do **not** run `pip install sciaudit`, as the PyPI name `sciaudit` belongs to an earlier, unrelated Python ML linter (`lbhoffnung/SciAudit`, `v0.1.0`, published March 2026). This repository (`adahime/SciAudit`) is an independent static verification engine covering multi-language scientific code (`Python`, `R`, `MATLAB`, `Stata`, `Jupyter`, `R Markdown`), `.xlsx`/`.csv` Source Data (values and live formulas), full-text manuscripts (`.pdf`, `.docx`, `.xml`, `.html`), and `.zip` supplementary bundles, with no affiliation to that package. Install directly from GitHub (works even without `git` installed):
> ```bash
> # No Git required (append `pdfplumber pypdf` to also parse .pdf manuscripts):
> pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip"
> # Or via Git:
> pip install "git+https://github.com/adahime/SciAudit.git"
> ```

SciAudit inspects Python, R, R Markdown, Jupyter notebooks, MATLAB, Stata, multi-sheet Excel/CSV Source Data workbooks, full-text manuscripts (`.pdf`, `.docx`, JATS `.xml`, `.html`), and unextracted `.zip` bundles to catch verifiable mechanical defects before peer review begins: pre-split scaling or oversampling leakage, test-set early stopping or hyperparameter tuning, missing patient/spatial/scaffold grouping keys, stale or truncated `.xlsx` formulas, inconsistent inline test statistics and *P*-values, and contradicted manuscript-to-code or table-to-Source-Data claims.

### What SciAudit IS for:
- Scanning scientific paper code repositories (`Python`, `R`, `MATLAB`, `Stata`, `Jupyter`, `R Markdown`)
- Auditing full-text manuscripts (`.pdf`, `.docx`, `.xml`, `.html`) for inconsistent test statistics, *P*-values, CIs, and percentages, even without code or spreadsheets
- Verifying supplementary `.xlsx` / `.csv` Source Data workbooks (including underlying `.xlsx` formulas and `.zip` archives) and cross-checking them against manuscript tables and Methods claims
- Catching train-test leakage, broken statistical formulas, and impossible physical bounds in ~3 seconds before submission, saving reviewers and editors from reading 3,000-line scripts by eyeball at 2 a.m.

### What SciAudit is NOT for:
- Detecting "AI-generated text" percentages
- Writing your manuscript for you
- Casting a spell on Reviewer #2, predicting lottery numbers, or auditing `SciAudit`'s own source tree



> **Open-Source Scope & Private Forensics / Due Diligence:** This open-source repository is built for pre-submission self-checks and routine peer review of code, spreadsheet formulas, and statistical tables. Deeper forensic modules for auditing altered source data (OpenXML edit provenance, instrument quantization checks, and cross-workbook decimal matching) are maintained in a separate private codebase to prevent adversarial evasion. For biotech investment due diligence, institutional or legal reviews, private pre-submission audits, or publisher integration, see [`PUBLISHER_INTEGRATION.md`](PUBLISHER_INTEGRATION.md) or email `takuru1048596@gmail.com`.

### What's New in v1.1.0 ([full changelog](CHANGELOG.md))
- Live `.xlsx` formula auditing (`CORE-STAT-006`): verifies underlying spreadsheet formulas against cached display values and flags truncated or drifted summary ranges without extra dependencies.
- Deeper DataFrame and helper taint tracking: catches pre-split leakage routed through column assignments, `concat`-then-slice pipelines, and splitting helpers while ignoring unused scaled copies and mask indexing.
- Manuscript XML and multi-row table hardening: adds nested JATS XML table isolation, split-column CI pairing, scientific-notation superscript folding, and `rowspan`/`colspan` header alignment, alongside full `v1.0.1` `.zip` scanning, `DOC-STAT-006` recalculation, and `--sarif` click-to-line support.

---

## Empirical Highlights & Public Registers

- **Flagship 7-Journal Unredacted Registers (`196` Manually Verified VoR Articles, Dec 2026):** Fully unredacted open registers and machine-readable Master Excel workbook permanently archived at CERN Zenodo ([doi:10.5281/zenodo.24752563](https://doi.org/10.5281/zenodo.24752563)) and searchable online at **[adahime.github.io](https://adahime.github.io/)** (`167` no published erratum, `29` unfixed in unrelated errata; `152` direct official open file/PMC/repository links; strictly verified against final publisher Versions-of-Record excluding NIHMS author manuscripts):
  - **CNS Flagships (`68` articles):** *Nature* (`45`), *Cell* (`14`), and *Science* (`9`), totaling `19,248` OpenAlex citations (`Tier 1: 8`, `Tier 2: 36`, `Tier 3: 24`; `58` no erratum + `10` unfixed) — including held-out test-set `lda.fit(X_test, y_test)` (*Science* 2023), `17,286` paired `T.TEST(..., 2, 1)` formulas labeled unpaired BH-FDR where `1,876` printed significant cells collapse to `1` upon exact recalculation (*Nature* 2022), overwritten ROC predictions (*Cell* 2023), and 100-seed `=TTEST` pseudo-replication (*Nature* 2025).
  - **Big-4 Medical Uniform Random Sample (`128 / 3,500` VoRs = `3.66%`; `208` distinct error items / `214` cells):** `875` uniformly sampled published articles per journal — *The BMJ* `63/875` (`7.20%`), *The Lancet* `30/875` (`3.43%`), *JAMA* `22/875` (`2.51%`), and *NEJM* `13/875` (`1.49%`) (`Tier 1: 9`, `Tier 2: 73`, `Tier 3: 46`; `109` no erratum + `19` unfixed).
- **Earlier Cross-Discipline Q1 Audit (`8,572` studies, 7 disciplines):** `216` line-verified reproducible defects across 72 journals and conferences (`0 / 215` active papers carried a prior correction; master salted archive at [doi:10.5281/zenodo.24581040](https://doi.org/10.5281/zenodo.24581040)).
- **Earlier CNS Code-Execution Advisory (`advisory-2026-11-28/`, `34` cases in *Nature*, *Science*, and *Cell*):** Included directly in [`advisory-2026-11-28/`](advisory-2026-11-28/) and archived at CERN Zenodo ([doi:10.5281/zenodo.24617211](https://doi.org/10.5281/zenodo.24617211)):
  - [`01_CNS_34_Empirical_Register_EN.pdf`](advisory-2026-11-28/01_CNS_34_Empirical_Register_EN.pdf) ([CN](advisory-2026-11-28/01_CNS_34_Empirical_Register_CN.pdf) | [CSV](advisory-2026-11-28/01_CNS_34_Empirical_Register.csv)) — Pure objective empirical record (`12,670` OpenAlex / `10,394` Crossref citations; `0 / 34` prior defect-addressing notices), with **3** fully open reproducible benchmarks (`CNS-01`–`CNS-03`) and **31** COPE-escrowed 256-bit salted SHA-256 commitments (`CNS-04`–`CNS-34`).
  - [`02_Position_Note_Automated_Verification_EN.pdf`](advisory-2026-11-28/02_Position_Note_Automated_Verification_EN.pdf) ([CN](advisory-2026-11-28/02_Position_Note_Automated_Verification_CN.pdf)) — Two-page technical position note: *Putting a Saddle on AI-Era Science: A Technical Case for Automated Pre-Publication Code and Source-Data Verification*.
  - [`reproduce_3_exemplars.py`](advisory-2026-11-28/reproduce_3_exemplars.py) & [`verify_salted_commitment.py`](advisory-2026-11-28/verify_salted_commitment.py) — Standalone zero-dependency verification scripts.
- **Closed-Code Parity:** Auditing publisher-hosted `.xlsx` Source Data on closed-code clinical papers showed an identical defect prevalence to open-code studies (`2.07%` vs. `2.20%`, Fisher exact *P* = 1.000).
- **6-Year DTA Benchmark Genealogy:** [doi:10.5281/zenodo.24594135](https://doi.org/10.5281/zenodo.24594135) (`12` repositories, `2,489` citations).
- **Constructive Impact:** Private line-level reporting of a sex-encoding and `abs()` sign-stripping defect in clinical risk calculator `CKMAIcalc` led to verification and an initial code hotfix within 6 hours ([doi:10.5281/zenodo.24527280](https://doi.org/10.5281/zenodo.24527280)).

---

## Step-by-Step User Guide (No Coding Background Needed)

Whether you are a graduate student checking a manuscript before submission, a clinician or wet-lab researcher reviewing supplementary tables, or a peer reviewer / journal editor screening an incoming submission, you do not need to write configuration files or read source code. You only need **Python 3.10+**. No GPU and no LLM API keys are required, and **every scan runs 100% offline on your local CPU — unpublished manuscripts, clinical spreadsheets, and private code never leave your machine.**

### Step 1: One-Time Installation (~1 Minute)

1. If Python is not installed yet, download Python 3.10+ from [python.org](https://www.python.org/downloads/) (**Windows tip:** check **`Add python.exe to PATH`** at the bottom of the installer; Anaconda / Miniconda users can open Anaconda Prompt directly).
2. Open **PowerShell** (Windows) or **Terminal** (macOS / Linux) and paste this single command to install SciAudit together with NumPy and PDF text/table support (no Git required):

```bash
pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip" pdfplumber pypdf
```

<details>
<summary>Alternative install methods (via Git or local editable clone)</summary>

```bash
# Option B: Direct install via Git (do NOT run `pip install sciaudit`, which is an unrelated PyPI package)
pip install "git+https://github.com/adahime/SciAudit.git" pdfplumber pypdf

# Option C: Clone locally for editable install (includes bundled advisory/ dossiers and tests/)
git clone https://github.com/adahime/SciAudit.git
cd SciAudit
pip install -e ".[pdf]"
```
</details>

> **Command tip:** Once installed, `sciaudit <path>` and `python -m sciaudit <path>` behave identically. If Windows reports that `'sciaudit' is not recognized`, simply use `python -m sciaudit <path>` — no `PATH` configuration needed.

---

### Step 2: The Four Everyday Ways to Run SciAudit

SciAudit automatically detects file formats and research disciplines, so you can pass whatever file, `.zip` archive, or folder you have on hand:

> **Zero-typing drag-and-drop trick:** Type `sciaudit ` (with a trailing space) in your terminal window, **drag any PDF, Excel workbook, `.zip` bundle, or folder from File Explorer / Finder straight into the terminal**, and press **Enter**.

#### 1. Check a Single Manuscript Document (`.pdf`, `.docx`, `.xml`, `.html`)
Ideal when you only have a manuscript PDF or Word file and no code. SciAudit extracts and independently recalculates inline `t`, `F`, `χ²`, `Z`, `r`, and `Q` test statistics against reported *P*-values (`DOC-STAT-006`), and checks for inverted confidence intervals, out-of-bounds bounded metrics (such as AUROC > 1), and mismatched `k/N (%)` counts:
```bash
sciaudit "D:\Papers\manuscript.pdf"
```

#### 2. Check a Source Data Spreadsheet (`.xlsx`, `.csv`, `.tsv`)
Works even on closed-code papers without Microsoft Excel or `pandas` installed. Inspects multi-sheet workbooks for stale or overwritten `.xlsx` formula caches, truncated or drifted summary ranges (`CORE-STAT-006`), out-of-range probabilities/*P*-values, zero-width confidence intervals, unresolved formula errors (`#REF!`, `#DIV/0!`), and contradictory metrics across sheets:
```bash
sciaudit "D:\Papers\Source_Data_Fig2.xlsx"
```

#### 3. Check an Unextracted Supplementary Archive Directly (`.zip`)
Downloaded a supplementary `.zip` archive from a journal website, Zenodo, or GitHub? No need to unzip it first — pass the `.zip` directly to scan all code, tables, and documents inside with archive-relative file locations:
```bash
sciaudit ~/Downloads/supplementary_code_and_data.zip
```

#### 4. Audit a Complete Submission Bundle Together (Manuscript + Code + Source Data in One Folder)
Recommended for pre-submission self-checks and thorough peer review. Place the manuscript (`.pdf`/`.docx`/`.xml`), analysis scripts (`Python`/`R`/`MATLAB`/`Stata`/`Jupyter`), and numbered Source Data workbooks (e.g. `Source_Data_Table2.xlsx`) into a single folder:
```bash
sciaudit "D:\Review\Submission_Bundle"
```
When all three coexist in one folder, SciAudit also performs **automatic cross-modality verification**:
- Emits `CONTRACT-VIOLATION` if the manuscript's Methods explicitly claim patient-level splitting or within-fold preprocessing while the code performs random splitting or pre-split global transformation;
- Emits `TRI-MODAL-002` if a numbered manuscript table (e.g. `Table 2`) contradicts the point estimate or 95% CI recorded in `Source_Data_Table2`.

---

### Step 3: Sample Output & How to Read Every Line

A typical scan finishes in 0.5–3 seconds. Here is what both a clean pass and a flagged report look like on screen:

#### Example A — Clean Pass (`0` Alerts)
```text
SciAudit v1.1.0 | Target: D:\Papers\clean_study
Active profiles : clinical
Files scanned   : 6 (skipped: 0, ignored dirs: 0, runtime: 184.2 ms)
Alerts          : 0 total (CRITICAL=0, HIGH=0, MEDIUM=0, LOW=0)
Priority triage : P0=0, P1=0, P2=0 (high-confidence P0+P1=0)
```
`Alerts : 0 total` means zero mechanical leakage or mathematical/domain-bound defects were detected across the scanned files.

#### Example B — Flagged Submission (Code Leakage + Manuscript *P*-Value Mismatch)
```text
SciAudit v1.1.0 | Target: D:\Review\Submission_Bundle
Active profiles : clinical, doc_axioms
Files scanned   : 4 (skipped: 0, ignored dirs: 0, runtime: 412.6 ms)
Alerts          : 2 total (CRITICAL=2, HIGH=0, MEDIUM=0, LOW=0)
Priority triage : P0=2, P1=0, P2=0 (high-confidence P0+P1=2)

  [CRITICAL/P0] CORE-TAINT-001 (core): Pre-split preprocessing/resampling leakage before split boundary
      at D:\Review\Submission_Bundle\train_model.py (line 27)
      `StandardScaler` was fitted/applied to `X_all` at line 24 BEFORE `train_test_split()` at line 27, leaking held-out statistics into training.

  [CRITICAL/P0] DOC-STAT-006 (doc_axioms): Reported test statistic and p-value are mathematically inconsistent
      at D:\Review\Submission_Bundle\manuscript.pdf (page 7, line 14)
      Reported `t(73) = -0.84, P = 0.0403` contradicts exact two-sided recalculation `P = 0.4037` (rounding-tolerant bounds: [0.4009, 0.4064]), flipping statistical significance at α = 0.05.
```

#### What Each Alert Tier Means & What to Do Next

| Tier Shown | Plain-Language Meaning | Recommended Next Step |
|---|---|---|
| **`[CRITICAL/P0]`** | **Deterministic mechanical defect.** Mathematical contradiction (e.g. *P*-value off by an order of magnitude, inverted CI), pre-split dataflow leakage, or exact-table-number mismatch against Source Data. | Open the exact file and line/page shown on the `at ...` line to verify; almost always warrants fixing the script or correcting the reported table/text. |
| **`[HIGH/P1]`** | **High-risk methodological warning.** Strong static evidence of a flaw (e.g. repeated-measures clinical/trial data lacking subject-level grouping, or suspected test-set model selection). | Inspect the cited line alongside the manuscript's Methods section to confirm whether cross-split leakage occurred. |
| **`[MEDIUM/P2]`** | **Exploratory diagnostic note.** Context-dependent heuristic reminder. | Safe to skip during rapid triage; worth a quick glance during pre-submission cleanup. |

---

### Step 4: The Only Three Optional Flags Most Users Ever Need

For everyday use, `sciaudit <path>` is enough. When needed, add any of these three flags:

```bash
# 1. Fast-Gate mode: report ONLY deterministic P0 defects and silence all exploratory hints
sciaudit "D:\Review\Submission_Bundle" --mode fast-gate

# 2. Save full structured report: write complete alert metadata & evidence to a JSON file
sciaudit "D:\Review\Submission_Bundle" --out audit_report.json

# 3. Click-to-line IDE view: export SARIF 2.1.0 (open in VS Code with the SARIF Viewer extension)
sciaudit "D:\Review\Submission_Bundle" --sarif audit_report.sarif
```

| Mode | Best for | What it does in plain language |
|---|---|---|
| `--mode standard` *(default)* | **Authors self-checking before submission, peer reviewers** | Enables full recall across all active rules (`P0` + `P1`/`P2`) so you can verify every candidate side-by-side with your Methods section. |
| `--mode fast-gate` *(alias `strict-ci`)* | **Editorial triage, high-volume screening, CI gates** | Reports only deterministic `P0` alerts so you aren't flooded with noise (~94.8% of unseen Q1 repositories auto-clear untouched). |
| `--mode full` | **Deep archival & forensic code audits** | Same as `standard`, plus retains alerts inside uncalled helper functions and nested vendored sub-repositories without reachability pruning. |

---

### Step 5: Troubleshooting & FAQ for First-Time Users

- **Is it safe to scan confidential manuscripts under review or hospital spreadsheets?**
  **Yes.** SciAudit executes strictly offline on your CPU with zero telemetry, zero cloud uploads, and zero LLM API calls. You can disconnect from the internet completely before running any scan.
- **Why did SciAudit say `No supported files were scanned`?**
  Two common causes: (1) Legacy Excel 97–2003 `.xls` binary files — open the file in Excel/LibreOffice and **Save As `.xlsx`**; (2) Scanned image-only PDFs with no selectable text layer — run OCR first or scan the original `.docx` / `.xml` manuscript.
- **Don't have a paper repository handy right now? Test your installation in 10 seconds:**
  If you cloned this repository, run `python -m unittest discover -s tests` to execute all 169 built-in tests, or audit an open flagship benchmark (*Science* 2020, `CNS-01`):
  ```bash
  git clone --depth 1 https://github.com/emergent-epidemics/covid19_npi_china.git ../cns01_demo
  python -m sciaudit scan ../cns01_demo --mode fast-gate
  ```

---

## Seven Discipline Modules (`--profiles`)

By default, `--profiles auto` fingerprints repository imports, characteristic file extensions (such as `.h5ad`, `.cif`, `.nc`, `.fits`, `.dcm`), and table headers in ~0.05 seconds to activate the matching discipline module(s) automatically — falling back to universal core ML checks (`general_ml`) when no specialized domain applies.

Want to inspect what SciAudit detected before scanning?
```bash
python -m sciaudit profile ../paper-repo
```

Want to lock a specific discipline — or stack multiple modules for an interdisciplinary study (e.g., multi-omics + clinical outcomes)? Pass them separated by commas:
```bash
# Run a single discipline module
python -m sciaudit scan ../paper-repo --profiles clinical

# Combine multiple modules for cross-disciplinary papers
python -m sciaudit scan ../paper-repo --profiles omics_bio,clinical

# Or pass your own custom YAML profile file
python -m sciaudit scan ../paper-repo --profiles ./my_custom_profile.yaml
```

### What each of the 7 modules watches out for

> **Universal coverage note:** Every module directly audits `.xlsx`, `.csv`, and `.tsv` tables. Modules listing **Python** natively parse both `.py` and `.ipynb` (Jupyter notebooks); modules listing **R** natively parse both `.R` and `.Rmd`. *(When scanning a standalone table or `.jsonl` folder without code files, pass `--profiles <module>` explicitly if you want domain-specific physical bounds or dataset checks beyond `general_ml`.)*

| Module ID | Built for | What it catches (in plain English) | Directly audited code & special files | Copy-paste example |
|---|---|---|---|---|
| `clinical` | Clinical AI, survival analysis, medical risk scores & biostatistics | Clinical risk scores (`SOFA`, `MELD`, `CHA2DS2-VASc`, etc.) binarized before AUC/calibration; flat or out-of-bounds Decision Curve Analysis (DCA); hard `0/1` class labels fed into Brier/calibration; immortal-time bias in KM/Cox survival models; sign-stripping `abs(coef)` bugs, category encoding flips, and missing `patient_id` split isolation. | Python, R | `python -m sciaudit scan ../repo --profiles clinical` |
| `materials_chem` | Materials science, cheminformatics, QSAR/ADMET, catalysis & crystals | Random splits leaking the same molecule, Murcko scaffold, polymorph, or formula (`SMILES`, `InChI`, `mp_id`) across train and test; pre-split global scaling or descriptor selection; test-set tuning/early stopping; and impossible physical values (negative band gap, density, cell volume, or >100% efficiency) while allowing valid negative quantities like formation energy and `logP`. | Python | `python -m sciaudit scan ../repo --profiles materials_chem` |
| `omics_bio` | Single-cell RNA-seq, bulk multi-omics, GWAS/EWAS, proteomics & bio-sequences | Cells or samples from the same donor/patient (`donor_id`, TCGA ID) split across train and test; pre-split batch correction (supervised `ComBat` with outcome covariates, `Harmony`, `Seurat` integration); full-cohort DEG/volcano feature pre-screening; and homologous or duplicate biological sequences across train/test splits. | Python, R, plus paired `.fasta`/`.fa`/`.faa`/`.fna` sequence files | `python -m sciaudit scan ../repo --profiles omics_bio` |
| `geo_env_ts` | Climate, remote sensing, hydrology, ecology & time-series forecasting | Random splits ignoring spatial stations, watersheds, or tiles (`station_id`, `basin_id`); temporal look-ahead leakage (pre-split `VMD`/`EMD`/`STL` decomposition, shuffled rolling windows); test-set early stopping/tuning; and hydrological or physical bound violations (`NSE > 1`, `KGE > 1`, `NDVI` outside `[-1, 1]`, negative rainfall/runoff). | Python, R, MATLAB (`.m`) | `python -m sciaudit scan ../repo --profiles geo_env_ts` |
| `neuro_psych_econ` | EEG/MEG/fMRI neuroimaging, psychology & econometrics / causal inference | Repeated trials, runs, or panel periods from the same participant or entity (`subject_id`, `firm_id`) leaking across splits; EEG/fMRI preprocessing leakage; psychology statistical arithmetic consistency (discrete-scale mean/SD granularity and exact test-statistic p-value recalculation); and econometric panel/causal-inference leakage patterns. | Python, R, Stata (`.do`), MATLAB (`.m`) | `python -m sciaudit scan ../repo --profiles neuro_psych_econ` |
| `ai_cv_nlp` | Deep learning, computer vision, NLP/LLMs, GNNs & speech/audio ML | Pre-split `SMOTE`/oversampling, full-corpus tokenizer or `TF-IDF` vocabulary fitting, and offline image/audio augmentation before splitting; test-set checkpoint selection or `val = test` aliasing; duplicate text/image/audio clones across splits; and out-of-range metrics (`BLEU`, `ROUGE`, `mIoU`, `Top-K`). | Python, plus `.jsonl`/`.ndjson` dataset files | `python -m sciaudit scan ../repo --profiles ai_cv_nlp` |
| `physics_compmath` | Physics, astrophysics, quantum ML (QML), molecular dynamics & PDE/PINNs | Frames from the same MD trajectory or astronomical source (`traj_id`, `gaia_id`) split across train and test; PINN and neural-operator PDE leakage; quantum/MCMC violations (fidelity > 1, negative entanglement entropy, `CHSH` exceeding Tsirelson's bound `2*sqrt(2)`); and broken physical laws (negative Kelvin temperature, transmittance/albedo out of bounds, `abs(v/c) > 1`). | Python | `python -m sciaudit scan ../repo --profiles physics_compmath` |

---

## Handy Extra Flags

```bash
# Print full machine-readable JSON directly to stdout (ideal for scripts & batch pipelines)
python -m sciaudit scan ../paper-repo --mode fast-gate --json

# Use as a CI gate (exits with code 2 whenever any CRITICAL alert is raised)
python -m sciaudit scan ../paper-repo --mode fast-gate --fail-on CRITICAL

# Attach custom declarative YAML rules (built-in *_builtin.yaml packs remain active)
python -m sciaudit scan ../paper-repo --rules sciaudit/rules/example_extensible_rules.yaml

# Verify code against a lightweight Methods Contract JSON
# Example contract.json: {"split_level": "patient", "group_column": "patient_id", "scaling_scope": "train_only"}
python -m sciaudit scan ../paper-repo --contract contract.json

# Include tests/ directories (skipped by default) or scan top-level files only
python -m sciaudit scan ../paper-repo --include-tests
python -m sciaudit scan ../paper-repo --no-recursive
```

---

## Architecture (`v1.1.0`)

1. **Modular 7-Discipline + Document Static Kernel (`sciaudit/`):**
   - Covers `clinical`, `materials_chem`, `omics_bio`, `geo_env_ts`, `neuro_psych_econ`, `ai_cv_nlp`, `physics_compmath`, and `doc_axioms` across 71 modular Python files (every `.py` file strictly under 1,600 LOC, zero heavy dependencies; supports direct `.zip` archive scanning).
   - Streaming O(1)-memory `ET.iterparse()` XML parser with tiered `.xlsx` circuit breakers (`8 MB` in Fast-Gate for raw repo matrices; `18 MB` in Standard/standalone Source-Data mode) inspects multi-sheet `.xlsx` / `.csv` tables and live spreadsheet formulas (`CORE-STAT-006`) directly without `openpyxl` or `pandas`.
2. **Declarative YAML Rule Engine & Multi-Language Structural Lexer (`sciaudit/core/rule_dsl.py` + `sciaudit/core/script_ast.py`):**
   - Transpose-safe, block-comment-aware multi-line statement & lexical function-scope parser for R, MATLAB, and Stata alongside Python AST analysis (`tabular_bound`, `ast_call`, function-scoped `source_sink`, `lang_pattern`, and `lang_binding` dataflow rules).
   - Auto-loads built-in YAML rule packs (`scientific_axioms_builtin.yaml`, `ml_leakage_builtin.yaml`) alongside user-supplied `--rules` packs.
3. **Pure-Math Test Recalculation, Claim-to-Code Contract & Tri-Modal Audit:**
   - **Closed-Code Manuscript Axioms (`DOC-STAT-001`–`006`):** Audits `.pdf`, `.xml`/`.nxml`/`.jats`, `.docx`, and `.html` manuscripts for inverted/out-of-bounds CIs, integer fraction mismatches, and pure-stdlib exact `t`, `F`, `χ²`, `Q`, `Z`, and `r` test-statistic recalculation (`sciaudit/core/stat_distributions.py` — zero `scipy`).
   - **Falsification-Strictly Scoped Contract & Tri-Modal Verification (`sciaudit/core/contract.py` + `sciaudit/core/tri_modal.py`) & SARIF 2.1.0 (`--sarif`):** Emits `CONTRACT-VIOLATION` strictly when code/data contradicts explicit or manuscript-extracted Methods claims, cross-verifies number-locked manuscript tables against Source Data (`TRI-MODAL-002`), and exports OASIS SARIF 2.1.0 reports (`action.yml`).
4. **Cross-File Symbol Table v2 (`sciaudit/core/symbol_table.py`) & AST Caching (`sciaudit/core/ast_utils.py`):**
   - Tracks cross-file imports, class inheritance, `returns_split_tuple` / `returns_presplit_scaled` summaries, `PROVEN_VAL` vs. `PROVEN_TEST` disambiguation, YAML/Python config flags, and dead vendored subrepo pruning (`6.7×` speedup).
5. **Two-Stage Editorial Fast-Gate (`--mode fast-gate`, alias `--mode strict-ci`):**
   - Explicitly exposes the precision-vs-recall trade-off: `--mode fast-gate` short-circuits non-deterministic passes before execution to auto-clear **94.8%** of unseen Q1 repositories (`-91.0%` FP alert volume; **51.9%** wild recall = `27 / 52`, controlled precision **47.4%**; `0.35–1.17s` measured on the 3 open CNS benchmarks), while `--mode standard` preserves **100.0% recall** (`52 / 52` unseen Q1 ablation, `86.7%` auto-clear, `2.67s` median latency across 1,200 repos; `243 / 243` archived recall) for targeted line-level Methods review.

---

## Verification Scorecard

| Benchmark Suite | Result |
|---|---|
| Unit Test Suite (`tests/`) | **169 / 169 PASS** (`0` failures; includes `CORE-STAT-006` live `.xlsx` formulas, column/helper taint, `DOC-STAT-006`, `TRI-MODAL-002`, `.zip` scan, SARIF & modularity guards) |
| Synthetic 6-Discipline Regression (`benchmarks/run_*_benchmark.py`) | **2,400 / 2,400 (`F1 = 1.0000`, 0 FP, 0 FN)** |
| Archived Real-World Vault Regression (`benchmarks/REGRESSION_BASELINE_v1.0.1.json`) | **257 / 257 (100.0% archived parity, 0 crashes; 53-vault multi-language diff `336 vs 336 = 0 drift`)** |
| Live 1,200-Repo Q1 Ablation (`standard` mode, pre-short-circuit) | **0 crashes**, **`52 / 52` (100.0% wild recall)**, **`86.7%`** auto-clear, FP alerts **`-61.0%`**, **`2.67s`** median latency |
| Live 1,200-Repo Q1 Ablation (`fast-gate` / `strict-ci` mode) | **`94.8%`** auto-clear, FP alerts **`-91.0%`**, **`27 / 52` (51.9% wild recall)**, **`47.4%`** controlled precision (explicit P0 precision/recall trade-off) |

To reproduce any of the 6 synthetic 400-case discipline benchmarks locally:

```bash
python benchmarks/run_aicv_benchmark.py
python benchmarks/run_geo_benchmark.py
python benchmarks/run_matchem_benchmark.py
python benchmarks/run_npe_benchmark.py
python benchmarks/run_omics_benchmark.py
python benchmarks/run_phys_benchmark.py
```

---

## Related Predecessor

- **ClinAudit** (earlier clinical-only prototype): https://github.com/adahime/ClinAudit

---

## Acknowledgments & Open Call

Building, refactoring, and testing a seven-discipline static auditing suite at this speed as an independent researcher relied heavily on modern agentic engineering tools. I gratefully acknowledge the Google DeepMind teams behind **Google Antigravity** and **Gemini 4 Neon**, which substantially accelerated software engineering, multi-module refactoring, unit-test generation, and document preparation throughout this project. *(All SciAudit scans execute strictly offline on the Python standard library and NumPy with zero LLM inference; every methodological judgment and line-level verification remains the sole responsibility of the author.)*

I warmly invite researchers in metascience, statistical auditing, and scholarly publishing infrastructure to critique, extend, and harden this framework — a lightweight, universal pre-review verification standard for code and Source Data is now practically within reach.

---

## License, Due Diligence & Publisher Integration

- **Open Source (`Apache-2.0`):** SciAudit is permissively licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)) — free to install, evaluate, modify, and integrate in academic labs, corporate workstations, and publishing pipelines with zero copyleft restrictions.
- **Biotech Due Diligence, Consulting & Publisher Integration:** Available for confidential biotech/fund source-data due diligence, institutional or legal audits, publisher pipeline integration, and free COPE verification dossiers for embargoed register cases; see [`PUBLISHER_INTEGRATION.md`](PUBLISHER_INTEGRATION.md).

## Responsible Use

Static analysis flags — especially exploratory candidates in `--mode standard` — are engineering diagnostics, not automated determinations of research misconduct or author intent. Before publishing any finding or contacting a journal, verify every alert manually line-by-line against the published Methods text and executed code path, and follow COPE confidentiality norms for active manuscripts.

**Author:** Xingyu Zhang · Independent Researcher · ORCID: [0009-0005-6181-7465](https://orcid.org/0009-0005-6181-7465)
