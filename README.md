# SciAudit (`v1.0.0-beta`)

**English** | [简体中文](README_CN.md)

**Deterministic static analyzer for scientific machine-learning code and supplementary `.xlsx`/`.csv` Source Data — built strictly on the Python standard library and NumPy.**

> **Zero untrusted code execution · Zero LLM calls · Zero heavy dependencies · Offline CPU-only (~2.7s median standard / faster Fast-Gate) · Open Source (`Apache-2.0`)**

> [!IMPORTANT]
> **Install & Package Name Disambiguation:** Do **not** run `pip install sciaudit` — the PyPI name `sciaudit` belongs to an earlier, unrelated Python ML linter (`lbhoffnung/SciAudit`, `v0.1.0`, published March 2026). This repository (`adahime/SciAudit`) is an independent, multi-language (`Python`, `R`, `MATLAB`, `Stata`, and `.xlsx`/`.csv` Source Data) analyzer with no affiliation to that package. Install this project directly from GitHub (works even without `git` installed):
> ```bash
> # No Git required:
> pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip"
> # Or via Git:
> pip install "git+https://github.com/adahime/SciAudit.git"
> ```

SciAudit inspects Python, R, R Markdown, Jupyter notebooks, MATLAB, Stata, and multi-sheet Excel/CSV Source Data workbooks to detect verifiable mechanical defects — pre-split scaling/SMOTE leakage, test-set early stopping or hyperparameter selection, missing patient/spatial/scaffold grouping keys, rank-vs-index substitutions, and impossible statistical or confidence-interval bounds — before peer review begins.

### What SciAudit IS for:
- Scanning scientific paper code repositories (`Python`, `R`, `MATLAB`, `Stata`, `Jupyter`, `R Markdown`)
- Verifying supplementary `.xlsx` / `.csv` Source Data workbooks — even when a paper's code is closed
- Catching train-test leakage, broken statistical formulas, and impossible physical bounds in ~3 seconds before submission
- Saving peer reviewers and editors from reading 3,000-line analysis scripts by eyeball at 2 a.m.

### What SciAudit is NOT for:
- Detecting "AI-generated text" percentages
- Writing your manuscript for you
- Casting a spell on Reviewer #2, predicting lottery numbers, or auditing `SciAudit`'s own source tree

---

## Empirical Highlights & Companion Advisory (`advisory-2026-11-28/`)

- **Cross-Discipline Q1 Audit (`8,572` studies, 7 disciplines):** `216` line-verified reproducible defects across 72 journals and conferences (`0 / 215` active papers carried a prior correction; master salted archive at [doi:10.5281/zenodo.24581040](https://doi.org/10.5281/zenodo.24581040)).
- **Flagship Main-Journal Register (`34` cases in *Nature*, *Science*, and *Cell*):** Included directly in [`advisory-2026-11-28/`](advisory-2026-11-28/) and permanently archived at CERN Zenodo ([doi:10.5281/zenodo.24617211](https://doi.org/10.5281/zenodo.24617211)):
  - [`01_CNS_34_Empirical_Register_EN.pdf`](advisory-2026-11-28/01_CNS_34_Empirical_Register_EN.pdf) ([CN](advisory-2026-11-28/01_CNS_34_Empirical_Register_CN.pdf) | [CSV](advisory-2026-11-28/01_CNS_34_Empirical_Register.csv)) — Pure objective empirical record (`12,670` OpenAlex / `10,394` Crossref citations; `0 / 34` prior defect-addressing notices), with **3** fully open reproducible benchmarks (`CNS-01`–`CNS-03`) and **31** COPE-escrowed 256-bit salted SHA-256 commitments (`CNS-04`–`CNS-34`).
  - [`02_Position_Note_Automated_Verification_EN.pdf`](advisory-2026-11-28/02_Position_Note_Automated_Verification_EN.pdf) ([CN](advisory-2026-11-28/02_Position_Note_Automated_Verification_CN.pdf)) — Two-page technical position note: *Putting a Saddle on AI-Era Science: A Technical Case for Automated Pre-Publication Code and Source-Data Verification*.
  - [`reproduce_3_exemplars.py`](advisory-2026-11-28/reproduce_3_exemplars.py) & [`verify_salted_commitment.py`](advisory-2026-11-28/verify_salted_commitment.py) — Standalone zero-dependency verification scripts.
- **Closed-Code Parity:** Auditing publisher-hosted `.xlsx` Source Data on closed-code clinical papers showed an identical defect prevalence to open-code studies (`2.07%` vs. `2.20%`, Fisher exact *P* = 1.000).
- **6-Year DTA Benchmark Genealogy:** [doi:10.5281/zenodo.24594135](https://doi.org/10.5281/zenodo.24594135) (`12` repositories, `2,489` citations).
- **Constructive Impact:** Private line-level reporting of a sex-encoding and `abs()` sign-stripping defect in clinical risk calculator `CKMAIcalc` led to verification and an initial code hotfix within 6 hours ([doi:10.5281/zenodo.24527280](https://doi.org/10.5281/zenodo.24527280)).

---

## Quick Start (30-Second Guide)

Requires **Python 3.10+** and **NumPy >= 1.24** only. No GPU, no API keys, and no internet connection at scan time.

### 1. Install
```bash
# Option 1 (no Git required — easiest for Windows / Anaconda users):
pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip"

# Option 2: Direct install via Git (do NOT use `pip install sciaudit`, which is an unrelated PyPI package)
pip install "git+https://github.com/adahime/SciAudit.git"

# Option 3: Local editable install (recommended if you also want the bundled advisory/ and tests/ files)
git clone https://github.com/adahime/SciAudit.git
cd SciAudit
pip install -e .

# Optional: add pure-Python PDF extraction backends (`pdfplumber` + `pypdf`) if `pdftotext` is not installed
pip install -e ".[pdf]"
```
*(After install, you can invoke either `sciaudit ...` or `python -m sciaudit ...` — the examples below use `python -m sciaudit` so they run identically on Windows, macOS, and Linux regardless of PATH settings.)*

### 2. Scan a paper repository, script, Source Data workbook, or manuscript document
Point SciAudit at **a manuscript's code folder (e.g. `../paper-repo`), an individual `.py`/`.R`/`.Rmd`/`.ipynb` script, a `.xlsx`/`.csv`/`.tsv` Source Data table, or a `.xml`/`.nxml`/`.docx`/`.html`/`.pdf` manuscript & static supplement (`DOC-STAT-001`–`005`)**:

```bash
# Recommended first check: Editorial Fast-Gate mode (high-certainty P0 alerts only)
python -m sciaudit scan ../paper-repo --mode fast-gate

# Deeper author/reviewer check: full recall + save structured JSON report
python -m sciaudit scan ../paper-repo --mode standard --out report.json

# Closed-code paper? Pass a supplementary Excel/CSV table or JATS XML / DOCX / PDF directly!
python -m sciaudit scan ../Source_Data_Fig2.xlsx
python -m sciaudit scan ../manuscript_or_supplement.xml --mode fast-gate
```

> **Tip:** Point the target path at the **research manuscript's** repository, script, data table, or document (such as `../paper-repo`) rather than the `SciAudit` tool directory itself.

### 3. Don't have a paper repo handy? Try these two commands right now
```bash
# Option A: Run all 145 built-in unit tests to verify your local setup
python -m unittest discover -s tests

# Option B: Clone an open flagship benchmark (Science 2020, CNS-01) into a sibling folder and audit it
git clone --depth 1 https://github.com/emergent-epidemics/covid19_npi_china.git ../cns01_demo
python -m sciaudit scan ../cns01_demo --mode fast-gate
python advisory-2026-11-28/reproduce_3_exemplars.py --case CNS-01 --repo ../cns01_demo
```

---

## Choosing a Scan Mode

| Mode | Best for | What it does in plain language |
|---|---|---|
| `--mode fast-gate` *(alias `strict-ci`)* | Editorial triage, submission screening, CI gates | Reports only deterministic P0 alerts so you aren't flooded with noise (~94.8% of unseen Q1 repositories auto-clear untouched). |
| `--mode standard` *(default)* | Authors self-checking before submission, peer reviewers | Enables full recall across all active rules so you can verify every candidate side-by-side with your Methods section. |
| `--mode full` | Deep archival & forensic audits | Same as `standard`, plus it retains alerts inside uncalled helper functions, unused classes, and nested vendored sub-repositories without reachability pruning. |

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
| `neuro_psych_econ` | EEG/MEG/fMRI neuroimaging, psychology & econometrics / causal inference | Repeated trials, runs, or panel periods from the same participant or entity (`subject_id`, `firm_id`) leaking across splits; EEG/fMRI preprocessing leakage; psychology statistical arithmetic consistency (`GRIM`, `GRIMMER`, and `statcheck` p-value recalculation); and econometric panel/causal-inference leakage patterns. | Python, R, Stata (`.do`), MATLAB (`.m`) | `python -m sciaudit scan ../repo --profiles neuro_psych_econ` |
| `ai_cv_nlp` | Deep learning, computer vision, NLP/LLMs, GNNs & speech/audio ML | Pre-split `SMOTE`/oversampling, full-corpus tokenizer or `TF-IDF` vocabulary fitting, and offline image/audio augmentation before splitting; test-set checkpoint selection or `val = test` aliasing; duplicate text/image/audio clones across splits; and out-of-range metrics (`BLEU`, `ROUGE`, `mIoU`, `Top-K`). | Python, plus `.jsonl`/`.ndjson` dataset files | `python -m sciaudit scan ../repo --profiles ai_cv_nlp` |
| `physics_compmath` | Physics, astrophysics, quantum ML (QML), molecular dynamics & PDE/PINNs | Frames from the same MD trajectory or astronomical source (`traj_id`, `gaia_id`) split across train and test; PINN and neural-operator PDE leakage; quantum/MCMC violations (fidelity > 1, negative entanglement entropy, `CHSH` exceeding Tsirelson's bound `2*sqrt(2)`); and broken physical laws (negative Kelvin temperature, transmittance/albedo out of bounds, `|v/c| > 1`). | Python | `python -m sciaudit scan ../repo --profiles physics_compmath` |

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

## Architecture (`v1.0.0-beta`)

1. **Modular 7-Discipline Static Kernel (`sciaudit/`):**
   - Covers `clinical`, `materials_chem`, `omics_bio`, `geo_env_ts`, `neuro_psych_econ`, `ai_cv_nlp`, and `physics_compmath` across 37 clean single-responsibility submodules (every domain module under 1,850 LOC).
   - Streaming O(1)-memory `ET.iterparse()` XML parser with tiered `.xlsx` circuit breakers (`8 MB` in Fast-Gate for raw repo matrices; `18 MB` in Standard/standalone Source-Data mode) inspects multi-sheet `.xlsx` / `.csv` tables directly without `openpyxl` or `pandas`.
2. **Declarative YAML Rule Engine (`sciaudit/core/rule_dsl.py` + `sciaudit/rules/`):**
   - Supports `tabular_bound`, `ast_call`, function-scoped `source_sink`, `lang_pattern`, and flow-sensitive intra-file `lang_binding` dataflow rules (Python, R, MATLAB, Stata — including variable-agnostic R binding tracking for `order()`-to-`cor()`, loop-bound `set.seed()` sweeps, direct `exp(se)`/`exp(rmse)` back-transform bugs, and constant-shifted standard deviations, with zero case-specific variable-name hardcoding).
   - Auto-loads built-in YAML rule packs (`scientific_axioms_builtin.yaml`, `ml_leakage_builtin.yaml`) alongside user-supplied `--rules` packs.
3. **Cross-File Symbol Table v2 (`sciaudit/core/symbol_table.py`) & AST Caching (`sciaudit/core/ast_utils.py`):**
   - Tracks cross-file imports, class inheritance, `returns_split_tuple` / `returns_presplit_scaled` summaries, `PROVEN_VAL` vs. `PROVEN_TEST` disambiguation, YAML/Python config flags, and dead vendored subrepo pruning.
   - Lazy AST caching and `@lru_cache` path normalization cut heavy multi-hundred-file taint scans by `6.7×` while keeping zero external runtime dependencies.
4. **Two-Stage Editorial Fast-Gate (`--mode fast-gate`, alias `--mode strict-ci`):**
   - Explicitly exposes the precision-vs-recall trade-off: `--mode fast-gate` short-circuits non-deterministic passes before execution to auto-clear **94.8%** of unseen Q1 repositories (`-91.0%` FP alert volume; **51.9%** wild recall = `27 / 52`, controlled precision **47.4%**; `0.35–1.17s` measured on the 3 open CNS benchmarks), while `--mode standard` preserves **100.0% recall** (`52 / 52` unseen Q1 ablation, `86.7%` auto-clear, `2.67s` median latency across 1,200 repos; `243 / 243` archived recall) for targeted line-level Methods review.

---

## Verification Scorecard

| Benchmark Suite | Result |
|---|---|
| Unit Test Suite (`tests/`) | **140 / 140 PASS** (`0` failures; includes variable-agnostic R binding, negative controls & self-scan guard) |
| Synthetic 6-Discipline Regression (`benchmarks/run_*_benchmark.py`) | **2,400 / 2,400 (`F1 = 1.0000`, 0 FP, 0 FN)** |
| Archived 7-Discipline + CNS Real-World Recall Floor (`standard`) | **209 / 209 + 34 / 34 = 243 / 243 (100.0% recall, 0 crashes)** |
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

## License & Publisher Integration

- **Open Source (`Apache-2.0`):** SciAudit is permissively licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)) — free to install, evaluate, modify, and integrate in academic labs, corporate workstations, and publishing pipelines with zero copyleft restrictions.
- **Publisher Pilots & Confidential COPE Disclosures:** For turnkey submission-pipeline integration, custom rule calibration, or unconditional free COPE verification dossiers for embargoed register cases, see [`PUBLISHER_INTEGRATION.md`](PUBLISHER_INTEGRATION.md).

## Responsible Use

Static analysis flags — especially exploratory candidates in `--mode standard` — are engineering diagnostics, not automated determinations of research misconduct or author intent. Before publishing any finding or contacting a journal, verify every alert manually line-by-line against the published Methods text and executed code path, and follow COPE confidentiality norms for active manuscripts.

**Author:** Xingyu Zhang · Independent Researcher · ORCID: [0009-0005-6181-7465](https://orcid.org/0009-0005-6181-7465)
