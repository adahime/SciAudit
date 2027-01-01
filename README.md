# SciAudit

[![CI](https://github.com/adahime/SciAudit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adahime/SciAudit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24752563.svg)](https://doi.org/10.5281/zenodo.24752563)

**English** | [简体中文](README_CN.md) | [Online Auditor](https://adahime.github.io/audit.html) | [Public Findings Register](https://adahime.github.io/) | [Publisher Integration](PUBLISHER_INTEGRATION.md) | [Changelog](CHANGELOG.md)

[![Launch Online Auditor](https://img.shields.io/badge/Launch_Online_Auditor-Drag_%26_Drop_%C2%B7_Runs_Locally_in_Browser-059669?style=for-the-badge)](https://adahime.github.io/audit.html)

SciAudit is a static verification tool for scientific code, supplementary Source Data spreadsheets (`.xlsx`, `.csv`), and manuscripts (`.pdf`, `.docx`, JATS `.xml`). It checks analysis scripts, underlying spreadsheet formulas, and reported statistical tables for mechanical defects prior to peer review, running strictly locally on Python 3.10+ and NumPy. All checks execute 100% locally and offline (supporting fully air-gapped operation with zero external data transmission, zero untrusted code execution, and zero LLM calls). Released under the permissive Apache-2.0 license, it allows users to customize, add, or remove rule modules via declarative [YAML rule packs](sciaudit/rules/example_extensible_rules.yaml) and build derivative adaptations or integrations with attribution.

## Quickstart

**No installation needed:** Drag and drop manuscripts, `.xlsx` Source Data, scripts, or `.zip` bundles directly in your browser at **[adahime.github.io/audit.html](https://adahime.github.io/audit.html)** (runs locally inside your browser via WebAssembly — your files never leave your device).

Or install the CLI locally from GitHub (include `pdfplumber` and `pypdf` if scanning PDF manuscripts):

```bash
pip install "https://github.com/adahime/SciAudit/archive/refs/heads/main.zip" pdfplumber pypdf
```

> Note: Install from the GitHub URL above rather than `pip install sciaudit`; the `sciaudit` package name on PyPI belongs to an unrelated project, and this repository has no affiliation with external AI-flagging scoreboards (such as `scienceaudit.ai`). The author strictly opposes mass-broadcasting unverified AI-generated flags, which acts as a DDoS attack on editorial and peer-review capacity.

Point `sciaudit` at a manuscript, Source Data workbook, `.zip` supplement, or submission directory:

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
  <img src="docs/assets/sample_report_en.png" alt="SciAudit PDF report example" width="100%">
  <br>
  <sub><em>Sample PDF report exported locally by <code>sciaudit batch</code> (synthetic demo bundle).</em></sub>
</p>

## What SciAudit Checks

- **Source Data spreadsheets (`.xlsx`, `.csv`, `.tsv`)** — Streams OOXML cell formulas and cached values directly without Excel or `pandas`, flagging stale or overwritten formula caches, drifted or truncated summary ranges, omitted trailing sample rows, unresolved formula errors (`#REF!`, `#DIV/0!`), and out-of-range probabilities or confidence intervals.
- **Manuscripts and statistical tables (`.pdf`, `.docx`, JATS `.xml`, `.html`)** — Recalculates inline `t`, `F`, `χ²`, `Z`, `r`, and `Q` test statistics against reported *P*-values, checks confidence-interval ordering, bounded metrics, and `k/N (%)` ratios.
- **Scientific analysis code (`Python`, `R`, `MATLAB`, `Stata`, `Jupyter`, `R Markdown`)** — Detects pre-split normalization, feature selection, or oversampling leakage, test-set hyperparameter tuning or early stopping, and missing grouping keys for repeated-measures or structured data.
- **Cross-artifact consistency & nested archives** — Scans unextracted `.zip` and `.tar.gz` supplements directly and exports round-trip-verified `.xlsx` ledgers, `.html` reports, and pure-stdlib `.pdf` dossiers in English and Chinese. When a manuscript, scripts, and numbered Source Data tables (e.g., `Source_Data_Table2.xlsx`) are scanned together, SciAudit cross-checks code against stated Methods (`CONTRACT-VIOLATION`) and manuscript tables against Source Data (`TRI-MODAL-002`).

### Domain Profiles

By default (`--profiles auto`), SciAudit automatically detects the study's discipline(s) from imports, file extensions, and table headers to enable matching domain rules alongside core checks; you can also select one or more profiles manually via the CLI (e.g., `--profiles omics_bio,clinical`):

| Profile | Scope | Representative Checks |
|---|---|---|
| `clinical` | Clinical models, survival analysis, biostatistics | Subject-level split isolation (`patient_id`), pre-AUC risk-score binarization, immortal-time bias, `abs(coef)` sign stripping |
| `omics_bio` | Single-cell & bulk omics, GWAS, sequence models | Donor/TCGA split isolation, pre-split `ComBat`/`Harmony`/`Seurat` batch integration, full-cohort DEG pre-filtering, `.fasta` sequence leakage |
| `materials_chem` | Cheminformatics, QSAR, catalysis, crystals | Molecule/Murcko-scaffold/polymorph split isolation (`SMILES`, `InChI`, `mp_id`), physical bounds (band gap, density, cell volume) |
| `geo_env_ts` | Earth science, hydrology, remote sensing, time series | Station/watershed grouping (`station_id`, `basin_id`), pre-split `VMD`/`EMD`/`STL` look-ahead, `NSE`/`KGE`/`NDVI` bounds |
| `neuro_psych_econ` | Neuroimaging, psychology, econometrics | Subject/panel split isolation (`subject_id`, `firm_id`), discrete-scale mean/SD granularity, inline test-statistic recalculation |
| `ai_cv_nlp` | Vision, NLP, speech, graph learning | Pre-split `SMOTE`, tokenizer/`TF-IDF` vocabulary leakage, offline augmentation before splitting, duplicate `.jsonl` samples |
| `physics_compmath` | Physics, molecular dynamics, quantum ML, PINNs | Trajectory/source isolation (`traj_id`, `gaia_id`), quantum fidelity & `CHSH` bounds, thermodynamic & relativistic bounds |

## CLI & CI Usage

```bash
# Interactive drag-and-drop console (or double-click SciAudit_Console.bat / .command)
sciaudit shell

# One-step batch export: bilingual .xlsx ledgers, .html reports, .pdf dossiers & SARIF
sciaudit batch ./submission_bundle --out-dir ./reports --lang both

# Pre-submission triage check (PASS / HOLD_FOR_REVIEW / BLOCK_P0_DETERMINISTIC)
sciaudit precheck ./submission_bundle

# Editorial triage / CI mode: report deterministic P0 findings only
sciaudit ./submission_bundle --mode fast-gate

# Lock explicit domain profile(s)
sciaudit ./submission_bundle --profiles omics_bio,clinical

# Export structured JSON or SARIF 2.1.0 (for VS Code SARIF Viewer / GitHub Code Scanning)
sciaudit ./submission_bundle --out report.json
sciaudit ./submission_bundle --sarif report.sarif

# Non-zero exit (code 2) for CI gates when findings meet severity threshold
sciaudit ./submission_bundle --mode fast-gate --fail-on CRITICAL

# Verify against an explicit Methods contract or custom YAML rule pack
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

## Editions & Scope

This repository contains the open-source pre-submission and peer-review verification engine (`Apache-2.0`), built for authors, reviewers, and automated CI checks.

Post-publication forensic modules — including raw OpenXML provenance inspection and multi-dimensional numerical perturbation probes — are maintained separately as closed-source extensions to prevent adversarial evasion. For publisher submission-pipeline integration, archival audits, or confidential COPE verification dossiers, see [`PUBLISHER_INTEGRATION.md`](PUBLISHER_INTEGRATION.md).

## Public Findings

- **[196-Article Flagship Register](https://adahime.github.io/)** ([Zenodo `10.5281/zenodo.24752563`](https://doi.org/10.5281/zenodo.24752563)) — Manually verified Version-of-Record defects across 68 articles in *Nature*, *Science*, and *Cell* and a uniform random sample of 3,500 articles in *NEJM*, *JAMA*, *The Lancet*, and *The BMJ* (`128 / 3,500`, `3.66%`).
- **[Cross-Discipline Q1 Audit](https://doi.org/10.5281/zenodo.24581040) & [CNS 34-Case Advisory](advisory-2026-11-28/)** — 216 reproducible defects across 8,572 studies in seven disciplines, plus standalone verification scripts for published code benchmarks.
- **[Clinical Software Remediation](https://doi.org/10.5281/zenodo.24527280)** — Private line-level disclosure of a sex-encoding inversion and `abs()` sign-stripping defect in `CKMAIcalc`, verified and patched upstream within six hours.

## Development Transparency

Agentic coding tools (Google Antigravity / Gemini 4 Neon) were used to accelerate software engineering, refactoring, and unit-test authoring during development. At runtime, SciAudit executes strictly offline on the Python standard library and NumPy with zero LLM or AI inference; all rule definitions and verification logic were designed and reviewed independently by the author.

## License & Disclaimer

Licensed under the [Apache License, Version 2.0](LICENSE) and provided **"AS IS"**, without warranty or liability of any kind. Static analysis alerts — particularly heuristic `P1`/`P2` warnings in `standard` mode — are engineering diagnostics only and may include false positives.

**All outputs, interpretations, conclusions, and actions derived by third-party users from running this software are solely the responsibility of those users and have no affiliation with or endorsement by the author.** Publishing or publicly disseminating raw audit logs or flags generated by this software without independent human line-by-line verification against the original manuscript, Methods, and source files is strictly prohibited under this project's responsible-use policy.

Maintained by Xingyu Zhang ([ORCID `0009-0005-6181-7465`](https://orcid.org/0009-0005-6181-7465)).
