# SciAudit (`v1.0.0-beta`)

**Deterministic static analyzer for scientific machine-learning code and supplementary `.xlsx`/`.csv` Source Data — built strictly on the Python standard library and NumPy.**

> **Zero untrusted code execution · Zero LLM calls · Zero heavy dependencies · Offline CPU-only (~2.7s median standard / faster Fast-Gate) · Open Source (`Apache-2.0`)**

SciAudit inspects Python, R, R Markdown, Jupyter notebooks, and multi-sheet Excel/CSV Source Data workbooks to detect verifiable mechanical defects — pre-split scaling/SMOTE leakage, test-set early stopping or hyperparameter selection, missing patient/spatial/scaffold grouping keys, rank-vs-index substitutions, and impossible statistical or confidence-interval bounds — before peer review begins.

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

## Quick Start

Requires **Python 3.10+** and **NumPy >= 1.24** only.

```bash
# 1. Install locally in editable mode
pip install -e .

# 2. Editorial Fast-Gate mode (DETERMINISTIC P0 alerts only; ~94.8% auto-clear rate)
python -m sciaudit scan path/to/repository --profiles auto --mode fast-gate

# 3. Standard full-recall forensic scan (JSON report output)
python -m sciaudit scan path/to/repository --profiles auto --mode standard --out report.json

# 4. Attach custom declarative YAML rules (built-in *_builtin.yaml packs auto-load)
python -m sciaudit scan path/to/repository --rules sciaudit/rules/example_extensible_rules.yaml

# 5. Run the complete unit test suite (140 tests)
python -m unittest discover -s tests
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
| Unit Test Suite (`tests/`) | **140 / 140 PASS** (`0` failures; includes variable-agnostic R binding & negative controls) |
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
