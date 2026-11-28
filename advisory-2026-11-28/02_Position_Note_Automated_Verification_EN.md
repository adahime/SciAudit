# Putting a Saddle on AI-Era Science: A Technical Case for Automated Pre-Publication Code and Source-Data Verification

- **Author:** Xingyu Zhang · Independent Researcher · ORCID: 0009-0005-6181-7465
- **Date:** 28 November 2026
- **Companion Objective Register:** `01_CNS_34_Empirical_Register_EN.pdf`
- **Master Empirical Archive:** https://doi.org/10.5281/zenodo.24581040
- **Open Verification Repository:** https://github.com/adahime/SciAudit

## Summary

Scientific peer review still evaluates manuscripts primarily as static prose and rendered figures, while the actual computation lives inside multi-script repositories and multi-sheet Excel workbooks. Across a seven-discipline static audit of **8,572** Q1 studies (**216** verified defects; **0/215** prior notices) and a dedicated cohort of **34** verified cases in *Nature*, *Science*, and *Cell* (**12,670** OpenAlex citations; **0/34** prior notices), deterministic implementation errors routinely slip past thorough human review. Because AI-assisted coding now accelerates how fast complex analysis pipelines are written, scientific publishing needs a lightweight compiler-like check before peer review begins — not heavier bureaucracy, and never penalties against journals that require open data.

## 1. A Bandwidth Problem, Not a Reviewer Failure

Human peer reviewers remain indispensable for judging experimental design, theoretical novelty, and scientific plausibility. Asking volunteers to trace 3,000-line R/Python repositories, inspect nested cross-validation loops, and audit forty-tab Excel supplements by eye is a structural mismatch. Software engineering solved this decades ago with deterministic linters and CI checks running before human code review; empirical research adopted modern computation without adopting the automated verification layer that keeps complex code reliable.

## 2. Four Empirical Patterns from Large-Scale Static Auditing

1. **Mechanical defects persist in flagship venues:** 34 verified defects across *Nature* (23), *Science* (6), and *Cell* (5) accumulate 12,670 OpenAlex (10,394 Crossref) citations with 0/34 prior defect-addressing notices. Open benchmarks (`CNS-01`–`CNS-03`) show how ordinary bugs hide in plain sight (`order()` instead of `rank()` flipping Spearman ρ from +0.89 to −0.23; in-place test-set `scale()` + 1,000-seed CV search; `exp(se) - 0.1 = 0.90` at zero log-space SE).
2. **Silent errors cascade across multi-year benchmarks:** A six-year genealogy of drug–target affinity modeling (https://doi.org/10.5281/zenodo.24594135) traced one 2019 validation checkpointing bug across ten downstream papers (2,489 citations).
3. **Transparency is not the culprit:** Closed-code clinical `.xlsx` Source Data showed an identical defect rate to open-code studies (2.07% vs. 2.20%, Fisher *P* = 1.000). Flagship journals that require open code and Source Data appear more often only because their artifacts are inspectable.
4. **Authors respond fast to line-level evidence:** Privately reporting a reproducible sex-encoding and `abs()` sign-stripping bug in the clinical risk calculator `CKMAIcalc` (https://doi.org/10.5281/zenodo.24527280) led to verification and an initial code hotfix within 6 hours.

## 3. Four Practical Engineering Proposals

- **Proposal 1 — Deterministic Upload Fast-Gate:** Run an offline static linter (Python standard library + NumPy, ~0.5–3s/submission with sub-second Fast-Gate median, zero untrusted code execution, ~85%–95% automatic clearance, 0/110 blind false omissions) at manuscript upload to surface high-certainty leakage and broken spreadsheet intervals directly to authors before peer review.
- **Proposal 2 — Lightweight Methods-to-Code JSON Manifests:** Pair code submissions with a <30-line machine-readable JSON declaring split script, grouping identifier (patient/basin/scaffold), preprocessing scope, and primary evaluation entry point.
- **Proposal 3 — Close the Closed-Code Blind Spot via Source-Data Audits:** Apply equal structural verification to publisher-hosted `.xlsx`/`.csv` Source Data tables and reward journals that enforce artifact availability.
- **Proposal 4 — Time-Bounded Post-Publication Resolution (Aligned with the Nov 24, 2026 NASEM Report):** When external reports supply immutable commit SHAs, line numbers, and zero-dependency reproduction scripts, editors can verify mechanical validity in minutes within the NASEM 12-week review benchmark.

## 4. Open Call for Collaboration & Acknowledgments

All open verification scripts, salted ledgers, and the SciAudit static engine are published transparently at https://doi.org/10.5281/zenodo.24581040 and https://github.com/adahime/SciAudit. I invite researchers in metascience, statistical auditing, and publishing infrastructure to critique, harden, and extend this framework — a lightweight, universal pre-review verification standard for code and Source Data is now practically within reach, for the lasting benefit of authors, reviewers, and the public. Confidential verification dossiers for any embargoed case in the companion register remain available unconditionally to the corresponding journal's integrity office through standard COPE channels.

**Acknowledgments & Tooling Transparency:** Building, refactoring, and testing a seven-discipline static auditing suite at this pace as an independent researcher would not have been feasible without modern agentic engineering tools. I gratefully acknowledge the Google DeepMind teams behind **Google Antigravity** and **Gemini 4 Neon**, whose platforms substantially accelerated software engineering, multi-module refactoring, unit-test generation, and document preparation throughout this project. *(All SciAudit scans execute strictly offline on the Python standard library and NumPy with zero LLM inference; every methodological judgment and line-level verification in this release was independently audited and remains the sole responsibility of the author.)*
