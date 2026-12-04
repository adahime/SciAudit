"""Syntax-Locked Mathematical & Statistical Axiom Verifiers (`sciaudit_doc_axioms.axioms`).

Implements five zero-hallucination forensic rules for closed-code manuscripts & static appendices:
  - `DOC-STAT-001` (P0 / CRITICAL / DETERMINISTIC): Confidence interval inversion (`lo > hi`),
    malformed shifted-decimal bound (`0.226 to.0483`), or point estimate strictly outside `[lo, hi]`
    beyond half-ULP rounding (catches forgotten `exp()` log-hazard bounds such as `HR = 1.2 (-0.5, 0.9)`).
  - `DOC-STAT-002` (P0 / CRITICAL / DETERMINISTIC): Bounded `[0, 1]` or `[0%, 100%]` discrimination or
    classification metric (`AUROC`, `AUC`, `C-statistic`, `Sensitivity`, `Specificity`, `PPV`, `NPV`,
    `Brier score`) outside `[0, 1]` / `[0%, 100%]`, with explicit exemptions for Royston & Sauerbrei's
    `D statistic`, `Calibration slope`, `Observed/Expected`, `Observed risk (%)`, and pairwise differences.
  - `DOC-STAT-003` (P1 / HIGH / HIGH_CONFIDENCE): Multiplicative ratio (`HR`, `OR`, `RR`, `IRR`) 95% CI
    violating Wald log-scale symmetry (`> 2.25x` or `< 0.44x`) even under worst-case half-ULP rounding.
  - `DOC-STAT-004` (P0 if >=2.0 pp else P1 / HIGH): Self-contained integer fraction & percentage arithmetic
    mismatch (`k/N (p%)` or `k/N (p)` under `%` header), exempting weighted/Kaplan-Meier/person-year rates.
  - `DOC-STAT-005` (P0 / CRITICAL / DETERMINISTIC): Signed difference 95% CI strictly straddling zero
    (`lo < 0 < hi`, implying two-sided `P > 0.05`) while simultaneously reporting `P < 0.005` (dropped minus sign).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ...types import CertaintyTier, Priority, Severity
from .extractors import TextSegment, normalize_medical_typography
from .stat_recalc import audit_inline_test_statistics


@dataclass(slots=True)
class DocFinding:
    rule_id: str
    severity: Severity
    priority: Priority
    certainty: CertaintyTier
    confidence: float
    title: str
    message: str
    file: str
    location: str
    evidence: dict[str, Any]


# Standard `est (lo sep hi)` decimal interval
_DEC_INTERVAL_RE = re.compile(
    r"(?<![A-Za-z0-9_.\^/])(?P<est>-?\d+\.\d+)(?P<est_pct>%?)\s*[\(\[]\s*"
    r"(?P<ci_lbl>(?:9[059](?:\.\d+)?%\s*(?:CI|CrI|UI|confidence interval)s?[,:\s=]*)?)"
    r"(?P<lo>-?\d+\.\d+)(?P<lo_pct>%?)\s*(?P<sep>to|–|—|\s-\s|,\s*|\s*;\s*|-)\s*"
    r"(?P<hi>-?(?:\d+\.\d+|\.\d+))(?P<hi_pct>%?)\s*[\)\]]",
    re.I,
)

# Catch malformed leading-dot decimal typos like `0.330 (0.226 to.0483)` where `to` glues to `.0483`
_GLUED_DOT_CI_RE = re.compile(
    r"(?<![A-Za-z0-9_.\^/])(?P<est>\d+\.\d+)\s*[\(\[]\s*(?:9[059]%\s*CI[,:\s=]*)?"
    r"(?P<lo>\d+\.\d+)\s*to\s*(?P<hi>\.\d+)\s*[\)\]]",
    re.I,
)

_EXTREME_P_AFTER_RE = re.compile(
    r"^[,;\s]*(?:p|p[- ]value)\s*(?:[=<]\s*0?\.00[0-4]\d*|<\s*0?\.005)\b",
    re.I,
)

_BOUNDED_01_RE = re.compile(
    r"\b(AUROC|AUC|area under the (?:receiver[- ]operating[- ]characteristic )?curve|"
    r"C[- ]statistic|C[- ]index|concordance (?:statistic|index)|Harrell'?s C|Brier score)\b",
    re.I,
)

_BOUNDED_PROB_PCT_RE = re.compile(
    r"\b(sensitivity(?!\s+analys)|specificity|positive predictive value|\bPPV\b|negative predictive value|\bNPV\b|"
    r"accuracy|F1[- ]score|AUPRC|area under the precision[- ]recall)\b",
    re.I,
)

# Unbounded / non-[0,1] metrics that frequently share diagnostic or prognostic performance tables!
_UNBOUNDED_METRIC_EXEMPT_RE = re.compile(
    r"(?:\bD\s+statistic\b|(?:^|\|\s*)D(?:\s*\||$)|\bRoyston\b|\bSauerbrei\b|\bR2D\b|\bTau2\b|\bI2\b|"
    r"\bslope\b|\bintercept\b|calibration[- ]in[- ]the[- ]large|\bO/E\b|\bE/O\b|"
    r"observed\s*/\s*expected|observed[- ]to[- ]expected|observed\s+(?:\d+\s*day\s+)?.*?\brisk\b|"
    r"pairwise\s+comparison|difference|diff\b|change|delta|Δ|improvement|net\s+reclassification|"
    r"\bNRI\b|\bIDI\b|likelihood\s+ratio|\bLR[+-]\b|\bSe:\s*[+-]|\bSp:\s*[+-]|"
    r"insulin\s+sensitivity|\biAUC\b|(?:^|[\s(|:/])(?:β|beta)\s*(?:\(|\[|\||$)|"
    r"hazard\s+ratio|odds\s+ratio|risk\s+ratio|relative\s+risk|\ba?HR\b|\ba?OR\b|\ba?RR\b)",
    re.I,
)

_RATIO_METRIC_RE = re.compile(
    r"\b(hazard ratio|odds ratio|risk ratio|relative risk|rate ratio|\ba?HR\b|\bsHR\b|\ba?OR\b|\ba?RR\b|\bIRR\b)\b",
    re.I,
)

# Prose directional cues where authors state a positive magnitude (`declined by 13.3%` or `a 1.08% (...) decline`)
# alongside a negative-signed confidence interval (`95% CI -24.1% to -4.0%`).
_DOWNWARD_PROSE_RE = re.compile(
    r"\b(?:declin\w*|decreas\w*|reduc\w*|drop\w*|fell|fall\w*|lower\w*|loss|lost|worsen\w*|attenuat\w*|shrink\w*|shrunk|contract\w*|deficit|shortfall)\b",
    re.I,
)

_IQR_NON_CI_RE = re.compile(
    r"\b(IQR|interquartile|25th|75th|percentile|quartiles?|median\s*\(|range|min[- ]max|"
    r"minimum|maximum|\bSD\b|standard deviation|mean\s*\(SD\))\b",
    re.I,
)

_FRAC_PCT_RE = re.compile(
    r"(?<![A-Za-z0-9_./\-])(?P<k>\d{1,3}(?:,\d{3})+|\d{1,7})\s*(?:/|\s+of\s+)\s*"
    r"(?P<N>\d{1,3}(?:,\d{3})+|\d{2,7})(?:\s+[A-Za-z\-]+){0,3}\s*[\(\[]\s*"
    r"(?P<p>\d{1,3}(?:\.\d+)?)\s*(?P<pct_sym>%?)\s*[\)\]]",
    re.I,
)

_WEIGHTED_KM_EXEMPT_RE = re.compile(
    r"\b(weighted|survey|NHANES|Kaplan[- ]Meier|cumulative|person[- ]years|age[- ]standardized|"
    r"age[- ]adjusted|standardized|pooled|meta[- ]analy|median|IQR|9[059]%\s*CI|per\s+1,?000)\b",
    re.I,
)


def _count_dec(num_s: str) -> int:
    s = num_s.strip().lstrip("+-")
    return len(s.split(".")[1]) if "." in s else 0


def _check_log_symmetry_envelope(est: float, d_e: int, lo: float, d_l: int, hi: float, d_h: int) -> tuple[bool, float]:
    ue = 0.5 * (10.0 ** (-d_e))
    ul = 0.5 * (10.0 ** (-d_l))
    uh = 0.5 * (10.0 ** (-d_h))
    best_dev = 999.0
    best_ratio = 1.0
    for se in (-ue, 0.0, ue):
        for sl in (-ul, 0.0, ul):
            for sh in (-uh, 0.0, uh):
                e2, l2, h2 = est + se, lo + sl, hi + sh
                if l2 <= 0 or e2 <= l2 or h2 <= e2:
                    continue
                arm_lo = math.log(e2) - math.log(l2)
                arm_hi = math.log(h2) - math.log(e2)
                if arm_lo <= 1e-6:
                    continue
                r = arm_hi / arm_lo
                dev = abs(math.log(r))
                if dev < best_dev:
                    best_dev = dev
                    best_ratio = r
    is_asym = (best_ratio > 2.25 or best_ratio < 0.44) and best_dev < 900
    return is_asym, round(best_ratio, 3)


def audit_segments(
    file_path: str,
    segments: list[TextSegment],
    mode: str = "standard",
) -> tuple[list[DocFinding], dict[str, int]]:
    findings: list[DocFinding] = []
    stats = {
        "segments_inspected": len(segments),
        "ci_triples_verified": 0,
        "bounded_metrics_verified": 0,
        "ratio_symmetries_verified": 0,
        "proportions_verified": 0,
    }
    seen_keys: set[tuple[str, str]] = set()

    def _emit(f: DocFinding, dedup_token: str) -> None:
        k = (f.rule_id, dedup_token)
        if k not in seen_keys:
            seen_keys.add(k)
            findings.append(f)

    for seg in segments:
        text = normalize_medical_typography(seg.text)
        hdr = normalize_medical_typography(seg.header_context)
        stub = normalize_medical_typography(seg.row_stub)
        meta_ctx = f"{hdr} | Row: {stub}".strip(" |")

        # 0. Check glued-dot malformed upper bound like `0.330 (0.226 to.0483)`
        for gm in _GLUED_DOT_CI_RE.finditer(text):
            est, lo, hi = float(gm.group("est")), float(gm.group("lo")), float("0" + gm.group("hi"))
            if lo > hi or est > hi:
                _emit(
                    DocFinding(
                        rule_id="DOC-STAT-001",
                        severity="CRITICAL",
                        priority="P0",
                        certainty="DETERMINISTIC",
                        confidence=0.99,
                        title="Confidence interval decimal shift / inverted bound",
                        message=f"Malformed interval `{gm.group(0)}`: upper bound `{hi}` < lower bound `{lo}` (likely misplaced decimal point).",
                        file=file_path,
                        location=seg.location,
                        evidence={"matched": gm.group(0), "est": est, "lo": lo, "hi": hi, "context": f"{meta_ctx} :: {text[:160]}"},
                    ),
                    gm.group(0),
                )

        # 1. Scan all standard `est (lo sep hi)` decimal intervals
        for m in _DEC_INTERVAL_RE.finditer(text):
            s_est, s_lo, s_hi = m.group("est"), m.group("lo"), m.group("hi")
            if s_hi.startswith("."):
                s_hi = "0" + s_hi
            elif s_hi.startswith("-."):
                s_hi = "-0" + s_hi[1:]
            sep = m.group("sep")
            ci_lbl = m.group("ci_lbl")

            if sep == "-" and (s_lo.startswith("-") or s_hi.startswith("-")) and not ci_lbl:
                continue

            d_e, d_l, d_h = _count_dec(s_est), _count_dec(s_lo), _count_dec(s_hi)
            if d_l != d_h or abs(d_e - d_l) > 1 or d_l == 0 or d_l > 4:
                continue

            est, lo, hi = float(s_est), float(s_lo), float(s_hi)
            has_pct = bool(m.group("est_pct") or m.group("lo_pct") or m.group("hi_pct"))
            local_pre = text[max(0, m.start() - 80) : m.start()]
            local_post = text[m.end() : min(len(text), m.end() + 40)]
            full_ctx = f"{meta_ctx} :: {local_pre}"

            # Guard against threshold labels (`<7.4%`) and cross-column p-values (`p=0.001 (-0.32, -0.06)`)!
            pre_char = text[m.start() - 1] if m.start() > 0 else ""
            if (
                pre_char in ("<", ">", "≤", "≥", "=")
                or re.search(r"\b(?:p|p[- ]value)\s*[=<>≤≥:]\s*$", local_pre, re.I)
                or (m.group("est_pct") and not m.group("lo_pct") and not ci_lbl and abs(est - (lo + hi) / 2.0) > 25.0)
            ):
                continue

            if "," in sep and not (ci_lbl or re.search(r"\b(9[059](?:\.\d+)?%\s*(?:CI|CrI|UI)s?|confidence intervals?)\b", full_ctx, re.I) or re.search(r"^[,;\s]*p(?:[- ]value)?\s*[=<]", local_post, re.I)):
                continue

            is_iqr = bool(_IQR_NON_CI_RE.search(local_pre) or (not ci_lbl and _IQR_NON_CI_RE.search(meta_ctx) and not re.search(r"9[059](?:\.\d+)?%\s*(?:CI|CrI|UI)s?", meta_ctx, re.I)))
            is_ci = bool(
                ci_lbl
                or re.search(
                    r"\b(9[059](?:\.\d+)?%\s*(?:CI|CrI|UI)s?|confidence intervals?|AUROC|AUC|C[- ]statistic|C[- ]index|"
                    r"hazard ratio|odds ratio|risk ratio|relative risk|\bHR\b|\bOR\b|\bRR\b|"
                    r"sensitivity|specificity|\bPPV\b|\bNPV\b|Brier)|\b(?:Se|Sp):",
                    full_ctx,
                    re.I,
                )
            )
            if not is_ci or is_iqr:
                continue

            stats["ci_triples_verified"] += 1
            tol = 0.52 * (10.0 ** (-min(d_e, d_l, d_h))) + 1e-9

            # Determine active metric zone early so directional prose & ratio checks share exact column/clause context
            clause_pre = re.split(r"(?:;|,\s*(?:whereas|while|and)\b)", local_pre)[-1]
            zone = clause_pre[-60:] if re.search(r"[A-Za-z]{2,}", clause_pre[-60:]) else f"{stub} | {hdr}"
            check_zone = f"{stub} | {hdr} | {clause_pre[-60:]}"
            check_zone_no_ci = re.sub(r"9[059](?:\.\d+)?%\s*(?:CI|CrI|UI)?", "", check_zone, flags=re.I)

            # Rule DOC-STAT-001: Inverted CI (`lo > hi`) or Point Outside `[lo, hi]`
            if lo > hi + 1e-6:
                _emit(
                    DocFinding(
                        rule_id="DOC-STAT-001",
                        severity="CRITICAL",
                        priority="P0",
                        certainty="DETERMINISTIC",
                        confidence=0.99,
                        title="Inverted confidence interval bounds (lower > upper)",
                        message=f"Interval `{m.group(0)}` has lower bound ({lo}) strictly greater than upper bound ({hi}).",
                        file=file_path,
                        location=seg.location,
                        evidence={"matched": m.group(0), "est": est, "lo": lo, "hi": hi, "context": f"{meta_ctx} :: {text[:160]}"},
                    ),
                    m.group(0),
                )
                continue

            if est < lo - tol or est > hi + tol:
                # Guard unsigned downward magnitude in prose (`declined by 13.3% (95% CI -24.1% to -4.0%)`
                # or `a 1.08% (95% CI -1.21% to -0.95%) annual decline`) when `-est` lies inside `[lo, hi]`
                # and the metric is NOT a strictly positive ratio (`HR`/`OR`/`RR`/`IRR`).
                if (
                    est > 0.0
                    and lo < hi < 0.0
                    and (lo - tol <= -est <= hi + tol)
                    and not _RATIO_METRIC_RE.search(check_zone)
                ):
                    sent_pre = text[max(0, m.start() - 220) : m.start()].rsplit(". ", 1)[-1]
                    sent_post = text[m.end() : min(len(text), m.end() + 80)].split(". ", 1)[0]
                    if _DOWNWARD_PROSE_RE.search(f"{sent_pre} {sent_post}"):
                        continue

                # Special diagnostic note when HR/OR > 1 is paired with raw log-scale bounds `ln(est) ≈ (lo+hi)/2`!
                unexp_hint = ""
                if est > 0.2 and abs(math.log(est) - 0.5 * (lo + hi)) <= 0.15 and _RATIO_METRIC_RE.search(full_ctx):
                    unexp_hint = " (point estimate is exponentiated exp(beta), whereas bounds match raw un-exponentiated log-scale beta +- 1.96*SE!)"
                _emit(
                    DocFinding(
                        rule_id="DOC-STAT-001",
                        severity="CRITICAL",
                        priority="P0",
                        certainty="DETERMINISTIC",
                        confidence=0.98,
                        title="Point estimate lies strictly outside its own confidence interval",
                        message=f"Point estimate {est} lies outside [{lo}, {hi}] beyond rounding tolerance ({tol:.4f}){unexp_hint}.",
                        file=file_path,
                        location=seg.location,
                        evidence={"matched": m.group(0), "est": est, "lo": lo, "hi": hi, "context": f"{meta_ctx} :: {text[:160]}"},
                    ),
                    m.group(0),
                )
                continue

            # Rule DOC-STAT-005: Signed Difference CI Strictly Crosses Zero Yet Reports Extreme `P < 0.005` (Dropped Minus Sign!)
            if lo < -1e-6 and hi > 1e-6 and abs(est) > 1.0 and min(abs(lo), abs(hi)) >= 0.15 * abs(est):
                if _EXTREME_P_AFTER_RE.search(local_post):
                    _emit(
                        DocFinding(
                            rule_id="DOC-STAT-005",
                            severity="CRITICAL",
                            priority="P0",
                            certainty="DETERMINISTIC",
                            confidence=0.96,
                            title="Zero-crossing 95% CI contradicts extreme P < 0.005 (dropped minus sign)",
                            message=f"Difference `{m.group(0)}` straddles zero [{lo}, {hi}] (implying P > 0.05) yet immediately reports `{local_post.strip()[:25]}` (check dropped minus sign on `{hi}` or `{lo}`).",
                            file=file_path,
                            location=seg.location,
                            evidence={"matched": m.group(0), "est": est, "lo": lo, "hi": hi, "p_clause": local_post.strip()[:30], "context": f"{meta_ctx} :: {text[:160]}"},
                        ),
                        m.group(0),
                    )

            # Rule DOC-STAT-002: Bounded `[0, 1]` / `[0%, 100%]` Metrics (Exempting Royston D, Calibration Slope, O/E, Observed Risk, Pairwise Diffs!)
            if not _UNBOUNDED_METRIC_EXEMPT_RE.search(check_zone):
                if _BOUNDED_01_RE.search(zone) and not has_pct and est <= 1.35:
                    stats["bounded_metrics_verified"] += 1
                    if hi > 1.00001 or lo < -0.00001 or est > 1.00001:
                        _emit(
                            DocFinding(
                                rule_id="DOC-STAT-002",
                                severity="CRITICAL",
                                priority="P0",
                                certainty="DETERMINISTIC",
                                confidence=0.97,
                                title="Bounded [0, 1] clinical discrimination/probability metric exceeds [0, 1]",
                                message=f"Bounded [0, 1] metric `{m.group(0)}` violates [0, 1] domain: [{lo}, {hi}].",
                                file=file_path,
                                location=seg.location,
                                evidence={"matched": m.group(0), "est": est, "lo": lo, "hi": hi, "context": f"{meta_ctx} :: {text[:160]}"},
                            ),
                            m.group(0),
                        )
                elif _BOUNDED_PROB_PCT_RE.search(zone):
                    stats["bounded_metrics_verified"] += 1
                    if not has_pct and est <= 1.35 and lo <= 1.35 and "%" not in check_zone_no_ci:
                        if hi > 1.00001 or lo < -0.00001 or est > 1.00001:
                            _emit(
                                DocFinding(
                                    rule_id="DOC-STAT-002",
                                    severity="CRITICAL",
                                    priority="P0",
                                    certainty="DETERMINISTIC",
                                    confidence=0.97,
                                    title="Bounded [0, 1] probability metric exceeds 1.0",
                                    message=f"Bounded probability metric `{m.group(0)}` exceeds [0, 1]: [{lo}, {hi}].",
                                    file=file_path,
                                    location=seg.location,
                                    evidence={"matched": m.group(0), "est": est, "lo": lo, "hi": hi, "context": f"{meta_ctx} :: {text[:160]}"},
                                ),
                                m.group(0),
                            )
                    elif has_pct or est > 1.5:
                        if hi > 100.001 or lo < -0.001 or est > 100.001:
                            _emit(
                                DocFinding(
                                    rule_id="DOC-STAT-002",
                                    severity="CRITICAL",
                                    priority="P0",
                                    certainty="DETERMINISTIC",
                                    confidence=0.97,
                                    title="Bounded [0%, 100%] percentage metric exceeds 100%",
                                    message=f"Bounded percentage metric `{m.group(0)}` exceeds 100%: [{lo}%, {hi}%].",
                                    file=file_path,
                                    location=seg.location,
                                    evidence={"matched": m.group(0), "est": est, "lo": lo, "hi": hi, "context": f"{meta_ctx} :: {text[:160]}"},
                                ),
                                m.group(0),
                            )

            # Rule DOC-STAT-003: Multiplicative Ratio (`HR`, `OR`, `RR`, `IRR`) Log-Scale Symmetry
            if _RATIO_METRIC_RE.search(check_zone) and not re.search(
                r"\b(likelihood ratio|O/E|E/O|difference|slope|AUROC|AUC|C[- ]statistic|sensitivity|specificity)\b",
                check_zone,
                re.I,
            ):
                if 0.15 <= lo < est < hi <= 50.0 and (hi - lo) >= 0.16 and not has_pct:
                    stats["ratio_symmetries_verified"] += 1
                    is_asym, best_r = _check_log_symmetry_envelope(est, d_e, lo, d_l, hi, d_h)
                    if is_asym:
                        _emit(
                            DocFinding(
                                rule_id="DOC-STAT-003",
                                severity="HIGH",
                                priority="P1",
                                certainty="HIGH_CONFIDENCE",
                                confidence=0.88,
                                title="Multiplicative ratio (HR/OR/RR) 95% CI violates log-scale symmetry",
                                message=f"Ratio `{m.group(0)}` exhibits {best_r}x log-arm asymmetry even after rounding allowance (check transposed or mistyped CI digit).",
                                file=file_path,
                                location=seg.location,
                                evidence={"matched": m.group(0), "est": est, "lo": lo, "hi": hi, "log_arm_ratio": best_r, "context": f"{meta_ctx} :: {text[:160]}"},
                            ),
                            m.group(0),
                        )

        # 2. Rule DOC-STAT-004: Self-Contained Integer Fraction & Percentage Arithmetic (`k/N (p%)`)
        pct_in_ctx = bool(re.search(r"(?:%|percent)", meta_ctx, re.I))
        for m in _FRAC_PCT_RE.finditer(text):
            if not (m.group("pct_sym") or pct_in_ctx):
                continue
            k = int(m.group("k").replace(",", ""))
            N = int(m.group("N").replace(",", ""))
            s_p = m.group("p")
            p = float(s_p)
            d_p = _count_dec(s_p)
            if N < 25 or k > N or p > 100.0:
                continue
            if 1990 <= k <= 2030 and 1990 <= N <= 2030:
                continue
            win = f"{meta_ctx} :: {text[max(0, m.start() - 60) : min(len(text), m.end() + 60)]}"
            if _WEIGHTED_KM_EXEMPT_RE.search(win):
                continue
            stats["proportions_verified"] += 1
            true_pct = (k * 100.0) / N
            max_tol = max(0.80, 0.55 * (10.0 ** (-d_p)) + (50.0 / N) + 0.15)
            diff = abs(true_pct - p)
            if diff > max_tol:
                is_severe = diff >= 2.0
                _emit(
                    DocFinding(
                        rule_id="DOC-STAT-004",
                        severity="CRITICAL" if is_severe else "HIGH",
                        priority="P0" if is_severe else "P1",
                        certainty="DETERMINISTIC" if is_severe else "HIGH_CONFIDENCE",
                        confidence=0.97 if is_severe else 0.86,
                        title="Integer count / denominator contradicts reported percentage",
                        message=f"Reported `{m.group(0)}` ({p}%), whereas exact {k}/{N} = {true_pct:.2f}% (discrepancy = {diff:.2f} percentage points).",
                        file=file_path,
                        location=seg.location,
                        evidence={"matched": m.group(0), "k": k, "N": N, "reported_pct": p, "exact_pct": round(true_pct, 3), "diff_pp": round(diff, 3), "context": win[:180]},
                    ),
                    m.group(0),
                )

    recalc_findings, n_recalc = audit_inline_test_statistics(
        file_path,
        segments,
        doc_finding_cls=DocFinding,
    )
    stats["test_stats_verified"] = n_recalc
    for rf in recalc_findings:
        if mode == "fast-gate" and rf.certainty != "DETERMINISTIC":
            continue
        findings.append(rf)

    return findings, stats
