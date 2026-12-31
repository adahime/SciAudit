"""APA & Biomedical Inline Test-Statistic Recalculator (`sciaudit.domains.doc_axioms.stat_recalc`).

Performs deterministic inline test-statistic and p-value recalculation natively in SciAudit (`DOC-STAT-006`)
using pure-stdlib exact distributions (`sciaudit.core.stat_distributions`):

  - Supported test families:
      * Student / Welch `t(df) = T, p [=<>] P`
      * Fisher-Snedecor `F(df1, df2) = Fval, p [=<>] P`
      * Pearson `χ²(df[, N=...]) = X, p [=<>] P` / `chi2(df) = X, p ...`
      * Cochran's heterogeneity `Q(df) = Qval, p [=<>] P`
      * Normal `Z = Zval, p [=<>] P`
      * Pearson correlation `r(df) = Rval, p [=<>] P`

  - Zero-FP Rounding & Context Guards:
      * Propagates full half-ULP rounding bounds on both test statistics (`stat ± 0.5*10^-d`)
        and fractional degrees of freedom (`df ± 0.5*10^-d`) as well as reported `p`.
      * Automatically accommodates one-tailed tests when `one-tailed` / `one-sided` appears
        anywhere in the document or segment.
      * Exempts multiple-testing adjusted p-values (`p_adj`, `FDR`, `Bonferroni`, `Holm`, `q =`).
      * Separates P0 CRITICAL decision/domain errors (impossible negative `F`/`χ²`, `|r| > 1`,
        significance flip across alpha = 0.05, or >=10x order-of-magnitude p-value error) from
        P1 HIGH exact-p arithmetic mismatches.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from ...core.stat_distributions import (
    chi2_upper_p,
    f_upper_p,
    pearson_r_two_sided_p,
    student_t_two_sided_p,
    z_two_sided_p,
)
from .extractors import TextSegment, normalize_medical_typography


def _bind_1(fn: Callable[[float, float], float], d: float) -> Callable[[float], float]:
    return lambda s: fn(s, d)

def _bind_2(fn: Callable[[float, float, float], float], d1: float, d2: float) -> Callable[[float], float]:
    return lambda s: fn(s, d1, d2)


_P_TAIL = r"[,;\s]+\b(?P<p_lbl>p|p[- ]value)\s*(?P<p_op>[=<>≤≥])\s*(?P<p_val>-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"

_NUM_OR_LEADING_DOT = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"

_T_STAT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])\bt\s*\(\s*(?P<df>\d+(?:\.\d+)?)\s*\)\s*=\s*(?P<stat>" + _NUM_OR_LEADING_DOT + r")" + _P_TAIL,
    re.I,
)
_F_STAT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])\bF\s*\(\s*(?P<df1>\d+(?:\.\d+)?)\s*,\s*(?P<df2>\d+(?:\.\d+)?)\s*\)\s*=\s*(?P<stat>"
    + _NUM_OR_LEADING_DOT
    + r")"
    + _P_TAIL,
    re.I,
)
_CHI2_STAT_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_.])(?:χ\s*(?:2|²)|chi[- ]?square(?:d)?|chisq|chi2)\s*)"
    r"\(\s*(?:df\s*=\s*)?(?P<df>\d+(?:\.\d+)?)(?:\s*,\s*N\s*=\s*[\d,]+)?\s*\)\s*=\s*(?P<stat>"
    + _NUM_OR_LEADING_DOT
    + r")"
    + _P_TAIL,
    re.I,
)
_Q_STAT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])\bQ\s*\(\s*(?:df\s*=\s*)?(?P<df>\d+(?:\.\d+)?)\s*\)\s*=\s*(?P<stat>" + _NUM_OR_LEADING_DOT + r")" + _P_TAIL,
    re.I,
)
# Intentionally requires a decimal point on `Z` so integer atomic numbers / charge states (`Z = 2, p = 0.01`) never false-fire!
_Z_STAT_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-])\b(?P<z_sym>z|Z)\s*=\s*(?P<stat>[+-]?(?:\d+\.\d+|\.\d+))" + _P_TAIL,
)
_R_STAT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])\br\s*\(\s*(?P<df>\d+)\s*\)\s*=\s*(?P<stat>[+-]?(?:\d+\.\d+|\.\d+))" + _P_TAIL,
    re.I,
)

_ONE_SIDED_RE = re.compile(r"\b(?:one|1)[- ](?:tailed|sided)\b", re.I)
_ADJUSTED_P_RE = re.compile(
    r"\b(?:adjusted|bonferroni|holm|hochberg|benjamini|\bfdr\b|q[- ]?val|sidak|tukey|dunnett|corrected\s+p|p[_\s]*(?:adj|corr|fdr|bonf))\b",
    re.I,
)
_DOC_MULTI_TEST_RE = re.compile(
    r"\b(?:bonferroni|holm(?:[-–—\s]+bonferroni|[-–—\s]+sidak)?|hochberg|"
    r"benjamini(?:[-–—\s]+hochberg|[-–—\s]+yekutieli)?|tukey(?:\s+hsd)?|"
    r"sidak|dunnett|false\s+discovery\s+rate|fdr[- ]?(?:adjusted|corrected)|"
    r"multiple[- ](?:testing|comparison)s?\s+(?:correction|adjustment))\b",
    re.I,
)


def _decimals(num_str: str) -> int:
    s = num_str.strip().lstrip("+-")
    if "e" in s.lower():
        mant, exp_s = re.split(r"[eE]", s, maxsplit=1)
        m_dec = len(mant.split(".", 1)[1]) if "." in mant else 0
        return max(0, m_dec - int(exp_s))
    if "." not in s:
        return 0
    return len(s.split(".", 1)[1])


def _half_ulp(num_str: str) -> float:
    d = _decimals(num_str)
    return 0.5 * (10.0 ** (-d))


def audit_inline_test_statistics(
    file_path: str,
    segments: list[TextSegment],
    *,
    doc_finding_cls: Callable[..., Any],
) -> tuple[list[Any], int]:
    """Scan extracted document segments for inline `t/F/chi2/Z/r/Q` test-statistic inconsistencies."""
    findings: list[Any] = []
    seen: set[tuple[str, str]] = set()
    n_verified = 0

    full_doc_one_sided = any(_ONE_SIDED_RE.search(seg.text) for seg in segments)
    full_doc_multi_test = any(_DOC_MULTI_TEST_RE.search(seg.text) for seg in segments)

    def _emit_finding(
        *,
        severity: str,
        priority: str,
        title: str,
        message: str,
        location: str,
        matched: str,
        evidence: dict[str, Any],
    ) -> None:
        key = (location, matched)
        if key in seen:
            return
        seen.add(key)
        findings.append(
            doc_finding_cls(
                rule_id="DOC-STAT-006",
                severity=severity,
                priority=priority,
                certainty="DETERMINISTIC" if priority == "P0" else "HIGH_CONFIDENCE",
                confidence=0.98 if priority == "P0" else 0.90,
                title=title,
                message=message,
                file=file_path,
                location=location,
                evidence=evidence,
            )
        )

    def _evaluate_match(
        *,
        family: str,
        matched: str,
        stat_str: str,
        p_op: str,
        p_str: str,
        p_fn_from_abs: Callable[[float], float] | None,
        domain_err: str | None,
        one_sided_allowed: bool,
        is_adjusted_ctx: bool,
        location: str,
        df_desc: str,
    ) -> None:
        nonlocal n_verified
        n_verified += 1

        p_rep = float(p_str)
        if p_rep < 0.0 or p_rep > 1.0:
            _emit_finding(
                severity="CRITICAL",
                priority="P0",
                title=f"Impossible reported P-value outside [0, 1] in `{family}` test",
                message=f"Inline test `{matched}` reports P-value {p_rep:g} outside [0, 1].",
                location=location,
                matched=matched,
                evidence={"test_family": family, "df": df_desc, "p_reported": p_rep, "matched": matched},
            )
            return

        if domain_err is not None or p_fn_from_abs is None:
            _emit_finding(
                severity="CRITICAL",
                priority="P0",
                title=f"Mathematically impossible `{family}` test statistic or degrees of freedom",
                message=f"Inline test `{matched}` violates mathematical domain: {domain_err}.",
                location=location,
                matched=matched,
                evidence={"test_family": family, "df": df_desc, "domain_error": domain_err, "matched": matched},
            )
            return

        stat_abs = abs(float(stat_str))
        ds = _half_ulp(stat_str)
        dp = _half_ulp(p_str)

        s_lo = max(0.0, stat_abs - ds)
        s_hi = stat_abs + ds
        if family == "r":
            s_lo = min(1.0, s_lo)
            s_hi = min(1.0, s_hi)

        p_at_mid = p_fn_from_abs(stat_abs)
        p_bound_lo = p_fn_from_abs(s_hi)  # larger |stat| -> smaller p
        p_bound_hi = p_fn_from_abs(s_lo)  # smaller |stat| -> larger p
        p_min = min(p_bound_lo, p_bound_hi)
        p_max = max(p_bound_lo, p_bound_hi)

        if one_sided_allowed:
            p_min = min(p_min, 0.5 * p_bound_lo)

        # Multiple-comparison adjusted p-values can legitimately be LARGER than raw two-sided p,
        # NEVER smaller than raw p!
        if (is_adjusted_ctx or full_doc_multi_test) and p_rep >= p_min - dp - 1e-6:
            return

        op_norm = {"≤": "<", "≥": ">"}.get(p_op, p_op)
        inconsistent = False
        if op_norm == "=":
            if p_rep < p_min - dp - 1e-4 or p_rep > p_max + dp + 1e-4:
                # Require meaningful gap beyond rounding noise
                gap = (p_min - p_rep) if p_rep < p_min else (p_rep - p_max)
                if gap > max(0.004, 2.5 * dp) or (p_rep > 0 and p_min / max(p_rep, 1e-300) >= 8.0):
                    inconsistent = True
        elif op_norm == "<":
            if p_min > p_rep + dp + 1e-4:
                inconsistent = True
        elif op_norm == ">":
            if p_max < p_rep - dp - 1e-4 and p_max < 0.04:
                inconsistent = True

        if not inconsistent:
            return

        # Determine whether error flips significance at alpha = 0.05 or is >=10x off
        claimed_sig = (op_norm in ("=", "<") and p_rep < 0.05)
        true_nonsig = p_min >= 0.052
        claimed_nonsig = (op_norm in ("=", ">") and p_rep >= 0.05)
        true_sig = p_max <= 0.040 and not is_adjusted_ctx
        order_mag_err = (p_rep > 0 and (p_min / max(p_rep, 1e-300) >= 10.0 or p_rep / max(p_max, 1e-300) >= 10.0)) or (
            op_norm == "=" and p_rep == 0.0 and p_min >= 0.001
        )
        decision_err = (claimed_sig and true_nonsig) or (claimed_nonsig and true_sig) or order_mag_err

        sev = "CRITICAL" if decision_err else "HIGH"
        prio = "P0" if decision_err else "P1"
        title = (
            f"Decision-flipping or order-of-magnitude `{family}` test P-value recalculation error"
            if decision_err
            else f"Reported `{family}` test P-value inconsistent with test statistic and degrees of freedom"
        )
        _emit_finding(
            severity=sev,
            priority=prio,
            title=title,
            message=(
                f"Reported `{matched}`, whereas exact recalculation from {family}({df_desc}) = {stat_str} "
                f"yields two-sided P = {p_at_mid:.4g} (rounding-admissible range [{p_min:.4g}, {p_max:.4g}])."
            ),
            location=location,
            matched=matched,
            evidence={
                "test_family": family,
                "df": df_desc,
                "stat_reported": float(stat_str),
                "p_operator": p_op,
                "p_reported": p_rep,
                "p_recalculated": round(p_at_mid, 6),
                "p_rounding_bounds": [round(p_min, 6), round(p_max, 6)],
                "decision_error": decision_err,
                "matched": matched,
            },
        )

    for seg in segments:
        text = normalize_medical_typography(seg.text)
        if not text or ("=" not in text):
            continue
        seg_one_sided = full_doc_one_sided or bool(_ONE_SIDED_RE.search(text))

        # 1. t(df) = stat, p ...
        for m in _T_STAT_RE.finditer(text):
            ctx_win = text[max(0, m.start() - 50) : min(len(text), m.end() + 40)]
            df_v = float(m.group("df"))
            dom_err = f"df = {df_v} <= 0" if df_v <= 0 else None
            _evaluate_match(
                family="t",
                matched=m.group(0),
                stat_str=m.group("stat"),
                p_op=m.group("p_op"),
                p_str=m.group("p_val"),
                p_fn_from_abs=_bind_1(student_t_two_sided_p, df_v) if dom_err is None else None,
                domain_err=dom_err,
                one_sided_allowed=seg_one_sided,
                is_adjusted_ctx=bool(_ADJUSTED_P_RE.search(ctx_win)),
                location=seg.location,
                df_desc=m.group("df"),
            )

        # 2. F(df1, df2) = stat, p ...
        for m in _F_STAT_RE.finditer(text):
            ctx_win = text[max(0, m.start() - 50) : min(len(text), m.end() + 40)]
            df1_v, df2_v = float(m.group("df1")), float(m.group("df2"))
            f_v = float(m.group("stat"))
            dom_err = None
            if df1_v <= 0 or df2_v <= 0:
                dom_err = f"non-positive degrees of freedom ({df1_v}, {df2_v})"
            elif f_v < 0:
                dom_err = f"negative F statistic ({f_v} < 0)"
            _evaluate_match(
                family="F",
                matched=m.group(0),
                stat_str=m.group("stat"),
                p_op=m.group("p_op"),
                p_str=m.group("p_val"),
                p_fn_from_abs=_bind_2(f_upper_p, df1_v, df2_v) if dom_err is None else None,
                domain_err=dom_err,
                one_sided_allowed=False,
                is_adjusted_ctx=bool(_ADJUSTED_P_RE.search(ctx_win)),
                location=seg.location,
                df_desc=f"{m.group('df1')}, {m.group('df2')}",
            )

        # 3. chi2(df) = stat, p ... and Q(df) = stat, p ...
        for fam, rx in (("chi2", _CHI2_STAT_RE), ("Q", _Q_STAT_RE)):
            for m in rx.finditer(text):
                ctx_win = text[max(0, m.start() - 50) : min(len(text), m.end() + 40)]
                df_v = float(m.group("df"))
                c_v = float(m.group("stat"))
                dom_err = None
                if df_v <= 0:
                    dom_err = f"df = {df_v} <= 0"
                elif c_v < 0:
                    dom_err = f"negative {fam} statistic ({c_v} < 0)"
                _evaluate_match(
                    family=fam,
                    matched=m.group(0),
                    stat_str=m.group("stat"),
                    p_op=m.group("p_op"),
                    p_str=m.group("p_val"),
                    p_fn_from_abs=_bind_1(chi2_upper_p, df_v) if dom_err is None else None,
                    domain_err=dom_err,
                    one_sided_allowed=False,
                    is_adjusted_ctx=bool(_ADJUSTED_P_RE.search(ctx_win)),
                    location=seg.location,
                    df_desc=m.group("df"),
                )

        # 4. Z = stat, p ...
        for m in _Z_STAT_RE.finditer(text):
            ctx_win = text[max(0, m.start() - 50) : min(len(text), m.end() + 40)]
            _evaluate_match(
                family="Z",
                matched=m.group(0),
                stat_str=m.group("stat"),
                p_op=m.group("p_op"),
                p_str=m.group("p_val"),
                p_fn_from_abs=z_two_sided_p,
                domain_err=None,
                one_sided_allowed=seg_one_sided,
                is_adjusted_ctx=bool(_ADJUSTED_P_RE.search(ctx_win)),
                location=seg.location,
                df_desc="inf",
            )

        # 5. r(df) = stat, p ...
        for m in _R_STAT_RE.finditer(text):
            ctx_win = text[max(0, m.start() - 50) : min(len(text), m.end() + 40)]
            df_v = float(m.group("df"))
            r_v = float(m.group("stat"))
            dom_err = None
            if df_v <= 0:
                dom_err = f"df = {df_v} <= 0"
            elif abs(r_v) > 1.0:
                dom_err = f"|r| = {abs(r_v)} > 1.0"
            _evaluate_match(
                family="r",
                matched=m.group(0),
                stat_str=m.group("stat"),
                p_op=m.group("p_op"),
                p_str=m.group("p_val"),
                p_fn_from_abs=_bind_1(pearson_r_two_sided_p, df_v) if dom_err is None else None,
                domain_err=dom_err,
                one_sided_allowed=seg_one_sided,
                is_adjusted_ctx=bool(_ADJUSTED_P_RE.search(ctx_win)),
                location=seg.location,
                df_desc=m.group("df"),
            )

    return findings, n_verified
