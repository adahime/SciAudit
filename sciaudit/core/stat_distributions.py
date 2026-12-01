"""Exact Pure-Stdlib Statistical Tail Distributions (`sciaudit.core.stat_distributions`).

Implements machine-precision (~1e-14) cumulative tail probabilities for
Student's `t`, Fisher-Snedecor `F`, Pearson `chi-square`, Cochran's `Q`,
normal `Z`, and Pearson correlation `r` using ONLY Python's built-in `math`
module (`lgamma`, `erfc`, Modified Lentz continued fractions for regularized
incomplete beta $I_x(a, b)$ and upper incomplete gamma $Q(a, x)$) — zero `scipy`.
"""

from __future__ import annotations

import math

_EPS = 3.0e-14
_FPMIN = 1.0e-300
_MAX_ITER = 250


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta via Modified Lentz's method."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function $I_x(a, b)$ for $a > 0, b > 0, x \\in [0, 1]$."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta shape parameters must be positive.")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt) if log_bt > -740.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def reg_upper_gamma(a: float, x: float) -> float:
    """Regularized upper incomplete gamma $Q(a, x) = \\Gamma(a, x) / \\Gamma(a)$."""
    if a <= 0.0:
        raise ValueError("Gamma shape parameter `a` must be positive.")
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        # Series representation for P(a, x), return 1 - P(a, x)
        ap = a
        total = 1.0 / a
        term = total
        for _ in range(_MAX_ITER):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * _EPS:
                break
        log_pref = -x + a * math.log(x) - math.lgamma(a)
        p_lower = total * (math.exp(log_pref) if log_pref > -740.0 else 0.0)
        return max(0.0, min(1.0, 1.0 - p_lower))

    # Lentz continued fraction for Q(a, x) directly when x >= a + 1
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / (b if abs(b) >= _FPMIN else _FPMIN)
    h = d
    for i in range(1, _MAX_ITER + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = b + an / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if log_pref <= -740.0:
        return 0.0
    return max(0.0, min(1.0, math.exp(log_pref) * h))


def z_two_sided_p(z_val: float) -> float:
    """Two-sided standard normal tail probability $2 \\Phi(-|z|)$."""
    return max(0.0, min(1.0, math.erfc(abs(z_val) / math.sqrt(2.0))))


def chi2_upper_p(chi2_val: float, df: float) -> float:
    """Upper tail probability for $\\chi^2(\\text{df})$ or Cochran's $Q(\\text{df})$."""
    if df <= 0.0:
        raise ValueError("df must be positive")
    if chi2_val <= 0.0:
        return 1.0
    return reg_upper_gamma(0.5 * df, 0.5 * chi2_val)


def student_t_two_sided_p(t_val: float, df: float) -> float:
    """Exact two-sided Student's $t(\\text{df})$ tail probability (supports fractional Welch df)."""
    if df <= 0.0:
        raise ValueError("df must be positive")
    if t_val == 0.0:
        return 1.0
    x = df / (df + t_val * t_val)
    return reg_incomplete_beta(0.5 * df, 0.5, x)


def f_upper_p(f_val: float, df1: float, df2: float) -> float:
    """Exact upper-tail Fisher-Snedecor $F(\\text{df}_1, \\text{df}_2)$ probability."""
    if df1 <= 0.0 or df2 <= 0.0:
        raise ValueError("df1 and df2 must be positive")
    if f_val <= 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f_val)
    return reg_incomplete_beta(0.5 * df2, 0.5 * df1, x)


def pearson_r_two_sided_p(r_val: float, df: float) -> float:
    """Exact two-sided p-value for Pearson correlation $r$ with $\\text{df} = N - 2$."""
    if df <= 0.0:
        raise ValueError("df must be positive")
    ar = abs(r_val)
    if ar >= 1.0:
        return 0.0
    if ar == 0.0:
        return 1.0
    t_equiv = ar * math.sqrt(df / (1.0 - ar * ar))
    return student_t_two_sided_p(t_equiv, df)
