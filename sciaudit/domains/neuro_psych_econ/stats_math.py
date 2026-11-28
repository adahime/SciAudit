"""Modular domain submodule `neuro_psych_econ.stats_math` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Sequence
import numpy as np
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, DomainCheckContext, TableData
from functools import partial
from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
    count_delims_outside_quotes as _count_delims_outside_quotes,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    parse_r_statements as _ast_parse_r_statements,
    raw_cell as _ast_raw_cell,
    split_r_comment as _split_r_comment,
    stem_key as _ast_stem_key,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Any,
    math,
)


# =============================================================================
# 3. Pure-Stdlib Special Functions (Incomplete Beta & Gamma) + GRIM / GRIMMER
# =============================================================================

def _betacf(a: float, b: float, x: float) -> float:
    """Evaluates continued fraction for regularized incomplete beta via modified Lentz's method."""
    maxit = 500
    eps = 1e-14
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, maxit + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) using pure Python stdlib."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"betainc_reg requires a > 0, b > 0; got a={a}, b={b}")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if log_bt < -745.0:
        bt = 0.0
    else:
        bt = math.exp(log_bt)

    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, val))


def gammaincc_reg(a: float, x: float) -> float:
    """Upper regularized incomplete gamma function Q(a, x) = 1 - P(a, x) in pure stdlib."""
    if a <= 0.0:
        raise ValueError(f"gammaincc_reg requires a > 0; got a={a}")
    if x <= 0.0:
        return 1.0

    eps = 1e-14
    fpmin = 1e-300
    maxit = 1000
    gln = math.lgamma(a)

    if x < a + 1.0:
        # Series representation for P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(maxit):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        log_fac = -x + a * math.log(x) - gln
        p_val = 0.0 if log_fac < -745.0 else total * math.exp(log_fac)
        return min(1.0, max(0.0, 1.0 - p_val))

    # Modified Lentz continued fraction for Q(a, x)
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) >= fpmin else 1.0 / fpmin
    h = d
    for i in range(1, maxit + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    log_fac = -x + a * math.log(x) - gln
    q_val = 0.0 if log_fac < -745.0 else h * math.exp(log_fac)
    return min(1.0, max(0.0, q_val))


def pvalue_from_t(t_val: float, df: float) -> float:
    """Exact two-tailed p-value from Student's t statistic and df > 0."""
    if df <= 0.0 or not math.isfinite(t_val):
        return float("nan")
    t2 = t_val * t_val
    x = df / (df + t2)
    return betainc_reg(0.5 * df, 0.5, x)


def pvalue_from_f(f_val: float, df1: float, df2: float) -> float:
    """Exact upper-tail p-value from Snedecor's F statistic and df1, df2 > 0."""
    if df1 <= 0.0 or df2 <= 0.0 or f_val < 0.0 or not math.isfinite(f_val):
        return float("nan")
    if f_val == 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f_val)
    return betainc_reg(0.5 * df2, 0.5 * df1, x)


def pvalue_from_chi2(chi2_val: float, df: float) -> float:
    """Exact upper-tail p-value from chi-squared statistic and df > 0."""
    if df <= 0.0 or chi2_val < 0.0 or not math.isfinite(chi2_val):
        return float("nan")
    if chi2_val == 0.0:
        return 1.0
    return gammaincc_reg(0.5 * df, 0.5 * chi2_val)


def pvalue_from_r(r_val: float, df: float) -> float:
    """Exact two-tailed p-value from Pearson r and df = N - 2 > 0."""
    if df <= 0.0 or not math.isfinite(r_val) or abs(r_val) > 1.0:
        return float("nan")
    ar = abs(r_val)
    if ar >= 1.0:
        return 0.0
    t_val = ar * math.sqrt(df / (1.0 - ar * ar))
    return pvalue_from_t(t_val, df)


def pvalue_from_z(z_val: float) -> float:
    """Exact two-tailed p-value from standard normal z statistic."""
    if not math.isfinite(z_val):
        return float("nan")
    return math.erfc(abs(z_val) / math.sqrt(2.0))


def grim_check(mean_val: float, n: int, decimals: int) -> tuple[bool, dict[str, Any]]:
    """Exact GRIM test (Brown & Heathers 2017) supporting BOTH half-up and half-to-even rounding.

    Returns `(is_consistent, detail_dict)`.
    """
    if n < 2 or n > 100 or decimals < 1 or not math.isfinite(mean_val):
        return True, {"skipped": True}
    half_step = 0.5 * (10.0 ** (-decimals))
    # Closed interval + 1e-7 sum tolerance accommodates half-up, half-down, and half-to-even ties
    lo_sum = n * (mean_val - half_step) - 1e-7
    hi_sum = n * (mean_val + half_step) + 1e-7
    s_lo = math.ceil(lo_sum)
    s_hi = math.floor(hi_sum)
    if s_lo <= s_hi:
        return True, {"valid_sums": list(range(s_lo, min(s_hi + 1, s_lo + 10)))}

    nearest_s = int(round(mean_val * n))
    nearest_mean = nearest_s / n
    return False, {
        "n": n,
        "reported_mean": mean_val,
        "decimals": decimals,
        "expected_sum_interval": [round(lo_sum, 4), round(hi_sum, 4)],
        "nearest_valid_mean": round(nearest_mean, decimals + 2),
        "nearest_integer_sum": nearest_s,
    }


def grimmer_check(
    mean_val: float,
    sd_val: float,
    n: int,
    mean_decimals: int,
    sd_decimals: int,
) -> tuple[bool, dict[str, Any]]:
    """Exact GRIMMER test (Anaya 2016 / Allard 2018) accounting for BOTH N-1 and N denominators
    and BOTH half-up and half-to-even rounding bounds.

    Returns `(is_consistent, detail_dict)`.
    """
    if n < 2 or n > 100 or mean_decimals < 1 or sd_decimals < 1:
        return True, {"skipped": True}
    if not (math.isfinite(mean_val) and math.isfinite(sd_val)):
        return True, {"skipped": True}
    if sd_val < -1e-9:
        return False, {"reason": "negative_sd", "sd": sd_val, "n": n}

    half_m = 0.5 * (10.0 ** (-mean_decimals))
    s_lo = math.ceil(n * (mean_val - half_m) - 1e-7)
    s_hi = math.floor(n * (mean_val + half_m) + 1e-7)
    if s_lo > s_hi:
        # Mean itself fails GRIM; handled by GRIM check
        return True, {"skipped_grim_failed": True}

    half_s = 0.5 * (10.0 ** (-sd_decimals))
    sd_lo = max(0.0, sd_val - half_s - 1e-9)
    sd_hi = sd_val + half_s + 1e-9

    # Check if ANY valid (S, Q, denom) exists where denom in {N-1, N}, Q integer,
    # Q >= Q_min(S, N), and Q == S (mod 2).
    for s_int in range(s_lo, s_hi + 1):
        q_quot, rem = divmod(s_int, n)
        q_min = (n - rem) * (q_quot * q_quot) + rem * ((q_quot + 1) * (q_quot + 1))
        s2_over_n = (s_int * s_int) / n

        for denom in (n - 1, n):
            q_lo_f = denom * (sd_lo * sd_lo) + s2_over_n - 1e-7
            q_hi_f = denom * (sd_hi * sd_hi) + s2_over_n + 1e-7
            q_lo = max(q_min, math.ceil(q_lo_f))
            q_hi = math.floor(q_hi_f)
            if q_lo > q_hi:
                continue
            # Parity invariant: sum(x_i^2) == sum(x_i) (mod 2)
            first_q = q_lo if (q_lo % 2 == s_int % 2) else q_lo + 1
            if first_q > q_hi:
                continue
            if n == 2:
                # For N=2, x1 + x2 = S and x1^2 + x2^2 = Q => (x1 - x2)^2 = 2Q - S^2 must be a square
                found_n2 = False
                for q_cand in range(first_q, q_hi + 1, 2):
                    disc = 2 * q_cand - s_int * s_int
                    if disc >= 0:
                        rt = math.isqrt(disc)
                        if rt * rt == disc and (rt % 2 == s_int % 2):
                            found_n2 = True
                            break
                if found_n2:
                    return True, {"valid": True}
            else:
                return True, {"valid": True}

    return False, {
        "n": n,
        "reported_mean": mean_val,
        "reported_sd": sd_val,
        "mean_decimals": mean_decimals,
        "sd_decimals": sd_decimals,
        "candidate_sums": list(range(s_lo, min(s_hi + 1, s_lo + 6))),
    }
