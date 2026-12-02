"""Modular domain submodule `neuro_psych_econ.npe003_axioms` (SciAudit v1.0)."""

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
    Alert,
    Any,
    DOMAIN_NAME,
    MODULE_NAME,
    Sequence,
    TableData,
    _NA_TOKENS,
    _ast_raw_cell,
    _norm_header,
    math,
    partial,
    re,
)
from .stats_math import (
    grim_check,
    grimmer_check,
    pvalue_from_chi2,
    pvalue_from_f,
    pvalue_from_r,
    pvalue_from_t,
    pvalue_from_z,
)


# =============================================================================
# 6. NPE-003: Psych & Social Science Statistical Arithmetic Iron Laws
#             (GRIM / GRIMMER / statcheck-grade + STAT-006 synergy)
# =============================================================================

_NPE3_N_COL_RE = re.compile(
    r"^(?:n|n_?obs|n_?total|n_?participants?|n_?subjects?|sample_?size|group_?n|cell_?n|n_?group|n_?per_?group)$",
    re.IGNORECASE,
)
_NPE3_EXPLICIT_INT_MEAN_RE = re.compile(
    r"(?:(?:likert|rating|item_?score|single_?item|count|integer|discrete|correct|errors?|clicks?|responses?|grim)[_\s\-]*(?:mean|avg|m\b)|"
    r"(?:mean|avg)[_\s\-]*(?:likert|rating|item|score|count|correct|errors?|clicks?|responses?|integer|grim)|"
    r"^(?:likert_?mean|rating_?mean|item_?mean|count_?mean|integer_?mean|grim_?mean|likert_?score_?mean|likert_?score)$)",
    re.IGNORECASE,
)
_NPE3_GENERIC_MEAN_RE = re.compile(r"^(?:mean|m|mean_?score|score_?mean|avg|average)$", re.IGNORECASE)
_NPE3_INT_SCALE_CTX_RE = re.compile(
    r"\b(?:likert|rating|1[-–]5|1[-–]7|1[-–]9|1[-–]10|0[-–]10|5[- ]?point|7[- ]?point|single[- ]?item|"
    r"integer[- ]?scale|count|number\s+of\s+(?:correct|errors?|items?|clicks?|responses?)|grim|grimmer)\b",
    re.IGNORECASE,
)
_NPE3_CONTINUOUS_EXCL_RE = re.compile(
    r"(?:\breaction[_\s\-]?time\b|\brt\b|\brt_?ms\b|\blatency\b|\bms\b|\bmillisec|\bseconds?\b|\bsec\b|"
    r"\beeg\b|\bfmri\b|\bmeg\b|\bbold\b|\berp\b|\bmicrovolt|\buv\b|\bhz\b|\bbandpower\b|\bpower\b|\bpsd\b|"
    r"\bamplitude\b|\bvoxel\b|\bvolume\b|\bthickness\b|\bconnectivity\b|\bcoherence\b|\bpsc\b|"
    r"\bheight\b|\bweight\b|\bbmi\b|\bincome\b|\bwage\b|\bsalary\b|\bgdp\b|\bprice\b|\bcost\b|\breturn\b|"
    r"\brate\b|\bratio\b|\bpercent|\bpct\b|%|\bprop(?:ortion)?\b|\bprob(?:ability)?\b|\blog\b|"
    r"\bz_?score\b|\bstandardized\b|\bnormalized\b|\bt_?score\b|\biq\b|\bauc\b|\bauroc\b|\br2\b|"
    r"\bbeta\b|\bcoef\b|\bestimate\b|\beffect_?size\b|\bcohens?_?d\b|\bhedges?_?g\b|\bd_?prime\b|"
    r"\btemperature\b|\bdistance\b|\bglucose\b|\bcreatinine\b|\begfr\b|\bcontinuous\b)",
    re.IGNORECASE,
)
_NPE3_MULTI_ITEM_EXCL_RE = re.compile(
    r"(?:multi[-_\s]?item|composite|subscale|\b(?:[2-9]|\d{2,})[-_\s]?items?\b|"
    r"items?\s*=\s*(?:[2-9]|\d{2,})|averaged\s+across|mean\s+of\s+(?:[2-9]|\d{2,})|"
    r"\bweighted\b|\badjusted\b|estimated\s+marginal|\bemmean\b|\blsmean\b|\btrimmed\b|"
    r"\bwinsorized\b|\bimputed\b|\bpooled\b|grand\s+mean)",
    re.IGNORECASE,
)
_NPE3_N_ITEMS_COL_RE = re.compile(r"^(?:n_?items?|k_?items?|num_?items?|items)$", re.IGNORECASE)
_NPE3_SD_COL_RE = re.compile(
    r"^(?:sd|std|stdev|std_?dev|likert_?sd|rating_?sd|score_?sd|count_?sd|item_?sd|grimmer_?sd)$",
    re.IGNORECASE,
)

# statcheck column matchers
_NPE3_RAW_P_COL_RE = re.compile(
    r"^(?:p|p[_\-\s]?val(?:ue)?s?|pval|raw[_\-\s]?p(?:[_\-\s]?val(?:ue)?)?|p[_\-\s]?unadj(?:usted)?|"
    r"(?:two|one)[_\-\s]?tailed[_\-\s]?p|p[_\-\s]?(?:two|one)[_\-\s]?tailed)(?:_\d+)?$",
    re.IGNORECASE,
)
_NPE3_ADJ_OR_NONPARAM_P_RE = re.compile(
    r"(?:adj|padj|fdr|q[_\-\s]?val|bonf|holm|hochberg|benjamini|tukey|scheffe|sidak|dunnett|fwe|fwer|"
    r"corr(?:ected)?[_\-\s]?p|p[_\-\s]?corr|perm|boot|bootstrap|monte[_\-\s]?carlo|mc[_\-\s]?p|"
    r"empirical[_\-\s]?p|exact[_\-\s]?p|randomization|tfce|cluster[_\-\s]?p|bayesian|bf10|posterior|"
    r"wilcoxon|mann[_\-\s]?whitney|kruskal|spearman|kendall|greenhouse|huynh|satterthwaite|kenward)",
    re.IGNORECASE,
)
_NPE3_ONE_TAILED_RE = re.compile(r"(?:one[-_\s]?tail|one[-_\s]?sid|1[-_\s]?tail|directional)", re.IGNORECASE)
_NPE3_TWO_TAILED_RE = re.compile(r"(?:two[-_\s]?tail|two[-_\s]?sid|2[-_\s]?tail)", re.IGNORECASE)

_NPE3_T_COL_RE = re.compile(r"^(?:t|t[_\-\s]?stat|t[_\-\s]?val(?:ue)?|student[_\-\s]?t)$", re.IGNORECASE)
_NPE3_F_COL_RE = re.compile(r"^(?:f|f[_\-\s]?stat|f[_\-\s]?val(?:ue)?|anova[_\-\s]?f)$", re.IGNORECASE)
_NPE3_CHI2_COL_RE = re.compile(r"^(?:chi2|chi[_\-\s]?2|chisq|chi[_\-\s]?sq|chi[_\-\s]?square|chi2[_\-\s]?stat|x2|x2[_\-\s]?stat)$", re.IGNORECASE)
_NPE3_R_COL_RE = re.compile(r"^(?:r|pearson[_\-\s]?r|r[_\-\s]?val(?:ue)?|corr|correlation)$", re.IGNORECASE)
_NPE3_Z_COL_RE = re.compile(r"^(?:z|z[_\-\s]?stat|z[_\-\s]?val(?:ue)?|z[_\-\s]?score)$", re.IGNORECASE)
_NPE3_DF_COL_RE = re.compile(r"^(?:df|dof|deg[_\-\s]?freedom|degrees[_\-\s]?of[_\-\s]?freedom)$", re.IGNORECASE)
_NPE3_DF1_COL_RE = re.compile(r"^(?:df1|df[_\-\s]?1|df[_\-\s]?num|df[_\-\s]?between)$", re.IGNORECASE)
_NPE3_DF2_COL_RE = re.compile(r"^(?:df2|df[_\-\s]?2|df[_\-\s]?den|df[_\-\s]?within|df[_\-\s]?error|df[_\-\s]?resid)$", re.IGNORECASE)

_P_CELL_RE = re.compile(
    r"^\s*([<>≤≥]?)\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:[x×\*]\s*10\s*\^?\s*([+-]?\d+))?\s*$"
)
_INLINE_APA_T_RE = re.compile(
    r"\bt\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([+-]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*([=<>≤≥])\s*(\d*\.?\d+(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
_INLINE_APA_F_RE = re.compile(
    r"\bF\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([+-]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*([=<>≤≥])\s*(\d*\.?\d+(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
_INLINE_APA_R_RE = re.compile(
    r"\br\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([+-]?\d*\.?\d+)\s*[,;]\s*p\s*([=<>≤≥])\s*(\d*\.?\d+(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
_INLINE_APA_CHI2_RE = re.compile(
    r"(?:\bchi2|\bchisq|\bX2|χ²)\s*\(\s*(\d+(?:\.\d+)?)\s*(?:,\s*N\s*=\s*\d+\s*)?\)\s*=\s*([+-]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*([=<>≤≥])\s*(\d*\.?\d+(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
_INLINE_APA_Z_RE = re.compile(
    r"\bz\s*=\s*([+-]?\d+(?:\.\d+)?)\s*[,;]\s*p\s*([=<>≤≥])\s*(\d*\.?\d+(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)


_raw_cell = partial(_ast_raw_cell, fallback_to_rows=False, strip_val=True)


def _parse_num_and_decimals(val: Any, raw_str: str = "") -> tuple[float | None, int]:
    """Extract numeric float value and conservative reported decimal places."""
    if val is None or isinstance(val, bool):
        return None, 0
    fval: float | None = None
    if isinstance(val, (int, float)):
        if math.isfinite(float(val)):
            fval = float(val)
    elif isinstance(val, str):
        s = val.strip()
        if s and s.lower() not in _NA_TOKENS:
            try:
                fv = float(s)
                if math.isfinite(fv):
                    fval = fv
            except ValueError:
                pass
    if fval is None:
        return None, 0

    src = raw_str.strip() if raw_str.strip() else (val.strip() if isinstance(val, str) else "")
    if src and re.match(r"^[+-]?(?:\d+\.?\d*|\.\d+)$", src):
        if "." in src:
            frac = src.split(".", 1)[1]
            return fval, len(frac)
        return fval, 0

    if isinstance(val, int) or (fval.is_integer() and not src):
        return fval, 0
    # Float without raw string: infer minimal non-zero decimal digits (conservative -> 0 FP!)
    s_fmt = f"{fval:.8f}".rstrip("0")
    if "." in s_fmt:
        frac = s_fmt.split(".", 1)[1]
        return fval, min(len(frac), 6)
    return fval, 0


def _parse_int_n(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if math.isfinite(val) and abs(val - round(val)) < 1e-9:
            return int(round(val))
        return None
    if isinstance(val, str):
        s = val.strip()
        if re.match(r"^\d+$", s):
            return int(s)
    return None


def _parse_p_cell(val: Any, raw_str: str = "") -> tuple[float | None, str, int]:
    """Return (p_value, operator in {'=', '<', '>'}, decimals)."""
    src = raw_str.strip() if raw_str.strip() else (str(val).strip() if val is not None else "")
    if not src or src.lower() in _NA_TOKENS:
        return None, "=", 0
    if src.startswith("."):
        src = "0" + src
    m = _P_CELL_RE.match(src)
    if not m:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            fv, dec = _parse_num_and_decimals(val, raw_str)
            return fv, "=", dec
        return None, "=", 0
    op_raw, num_s, exp_s = m.group(1), m.group(2), m.group(3)
    try:
        fv = float(num_s)
        if exp_s is not None:
            fv *= 10.0 ** int(exp_s)
    except ValueError:
        return None, "=", 0
    if not math.isfinite(fv):
        return None, "=", 0
    op = "<" if op_raw in ("<", "≤") else (">" if op_raw in (">", "≥") else "=")
    dec = 0
    if exp_s is None and "e" not in num_s.lower():
        if "." in num_s:
            dec = len(num_s.split(".", 1)[1])
    else:
        # Scientific notation: treat rounding tolerance as 0.5 * 10^(exp - sig_frac)
        dec = 6
    return fv, op, dec


def _parse_df_pair(val: Any) -> tuple[float | None, float | None]:
    if val is None or isinstance(val, bool):
        return None, None
    s = str(val).strip()
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*[,/]\s*(\d+(?:\.\d+)?)\s*$", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None, None


def _statcheck_evaluate(
    stat_kind: str,
    stat_val: float,
    stat_dec: int,
    df_candidates: list[tuple[float, ...]],
    p_rep: float,
    p_op: str,
    p_dec: int,
    *,
    allow_one_tailed: bool,
) -> tuple[bool, dict[str, Any]]:
    """Verify whether reported p is mathematically compatible with statistic & df rounding bounds.

    Returns `(is_consistent, detail_dict)`.
    """
    if p_rep < 0.0 or p_rep > 1.0:
        return False, {"reason": "p_out_of_domain", "p_reported": p_rep}

    # Conservative statistic rounding interval (at least +-0.005 when decimals <= 2 and raw float may lose trailing 0)
    eff_s_dec = min(max(stat_dec, 1), 4) if stat_dec > 0 else 1
    half_stat = 0.5 * (10.0 ** (-eff_s_dec))
    half_p = 0.5 * (10.0 ** (-p_dec)) if p_dec > 0 else (0.0005 if p_rep == 0.0 else 0.005)
    p_rep_lo = max(0.0, p_rep - half_p - 1e-6)
    p_rep_hi = min(1.0, p_rep + half_p + 1e-6)

    best_gap = float("inf")
    best_info: dict[str, Any] = {}

    for df_tuple in df_candidates:
        if stat_kind in ("t", "z", "r"):
            a_stat = abs(stat_val)
            x_lo = max(0.0, a_stat - half_stat)
            x_hi = a_stat + half_stat
            if stat_kind == "r":
                x_lo = min(x_lo, 1.0 - 1e-12)
                x_hi = min(x_hi, 1.0 - 1e-12)
                p_min = pvalue_from_r(x_hi, df_tuple[0])
                p_max = pvalue_from_r(x_lo, df_tuple[0])
            elif stat_kind == "t":
                p_min = pvalue_from_t(x_hi, df_tuple[0])
                p_max = pvalue_from_t(x_lo, df_tuple[0])
            else:
                p_min = pvalue_from_z(x_hi)
                p_max = pvalue_from_z(x_lo)
        elif stat_kind == "F":
            x_lo = max(0.0, stat_val - half_stat)
            x_hi = stat_val + half_stat
            p_min = pvalue_from_f(x_hi, df_tuple[0], df_tuple[1])
            p_max = pvalue_from_f(x_lo, df_tuple[0], df_tuple[1])
        elif stat_kind == "chi2":
            x_lo = max(0.0, stat_val - half_stat)
            x_hi = stat_val + half_stat
            p_min = pvalue_from_chi2(x_hi, df_tuple[0])
            p_max = pvalue_from_chi2(x_lo, df_tuple[0])
        else:
            return True, {}

        if not (math.isfinite(p_min) and math.isfinite(p_max)):
            return True, {}

        # Candidate p intervals (two-tailed, plus one-tailed for t/r/z when permitted)
        intervals: list[tuple[float, float]] = [(p_min, p_max)]
        if allow_one_tailed and stat_kind in ("t", "r", "z"):
            intervals.append((0.5 * p_min, 0.5 * p_max))

        for lo, hi in intervals:
            if p_op == "<":
                if lo <= p_rep + 1e-6:
                    return True, {}
                gap = lo - p_rep
                if gap < best_gap:
                    best_gap = gap
                    best_info = {"p_expected_min": lo, "p_expected_max": hi, "df": df_tuple}
            elif p_op == ">":
                if hi >= p_rep - 1e-6:
                    return True, {}
                gap = p_rep - hi
                if gap < best_gap:
                    best_gap = gap
                    best_info = {"p_expected_min": lo, "p_expected_max": hi, "df": df_tuple}
            else:
                if not (hi < p_rep_lo or lo > p_rep_hi):
                    return True, {}
                closest = lo if p_rep < lo else hi
                gap = abs(p_rep - closest)
                if gap < best_gap:
                    best_gap = gap
                    best_info = {"p_expected_min": lo, "p_expected_max": hi, "p_closest": closest, "df": df_tuple}

    # Apply severe-contradiction threshold (Zero-FP guard against minor rounding/df variants)
    p_lo = best_info.get("p_expected_min", 0.0)
    p_hi = best_info.get("p_expected_max", 1.0)
    if p_op == "<":
        # Reported p < alpha when true minimum p is much larger
        if p_lo > max(p_rep * 1.5 + 0.005, p_rep + 0.01):
            return False, {
                "stat_kind": stat_kind,
                "stat_val": stat_val,
                "p_reported": f"< {p_rep}",
                "p_expected_range": [round(p_lo, 6), round(p_hi, 6)],
                "df": best_info.get("df"),
                "decision_error": p_rep <= 0.05 and p_lo > 0.06,
            }
        return True, {}

    if p_op == ">":
        if p_hi < min(p_rep * 0.7 - 0.005, p_rep - 0.01):
            return False, {
                "stat_kind": stat_kind,
                "stat_val": stat_val,
                "p_reported": f"> {p_rep}",
                "p_expected_range": [round(p_lo, 6), round(p_hi, 6)],
                "df": best_info.get("df"),
                "decision_error": p_rep >= 0.05 and p_hi < 0.04,
            }
        return True, {}

    p_closest = best_info.get("p_closest", p_lo)
    decision_error = (p_rep < 0.05 and p_lo > 0.06) or (p_rep > 0.05 and p_hi < 0.04)
    ratio = max(p_rep, p_closest) / max(min(p_rep, p_closest), 1e-15)
    large_abs_err = best_gap >= 0.015 and ratio >= 2.0
    small_p_err = min(p_rep, p_closest) < 0.01 and best_gap >= 0.005 and ratio >= 5.0

    if decision_error or large_abs_err or small_p_err:
        return False, {
            "stat_kind": stat_kind,
            "stat_val": stat_val,
            "p_reported": p_rep,
            "p_expected_range": [round(p_lo, 6), round(p_hi, 6)],
            "df": best_info.get("df"),
            "ratio": round(ratio, 3) if ratio < 1e9 else "inf",
            "decision_error": decision_error,
        }
    return True, {}


def audit_npe_table_arithmetic(table: TableData) -> list[Alert]:
    """NPE-003: Run GRIM, GRIMMER, statcheck, and impossible-statistic checks on a TableData."""
    if not table.headers or not table.rows:
        return []

    alerts: list[Alert] = []
    hdrs = table.headers
    caption_text = f"{table.name} {' '.join(table.caption_lines)}".strip()
    table_is_nonparam_or_adj = bool(_NPE3_ADJ_OR_NONPARAM_P_RE.search(caption_text))
    table_explicit_two_tailed = bool(_NPE3_TWO_TAILED_RE.search(caption_text))
    table_explicit_one_tailed = bool(_NPE3_ONE_TAILED_RE.search(caption_text))
    table_int_scale_ctx = bool(_NPE3_INT_SCALE_CTX_RE.search(caption_text))
    table_multi_item_excl = bool(_NPE3_MULTI_ITEM_EXCL_RE.search(caption_text))

    # Locate structural columns
    n_col: int | None = None
    n_items_col: int | None = None
    sd_cols: list[int] = []
    mean_cols: list[tuple[int, bool]] = []  # (col_idx, is_explicit_integer_scale)
    raw_p_cols: list[int] = []
    t_col: int | None = None
    f_col: int | None = None
    chi2_col: int | None = None
    r_col: int | None = None
    z_col: int | None = None
    df_col: int | None = None
    df1_col: int | None = None
    df2_col: int | None = None
    text_label_cols: list[int] = []

    norm_hdr_set = {_norm_header(h) for h in hdrs}
    table_fname_low = f"{table.name} {table.source_file or ''}".lower()
    is_rgb_or_coord_table = (
        {"g", "b"}.issubset(norm_hdr_set)
        or {"green", "blue"}.issubset(norm_hdr_set)
        or {"theta", "phi"}.issubset(norm_hdr_set)
        or bool(re.search(r"(?:rgb|rbg|color|colour|palette|colormap|cmap|lut)", table_fname_low))
    )

    for j, h in enumerate(hdrs):
        hs = h.strip()
        hn = _norm_header(hs)
        if n_col is None and _NPE3_N_COL_RE.match(hn):
            n_col = j
        if n_items_col is None and _NPE3_N_ITEMS_COL_RE.match(hn):
            n_items_col = j
        if _NPE3_SD_COL_RE.match(hn):
            sd_cols.append(j)
        if _NPE3_EXPLICIT_INT_MEAN_RE.search(hs) and not _NPE3_CONTINUOUS_EXCL_RE.search(hs):
            mean_cols.append((j, True))
        elif _NPE3_GENERIC_MEAN_RE.match(hn):
            mean_cols.append((j, False))

        if _NPE3_RAW_P_COL_RE.match(hs) and not _NPE3_ADJ_OR_NONPARAM_P_RE.search(hs):
            raw_p_cols.append(j)
        if t_col is None and _NPE3_T_COL_RE.match(hs):
            t_col = j
        if f_col is None and _NPE3_F_COL_RE.match(hs):
            f_col = j
        if chi2_col is None and _NPE3_CHI2_COL_RE.match(hs):
            chi2_col = j
        if r_col is None and _NPE3_R_COL_RE.match(hs):
            # Zero-FP guard: exempt bare `r` in RGB/RBG color palettes or polar coordinate tables!
            if not (hn == "r" and is_rgb_or_coord_table):
                r_col = j
        if z_col is None and _NPE3_Z_COL_RE.match(hs):
            z_col = j
        if df_col is None and _NPE3_DF_COL_RE.match(hs):
            df_col = j
        if df1_col is None and _NPE3_DF1_COL_RE.match(hs):
            df1_col = j
        if df2_col is None and _NPE3_DF2_COL_RE.match(hs):
            df2_col = j
        if re.search(r"^(?:study|item|variable|measure|metric|scale|test|method|task|condition|outcome|model|stat|result|summary|note|description)s?$", hn):
            text_label_cols.append(j)

    grim_violations: list[dict[str, Any]] = []
    grimmer_violations: list[dict[str, Any]] = []
    statcheck_violations: list[dict[str, Any]] = []
    impossible_stat_violations: list[dict[str, Any]] = []

    for r_idx, row in enumerate(table.rows):
        row_text = " ".join(
            str(row[c]) for c in text_label_cols if c < len(row) and row[c] is not None
        )
        full_row_ctx = f"{caption_text} {row_text}"

        # --- Part A: GRIM & GRIMMER ---
        if n_col is not None and n_col < len(row) and mean_cols:
            n_val = _parse_int_n(row[n_col])
            # Check n_items > 1 exclusion
            n_items_val = _parse_int_n(row[n_items_col]) if (n_items_col is not None and n_items_col < len(row)) else None
            row_multi_excl = (
                table_multi_item_excl
                or bool(_NPE3_MULTI_ITEM_EXCL_RE.search(row_text))
                or (n_items_val is not None and n_items_val > 1)
            )
            row_cont_excl = bool(_NPE3_CONTINUOUS_EXCL_RE.search(row_text))

            if n_val is not None and 2 <= n_val <= 100 and not row_multi_excl and not row_cont_excl:
                for m_col, is_explicit in mean_cols:
                    if m_col >= len(row):
                        continue
                    mh = hdrs[m_col]
                    if _NPE3_CONTINUOUS_EXCL_RE.search(mh) or _NPE3_MULTI_ITEM_EXCL_RE.search(mh):
                        continue
                    if not is_explicit:
                        # Generic `mean` column requires unambiguous integer/Likert/count context!
                        if not (table_int_scale_ctx or _NPE3_INT_SCALE_CTX_RE.search(row_text)):
                            continue
                        if _NPE3_CONTINUOUS_EXCL_RE.search(caption_text):
                            continue

                    m_val, m_dec = _parse_num_and_decimals(row[m_col], _raw_cell(table, r_idx, m_col))
                    if m_val is None or m_dec < 1:
                        continue

                    ok_grim, det_grim = grim_check(m_val, n_val, m_dec)
                    if not ok_grim:
                        det_grim["row"] = r_idx + 1
                        det_grim["column"] = mh
                        grim_violations.append(det_grim)
                        continue

                    # Companion GRIMMER check if SD column present
                    if sd_cols:
                        sd_col = sd_cols[0]
                        if sd_col < len(row):
                            sd_val, sd_dec = _parse_num_and_decimals(row[sd_col], _raw_cell(table, r_idx, sd_col))
                            if sd_val is not None and (sd_val < -1e-9 or sd_dec >= 1):
                                ok_grimmer, det_grimmer = grimmer_check(m_val, sd_val, n_val, m_dec, max(sd_dec, 1))
                                if not ok_grimmer:
                                    det_grimmer["row"] = r_idx + 1
                                    det_grimmer["mean_column"] = mh
                                    det_grimmer["sd_column"] = hdrs[sd_col]
                                    grimmer_violations.append(det_grimmer)

        # --- Part B: Impossible domain bounds on r, F, chi2, SD ---
        if r_col is not None and r_col < len(row):
            rv, _ = _parse_num_and_decimals(row[r_col], _raw_cell(table, r_idx, r_col))
            if rv is not None and abs(rv) > 1.0001:
                impossible_stat_violations.append({"row": r_idx + 1, "stat": "r", "value": rv, "reason": "|r| > 1"})
        if f_col is not None and f_col < len(row):
            fv, _ = _parse_num_and_decimals(row[f_col], _raw_cell(table, r_idx, f_col))
            if fv is not None and fv < -1e-9:
                impossible_stat_violations.append({"row": r_idx + 1, "stat": "F", "value": fv, "reason": "F < 0"})
        if chi2_col is not None and chi2_col < len(row):
            cv, _ = _parse_num_and_decimals(row[chi2_col], _raw_cell(table, r_idx, chi2_col))
            if cv is not None and cv < -1e-9:
                impossible_stat_violations.append({"row": r_idx + 1, "stat": "chi2", "value": cv, "reason": "chi2 < 0"})
        for sdc in sd_cols:
            if sdc < len(row):
                sdv, _ = _parse_num_and_decimals(row[sdc], _raw_cell(table, r_idx, sdc))
                if sdv is not None and sdv < -1e-9:
                    impossible_stat_violations.append({"row": r_idx + 1, "stat": hdrs[sdc], "value": sdv, "reason": "SD < 0"})

        # --- Part C: Structured tabular statcheck ---
        row_skip_statcheck = table_is_nonparam_or_adj or bool(_NPE3_ADJ_OR_NONPARAM_P_RE.search(row_text))
        if raw_p_cols and not row_skip_statcheck:
            p_col = raw_p_cols[0]
            if p_col < len(row):
                p_hdr = hdrs[p_col]
                p_val, p_op, p_dec = _parse_p_cell(row[p_col], _raw_cell(table, r_idx, p_col))
                if p_val is not None and 0.0 <= p_val <= 1.0:
                    explicit_two = table_explicit_two_tailed or bool(_NPE3_TWO_TAILED_RE.search(f"{p_hdr} {row_text}"))
                    explicit_one = table_explicit_one_tailed or bool(_NPE3_ONE_TAILED_RE.search(f"{p_hdr} {row_text}"))
                    allow_one = explicit_one or (not explicit_two)

                    # Extract df / df1 / df2 / N
                    df_val: float | None = None
                    df1_val: float | None = None
                    df2_val: float | None = None
                    if df_col is not None and df_col < len(row):
                        p1, p2 = _parse_df_pair(row[df_col])
                        if p1 is not None and p2 is not None:
                            df1_val, df2_val = p1, p2
                        else:
                            df_val, _ = _parse_num_and_decimals(row[df_col], _raw_cell(table, r_idx, df_col))
                    if df1_col is not None and df1_col < len(row):
                        df1_val, _ = _parse_num_and_decimals(row[df1_col], _raw_cell(table, r_idx, df1_col))
                    if df2_col is not None and df2_col < len(row):
                        df2_val, _ = _parse_num_and_decimals(row[df2_col], _raw_cell(table, r_idx, df2_col))
                    n_row = _parse_int_n(row[n_col]) if (n_col is not None and n_col < len(row)) else None

                    # 1. t-statistic
                    if t_col is not None and t_col < len(row):
                        tv, tdec = _parse_num_and_decimals(row[t_col], _raw_cell(table, r_idx, t_col))
                        if tv is not None:
                            dfs: list[tuple[float, ...]] = []
                            if df_val is not None and df_val > 0:
                                dfs = [(df_val,)]
                            elif n_row is not None and n_row >= 3:
                                dfs = [(float(n_row - 1),), (float(n_row - 2),), (float(2 * n_row - 2),)]
                            if dfs:
                                ok, det = _statcheck_evaluate("t", tv, tdec, dfs, p_val, p_op, p_dec, allow_one_tailed=allow_one)
                                if not ok:
                                    det["row"] = r_idx + 1
                                    statcheck_violations.append(det)

                    # 2. F-statistic
                    if f_col is not None and f_col < len(row):
                        fv, fdec = _parse_num_and_decimals(row[f_col], _raw_cell(table, r_idx, f_col))
                        if fv is not None and fv >= 0.0 and df1_val is not None and df2_val is not None and df1_val > 0 and df2_val > 0:
                            ok, det = _statcheck_evaluate("F", fv, fdec, [(df1_val, df2_val)], p_val, p_op, p_dec, allow_one_tailed=False)
                            if not ok:
                                det["row"] = r_idx + 1
                                statcheck_violations.append(det)

                    # 3. chi2-statistic
                    if chi2_col is not None and chi2_col < len(row):
                        cv, cdec = _parse_num_and_decimals(row[chi2_col], _raw_cell(table, r_idx, chi2_col))
                        if cv is not None and cv >= 0.0 and df_val is not None and df_val > 0:
                            ok, det = _statcheck_evaluate("chi2", cv, cdec, [(df_val,)], p_val, p_op, p_dec, allow_one_tailed=False)
                            if not ok:
                                det["row"] = r_idx + 1
                                statcheck_violations.append(det)

                    # 4. Pearson r
                    if r_col is not None and r_col < len(row):
                        rv, rdec = _parse_num_and_decimals(row[r_col], _raw_cell(table, r_idx, r_col))
                        if rv is not None and abs(rv) <= 1.0:
                            dfs_r: list[tuple[float, ...]] = []
                            if df_val is not None and df_val > 0:
                                dfs_r = [(df_val,)]
                            elif n_row is not None and n_row >= 4:
                                dfs_r = [(float(n_row - 2),), (float(n_row - 3),), (float(2 * n_row - 2),)]
                            if dfs_r:
                                ok, det = _statcheck_evaluate("r", rv, rdec, dfs_r, p_val, p_op, p_dec, allow_one_tailed=allow_one)
                                if not ok:
                                    det["row"] = r_idx + 1
                                    statcheck_violations.append(det)

                    # 5. z-statistic (only when no t/F/chi2/r already on same row)
                    if z_col is not None and z_col < len(row) and t_col is None and f_col is None and chi2_col is None and r_col is None:
                        zv, zdec = _parse_num_and_decimals(row[z_col], _raw_cell(table, r_idx, z_col))
                        if zv is not None:
                            ok, det = _statcheck_evaluate("z", zv, zdec, [(1.0,)], p_val, p_op, p_dec, allow_one_tailed=allow_one)
                            if not ok:
                                det["row"] = r_idx + 1
                                statcheck_violations.append(det)

        # --- Part D: Inline APA stat strings in table cells (e.g. `t(28) = 1.12, p = 0.002`) ---
        if not row_skip_statcheck:
            for c_idx, cell in enumerate(row):
                if not isinstance(cell, str) or len(cell) < 10 or "p" not in cell.lower():
                    continue
                if _NPE3_ADJ_OR_NONPARAM_P_RE.search(cell):
                    continue
                allow_one = not bool(_NPE3_TWO_TAILED_RE.search(f"{cell} {full_row_ctx}"))
                for m in _INLINE_APA_T_RE.finditer(cell):
                    df_v, s_str, op_s, p_str = float(m.group(1)), m.group(2), m.group(3), m.group(4)
                    s_v, s_d = _parse_num_and_decimals(s_str, s_str)
                    p_v, p_op, p_d = _parse_p_cell(f"{'' if op_s == '=' else op_s}{p_str}")
                    if s_v is not None and p_v is not None and df_v > 0:
                        ok, det = _statcheck_evaluate("t", s_v, s_d, [(df_v,)], p_v, p_op, p_d, allow_one_tailed=allow_one)
                        if not ok:
                            det["row"] = r_idx + 1
                            det["inline_apa"] = m.group(0)
                            statcheck_violations.append(det)
                for m in _INLINE_APA_F_RE.finditer(cell):
                    d1, d2, s_str, op_s, p_str = float(m.group(1)), float(m.group(2)), m.group(3), m.group(4), m.group(5)
                    s_v, s_d = _parse_num_and_decimals(s_str, s_str)
                    p_v, p_op, p_d = _parse_p_cell(f"{'' if op_s == '=' else op_s}{p_str}")
                    if s_v is not None and p_v is not None and d1 > 0 and d2 > 0 and s_v >= 0:
                        ok, det = _statcheck_evaluate("F", s_v, s_d, [(d1, d2)], p_v, p_op, p_d, allow_one_tailed=False)
                        if not ok:
                            det["row"] = r_idx + 1
                            det["inline_apa"] = m.group(0)
                            statcheck_violations.append(det)
                for m in _INLINE_APA_R_RE.finditer(cell):
                    df_v, s_str, op_s, p_str = float(m.group(1)), m.group(2), m.group(3), m.group(4)
                    s_v, s_d = _parse_num_and_decimals(s_str, s_str)
                    p_v, p_op, p_d = _parse_p_cell(f"{'' if op_s == '=' else op_s}{p_str}")
                    if s_v is not None and p_v is not None and df_v > 0 and abs(s_v) <= 1.0:
                        ok, det = _statcheck_evaluate("r", s_v, s_d, [(df_v,)], p_v, p_op, p_d, allow_one_tailed=allow_one)
                        if not ok:
                            det["row"] = r_idx + 1
                            det["inline_apa"] = m.group(0)
                            statcheck_violations.append(det)
                for m in _INLINE_APA_CHI2_RE.finditer(cell):
                    df_v, s_str, op_s, p_str = float(m.group(1)), m.group(2), m.group(3), m.group(4)
                    s_v, s_d = _parse_num_and_decimals(s_str, s_str)
                    p_v, p_op, p_d = _parse_p_cell(f"{'' if op_s == '=' else op_s}{p_str}")
                    if s_v is not None and p_v is not None and df_v > 0 and s_v >= 0:
                        ok, det = _statcheck_evaluate("chi2", s_v, s_d, [(df_v,)], p_v, p_op, p_d, allow_one_tailed=False)
                        if not ok:
                            det["row"] = r_idx + 1
                            det["inline_apa"] = m.group(0)
                            statcheck_violations.append(det)
                for m in _INLINE_APA_Z_RE.finditer(cell):
                    s_str, op_s, p_str = m.group(1), m.group(2), m.group(3)
                    s_v, s_d = _parse_num_and_decimals(s_str, s_str)
                    p_v, p_op, p_d = _parse_p_cell(f"{'' if op_s == '=' else op_s}{p_str}")
                    if s_v is not None and p_v is not None:
                        ok, det = _statcheck_evaluate("z", s_v, s_d, [(1.0,)], p_v, p_op, p_d, allow_one_tailed=allow_one)
                        if not ok:
                            det["row"] = r_idx + 1
                            det["inline_apa"] = m.group(0)
                            statcheck_violations.append(det)

    if grim_violations:
        ex = grim_violations[0]
        alerts.append(
            Alert(
                rule_id="NPE-003",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title="GRIM arithmetic impossibility on integer/Likert mean",
                message=(
                    f"Found {len(grim_violations)} mathematically impossible integer-scale mean(s) in `{table.name}` "
                    f"(e.g., row {ex['row']} `{ex['column']}` = {ex['reported_mean']} with N={ex['n']}; "
                    f"nearest valid mean is {ex['nearest_valid_mean']})."
                ),
                file=table.source_file,
                location=f"{table.name} row {ex['row']} ({ex['column']})",
                evidence={"check_type": "GRIM", "n_violations": len(grim_violations), "violations": grim_violations[:8]},
            )
        )

    if grimmer_violations:
        ex = grimmer_violations[0]
        alerts.append(
            Alert(
                rule_id="NPE-003",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title="GRIMMER arithmetic impossibility on integer/Likert SD",
                message=(
                    f"Found {len(grimmer_violations)} mathematically impossible integer-scale SD(s) in `{table.name}` "
                    f"(e.g., row {ex['row']} mean={ex.get('reported_mean')}, SD={ex.get('reported_sd')}, N={ex.get('n')}; "
                    "impossible under both N-1 and N denominators and rounding bounds)."
                ),
                file=table.source_file,
                location=f"{table.name} row {ex['row']} ({ex.get('sd_column', 'sd')})",
                evidence={"check_type": "GRIMMER", "n_violations": len(grimmer_violations), "violations": grimmer_violations[:8]},
            )
        )

    if statcheck_violations:
        ex = statcheck_violations[0]
        has_dec_err = any(v.get("decision_error") for v in statcheck_violations)
        alerts.append(
            Alert(
                rule_id="NPE-003",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL" if has_dec_err else "HIGH",
                priority="P0" if has_dec_err else "P1",
                title="Recalculated p-value contradiction against reported test statistic & df",
                message=(
                    f"Found {len(statcheck_violations)} severe test-statistic vs p-value contradiction(s) in `{table.name}` "
                    f"(e.g., row {ex['row']}: {ex['stat_kind']}={ex['stat_val']}, df={ex['df']}, "
                    f"reported p={ex['p_reported']} vs expected {ex['p_expected_range']})."
                ),
                file=table.source_file,
                location=f"{table.name} row {ex['row']} ({ex['stat_kind']})",
                evidence={
                    "check_type": "statcheck",
                    "decision_error": has_dec_err,
                    "n_violations": len(statcheck_violations),
                    "violations": statcheck_violations[:8],
                },
            )
        )

    if impossible_stat_violations:
        ex = impossible_stat_violations[0]
        alerts.append(
            Alert(
                rule_id="NPE-003",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title=f"Impossible statistical value ({ex['reason']})",
                message=(
                    f"Found {len(impossible_stat_violations)} mathematically impossible statistic value(s) in `{table.name}` "
                    f"(e.g., row {ex['row']} `{ex['stat']}` = {ex['value']}: {ex['reason']})."
                ),
                file=table.source_file,
                location=f"{table.name} row {ex['row']} ({ex['stat']})",
                evidence={"check_type": "impossible_domain_stat", "violations": impossible_stat_violations[:8]},
            )
        )

    return alerts


def check_npe003_tabular(tables: Sequence[TableData]) -> list[Alert]:
    alerts: list[Alert] = []
    for tbl in tables:
        alerts.extend(audit_npe_table_arithmetic(tbl))
    return alerts
