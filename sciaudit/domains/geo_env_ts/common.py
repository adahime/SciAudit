"""Geosciences, Climate, Remote Sensing, Hydrology, Ecology & Time-Series ML Forensic Checker (`geo_env_ts`).

Zero heavy dependencies: Python standard library + NumPy + Python `ast` ONLY.
Follows the ClinAudit v0.3.1 precision standard (P0/P1/P2 triage + surgical zero-FP
guards across Python AST, R `.R`/`.Rmd`/R-`.ipynb`, MATLAB `.m`, and CSV/TSV/XLSX tables).

Implements 4 deterministic forensic rules:
  - GEO-001: Spatial Autocorrelation / Unblocked Split Leakage (station/tile/coord overlap & random splits)
  - GEO-002: Temporal Look-Ahead & Pre-Split Signal Decomposition Leakage (P0 CRITICAL)
  - GEO-003: Test-Set Early Stopping, Checkpoint Selection & Hyperparameter Tuning Leakage (P0 CRITICAL)
  - GEO-004: Physical / Hydrological Axioms & Exact Continuous Feature Clones (P0 CRITICAL)
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
)
from ...core.ast_utils import (
    collect_names as _collect_names,
)
from ...core.ast_utils import (
    collect_names_and_attrs as _collect_names_and_attrs,
)
from ...core.ast_utils import (
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
)
from ...core.ast_utils import (
    direct_calls_in_stmt as _direct_calls_in_stmt,
)
from ...core.ast_utils import (
    extract_assign_targets as _ast_extract_assign_targets,
)
from ...core.ast_utils import (
    get_call_name as _get_call_name,
)
from ...core.ast_utils import (
    get_full_attr_name as _get_full_attr_name,
)
from ...core.ast_utils import (
    is_constant_false as _is_constant_false,
)
from ...core.ast_utils import (
    is_constant_true as _is_constant_true,
)
from ...core.ast_utils import (
    is_inside_pipeline as _ast_is_inside_pipeline,
)
from ...core.ast_utils import (
    norm_header as _norm_header,
)
from ...core.ast_utils import (
    pair_train_test_tables as _ast_pair_train_test_tables,
)
from ...core.ast_utils import (
    parse_r_statements as _ast_parse_r_statements,
)
from ...core.ast_utils import (
    split_single_table as _ast_split_single_table,
)
from ...core.ast_utils import (
    stem_key as _ast_stem_key,
)
from ...core.ast_utils import (
    to_float_scalar as _ast_to_float_scalar,
)
from ...core.ast_utils import (
    walk_live_nodes as _walk_live_nodes,
)
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, ProfileSpec, TableData

DOMAIN_NAME = "geo_env_ts"
MODULE_NAME = "geo_env_ts"

_NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", ".", "-", "--", "unknown", "missing", "-9999", "-999"}
)


_to_float_scalar = partial(_ast_to_float_scalar, na_tokens=_NA_TOKENS)


# =============================================================================
# 1. Shared Tabular Split-Pairing, Temporal & Spatial Coordinate Utilities
# =============================================================================

_GEO_GROUP_KEYS: tuple[str, ...] = (
    "station_id",
    "stationid",
    "site_id",
    "siteid",
    "gauge_id",
    "gaugeid",
    "gage_id",
    "gageid",
    "basin_id",
    "basinid",
    "watershed_id",
    "watershedid",
    "catchment_id",
    "catchmentid",
    "tile_id",
    "tileid",
    "plot_id",
    "plotid",
    "grid_id",
    "gridid",
    "location_id",
    "sensor_id",
    "buoy_id",
    "buoyid",
    "station",
    "gauge",
    "gage",
    "basin",
    "watershed",
    "catchment",
    "tile",
    "grid_cell",
    "huc_id",
    "hucid",
    "huc12",
    "huc_12",
    "huc8",
    "huc_8",
    "huc10",
    "huc6",
    "huc4",
    "huc2",
    "reach_id",
    "subbasin_id",
    "transect_id",
    "quadrat_id",
    "tower_id",
    "well_id",
)

_LAT_COL_RE = re.compile(
    r"^(?:lat|latitude|lat_?deg|lat_?dd|decimal_?latitude|y_?lat|station_?lat|site_?lat)$",
    re.IGNORECASE,
)
_LON_COL_RE = re.compile(
    r"^(?:lon|lng|long|longitude|lon_?deg|lon_?dd|decimal_?longitude|x_?lon|station_?lon|site_?lon)$",
    re.IGNORECASE,
)

_TEMPORAL_COL_RE = re.compile(
    r"^(?:date|datetime|timestamp|time|obs_?date|sample_?date|measurement_?date|"
    r"valid_?time|forecast_?time|year|yr|month_?date|day|iso_?date)$",
    re.IGNORECASE,
)

_TRAIN_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(train|training|dev|development|calib|calibration)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_TEST_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(test|testing|holdout|held_?out|external|val|validation|verif|verification|prospective|forecast)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_SPLIT_COL_RE = re.compile(
    r"^(?:split|dataset_?split|data_?split|partition|subset|set|train_?test|is_?test|is_?train|period)$",
    re.IGNORECASE,
)
_FOLD_COL_RE = re.compile(r"^(?:fold|cv_?fold|kfold|split_?fold|block_?fold)$", re.IGNORECASE)
_TRAIN_VAL_TOKENS = frozenset({"train", "training", "tr", "dev", "development", "fit", "calib", "calibration"})
_TEST_VAL_TOKENS = frozenset({"test", "testing", "te", "holdout", "heldout", "held_out", "external", "eval", "verification"})
_VAL_VAL_TOKENS = frozenset({"val", "valid", "validation"})

_GEO_TARGET_COLS: frozenset[str] = frozenset(
    {
        "y",
        "target",
        "label",
        "class",
        "lulc",
        "landcover",
        "land_cover",
        "landslide",
        "flood",
        "wildfire",
        "presence",
        "occurrence",
        "y_true",
        "y_pred",
        "observed",
        "predicted",
    }
)


def _canonicalize_station_id(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    # Normalize float-like integer IDs (e.g. "101.0" -> "101")
    if re.match(r"^\d+\.0+$", s):
        s = s.split(".", 1)[0]
    return re.sub(r"\s+", "_", s.lower())


def _parse_temporal_value(val: Any) -> float | None:
    """Parse ISO dates, datetimes, YYYY-MM, or 4-digit years into an ordered float."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return None
        if 1850.0 <= f <= 2150.0:
            return f
        # Support YYYYMMDD numeric dates (e.g. 20210514)
        if 18500101.0 <= f <= 21501231.0 and f == int(f):
            s = str(int(f))
            try:
                dt = datetime.strptime(s, "%Y%m%d")
                return dt.timestamp() / 86400.0
            except ValueError:
                return None
        return None
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    if re.match(r"^\d{4}$", s):
        yr = float(s)
        return yr if 1850.0 <= yr <= 2150.0 else None
    if re.match(r"^\d{8}$", s):
        try:
            dt = datetime.strptime(s, "%Y%m%d")
            return dt.timestamp() / 86400.0
        except ValueError:
            return None
    s_clean = s.replace("Z", "").strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y-%m",
    ):
        try:
            dt = datetime.strptime(s_clean[:19], fmt)
            return dt.timestamp() / 86400.0
        except ValueError:
            continue
    return None


_classify_split_label = partial(_ast_classify_split_label, train_tokens=_TRAIN_VAL_TOKENS, test_tokens=_TEST_VAL_TOKENS, val_tokens=_VAL_VAL_TOKENS)


_stem_key = partial(_ast_stem_key, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE)


_pair_train_test_tables = partial(_ast_pair_train_test_tables, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE)


_split_single_table = partial(_ast_split_single_table, split_col_re=_SPLIT_COL_RE, train_tokens=_TRAIN_VAL_TOKENS, test_tokens=_TEST_VAL_TOKENS, val_tokens=_VAL_VAL_TOKENS, min_rows=4)


def _is_strictly_chronological_pair(train_table: TableData, test_table: TableData) -> tuple[bool, dict[str, Any]]:
    """Return (True, diag) if paired tables have a valid temporal column with max(train) < min(test)."""
    tr_map = {_norm_header(h): (idx, h) for idx, h in enumerate(train_table.headers)}
    te_map = {_norm_header(h): (idx, h) for idx, h in enumerate(test_table.headers)}
    for knorm, (tr_j, tr_hdr) in tr_map.items():
        if knorm not in te_map or not _TEMPORAL_COL_RE.match(knorm):
            continue
        te_j, _ = te_map[knorm]
        tr_ts = [v for r in train_table.rows if tr_j < len(r) and (v := _parse_temporal_value(r[tr_j])) is not None]
        te_ts = [v for r in test_table.rows if te_j < len(r) and (v := _parse_temporal_value(r[te_j])) is not None]
        if len(tr_ts) >= 2 and len(te_ts) >= 2:
            tr_max = max(tr_ts)
            tr_min = min(tr_ts)
            te_min = min(te_ts)
            te_max = max(te_ts)
            n_future_tr = sum(1 for t in tr_ts if t > te_min + 1e-9)
            diag = {
                "temporal_col": tr_hdr,
                "train_min": round(tr_min, 4),
                "train_max": round(tr_max, 4),
                "test_min": round(te_min, 4),
                "test_max": round(te_max, 4),
                "n_train_ts": len(tr_ts),
                "n_test_ts": len(te_ts),
                "n_future_in_train": n_future_tr,
            }
            if tr_max < te_min - 1e-9:
                return True, diag
            return False, diag
    return False, {}


# =============================================================================
# 2. Shared Python AST, R & MATLAB Statement Parsers
# =============================================================================

_collect_names_attrs_strings = partial(_ast_collect_names_attrs_strings, max_str_len=180)


_extract_assign_targets = partial(_ast_extract_assign_targets, include_subscripts=True, include_attrs=True, full_attr_name=False)


_PIPELINE_WRAPPERS: frozenset[str] = frozenset(
    {
        "Pipeline",
        "make_pipeline",
        "ImbPipeline",
        "ColumnTransformer",
        "make_column_transformer",
        "FeatureUnion",
        "make_union",
        "TransformedTargetRegressor",
    }
)


_is_inside_pipeline = partial(_ast_is_inside_pipeline, pipeline_names=_PIPELINE_WRAPPERS)


# --- Pure-Stdlib R Statement Parser ---

@dataclass(slots=True)
class ScriptStatement:
    """Single logical R or MATLAB statement with exact 1-based start line and loop flags."""

    lineno: int
    text: str
    in_cv_loop: bool
    in_any_loop: bool
    loop_vars: tuple[str, ...] = ()


_R_DEAD_IF_RE = re.compile(r"^\s*if\s*\(\s*(?:FALSE|F|0)\s*\)\s*(?:\{)?\s*$")
_R_DEAD_IF_INLINE_RE = re.compile(r"^\s*if\s*\(\s*(?:FALSE|F|0)\s*\)\s+\S")
_R_FOR_VAR_RE = re.compile(r"\bfor\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)\s+in\b")
_R_CV_LOOP_HDR_RE = re.compile(
    r"(?:\bfor\s*\(\s*(?:k|f|fold|cv|i|idx|split|s|t|step|iter|station|basin|block)\b\s+in\b.*"
    r"(?:fold|folds|cv|splits?|slices?|origin|1\s*:\s*(?:5|10|k|n_?folds|nfolds|K)|seq_along\s*\(\s*\w*(?:fold|slice|split)|"
    r"unique\s*\(.*(?:station|basin|site|tile|block)|n_?train\s*:)|"
    r"\bfor\s*\(\s*(?:fold|k_?fold|cv_?fold|split_?idx|t)\b\s+in\b|"
    r"\b(?:lapply|sapply|map|purrr::map)\s*\(\s*(?:\w*folds?\w*|\w*splits?\w*|\w*slices?\w*|1\s*:\s*(?:5|10|K|n_?folds))\s*,)",
    re.IGNORECASE,
)
_R_ANY_LOOP_HDR_RE = re.compile(r"\b(?:for|while)\s*\(|\b(?:lapply|sapply|map)\s*\(", re.IGNORECASE)
_R_CONT_END_RE = re.compile(r"(?:%>%|\|>|<-|=|,|\+|&|\||\*|/)\s*$")


_parse_r_statements = partial(_ast_parse_r_statements, cv_loop_hdr_re=_R_CV_LOOP_HDR_RE, any_loop_hdr_re=_R_ANY_LOOP_HDR_RE, dead_if_re=_R_DEAD_IF_RE, dead_if_inline_re=_R_DEAD_IF_INLINE_RE, continuation_end_re=_R_CONT_END_RE, for_var_re=_R_FOR_VAR_RE)


def _extract_r_call_args(text: str, call_re: re.Pattern[str]) -> list[tuple[str, str]]:
    """Find all calls matching `call_re` (ending at `(`) and return `(matched_name, balanced_inner_args)`."""
    results: list[tuple[str, str]] = []
    n = len(text)
    for m in call_re.finditer(text):
        open_idx = m.end() - 1
        if open_idx < 0 or open_idx >= n or text[open_idx] != "(":
            continue
        depth = 0
        in_s = False
        in_d = False
        esc = False
        end_idx = -1
        for i in range(open_idx, n):
            ch = text[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and (in_s or in_d):
                esc = True
                continue
            if ch == "'" and not in_d:
                in_s = not in_s
            elif ch == '"' and not in_s:
                in_d = not in_d
            elif not in_s and not in_d:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end_idx = i
                        break
        inner = text[open_idx + 1 : end_idx] if end_idx != -1 else text[open_idx + 1 :]
        name = next((g for g in m.groups() if g), m.group(0).rstrip("( ").strip())
        results.append((name, inner))
    return results


def _split_top_level_commas(args_text: str) -> list[str]:
    """Split a call's argument string on top-level commas (outside nested parens/brackets/quotes)."""
    parts: list[str] = []
    buf: list[str] = []
    p = b = c = 0
    in_s = False
    in_d = False
    esc = False
    for ch in args_text:
        if esc:
            buf.append(ch)
            esc = False
            continue
        if ch == "\\" and (in_s or in_d):
            buf.append(ch)
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            buf.append(ch)
        elif ch == '"' and not in_s:
            in_d = not in_d
            buf.append(ch)
        elif not in_s and not in_d:
            if ch == "(":
                p += 1
                buf.append(ch)
            elif ch == ")":
                p = max(0, p - 1)
                buf.append(ch)
            elif ch == "[":
                b += 1
                buf.append(ch)
            elif ch == "]":
                b = max(0, b - 1)
                buf.append(ch)
            elif ch == "{":
                c += 1
                buf.append(ch)
            elif ch == "}":
                c = max(0, c - 1)
                buf.append(ch)
            elif ch == "," and p == 0 and b == 0 and c == 0:
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_r_assignment(stmt_text: str) -> tuple[str, str] | None:
    """Split top-level R assignment `lhs <- rhs` or `lhs = rhs` (ignoring `==`, `!=`, `<=`, `>=`, and nested `=`)."""
    p = b = c = 0
    in_s = False
    in_d = False
    esc = False
    n = len(stmt_text)
    i = 0
    while i < n:
        ch = stmt_text[i]
        if esc:
            esc = False
            i += 1
            continue
        if ch == "\\" and (in_s or in_d):
            esc = True
            i += 1
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif not in_s and not in_d:
            if ch == "(":
                p += 1
            elif ch == ")":
                p = max(0, p - 1)
            elif ch == "[":
                b += 1
            elif ch == "]":
                b = max(0, b - 1)
            elif ch == "{":
                c += 1
            elif ch == "}":
                c = max(0, c - 1)
            elif p == 0 and b == 0 and c == 0:
                if ch == "<" and i + 1 < n and stmt_text[i + 1] == "-":
                    return stmt_text[:i].strip(), stmt_text[i + 2 :].strip()
                if ch == "=":
                    prev_ch = stmt_text[i - 1] if i > 0 else ""
                    next_ch = stmt_text[i + 1] if i + 1 < n else ""
                    if prev_ch not in ("=", "!", "<", ">") and next_ch != "=":
                        return stmt_text[:i].strip(), stmt_text[i + 1 :].strip()
        i += 1
    return None


# --- Pure-Stdlib MATLAB `.m` Statement Parser ---

def _strip_matlab_comment(line: str) -> str:
    """Strip `% ...` comment outside MATLAB strings, handling transpose `'` accurately."""
    in_s = False
    in_d = False
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if in_d:
            if ch == '"':
                if i + 1 < n and line[i + 1] == '"':
                    i += 2
                    continue
                in_d = False
            i += 1
            continue
        if in_s:
            if ch == "'":
                if i + 1 < n and line[i + 1] == "'":
                    i += 2
                    continue
                in_s = False
            i += 1
            continue
        if ch == '"':
            in_d = True
        elif ch == "'":
            # In MATLAB, `'` after identifier/number/closing-delim/dot is matrix transpose, NOT string start!
            prev = line[i - 1] if i > 0 else ""
            if not (prev.isalnum() or prev in "_)]}.'"):
                in_s = True
        elif ch == "%":
            return line[:i]
        i += 1
    return line


_M_BLOCK_OPEN_RE = re.compile(
    r"^\s*(?:if|for|parfor|while|switch|try|function|classdef|spmd)\b",
    re.IGNORECASE,
)
_M_DEAD_IF_RE = re.compile(r"^\s*if\s*\(?\s*(?:false|0)\s*\)?\s*(?:;)?\s*$", re.IGNORECASE)
_M_END_RE = re.compile(r"^\s*end\b", re.IGNORECASE)
_M_LOOP_OPEN_RE = re.compile(r"^\s*(?:for|parfor|while)\b", re.IGNORECASE)
_M_FOR_VAR_RE = re.compile(r"^\s*(?:for|parfor)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", re.IGNORECASE)
_M_CV_LOOP_RE = re.compile(
    r"^\s*(?:for|parfor)\s+(?:k|f|fold|cv|i|idx|t|step|s)\s*=.*(?:NumTestSets|folds?|cv|k|1\s*:\s*(?:5|10|K)|n_?train|split)",
    re.IGNORECASE,
)


def _parse_matlab_statements(source: str) -> list[ScriptStatement]:
    """Parse MATLAB `.m` source into live statements, skipping `%`, `%{...%}`, and `if false ... end`."""
    raw_lines = source.splitlines()
    stmts: list[ScriptStatement] = []

    in_block_comment = False
    block_stack: list[tuple[str, bool, str]] = []  # (kind, is_cv, loop_var)
    dead_depth: int | None = None

    buf_parts: list[str] = []
    buf_start_line: int | None = None

    def _flush() -> None:
        nonlocal buf_parts, buf_start_line
        if buf_parts and buf_start_line is not None:
            joined = " ".join(p.strip() for p in buf_parts if p.strip())
            if joined:
                in_any = any(k == "loop" for k, _, _ in block_stack)
                in_cv = any(cv for _, cv, _ in block_stack)
                lvars = tuple(v for k, _, v in block_stack if k == "loop" and v)
                stmts.append(
                    ScriptStatement(
                        lineno=buf_start_line,
                        text=joined,
                        in_cv_loop=in_cv,
                        in_any_loop=in_any,
                        loop_vars=lvars,
                    )
                )
        buf_parts = []
        buf_start_line = None

    for lineno, raw in enumerate(raw_lines, start=1):
        stripped_raw = raw.strip()
        if in_block_comment:
            if stripped_raw == "%}":
                in_block_comment = False
            continue
        if stripped_raw == "%{":
            in_block_comment = True
            continue

        code = _strip_matlab_comment(raw).strip()
        if not code:
            continue

        # Handle MATLAB line continuation `...`
        is_cont = code.endswith("...")
        if is_cont:
            code_piece = code[:-3].rstrip()
        else:
            code_piece = code

        if buf_start_line is None:
            buf_start_line = lineno
        if code_piece:
            buf_parts.append(code_piece)
        if is_cont:
            continue

        full_stmt = " ".join(p.strip() for p in buf_parts if p.strip())
        start_ln = buf_start_line
        buf_parts = []
        buf_start_line = None
        if not full_stmt:
            continue

        # Dead `if false ... end` skipping
        if dead_depth is not None:
            if _M_BLOCK_OPEN_RE.match(full_stmt):
                block_stack.append(("other", False, ""))
            elif _M_END_RE.match(full_stmt):
                if block_stack:
                    block_stack.pop()
                if len(block_stack) <= dead_depth:
                    dead_depth = None
            continue

        if _M_DEAD_IF_RE.match(full_stmt):
            dead_depth = len(block_stack)
            block_stack.append(("dead", False, ""))
            continue

        if _M_END_RE.match(full_stmt):
            if block_stack:
                block_stack.pop()
            continue

        if _M_LOOP_OPEN_RE.match(full_stmt):
            is_cv = bool(_M_CV_LOOP_RE.match(full_stmt))
            m_fv = _M_FOR_VAR_RE.match(full_stmt)
            lv = m_fv.group(1) if m_fv else ""
            # Single-line loop `for i = 1:5, ..., end`
            if re.search(r"\bend\b\s*;?\s*$", full_stmt):
                stmts.append(
                    ScriptStatement(
                        lineno=start_ln,
                        text=full_stmt,
                        in_cv_loop=is_cv or any(cv for _, cv, _ in block_stack),
                        in_any_loop=True,
                        loop_vars=tuple(v for k, _, v in block_stack if k == "loop" and v) + ((lv,) if lv else ()),
                    )
                )
            else:
                block_stack.append(("loop", is_cv, lv))
                stmts.append(
                    ScriptStatement(
                        lineno=start_ln,
                        text=full_stmt,
                        in_cv_loop=any(cv for _, cv, _ in block_stack),
                        in_any_loop=True,
                        loop_vars=tuple(v for k, _, v in block_stack if k == "loop" and v),
                    )
                )
            continue

        if _M_BLOCK_OPEN_RE.match(full_stmt):
            in_any = any(k == "loop" for k, _, _ in block_stack)
            in_cv = any(cv for _, cv, _ in block_stack)
            lvars = tuple(v for k, _, v in block_stack if k == "loop" and v)
            stmts.append(
                ScriptStatement(
                    lineno=start_ln,
                    text=full_stmt,
                    in_cv_loop=in_cv,
                    in_any_loop=in_any,
                    loop_vars=lvars,
                )
            )
            if not re.search(r"\bend\b\s*;?\s*$", full_stmt):
                block_stack.append(("other", False, ""))
            continue

        in_any = any(k == "loop" for k, _, _ in block_stack)
        in_cv = any(cv for _, cv, _ in block_stack)
        lvars = tuple(v for k, _, v in block_stack if k == "loop" and v)
        stmts.append(
            ScriptStatement(
                lineno=start_ln,
                text=full_stmt,
                in_cv_loop=in_cv,
                in_any_loop=in_any,
                loop_vars=lvars,
            )
        )

    _flush()
    return stmts

__all__ = [
    "Alert",
    "Any",
    "CodeDocument",
    "Counter",
    "DOMAIN_NAME",
    "MODULE_NAME",
    "Path",
    "ProfileSpec",
    "ScriptStatement",
    "Sequence",
    "TableData",
    "_FOLD_COL_RE",
    "_LAT_COL_RE",
    "_LON_COL_RE",
    "_TEMPORAL_COL_RE",
    "_canonicalize_station_id",
    "_collect_names",
    "_collect_names_and_attrs",
    "_collect_names_attrs_strings",
    "_direct_calls_in_stmt",
    "_extract_assign_targets",
    "_extract_r_call_args",
    "_get_call_name",
    "_get_full_attr_name",
    "_is_constant_false",
    "_is_constant_true",
    "_is_inside_pipeline",
    "_is_strictly_chronological_pair",
    "_norm_header",
    "_pair_train_test_tables",
    "_parse_matlab_statements",
    "_parse_r_statements",
    "_parse_temporal_value",
    "_split_r_assignment",
    "_split_single_table",
    "_split_top_level_commas",
    "_to_float_scalar",
    "_walk_live_nodes",
    "ast",
    "dataclass",
    "extract_numeric_matrix",
    "field",
    "math",
    "np",
    "re",
]
