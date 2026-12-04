"""Physics, Astrophysics, Quantum Computing/QML, Molecular Dynamics & Computational Mathematics
Forensic Checker (`physics_compmath`).

Zero heavy dependencies: Python standard library + NumPy + Python `ast` ONLY.
Follows the SciAudit v0.4.1 gold standard (`P0`/`P1`/`P2` triage + strict 0-FP guards
across Python AST and CSV/TSV/XLSX tables).

Implements 4 crisp, statically decidable forensic rule families:
  - PHY-001: MD Trajectory & Astrophysics Source / Sky-Coord Split Leakage
             (Python AST + Tabular + Repo Table-to-Code Linkage)
  - PHY-002: PINN / Neural Operator / QML Test-Set Selection, Pre-Split Physics
             Pipeline Leakage (Scaling / Background / SVD-POD / Dataset.__init__)
             & Narrow, Strict 0-FP Inverse Crime (Python AST)
  - PHY-003: Quantum Mechanics Axiom Violations (Fidelity / Purity / Concurrence /
             Trace Distance / Entropy / Density-Matrix Trace & Positivity / CHSH
             Tsirelson Bound / VQC Test-Optimization) & Unburned / Naive-IID
             MCMC / MD Error Bars (Python AST + Tabular)
  - PHY-004: Thermodynamic, Optical Energy-Conservation (T+R+A <= 1), Efficiency,
             Strictly Non-Negative Physical Scalars & Relativistic Speed Bounds
             (Tabular + Code, Deduplicated with always-on `STAT-006`)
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
    collect_names as _collect_names,
)
from ...core.ast_utils import (
    collect_names_and_attrs as _collect_names_and_attrs,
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
    raw_cell as _ast_raw_cell,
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
from ...types import Alert, CodeDocument, ProfileSpec, TableData

DOMAIN_NAME = "physics_compmath"
MODULE_NAME = "physics_compmath"

_NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", ".", "-", "--", "unknown", "missing", "-9999", "-999"}
)

_EXCEL_ERROR_TOKENS: frozenset[str] = frozenset(
    {"#num!", "#ref!", "#div/0!", "#value!", "#name?", "#null!"}
)

_INLINE_PM_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(%?)\s*$"
)
_INLINE_CI_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(%?)\s*[\(\[]\s*"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:[-–—,~]|to)\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*%?\s*[\)\]]\s*$",
    re.IGNORECASE,
)
_PCT_HDR_RE = re.compile(r"(?:%|percent|pct\b|\(\s*%\s*\)|\[\s*%\s*\])", re.IGNORECASE)


_raw_cell = partial(_ast_raw_cell, fallback_to_rows=True, strip_val=False)


_to_float_scalar = partial(_ast_to_float_scalar, na_tokens=_NA_TOKENS, error_tokens=_EXCEL_ERROR_TOKENS)


def _parse_numeric_cell(val: Any, raw_str: str = "") -> tuple[float | None, bool]:
    """Parse scalar / `val ± sd` / `val (lo-hi)` cell into `(float_val, has_percent_sign)`."""
    if val is None or isinstance(val, bool):
        return None, False
    raw = (raw_str or (str(val) if val is not None else "")).strip()
    if raw.lower() in _EXCEL_ERROR_TOKENS or raw.lower() in _NA_TOKENS:
        return None, False
    has_pct = "%" in raw
    if isinstance(val, (int, float)):
        f = float(val)
        return (f, has_pct) if math.isfinite(f) else (None, False)
    s = raw
    m_pm = _INLINE_PM_RE.match(s)
    if m_pm:
        try:
            f = float(m_pm.group(1))
            return (f, has_pct or bool(m_pm.group(3))) if math.isfinite(f) else (None, False)
        except ValueError:
            return None, False
    m_ci = _INLINE_CI_RE.match(s)
    if m_ci:
        try:
            f = float(m_ci.group(1))
            return (f, has_pct or bool(m_ci.group(2))) if math.isfinite(f) else (None, False)
        except ValueError:
            return None, False
    s_clean = s.rstrip("%").strip()
    try:
        f = float(s_clean)
        return (f, has_pct) if math.isfinite(f) else (None, False)
    except ValueError:
        return None, False


# =============================================================================
# 1. Shared Python AST & Constant Evaluation Helpers
# =============================================================================

_PIPELINE_CONTAINERS: frozenset[str] = frozenset(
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

_ALL_SPLIT_FUNCS: frozenset[str] = frozenset(
    {
        "train_test_split",
        "KFold",
        "StratifiedKFold",
        "GroupKFold",
        "StratifiedGroupKFold",
        "GroupShuffleSplit",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "TimeSeriesSplit",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "PredefinedSplit",
        "cross_val_score",
        "cross_validate",
        "cross_val_predict",
        "random_split",
        "train_valid_test_split",
        "k_fold_split",
    }
)


def _get_self_attr_key(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return f"self.{node.attr}"
    return ""


def _collect_names_outside_slices(node: ast.AST) -> set[str]:
    names: set[str] = set()

    def _visit(n: ast.AST) -> None:
        if isinstance(n, ast.Slice):
            return
        if isinstance(n, ast.Name):
            names.add(n.id)
        for ch in ast.iter_child_nodes(n):
            _visit(ch)

    _visit(node)
    return names


def _collect_attrs(node: ast.AST, *, ignore_slice_bounds: bool = False) -> list[tuple[str, str]]:
    attrs: list[tuple[str, str]] = []

    def _visit(n: ast.AST) -> None:
        if ignore_slice_bounds and isinstance(n, ast.Slice):
            return
        if isinstance(n, ast.Attribute):
            full = _get_full_attr_name(n)
            if full:
                attrs.append((full, n.attr))
        for ch in ast.iter_child_nodes(n):
            _visit(ch)

    _visit(node)
    return attrs


_extract_assign_targets = partial(_ast_extract_assign_targets, include_subscripts=False, include_attrs=True, full_attr_name=True)


def _extract_assign_target_labels(targets: list[ast.expr]) -> list[str]:
    labels = _extract_assign_targets(targets)
    for t in targets:
        if isinstance(t, ast.Subscript):
            base = _get_full_attr_name(t.value)
            if base and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str):
                labels.append(f"{base}.{t.slice.value.strip()}")
    return labels


_is_inside_pipeline = partial(_ast_is_inside_pipeline, pipeline_names=_PIPELINE_CONTAINERS)


def _extract_imports(live_nodes: Sequence[ast.AST]) -> set[str]:
    imps: set[str] = set()
    for node in live_nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                imps.add(a.name.lower())
                imps.add(a.name.split(".", 1)[0].lower())
        elif isinstance(node, ast.ImportFrom) and node.module:
            imps.add(node.module.lower())
            imps.add(node.module.split(".", 1)[0].lower())
    return imps


def _eval_const_scalar(node: ast.AST) -> complex | None:
    """Safely evaluate pure numeric/complex constant AST expressions (for literals & matrices)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, (int, float, complex)):
            val = complex(node.value)
            if math.isfinite(val.real) and math.isfinite(val.imag):
                return val
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _eval_const_scalar(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        lv = _eval_const_scalar(node.left)
        rv = _eval_const_scalar(node.right)
        if lv is None or rv is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                res = lv + rv
            elif isinstance(node.op, ast.Sub):
                res = lv - rv
            elif isinstance(node.op, ast.Mult):
                res = lv * rv
            elif isinstance(node.op, ast.Div):
                if abs(rv) < 1e-18:
                    return None
                res = lv / rv
            else:
                if abs(rv.imag) > 1e-12 or abs(rv.real) > 20:
                    return None
                res = lv ** rv.real
            if math.isfinite(res.real) and math.isfinite(res.imag):
                return res
        except (ZeroDivisionError, OverflowError, ValueError):
            return None
        return None
    if isinstance(node, ast.Call):
        cname = _get_call_name(node)
        if cname == "complex" and 1 <= len(node.args) <= 2:
            a0 = _eval_const_scalar(node.args[0])
            a1 = _eval_const_scalar(node.args[1]) if len(node.args) == 2 else 0j
            if a0 is not None and a1 is not None and abs(a0.imag) < 1e-12 and abs(a1.imag) < 1e-12:
                return complex(a0.real, a1.real)
        elif cname == "sqrt" and len(node.args) == 1:
            a0 = _eval_const_scalar(node.args[0])
            if a0 is not None and abs(a0.imag) < 1e-12 and a0.real >= 0.0:
                return complex(math.sqrt(a0.real), 0.0)
    if isinstance(node, ast.Attribute) and node.attr == "pi":
        return complex(math.pi, 0.0)
    return None


def _eval_real_literal(node: ast.AST) -> float | None:
    """Extract a real numeric literal (excluding expressions with variables)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        f = float(node.value)
        return f if math.isfinite(f) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _eval_real_literal(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None

__all__ = [
    "Alert",
    "Any",
    "CodeDocument",
    "Counter",
    "DOMAIN_NAME",
    "MODULE_NAME",
    "Path",
    "ProfileSpec",
    "Sequence",
    "TableData",
    "_PCT_HDR_RE",
    "_ast_pair_train_test_tables",
    "_ast_split_single_table",
    "_ast_stem_key",
    "_collect_attrs",
    "_collect_names",
    "_collect_names_and_attrs",
    "_collect_names_outside_slices",
    "_direct_calls_in_stmt",
    "_eval_const_scalar",
    "_eval_real_literal",
    "_extract_assign_target_labels",
    "_extract_assign_targets",
    "_extract_imports",
    "_get_call_name",
    "_get_full_attr_name",
    "_get_self_attr_key",
    "_is_constant_false",
    "_is_constant_true",
    "_is_inside_pipeline",
    "_norm_header",
    "_parse_numeric_cell",
    "_raw_cell",
    "_to_float_scalar",
    "_walk_live_nodes",
    "ast",
    "dataclass",
    "datetime",
    "field",
    "math",
    "np",
    "partial",
    "re",
]
