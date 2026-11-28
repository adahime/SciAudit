"""Modular domain submodule `omics_bio.__init__` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Sequence
import numpy as np
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, DomainCheckContext, ProfileSpec, TableData
from functools import partial
from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
    count_delims_outside_quotes as _count_delims_outside_quotes,
    direct_calls_in_stmt as _direct_calls_in_stmt,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    parse_r_statements as _ast_parse_r_statements,
    stem_key as _ast_stem_key,
    strip_r_comment as _strip_r_comment,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    DOMAIN_NAME,
    MODULE_NAME,
    RStatement,
    canonicalize_bio_sequence,
    canonicalize_donor_id,
)
from .omics001_splits import (
    audit_omics_split_tables,
    check_omics001_python,
    check_omics001_r,
    check_omics001_tabular,
)
from .omics002_batch import (
    check_omics002_python,
    check_omics002_r,
)
from .omics003_de import (
    check_omics003_python,
    check_omics003_r,
)
from .omics004_seq import (
    audit_sequence_split_tables,
    check_omics004_python,
    check_omics004_r,
    check_omics004_tabular,
)


# =============================================================================
# 8. Unified Code Wrappers & Domain Plugin Entry Point
# =============================================================================

def check_omics001_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "python":
        return check_omics001_python(doc)
    if doc.language == "r":
        return check_omics001_r(doc)
    return []


def check_omics002_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "python":
        return check_omics002_python(doc)
    if doc.language == "r":
        return check_omics002_r(doc)
    return []


def check_omics003_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "python":
        return check_omics003_python(doc)
    if doc.language == "r":
        return check_omics003_r(doc)
    return []


def check_omics004_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "python":
        return check_omics004_python(doc)
    if doc.language == "r":
        return check_omics004_r(doc)
    return []


def check_omics_bio(ctx: DomainCheckContext) -> list[Alert]:
    """Execute all 4 Multi-Omics, Single-Cell & Bioinformatics ML forensic rules on `ctx`."""
    fast_gate = str((ctx.options or {}).get("mode", "")).strip().lower() in ("fast-gate", "strict-ci")
    tol = float(ctx.options.get("tol", 1e-10)) if ctx.options else 1e-10

    raw_alerts: list[Alert] = []

    # Tabular & FASTA checks (skipped in fast-gate: emit zero DETERMINISTIC alerts)
    if not fast_gate:
        if ctx.tables:
            raw_alerts.extend(check_omics001_tabular(ctx.tables, tol=tol))
        if ctx.tables or ctx.all_files:
            raw_alerts.extend(check_omics004_tabular(ctx.tables, all_files=ctx.all_files))

    # Python AST & R (.R / .Rmd / R-.ipynb) code checks (fast-gate keeps DETERMINISTIC-capable omics004 only)
    for doc in ctx.code_docs:
        if not fast_gate:
            raw_alerts.extend(check_omics001_code(doc))
            raw_alerts.extend(check_omics002_code(doc))
            raw_alerts.extend(check_omics003_code(doc))
        raw_alerts.extend(check_omics004_code(doc))

    # Deterministic deduplication
    deduped: list[Alert] = []
    seen: set[tuple[str, str | None, str | None, str]] = set()
    for a in raw_alerts:
        key = (a.rule_id, a.file, a.location, a.title)
        if key not in seen:
            seen.add(key)
            deduped.append(a)
    return deduped


# Auto-register with sciaudit.engine when available
try:
    from ...engine import register_domain_checker

    register_domain_checker(DOMAIN_NAME, check_omics_bio)
except ImportError:
    pass
