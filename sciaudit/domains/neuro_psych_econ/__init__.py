"""Modular domain submodule `neuro_psych_econ.__init__` (SciAudit v1.0)."""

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
    DOMAIN_NAME,
    MODULE_NAME,
    MatlabStatement,
    RStatement,
    StataStatement,
    canonicalize_subject_id,
)
from .stats_math import (
    betainc_reg,
    gammaincc_reg,
    grim_check,
    grimmer_check,
    pvalue_from_chi2,
    pvalue_from_f,
    pvalue_from_r,
    pvalue_from_t,
    pvalue_from_z,
)
from .npe001_splits import (
    audit_npe_split_tables,
    check_npe001_code,
    check_npe001_matlab,
    check_npe001_python,
    check_npe001_r,
    check_npe001_tabular,
)
from .npe002_presplit import (
    check_npe002_code,
    check_npe002_matlab,
    check_npe002_python,
    check_npe002_r,
)
from .npe003_axioms import (
    audit_npe_table_arithmetic,
    check_npe003_tabular,
)
from .npe004_econ import (
    check_npe004_code,
    check_npe004_python,
    check_npe004_r,
    check_npe004_stata,
)


# =============================================================================
# 8. Unified Domain Plugin Entry Point & Auto-Registration
# =============================================================================

def check_neuro_psych_econ(ctx: DomainCheckContext) -> list[Alert]:
    """Execute all 4 Neuroscience / Psychology / Econometrics forensic rules on `ctx`."""
    fast_gate = str((ctx.options or {}).get("mode", "")).strip().lower() in ("fast-gate", "strict-ci")
    tol = float(ctx.options.get("tol", 1e-10)) if ctx.options else 1e-10
    raw_alerts: list[Alert] = []

    if not fast_gate and ctx.tables:
        raw_alerts.extend(check_npe001_tabular(ctx.tables, tol=tol))
        raw_alerts.extend(check_npe003_tabular(ctx.tables))

    for doc in ctx.code_docs:
        if not fast_gate:
            raw_alerts.extend(check_npe001_code(doc))
        raw_alerts.extend(check_npe002_code(doc))
        if not fast_gate:
            raw_alerts.extend(check_npe004_code(doc))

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

    register_domain_checker(DOMAIN_NAME, check_neuro_psych_econ)
except ImportError:
    pass
