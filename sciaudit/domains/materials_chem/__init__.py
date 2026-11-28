"""Modular domain submodule `materials_chem.__init__` (SciAudit v1.0)."""

from __future__ import annotations
import ast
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
    direct_calls_in_stmt as _direct_calls_in_stmt,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    to_float_scalar as _ast_to_float_scalar,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    DEFAULT_MATCHEM_GROUP_KEYS,
    DOMAIN_NAME,
    MODULE_NAME,
    canonicalize_formula,
    canonicalize_matchem_entity,
    canonicalize_smiles,
    parse_chemical_formula,
)
from .mat001_splits import (
    audit_matchem_split_tables,
    check_mat001_code,
    check_mat001_tabular,
)
from .mat002_presplit import (
    check_mat002_code,
)
from .mat003_eval import (
    check_mat003_code,
)
from .mat004_axioms import (
    check_mat004_code,
    check_mat004_tabular,
)


# =============================================================================
# 6. Unified Domain Plugin Entry Point & Auto-Registration
# =============================================================================


def check_materials_chem(ctx: DomainCheckContext) -> list[Alert]:
    """Execute all 4 Materials Science & Cheminformatics forensic rules on `ctx`."""
    fast_gate = str((ctx.options or {}).get("mode", "")).strip().lower() in ("fast-gate", "strict-ci")
    group_keys = (
        ctx.profile.group_keys
        if ctx.profile and ctx.profile.group_keys
        else list(DEFAULT_MATCHEM_GROUP_KEYS)
    )
    tol = float(ctx.options.get("tol", 1e-10)) if ctx.options else 1e-10

    raw_alerts: list[Alert] = []

    # MAT-001 (Tabular)
    if not fast_gate and ctx.tables:
        raw_alerts.extend(check_mat001_tabular(ctx.tables, group_keys=group_keys, tol=tol))

    # MAT-001, MAT-002, MAT-003, MAT-004 (Code AST; fast-gate runs DETERMINISTIC-capable MAT-003 only)
    for doc in ctx.code_docs:
        if not fast_gate:
            raw_alerts.extend(check_mat001_code(doc))
            raw_alerts.extend(check_mat002_code(doc))
        raw_alerts.extend(check_mat003_code(doc))
        if not fast_gate:
            raw_alerts.extend(check_mat004_code(doc, profile=ctx.profile))

    # MAT-004 (Tabular; kept for exact built-in DSL column deduplication parity)
    if ctx.tables:
        raw_alerts.extend(check_mat004_tabular(ctx.tables, profile=ctx.profile))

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

    register_domain_checker(DOMAIN_NAME, check_materials_chem)
except ImportError:
    pass
