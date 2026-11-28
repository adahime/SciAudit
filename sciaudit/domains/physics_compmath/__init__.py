"""Modular domain submodule `physics_compmath.__init__` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import re
from typing import Any, Sequence
import numpy as np
from ...types import Alert, CodeDocument, DomainCheckContext, ProfileSpec, TableData
from functools import partial
from ...core.ast_utils import (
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
    raw_cell as _ast_raw_cell,
    split_single_table as _ast_split_single_table,
    stem_key as _ast_stem_key,
    to_float_scalar as _ast_to_float_scalar,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    DOMAIN_NAME,
    MODULE_NAME,
)
from .phy001_splits import (
    DEFAULT_PHYS_GROUP_KEYS,
    RepoPhysTablesContext,
    audit_phys_split_tables,
    check_phy001_code,
    check_phy001_tabular,
)
from .phy002_pinn import (
    check_phy002_code,
)
from .phy003_quantum_mcmc import (
    check_phy003_code,
    check_phy003_tabular,
)
from .phy004_axioms import (
    check_phy004_code,
    check_phy004_tabular,
)


from .phy001_splits import _build_repo_phys_tables_ctx

# =============================================================================
# 6. Unified Domain Plugin Entry Point & Auto-Registration
# =============================================================================


def check_physics_compmath(ctx: DomainCheckContext) -> list[Alert]:
    """Execute all 4 Physics, Astrophysics, Quantum, MD & CompMath forensic rules on `ctx`."""
    fast_gate = str((ctx.options or {}).get("mode", "")).strip().lower() in ("fast-gate", "strict-ci")
    group_keys = (
        ctx.profile.group_keys
        if ctx.profile and ctx.profile.group_keys
        else list(DEFAULT_PHYS_GROUP_KEYS)
    )
    repo_tables_ctx = None if fast_gate else _build_repo_phys_tables_ctx(ctx.tables, group_keys=group_keys)

    raw_alerts: list[Alert] = []

    # PHY-001, PHY-003, PHY-004 (Tabular; fast-gate keeps PHY-003 quantum axioms only)
    if ctx.tables:
        if not fast_gate:
            raw_alerts.extend(check_phy001_tabular(ctx.tables, group_keys=group_keys))
        raw_alerts.extend(check_phy003_tabular(ctx.tables, profile=ctx.profile))
        if not fast_gate:
            raw_alerts.extend(check_phy004_tabular(ctx.tables, profile=ctx.profile, core_alerts=ctx.core_alerts))

    # PHY-001, PHY-002, PHY-003, PHY-004 (Code AST; fast-gate keeps DETERMINISTIC-capable PHY-002 & PHY-003)
    for doc in ctx.code_docs:
        if not fast_gate:
            raw_alerts.extend(check_phy001_code(doc, repo_tables_ctx=repo_tables_ctx))
        raw_alerts.extend(check_phy002_code(doc))
        raw_alerts.extend(check_phy003_code(doc))
        if not fast_gate:
            raw_alerts.extend(check_phy004_code(doc, profile=ctx.profile))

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

    register_domain_checker(DOMAIN_NAME, check_physics_compmath)
except ImportError:
    pass
