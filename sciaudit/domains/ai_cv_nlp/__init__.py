"""Modular domain submodule `ai_cv_nlp.__init__` (SciAudit v1.0)."""

from __future__ import annotations
import ast
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence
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
    stem_key as _ast_stem_key,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    DOMAIN_NAME,
    MODULE_NAME,
)
from .aicv001_presplit import (
    check_aicv001_code,
)
from .aicv002_eval import (
    check_aicv002_code,
)
from .aicv003_clones import (
    audit_aicv_split_tables,
    check_aicv003_tabular,
)
from .aicv004_metrics import (
    check_aicv004_tabular,
)


from .aicv002_eval import _doc_has_bn_or_dropout

# =============================================================================
# 6. Unified Domain Plugin Entry Point & Auto-Registration
# =============================================================================

def check_ai_cv_nlp(ctx: DomainCheckContext) -> list[Alert]:
    """Execute all 4 AI / CV / NLP / GNN / Speech forensic rules on `ctx`."""
    raw_alerts: list[Alert] = []
    fast_gate = str((ctx.options or {}).get("mode", "")).strip().lower() in ("fast-gate", "strict-ci")

    repo_has_bn_drop = any(_doc_has_bn_or_dropout(d) for d in ctx.code_docs)

    symtab = ctx.options.get("symbol_table")
    for doc in ctx.code_docs:
        if not fast_gate:
            raw_alerts.extend(check_aicv001_code(doc))
        raw_alerts.extend(
            check_aicv002_code(
                doc,
                repo_has_bn_or_dropout=repo_has_bn_drop,
                symbol_table=symtab,
            )
        )

    if not fast_gate:
        if ctx.tables or ctx.all_files:
            raw_alerts.extend(check_aicv003_tabular(ctx.tables, all_files=ctx.all_files))
        if ctx.tables:
            raw_alerts.extend(
                check_aicv004_tabular(ctx.tables, profile=ctx.profile, core_alerts=ctx.core_alerts)
            )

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

    register_domain_checker(DOMAIN_NAME, check_ai_cv_nlp)
except ImportError:
    pass
