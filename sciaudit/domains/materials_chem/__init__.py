"""Modular domain submodule `materials_chem.__init__` (SciAudit v1.0)."""

from __future__ import annotations

from ...types import (
    Alert,
    DomainCheckContext,
)
from .common import (
    DEFAULT_MATCHEM_GROUP_KEYS,
    DOMAIN_NAME,
    canonicalize_formula,
    canonicalize_smiles,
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

__all__ = [
    "audit_matchem_split_tables",
    "canonicalize_formula",
    "canonicalize_smiles",
    "check_mat001_code",
    "check_mat001_tabular",
    "check_mat002_code",
    "check_mat003_code",
    "check_mat004_code",
    "check_mat004_tabular",
]
