"""Modular domain submodule `ai_cv_nlp.__init__` (SciAudit v1.0)."""

from __future__ import annotations

from ...types import (
    Alert,
    DomainCheckContext,
)
from .aicv001_presplit import (
    check_aicv001_code,
)
from .aicv002_eval import (
    _doc_has_bn_or_dropout,
    check_aicv002_code,
)
from .aicv003_clones import (
    audit_aicv_split_tables,
    check_aicv003_tabular,
)
from .aicv004_metrics import (
    check_aicv004_tabular,
)
from .common import DOMAIN_NAME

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

__all__ = [
    "audit_aicv_split_tables",
    "check_aicv001_code",
    "check_aicv002_code",
    "check_aicv003_tabular",
    "check_aicv004_tabular",
]
