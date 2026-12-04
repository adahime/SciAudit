"""Modular domain submodule `neuro_psych_econ.__init__` (SciAudit v1.0)."""

from __future__ import annotations

from ...types import (
    Alert,
    DomainCheckContext,
)
from .common import (
    DOMAIN_NAME,
    canonicalize_subject_id,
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

__all__ = [
    "audit_npe_split_tables",
    "audit_npe_table_arithmetic",
    "betainc_reg",
    "canonicalize_subject_id",
    "check_npe001_code",
    "check_npe001_matlab",
    "check_npe001_python",
    "check_npe001_r",
    "check_npe001_tabular",
    "check_npe002_code",
    "check_npe002_matlab",
    "check_npe002_python",
    "check_npe002_r",
    "check_npe003_tabular",
    "check_npe004_code",
    "check_npe004_python",
    "check_npe004_r",
    "check_npe004_stata",
    "gammaincc_reg",
    "grim_check",
    "grimmer_check",
    "pvalue_from_chi2",
    "pvalue_from_f",
    "pvalue_from_r",
    "pvalue_from_t",
    "pvalue_from_z",
]
