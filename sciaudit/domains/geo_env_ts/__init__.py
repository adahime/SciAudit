"""Modular domain submodule `geo_env_ts.__init__` (SciAudit v1.0)."""

from __future__ import annotations

from ...types import (
    Alert,
    DomainCheckContext,
)
from .common import _GEO_GROUP_KEYS, DOMAIN_NAME
from .geo001_spatial import (
    RepoSpatialTablesContext,
    _build_repo_spatial_tables_ctx,
    audit_geo_split_tables,
    check_geo001_code,
    check_geo001_matlab,
    check_geo001_python,
    check_geo001_r,
    check_geo001_tabular,
)
from .geo002_temporal import (
    check_geo002_code,
    check_geo002_matlab,
    check_geo002_python,
    check_geo002_r,
    check_geo002_tabular,
)
from .geo003_eval import (
    check_geo003_code,
    check_geo003_matlab,
    check_geo003_python,
    check_geo003_r,
)
from .geo004_axioms import (
    check_geo004_code,
    check_geo004_tabular,
)

# =============================================================================
# 7. Unified Domain Plugin Entry Point & Registration
# =============================================================================

def check_geo_env_ts(ctx: DomainCheckContext) -> list[Alert]:
    """Execute all 4 Geosciences, Climate, Remote Sensing, Hydrology & Time-Series ML forensic rules."""
    fast_gate = str((ctx.options or {}).get("mode", "")).strip().lower() in ("fast-gate", "strict-ci")
    tol = float(ctx.options.get("tol", 1e-10)) if ctx.options else 1e-10
    group_keys = list(ctx.profile.group_keys) if (ctx.profile and ctx.profile.group_keys) else list(_GEO_GROUP_KEYS)

    raw_alerts: list[Alert] = []
    repo_spatial_tables_ctx: RepoSpatialTablesContext | None = None

    if ctx.tables:
        if not fast_gate:
            repo_spatial_tables_ctx = _build_repo_spatial_tables_ctx(ctx.tables, group_keys=group_keys)
            raw_alerts.extend(check_geo001_tabular(ctx.tables, group_keys=group_keys))
            raw_alerts.extend(check_geo002_tabular(ctx.tables))
        raw_alerts.extend(check_geo004_tabular(ctx.tables, profile=ctx.profile, tol=tol))

    for doc in ctx.code_docs:
        if not fast_gate:
            raw_alerts.extend(check_geo001_code(doc, repo_spatial_tables_ctx=repo_spatial_tables_ctx))
            raw_alerts.extend(check_geo002_code(doc))
        raw_alerts.extend(check_geo003_code(doc))
        if not fast_gate:
            raw_alerts.extend(check_geo004_code(doc, profile=ctx.profile))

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

    register_domain_checker(DOMAIN_NAME, check_geo_env_ts)
except ImportError:
    pass

__all__ = [
    "audit_geo_split_tables",
    "check_geo001_code",
    "check_geo001_matlab",
    "check_geo001_python",
    "check_geo001_r",
    "check_geo001_tabular",
    "check_geo002_code",
    "check_geo002_matlab",
    "check_geo002_python",
    "check_geo002_r",
    "check_geo002_tabular",
    "check_geo003_code",
    "check_geo003_matlab",
    "check_geo003_python",
    "check_geo003_r",
    "check_geo004_code",
    "check_geo004_tabular",
]
