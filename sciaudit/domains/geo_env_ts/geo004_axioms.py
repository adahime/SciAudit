"""Modular domain submodule `geo_env_ts.geo004_axioms` (SciAudit v1.0)."""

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
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, DomainCheckContext, ProfileSpec, TableData
from functools import partial
from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
    count_delims_outside_quotes as _count_r_delims,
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
    split_single_table as _ast_split_single_table,
    stem_key as _ast_stem_key,
    strip_r_comment as _strip_r_comment,
    to_float_scalar as _ast_to_float_scalar,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    ProfileSpec,
    Sequence,
    TableData,
    _GEO_GROUP_KEYS,
    _GEO_TARGET_COLS,
    _TEMPORAL_COL_RE,
    _norm_header,
    _pair_train_test_tables,
    _parse_matlab_statements,
    _parse_r_statements,
    _split_single_table,
    _to_float_scalar,
    _walk_live_nodes,
    ast,
    extract_numeric_matrix,
    math,
    np,
    re,
)


# =============================================================================
# 6. GEO-004 (P0 CRITICAL): Physical / Hydrological Axioms & Exact Feature Clones
# =============================================================================

# Strictly signed geoscience/climate quantities — NEVER flag negative values!
_GEO_SIGNED_UNBOUNDED_RE = re.compile(
    r"(?:^|_)(?:temperature|temp|t2m|sst|tmin|tmax|tmean|tavg|air_?temp|air_?temperature|"
    r"dewpoint|dew_?point|lst_?c|temp_?c|celsius|anomaly|anomalies|flux|nee|gpp|reco|"
    r"sensible_?heat|latent_?heat|net_?radiation|co2_?flux|ch4_?flux|heat_?flux|carbon_?flux|"
    r"mass_?balance|water_?balance|elevation|altitude|dem|lat|lon|lng|latitude|longitude|"
    r"spei|spi|pdsi|sc_?pdsi|enso|oni|nao|pdo|amo|iod|mjo|ao|aao|sam|"
    r"bias|pbias|mbe|me|mean_?bias|residual|residuals|resid|diff|difference|trend|slope|"
    r"u_?wind|v_?wind|u10|v10|zonal_?wind|meridional_?wind|vorticity|divergence|"
    r"sea_?level_?anomaly|sla|ssh)(?:$|_)",
    re.IGNORECASE,
)

# Modifiers indicating signed anomalies, differences, standardized scores, or sklearn neg_ scores
_GEO_SIGNED_MODIFIER_RE = re.compile(
    r"(?:^|_)(?:delta|diff|difference|anom|anomaly|bias|resid|residual|shift|change|gain|"
    r"improv|improvement|trend|slope|zscore|z_?score|standardized|normalized|scaled|signed|"
    r"neg|log|log10|log2|ln|corr|pearson|spearman|shap|grad|pct_?change|percent_?change|"
    r"signed_?error|pred_?minus_?obs|obs_?minus_?pred|int16|dn|x10000)(?:$|_)",
    re.IGNORECASE,
)

_GEO_SD_CI_SUFFIX_RE = re.compile(
    r"(?:^|_)(?:sd|std|stdev|std_?dev|se|sem|ci|ci_?lo|ci_?hi|ci_?low|ci_?high|ci_?lower|ci_?upper|"
    r"lci|uci|p_?val|pval|n|count|rank|fold|epoch|idx|id)$",
    re.IGNORECASE,
)

# Physical / Hydrological Axiom Column Matchers
_NSE_RE = re.compile(
    r"^(?:(?:test|val|valid|validation|train|cv|oof|mean|median|holdout|external|calib|verif|best|final|basin|station)_?)?"
    r"(?:nse|nash_?sutcliffe(?:_?efficiency)?)(?:_?(?:test|val|train|cv|score|mean|median|calib|verif))?$",
    re.IGNORECASE,
)
_KGE_RE = re.compile(
    r"^(?:(?:test|val|valid|validation|train|cv|oof|mean|median|holdout|external|calib|verif|best|final|basin|station)_?)?"
    r"(?:kge|kling_?gupta(?:_?efficiency)?)(?:_?(?:test|val|train|cv|score|mean|median|calib|verif))?$",
    re.IGNORECASE,
)
_GEO_R2_RE = re.compile(
    r"^(?:(?:test|val|valid|validation|train|cv|oof|mean|median|adj|adjusted|holdout|external|calib|verif|pred)_?)?"
    r"(?:r2|r_?2|r_?squared|r2_?score)(?:_?(?:test|val|train|cv|score|mean|calib|verif))?$",
    re.IGNORECASE,
)
_NDVI_EVI_RE = re.compile(
    r"^(?:(?:pred(?:icted)?|obs(?:erved)?|true|mean|median|max|min|summer|winter|annual|monthly|sentinel|landsat|modis|test|val|train)_?)?"
    r"(?:ndvi|evi)(?:_?(?:pred|obs|true|mean|median|max|min|val|test|train))?$",
    re.IGNORECASE,
)
_NONNEG_GEO_PHYS_RE = re.compile(
    r"^(?:(?:pred(?:icted)?|obs(?:erved)?|true|mean|median|max|min|daily|hourly|monthly|annual|total|surface|near_?surface|test|val|train)_?)?"
    r"(?:precip|precipitation|rainfall|rain|runoff|streamflow|discharge|wind_?speed|windspeed|"
    r"pm25|pm2_?5|pm10|aqi|soil_?moisture|snow_?depth|swe|aod)"
    r"(?:_?(?:mm|mm_?d|mm_?day|m3_?s|cms|cfs|m_?s|ug_?m3|pred|obs|true|mean|max|min|val|test|train))?$",
    re.IGNORECASE,
)
_RH_RE = re.compile(
    r"^(?:(?:pred(?:icted)?|obs(?:erved)?|true|mean|median|max|min|daily|hourly|surface|test|val|train)_?)?"
    r"(?:rh|rel_?humidity|relative_?humidity)(?:_?(?:pct|percent|frac|pred|obs|true|mean|val|test|train))?$",
    re.IGNORECASE,
)
_NONNEG_ERR_RE = re.compile(
    r"^(?:(?:test|val|valid|validation|train|cv|oof|mean|median|holdout|external|calib|verif|best|final)_?)?"
    r"(?:rmse|mae|mse|medae|mape|smape|nrmse|rrmse|root_?mean_?squared_?error|mean_?absolute_?error|mean_?squared_?error)"
    r"(?:_?(?:test|val|train|cv|mm|m3_?s|ug_?m3|mean|calib|verif))?$",
    re.IGNORECASE,
)

_INLINE_PM_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:±|\+/-|\+-)\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)
_INLINE_CI_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[\(\[]\s*(?:95%?\s*CI\s*[:=]?\s*)?"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:to|,|–|—|~|\s+-\s+|(?<=\d)-(?=\d))\s*"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[\)\]]\s*$",
    re.IGNORECASE,
)


def _clean_geo_col_name(raw_name: str) -> str:
    s = raw_name.strip().replace("²", "2").replace("³", "3").replace("Δ", "delta_").replace("δ", "delta_")
    s = re.sub(r"\bPM\s*2\.5\b", "pm25", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]\s*", " ", s).strip()
    return _norm_header(s)


def _is_geo_signed_exempt(raw_name: str, extra_signed: set[str]) -> bool:
    norm = _clean_geo_col_name(raw_name)
    raw_norm = _norm_header(raw_name.replace("Δ", "delta_").replace("δ", "delta_").replace("2.5", "25"))
    if not norm and not raw_norm:
        return True
    # Do NOT let `_GEO_SIGNED_MODIFIER_RE` exempt explicit error metrics (`rmse`, `mae`, `mean_absolute_error`)
    # unless explicitly prefixed with `neg_` (e.g. sklearn `neg_mean_absolute_error`) or `delta_`/`diff_`!
    if norm.startswith("neg_") or raw_norm.startswith("neg_"):
        return True
    if _NONNEG_ERR_RE.match(norm) or _NONNEG_ERR_RE.match(raw_norm):
        return False
    if norm in extra_signed or raw_norm in extra_signed:
        return True
    if _GEO_SIGNED_UNBOUNDED_RE.search(norm) or _GEO_SIGNED_UNBOUNDED_RE.search(raw_norm):
        return True
    if _GEO_SIGNED_MODIFIER_RE.search(norm) or _GEO_SIGNED_MODIFIER_RE.search(raw_norm):
        return True
    return False


def _classify_geo_physical_rule(
    raw_name: str,
    *,
    extra_signed: set[str],
    profile_bounds: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    if _is_geo_signed_exempt(raw_name, extra_signed):
        return None
    norm = _clean_geo_col_name(raw_name)
    raw_norm = _norm_header(raw_name.replace("²", "2").replace("2.5", "25"))
    raw_low = raw_name.lower()

    if _GEO_SD_CI_SUFFIX_RE.search(norm):
        return None
    if _NSE_RE.match(norm) or _NSE_RE.match(raw_norm):
        return ("nse", {"max": 1.0001, "inclusive_max": True})
    if _KGE_RE.match(norm) or _KGE_RE.match(raw_norm):
        return ("kge", {"max": 1.0001, "inclusive_max": True})
    if _GEO_R2_RE.match(norm) or _GEO_R2_RE.match(raw_norm):
        is_pct = "%" in raw_name or "pct" in raw_norm or "percent" in raw_norm
        return ("r2", {"max": 100.01 if is_pct else 1.0001, "inclusive_max": True})
    if _NDVI_EVI_RE.match(norm) or _NDVI_EVI_RE.match(raw_norm):
        if any(k in raw_low for k in ("scaled", "int16", "dn", "10000")):
            return None
        return ("ndvi_evi", {"min": -1.01, "max": 1.01, "inclusive_min": True, "inclusive_max": True, "tol": 0.0})
    if _RH_RE.match(norm) or _RH_RE.match(raw_norm):
        is_frac = any(k in raw_low for k in ("(0-1)", "(0,1)", "frac", "fraction"))
        return (
            "rh",
            {
                "min": 0.0,
                "max": 1.005 if is_frac else 100.5,
                "inclusive_min": True,
                "inclusive_max": True,
                "tol": 1e-6,
            },
        )
    if _NONNEG_GEO_PHYS_RE.match(norm) or _NONNEG_GEO_PHYS_RE.match(raw_norm):
        return ("nonneg_physical", {"min": 0.0, "inclusive_min": True, "tol": 1e-6})
    if _NONNEG_ERR_RE.match(norm) or _NONNEG_ERR_RE.match(raw_norm):
        return ("nonneg_error", {"min": 0.0, "inclusive_min": True, "tol": 1e-9})
    if profile_bounds:
        if norm in profile_bounds:
            return ("profile_bound", dict(profile_bounds[norm]))
        if raw_norm in profile_bounds:
            return ("profile_bound", dict(profile_bounds[raw_norm]))
    return None


def _check_geo_bound(val: float, kind: str, spec: dict[str, Any]) -> str | None:
    tol = float(spec.get("tol", 1e-6))
    min_v = spec.get("min")
    max_v = spec.get("max")
    if min_v is not None and val < float(min_v) - tol:
        if kind == "ndvi_evi":
            return f"NDVI/EVI below physical minimum ({val:g} < {float(min_v):g})"
        if kind == "rh":
            return f"negative relative humidity ({val:g} < 0)"
        if kind == "nonneg_physical":
            return f"negative non-negative physical quantity ({val:g} < 0)"
        if kind == "nonneg_error":
            return f"negative error metric ({val:g} < 0)"
        return f"value {val:g} below minimum {float(min_v):g}"
    if max_v is not None and val > float(max_v):
        if kind == "nse":
            return f"impossible NSE ({val:g} > 1.0001)"
        if kind == "kge":
            return f"impossible KGE ({val:g} > 1.0001)"
        if kind == "r2":
            return f"impossible R^2 ({val:g} > {float(max_v):g})"
        if kind == "ndvi_evi":
            return f"NDVI/EVI exceeds physical maximum ({val:g} > {float(max_v):g})"
        if kind == "rh":
            return f"impossible relative humidity ({val:g} > {float(max_v):g})"
        return f"value {val:g} exceeds maximum {float(max_v):g}"
    return None


def _extract_primary_num(cell: Any) -> float | None:
    f = _to_float_scalar(cell)
    if f is not None:
        return f
    if isinstance(cell, str):
        for rx in (_INLINE_PM_RE, _INLINE_CI_RE):
            m = rx.match(cell)
            if m:
                try:
                    v = float(m.group(1))
                    return v if math.isfinite(v) else None
                except ValueError:
                    return None
    return None


def _check_geo_feature_clones(
    train_table: TableData,
    test_table: TableData,
    *,
    exclude_cols: set[str],
    tol: float = 1e-10,
    file_label: str | None = None,
) -> list[Alert]:
    """Detect exact/near-exact continuous geospatial/environmental feature-vector clones across train & test."""
    tr_hdr = {_norm_header(h): h for h in train_table.headers}
    te_hdr = {_norm_header(h): h for h in test_table.headers}
    base_excl = set(exclude_cols) | {_norm_header(k) for k in _GEO_GROUP_KEYS}
    shared_all = [k for k in tr_hdr if k in te_hdr and k not in base_excl and not _TEMPORAL_COL_RE.match(k)]
    shared_no_tgt = [k for k in shared_all if k not in _GEO_TARGET_COLS]
    shared_norms = shared_no_tgt if len(shared_no_tgt) >= 4 else shared_all
    if len(shared_norms) < 4:
        return []

    eff_excl = base_excl | (_GEO_TARGET_COLS if len(shared_no_tgt) >= 4 else set())
    X_tr, _, tr_feats, _ = extract_numeric_matrix(train_table, exclude_cols=eff_excl)
    X_te, _, te_feats, _ = extract_numeric_matrix(test_table, exclude_cols=eff_excl)
    if X_tr.size == 0 or X_te.size == 0:
        return []

    tr_idx = {_norm_header(f): i for i, f in enumerate(tr_feats)}
    te_idx = {_norm_header(f): i for i, f in enumerate(te_feats)}
    common = [k for k in shared_norms if k in tr_idx and k in te_idx]
    if len(common) < 4:
        return []

    A = X_tr[:, [tr_idx[k] for k in common]]
    B = X_te[:, [te_idx[k] for k in common]]
    A = A[np.all(np.isfinite(A), axis=1)]
    B = B[np.all(np.isfinite(B), axis=1)]
    if A.shape[0] < 5 or B.shape[0] < 3:
        return []

    # High-cardinality continuous guard: ignore coarse discrete/integer weather flags or zero-heavy rainfall matrices!
    col_uniques = [int(np.unique(np.round(A[:, j], 6)).size) for j in range(A.shape[1])]
    if sum(1 for u in col_uniques if u >= 10) < 4:
        return []
    high_prec_cols = sum(1 for j in range(A.shape[1]) if np.any(np.abs(A[:, j] - np.round(A[:, j], 2)) > 1e-4))
    if high_prec_cols < 3:
        return []

    order = np.argsort(A[:, 0], kind="mergesort")
    A_sorted = A[order]
    col0 = A_sorted[:, 0]
    n_clones = 0
    for row in B:
        v0 = row[0]
        lo = int(np.searchsorted(col0, v0 - tol, side="left"))
        hi = int(np.searchsorted(col0, v0 + tol, side="right"))
        if lo < hi:
            cand = A_sorted[lo:hi]
            if np.any(np.all(np.abs(cand - row) <= tol, axis=1)):
                n_clones += 1

    min_clones = 2 if high_prec_cols >= 5 else 4
    clone_frac = n_clones / max(B.shape[0], 1)
    if n_clones >= min_clones and (clone_frac >= 0.02 or n_clones >= 4):
        return [
            Alert(
                rule_id="GEO-004",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title="Exact continuous geoscience/environmental feature-vector clones across train and test",
                message=(
                    f"{n_clones}/{B.shape[0]} ({clone_frac * 100:.1f}%) test rows share exact "
                    f"{len(common)}-dimensional continuous environmental profiles with training rows "
                    f"(`{train_table.name}` vs `{test_table.name}`)."
                ),
                file=file_label or test_table.source_file or train_table.source_file,
                location=f"{train_table.name} vs {test_table.name}",
                evidence={
                    "violation_type": "exact_train_test_clones",
                    "n_clones": n_clones,
                    "n_test_rows": int(B.shape[0]),
                    "n_features": len(common),
                    "clone_fraction": round(clone_frac, 4),
                },
            )
        ]
    return []


def check_geo004_tabular(
    tables: Sequence[TableData],
    *,
    profile: ProfileSpec | None = None,
    tol: float = 1e-10,
) -> list[Alert]:
    """GEO-004 Tabular check: physical/hydrological bounds (NSE/KGE/R²/NDVI/EVI/RH/precip/RMSE) & exact clones."""
    extra_signed = {_norm_header(c) for c in (profile.signed_unbounded_columns if profile else [])}
    profile_bounds = (
        {_norm_header(k): v for k, v in profile.physical_bounds.items()}
        if profile and profile.physical_bounds
        else None
    )
    alerts: list[Alert] = []

    for tbl in tables:
        if not tbl.headers or not tbl.rows:
            continue

        # 1. Column-wise physical/hydrological axiom checks
        clean_hdr_set = {_norm_header(h) for h in tbl.headers}
        has_chem_substituent_hdrs = bool(clean_hdr_set & {"r1", "r3", "r4"})
        for col_idx, hdr in enumerate(tbl.headers):
            rule = _classify_geo_physical_rule(hdr, extra_signed=extra_signed, profile_bounds=profile_bounds)
            if rule is None:
                continue
            kind, spec = rule
            if kind == "r2" and _norm_header(hdr) == "r2" and has_chem_substituent_hdrs:
                continue
            # NASA MODIS/Landsat scaled int16 vegetation indices store NDVI/EVI as value * 10000 in [-2000, 10000].
            if kind == "ndvi_evi" or _norm_header(hdr) in ("ndvi", "evi", "ndwi", "nbr", "ndsi", "savi"):
                col_vals = [
                    v for r in tbl.rows if col_idx < len(r)
                    for v in (_extract_primary_num(r[col_idx]),)
                    if v is not None
                ]
                if (
                    len(col_vals) >= 5
                    and all(abs(v - round(v)) < 1e-9 for v in col_vals)
                    and max(col_vals) > 100.0
                    and max(col_vals) <= 10000.0
                    and min(col_vals) >= -2000.0
                ):
                    continue
            violations: list[tuple[int, float, str]] = []
            for r_idx, row in enumerate(tbl.rows):
                if col_idx >= len(row):
                    continue
                val = _extract_primary_num(row[col_idx])
                if val is None:
                    continue
                rsn = _check_geo_bound(val, kind, spec)
                if rsn is not None:
                    violations.append((r_idx + 2, val, rsn))
            if violations:
                r0, v0, rsn0 = violations[0]
                alerts.append(
                    Alert(
                        rule_id="GEO-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Physical/hydrological axiom violation in column `{hdr}`",
                        message=(
                            f"Column `{hdr}` in `{tbl.name}` contains {len(violations)} physically or "
                            f"mathematically impossible value(s): first at row {r0} ({rsn0})."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{hdr}` row {r0}",
                        evidence={
                            "violation_type": kind,
                            "column": hdr,
                            "n_violations": len(violations),
                            "first_row": r0,
                            "first_value": v0,
                            "examples": [{"row": r, "value": v, "reason": rs} for r, v, rs in violations[:5]],
                        },
                    )
                )

        # 2. Row-oriented summary tables (e.g. col 0 = `Metric`, col 1..k = models/stations)
        first_norm = _norm_header(tbl.headers[0]) if tbl.headers else ""
        if len(tbl.headers) >= 2 and first_norm in (
            "metric", "metrics", "variable", "variables", "index", "indices",
            "property", "parameter", "measure", "indicator", "name",
        ):
            row_labels_clean = {_norm_header(r[0]) for r in tbl.rows if r and isinstance(r[0], str)}
            has_chem_substituent_rows = bool(row_labels_clean & {"r1", "r3", "r4"})
            for r_idx, row in enumerate(tbl.rows):
                if not row or not isinstance(row[0], str):
                    continue
                row_lbl = row[0].strip()
                rule = _classify_geo_physical_rule(row_lbl, extra_signed=extra_signed, profile_bounds=profile_bounds)
                if rule is None:
                    continue
                kind, spec = rule
                if kind == "r2" and _norm_header(row_lbl) == "r2" and has_chem_substituent_rows:
                    continue
                for c_idx in range(1, min(len(row), len(tbl.headers))):
                    c_hdr = tbl.headers[c_idx]
                    c_norm = _norm_header(c_hdr)
                    if _GEO_SD_CI_SUFFIX_RE.search(c_norm) or _GEO_SIGNED_MODIFIER_RE.search(c_norm):
                        continue
                    val = _extract_primary_num(row[c_idx])
                    if val is None:
                        continue
                    rsn = _check_geo_bound(val, kind, spec)
                    if rsn is not None:
                        alerts.append(
                            Alert(
                                rule_id="GEO-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title=f"Physical/hydrological axiom violation for `{row_lbl}`",
                                message=f"Row `{row_lbl}` / column `{c_hdr}` in `{tbl.name}` reports an impossible value ({rsn}).",
                                file=tbl.source_file,
                                location=f"{tbl.name} row {r_idx + 2} (`{row_lbl}`, `{c_hdr}`)",
                                evidence={
                                    "violation_type": kind,
                                    "metric_row": row_lbl,
                                    "column": c_hdr,
                                    "value": val,
                                    "reason": rsn,
                                },
                            )
                        )
                        break

        # 3. Single-table `split` column exact continuous clones
        sp = _split_single_table(tbl)
        if sp is not None:
            alerts.extend(_check_geo_feature_clones(sp[0], sp[1], exclude_cols={_norm_header(sp[2])}, tol=tol, file_label=tbl.source_file))

    # 4. Paired train/test tables exact continuous clones
    for tr, te in _pair_train_test_tables(tables):
        alerts.extend(_check_geo_feature_clones(tr, te, exclude_cols=set(), tol=tol))

    return alerts


def _extract_signed_const(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _extract_signed_const(node.operand)
        if inner is not None:
            return -inner if isinstance(node.op, ast.USub) else inner
    return None


def check_geo004_code(doc: CodeDocument, *, profile: ProfileSpec | None = None) -> list[Alert]:
    """GEO-004 Code check: hardcoded impossible physical/hydrological constants in Python, R & MATLAB."""
    extra_signed = {_norm_header(c) for c in (profile.signed_unbounded_columns if profile else [])}
    profile_bounds = (
        {_norm_header(k): v for k, v in profile.physical_bounds.items()}
        if profile and profile.physical_bounds
        else None
    )
    alerts: list[Alert] = []

    if doc.language == "python":
        tree = doc.parsed_ast()
        if tree is None:
            return []
        for node in _walk_live_nodes(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                vname = node.targets[0].id
                val = _extract_signed_const(node.value)
                if val is None:
                    continue
                # Skip common sentinel/init values like `best_nse = -999`, `min_rmse = 1e9`, `ndvi = -9999`
                if abs(val) >= 999.0 or vname.lower().startswith(("best_", "min_", "max_", "init_", "default_", "fill_", "nodata")):
                    continue
                rule = _classify_geo_physical_rule(vname, extra_signed=extra_signed, profile_bounds=profile_bounds)
                if rule is None:
                    continue
                rsn = _check_geo_bound(val, rule[0], rule[1])
                if rsn is not None:
                    lineno = getattr(node, "lineno", 1)
                    alerts.append(
                        Alert(
                            rule_id="GEO-004",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title=f"Hardcoded physically impossible `{vname}` value",
                            message=f"Assignment `{vname} = {val:g}` at {doc.format_location(lineno)} violates physical/hydrological axiom ({rsn}).",
                            file=doc.path,
                            location=doc.format_location(lineno),
                            evidence={"language": "python", "violation_type": rule[0], "variable": vname, "value": val, "reason": rsn},
                        )
                    )
        return alerts

    if doc.language in ("r", "matlab"):
        stmts = _parse_r_statements(doc.source) if doc.language == "r" else _parse_matlab_statements(doc.source)
        assign_re = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:<-|=)\s*([+-]?\d+(?:\.\d+)?)\s*;?\s*$")
        for st in stmts:
            m = assign_re.match(st.text)
            if not m:
                continue
            vname, vstr = m.group(1), m.group(2)
            if vname.lower().startswith(("best_", "min_", "max_", "init_", "default_", "fill_", "nodata")):
                continue
            try:
                val = float(vstr)
            except ValueError:
                continue
            if abs(val) >= 999.0:
                continue
            rule = _classify_geo_physical_rule(vname, extra_signed=extra_signed, profile_bounds=profile_bounds)
            if rule is None:
                continue
            rsn = _check_geo_bound(val, rule[0], rule[1])
            if rsn is not None:
                alerts.append(
                    Alert(
                        rule_id="GEO-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Hardcoded physically impossible `{vname}` value",
                        message=f"Assignment `{vname} = {val:g}` at {doc.format_location(st.lineno)} violates physical/hydrological axiom ({rsn}).",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": doc.language, "violation_type": rule[0], "variable": vname, "value": val, "reason": rsn},
                    )
                )

    return alerts
