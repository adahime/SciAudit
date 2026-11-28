"""Modular domain submodule `materials_chem.mat004_axioms` (SciAudit v1.0)."""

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
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    Path,
    ProfileSpec,
    Sequence,
    TableData,
    _NA_TOKENS,
    _ast_to_float_scalar,
    _norm_header,
    _walk_live_nodes,
    ast,
    math,
    partial,
    re,
)


# =============================================================================
# 5. MAT-004: Physical Axiom & Metric Sanity Violations
# =============================================================================

# Strictly signed / unbounded chemistry & materials properties (NEVER flag negative values!)
_SIGNED_UNBOUNDED_RE = re.compile(
    r"(?:^|_)(?:formation_?energy|e_?form|e_?f|delta_?[ehgfu]|deltag|deltah|deltae|"
    r"gibbs|free_?energy|adsorption_?energy|e_?ads|binding_?energy|e_?bind|cohesive_?energy|"
    r"reaction_?energy|activation_?barrier_?shift|total_?energy|dft_?energy|energy_?per_?atom|"
    r"potential_?energy|interaction_?energy|solvation_?energy|hydration_?energy|lattice_?energy|"
    r"log_?p|clogp|xlogp|alogp|mlogp|log_?s|logs|log_?solubility|log_?d|logd|log_?k|"
    r"homo|lumo|e_?homo|e_?lumo|fermi|e_?fermi|vbm|cbm|d_?band_?center|band_?center|"
    r"enthalpy|entropy|seebeck|magmom|magnetic_?moment|spin_?density|charge|formal_?charge|"
    r"partial_?charge|bader|mulliken|hirshfeld|chemical_?potential|overpotential_?shift|"
    r"e_?above_?hull|energy_?above_?hull)(?:$|_)",
    re.IGNORECASE,
)

# Modifiers indicating differences, residuals, logs, standardized scores, or sklearn neg_ scores
_SIGNED_MODIFIER_RE = re.compile(
    r"(?:^|_)(?:delta|diff|difference|err|error|resid|residual|bias|shift|change|gain|"
    r"improv|improvement|reduction|log|log10|log2|ln|zscore|z_?score|standardized|"
    r"normalized|scaled|signed|neg|slope|coef|coeff|corr|pearson|spearman|shap|grad|"
    r"derivative|dos|density_?of_?states|charge_?density|electron_?density|prob_?density|"
    r"kernel_?density|spin_?density|relative|pct_?change|percent_?change|pred_?minus_?true|"
    r"true_?minus_?pred|computational_?efficiency|time_?efficiency|sample_?efficiency)(?:$|_)",
    re.IGNORECASE,
)

# Physical & mathematical axiom matchers
_BAND_GAP_RE = re.compile(
    r"(?:^|_)(?:(?:pred(?:icted)?|true|actual|dft|exp|calc|test|val|train|mean|median|"
    r"optical|electronic|direct|indirect|fundamental|hse|pbe|gw)_?)?"
    r"(?:band_?gap|egap|e_?gap)(?:_?ev|_?pred|_?true|_?dft|_?exp|_?calc)?$",
    re.IGNORECASE,
)
_POS_PHYSICAL_RE = re.compile(
    r"(?:^|_)(?:(?:pred(?:icted)?|true|dft|exp|calc|crystal|mass|bulk|theoretical|cell|atomic)_?)?"
    r"(?:density|volume|volume_?per_?atom|molecular_?weight|mol_?wt|molar_?mass)"
    r"(?:_?g_?cm3|_?gcc|_?a3|_?da|_?pred|_?true)?$",
    re.IGNORECASE,
)
_R2_RE = re.compile(
    r"(?:^|_)(?:(?:test|val|valid|validation|train|cv|oof|mean|median|adj|adjusted|holdout|external|pred)_?)?"
    r"(?:r2|r_?2|r_?squared|r2_?score)(?:_?(?:test|val|train|cv|score|mean))?$",
    re.IGNORECASE,
)
_NONNEG_ERR_METRIC_RE = re.compile(
    r"(?:^|_)(?:(?:test|val|valid|validation|train|cv|oof|mean|median|holdout|external|best|final)_?)?"
    r"(?:mae|rmse|mse|medae|mape|rmspe|msle|rmsle|mean_?absolute_?error|root_?mean_?squared_?error|"
    r"mean_?squared_?error)(?:_?(?:test|val|train|cv|ev|mev|kcal|kj|mean))?$",
    re.IGNORECASE,
)
_EFFICIENCY_RE = re.compile(
    r"(?:^|_)(?:(?:pred(?:icted)?|true|exp|max|best|mean|test|val|solar|cell|device|catalyst)?_?)?"
    r"(?:efficiency|pce|power_?conversion_?efficiency|faradaic_?efficiency|fe_?pct|"
    r"coulombic_?efficiency|quantum_?yield|plqy|eqe|iqe)(?:_?pct|_?percent|_?frac)?$",
    re.IGNORECASE,
)
_SD_COL_RE = re.compile(
    r"(?:^|_)(?:sd|std|stdev|std_?dev|mae_?sd|mae_?std|rmse_?sd|rmse_?std|r2_?sd|r2_?std|"
    r"cv_?sd|cv_?std|boot_?sd|boot_?std|test_?sd|test_?std|val_?sd|val_?std)(?:$|_)",
    re.IGNORECASE,
)
_CI_LO_COL_RE = re.compile(
    r"(?:^|_)(?:(?:95_?)?ci_?(?:lo|low|lower|min)|(?:lo|low|lower)_?(?:95_?)?ci|lci|lower_?bound)(?:$|_)",
    re.IGNORECASE,
)
_CI_HI_COL_RE = re.compile(
    r"(?:^|_)(?:(?:95_?)?ci_?(?:hi|high|higher|up|upper|max)|(?:hi|high|up|upper)_?(?:95_?)?ci|uci|upper_?bound)(?:$|_)",
    re.IGNORECASE,
)
_NON_CI_COL_RE = re.compile(
    r"(?:mean\s*\(\s*sd|median\s*\(\s*(?:iqr|range)|n\s*\(\s*%|count\s*\(\s*%|\biqr\b|\brange\b)",
    re.IGNORECASE,
)

# Inline CI & ± patterns supporting signed negative numbers cleanly
# e.g. "0.14 (0.19 to 0.09)", "0.85 [0.89, 0.79]", "-1.52 (-1.65 to -1.39)", "0.14 (0.19 - 0.09)"
_INLINE_CI_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"[\(\[]\s*(?:95%?\s*CI\s*[:=]?\s*)?"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(?:to|,|–|—|~|\s+-\s+|(?<=\d)-(?=\d))\s*"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[\)\]]\s*$",
    re.IGNORECASE,
)
_INTERVAL_ONLY_RE = re.compile(
    r"^\s*[\(\[]\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(?:to|,|–|—|~|\s+-\s+|(?<=\d)-(?=\d))\s*"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[\)\]]\s*$",
    re.IGNORECASE,
)
_INLINE_PM_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:±|\+/-|\+-)\s*"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)


_to_float_scalar = partial(_ast_to_float_scalar, na_tokens=_NA_TOKENS)


def _clean_metric_name(raw_name: str) -> str:
    """Normalize superscripts, Greek deltas, and strip trailing unit brackets like `(eV/atom)`."""
    s = raw_name.strip()
    s = s.replace("²", "2").replace("³", "3").replace("Δ", "delta_").replace("δ", "delta_")
    # Strip parenthetical or bracketed unit annotations (e.g. `(eV)`, `(g/cm3)`, `[%]`)
    s = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]\s*", " ", s).strip()
    return _norm_header(s)


def _is_signed_exempt(raw_name: str, extra_signed: set[str]) -> bool:
    norm = _clean_metric_name(raw_name)
    raw_norm = _norm_header(raw_name.replace("Δ", "delta_").replace("δ", "delta_"))
    if not norm and not raw_norm:
        return True
    if norm in extra_signed or raw_norm in extra_signed:
        return True
    if _SIGNED_UNBOUNDED_RE.search(norm) or _SIGNED_UNBOUNDED_RE.search(raw_norm):
        return True
    if _SIGNED_MODIFIER_RE.search(norm) or _SIGNED_MODIFIER_RE.search(raw_norm):
        return True
    return False


def _classify_physical_rule(
    raw_name: str,
    *,
    extra_signed: set[str],
    profile_bounds: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Return `(axiom_kind, spec)` if column/metric name has a strict physical/math bound."""
    if _is_signed_exempt(raw_name, extra_signed):
        return None

    norm = _clean_metric_name(raw_name)
    raw_norm = _norm_header(raw_name.replace("²", "2").replace("³", "3"))
    raw_low = raw_name.lower()

    # Do not confuse SD/CI columns with the raw metric value
    if _SD_COL_RE.search(norm) or _CI_LO_COL_RE.search(norm) or _CI_HI_COL_RE.search(norm):
        return None
    if re.search(r"(?:^|_)(?:sd|std|se|sem|ci|p_?val|pval|n|count|rank|fold|epoch|idx|id)$", norm):
        return None

    if _BAND_GAP_RE.match(norm) or _BAND_GAP_RE.match(raw_norm):
        return ("band_gap", {"min": 0.0, "inclusive_min": True, "tol": 1e-6})

    if _POS_PHYSICAL_RE.match(norm) or _POS_PHYSICAL_RE.match(raw_norm):
        return ("positive_physical", {"min": 0.0, "inclusive_min": False, "tol": 1e-9})

    if _R2_RE.match(norm) or _R2_RE.match(raw_norm):
        is_pct = "%" in raw_name or "pct" in raw_norm or "percent" in raw_norm
        return ("r2", {"max": 100.01 if is_pct else 1.0001, "inclusive_max": True})

    if _NONNEG_ERR_METRIC_RE.match(norm) or _NONNEG_ERR_METRIC_RE.match(raw_norm):
        return ("nonneg_error", {"min": 0.0, "inclusive_min": True, "tol": 1e-9})

    if _EFFICIENCY_RE.match(norm) or _EFFICIENCY_RE.match(raw_norm):
        is_frac = any(k in raw_low for k in ("(0-1)", "(0,1)", "fraction", "_frac"))
        return (
            "efficiency",
            {
                "min": 0.0,
                "max": 1.005 if is_frac else 100.5,
                "inclusive_min": True,
                "inclusive_max": True,
                "tol": 1e-6,
            },
        )

    # Check explicit profile physical_bounds exact key match
    if profile_bounds:
        if norm in profile_bounds:
            return ("profile_bound", dict(profile_bounds[norm]))
        if raw_norm in profile_bounds:
            return ("profile_bound", dict(profile_bounds[raw_norm]))

    return None


def _check_value_against_bound(
    val: float,
    kind: str,
    spec: dict[str, Any],
) -> str | None:
    """Return a concise violation reason string if `val` violates `(kind, spec)`, else None."""
    tol = float(spec.get("tol", 1e-6))
    min_v = spec.get("min")
    max_v = spec.get("max")
    inc_min = bool(spec.get("inclusive_min", True))
    inc_max = bool(spec.get("inclusive_max", True))

    if min_v is not None:
        mv = float(min_v)
        if inc_min:
            if val < mv - tol:
                if kind == "band_gap":
                    return f"negative band gap ({val:g} < 0)"
                if kind == "nonneg_error":
                    return f"negative error metric ({val:g} < 0)"
                if kind == "efficiency":
                    return f"negative efficiency ({val:g} < 0)"
                return f"value {val:g} below minimum bound {mv:g}"
        else:
            if val <= mv + tol:
                return f"non-positive physical quantity ({val:g} <= {mv:g})"

    if max_v is not None:
        xv = float(max_v)
        if inc_max:
            if val > xv:
                if kind == "r2":
                    return f"impossible R^2 ({val:g} > {xv:g})"
                if kind == "efficiency":
                    return f"impossible efficiency ({val:g} > {xv:g})"
                return f"value {val:g} exceeds maximum bound {xv:g}"
        else:
            if val >= xv:
                return f"value {val:g} >= upper bound {xv:g}"

    return None


def _extract_primary_number_from_cell(cell: Any) -> float | None:
    """Extract primary numeric value from scalar, `val ± sd`, or `val (lo - hi)` cell."""
    f = _to_float_scalar(cell)
    if f is not None:
        return f
    if isinstance(cell, str):
        m_pm = _INLINE_PM_RE.match(cell)
        if m_pm:
            try:
                return float(m_pm.group(1))
            except ValueError:
                return None
        m_ci = _INLINE_CI_RE.match(cell)
        if m_ci:
            try:
                return float(m_ci.group(1))
            except ValueError:
                return None
    return None


def _pair_ci_columns(headers: list[str]) -> list[tuple[int, int, int | None, str]]:
    """Find paired (lo_idx, hi_idx, optional_est_idx, prefix_label) CI columns."""
    norm_hdrs = [_norm_header(h) for h in headers]
    lo_cols: list[tuple[int, str]] = []
    hi_cols: list[tuple[int, str]] = []

    for idx, nh in enumerate(norm_hdrs):
        if _CI_LO_COL_RE.search(nh):
            prefix = _CI_LO_COL_RE.sub("", nh).strip("_")
            lo_cols.append((idx, prefix))
        elif _CI_HI_COL_RE.search(nh):
            prefix = _CI_HI_COL_RE.sub("", nh).strip("_")
            hi_cols.append((idx, prefix))

    pairs: list[tuple[int, int, int | None, str]] = []
    used_hi: set[int] = set()
    for lo_idx, lo_pref in lo_cols:
        matched_hi: int | None = None
        for hi_idx, hi_pref in hi_cols:
            if hi_idx in used_hi:
                continue
            if lo_pref == hi_pref:
                matched_hi = hi_idx
                break
        if matched_hi is None and len(lo_cols) == 1 and len(hi_cols) == 1:
            matched_hi = hi_cols[0][0]
        if matched_hi is not None:
            used_hi.add(matched_hi)
            est_idx: int | None = None
            if lo_pref:
                for idx, nh in enumerate(norm_hdrs):
                    if idx not in (lo_idx, matched_hi) and nh == lo_pref:
                        est_idx = idx
                        break
            elif lo_idx > 0:
                has_nearby_mean = any(
                    0 <= m_i < len(norm_hdrs)
                    and m_i not in (lo_idx, matched_hi)
                    and bool(re.search(r"(?:^|_)mean(?:$|_)", norm_hdrs[m_i]))
                    for m_i in range(max(0, lo_idx - 3), min(len(norm_hdrs), max(lo_idx, matched_hi) + 3))
                )
                prev_nh = norm_hdrs[lo_idx - 1]
                if (
                    not _CI_LO_COL_RE.search(prev_nh)
                    and not _CI_HI_COL_RE.search(prev_nh)
                    and not _SD_COL_RE.search(prev_nh)
                    and not (has_nearby_mean and re.search(r"(?:^|_)median(?:$|_)", prev_nh))
                ):
                    if any(k in prev_nh for k in ("mae", "rmse", "mse", "r2", "auc", "acc", "f1", "eff", "pce", "est", "mean", "val", "score", "band_gap")):
                        est_idx = lo_idx - 1
            pairs.append((lo_idx, matched_hi, est_idx, lo_pref or f"{headers[lo_idx]}/{headers[matched_hi]}"))
    return pairs


def check_mat004_tabular(
    tables: Sequence[TableData],
    *,
    profile: ProfileSpec | None = None,
) -> list[Alert]:
    """MAT-004 Tabular check: physical bounds, metric sanity, inverted CIs, and machine-epsilon SDs."""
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
        tbl_label_low = f"{tbl.name} {Path(tbl.source_file).name if tbl.source_file else ''}".lower()
        is_scaled_table = bool(
            re.search(r"(?:^|[_\-\s])(?:scaled|zscore|z_scored|standardized|standardised|normalized|normalised)(?:$|[_\-\s.])", tbl_label_low)
        )

        # --- 1. Column-wise physical axiom & metric bound checks ---
        clean_hdr_set = {_clean_metric_name(h) for h in tbl.headers}
        has_chem_substituent_hdrs = bool(clean_hdr_set & {"r1", "r3", "r4"})
        for col_idx, hdr in enumerate(tbl.headers):
            bound_info = _classify_physical_rule(
                hdr, extra_signed=extra_signed, profile_bounds=profile_bounds
            )
            if bound_info is None:
                continue
            kind, spec = bound_info
            # Chemical substituent R-group columns (R1, R2, R3, R4) are NOT R^2 determination coefficients!
            if kind == "r2" and _clean_metric_name(hdr) == "r2" and has_chem_substituent_hdrs:
                continue
            # Z-scored / standardized descriptor exports legitimately take negative values for positive physical descriptors
            if is_scaled_table and kind == "positive_physical":
                continue
            violations: list[tuple[int, float, str]] = []
            for r_idx, row in enumerate(tbl.rows):
                if col_idx >= len(row):
                    continue
                val = _extract_primary_number_from_cell(row[col_idx])
                if val is None:
                    continue
                reason = _check_value_against_bound(val, kind, spec)
                if reason is not None:
                    violations.append((r_idx + 2, val, reason))

            if violations:
                first_row, first_val, first_reason = violations[0]
                alerts.append(
                    Alert(
                        rule_id="MAT-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Physical axiom / metric bound violation in column `{hdr}`",
                        message=(
                            f"Column `{hdr}` in `{tbl.name}` contains {len(violations)} physically or "
                            f"mathematically impossible value(s): first at row {first_row} ({first_reason})."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{hdr}` row {first_row}",
                        evidence={
                            "violation_type": kind,
                            "column": hdr,
                            "n_violations": len(violations),
                            "first_row": first_row,
                            "first_value": first_val,
                            "examples": [
                                {"row": r, "value": v, "reason": rsn}
                                for r, v, rsn in violations[:5]
                            ],
                        },
                    )
                )

        # --- 2. Row-oriented metric summary tables (e.g. col 0 = `Metric`, col 1..k = models) ---
        first_hdr_norm = _norm_header(tbl.headers[0]) if tbl.headers else ""
        if len(tbl.headers) >= 2 and first_hdr_norm in (
            "metric",
            "metrics",
            "property",
            "properties",
            "measure",
            "quantity",
            "name",
            "parameter",
            "target",
        ):
            row_labels_clean = {
                _clean_metric_name(r[0]) for r in tbl.rows if r and isinstance(r[0], str)
            }
            has_chem_substituent_rows = bool(row_labels_clean & {"r1", "r3", "r4"})
            for r_idx, row in enumerate(tbl.rows):
                if not row or not isinstance(row[0], str):
                    continue
                row_label = row[0].strip()
                bound_info = _classify_physical_rule(
                    row_label, extra_signed=extra_signed, profile_bounds=profile_bounds
                )
                if bound_info is None:
                    continue
                kind, spec = bound_info
                if kind == "r2" and _clean_metric_name(row_label) == "r2" and has_chem_substituent_rows:
                    continue
                for c_idx in range(1, min(len(row), len(tbl.headers))):
                    c_hdr = tbl.headers[c_idx]
                    c_norm = _norm_header(c_hdr)
                    if _SD_COL_RE.search(c_norm) or _SIGNED_MODIFIER_RE.search(c_norm):
                        continue
                    val = _extract_primary_number_from_cell(row[c_idx])
                    if val is None:
                        continue
                    reason = _check_value_against_bound(val, kind, spec)
                    if reason is not None:
                        alerts.append(
                            Alert(
                                rule_id="MAT-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title=f"Physical axiom / metric bound violation for `{row_label}`",
                                message=(
                                    f"Row `{row_label}` / column `{c_hdr}` in `{tbl.name}` reports "
                                    f"an impossible value ({reason})."
                                ),
                                file=tbl.source_file,
                                location=f"{tbl.name} row {r_idx + 2} (`{row_label}`, `{c_hdr}`)",
                                evidence={
                                    "violation_type": kind,
                                    "metric_row": row_label,
                                    "column": c_hdr,
                                    "value": val,
                                    "reason": reason,
                                },
                            )
                        )
                        break

        # --- 3. Paired CI columns (`ci_low`, `ci_high`, optional `estimate`) ---
        for lo_idx, hi_idx, est_idx, label in _pair_ci_columns(tbl.headers):
            inverted_hits: list[dict[str, Any]] = []
            outside_hits: list[dict[str, Any]] = []
            for r_idx, row in enumerate(tbl.rows):
                if lo_idx >= len(row) or hi_idx >= len(row):
                    continue
                lo_v = _to_float_scalar(row[lo_idx])
                hi_v = _to_float_scalar(row[hi_idx])
                if lo_v is None or hi_v is None:
                    continue
                if lo_v > hi_v + 1e-9:
                    inverted_hits.append({"row": r_idx + 2, "low": lo_v, "high": hi_v})
                elif est_idx is not None and est_idx < len(row):
                    est_v = _to_float_scalar(row[est_idx])
                    if est_v is not None and (est_v < lo_v - 1e-6 or est_v > hi_v + 1e-6):
                        outside_hits.append(
                            {"row": r_idx + 2, "estimate": est_v, "low": lo_v, "high": hi_v}
                        )
            if inverted_hits:
                h0 = inverted_hits[0]
                alerts.append(
                    Alert(
                        rule_id="MAT-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Inverted confidence interval in `{label}`",
                        message=(
                            f"`{tbl.name}` has {len(inverted_hits)} row(s) with CI lower > upper "
                            f"in `{label}` (first at row {h0['row']}: [{h0['low']:g}, {h0['high']:g}])."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} [{label}] row {h0['row']}",
                        evidence={
                            "violation_type": "inverted_ci",
                            "label": label,
                            "n_violations": len(inverted_hits),
                            "examples": inverted_hits[:5],
                        },
                    )
                )
            if outside_hits:
                h0 = outside_hits[0]
                alerts.append(
                    Alert(
                        rule_id="MAT-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="HIGH",
                        priority="P0",
                        title=f"Point estimate outside reported confidence interval in `{label}`",
                        message=(
                            f"`{tbl.name}` has {len(outside_hits)} row(s) where point estimate lies "
                            f"outside [{label}] CI (first at row {h0['row']}: {h0['estimate']:g} "
                            f"not in [{h0['low']:g}, {h0['high']:g}])."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} [{label}] row {h0['row']}",
                        evidence={
                            "violation_type": "estimate_outside_ci",
                            "label": label,
                            "n_violations": len(outside_hits),
                            "examples": outside_hits[:5],
                        },
                    )
                )

        # --- 4. Inline CI cells & inline `mean ± sd` cells + explicit SD columns ---
        for col_idx, hdr in enumerate(tbl.headers):
            nh = _norm_header(hdr)
            is_sd_col = bool(_SD_COL_RE.search(nh))
            skip_inline_ci = bool(_NON_CI_COL_RE.search(hdr))

            eps_sd_hits: list[dict[str, Any]] = []
            neg_sd_hits: list[dict[str, Any]] = []
            inline_inv_ci: list[dict[str, Any]] = []
            inline_out_ci: list[dict[str, Any]] = []

            for r_idx, row in enumerate(tbl.rows):
                if col_idx >= len(row):
                    continue
                cell = row[col_idx]
                if cell is None:
                    continue

                if is_sd_col:
                    sd_val = _to_float_scalar(cell)
                    if sd_val is not None:
                        if sd_val < -1e-12:
                            neg_sd_hits.append({"row": r_idx + 2, "sd": sd_val})
                        elif 0.0 < sd_val <= 1e-12:
                            eps_sd_hits.append({"row": r_idx + 2, "sd": sd_val})
                    continue

                if isinstance(cell, str):
                    s = cell.strip()
                    if not s:
                        continue
                    m_pm = _INLINE_PM_RE.match(s)
                    if m_pm:
                        try:
                            sd_v = float(m_pm.group(2))
                            if sd_v < -1e-12:
                                neg_sd_hits.append({"row": r_idx + 2, "cell": s, "sd": sd_v})
                            elif 0.0 < sd_v <= 1e-12:
                                eps_sd_hits.append({"row": r_idx + 2, "cell": s, "sd": sd_v})
                        except ValueError:
                            pass
                        continue

                    if not skip_inline_ci:
                        m_ci = _INLINE_CI_RE.match(s)
                        if m_ci:
                            try:
                                est_v = float(m_ci.group(1))
                                lo_v = float(m_ci.group(2))
                                hi_v = float(m_ci.group(3))
                                if lo_v > hi_v + 1e-9:
                                    inline_inv_ci.append(
                                        {"row": r_idx + 2, "cell": s, "low": lo_v, "high": hi_v}
                                    )
                                elif est_v < lo_v - 1e-6 or est_v > hi_v + 1e-6:
                                    inline_out_ci.append(
                                        {
                                            "row": r_idx + 2,
                                            "cell": s,
                                            "estimate": est_v,
                                            "low": lo_v,
                                            "high": hi_v,
                                        }
                                    )
                            except ValueError:
                                pass
                            continue
                        m_iv = _INTERVAL_ONLY_RE.match(s)
                        if m_iv:
                            try:
                                lo_v = float(m_iv.group(1))
                                hi_v = float(m_iv.group(2))
                                if lo_v > hi_v + 1e-9:
                                    inline_inv_ci.append(
                                        {"row": r_idx + 2, "cell": s, "low": lo_v, "high": hi_v}
                                    )
                            except ValueError:
                                pass

            if neg_sd_hits:
                h0 = neg_sd_hits[0]
                alerts.append(
                    Alert(
                        rule_id="MAT-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Mathematically impossible negative standard deviation in `{hdr}`",
                        message=(
                            f"Column `{hdr}` in `{tbl.name}` reports negative SD ({h0['sd']:g}) at row {h0['row']}."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{hdr}` row {h0['row']}",
                        evidence={
                            "violation_type": "negative_sd",
                            "column": hdr,
                            "n_violations": len(neg_sd_hits),
                            "examples": neg_sd_hits[:5],
                        },
                    )
                )
            if eps_sd_hits:
                h0 = eps_sd_hits[0]
                alerts.append(
                    Alert(
                        rule_id="MAT-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="HIGH",
                        priority="P0",
                        title=f"Machine-epsilon standard deviation in `{hdr}` (degenerate resampling)",
                        message=(
                            f"Column `{hdr}` in `{tbl.name}` reports positive machine-epsilon SD "
                            f"({h0['sd']:.3e}) at row {h0['row']}, characteristic of fixed-seed bootstrap/CV collapse."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{hdr}` row {h0['row']}",
                        evidence={
                            "violation_type": "machine_epsilon_sd",
                            "column": hdr,
                            "n_violations": len(eps_sd_hits),
                            "examples": eps_sd_hits[:5],
                        },
                    )
                )
            if inline_inv_ci:
                h0 = inline_inv_ci[0]
                alerts.append(
                    Alert(
                        rule_id="MAT-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Inverted inline confidence interval in `{hdr}`",
                        message=(
                            f"Column `{hdr}` in `{tbl.name}` contains inverted CI `{h0['cell']}` "
                            f"at row {h0['row']} (lower {h0['low']:g} > upper {h0['high']:g})."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{hdr}` row {h0['row']}",
                        evidence={
                            "violation_type": "inverted_ci",
                            "column": hdr,
                            "n_violations": len(inline_inv_ci),
                            "examples": inline_inv_ci[:5],
                        },
                    )
                )
            if inline_out_ci:
                h0 = inline_out_ci[0]
                alerts.append(
                    Alert(
                        rule_id="MAT-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="HIGH",
                        priority="P0",
                        title=f"Point estimate outside inline confidence interval in `{hdr}`",
                        message=(
                            f"Column `{hdr}` in `{tbl.name}` has estimate outside CI `{h0['cell']}` "
                            f"at row {h0['row']}."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{hdr}` row {h0['row']}",
                        evidence={
                            "violation_type": "estimate_outside_ci",
                            "column": hdr,
                            "n_violations": len(inline_out_ci),
                            "examples": inline_out_ci[:5],
                        },
                    )
                )

    return alerts


# --- MAT-004 Code Literal & Reported Result Sanity Checker ---

_SENTINEL_INT_VALUES: frozenset[float] = frozenset({-1.0, -99.0, -999.0, -9999.0, -99999.0})


def _extract_numeric_literal(node: ast.AST) -> float | None:
    """Extract a concrete numeric literal (including unary `-val`), ignoring non-literals."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        f = float(node.value)
        return f if math.isfinite(f) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _extract_numeric_literal(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def check_mat004_code(
    doc: CodeDocument,
    *,
    profile: ProfileSpec | None = None,
) -> list[Alert]:
    """MAT-004 Code AST check: hardcoded physically impossible reported properties/metrics/CIs/SDs.

    Strictly ignores:
      - Legitimate signed energies (formation_energy, delta_e, adsorption_energy, logP, deltaG, HOMO, LUMO)
      - Legitimate `abs()` in MAE/residual/energy-difference calculations
      - Comparisons / filtering (`if band_gap < 0:`) and loop sentinel initializers (`best_r2 = -1.0`, `band_gap = -1`)
      - Dead code (`if False:`) and comments
    """
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    extra_signed = {_norm_header(c) for c in (profile.signed_unbounded_columns if profile else [])}
    profile_bounds = (
        {_norm_header(k): v for k, v in profile.physical_bounds.items()}
        if profile and profile.physical_bounds
        else None
    )

    live_nodes = _walk_live_nodes(tree)
    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit_lit_violation(name: str, val: float, kind: str, reason: str, lineno: int) -> None:
        key = (f"{name}:{kind}", lineno)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="MAT-004",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title=f"Physically/mathematically impossible constant for `{name}`",
                message=(
                    f"Code assigns or reports `{name} = {val:g}` at {doc.format_location(lineno)} "
                    f"({reason})."
                ),
                file=doc.path,
                location=doc.format_location(lineno),
                evidence={
                    "violation_type": kind,
                    "identifier": name,
                    "value": val,
                    "reason": reason,
                },
            )
        )

    def _check_named_scalar(name: str, val: float, lineno: int, *, in_dict: bool) -> None:
        norm = _norm_header(name)
        # Skip loop initializers (`best_mae = -1`, `best_r2 = -1.0`), filter bounds (`min_mw = 0`),
        # and numerical stability floors (`std_eps = 1e-8`, `sd_floor = 1e-12`).
        if not in_dict and (
            norm.startswith(("best_", "init_", "default_", "min_", "max_", "lower_", "upper_", "clip_"))
            or norm.endswith(("_min", "_max", "_low", "_high", "_lower", "_upper", "_eps", "_epsilon", "_floor", "_tol"))
        ):
            if val in _SENTINEL_INT_VALUES or val == 0.0 or (0.0 < abs(val) <= 1e-6):
                return
        if in_dict and (
            norm.startswith(("min_", "max_", "lower_", "upper_"))
            or norm.endswith(("_min", "_max", "_lower", "_upper"))
        ) and val == 0.0:
            return
        # Skip common missing-value integer sentinels (-1, -999, -9999) when assigned as standalone vars
        if not in_dict and val in _SENTINEL_INT_VALUES:
            return

        # Check machine-epsilon / negative SD constants
        if _SD_COL_RE.search(norm):
            if any(tok in norm for tok in ("eps", "epsilon", "floor", "tol", "min_std", "min_sd", "std_min", "sd_min")):
                return
            if val < -1e-12:
                _emit_lit_violation(name, val, "negative_sd", f"negative SD ({val:g})", lineno)
            elif 0.0 < val <= 1e-12:
                _emit_lit_violation(
                    name,
                    val,
                    "machine_epsilon_sd",
                    f"machine-epsilon SD ({val:.3e})",
                    lineno,
                )
            return

        bound_info = _classify_physical_rule(
            name, extra_signed=extra_signed, profile_bounds=profile_bounds
        )
        if bound_info is None:
            return
        kind, spec = bound_info
        # Ignore bare `0` assignment as loop initializer or API filter lower-bound (e.g. `density = 0`, `{"MolWt": 0}`)
        if kind == "positive_physical" and val == 0.0:
            return
        reason = _check_value_against_bound(val, kind, spec)
        if reason is not None:
            _emit_lit_violation(name, val, kind, reason, lineno)

    # Track paired ci_low / ci_high in the same scope or same dict literal
    scope_ci_lo: dict[str, tuple[float, int]] = {}
    scope_ci_hi: dict[str, tuple[float, int]] = {}

    for node in live_nodes:
        # 1. Dictionary literals (e.g. `results = {"test_r2": 1.08, "band_gap": -0.5}`)
        if isinstance(node, ast.Dict):
            dict_ci_lo: dict[str, tuple[float, int]] = {}
            dict_ci_hi: dict[str, tuple[float, int]] = {}
            for k_node, v_node in zip(node.keys, node.values):
                if not isinstance(k_node, ast.Constant) or not isinstance(k_node.value, str):
                    continue
                k_str = k_node.value
                lineno = getattr(v_node, "lineno", getattr(node, "lineno", 1))
                v_num = _extract_numeric_literal(v_node)
                if v_num is not None:
                    _check_named_scalar(k_str, v_num, lineno, in_dict=True)
                    knorm = _norm_header(k_str)
                    if _CI_LO_COL_RE.search(knorm):
                        pref = _CI_LO_COL_RE.sub("", knorm).strip("_")
                        dict_ci_lo[pref] = (v_num, lineno)
                    elif _CI_HI_COL_RE.search(knorm):
                        pref = _CI_HI_COL_RE.sub("", knorm).strip("_")
                        dict_ci_hi[pref] = (v_num, lineno)
                elif isinstance(v_node, (ast.List, ast.Tuple)) and len(v_node.elts) >= 1:
                    # Check lists of reported values (e.g. `"band_gap": [1.2, -0.45, 0.0]`)
                    for elt in v_node.elts[:200]:
                        enum_v = _extract_numeric_literal(elt)
                        if enum_v is not None:
                            _check_named_scalar(k_str, enum_v, lineno, in_dict=True)
                            if len(alerts) >= 20:
                                break
            for pref, (lo_v, lno) in dict_ci_lo.items():
                if pref in dict_ci_hi:
                    hi_v, _ = dict_ci_hi[pref]
                    if lo_v > hi_v + 1e-9:
                        _emit_lit_violation(
                            f"{pref or 'ci'}",
                            lo_v,
                            "inverted_ci",
                            f"inverted CI [{lo_v:g}, {hi_v:g}]",
                            lno,
                        )

        # 2. Direct assignments (`test_r2 = 1.07`, `test_mae = -0.15`, `ci_low = 0.4; ci_high = 0.2`)
        elif isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tname = node.targets[0].id
                lineno = getattr(node, "lineno", 1)
                v_num = _extract_numeric_literal(node.value)
                if v_num is not None:
                    _check_named_scalar(tname, v_num, lineno, in_dict=False)
                    tnorm = _norm_header(tname)
                    if _CI_LO_COL_RE.search(tnorm):
                        pref = _CI_LO_COL_RE.sub("", tnorm).strip("_")
                        scope_ci_lo[pref] = (v_num, lineno)
                    elif _CI_HI_COL_RE.search(tnorm):
                        pref = _CI_HI_COL_RE.sub("", tnorm).strip("_")
                        scope_ci_hi[pref] = (v_num, lineno)

    for pref, (lo_v, lno) in scope_ci_lo.items():
        if pref in scope_ci_hi:
            hi_v, _ = scope_ci_hi[pref]
            if lo_v > hi_v + 1e-9:
                _emit_lit_violation(
                    f"{pref or 'ci'}",
                    lo_v,
                    "inverted_ci",
                    f"inverted CI [{lo_v:g}, {hi_v:g}]",
                    lno,
                )

    return alerts
