"""Universal Statistical & Arithmetic Sanity Engine (sciaudit.core.statcheck, v0.3.1 unified).

Pure Python stdlib + NumPy statistical integrity auditor unifying the full
ClinAudit v0.3.1 statistical & precision-guard engine with SciAudit's
cross-discipline profile suppressions and machine-epsilon SD forensics:

  - CORE-STAT-001: Inverted CI bounds (hi < lo) [P0], point estimate strictly outside
                   its own [lo, hi] CI [P0], out-of-domain [0,1]/[0,100]% CI bounds [P0],
                   and fixed-width / zero-variance placeholder CIs [P1]
  - CORE-STAT-002: Zero-width CIs (lo == hi) on finite-sample metrics [P0/P1]
  - CORE-STAT-003: Cross-sheet/cross-table CI width contradictions (>5x / sqrt(B) shrinkage)
                   with O(1) subsampling & semantic horizon/split/sex/endpoint/assay guards [P0/P1]
  - CORE-STAT-004: Machine-epsilon standard deviation artifacts (0 < SD < 1e-10) [P0]
  - CORE-STAT-005: P-value forensics & Paired-Z sensitivity:
                   * Exact K-fold paired Wilcoxon minimum P violation [P0]
                   * Single-predictor vs nested-model comparison P_diff contradiction [P0]
                   * Paired-Z CI vs reported P contradiction [P0]
                   * Bootstrap-pseudoreplication microscopic P with algebraic self-consistency
                     (Beta/SE, z, t/df, chi2, r/N, regression CI) & fixed-decimal rounding
                     filters + profile-aware GWAS/omics suppression / P2 routing [P1/P2]
  - STAT-006:      ALWAYS-ON hard mathematical domain invariants [P0 CRITICAL]:
                   * Out-of-domain P-value / FDR strictly outside [0, 1]
                   * Unresolved Excel formula errors (#NUM!, #REF!, #DIV/0!, #VALUE!, #NAME?, #NULL!)
                   * Exact P == 0 on tiny finite sample size (2 <= N <= 12; GSEA gene-set N guarded)
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..io_utils import read_tables
from ..types import Alert, Priority, TableData
from .statcheck_extract import (
    _ASSAY_TOKENS,
    _ASSOC_REG_COL_RE,
    _BETA_COL_RE,
    _BOOTSTRAP_CANDIDATES,
    _CHI2_COL_RE,
    _COHORT_SPLIT_TOKENS,
    _CORR_COL_RE,
    _CURVE_HEADER_RE,
    _CURVE_SHEET_RE,
    _DELTA_COL_RE,
    _DF_COL_RE,
    _DIFF_OR_SHIFT_NAME_RE,
    _ENDPOINT_TOKENS,
    _EXCEL_FORMULA_ERRORS,
    _EXPLICIT_CI_COL_TOKEN_RE,
    _GSEA_PATHWAY_HDR_RE,
    _HI_COL_RE,
    _HORIZON_RE,
    _LO_COL_RE,
    _ML_PERF_HEADER_RE,
    _N_COL_RE,
    _NON_NEGATIVE_UNIT_METRIC_RE,
    _PDIFF_COL_RE,
    _PVAL_COL_RE,
    _PVAL_EXCLUDE_DOMAIN_RE,
    _RATIO_EST_COL_RE,
    _RATIO_METRIC_RE,
    _RAW_INTENSITY_COL_RE,
    _SD_COL_RE,
    _SE_COL_RE,
    _SEX_TOKENS,
    _STAT_METRIC_ERR_COL_RE,
    _STRICT_ML_ROW_LABEL_RE,
    _T_COL_RE,
    _UNIT_BOUNDED_METRIC_RE,
    _Z_95,
    _Z_COL_RE,
    CIRecord,
    _algebraic_p_consistent,
    _clean_ws,
    _column_is_fixed_decimal_rounded_p,
    _is_legitimate_zero_width,
    _is_omics_exploratory_table,
    _normalize_key,
    _parse_n_cell,
    _parse_p_value_cell,
    _parse_p_value_cell_unbounded,
    _profile_requests_gwas_suppression,
    _raw_cell,
    _to_float_or_none,
    exact_binomial_test,
    exact_mcnemar_test,
    extract_ci_records,
    is_gwas_or_high_dim_table,
    min_mcnemar_p_for_net_diff,
    paired_z_sensitivity_check,
)
from .xlsx_formulas import audit_xlsx_live_formulas


def _audit_stat006_and_formula_errors(
    table: TableData,
    *,
    clean_headers: list[str],
    all_p_domain_cols: list[int],
    n_col_idx: int | None,
    ctx: dict[str, Any],
    alerts: list[Alert],
) -> dict[str, int]:
    """Pass 1: Evaluate STAT-006 domain bounds, spreadsheet error tokens, and tiny-N zero P."""
    # =========================================================================
    # Rule STAT-006 (ALWAYS ON even on omics/GWAS sheets — P0 CRITICAL):
    #   (a) P-value / FDR strictly outside [0, 1] (e.g., negative FDR = -0.01)
    #   (b) Unresolved Excel formula error tokens (#NUM!, #REF!, #DIV/0!, #VALUE!)
    #   (c) Exact P == 0 on tiny finite sample size (2 <= N <= 12; GSEA N guarded)
    # =========================================================================
    domain_p_violations: list[dict[str, Any]] = []
    formula_err_violations: list[dict[str, Any]] = []
    tiny_n_zero_p_violations: list[dict[str, Any]] = []

    _BARE_P_COL_RE = re.compile(r"^p(?:_\d+)?$", re.IGNORECASE)
    _CHEM_ELEM_HDR_RE = re.compile(r"^(?:H|He|Li|Be|B|C|N|O|F|Ne|Na|Mg|Al|Si|S|Cl|K|Ca|Ti|Fe|Co|Ni|Cu|Zn|Br|I)(?:_\d+(?:_\w+)?)?$")
    has_chem_elem_cols = sum(1 for h in clean_headers if _CHEM_ELEM_HDR_RE.match(h)) >= 2

    for pj in all_p_domain_cols:
        hdr_p = clean_headers[pj]
        if _PVAL_EXCLUDE_DOMAIN_RE.search(hdr_p):
            continue
        is_bare_p = bool(_BARE_P_COL_RE.match(hdr_p))
        # Cross-discipline guard: uppercase 'P' / 'P_3' / 'P_4' alongside chemical element columns (C, O, N, S, F, ...) is Phosphorus, not P-value!
        if is_bare_p and hdr_p[0] == "P" and has_chem_elem_cols:
            continue
        n_valid_unit = 0
        n_fractional_unit = 0
        n_numeric = 0
        bad_rows_col: list[dict[str, Any]] = []
        for r_idx, row in enumerate(table.rows):
            if pj >= len(row):
                continue
            pv, _ = _parse_p_value_cell_unbounded(row[pj], _raw_cell(table, r_idx, pj))
            if pv is None:
                continue
            n_numeric += 1
            if -1e-9 <= pv <= 1.0 + 1e-6:
                n_valid_unit += 1
                if 1e-12 < pv < 1.0 - 1e-12:
                    n_fractional_unit += 1
            else:
                # Ignore bare footnote superscript integers (1..9) on sub-header rows 0-1 where all other cells are strings
                if (
                    r_idx <= 1
                    and 1.0 <= pv <= 9.0
                    and abs(pv - round(pv)) < 1e-9
                    and all((c is None or isinstance(c, str)) for c_i, c in enumerate(row) if c_i != pj)
                ):
                    n_numeric -= 1
                    continue
                if len(bad_rows_col) < 20:
                    bad_rows_col.append({"row": r_idx, "col": hdr_p, "value": pv})
        # Guard against pure integer-count columns (e.g., Phosphorus atom counts 0, 0, 4, 8) masquerading as bare 'p'
        if is_bare_p and n_fractional_unit == 0 and all(
            b["value"] >= 0 and abs(b["value"] - round(b["value"])) < 1e-9 for b in bad_rows_col
        ):
            continue
        if bad_rows_col and n_numeric >= 2 and (n_valid_unit / float(n_numeric)) >= 0.50:
            domain_p_violations.extend(bad_rows_col)

    stat_or_num_cols: list[int] = []
    for j, h in enumerate(clean_headers):
        if _RAW_INTENSITY_COL_RE.search(h):
            continue
        if (
            j in all_p_domain_cols
            or _LO_COL_RE.search(h)
            or _HI_COL_RE.search(h)
            or _UNIT_BOUNDED_METRIC_RE.search(h)
            or _RATIO_EST_COL_RE.match(h)
            or _BETA_COL_RE.search(h)
            or _SE_COL_RE.search(h)
            or _Z_COL_RE.search(h)
            or _T_COL_RE.search(h)
            or _STAT_METRIC_ERR_COL_RE.search(h)
        ):
            stat_or_num_cols.append(j)

    for j in stat_or_num_cols:
        for r_idx, row in enumerate(table.rows):
            if j >= len(row):
                continue
            cell_v = row[j]
            if not isinstance(cell_v, str) or "#" not in cell_v:
                continue
            raw_tok = cell_v.strip().upper()
            if raw_tok in _EXCEL_FORMULA_ERRORS:
                # Skip blank Excel template rows where all non-error cells are empty or zero
                has_populated_peer = any(
                    cj != j
                    and v is not None
                    and str(v).strip() not in ("", "0", "0.0")
                    and str(v).strip().upper() not in _EXCEL_FORMULA_ERRORS
                    for cj, v in enumerate(row)
                )
                if not has_populated_peer:
                    continue
                # Skip unpopulated scoring-rubric template sheets where >=4 leading input columns on
                # the #DIV/0! row are empty AND no other row in this column has any value at all.
                if raw_tok == "#DIV/0!":
                    leading_none = sum(1 for v in row[: min(4, j)] if v is None or str(v).strip() == "")
                    other_col_vals = sum(
                        1
                        for rr_i, rr in enumerate(table.rows)
                        if rr_i != r_idx and j < len(rr) and rr[j] is not None and str(rr[j]).strip() != ""
                    )
                    if leading_none >= 4 and other_col_vals == 0:
                        continue
                formula_err_violations.append({"row": r_idx, "col": clean_headers[j], "token": raw_tok})
                if len(formula_err_violations) >= 20:
                    break
        if len(formula_err_violations) >= 20:
            break

    is_gsea_pathway_n = any(_GSEA_PATHWAY_HDR_RE.match(h) for h in clean_headers)
    # Guard against atomic electron-shell tables (K,L,M,N,O,P,Q) and chemical element count tables (C,H,N,O,P)
    # where bare single-letter `N` is shell/Nitrogen and `P` is shell/Phosphorus, NOT sample size & p-value.
    _hdr_low_set = {h.strip().lower() for h in clean_headers}
    is_chem_or_shell_table = (
        {"k", "l", "m", "n", "o", "p"} <= _hdr_low_set
        or {"c", "n", "o", "p"} <= _hdr_low_set
        or {"h", "c", "n", "o"} <= _hdr_low_set
    )
    if (n_col_idx is not None or ctx.get("n") is not None) and not is_gsea_pathway_n and not is_chem_or_shell_table:
        for r_idx, row in enumerate(table.rows):
            row_n = _parse_n_cell(row[n_col_idx]) if (n_col_idx is not None and n_col_idx < len(row)) else ctx.get("n")
            if row_n is None or not (2.0 <= row_n <= 12.0):
                continue
            for pj in all_p_domain_cols:
                if pj >= len(row):
                    continue
                pv, is_lt = _parse_p_value_cell(row[pj], _raw_cell(table, r_idx, pj))
                if pv == 0.0 and not is_lt:
                    tiny_n_zero_p_violations.append(
                        {"row": r_idx, "col": clean_headers[pj], "n": row_n, "p_reported": 0.0}
                    )
                    if len(tiny_n_zero_p_violations) >= 20:
                        break
            if len(tiny_n_zero_p_violations) >= 20:
                break

    if domain_p_violations:
        ex = domain_p_violations[0]
        alerts.append(
            Alert(
                rule_id="STAT-006",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Out-of-domain P-value / FDR outside [0, 1]",
                message=(
                    f"Found {len(domain_p_violations)} probability cell(s) outside [0, 1] in '{table.name}' "
                    f"(e.g., row {ex['row']} col '{ex['col']}' = {ex['value']:g})."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' col '{ex['col']}'",
                evidence={"violations": domain_p_violations[:10]},
            )
        )

    if formula_err_violations:
        ex = formula_err_violations[0]
        alerts.append(
            Alert(
                rule_id="STAT-006",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Unresolved Excel formula error token in statistical table",
                message=(
                    f"Found {len(formula_err_violations)} unresolved spreadsheet error token(s) in '{table.name}' "
                    f"(e.g., row {ex['row']} col '{ex['col']}' = '{ex['token']}')."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' col '{ex['col']}'",
                evidence={"violations": formula_err_violations[:10]},
            )
        )

    if tiny_n_zero_p_violations:
        ex = tiny_n_zero_p_violations[0]
        alerts.append(
            Alert(
                rule_id="STAT-006",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Exact zero P-value on tiny finite sample size (N <= 12)",
                message=(
                    f"Found {len(tiny_n_zero_p_violations)} exact P=0 cell(s) with N={ex['n']:g} in '{table.name}' "
                    f"(col '{ex['col']}'), mathematically impossible for finite-sample inference."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' col '{ex['col']}'",
                evidence={"violations": tiny_n_zero_p_violations[:10]},
            )
        )

    return {
        "n_domain_p_violations": len(domain_p_violations),
        "n_formula_err_violations": len(formula_err_violations),
        "n_tiny_n_zero_p_violations": len(tiny_n_zero_p_violations),
    }


def _audit_ci_and_machine_eps_axioms(
    table: TableData,
    *,
    clean_headers: list[str],
    ci_records: list[CIRecord],
    pval_cols: list[int],
    signed_unbounded_set: set[str],
    alerts: list[Alert],
) -> dict[str, int]:
    """Pass 2: Evaluate CORE-STAT-001, CORE-STAT-002, and CORE-STAT-004 CI & SD axioms."""
    # =========================================================================
    # Rules CORE-STAT-001, CORE-STAT-002 & CORE-STAT-004: CI Axioms & Machine-Eps SD
    # =========================================================================
    by_metric: dict[str, list[CIRecord]] = {}
    for rec in ci_records:
        by_metric.setdefault(rec.metric_name, []).append(rec)

    is_curve_sheet = table.n_rows >= 20 and (
        bool(_CURVE_SHEET_RE.search(table.sheet_base_name or table.name))
        or sum(1 for h in clean_headers if _CURVE_HEADER_RE.match(h)) >= 2
    )
    table_has_pval = len(pval_cols) > 0

    zero_width_interior: list[CIRecord] = []
    zero_width_boundary: list[CIRecord] = []
    invalid_order_rows: list[int] = []
    est_outside_violations: list[dict[str, Any]] = []
    out_of_domain_ci_violations: list[dict[str, Any]] = []
    machine_eps_violations: list[dict[str, Any]] = []

    for metric_name, recs in by_metric.items():
        strat1_scale_mismatch = False
        s1_with_est = [r for r in recs if r.source_strategy == 1 and r.estimate is not None and r.hi >= r.lo - 1e-9]
        if len(s1_with_est) >= 4:
            pos_w = [r for r in s1_with_est if r.width > 1e-9]
            if len(pos_w) >= 4:
                n_out = sum(
                    1
                    for r in pos_w
                    if r.estimate is not None
                    and (
                        r.estimate < r.lo - max(1e-4, 0.05 * r.width)
                        or r.estimate > r.hi + max(1e-4, 0.05 * r.width)
                    )
                )
                med_est = float(np.median([abs(r.estimate) for r in pos_w]))  # type: ignore[arg-type]
                med_mid = float(np.median([abs(0.5 * (r.lo + r.hi)) for r in pos_w]))
                if (n_out / float(len(pos_w)) >= 0.80) and (
                    (med_mid > 1e-6 and (med_est > 2.5 * med_mid or med_est < 0.4 * med_mid))
                    or (med_mid <= 1e-6 and med_est > 1.0)
                ):
                    strat1_scale_mismatch = True

        metric_ests = [r.estimate for r in recs if r.estimate is not None]
        max_est_col = max(metric_ests) if metric_ests else 0.0
        col_is_pct = (1.5 < max_est_col <= 100.5) and (any(r.is_percent_scale for r in recs) or max_est_col > 10.0)
        col_is_diff = bool(_DIFF_OR_SHIFT_NAME_RE.search(metric_name))
        col_is_ratio = bool(_RATIO_METRIC_RE.search(metric_name))
        col_is_r2 = bool(re.search(r"\b(?:r2|r_?squared)\b", metric_name, re.I))
        col_is_signed_unbounded = _normalize_key(metric_name) in signed_unbounded_set
        col_is_nonneg_unit = (
            bool(_NON_NEGATIVE_UNIT_METRIC_RE.search(metric_name))
            and not col_is_diff
            and not col_is_ratio
            and not col_is_signed_unbounded
        )
        col_has_explicit_ci = bool(_EXPLICIT_CI_COL_TOKEN_RE.search(metric_name))

        for rec in recs:
            is_mixed_unit_pct = (
                rec.estimate is not None
                and 0.0 <= rec.estimate <= 1.001
                and rec.lo >= 0.0
                and rec.hi <= 100.0 + 1e-6
                and rec.hi > 1.5
                and (rec.lo - 0.5 <= 100.0 * rec.estimate <= rec.hi + 0.5)
            )

            # 1A: Inverted CI bounds (hi < lo)
            if rec.hi < rec.lo - 1e-9:
                invalid_order_rows.append(rec.row_index)
            else:
                # 1B: Point estimate strictly outside its own [lo, hi] CI
                if rec.estimate is not None and not rec.is_pm_format and not is_mixed_unit_pct:
                    if not (rec.source_strategy == 1 and strat1_scale_mismatch and rec.width > 1e-9):
                        step = (10.0 ** (-rec.decimals)) if rec.decimals <= 6 else 1e-6
                        base_tol = max(1e-4, 0.55 * step)
                        if rec.width <= 1e-9:
                            gap = max(rec.lo - rec.estimate, rec.estimate - rec.hi)
                            if gap > max(1e-3, 1.1 * step):
                                est_outside_violations.append(
                                    {
                                        "row": rec.row_index,
                                        "metric": rec.metric_name,
                                        "estimate": rec.estimate,
                                        "lo": rec.lo,
                                        "hi": rec.hi,
                                        "gap": round(gap, 6),
                                    }
                                )
                        else:
                            gap = max(rec.lo - rec.estimate, rec.estimate - rec.hi)
                            min_gap = max(base_tol, 0.0015 if (not col_is_pct and abs(rec.estimate) <= 1.5) else 0.01)
                            if gap > min_gap and (gap > 0.02 * rec.width or gap > 0.005):
                                est_outside_violations.append(
                                    {
                                        "row": rec.row_index,
                                        "metric": rec.metric_name,
                                        "estimate": rec.estimate,
                                        "lo": rec.lo,
                                        "hi": rec.hi,
                                        "gap": round(gap, 6),
                                    }
                                )

            # 1C: Out-of-domain [0, 1] or [0, 100]% CI bounds on explicitly bounded metrics
            if (
                (col_is_nonneg_unit or (rec.is_unit_bounded and not col_is_diff and not col_is_ratio and not col_is_signed_unbounded))
                and not is_mixed_unit_pct
                and not (rec.is_pm_format and not col_has_explicit_ci)
            ):
                if not col_is_pct and max_est_col <= 1.05:
                    if rec.hi > 1.0 + 1e-3 or (not col_is_r2 and rec.lo < -1e-3):
                        out_of_domain_ci_violations.append(
                            {
                                "row": rec.row_index,
                                "metric": rec.metric_name,
                                "estimate": rec.estimate,
                                "lo": rec.lo,
                                "hi": rec.hi,
                                "domain": "[0, 1]",
                            }
                        )
                elif col_is_pct and max_est_col <= 100.5:
                    if rec.hi > 100.0 + 1e-2 or (not col_is_r2 and rec.lo < -1e-2):
                        out_of_domain_ci_violations.append(
                            {
                                "row": rec.row_index,
                                "metric": rec.metric_name,
                                "estimate": rec.estimate,
                                "lo": rec.lo,
                                "hi": rec.hi,
                                "domain": "[0, 100]%",
                            }
                        )

            # Machine-epsilon inline ± SD artifact (e.g., "0.85 ± 1.11e-16")
            if rec.is_pm_format and 0.0 < rec.half_width < 1e-10:
                if rec.estimate is None or abs(rec.estimate) >= 1e-3:
                    machine_eps_violations.append(
                        {"row": rec.row_index, "col": rec.metric_name, "estimate": rec.estimate, "sd": rec.half_width}
                    )

            # 2: Zero-width CIs (lo == hi) with targeted legitimate-case filtering
            if abs(rec.width) <= 1e-12:
                if _is_legitimate_zero_width(rec, is_curve_sheet=is_curve_sheet, table_has_pval_col=table_has_pval):
                    continue
                if (
                    rec.estimate is not None
                    and (
                        abs(rec.estimate) <= 1e-6
                        or abs(rec.estimate - 1.0) <= 1e-6
                        or abs(rec.estimate - 100.0) <= 1e-6
                    )
                    and abs(rec.lo - rec.estimate) <= 1e-6
                ):
                    zero_width_boundary.append(rec)
                else:
                    zero_width_interior.append(rec)

    # Dedicated SD / std / sem columns checked for machine-epsilon artifacts (CORE-STAT-004)
    for j, h in enumerate(clean_headers):
        if not _SD_COL_RE.search(h):
            continue
        est_j = j - 1 if j > 0 else None
        for r_idx, row in enumerate(table.rows):
            if j >= len(row):
                continue
            sd_v = _to_float_or_none(row[j])
            if sd_v is None or not (0.0 < sd_v < 1e-10):
                continue
            est_v = _to_float_or_none(row[est_j]) if (est_j is not None and est_j < len(row)) else None
            if est_v is not None and abs(est_v) < 1e-4:
                continue
            machine_eps_violations.append({"row": r_idx, "col": h, "estimate": est_v, "sd": sd_v})

    if invalid_order_rows:
        alerts.append(
            Alert(
                rule_id="CORE-STAT-001",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Inverted confidence interval bounds (hi < lo)",
                message=f"Found {len(invalid_order_rows)} row(s) with upper CI bound strictly less than lower bound.",
                file=table.source_file,
                location=f"sheet '{table.name}'",
                evidence={"rows": invalid_order_rows[:10]},
            )
        )

    if est_outside_violations:
        ex = est_outside_violations[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-001",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Point estimate strictly outside its own confidence interval",
                message=(
                    f"Found {len(est_outside_violations)} row(s) in '{table.name}' where the point estimate lies "
                    f"strictly outside [lo, hi] (e.g., '{ex['metric']}' = {ex['estimate']} outside "
                    f"[{ex['lo']}, {ex['hi']}])."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' col '{ex['metric']}'",
                evidence={"violations": est_outside_violations[:10]},
            )
        )

    if out_of_domain_ci_violations:
        ex = out_of_domain_ci_violations[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-001",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Confidence interval bound exceeds mathematical metric domain",
                message=(
                    f"Found {len(out_of_domain_ci_violations)} row(s) in '{table.name}' where bounded metric "
                    f"'{ex['metric']}' has CI [{ex['lo']}, {ex['hi']}] outside valid {ex['domain']} domain."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' col '{ex['metric']}'",
                evidence={"violations": out_of_domain_ci_violations[:10]},
            )
        )

    if len(zero_width_interior) >= 1 or (len(zero_width_interior) + len(zero_width_boundary)) >= 2:
        n_tot = len(zero_width_interior) + len(zero_width_boundary)
        sev = "CRITICAL" if len(zero_width_interior) >= 1 else "HIGH"
        sample_rec = zero_width_interior[0] if zero_width_interior else zero_width_boundary[0]
        zw_prio: Priority = (
            "P0"
            if (
                len(zero_width_interior) >= 1
                and (
                    sample_rec.decimals >= 3
                    or (sample_rec.estimate is not None and abs(sample_rec.estimate - sample_rec.lo) > 1e-4)
                )
            )
            else "P1"
        )
        alerts.append(
            Alert(
                rule_id="CORE-STAT-002",
                domain="core",
                module="statcheck",
                severity=sev,  # type: ignore[arg-type]
                priority=zw_prio,
                title="Zero-width confidence interval (lo == hi) on finite-sample metric",
                message=(
                    f"Detected {n_tot} zero-width CI(s) ({len(zero_width_interior)} interior) in "
                    f"'{table.name}' (e.g., metric '{sample_rec.metric_name}' = {sample_rec.estimate}, "
                    f"CI [{sample_rec.lo}, {sample_rec.hi}])."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}'",
                evidence={
                    "n_zero_width_interior": len(zero_width_interior),
                    "n_zero_width_boundary": len(zero_width_boundary),
                    "example_rows": [r.row_index for r in (zero_width_interior + zero_width_boundary)[:10]],
                },
            )
        )

    if machine_eps_violations:
        ex = machine_eps_violations[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-004",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Machine-epsilon standard deviation artifact (0 < SD < 1e-10)",
                message=(
                    f"Detected {len(machine_eps_violations)} machine-epsilon SD value(s) in '{table.name}' "
                    f"(e.g., col '{ex['col']}' SD={ex['sd']:.3e}, est={ex['estimate']}), diagnostic of "
                    "floating-point cancellation across identical repeated runs / fixed-seed resampling."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' col '{ex['col']}'",
                evidence={"violations": machine_eps_violations[:10]},
            )
        )

    # Fixed-width / zero-variance placeholder CIs (CORE-STAT-001 -> P1)
    has_std_reg_table = any(_BETA_COL_RE.match(h) or _SE_COL_RE.match(h) for h in clean_headers)
    for metric_name, recs in by_metric.items():
        pos_recs = [r for r in recs if r.width > 1e-12]
        if len(pos_recs) < 5:
            continue
        med_dec = int(np.median([r.decimals for r in pos_recs]))
        round_dp = max(med_dec + 1, 4) if med_dec >= 3 else 3
        hw_vals = [round(r.half_width, round_dp) for r in pos_recs]
        counts: dict[float, int] = {}
        for hw in hw_vals:
            counts[hw] = counts.get(hw, 0) + 1
        mode_hw, mode_cnt = max(counts.items(), key=lambda kv: kv[1])
        mode_frac = mode_cnt / float(len(pos_recs))

        ests = [r.estimate for r in pos_recs if r.estimate is not None]
        est_span = (max(ests) - min(ests)) if len(ests) >= 2 else 0.0
        n_uniq_est = len({round(e, 4) for e in ests})

        ns = [r.n_sample for r in pos_recs if r.n_sample is not None and r.n_sample > 0]
        n_ratio = (max(ns) / min(ns)) if len(ns) >= 2 else 1.0

        sym_flags = [
            abs((r.hi - r.estimate) - (r.estimate - r.lo)) <= 1e-6
            for r in pos_recs
            if r.estimate is not None and round(r.half_width, round_dp) == mode_hw
        ]
        all_symmetric = bool(sym_flags) and all(sym_flags)
        any_pm = any(r.is_pm_format for r in pos_recs)

        if (
            med_dec <= 2
            and all_symmetric
            and n_ratio <= 1.05
            and has_std_reg_table
            and not any(r.is_unit_bounded for r in pos_recs)
        ):
            continue

        flagged_fixed = False
        if med_dec >= 3 or any_pm:
            if mode_frac >= 0.80 and len(pos_recs) >= 5 and (
                (n_uniq_est >= 4 and est_span >= 0.03) or n_ratio >= 1.5 or len(pos_recs) >= 8
            ):
                flagged_fixed = True
        else:
            if mode_frac >= 0.85 and len(pos_recs) >= 8 and (
                n_ratio >= 2.0 or (est_span >= 0.12 and n_uniq_est >= 5 and all_symmetric)
            ):
                flagged_fixed = True

        if flagged_fixed:
            sev = "CRITICAL" if (mode_frac >= 0.95 and len(pos_recs) >= 6) or n_ratio >= 2.0 else "HIGH"
            alerts.append(
                Alert(
                    rule_id="CORE-STAT-001",
                    domain="core",
                    module="statcheck",
                    severity=sev,  # type: ignore[arg-type]
                    priority="P1",
                    title="Fixed-width / zero-variance placeholder confidence intervals",
                    message=(
                        f"{mode_cnt}/{len(pos_recs)} ({mode_frac:.0%}) rows for '{metric_name}' in "
                        f"'{table.name}' share the exact same CI half-width (±{mode_hw:g}) despite "
                        f"estimate span={est_span:.3f} and cohort N ratio={n_ratio:.2f}x."
                    ),
                    file=table.source_file,
                    location=f"sheet '{table.name}' col '{metric_name}'",
                    evidence={
                        "metric": metric_name,
                        "modal_half_width": mode_hw,
                        "modal_count": mode_cnt,
                        "total_rows": len(pos_recs),
                        "modal_fraction": round(mode_frac, 4),
                        "median_decimals": med_dec,
                        "estimate_span": round(est_span, 5),
                        "n_ratio": round(n_ratio, 3),
                    },
                )
            )

    return {
        "n_zero_width_interior": len(zero_width_interior),
        "n_est_outside_ci": len(est_outside_violations),
        "n_out_of_domain_ci": len(out_of_domain_ci_violations),
        "n_machine_eps_sd": len(machine_eps_violations),
    }


def _audit_pvalue_forensics_and_paired_z(
    table: TableData,
    *,
    clean_headers: list[str],
    ci_records: list[CIRecord],
    pval_cols: list[int],
    pdiff_cols: list[int],
    n_col_idx: int | None,
    delta_col_idx: int | None,
    method_col_idx: int | None,
    folds_col_idx: int | None,
    ctx: dict[str, Any],
    suppress_rules: Sequence[Any] | None,
    alerts: list[Alert],
) -> dict[str, Any]:
    """Pass 3: Evaluate CORE-STAT-005 Wilcoxon bounds, nested-model P_diff, pseudoreplication & paired-Z."""
    # =========================================================================
    # Rule CORE-STAT-005: P-value Forensics & Paired-Z (v0.3.1 full engine)
    # =========================================================================
    has_assoc_reg_headers = any(_ASSOC_REG_COL_RE.match(h) for h in clean_headers)
    has_strict_ml_perf_headers = any(_ML_PERF_HEADER_RE.search(h) for h in clean_headers)
    has_ml_discrim_headers = has_strict_ml_perf_headers or any(
        re.search(r"\b(?:wilcoxon|delong|mcnemar|model|algorithm)\b", h, re.I) for h in clean_headers
    )
    has_ml_perf_rows = any(
        any(isinstance(c, str) and len(c) <= 28 and _STRICT_ML_ROW_LABEL_RE.match(_clean_ws(c)) for c in row[:4])
        for row in table.rows[:25]
    )
    is_biomarker_assoc_table = has_assoc_reg_headers and not (
        has_strict_ml_perf_headers
        or has_ml_perf_rows
        or any(re.search(r"\b(?:wilcoxon|delong|mcnemar)\b", h, re.I) for h in clean_headers)
    )
    has_perf_context = (not is_biomarker_assoc_table) and (
        has_ml_discrim_headers
        or has_ml_perf_rows
        or (delta_col_idx is not None)
        or bool(ctx.get("test") or ctx.get("n_folds"))
        or (bool(ci_records) and all(r.estimate is None or (0.0 <= r.estimate <= 1.0) for r in ci_records[:20]))
    )

    has_strict_ml_context = (
        has_strict_ml_perf_headers
        or has_ml_perf_rows
        or bool(ctx.get("test") or ctx.get("n_folds"))
        or (
            any(re.search(r"^(?:model|method|algorithm)$", h, re.I) for h in clean_headers)
            and any(re.search(r"^(?:metric|c|auc|score|cohort|se)$", h, re.I) for h in clean_headers)
        )
    )
    is_omics_exploratory = _is_omics_exploratory_table(table, has_ml_perf_context=has_strict_ml_context)
    gwas_suppressed = is_gwas_or_high_dim_table(table, suppress_rules=suppress_rules)
    suppress_gwas_micro_p = gwas_suppressed and _profile_requests_gwas_suppression(suppress_rules)

    se_col = next((j for j, h in enumerate(clean_headers) if _SE_COL_RE.search(h)), None)
    beta_col = next((j for j, h in enumerate(clean_headers) if _BETA_COL_RE.search(h)), None)
    ratio_col = next((j for j, h in enumerate(clean_headers) if _RATIO_EST_COL_RE.match(h)), None)
    z_col = next((j for j, h in enumerate(clean_headers) if _Z_COL_RE.search(h)), None)
    t_col = next((j for j, h in enumerate(clean_headers) if _T_COL_RE.search(h)), None)
    df_col = next((j for j, h in enumerate(clean_headers) if _DF_COL_RE.match(h)), None)
    chi2_col = next((j for j, h in enumerate(clean_headers) if _CHI2_COL_RE.match(h)), None)
    corr_col = next((j for j, h in enumerate(clean_headers) if _CORR_COL_RE.match(h)), None)

    fixed_dec_zero_p_cols = {pj for pj in pval_cols if _column_is_fixed_decimal_rounded_p(table, pj)}

    ci_by_row: dict[int, list[CIRecord]] = {}
    for rec in ci_records:
        ci_by_row.setdefault(rec.row_index, []).append(rec)

    # 4D: Nested-model / Predictor-OR vs Model-Comparison P_diff contradiction (P0 CRITICAL)
    pred_p_only_cols = [j for j in pval_cols if j not in set(pdiff_cols)]
    has_single_marker_col = any(
        re.search(r"(?:marker|biomarker|feature|variable|predictor|protein|gene|metabolite)", h, re.I)
        for h in clean_headers
    )
    has_reg_or_auc_col = any(
        _RATIO_EST_COL_RE.match(h) or _BETA_COL_RE.match(h) or _UNIT_BOUNDED_METRIC_RE.search(h)
        for h in clean_headers
    )
    nested_contradictions: list[dict[str, Any]] = []
    if pdiff_cols and pred_p_only_cols and has_single_marker_col and has_reg_or_auc_col:
        for r_idx, row in enumerate(table.rows):
            row_n = _parse_n_cell(row[n_col_idx]) if (n_col_idx is not None and n_col_idx < len(row)) else ctx.get("n")
            row_txt = " ".join(str(c) for c in row[:4] if isinstance(c, str)).lower()
            is_comp_row = bool(re.search(r"(?:minimal|diff|comp|vs\b|extended|model\s*2)", row_txt))
            for dj in pdiff_cols:
                if dj >= len(row):
                    continue
                p_diff, is_lt_d = _parse_p_value_cell(row[dj], _raw_cell(table, r_idx, dj))
                if p_diff is None:
                    continue
                eff_pd = p_diff * 0.5 if is_lt_d else p_diff
                if eff_pd >= 1e-6:
                    continue
                cand_preds: list[float] = []
                for pj in pred_p_only_cols:
                    if pj < len(row):
                        pp, _ = _parse_p_value_cell(row[pj], _raw_cell(table, r_idx, pj))
                        if pp is not None and pp > 0.0:
                            cand_preds.append(pp)
                    if is_comp_row and r_idx > 0 and pj < len(table.rows[r_idx - 1]):
                        pp_prev, _ = _parse_p_value_cell(
                            table.rows[r_idx - 1][pj], _raw_cell(table, r_idx - 1, pj)
                        )
                        if pp_prev is not None and pp_prev > 0.0:
                            cand_preds.append(pp_prev)
                if not cand_preds:
                    continue
                p_best = min(cand_preds)
                contradict = False
                if p_best > 0.05 and eff_pd < 1e-6:
                    contradict = True
                elif (
                    p_best > 1e-12
                    and eff_pd < 1e-20
                    and (row_n is None or row_n <= 3000)
                    and (eff_pd == 0.0 or math.log10(eff_pd) < math.log10(p_best) - 12.0)
                ):
                    contradict = True
                if contradict:
                    nested_contradictions.append(
                        {
                            "row": r_idx,
                            "p_predictor": p_best,
                            "p_model_diff": p_diff,
                            "col_diff": clean_headers[dj],
                            "n": row_n,
                        }
                    )

    wilcoxon_violations: list[dict[str, Any]] = []
    pseudorep_violations: list[dict[str, Any]] = []
    paired_z_violations: list[dict[str, Any]] = []

    for r_idx, row in enumerate(table.rows):
        row_n = _parse_n_cell(row[n_col_idx]) if (n_col_idx is not None and n_col_idx < len(row)) else ctx.get("n")
        row_delta = (
            abs(_to_float_or_none(row[delta_col_idx]))  # type: ignore[arg-type]
            if (delta_col_idx is not None and delta_col_idx < len(row) and _to_float_or_none(row[delta_col_idx]) is not None)
            else None
        )
        row_method = (
            str(row[method_col_idx]).lower()
            if (method_col_idx is not None and method_col_idx < len(row) and row[method_col_idx] is not None)
            else str(ctx.get("test", "")).lower()
        )
        row_folds_val = (
            _to_float_or_none(row[folds_col_idx])
            if (folds_col_idx is not None and folds_col_idx < len(row))
            else ctx.get("n_folds")
        )
        row_folds = int(row_folds_val) if row_folds_val is not None and row_folds_val > 0 else None
        if row_folds is None:
            m_kf = re.search(r"(\d+)\s*[- ]?fold", f"{row_method} {table.name}", re.I)
            if m_kf:
                row_folds = int(m_kf.group(1))
        is_wilcoxon = "wilcoxon" in f"{row_method} {table.name} {' '.join(clean_headers)}".lower()

        row_cis_all = ci_by_row.get(r_idx, [])

        for pj in pval_cols:
            if pj >= len(row):
                continue
            p_val, is_lt = _parse_p_value_cell(row[pj], _raw_cell(table, r_idx, pj))
            if p_val is None:
                continue
            eff_p = p_val * 0.5 if is_lt else p_val

            # 4A: Exact K-fold paired Wilcoxon minimum P-value violation (ALWAYS P0 CRITICAL)
            if is_wilcoxon and row_folds is not None and 2 <= row_folds <= 12:
                min_one_sided = 2.0 ** (-row_folds)
                if eff_p < min_one_sided - 1e-9:
                    wilcoxon_violations.append(
                        {
                            "row": r_idx,
                            "col": clean_headers[pj],
                            "p_reported": p_val,
                            "n_folds": row_folds,
                            "min_possible_one_sided": min_one_sided,
                            "min_possible_two_sided": 2.0 * min_one_sided,
                        }
                    )
                    continue

            if is_biomarker_assoc_table or not has_perf_context:
                continue

            # 4B: Bootstrap pseudoreplication / impossible microscopic P-value
            if eff_p < 1e-10 and not suppress_gwas_micro_p:
                skip_4b = (eff_p == 0.0 and pj in fixed_dec_zero_p_cols) or _algebraic_p_consistent(
                    row=row,
                    eff_p=eff_p,
                    row_n=row_n,
                    se_col=se_col,
                    beta_col=beta_col,
                    ratio_col=ratio_col,
                    z_col=z_col,
                    t_col=t_col,
                    df_col=df_col,
                    chi2_col=chi2_col,
                    corr_col=corr_col,
                    row_cis=row_cis_all,
                )
                if not skip_4b:
                    if row_n is not None and row_delta is not None and 0.0 < row_delta < 1.0:
                        net_disc = max(1, int(round(row_delta * row_n)))
                        p_min_mc, log10_p_mc = min_mcnemar_p_for_net_diff(net_disc)
                        if net_disc < 35 or (eff_p > 0 and math.log10(eff_p) < log10_p_mc - 2.0) or eff_p == 0.0:
                            pseudorep_violations.append(
                                {
                                    "row": r_idx,
                                    "p_reported": p_val,
                                    "n": row_n,
                                    "delta": row_delta,
                                    "net_discordant_approx": net_disc,
                                    "min_possible_mcnemar_p": p_min_mc,
                                }
                            )
                    elif row_n is not None and row_n <= 2000 and (row_delta is None or row_delta < 0.05):
                        pseudorep_violations.append(
                            {
                                "row": r_idx,
                                "p_reported": p_val,
                                "n": row_n,
                                "delta": row_delta,
                                "reason": "microscopic_p_on_modest_N",
                            }
                        )
                    elif row_n is None and row_delta is not None and row_delta < 0.02:
                        pseudorep_violations.append(
                            {
                                "row": r_idx,
                                "p_reported": p_val,
                                "delta": row_delta,
                                "reason": "microscopic_p_on_tiny_delta",
                            }
                        )
                    elif row_n is None and row_delta is None and has_perf_context and eff_p < 1e-15:
                        pseudorep_violations.append(
                            {
                                "row": r_idx,
                                "p_reported": p_val,
                                "reason": "extreme_microscopic_p_in_metric_table",
                            }
                        )

            # 4C: Paired-Z sensitivity check against two comparable performance CIs in same row
            row_cis = [r for r in row_cis_all if r.width > 1e-9 and r.estimate is not None]
            if len(row_cis) >= 2:
                c1, c2 = row_cis[0], row_cis[1]
                if (c1.is_unit_bounded and c2.is_unit_bounded) or (pj in set(pdiff_cols)):
                    se1 = c1.half_width / _Z_95
                    se2 = c2.half_width / _Z_95
                    d_val = row_delta if row_delta is not None else abs(c1.estimate - c2.estimate)  # type: ignore[operator]
                    pz = paired_z_sensitivity_check(d_val, se1=se1, se2=se2, p_reported=eff_p)
                    if pz["contradicts_reported_p"]:
                        paired_z_violations.append(
                            {
                                "row": r_idx,
                                "p_reported": p_val,
                                "delta": round(d_val, 6),
                                "se1": round(se1, 6),
                                "se2": round(se2, 6),
                                "p_rho_095": pz["sensitivity_grid"]["rho=0.95"]["p_value"],
                            }
                        )

    if wilcoxon_violations:
        ex = wilcoxon_violations[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-005",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Mathematically impossible K-fold paired Wilcoxon P-value",
                message=(
                    f"{len(wilcoxon_violations)} row(s) report P-values below the exact theoretical "
                    f"minimum for {ex['n_folds']}-fold paired Wilcoxon (reported P={ex['p_reported']:g} < "
                    f"min one-sided {ex['min_possible_one_sided']:g}, two-sided {ex['min_possible_two_sided']:g})."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}'",
                evidence={"violations": wilcoxon_violations[:10]},
            )
        )

    if nested_contradictions:
        ex = nested_contradictions[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-005",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Predictor P-value severely contradicts nested-model comparison P-value",
                message=(
                    f"{len(nested_contradictions)} row(s) in '{table.name}' report single-predictor "
                    f"P={ex['p_predictor']:g} alongside nested-model '{ex['col_diff']}' P={ex['p_model_diff']:g} "
                    "(incompatible with nested Likelihood Ratio / DeLong inference)."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' col '{ex['col_diff']}'",
                evidence={"violations": nested_contradictions[:10]},
            )
        )

    if pseudorep_violations:
        ex = pseudorep_violations[0]
        if is_omics_exploratory:
            sev = "MEDIUM"
            prio: Priority = "P2"
        else:
            sev = "CRITICAL" if ("min_possible_mcnemar_p" in ex or ex["p_reported"] < 1e-15) else "HIGH"
            prio = "P1"
        alerts.append(
            Alert(
                rule_id="CORE-STAT-005",
                domain="core",
                module="statcheck",
                severity=sev,  # type: ignore[arg-type]
                priority=prio,
                title=(
                    "Exploratory omics/enrichment microscopic P-value (P2 triage)"
                    if is_omics_exploratory
                    else "Bootstrap-pseudoreplication / implausibly microscopic P-value alert"
                ),
                message=(
                    f"{len(pseudorep_violations)} row(s) in '{table.name}' report extreme P-values "
                    f"(e.g., P={ex['p_reported']:g}) incompatible with sample size/effect size "
                    + (
                        "(exploratory omics/enrichment table routed to P2)."
                        if is_omics_exploratory
                        else "(classic signature of running paired tests across bootstrap resamples)."
                    )
                ),
                file=table.source_file,
                location=f"sheet '{table.name}'",
                evidence={"violations": pseudorep_violations[:10], "omics_triage": is_omics_exploratory},
            )
        )

    if paired_z_violations:
        ex = paired_z_violations[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-005",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                title="Reported P-value severely contradicts reported confidence intervals (paired-Z check)",
                message=(
                    f"{len(paired_z_violations)} row(s) in '{table.name}' report P={ex['p_reported']:g} "
                    f"for |delta|={ex['delta']:.4f}, whereas even assuming inter-model correlation rho=0.95 "
                    f"the paired-Z P-value is {ex['p_rho_095']:.4g}."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}'",
                evidence={"violations": paired_z_violations[:10]},
            )
        )

    return {
        "n_nested_contradictions": len(nested_contradictions),
        "n_wilcoxon_violations": len(wilcoxon_violations),
        "n_pseudorep_violations": len(pseudorep_violations),
        "n_paired_z_violations": len(paired_z_violations),
        "is_omics_exploratory": is_omics_exploratory,
        "gwas_suppressed": gwas_suppressed,
    }


def audit_table_stats(
    table: TableData,
    methods_context: dict[str, Any] | None = None,
    suppress_rules: Sequence[Any] | None = None,
    signed_unbounded_columns: Sequence[str] | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Run unified v0.3.1 single-table statistical & arithmetic sanity checks."""
    alerts: list[Alert] = []
    ctx = methods_context or {}
    clean_headers = [_clean_ws(h) for h in table.headers]
    ci_records = extract_ci_records(table)

    signed_unbounded_set = {_normalize_key(c) for c in (signed_unbounded_columns or ()) if _normalize_key(c)}

    pval_cols = [j for j, h in enumerate(clean_headers) if _PVAL_COL_RE.match(h)]
    pdiff_cols = [
        j
        for j, h in enumerate(clean_headers)
        if _PDIFF_COL_RE.search(h) and not _PVAL_EXCLUDE_DOMAIN_RE.search(h)
    ]
    all_p_domain_cols = sorted(set(pval_cols) | set(pdiff_cols))
    n_col_idx = next((j for j, h in enumerate(clean_headers) if _N_COL_RE.match(h)), None)
    delta_col_idx = next((j for j, h in enumerate(clean_headers) if _DELTA_COL_RE.match(h)), None)
    method_col_idx = next(
        (j for j, h in enumerate(clean_headers) if re.search(r"^(?:test|stat_?test|method|p_?method)$", h, re.I)),
        None,
    )
    folds_col_idx = next(
        (j for j, h in enumerate(clean_headers) if re.search(r"^(?:k_?folds?|n_?folds?|folds)$", h, re.I)),
        None,
    )

    p1_diag = _audit_stat006_and_formula_errors(
        table,
        clean_headers=clean_headers,
        all_p_domain_cols=all_p_domain_cols,
        n_col_idx=n_col_idx,
        ctx=ctx,
        alerts=alerts,
    )
    p2_diag = _audit_ci_and_machine_eps_axioms(
        table,
        clean_headers=clean_headers,
        ci_records=ci_records,
        pval_cols=pval_cols,
        signed_unbounded_set=signed_unbounded_set,
        alerts=alerts,
    )
    p3_diag = _audit_pvalue_forensics_and_paired_z(
        table,
        clean_headers=clean_headers,
        ci_records=ci_records,
        pval_cols=pval_cols,
        pdiff_cols=pdiff_cols,
        n_col_idx=n_col_idx,
        delta_col_idx=delta_col_idx,
        method_col_idx=method_col_idx,
        folds_col_idx=folds_col_idx,
        ctx=ctx,
        suppress_rules=suppress_rules,
        alerts=alerts,
    )
    f_alerts, p4_diag = audit_xlsx_live_formulas(table)
    alerts.extend(f_alerts)

    diagnostics: dict[str, Any] = {
        "table_name": table.name,
        "n_ci_records": len(ci_records),
        **p2_diag,
        **p1_diag,
        **p3_diag,
        **p4_diag,
    }
    return alerts, diagnostics


def _tables_semantically_mismatched(meta_a: str, meta_b: str) -> bool:
    """Return True if two table names/captions clearly refer to distinct horizons, splits, sexes, endpoints, or assays."""
    ha = {(int(m.group(1)), m.group(2)[0].lower()) for m in _HORIZON_RE.finditer(meta_a)}
    hb = {(int(m.group(1)), m.group(2)[0].lower()) for m in _HORIZON_RE.finditer(meta_b)}
    if ha and hb and ha.isdisjoint(hb):
        return True

    for group in (_COHORT_SPLIT_TOKENS, _SEX_TOKENS, _ENDPOINT_TOKENS, _ASSAY_TOKENS):
        ta = {k for k, rx in group.items() if rx.search(meta_a)}
        tb = {k for k, rx in group.items() if rx.search(meta_b)}
        if ta and tb and ta.isdisjoint(tb):
            return True
    return False


def audit_cross_table_ci_consistency(
    tables: list[TableData],
    ratio_threshold: float = 5.0,
) -> tuple[list[Alert], dict[str, Any]]:
    """Detect cross-sheet/cross-table CI width contradictions (>5x or sqrt(B) shrinkage) with O(1) subsampling."""
    all_recs: list[CIRecord] = []
    table_meta: dict[tuple[str | None, str], str] = {}
    for tbl in tables:
        cap = " ".join(tbl.caption_lines[:1])
        table_meta[(tbl.source_file, tbl.name)] = f"{tbl.sheet_base_name or tbl.name} {cap}"
        all_recs.extend(extract_ci_records(tbl))

    buckets: dict[tuple[str, str], dict[tuple[str | None, str], list[CIRecord]]] = {}
    for rec in all_recs:
        if rec.width <= 1e-12 or rec.row_key.startswith("row_"):
            continue
        k = (rec.row_key, _normalize_key(rec.metric_name))
        tk = (rec.source_file, rec.table_name)
        buckets.setdefault(k, {}).setdefault(tk, []).append(rec)

    contradictions: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()

    for (rkey, mkey), by_tbl in buckets.items():
        if len(by_tbl) < 2:
            continue
        tbl_keys = list(by_tbl.keys())
        for i in range(len(tbl_keys)):
            for j in range(i + 1, len(tbl_keys)):
                tk_a, tk_b = tbl_keys[i], tbl_keys[j]
                recs_a, recs_b = by_tbl[tk_a], by_tbl[tk_b]
                base_a = recs_a[0].sheet_base_name or recs_a[0].table_name
                base_b = recs_b[0].sheet_base_name or recs_b[0].table_name
                if tk_a[0] == tk_b[0] and base_a == base_b:
                    continue
                if _tables_semantically_mismatched(
                    table_meta.get(tk_a, tk_a[1]),
                    table_meta.get(tk_b, tk_b[1]),
                ):
                    continue

                # O(1) strided subsampling prevents O(N^2) stalls on dense curve sheets
                samp_a = recs_a[:: max(1, len(recs_a) // 40)][:40]
                samp_b = recs_b[:: max(1, len(recs_b) // 40)][:40]

                pair_id = tuple(sorted([f"{tk_a[1]}:{rkey}:{mkey}", f"{tk_b[1]}:{rkey}:{mkey}"]))
                sig = (pair_id[0], pair_id[1], rkey, mkey)
                if sig in seen_pairs:
                    continue

                best_match: tuple[float, CIRecord, CIRecord] | None = None
                for a in samp_a:
                    for b in samp_b:
                        if a.estimate is not None and b.estimate is not None:
                            if abs(a.estimate - b.estimate) > 0.015:
                                continue
                        else:
                            # Same-scale midpoint invariant for CI-only rows (e.g. prevents Z-score vs cm mismatch)
                            c_a = a.estimate if a.estimate is not None else 0.5 * (a.lo + a.hi)
                            c_b = b.estimate if b.estimate is not None else 0.5 * (b.lo + b.hi)
                            narrow, wide = (a, b) if a.width <= b.width else (b, a)
                            c_n = c_a if narrow is a else c_b
                            pad = 0.02 * wide.width + 0.015
                            if c_n < wide.lo - pad or c_n > wide.hi + pad:
                                continue
                            if abs(c_a - c_b) > max(0.05, 0.25 * max(abs(c_a), abs(c_b))):
                                continue
                        if (
                            a.n_sample is not None
                            and b.n_sample is not None
                            and min(a.n_sample, b.n_sample) > 0
                            and max(a.n_sample, b.n_sample) / min(a.n_sample, b.n_sample) >= 2.0
                        ):
                            continue
                        w_lo, w_hi = min(a.width, b.width), max(a.width, b.width)
                        ratio = w_hi / max(w_lo, 1e-12)
                        if ratio > ratio_threshold and (best_match is None or ratio > best_match[0]):
                            best_match = (ratio, a, b)

                if best_match is None:
                    continue
                seen_pairs.add(sig)
                ratio, a, b = best_match

                matched_b: int | None = None
                best_rel_err = 1.0
                for b_cand in _BOOTSTRAP_CANDIDATES:
                    sq_b = math.sqrt(b_cand)
                    rel_err = abs(ratio - sq_b) / sq_b
                    if rel_err <= 0.18 and rel_err < best_rel_err:
                        best_rel_err = rel_err
                        matched_b = b_cand

                contradictions.append(
                    {
                        "row_key": rkey,
                        "metric": mkey,
                        "table_a": a.table_name,
                        "table_b": b.table_name,
                        "source_file_a": a.source_file,
                        "source_file_b": b.source_file,
                        "width_a": round(a.width, 6),
                        "width_b": round(b.width, 6),
                        "width_ratio": round(ratio, 3),
                        "estimate_a": a.estimate,
                        "estimate_b": b.estimate,
                        "matched_sqrt_B": matched_b,
                    }
                )

    alerts: list[Alert] = []
    if contradictions:
        contradictions.sort(key=lambda d: -d["width_ratio"])
        top = contradictions[0]
        any_sqrt_b = any(c["matched_sqrt_B"] is not None for c in contradictions)
        sev = "CRITICAL" if (top["width_ratio"] >= 10.0 or any_sqrt_b) else "HIGH"
        sqrt_note = (
            f" (ratio {top['width_ratio']:.1f}x matches sqrt({top['matched_sqrt_B']})="
            f"{math.sqrt(top['matched_sqrt_B']):.1f}x, diagnostic of erroneous SE-of-bootstrap-mean division by sqrt(B))"
            if top["matched_sqrt_B"] is not None
            else ""
        )
        alerts.append(
            Alert(
                rule_id="CORE-STAT-003",
                domain="core",
                module="statcheck",
                severity=sev,  # type: ignore[arg-type]
                priority="P0" if any_sqrt_b else "P1",
                title="Cross-sheet/cross-table confidence interval width contradiction",
                message=(
                    f"Matched task '{top['row_key']}' ({top['metric']}) exhibits a {top['width_ratio']:.1f}x "
                    f"CI width contradiction between '{top['table_a']}' (width={top['width_a']:.5f}) and "
                    f"'{top['table_b']}' (width={top['width_b']:.5f}){sqrt_note}."
                ),
                file=top.get("source_file_a") or top.get("source_file_b") or (tables[0].source_file if tables else None),
                location=f"'{top['table_a']}' vs '{top['table_b']}'",
                evidence={
                    "n_contradictions": len(contradictions),
                    "max_ratio": top["width_ratio"],
                    "sheet_a": top["table_a"],
                    "sheet_b": top["table_b"],
                    "source_file_a": top.get("source_file_a"),
                    "source_file_b": top.get("source_file_b"),
                    "contradictions": contradictions[:10],
                },
            )
        )

    return alerts, {"n_contradictions": len(contradictions), "contradictions": contradictions}


def audit_tables_suite(
    tables: list[TableData],
    methods_context: dict[str, Any] | None = None,
    suppress_rules: Sequence[Any] | None = None,
    signed_unbounded_columns: Sequence[str] | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Run all single-table and cross-table statistical sanity checks on a list of tables."""
    alerts: list[Alert] = []
    per_table_diag: list[dict[str, Any]] = []
    for tbl in tables:
        t_alerts, t_diag = audit_table_stats(
            tbl,
            methods_context=methods_context,
            suppress_rules=suppress_rules,
            signed_unbounded_columns=signed_unbounded_columns,
        )
        alerts.extend(t_alerts)
        per_table_diag.append(t_diag)

    cross_diag: dict[str, Any] = {"n_contradictions": 0}
    if len(tables) >= 2:
        c_alerts, cross_diag = audit_cross_table_ci_consistency(tables)
        alerts.extend(c_alerts)

    return alerts, {"per_table": per_table_diag, "cross_table": cross_diag}


def audit_stat_file(
    path: str | Path,
    methods_context: dict[str, Any] | None = None,
    suppress_rules: Sequence[Any] | None = None,
    signed_unbounded_columns: Sequence[str] | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Load an .xlsx/.csv/.tsv file and run the unified v0.3.1 statistical sanity suite."""
    tables = read_tables(path)
    return audit_tables_suite(
        tables,
        methods_context=methods_context,
        suppress_rules=suppress_rules,
        signed_unbounded_columns=signed_unbounded_columns,
    )

__all__ = [
    "_tables_semantically_mismatched",
    "audit_cross_table_ci_consistency",
    "audit_stat_file",
    "audit_table_stats",
    "audit_tables_suite",
    "exact_binomial_test",
    "exact_mcnemar_test",
    "paired_z_sensitivity_check",
]
