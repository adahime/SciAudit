"""Modular domain submodule `ai_cv_nlp.aicv004_metrics` (SciAudit v1.0)."""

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
    Alert,
    Any,
    DOMAIN_NAME,
    MODULE_NAME,
    ProfileSpec,
    Sequence,
    TableData,
    _NA_TOKENS,
    _ast_raw_cell,
    _norm_header,
    math,
    partial,
    re,
)


# =============================================================================
# 5. AICV-004: AI Benchmark Metric Identity & Hard Axiom Violations (P0 CRITICAL)
# =============================================================================

_SIGNED_OR_EXCLUDED_HDR_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:delta|diff|difference|gain|improv\w*|drop|change|shift|"
    r"err|error|resid\w*|bias|margin|gap|rel|relative|vs|minus|plus_?minus|std|sd|se|"
    r"sem|var|variance|zscore|z_?score|logit|logits|log_?prob\w*|cos_?sim|cosine|"
    r"reward|advantage|kl|kl_?div|elbo|loss|perplexity|ppl|fid|psnr|wer|cer|ter|cider|"
    r"embedding|emb|hidden|rank|epoch|step|iter|time|latency|fps|flops|params|"
    r"count|num|support|size|n_?samples?|total|lr|learning_?rate|weight|temp|temperature)(?:$|[_\s\-\)\]/%])|"
    r"[Δ±]|(?:\+/-)",
    re.IGNORECASE,
)

_MACRO_OR_AVG_CTX_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:macro|weighted|avg|average|mean|multi[-_\s]?class|multiclass|"
    r"overall|all[\s_\-]?classes|k[-_\s]?fold|\d+[-_\s]?fold|cross[-_\s]?val|cv|"
    r"seeds?|runs?)(?:$|[_\s\-\)\]/%])",
    re.IGNORECASE,
)

_STRICT_BINARY_OR_MICRO_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:micro|binary)(?:$|[_\s\-\)\]/%])",
    re.IGNORECASE,
)

_PRECISION_HDR_RE = re.compile(
    r"^(?:(?:macro|micro|weighted|binary|test|val|avg|mean|class|pos)[_\s\-]+)?(?:precision|prec)(?:\s*[\(\[]?%?[\)\]]?)?$",
    re.IGNORECASE,
)
_RECALL_HDR_RE = re.compile(
    r"^(?:(?:macro|micro|weighted|binary|test|val|avg|mean|class|pos)[_\s\-]+)?(?:recall|rec)(?:\s*[\(\[]?%?[\)\]]?)?$",
    re.IGNORECASE,
)
_F1_HDR_RE = re.compile(
    r"^(?:(?:macro|micro|weighted|binary|test|val|avg|mean|class|pos)[_\s\-]+)?(?:f1(?:[_\s\-]?score)?|f[_\s\-]?1|f[_\s\-]?measure)(?:\s*[\(\[]?%?[\)\]]?)?$",
    re.IGNORECASE,
)

# Unambiguous AI bounded metrics strictly in [0, 1] or [0, 100]%
_BOUNDED_01_HDR_RE = re.compile(
    r"^(?:(?:macro|micro|weighted|binary|test|val|avg|mean|overall|top[\s\-]?1|top[\s\-]?5|balanced)[_\s\-]+)?"
    r"(?:acc(?:uracy)?|balanced[_\s\-]?acc(?:uracy)?|top[\s\-]?1(?:[_\s\-]?acc(?:uracy)?)?|top[\s\-]?5(?:[_\s\-]?acc(?:uracy)?)?|"
    r"precision|prec|recall|rec|f1(?:[_\s\-]?score)?|f[_\s\-]?measure|"
    r"auc|auroc|roc[_\s\-]?auc|auprc|pr[_\s\-]?auc|"
    r"m?ap(?:@?50|@?75|@?50[:_\-]95|50|75)?|"
    r"m?iou|mean[_\s\-]?iou|dice(?:[_\s\-]?score|[\s_\-]?coef)?|"
    r"bleu(?:[_\s\-]?[1-4])?|sacrebleu|"
    r"rouge(?:[_\s\-]?(?:1|2|l|lsum))?|"
    r"meteor|bert[_\s\-]?score(?:[_\s\-]?(?:f1|p|r))?|"
    r"exact[_\s\-]?match|pass@\d+|pass_?at_?\d+|"
    r"hits?@\d+|hits?_?at_?\d+|recall@\d+|recall_?at_?\d+|mrr(?:@\d+)?|ndcg(?:@\d+)?|"
    r"ssim|spice|chrf)(?:\s*[\(\[]?%?[\)\]]?)?$",
    re.IGNORECASE,
)

_SSIM_HDR_RE = re.compile(r"\bssim\b", re.IGNORECASE)
_BERTSCORE_HDR_RE = re.compile(r"\bbert[_\s\-]?score\b", re.IGNORECASE)
_PCT_HDR_RE = re.compile(r"(?:%|\bpct\b|\bpercent(?:age)?\b)", re.IGNORECASE)
_INLINE_PM_EXTRACT_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:%?\s*)?(?:±|\+/-|\+-)\s*\d+(?:\.\d+)?\s*%?\s*$"
)
_INLINE_CI_EXTRACT_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*[\(\[]\s*[+-]?\d+(?:\.\d+)?\s*(?:[-–—,~]|to)\s*[+-]?\d+(?:\.\d+)?\s*%?\s*[\)\]]\s*$",
    re.IGNORECASE,
)
_PCT_NUM_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%\s*$")


def _parse_metric_cell(val: Any, raw_str: str = "") -> tuple[float | None, int, bool, bool]:
    """Parse a benchmark metric cell into `(value, decimals, has_pct_sign, has_pm_or_ci)`."""
    if val is None or isinstance(val, bool):
        return None, 4, False, False
    s_raw = raw_str.strip() if raw_str else (str(val).strip() if val is not None else "")
    if not s_raw or s_raw.lower() in _NA_TOKENS:
        return None, 4, False, False

    def _dec(tok: str) -> int:
        return len(tok.split(".", 1)[1]) if "." in tok else 0

    m_pm = _INLINE_PM_EXTRACT_RE.match(s_raw)
    if m_pm:
        try:
            f = float(m_pm.group(1))
            return (f, _dec(m_pm.group(1)), "%" in s_raw, True) if math.isfinite(f) else (None, 4, False, False)
        except ValueError:
            return None, 4, False, False

    m_ci = _INLINE_CI_EXTRACT_RE.match(s_raw)
    if m_ci:
        try:
            f = float(m_ci.group(1))
            return (f, _dec(m_ci.group(1)), "%" in s_raw, False) if math.isfinite(f) else (None, 4, False, False)
        except ValueError:
            return None, 4, False, False

    m_pct = _PCT_NUM_RE.match(s_raw)
    if m_pct:
        try:
            f = float(m_pct.group(1))
            return (f, _dec(m_pct.group(1)), True, False) if math.isfinite(f) else (None, 4, False, False)
        except ValueError:
            return None, 4, False, False

    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return None, 4, False, False
        dec = _dec(s_raw) if re.match(r"^[+-]?\d+(?:\.\d+)?$", s_raw) else 4
        return f, dec, False, False

    if re.match(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$", s_raw):
        try:
            f = float(s_raw)
            return (f, _dec(s_raw), False, False) if math.isfinite(f) else (None, 4, False, False)
        except ValueError:
            return None, 4, False, False
    return None, 4, False, False


_raw_cell = partial(_ast_raw_cell, fallback_to_rows=True, strip_val=False)


def _harmonic_mean(p: float, r: float) -> float:
    if p <= 0.0 or r <= 0.0:
        return 0.0
    return (2.0 * p * r) / (p + r)


def _check_prf1_triple(
    p: float,
    r: float,
    f1: float,
    *,
    dec_p: int,
    dec_r: int,
    dec_f1: int,
    is_macro_or_avg: bool,
    is_pct: bool,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify mathematical consistency of a (Precision, Recall, F1) triple with rounding interval & Macro-F1 guard."""
    scale_max = 100.0 if is_pct else 1.0
    if p < -1e-6 or r < -1e-6 or f1 < -1e-6 or p > scale_max + 1e-4 or r > scale_max + 1e-4 or f1 > scale_max + 1e-4:
        # Domain violation handled cleanly by bounds check (or flag here if out of range)
        return False, "", {}

    # Exact rounding half-unit error bounds (guard against float trailing-zero stripping like 0.90 -> "0.9")
    shared_dec = max(dec_p, dec_r, dec_f1)
    if not is_pct:
        shared_dec = max(shared_dec, 2)
    eff_dp = min(max(dec_p, shared_dec), 4)
    eff_dr = min(max(dec_r, shared_dec), 4)
    eff_df = min(max(dec_f1, shared_dec), 4)
    dp = 0.5 * (10.0 ** (-eff_dp))
    dr = 0.5 * (10.0 ** (-eff_dr))
    df = 0.5 * (10.0 ** (-eff_df))
    eps = 0.35 if is_pct else 0.0035

    h_exact = _harmonic_mean(p, r)
    h_lo = _harmonic_mean(max(0.0, p - dp), max(0.0, r - dr))
    h_hi = _harmonic_mean(min(scale_max, p + dp), min(scale_max, r + dr))

    max_pr = max(p, r)
    min_pr = min(p, r)
    upper_tol = max(dp, dr, df) + eps

    if is_macro_or_avg:
        # SURGICAL ZERO-FP GUARD:
        # By Jensen's inequality (concavity of harmonic mean), Macro-F1 / Weighted-F1 / Mean-F1
        # legitimately satisfies F1 <= H(P, R) (often noticeably below H(P, R)!).
        # ONLY flag mathematically IMPOSSIBLE violations: F1 > max(P, R) + tol or F1 > 2 * min(P, R) + tol!
        if f1 > max_pr + upper_tol:
            return (
                True,
                "macro_f1_exceeds_max_pr",
                {
                    "precision": p,
                    "recall": r,
                    "f1_reported": f1,
                    "harmonic_mean": round(h_exact, 5),
                    "max_pr": max_pr,
                    "scale": "percent" if is_pct else "unit",
                    "macro_mode": True,
                },
            )
        if f1 > 2.0 * min_pr + upper_tol:
            return (
                True,
                "macro_f1_exceeds_twice_min_pr",
                {
                    "precision": p,
                    "recall": r,
                    "f1_reported": f1,
                    "harmonic_mean": round(h_exact, 5),
                    "twice_min_pr": round(2.0 * min_pr, 5),
                    "scale": "percent" if is_pct else "unit",
                    "macro_mode": True,
                },
            )
        return False, "", {}

    # Binary / micro / per-class exact identity: F1 MUST lie inside exact rounding interval of 2PR/(P+R)
    lo_bound = h_lo - df - eps
    hi_bound = h_hi + df + eps
    if f1 < lo_bound or f1 > hi_bound:
        return (
            True,
            "f1_harmonic_mean_violation",
            {
                "precision": p,
                "recall": r,
                "f1_reported": f1,
                "f1_expected": round(h_exact, 5),
                "discrepancy": round(abs(f1 - h_exact), 5),
                "allowed_interval": [round(max(0.0, lo_bound), 5), round(hi_bound, 5)],
                "scale": "percent" if is_pct else "unit",
                "macro_mode": False,
            },
        )
    return False, "", {}


def _is_feature_f1_f2_table(headers: Sequence[str]) -> bool:
    """Return True if bare `f1` co-occurs with numbered feature columns `f0`/`f2`/`f3`."""
    norms = {_norm_header(h) for h in headers}
    return "f1" in norms and bool(norms & {"f0", "f2", "f3"})


def _classify_ai_bounded_metric(
    header: str,
    *,
    all_headers_norm: set[str],
    signed_cols: set[str],
    is_f1_f2_table: bool,
) -> tuple[bool, float]:
    """Return (is_bounded_ai_metric, min_allowed_unit_value)."""
    h_clean = header.strip()
    h_norm = _norm_header(h_clean)
    if not h_norm or h_norm in signed_cols:
        return False, 0.0
    if _SIGNED_OR_EXCLUDED_HDR_RE.search(h_clean):
        return False, 0.0
    if is_f1_f2_table and h_norm == "f1":
        return False, 0.0

    # Contextualize ambiguous short acronyms `em` and `ap`
    if h_norm == "em":
        nlp_ctx = {"f1", "f1_score", "bleu", "bleu4", "rouge", "rouge1", "rouge2", "rougel", "rouge_l", "exact_match", "accuracy", "acc", "precision", "recall", "meteor", "bertscore"}
        if not (all_headers_norm & nlp_ctx):
            return False, 0.0
        return True, 0.0
    if h_norm == "ap":
        cv_ctx = {"map", "map50", "map75", "ap50", "ap75", "iou", "miou", "ar", "precision", "recall", "f1", "auc", "auroc", "auprc"}
        if not (all_headers_norm & cv_ctx):
            return False, 0.0
        return True, 0.0

    if not _BOUNDED_01_HDR_RE.match(h_clean):
        return False, 0.0

    if _SSIM_HDR_RE.search(h_clean):
        return True, -1.0
    if _BERTSCORE_HDR_RE.search(h_clean) and "rescal" in h_clean.lower():
        return True, -1.0
    return True, 0.0


def _prefix_of_prf1_header(h: str) -> str:
    """Extract grouping prefix from headers like `macro_precision`, `test_f1`, `val_recall`."""
    norm = _norm_header(h)
    norm = re.sub(r"(?:^|_)(?:precision|prec|recall|rec|f1_?score|f1|f_?measure|p|r)$", "", norm).strip("_")
    return norm


def check_aicv004_tabular(
    tables: Sequence[TableData],
    *,
    profile: ProfileSpec | None = None,
    core_alerts: Sequence[Alert] | None = None,
) -> list[Alert]:
    """Detect AICV-004: P/R/F1 harmonic-mean violations (with Macro-F1 guard) & bounded AI metric axioms."""
    signed_cols = {_norm_header(c) for c in (profile.signed_unbounded_columns if profile else ())}

    # Track cells already flagged by STAT-006 to avoid redundant duplicate alerts
    stat006_tables: set[tuple[str | None, str]] = set()
    for a in (core_alerts or ()):
        if a.rule_id == "STAT-006":
            stat006_tables.add((a.file, a.location or ""))

    alerts: list[Alert] = []

    for tbl in tables:
        if not tbl.headers or not tbl.rows:
            continue
        headers = [h.strip() for h in tbl.headers]
        all_h_norm = {_norm_header(h) for h in headers}
        is_f1_f2 = _is_feature_f1_f2_table(headers)
        tbl_meta = f"{tbl.name} {' '.join(tbl.caption_lines[:2])}"
        tbl_is_macro_ctx = bool(_MACRO_OR_AVG_CTX_RE.search(tbl_meta)) and not bool(_STRICT_BINARY_OR_MICRO_RE.search(tbl_meta))

        # --- Pass A: Bounded AI Metric Domain Violations (Column-Oriented) ---
        # Pre-parse bounded columns to infer table-wide scale ([0,1] vs [0,100]%) accurately
        bounded_cols: dict[int, tuple[str, float, list[tuple[int, float, int, bool, bool]]]] = {}
        table_has_pct_metric = False
        table_has_unit_metric = False

        for j, h in enumerate(headers):
            is_b, min_u = _classify_ai_bounded_metric(
                h,
                all_headers_norm=all_h_norm,
                signed_cols=signed_cols,
                is_f1_f2_table=is_f1_f2,
            )
            if not is_b:
                continue
            parsed_rows: list[tuple[int, float, int, bool, bool]] = []
            for r_idx, row in enumerate(tbl.rows):
                if j >= len(row):
                    continue
                v, dec, has_pct, has_pm = _parse_metric_cell(row[j], _raw_cell(tbl, r_idx, j))
                if v is not None:
                    parsed_rows.append((r_idx, v, dec, has_pct, has_pm))
            if not parsed_rows:
                continue
            bounded_cols[j] = (h, min_u, parsed_rows)
            vals = [x[1] for x in parsed_rows]
            if _PCT_HDR_RE.search(h) or any(x[3] for x in parsed_rows):
                table_has_pct_metric = True
            elif any(2.0 <= v <= 100.0 for v in vals) and sum(1 for v in vals if 0.0 <= v <= 1.0) <= len(vals) // 2:
                table_has_pct_metric = True
            elif all(min_u <= v <= 1.0 for v in vals) and any(0.0 < v < 1.0 for v in vals):
                table_has_unit_metric = True

        col_is_pct: dict[int, bool] = {}
        for j, (h, min_u, parsed_rows) in bounded_cols.items():
            vals = [x[1] for x in parsed_rows]
            explicit_pct = bool(_PCT_HDR_RE.search(h)) or any(x[3] for x in parsed_rows)
            n_unit = sum(1 for v in vals if min_u <= v <= 1.0)
            n_pct_range = sum(1 for v in vals if 1.05 < v <= 100.0)
            n_gt_2_pct = sum(1 for v in vals if 2.0 <= v <= 100.0)
            if explicit_pct:
                is_pct = True
            elif n_gt_2_pct >= 1 and n_unit == 0:
                is_pct = True
            elif n_pct_range > n_unit and n_gt_2_pct >= 1:
                is_pct = True
            elif table_has_pct_metric and not table_has_unit_metric and any(v > 1.0 for v in vals) and not any(0.0 < v < 1.0 for v in vals):
                is_pct = True
            else:
                is_pct = False
            col_is_pct[j] = is_pct

            lo_limit = (min_u * 100.0) if is_pct else min_u
            hi_limit = 100.0 if is_pct else 1.0
            tol_b = 0.05 if is_pct else 0.0005

            # Check if this column is already flagged by STAT-006 (avoid duplicate alert)
            loc_col = f"sheet '{tbl.name}' col '{h}'"
            if (tbl.source_file, loc_col) in stat006_tables:
                continue

            bad_cells: list[dict[str, Any]] = []
            for r_idx, v, _, _, _ in parsed_rows:
                # Skip summary/count rows
                row_lbl = str(tbl.rows[r_idx][0]).strip().lower() if tbl.rows[r_idx] and tbl.rows[r_idx][0] is not None else ""
                if re.match(r"^(?:support|count|n|samples?|#?\s*total)$", row_lbl):
                    continue
                if v < lo_limit - tol_b or v > hi_limit + tol_b:
                    bad_cells.append(
                        {
                            "row": r_idx,
                            "row_label": row_lbl[:40],
                            "value": v,
                            "allowed_range": [lo_limit, hi_limit],
                        }
                    )
            if bad_cells:
                ex = bad_cells[0]
                alerts.append(
                    Alert(
                        rule_id="AICV-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"AI benchmark metric `{h}` strictly outside mathematical bounds [{lo_limit:g}, {hi_limit:g}]",
                        message=(
                            f"{len(bad_cells)} value(s) in `{h}` of '{tbl.name}' violate hard mathematical "
                            f"bounds [{lo_limit:g}, {hi_limit:g}] (e.g., row {ex['row'] + 1} reports {ex['value']:g})."
                        ),
                        file=tbl.source_file or tbl.name,
                        location=loc_col,
                        evidence={
                            "violation_type": "bounded_metric_out_of_range",
                            "column": h,
                            "scale": "percent" if is_pct else "unit",
                            "allowed_range": [lo_limit, hi_limit],
                            "n_violations": len(bad_cells),
                            "examples": bad_cells[:6],
                        },
                    )
                )

        # --- Pass B: Precision / Recall / F1 Mathematical Identity (Column-Oriented) ---
        p_cols: dict[str, int] = {}
        r_cols: dict[str, int] = {}
        f1_cols: dict[str, int] = {}
        bare_p_j: int | None = None
        bare_r_j: int | None = None

        for j, h in enumerate(headers):
            if _SIGNED_OR_EXCLUDED_HDR_RE.search(h) or _norm_header(h) in signed_cols:
                continue
            if is_f1_f2 and _norm_header(h) == "f1":
                continue
            hn = _norm_header(h)
            if _PRECISION_HDR_RE.match(h):
                p_cols[_prefix_of_prf1_header(h)] = j
            elif _RECALL_HDR_RE.match(h):
                r_cols[_prefix_of_prf1_header(h)] = j
            elif _F1_HDR_RE.match(h):
                f1_cols[_prefix_of_prf1_header(h)] = j
            elif hn == "p":
                bare_p_j = j
            elif hn == "r":
                bare_r_j = j

        # Allow bare `P` / `R` ONLY when BOTH bare P, bare R, and F1 co-occur!
        if "" not in p_cols and "" not in r_cols and "" in f1_cols and bare_p_j is not None and bare_r_j is not None:
            p_cols[""] = bare_p_j
            r_cols[""] = bare_r_j

        for pfx in sorted(set(p_cols.keys()) & set(r_cols.keys()) & set(f1_cols.keys())):
            pj, rj, fj = p_cols[pfx], r_cols[pfx], f1_cols[pfx]
            hp, hr, hf = headers[pj], headers[rj], headers[fj]
            hdr_macro = bool(_MACRO_OR_AVG_CTX_RE.search(f"{hp} {hr} {hf}")) and not bool(
                _STRICT_BINARY_OR_MICRO_RE.search(f"{hp} {hr} {hf}")
            )
            # Determine if this triple is percentage-scaled
            triple_pct = bool(
                col_is_pct.get(pj, False)
                or col_is_pct.get(rj, False)
                or col_is_pct.get(fj, False)
                or _PCT_HDR_RE.search(f"{hp} {hr} {hf}")
            )

            prf_violations: list[dict[str, Any]] = []
            for r_idx, row in enumerate(tbl.rows):
                if max(pj, rj, fj) >= len(row):
                    continue
                pv, dp, p_pct, p_pm = _parse_metric_cell(row[pj], _raw_cell(tbl, r_idx, pj))
                rv, dr, r_pct, r_pm = _parse_metric_cell(row[rj], _raw_cell(tbl, r_idx, rj))
                fv, df, f_pct, f_pm = _parse_metric_cell(row[fj], _raw_cell(tbl, r_idx, fj))
                if pv is None or rv is None or fv is None:
                    continue
                row_pct = triple_pct or p_pct or r_pct or f_pct or (max(pv, rv, fv) > 1.5 and max(pv, rv, fv) <= 100.0)
                # Inspect row label for macro/weighted/avg summary rows
                row_lbl = " ".join(
                    str(row[c]).strip() for c in range(min(2, len(row)))
                    if c not in (pj, rj, fj) and isinstance(row[c], str)
                )
                row_strict_bin = bool(_STRICT_BINARY_OR_MICRO_RE.search(row_lbl))
                row_macro = (
                    (hdr_macro or tbl_is_macro_ctx or bool(_MACRO_OR_AVG_CTX_RE.search(row_lbl)) or p_pm or r_pm or f_pm)
                    and not row_strict_bin
                )
                violated, vtype, ev = _check_prf1_triple(
                    pv,
                    rv,
                    fv,
                    dec_p=dp,
                    dec_r=dr,
                    dec_f1=df,
                    is_macro_or_avg=row_macro,
                    is_pct=row_pct,
                )
                if violated:
                    prf_violations.append({"row": r_idx, "row_label": row_lbl[:40], "vtype": vtype, **ev})

            if prf_violations:
                ex = prf_violations[0]
                is_mac = ex.get("macro_mode", False)
                title = (
                    f"Impossible Macro/Weighted F1 violation (`{hf}` exceeds mathematical bound of `{hp}`/`{hr}`)"
                    if is_mac
                    else f"Precision/Recall/F1 mathematical identity violation (`{hf}` != 2PR/(P+R))"
                )
                exp_val = ex.get("f1_expected", ex.get("harmonic_mean"))
                alerts.append(
                    Alert(
                        rule_id="AICV-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=title,
                        message=(
                            f"{len(prf_violations)} row(s) in '{tbl.name}' violate the P/R/F1 identity "
                            f"(e.g., row {ex['row'] + 1}: P={ex['precision']:g}, R={ex['recall']:g} -> "
                            f"H(P,R)={exp_val:g}, reported F1={ex['f1_reported']:g})."
                        ),
                        file=tbl.source_file or tbl.name,
                        location=f"sheet '{tbl.name}' cols ({hp}, {hr}, {hf})",
                        evidence={
                            "violation_type": ex["vtype"],
                            "columns": [hp, hr, hf],
                            "n_violations": len(prf_violations),
                            "examples": prf_violations[:6],
                        },
                    )
                )

        # --- Pass C: Transposed / Row-Oriented Metric Tables (col 0 = Metric, cols 1..k = Models) ---
        if len(headers) >= 2 and _norm_header(headers[0]) in ("metric", "metrics", "measure", "score", "evaluation", "eval_metric"):
            row_map: dict[str, tuple[int, str, bool]] = {}
            for r_idx, row in enumerate(tbl.rows):
                if not row or not isinstance(row[0], str):
                    continue
                m_lbl = row[0].strip()
                if _SIGNED_OR_EXCLUDED_HDR_RE.search(m_lbl) or _norm_header(m_lbl) in signed_cols:
                    continue
                is_mac_r = bool(_MACRO_OR_AVG_CTX_RE.search(m_lbl)) and not bool(_STRICT_BINARY_OR_MICRO_RE.search(m_lbl))
                if _PRECISION_HDR_RE.match(m_lbl) and "precision" not in row_map:
                    row_map["precision"] = (r_idx, m_lbl, is_mac_r)
                elif _RECALL_HDR_RE.match(m_lbl) and "recall" not in row_map:
                    row_map["recall"] = (r_idx, m_lbl, is_mac_r)
                elif _F1_HDR_RE.match(m_lbl) and "f1" not in row_map:
                    row_map["f1"] = (r_idx, m_lbl, is_mac_r)

                # Row-oriented bounded metric bounds check
                is_b, min_u = _classify_ai_bounded_metric(
                    m_lbl,
                    all_headers_norm={_norm_header(str(r[0])) for r in tbl.rows if r and isinstance(r[0], str)},
                    signed_cols=signed_cols,
                    is_f1_f2_table=False,
                )
                if is_b:
                    row_parsed: list[tuple[int, float, bool]] = []
                    for c_j in range(1, len(row)):
                        if _SIGNED_OR_EXCLUDED_HDR_RE.search(headers[c_j]):
                            continue
                        v, _, has_pct, _ = _parse_metric_cell(row[c_j], _raw_cell(tbl, r_idx, c_j))
                        if v is not None:
                            row_parsed.append((c_j, v, has_pct))
                    if row_parsed:
                        vals_r = [x[1] for x in row_parsed]
                        is_pct_r = (
                            bool(_PCT_HDR_RE.search(m_lbl))
                            or any(x[2] for x in row_parsed)
                            or (any(2.0 <= v <= 100.0 for v in vals_r) and sum(1 for v in vals_r if min_u <= v <= 1.0) == 0)
                        )
                        lo_l = (min_u * 100.0) if is_pct_r else min_u
                        hi_l = 100.0 if is_pct_r else 1.0
                        tol_b = 0.05 if is_pct_r else 0.0005
                        bad_r = [
                            {"model": headers[c_j], "value": v}
                            for c_j, v, _ in row_parsed
                            if v < lo_l - tol_b or v > hi_l + tol_b
                        ]
                        if bad_r:
                            alerts.append(
                                Alert(
                                    rule_id="AICV-004",
                                    domain=DOMAIN_NAME,
                                    module=MODULE_NAME,
                                    severity="CRITICAL",
                                    priority="P0",
                                    title=f"AI benchmark metric row `{m_lbl}` strictly outside [{lo_l:g}, {hi_l:g}]",
                                    message=(
                                        f"{len(bad_r)} model(s) in row `{m_lbl}` of '{tbl.name}' fall outside "
                                        f"[{lo_l:g}, {hi_l:g}] (e.g., {bad_r[0]['model']}={bad_r[0]['value']:g})."
                                    ),
                                    file=tbl.source_file or tbl.name,
                                    location=f"sheet '{tbl.name}' row '{m_lbl}'",
                                    evidence={
                                        "violation_type": "bounded_metric_out_of_range",
                                        "metric_row": m_lbl,
                                        "allowed_range": [lo_l, hi_l],
                                        "examples": bad_r[:6],
                                    },
                                )
                            )

            if {"precision", "recall", "f1"}.issubset(row_map.keys()):
                pr_i, p_lbl, p_mac = row_map["precision"]
                rr_i, r_lbl, r_mac = row_map["recall"]
                fr_i, f_lbl, f_mac = row_map["f1"]
                for c_j in range(1, len(headers)):
                    if _SIGNED_OR_EXCLUDED_HDR_RE.search(headers[c_j]):
                        continue
                    if c_j >= min(len(tbl.rows[pr_i]), len(tbl.rows[rr_i]), len(tbl.rows[fr_i])):
                        continue
                    pv, dp, p_pct, p_pm = _parse_metric_cell(tbl.rows[pr_i][c_j], _raw_cell(tbl, pr_i, c_j))
                    rv, dr, r_pct, r_pm = _parse_metric_cell(tbl.rows[rr_i][c_j], _raw_cell(tbl, rr_i, c_j))
                    fv, df, f_pct, f_pm = _parse_metric_cell(tbl.rows[fr_i][c_j], _raw_cell(tbl, fr_i, c_j))
                    if pv is None or rv is None or fv is None:
                        continue
                    is_pct_c = bool(
                        _PCT_HDR_RE.search(f"{p_lbl} {r_lbl} {f_lbl} {headers[c_j]}")
                        or p_pct
                        or r_pct
                        or f_pct
                        or (max(pv, rv, fv) > 1.5 and max(pv, rv, fv) <= 100.0)
                    )
                    is_mac_c = (p_mac or r_mac or f_mac or tbl_is_macro_ctx or p_pm or r_pm or f_pm) and not bool(
                        _STRICT_BINARY_OR_MICRO_RE.search(f"{p_lbl} {r_lbl} {f_lbl} {headers[c_j]}")
                    )
                    violated, vtype, ev = _check_prf1_triple(
                        pv,
                        rv,
                        fv,
                        dec_p=dp,
                        dec_r=dr,
                        dec_f1=df,
                        is_macro_or_avg=is_mac_c,
                        is_pct=is_pct_c,
                    )
                    if violated:
                        alerts.append(
                            Alert(
                                rule_id="AICV-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title=f"Precision/Recall/F1 mathematical identity violation for `{headers[c_j]}`",
                                message=(
                                    f"Column `{headers[c_j]}` in '{tbl.name}' reports P={pv:g}, R={rv:g} "
                                    f"(H={_harmonic_mean(pv, rv):.4f}), incompatible with F1={fv:g}."
                                ),
                                file=tbl.source_file or tbl.name,
                                location=f"sheet '{tbl.name}' col '{headers[c_j]}'",
                                evidence={"violation_type": vtype, "model": headers[c_j], **ev},
                            )
                        )

    return alerts
