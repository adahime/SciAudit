"""Modular domain submodule `omics_bio.omics001_splits` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from dataclasses import dataclass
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
    count_delims_outside_quotes as _count_delims_outside_quotes,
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
    stem_key as _ast_stem_key,
    strip_r_comment as _strip_r_comment,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    Sequence,
    TableData,
    _CELL_ID_KEYS,
    _DONOR_GROUP_KEYS,
    _FOLD_COL_RE,
    _NA_TOKENS,
    _SEQ_GROUP_KEYS,
    _SPLIT_COL_RE,
    _check_omics_feature_clones,
    _classify_split_label,
    _collect_names,
    _collect_names_attrs_strings,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _norm_header,
    _pair_train_test_tables,
    _parse_r_statements,
    _walk_live_nodes,
    ast,
    canonicalize_donor_id,
    re,
)


# =============================================================================
# 4. OMICS-001: Cell-Level / Donor-Unaware Split Leakage
# =============================================================================

def audit_omics_split_tables(
    train_table: TableData,
    test_table: TableData,
    *,
    donor_keys: Sequence[str] | None = None,
    tol: float = 1e-10,
) -> list[Alert]:
    """Audit paired (train_table, test_table) for OMICS-001 donor/sample overlap & clones."""
    keys_set = {_norm_header(k) for k in (donor_keys or _DONOR_GROUP_KEYS)}
    alerts: list[Alert] = []

    tr_norm_map = {_norm_header(h): idx for idx, h in enumerate(train_table.headers)}
    te_norm_map = {_norm_header(h): idx for idx, h in enumerate(test_table.headers)}

    # Check if cell_id/barcode exists and is disjoint (classic single-cell cell-level split!)
    cell_cols = [c for c in sorted(_CELL_ID_KEYS) if c in tr_norm_map and c in te_norm_map]
    cell_ids_disjoint = False
    if cell_cols:
        cc = cell_cols[0]
        tr_cells = {
            str(r[tr_norm_map[cc]]).strip()
            for r in train_table.rows
            if tr_norm_map[cc] < len(r) and r[tr_norm_map[cc]] is not None and str(r[tr_norm_map[cc]]).strip()
        }
        te_cells = {
            str(r[te_norm_map[cc]]).strip()
            for r in test_table.rows
            if te_norm_map[cc] < len(r) and r[te_norm_map[cc]] is not None and str(r[te_norm_map[cc]]).strip()
        }
        if tr_cells and te_cells and tr_cells.isdisjoint(te_cells):
            cell_ids_disjoint = True

    matched_keys = [k for k in sorted(keys_set) if k in tr_norm_map and k in te_norm_map]
    exclude_from_numeric: set[str] = set(matched_keys) | set(cell_cols) | set(_SEQ_GROUP_KEYS)

    for key in matched_keys:
        tr_idx = tr_norm_map[key]
        te_idx = te_norm_map[key]
        tr_ents: dict[str, str] = {}
        te_ents: dict[str, str] = {}

        for row in train_table.rows:
            if tr_idx < len(row):
                canon = canonicalize_donor_id(row[tr_idx], key)
                if canon is not None and canon not in tr_ents:
                    tr_ents[canon] = str(row[tr_idx]).strip()

        te_total_valid = 0
        te_overlap_rows = 0
        for row in test_table.rows:
            if te_idx < len(row):
                canon = canonicalize_donor_id(row[te_idx], key)
                if canon is not None:
                    te_total_valid += 1
                    if canon not in te_ents:
                        te_ents[canon] = str(row[te_idx]).strip()
                    if canon in tr_ents:
                        te_overlap_rows += 1

        overlap_keys = sorted(set(tr_ents.keys()) & set(te_ents.keys()))
        if overlap_keys:
            examples = [
                f"{tr_ents[k]} == {te_ents[k]}" if tr_ents[k] != te_ents[k] else tr_ents[k]
                for k in overlap_keys[:5]
            ]
            frac = te_overlap_rows / max(te_total_valid, 1)
            cell_note = (
                " despite disjoint cell barcodes (classic cell-level single-cell split leakage)"
                if cell_ids_disjoint
                else ""
            )
            alerts.append(
                Alert(
                    rule_id="OMICS-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title=f"Cross-split donor/sample leakage on `{key}`",
                    message=(
                        f"{len(overlap_keys)} canonical `{key}` donor/sample entities "
                        f"({te_overlap_rows}/{te_total_valid} test rows, {frac * 100:.1f}%) appear in both "
                        f"`{train_table.name}` and `{test_table.name}`{cell_note} "
                        f"(e.g., {', '.join(examples[:3])})."
                    ),
                    file=test_table.source_file or train_table.source_file,
                    location=f"{train_table.name} vs {test_table.name} [{key}]",
                    evidence={
                        "leakage_type": "donor_sample_group_overlap",
                        "group_key": key,
                        "cell_ids_disjoint": cell_ids_disjoint,
                        "n_overlap_entities": len(overlap_keys),
                        "n_overlap_test_rows": te_overlap_rows,
                        "n_test_rows": te_total_valid,
                        "overlap_fraction": round(frac, 4),
                        "examples": examples,
                    },
                )
            )

    alerts.extend(
        _check_omics_feature_clones(
            train_table,
            test_table,
            exclude_cols=exclude_from_numeric,
            tol=tol,
        )
    )
    return alerts


def check_omics001_tabular(
    tables: Sequence[TableData],
    *,
    donor_keys: Sequence[str] | None = None,
    tol: float = 1e-10,
) -> list[Alert]:
    """Run OMICS-001 tabular donor/sample isolation audit across paired & split/fold tables."""
    keys_set = {_norm_header(k) for k in (donor_keys or _DONOR_GROUP_KEYS)}
    alerts: list[Alert] = []

    for tr_tbl, te_tbl in _pair_train_test_tables(tables):
        alerts.extend(audit_omics_split_tables(tr_tbl, te_tbl, donor_keys=donor_keys, tol=tol))

    for tbl in tables:
        if not tbl.headers or len(tbl.rows) < 4:
            continue
        norm_hdrs = [_norm_header(h) for h in tbl.headers]

        split_col_idx = next((i for i, nh in enumerate(norm_hdrs) if _SPLIT_COL_RE.match(nh)), None)
        if split_col_idx is not None:
            tr_rows: list[list[Any]] = []
            te_rows: list[list[Any]] = []
            val_rows: list[list[Any]] = []
            for row in tbl.rows:
                if split_col_idx >= len(row):
                    continue
                lbl = _classify_split_label(row[split_col_idx])
                if lbl == "train":
                    tr_rows.append(row)
                elif lbl == "test":
                    te_rows.append(row)
                elif lbl == "val":
                    val_rows.append(row)

            if tr_rows and te_rows:
                alerts.extend(
                    audit_omics_split_tables(
                        TableData(f"{tbl.name}[split=train]", tbl.headers, tr_rows, source_file=tbl.source_file),
                        TableData(f"{tbl.name}[split=test]", tbl.headers, te_rows, source_file=tbl.source_file),
                        donor_keys=donor_keys,
                        tol=tol,
                    )
                )
            elif tr_rows and val_rows:
                alerts.extend(
                    audit_omics_split_tables(
                        TableData(f"{tbl.name}[split=train]", tbl.headers, tr_rows, source_file=tbl.source_file),
                        TableData(f"{tbl.name}[split=val]", tbl.headers, val_rows, source_file=tbl.source_file),
                        donor_keys=donor_keys,
                        tol=tol,
                    )
                )
            continue

        fold_col_idx = next((i for i, nh in enumerate(norm_hdrs) if _FOLD_COL_RE.match(nh)), None)
        if fold_col_idx is not None:
            fold_vals = {
                str(r[fold_col_idx]).strip()
                for r in tbl.rows
                if fold_col_idx < len(r) and r[fold_col_idx] is not None
                and str(r[fold_col_idx]).strip().lower() not in _NA_TOKENS
            }
            if len(fold_vals) >= 2:
                for col_idx, nh in enumerate(norm_hdrs):
                    if nh not in keys_set:
                        continue
                    ent_to_folds: dict[str, set[str]] = {}
                    ent_display: dict[str, str] = {}
                    for row in tbl.rows:
                        if col_idx >= len(row) or fold_col_idx >= len(row):
                            continue
                        fval = str(row[fold_col_idx]).strip() if row[fold_col_idx] is not None else ""
                        if not fval or fval.lower() in _NA_TOKENS:
                            continue
                        canon = canonicalize_donor_id(row[col_idx], nh)
                        if canon is None:
                            continue
                        ent_to_folds.setdefault(canon, set()).add(fval)
                        if canon not in ent_display:
                            ent_display[canon] = str(row[col_idx]).strip()
                    leaked = sorted(k for k, fs in ent_to_folds.items() if len(fs) >= 2)
                    if leaked:
                        examples = [ent_display[k] for k in leaked[:5]]
                        alerts.append(
                            Alert(
                                rule_id="OMICS-001",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title=f"Cross-fold donor/sample leakage on `{nh}`",
                                message=(
                                    f"{len(leaked)} canonical `{nh}` donors/samples span multiple CV folds "
                                    f"in `{tbl.name}` (e.g., {', '.join(examples[:3])}), violating donor-level isolation."
                                ),
                                file=tbl.source_file,
                                location=f"{tbl.name} [{nh} x {tbl.headers[fold_col_idx]}]",
                                evidence={
                                    "leakage_type": "cross_fold_donor_overlap",
                                    "group_key": nh,
                                    "fold_col": tbl.headers[fold_col_idx],
                                    "n_leaked_entities": len(leaked),
                                    "n_folds": len(fold_vals),
                                    "examples": examples,
                                },
                            )
                        )

    return alerts


# --- OMICS-001 Code Checkers (Python AST + R) ---

_SC_PY_IMPORTS: frozenset[str] = frozenset(
    {
        "scanpy",
        "anndata",
        "scvi",
        "squidpy",
        "muon",
        "harmonypy",
        "cellrank",
        "scvelo",
        "celltypist",
        "scanorama",
        "bbknn",
        "scgen",
        "tangram",
        "decoupler",
        "scib",
    }
)
_SC_PY_TOKENS: frozenset[str] = frozenset(
    {
        "adata",
        "anndata",
        "read_h5ad",
        "h5ad",
        "loom",
        "scrna",
        "snrna",
        "single_cell",
        "singlecell",
        "cell_id",
        "cell_barcode",
        "barcode",
        "barcodes",
        "cell_type",
        "celltype",
        "orig_ident",
        "n_cells",
        "obsm",
        "scanpy",
        "scvi",
        "squidpy",
        "celltypist",
        "highly_variable_genes",
        "rank_genes_groups",
        "seurat",
    }
)
_DONOR_META_TOKENS: frozenset[str] = frozenset(
    {
        "donor_id",
        "donor",
        "donors",
        "patient_id",
        "patient",
        "patients",
        "subject_id",
        "subject",
        "subjects",
        "sample_id",
        "orig_ident",
        "orig.ident",
        "individual_id",
        "individual",
        "mouse_id",
        "animal_id",
        "tcga_id",
        "case_id",
        "specimen_id",
    }
)
_MULTI_SAMPLE_UNIT_TOKENS: frozenset[str] = frozenset(
    {"cell", "cells", "spot", "spots", "roi", "rois", "biopsy", "biopsies", "replicate", "replicates", "slice", "patch"}
)

_PY_RANDOM_SPLITTERS: frozenset[str] = frozenset(
    {
        "train_test_split",
        "KFold",
        "StratifiedKFold",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
        "random_split",
    }
)
_PY_GROUP_SPLITTERS: frozenset[str] = frozenset(
    {
        "GroupKFold",
        "StratifiedGroupKFold",
        "GroupShuffleSplit",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "RepeatedGroupKFold",
        "PredefinedSplit",
        "TimeSeriesSplit",
    }
)
_PY_CV_EVAL_FUNCS: frozenset[str] = frozenset(
    {"cross_val_score", "cross_validate", "cross_val_predict", "GridSearchCV", "RandomizedSearchCV"}
)
_CLEAN_DONOR_FUNC_RE = re.compile(
    r"(?:donor|patient|subject|sample|group|individual|mouse|cohort|study|batch)"
    r"[_]?(?:level[_]?)?(?:split|fold|cv|partition|holdout|lodo|lopo|logo)|"
    r"(?:split|fold|partition|leave_?one)[_]?(?:by[_]?)?(?:donor|patient|subject|sample|group|individual|mouse|cohort)",
    re.IGNORECASE,
)
_UNIQUE_DONOR_VAR_RE = re.compile(
    r"(?:unique_?(?:donors?|patients?|subjects?|samples?|individuals?|mice|mouse|groups?|cases?|cohorts?|orig_ident|tcga)|"
    r"(?:^|_)(?:donors|patients|subjects|individuals|donor_ids|patient_ids|subject_ids|sample_ids|unique_ids|group_ids)$)",
    re.IGNORECASE,
)


def _has_single_cell_python_context(live_nodes: Sequence[ast.AST]) -> tuple[bool, bool, list[str]]:
    """Return (has_sc_or_multisample_ctx, has_explicit_donor_meta, evidence_tokens)."""
    sc_hits: set[str] = set()
    donor_hits: set[str] = set()
    unit_hits: set[str] = set()

    for node in live_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0].lower()
                if top in _SC_PY_IMPORTS:
                    sc_hits.add(f"import:{top}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0].lower()
            if top in _SC_PY_IMPORTS:
                sc_hits.add(f"import:{top}")
        elif isinstance(node, ast.Name):
            low = node.id.lower()
            if low in _SC_PY_TOKENS or low.startswith("adata"):
                sc_hits.add(f"ident:{low}")
            if low in _DONOR_META_TOKENS:
                donor_hits.add(low)
            if low in _MULTI_SAMPLE_UNIT_TOKENS:
                unit_hits.add(low)
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            if low in _SC_PY_TOKENS:
                sc_hits.add(f"attr:{low}")
            if low in _DONOR_META_TOKENS:
                donor_hits.add(low)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 180:
            vlow = node.value.lower()
            if re.search(r"\.(?:h5ad|loom|mtx)\b", vlow):
                sc_hits.add("ext:h5ad_loom_mtx")
            if "orig.ident" in vlow:
                sc_hits.add("str:orig.ident")
                donor_hits.add("orig.ident")
            for tok in re.split(r"[^a-z0-9_]+", vlow):
                if tok in _SC_PY_TOKENS:
                    sc_hits.add(f"str:{tok}")
                if tok in _DONOR_META_TOKENS:
                    donor_hits.add(tok)
                if tok in _MULTI_SAMPLE_UNIT_TOKENS:
                    unit_hits.add(tok)

    if sc_hits:
        return True, bool(donor_hits), sorted(sc_hits)[:8]
    if donor_hits and unit_hits:
        return True, True, sorted(donor_hits | unit_hits)[:8]
    return False, bool(donor_hits), []


def check_omics001_python(doc: CodeDocument) -> list[Alert]:
    """OMICS-001 Python AST: random cell-level split on single-cell/multi-sample data without donor grouping."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    has_sc, has_donor_meta, ctx_ev = _has_single_cell_python_context(live_nodes)
    if not has_sc:
        return []

    unique_donor_vars: set[str] = set()
    has_clean_donor_split = False

    for node in live_nodes:
        if isinstance(node, ast.Assign):
            targets = _extract_assign_targets(list(node.targets))
            val = node.value
            if isinstance(val, ast.Call):
                cname = _get_call_name(val)
                if cname in ("unique", "set", "drop_duplicates", "keys"):
                    all_toks = {t.lower() for t in _collect_names_attrs_strings(val)}
                    if any(
                        any(k in t for k in ("donor", "patient", "subject", "sample", "orig.ident", "orig_ident", "individual", "mouse", "animal", "tcga", "case_id", "cohort", "group"))
                        for t in all_toks
                    ) or any(_UNIQUE_DONOR_VAR_RE.search(t) for t in targets):
                        unique_donor_vars.update(targets)
            for t in targets:
                if _UNIQUE_DONOR_VAR_RE.search(t):
                    unique_donor_vars.add(t)

        elif isinstance(node, ast.Call):
            cname = _get_call_name(node)
            full_name = _get_full_attr_name(node.func)
            if cname in _PY_GROUP_SPLITTERS or _CLEAN_DONOR_FUNC_RE.search(cname) or _CLEAN_DONOR_FUNC_RE.search(full_name):
                has_clean_donor_split = True
            if cname in _PY_CV_EVAL_FUNCS or cname == "split":
                for kw in node.keywords:
                    if kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                        has_clean_donor_split = True
                if cname == "split" and len(node.args) >= 3:
                    a2 = node.args[2]
                    if not (isinstance(a2, ast.Constant) and a2.value is None):
                        has_clean_donor_split = True
            if cname == "train_test_split" and node.args:
                arg0 = node.args[0]
                arg0_names = _collect_names(arg0)
                if (arg0_names & unique_donor_vars) or any(_UNIQUE_DONOR_VAR_RE.search(n) for n in arg0_names):
                    has_clean_donor_split = True
                elif isinstance(arg0, ast.Call) and _get_call_name(arg0) in ("unique", "set", "list"):
                    arg0_all = {t.lower() for t in _collect_names_attrs_strings(arg0)}
                    if any(
                        any(k in t for k in ("donor", "patient", "subject", "sample", "orig.ident", "orig_ident", "individual", "mouse", "tcga", "group"))
                        for t in arg0_all
                    ):
                        has_clean_donor_split = True
        elif isinstance(node, ast.FunctionDef) and _CLEAN_DONOR_FUNC_RE.search(node.name):
            has_clean_donor_split = True
        elif isinstance(node, (ast.Name, ast.Attribute)):
            ident = node.id if isinstance(node, ast.Name) else node.attr
            if ident in _PY_GROUP_SPLITTERS:
                has_clean_donor_split = True

    if has_clean_donor_split:
        return []

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    for node in live_nodes:
        if not isinstance(node, ast.Call):
            continue
        cname = _get_call_name(node)
        lineno = getattr(node, "lineno", 1)
        if lineno in seen_lines:
            continue

        flagged: str | None = None
        stratify_on_donor = False
        if cname in _PY_RANDOM_SPLITTERS:
            recv = _get_full_attr_name(node.func.value).lower() if isinstance(node.func, ast.Attribute) else ""
            if any(k in recv for k in ("group", "donor", "patient", "subject", "sample", "cohort")):
                continue
            flagged = cname
            if cname == "train_test_split":
                for kw in node.keywords:
                    if kw.arg == "stratify":
                        st_toks = {t.lower() for t in _collect_names_attrs_strings(kw.value)}
                        if any(any(d in t for d in ("donor", "patient", "orig.ident", "orig_ident", "subject", "sample")) for t in st_toks):
                            stratify_on_donor = True
        elif cname in _PY_CV_EVAL_FUNCS:
            has_groups_kw = any(
                kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                for kw in node.keywords
            )
            cv_kw = next((kw.value for kw in node.keywords if kw.arg == "cv"), None)
            is_int_or_default = cv_kw is None or (isinstance(cv_kw, ast.Constant) and isinstance(cv_kw.value, int))
            if not has_groups_kw and is_int_or_default:
                cv_repr = ast.unparse(cv_kw) if (cv_kw is not None and hasattr(ast, "unparse")) else "default"
                flagged = f"{cname}(cv={cv_repr})"

        if flagged:
            seen_lines.add(lineno)
            sev = "CRITICAL" if (has_donor_meta or stratify_on_donor) else "HIGH"
            prio = "P0" if (has_donor_meta or stratify_on_donor) else "P1"
            extra_note = (
                " (stratifying by donor/patient ID forces every donor into BOTH train and test!)"
                if stratify_on_donor
                else ""
            )
            alerts.append(
                Alert(
                    rule_id="OMICS-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity=sev,  # type: ignore[arg-type]
                    priority=prio,  # type: ignore[arg-type]
                    title="Cell-level / donor-unaware random split on single-cell omics data",
                    message=(
                        f"Random splitter `{flagged}` at {doc.format_location(lineno)} splits single-cell/multi-sample "
                        f"data ({', '.join(ctx_ev[:4])}) at the cell/row level without donor/patient/sample grouping "
                        f"(GroupKFold, StratifiedGroupKFold, GroupShuffleSplit, or LeaveOneGroupOut){extra_note}."
                    ),
                    file=doc.path,
                    location=doc.format_location(lineno),
                    evidence={
                        "leakage_type": "cell_level_donor_unaware_split",
                        "splitter": flagged,
                        "stratify_on_donor": stratify_on_donor,
                        "has_donor_metadata": has_donor_meta,
                        "domain_context": ctx_ev,
                    },
                )
            )
            if len(alerts) >= 3:
                break

    return alerts


# --- OMICS-001 R Checker ---

_R_SC_CTX_RE = re.compile(
    r"\b(?:Seurat|SingleCellExperiment|scater|scran|monocle3|GetAssayData|LayerData|"
    r"CreateSeuratObject|FindVariableFeatures|ScaleData|DefaultAssay|Read10X|"
    r"logcounts|colData|orig\.ident|scPred|SingleR|FetchData|NormalizeData)\b|"
    r"\b(?:seu|seurat_obj|sc_obj|sce)\s*[@\$]",
    re.IGNORECASE,
)
_R_DONOR_META_RE = re.compile(
    r"\b(?:donor_?id|donors?|patient_?id|patients?|subject_?id|sample_?id|orig\.ident|individual_?id|mouse_?id|tcga_?id)\b",
    re.IGNORECASE,
)
_R_CLEAN_GROUP_SPLIT_RE = re.compile(
    r"\b(?:groupKFold|group_vfold_cv|group_initial_split|group_mc_cv|groupdata2::partition|"
    r"leave_?one_?donor|donor_?split|patient_?split|group_?split)\b|"
    r"type\s*=\s*['\"]grouped['\"]",
    re.IGNORECASE,
)
_R_UNIQUE_DONOR_EXTRACT_RE = re.compile(
    r"\bunique\s*\([^)]*(?:donor|patient|subject|sample|orig\.ident|individual|mouse|tcga|case_?id)[^)]*\)",
    re.IGNORECASE,
)
_R_DONOR_IN_SPLIT_RE = re.compile(
    r"(?:%in%)\s*(?:train_?(?:donors?|patients?|samples?|subjects?|ids?)|test_?(?:donors?|patients?|samples?|subjects?|ids?)|tr_?(?:donors?|patients?)|te_?(?:donors?|patients?))",
    re.IGNORECASE,
)
_R_SUPERVISED_ML_HINT_RE = re.compile(
    r"\b(?:caret::train|trainControl|createDataPartition|createFolds|createMultiFolds|groupKFold|"
    r"initial_split|group_initial_split|vfold_cv|group_vfold_cv|sample\.split|cv\.glmnet|glmnet|"
    r"randomForest|ranger|xgboost|xgb\.train|lgb\.train|e1071|svm|nnet|rpart|gbm|mlr3|rsmp|"
    r"tidymodels|parsnip|scPred|trainModel|confusionMatrix|pROC::roc|pROC::auc|ROCR|"
    r"predict\s*\([^)]*(?:newdata|newx|test)|test_?(?:idx|cells|mat|expr|df|data|x|y|set|pred|auc|acc)|"
    r"X_test|y_test|-\s*train_?(?:idx|id|cells|ind|rows|cols))\b",
    re.IGNORECASE,
)
_R_RANDOM_SPLIT_CALL_RE = re.compile(
    r"\b(?:caret::)?(createDataPartition|createFolds|createMultiFolds)\s*\(|"
    r"\b(?:rsample::)?(initial_split|vfold_cv|mc_cv)\s*\(|"
    r"\b(?:caTools::)?(sample\.split)\s*\(|"
    r"\b(?:rsmp)\s*\(\s*['\"](?:cv|repeated_cv|holdout)['\"]",
    re.IGNORECASE,
)
_R_SAMPLE_CELL_SPLIT_RE = re.compile(
    r"\b(train_?(?:idx|id|ind|index|cells?|cols?|rows?|samples?)|tr_?(?:idx|cells?)|idx|split_?idx)\s*(?:<-|=)\s*"
    r"sample(?:\.int)?\s*\([^)]*(?:ncol|nrow|colnames|rownames|Cells|1\s*:|seq_len|length)",
    re.IGNORECASE,
)


def check_omics001_r(doc: CodeDocument) -> list[Alert]:
    """OMICS-001 R (`.R`/`.Rmd`): cell-level random split on Seurat/SCE without donor grouping."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)

    if not _R_SC_CTX_RE.search(full_live):
        return []
    # v0.3.1 Guard: Pure unsupervised Seurat/SCE atlas with NO supervised ML split -> 0 FP!
    if not _R_SUPERVISED_ML_HINT_RE.search(full_live):
        return []

    # Clean donor-grouped R split exemptions
    if _R_CLEAN_GROUP_SPLIT_RE.search(full_live):
        return []
    if _R_UNIQUE_DONOR_EXTRACT_RE.search(full_live) and (
        _R_DONOR_IN_SPLIT_RE.search(full_live)
        or re.search(r"%in%", full_live)
    ):
        return []

    has_donor_meta = bool(_R_DONOR_META_RE.search(full_live))
    has_complement_or_ml = bool(
        re.search(
            r"(?:-\s*(?:train_?(?:idx|id|ind|cells?)|tr_?idx|idx)|setdiff\s*\(|"
            r"\b(?:test_?(?:idx|cells?|mat|expr|df|data|seu|sce|x|y)|X_test|y_test|"
            r"glmnet|cv\.glmnet|randomForest|ranger|xgboost|caret::train|svm|predict\s*\(|confusionMatrix|pROC)\b)",
            full_live,
            re.IGNORECASE,
        )
    )

    alerts: list[Alert] = []
    seen_lines: set[int] = set()
    for st in stmts:
        if st.lineno in seen_lines:
            continue
        m_rand = _R_RANDOM_SPLIT_CALL_RE.search(st.text)
        m_samp = _R_SAMPLE_CELL_SPLIT_RE.search(st.text) if has_complement_or_ml else None
        splitter_name: str | None = None
        if m_rand:
            splitter_name = next((g for g in m_rand.groups() if g), m_rand.group(0).strip("("))
        elif m_samp:
            # Make sure sample() is not sampling unique donor IDs
            if not re.search(r"(?:donor|patient|subject|orig\.ident|individual|mouse)", st.text, re.I):
                splitter_name = "sample() cell-level split"

        if splitter_name:
            seen_lines.add(st.lineno)
            sev = "CRITICAL" if has_donor_meta else "HIGH"
            prio = "P0" if has_donor_meta else "P1"
            alerts.append(
                Alert(
                    rule_id="OMICS-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity=sev,  # type: ignore[arg-type]
                    priority=prio,  # type: ignore[arg-type]
                    title="Cell-level / donor-unaware random split in R single-cell workflow",
                    message=(
                        f"R splitter `{splitter_name}` at {doc.format_location(st.lineno)} splits single-cell "
                        "Seurat/SingleCellExperiment cells randomly without donor/patient/orig.ident grouping "
                        "(use `groupKFold`, `group_initial_split`, or split unique donor IDs first)."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={
                        "language": "r",
                        "leakage_type": "cell_level_donor_unaware_split",
                        "splitter": splitter_name,
                        "has_donor_metadata": has_donor_meta,
                    },
                )
            )
            if len(alerts) >= 3:
                break

    return alerts
