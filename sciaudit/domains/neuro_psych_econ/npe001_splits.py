"""Modular domain submodule `neuro_psych_econ.npe001_splits` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Sequence
import numpy as np
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, DomainCheckContext, TableData
from functools import partial
from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
    count_delims_outside_quotes as _count_delims_outside_quotes,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    parse_r_statements as _ast_parse_r_statements,
    raw_cell as _ast_raw_cell,
    split_r_comment as _split_r_comment,
    stem_key as _ast_stem_key,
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
    _FINE_SLICE_KEYS,
    _FOLD_COL_RE,
    _NA_TOKENS,
    _RUN_SESSION_KEYS,
    _SPLIT_COL_RE,
    _SUBJECT_GROUP_KEYS,
    _build_parent_map,
    _check_npe_feature_clones,
    _classify_split_label,
    _collect_names,
    _collect_names_attrs_strings,
    _extract_assign_targets,
    _get_call_name,
    _norm_header,
    _pair_train_test_tables,
    _parse_matlab_statements,
    _parse_r_statements,
    _walk_live_nodes,
    ast,
    canonicalize_subject_id,
    re,
)


# =============================================================================
# 4. NPE-001: Subject / EEG-Window / fMRI-TR / Trial-Slice Leakage
# =============================================================================

def audit_npe_split_tables(
    train_table: TableData,
    test_table: TableData,
    *,
    subject_keys: Sequence[str] | None = None,
    tol: float = 1e-10,
) -> list[Alert]:
    """Audit paired (train_table, test_table) for NPE-001 subject overlap & feature clones."""
    keys_set = {_norm_header(k) for k in (subject_keys or _SUBJECT_GROUP_KEYS)}
    alerts: list[Alert] = []

    tr_norm_map = {_norm_header(h): idx for idx, h in enumerate(train_table.headers)}
    te_norm_map = {_norm_header(h): idx for idx, h in enumerate(test_table.headers)}

    # Check whether fine-grained window/epoch/trial/TR IDs are disjoint across splits
    slice_cols = [c for c in sorted(_FINE_SLICE_KEYS) if c in tr_norm_map and c in te_norm_map]
    slice_ids_disjoint = False
    if slice_cols:
        sc = slice_cols[0]
        tr_s = {
            str(r[tr_norm_map[sc]]).strip()
            for r in train_table.rows
            if tr_norm_map[sc] < len(r) and r[tr_norm_map[sc]] is not None and str(r[tr_norm_map[sc]]).strip()
        }
        te_s = {
            str(r[te_norm_map[sc]]).strip()
            for r in test_table.rows
            if te_norm_map[sc] < len(r) and r[te_norm_map[sc]] is not None and str(r[te_norm_map[sc]]).strip()
        }
        if tr_s and te_s and not (tr_s & te_s):
            slice_ids_disjoint = True

    # Check if run/session IDs are strictly disjoint (for single-subject within-subject guard)
    run_cols = [c for c in sorted(_RUN_SESSION_KEYS) if c in tr_norm_map and c in te_norm_map]
    runs_strictly_disjoint = False
    if run_cols:
        rc = run_cols[0]
        tr_r = {
            str(r[tr_norm_map[rc]]).strip().lower()
            for r in train_table.rows
            if tr_norm_map[rc] < len(r) and r[tr_norm_map[rc]] is not None and str(r[tr_norm_map[rc]]).strip()
        }
        te_r = {
            str(r[te_norm_map[rc]]).strip().lower()
            for r in test_table.rows
            if te_norm_map[rc] < len(r) and r[te_norm_map[rc]] is not None and str(r[te_norm_map[rc]]).strip()
        }
        if tr_r and te_r and not (tr_r & te_r):
            runs_strictly_disjoint = True

    matched_subject_cols = [
        k for k in _SUBJECT_GROUP_KEYS if k in keys_set and k in tr_norm_map and k in te_norm_map
    ]
    for extra_k in sorted(keys_set):
        if extra_k not in matched_subject_cols and extra_k in tr_norm_map and extra_k in te_norm_map:
            matched_subject_cols.append(extra_k)

    exclude_cols: set[str] = set(matched_subject_cols) | _FINE_SLICE_KEYS | _RUN_SESSION_KEYS

    for col_norm in matched_subject_cols:
        tr_idx = tr_norm_map[col_norm]
        te_idx = te_norm_map[col_norm]
        tr_vals: set[str] = set()
        te_vals: set[str] = set()
        for row in train_table.rows:
            if tr_idx < len(row):
                c = canonicalize_subject_id(row[tr_idx], col_norm)
                if c is not None:
                    tr_vals.add(c)
        for row in test_table.rows:
            if te_idx < len(row):
                c = canonicalize_subject_id(row[te_idx], col_norm)
                if c is not None:
                    te_vals.add(c)
        if not tr_vals or not te_vals:
            continue
        overlap = sorted(tr_vals & te_vals)
        if not overlap:
            continue
        all_unique = tr_vals | te_vals
        # Zero-FP guard: explicit single-subject dataset cleanly split by disjoint runs/sessions
        if len(all_unique) == 1 and runs_strictly_disjoint:
            continue

        ov_frac = len(overlap) / max(len(te_vals), 1)
        is_p0 = slice_ids_disjoint or ov_frac >= 0.05 or len(overlap) >= 2
        alerts.append(
            Alert(
                rule_id="NPE-001",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL" if is_p0 else "HIGH",
                priority="P0" if is_p0 else "P1",
                title=f"Subject/participant leakage across train/test splits on `{col_norm}`",
                message=(
                    f"{len(overlap)}/{len(te_vals)} ({ov_frac * 100:.1f}%) test entities on `{col_norm}` "
                    f"also appear in training (`{train_table.name}` vs `{test_table.name}`)"
                    + (" while trial/window/epoch IDs are disjoint (window-level split leakage)." if slice_ids_disjoint else ".")
                ),
                file=test_table.source_file or train_table.source_file,
                location=f"{train_table.name} vs {test_table.name} ({col_norm})",
                evidence={
                    "leakage_type": "subject_split_overlap",
                    "group_key": col_norm,
                    "n_overlap": len(overlap),
                    "n_test_entities": len(te_vals),
                    "overlap_fraction": round(ov_frac, 4),
                    "slice_ids_disjoint": slice_ids_disjoint,
                    "examples": overlap[:8],
                },
            )
        )
        break

    # Continuous neuro feature-vector clones check
    if not alerts:
        alerts.extend(
            _check_npe_feature_clones(
                train_table,
                test_table,
                exclude_cols=exclude_cols,
                tol=tol,
            )
        )
    return alerts


def check_npe001_tabular(
    tables: Sequence[TableData],
    *,
    tol: float = 1e-10,
) -> list[Alert]:
    """Check paired train/test tables and single-table split/fold columns for NPE-001."""
    alerts: list[Alert] = []

    # 1. Paired train/test tables
    for tr_tbl, te_tbl in _pair_train_test_tables(tables):
        alerts.extend(audit_npe_split_tables(tr_tbl, te_tbl, tol=tol))

    # 2. Single-table split or fold columns
    for tbl in tables:
        if tbl.n_rows < 4 or not tbl.headers:
            continue
        norm_map = {_norm_header(h): idx for idx, h in enumerate(tbl.headers)}
        subj_cols = [k for k in _SUBJECT_GROUP_KEYS if k in norm_map]
        if not subj_cols:
            continue
        scol = subj_cols[0]
        s_idx = norm_map[scol]

        run_cols = [k for k in sorted(_RUN_SESSION_KEYS) if k in norm_map]
        r_idx = norm_map[run_cols[0]] if run_cols else None

        slice_cols = [k for k in sorted(_FINE_SLICE_KEYS) if k in norm_map]
        sl_idx = norm_map[slice_cols[0]] if slice_cols else None

        split_idx = next((i for i, h in enumerate(tbl.headers) if _SPLIT_COL_RE.match(h.strip())), None)
        if split_idx is not None:
            tr_rows: list[list[Any]] = []
            te_rows: list[list[Any]] = []
            va_rows: list[list[Any]] = []
            for row in tbl.rows:
                if split_idx >= len(row):
                    continue
                lbl = _classify_split_label(row[split_idx])
                if lbl == "train":
                    tr_rows.append(row)
                elif lbl == "test":
                    te_rows.append(row)
                elif lbl == "val":
                    va_rows.append(row)
            if tr_rows and te_rows:
                t_tr = TableData(f"{tbl.name}[train]", tbl.headers, tr_rows, source_file=tbl.source_file)
                t_te = TableData(f"{tbl.name}[test]", tbl.headers, te_rows, source_file=tbl.source_file)
                alerts.extend(audit_npe_split_tables(t_tr, t_te, tol=tol))
            elif tr_rows and va_rows:
                t_tr = TableData(f"{tbl.name}[train]", tbl.headers, tr_rows, source_file=tbl.source_file)
                t_va = TableData(f"{tbl.name}[val]", tbl.headers, va_rows, source_file=tbl.source_file)
                alerts.extend(audit_npe_split_tables(t_tr, t_va, tol=tol))

        fold_idx = next((i for i, h in enumerate(tbl.headers) if _FOLD_COL_RE.match(h.strip())), None)
        if fold_idx is not None:
            subj_to_folds: dict[str, set[str]] = {}
            run_to_folds: dict[str, set[str]] = {}
            slice_to_folds: dict[str, set[str]] = {}
            for row in tbl.rows:
                if fold_idx >= len(row) or s_idx >= len(row):
                    continue
                fv = row[fold_idx]
                if fv is None or str(fv).strip().lower() in _NA_TOKENS:
                    continue
                fstr = str(fv).strip()
                sv = canonicalize_subject_id(row[s_idx], scol)
                if sv is not None:
                    subj_to_folds.setdefault(sv, set()).add(fstr)
                if r_idx is not None and r_idx < len(row) and row[r_idx] is not None:
                    rv = str(row[r_idx]).strip().lower()
                    if rv and rv not in _NA_TOKENS:
                        run_to_folds.setdefault(rv, set()).add(fstr)
                if sl_idx is not None and sl_idx < len(row) and row[sl_idx] is not None:
                    slv = str(row[sl_idx]).strip().lower()
                    if slv and slv not in _NA_TOKENS:
                        slice_to_folds.setdefault(slv, set()).add(fstr)

            # Single-subject disjoint-run CV guard
            if len(subj_to_folds) == 1 and run_to_folds and all(len(fs) == 1 for fs in run_to_folds.values()):
                continue

            leaked = sorted(k for k, fs in subj_to_folds.items() if len(fs) > 1)
            if leaked:
                slice_disjoint = bool(slice_to_folds) and all(len(fs) == 1 for fs in slice_to_folds.values())
                alerts.append(
                    Alert(
                        rule_id="NPE-001",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Subject/participant leakage across CV folds on `{scol}`",
                        message=(
                            f"{len(leaked)}/{len(subj_to_folds)} unique `{scol}` entities appear in multiple CV folds "
                            f"within `{tbl.name}` (e.g., {', '.join(leaked[:5])})."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} ({scol} x fold)",
                        evidence={
                            "leakage_type": "cv_fold_subject_overlap",
                            "group_key": scol,
                            "n_leaked_entities": len(leaked),
                            "n_total_entities": len(subj_to_folds),
                            "slice_ids_disjoint": slice_disjoint,
                            "examples": leaked[:8],
                        },
                    )
                )

    return alerts


# --- NPE-001 Python AST ---

_PY_NEURO_LIBS: frozenset[str] = frozenset(
    {
        "mne",
        "nilearn",
        "braindecode",
        "pyriemann",
        "moabb",
        "neurokit2",
        "yasa",
        "eeglabio",
        "autoreject",
        "dipy",
        "nipype",
        "pybids",
        "nltools",
        "psychopy",
    }
)

# Unambiguous neuro/EEG/fMRI/BCI identifiers (NEVER bare epoch/epochs/tr_idx/bold/window/segment!)
_PY_STRONG_NEURO_RE = re.compile(
    r"(?:^|_)(?:eeg|meg|fmri|rsfmri|rs_?fmri|bold_?signal|bold_?fmri|bold_?trs|fmri_?trs|fmri_?tr|fmri_?run|"
    r"erp|bids|evoked|raw_?eeg|eeg_?data|fmri_?data|eeg_?epochs|mne_?epochs|eeg_?windows|"
    r"make_fixed_length_epochs|create_epochs|windows_?ds|windows_?dataset|"
    r"sleep_?stage|motor_?imagery|bci|connectome|parcellation|mvpa|searchlight|"
    r"chb_?mit|physionet|deap|seed_?eeg|bandpower|psd_?alpha|repetition_?time)(?:$|_)",
    re.IGNORECASE,
)

# Multi-observation-per-subject markers (only activate NPE-001 when paired with a subject/participant key!)
_PY_REPEATED_OBS_RE = re.compile(
    r"(?:^|_)(?:epoch_?id|window_?id|sliding_?window|time_?window|"
    r"session_?id|run_?id|recording_?id|trial_?id|repeated_?measures|"
    r"longitudinal|within_?subject|timepoints?|visits?|waves?|follow_?up|abcd)(?:$|_)",
    re.IGNORECASE,
)

_PY_SUBJECT_KEY_RE = re.compile(
    r"(?:^|_)(?:subject_?id|sub_?id|subj_?id|participant_?id|participantid|bids_?id|subject|subjects|"
    r"participant|participants|session_?id|recording_?id|run_?id|patient_?id|donor_?id)(?:$|_)",
    re.IGNORECASE,
)

_PY_UNGROUPED_SPLITTERS: frozenset[str] = frozenset(
    {
        "train_test_split",
        "KFold",
        "StratifiedKFold",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "random_split",
    }
)

_PY_GROUPED_SPLITTERS: frozenset[str] = frozenset(
    {
        "GroupKFold",
        "StratifiedGroupKFold",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "GroupShuffleSplit",
        "TimeSeriesSplit",
        "PredefinedSplit",
    }
)

_PY_CV_WRAPPERS: frozenset[str] = frozenset(
    {"cross_val_score", "cross_validate", "cross_val_predict", "GridSearchCV", "RandomizedSearchCV"}
)

_PY_UNIQUE_GROUP_VAR_RE = re.compile(
    r"(?:unique_?(?:sub|subj|subject|participant|patient|run|session|recording|group|id)s?|"
    r"(?:sub|subj|subject|participant|run|session)s?_(?:list|ids|unique|arr|all|idx|indices)|"
    r"all_(?:subjects|participants|subs|runs|sessions))",
    re.IGNORECASE,
)

_PY_SUBJ_SPLIT_LHS_RE = re.compile(
    r"(?:(?:^|_)(?:sub|subj|subject|participant|patient|run|session)s?_(?:tr|train|te|test|val|valid|idx|ids)(?:$|_)|"
    r"(?:^|_)(?:tr|train|te|test|val|valid)_(?:sub|subj|subject|participant|patient|run|session)s?(?:$|_))",
    re.IGNORECASE,
)

_PY_SUBJ_COUNT_ARG_RE = re.compile(
    r"(?:^|_)(?:n_?(?:sub|subj|subject|participant|patient)s?|num_?(?:sub|subj|subject|participant)s?|"
    r"(?:sub|subj|subject|participant)s?_?(?:count|num|len|total)|subjects|participants)(?:$|_)",
    re.IGNORECASE,
)

_PY_CV_BENCHMARK_RE = re.compile(
    r"^(?:mnist|emnist|fashion_?mnist|kmnist|cifar10|cifar100|cifar|imagenet|svhn|stl10)$",
    re.IGNORECASE,
)

_PY_STRUCTURAL_MRI_RE = re.compile(
    r"(?:^|_)(?:smri|structural_?mri|t1w|t1_?weighted|vbm|cortical_?thickness|brain_?age|"
    r"freesurfer|aseg|aparc|anatomical|structural)(?:$|_)",
    re.IGNORECASE,
)

_PY_SINGLE_SUBJ_RUN_GUARD_RE = re.compile(
    r"(?:single_?subject|within_?subject|one_?subject|sub[-_]0?1_?only)",
    re.IGNORECASE,
)


def _extract_py_imports(tree: ast.AST) -> set[str]:
    """Extract top-level imports, treating `nilearn.plotting`-only imports as non-decoding visualization."""
    imps: set[str] = set()
    nilearn_non_plot = False
    nilearn_seen = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                full = alias.name.lower()
                top = full.split(".", 1)[0]
                if top == "nilearn":
                    nilearn_seen = True
                    if full != "nilearn.plotting":
                        nilearn_non_plot = True
                else:
                    imps.add(top)
        elif isinstance(node, ast.ImportFrom) and node.module:
            full = node.module.lower()
            top = full.split(".", 1)[0]
            if top == "nilearn":
                nilearn_seen = True
                if not full.startswith("nilearn.plotting"):
                    nilearn_non_plot = True
            else:
                imps.add(top)
    if nilearn_seen and nilearn_non_plot:
        imps.add("nilearn")
    return imps


def _expr_is_unique_group_collection(expr: ast.AST, unique_group_vars: set[str]) -> bool:
    if isinstance(expr, ast.Name):
        if expr.id in unique_group_vars or _PY_UNIQUE_GROUP_VAR_RE.search(expr.id):
            return True
    if isinstance(expr, ast.Call):
        cname = _get_call_name(expr)
        if cname in ("unique", "set", "sorted", "list", "array"):
            tokens = _collect_names_attrs_strings(expr)
            if any(_PY_SUBJECT_KEY_RE.search(t) for t in tokens):
                return True
            if cname in ("sorted", "list", "array") and expr.args:
                if _expr_is_unique_group_collection(expr.args[0], unique_group_vars):
                    return True
        # Explicit subject-index range: np.arange(n_subjects), range(n_subjects), np.arange(len(subjects))
        if cname in ("arange", "range"):
            tokens = _collect_names_attrs_strings(expr)
            if any(_PY_SUBJ_COUNT_ARG_RE.search(t) for t in tokens):
                return True
    return False


def _is_subj_groupby_agg_expr(expr: ast.AST) -> bool:
    """Detect df.groupby('subject_id'|'participantID')...mean()/median()/agg()/first() aggregation."""
    has_gb_subj = False
    has_agg = False
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call):
            cn = _get_call_name(sub)
            if cn == "groupby":
                toks = _collect_names_attrs_strings(sub)
                if any(_PY_SUBJECT_KEY_RE.search(t) for t in toks):
                    has_gb_subj = True
            elif cn in ("mean", "median", "sum", "std", "var", "min", "max", "first", "last", "agg", "aggregate", "nunique", "count"):
                has_agg = True
    return has_gb_subj and has_agg


def check_npe001_python(doc: CodeDocument) -> list[Alert]:
    """NPE-001 Python AST: ungrouped random splits on multi-window/epoch/subject neuro/psych data."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    imports = _extract_py_imports(tree)
    has_neuro_lib = bool(imports & _PY_NEURO_LIBS)

    all_tokens: set[str] = set()
    for n in live_nodes:
        if isinstance(n, ast.Name):
            all_tokens.add(n.id)
        elif isinstance(n, ast.Attribute):
            all_tokens.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) <= 120:
            all_tokens.add(n.value)

    has_strong_neuro = any(_PY_STRONG_NEURO_RE.search(t) for t in all_tokens)
    has_repeated_obs = any(_PY_REPEATED_OBS_RE.search(t) for t in all_tokens)
    has_subject_marker = any(_PY_SUBJECT_KEY_RE.search(t) for t in all_tokens)
    has_npe_context = has_neuro_lib or has_strong_neuro or (has_subject_marker and has_repeated_obs)

    # Zero-FP guard: standard non-neuro CV benchmark datasets (MNIST/EMNIST/CIFAR) without EEG/fMRI
    is_non_neuro_cv_bench = (
        any(_PY_CV_BENCHMARK_RE.match(t) for t in all_tokens)
        and not has_neuro_lib
        and not has_strong_neuro
    )
    if is_non_neuro_cv_bench:
        has_npe_context = False

    # Zero-FP guard: cross-sectional 1-scan-per-subject structural MRI (T1w/sMRI/VBM/FreeSurfer/brain-age)
    # with NO functional/EEG/window/multi-timepoint markers
    if has_npe_context and any(_PY_STRUCTURAL_MRI_RE.search(t) for t in all_tokens):
        has_func_or_eeg = bool(imports & {"mne", "braindecode", "pyriemann", "moabb", "eeglabio"}) or any(
            re.search(r"(?:^|_)(?:eeg|meg|fmri|rsfmri|rs_?fmri|bold_?signal|bold_?fmri|bold_?trs|fmri_?trs|erp|windows_?ds|eeg_?epochs)(?:$|_)", t, re.I)
            for t in all_tokens
        )
        if not has_func_or_eeg and not has_repeated_obs:
            has_npe_context = False

    # Track unique-subject / unique-run collections, subject-aggregated frames, and splitter variable types
    unique_group_vars: set[str] = set()
    subj_aggregated_vars: set[str] = set()
    ungrouped_splitter_vars: dict[str, str] = {}
    grouped_splitter_vars: set[str] = set()
    isin_checked_vars: set[str] = set()
    has_any_subj_groupby_agg = False

    for n in live_nodes:
        if isinstance(n, ast.Call) and _get_call_name(n) == "isin" and n.args:
            isin_checked_vars.update(_collect_names(n.args[0]))
        if isinstance(n, ast.Assign):
            targets = _extract_assign_targets(n.targets)
            if _expr_is_unique_group_collection(n.value, unique_group_vars):
                unique_group_vars.update(targets)
            elif _is_subj_groupby_agg_expr(n.value):
                subj_aggregated_vars.update(targets)
                has_any_subj_groupby_agg = True
            elif isinstance(n.value, ast.Call):
                cn = _get_call_name(n.value)
                if cn in _PY_UNGROUPED_SPLITTERS and cn not in ("train_test_split", "random_split"):
                    for t in targets:
                        ungrouped_splitter_vars[t] = cn
                elif cn in _PY_GROUPED_SPLITTERS:
                    grouped_splitter_vars.update(targets)
            # Propagate subject-level aggregation through simple column subsetting `X = subj_df[cols]`
            if subj_aggregated_vars and (_collect_names(n.value) & subj_aggregated_vars):
                subj_aggregated_vars.update(targets)

    # Check single-subject within-subject run-grouped guard in source/comments
    is_single_subj_run_split = bool(
        _PY_SINGLE_SUBJ_RUN_GUARD_RE.search(doc.source)
        and re.search(r"\b(?:run_?id|runs|session_?id|sessions|GroupKFold|LeaveOneGroupOut|TimeSeriesSplit)\b", doc.source, re.I)
    )

    alerts: list[Alert] = []
    seen_lines: set[int] = set()
    parent_map = _build_parent_map(tree)

    for n in live_nodes:
        if not isinstance(n, ast.Call):
            continue
        lineno = getattr(n, "lineno", 1)
        if lineno in seen_lines:
            continue
        cname = _get_call_name(n)

        # Case 1: train_test_split(...)
        if cname == "train_test_split":
            # Check stratify=subject_id (ALWAYS P0 CRITICAL even without other multi-obs markers!)
            strat_kw = next((kw for kw in n.keywords if kw.arg == "stratify"), None)
            strat_on_subj = False
            if strat_kw is not None:
                st_toks = _collect_names_attrs_strings(strat_kw.value)
                if any(_PY_SUBJECT_KEY_RE.search(t) for t in st_toks):
                    strat_on_subj = True

            if not (has_npe_context or strat_on_subj):
                continue

            # Guard: splitting unique subject/participant/run IDs first!
            if n.args and _expr_is_unique_group_collection(n.args[0], unique_group_vars):
                continue
            # Guard: splitting pre-aggregated 1-row-per-subject DataFrame!
            if not strat_on_subj and n.args and (_collect_names(n.args[0]) & subj_aggregated_vars):
                continue
            # Guard: LHS targets explicitly name subject-level splits (`subj_train, subj_test = ...`) or feed `.isin(...)`
            par = parent_map.get(n)
            if isinstance(par, ast.Assign):
                lhs_names = set(_extract_assign_targets(par.targets))
                if not strat_on_subj and any(_PY_SUBJ_SPLIT_LHS_RE.search(nm) for nm in lhs_names):
                    continue
                if (lhs_names & isin_checked_vars) and len(n.args) == 1:
                    continue
            if is_single_subj_run_split and not strat_on_subj:
                # Only exempt if splitting run IDs, not raw epochs
                arg0_toks = _collect_names_attrs_strings(n.args[0]) if n.args else set()
                if any(re.search(r"run|session", t, re.I) for t in arg0_toks):
                    continue

            seen_lines.add(lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if (strat_on_subj or has_subject_marker) else "HIGH",
                    priority="P0" if (strat_on_subj or has_subject_marker) else "P1",
                    title=(
                        "Subject-stratified random split guarantees cross-split subject leakage"
                        if strat_on_subj
                        else "Ungrouped random train_test_split on neuro/behavioral window or multi-subject data"
                    ),
                    message=(
                        f"`train_test_split` at {doc.format_location(lineno)} splits observations without subject/run/session "
                        "group isolation"
                        + (" and stratifies directly on subject/participant IDs." if strat_on_subj else ".")
                    ),
                    file=doc.path,
                    location=doc.format_location(lineno),
                    evidence={
                        "language": "python",
                        "leakage_type": "ungrouped_random_split",
                        "splitter": "train_test_split",
                        "stratify_on_subject": strat_on_subj,
                        "has_neuro_lib": has_neuro_lib,
                    },
                )
            )

        # Case 2: KFold / StratifiedKFold / ShuffleSplit / StratifiedShuffleSplit .split(...)
        elif cname == "split" and isinstance(n.func, ast.Attribute) and has_npe_context:
            base = n.func.value
            splitter_name: str | None = None
            if isinstance(base, ast.Name) and base.id in ungrouped_splitter_vars:
                splitter_name = ungrouped_splitter_vars[base.id]
            elif isinstance(base, ast.Call) and _get_call_name(base) in _PY_UNGROUPED_SPLITTERS:
                splitter_name = _get_call_name(base)
            if splitter_name is None:
                continue
            # Guard: splitting unique subjects/runs or np.arange(n_subjects)
            if n.args and _expr_is_unique_group_collection(n.args[0], unique_group_vars):
                continue
            # Guard: splitting pre-aggregated 1-row-per-subject DataFrame!
            if n.args and (_collect_names(n.args[0]) & subj_aggregated_vars):
                continue
            if has_any_subj_groupby_agg and not has_neuro_lib and not has_strong_neuro:
                continue
            # Guard: enclosing `for subj_train, subj_test in kf.split(...)` or `subj_tr, subj_te = next(...)`
            cur_p = parent_map.get(n)
            subj_split_target = False
            for _ in range(3):
                if cur_p is None:
                    break
                if isinstance(cur_p, ast.For):
                    if any(_PY_SUBJ_SPLIT_LHS_RE.search(nm) for nm in _collect_names(cur_p.target)):
                        subj_split_target = True
                    break
                if isinstance(cur_p, ast.Assign):
                    if any(_PY_SUBJ_SPLIT_LHS_RE.search(nm) for nm in _extract_assign_targets(cur_p.targets)):
                        subj_split_target = True
                    break
                cur_p = parent_map.get(cur_p)
            if subj_split_target:
                continue
            seen_lines.add(lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if has_subject_marker else "HIGH",
                    priority="P0" if has_subject_marker else "P1",
                    title=f"Ungrouped `{splitter_name}` CV split on neuro/EEG/fMRI/behavioral observations",
                    message=(
                        f"`{splitter_name}.split()` at {doc.format_location(lineno)} partitions epochs/windows/TRs/trials "
                        "without subject or run grouping (use GroupKFold, StratifiedGroupKFold, or LeaveOneGroupOut)."
                    ),
                    file=doc.path,
                    location=doc.format_location(lineno),
                    evidence={
                        "language": "python",
                        "leakage_type": "ungrouped_cv_split",
                        "splitter": splitter_name,
                    },
                )
            )

        # Case 3: cross_val_score / cross_validate / GridSearchCV with int/default/ungrouped cv & no groups=
        elif cname in _PY_CV_WRAPPERS and has_npe_context:
            if len(n.args) >= 2 and (_collect_names(n.args[1]) & subj_aggregated_vars):
                continue
            if has_any_subj_groupby_agg and not has_neuro_lib and not has_strong_neuro:
                continue
            cv_kw = next((kw for kw in n.keywords if kw.arg == "cv"), None)
            groups_kw = next((kw for kw in n.keywords if kw.arg == "groups"), None)
            cv_is_grouped = False
            cv_is_ungrouped = False
            splitter_desc = "default_kfold"

            if cv_kw is None:
                cv_is_ungrouped = True
            else:
                cv_val = cv_kw.value
                if isinstance(cv_val, ast.Constant) and isinstance(cv_val.value, int):
                    cv_is_ungrouped = True
                    splitter_desc = f"cv={cv_val.value}"
                elif isinstance(cv_val, ast.Name):
                    if cv_val.id in grouped_splitter_vars:
                        cv_is_grouped = True
                    elif cv_val.id in ungrouped_splitter_vars:
                        cv_is_ungrouped = True
                        splitter_desc = ungrouped_splitter_vars[cv_val.id]
                elif isinstance(cv_val, ast.Call):
                    cn_cv = _get_call_name(cv_val)
                    if cn_cv in _PY_GROUPED_SPLITTERS:
                        cv_is_grouped = True
                    elif cn_cv in _PY_UNGROUPED_SPLITTERS:
                        cv_is_ungrouped = True
                        splitter_desc = cn_cv

            if cv_is_grouped:
                continue
            if cv_is_ungrouped and (groups_kw is None or splitter_desc in _PY_UNGROUPED_SPLITTERS):
                # Note: even if groups= is passed, sklearn ignores groups= on plain KFold/StratifiedKFold/int!
                seen_lines.add(lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-001",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL" if has_subject_marker else "HIGH",
                        priority="P0" if has_subject_marker else "P1",
                        title=f"Ungrouped cross-validation (`{cname}`, {splitter_desc}) on neuro/behavioral data",
                        message=(
                            f"`{cname}` at {doc.format_location(lineno)} uses ungrouped CV ({splitter_desc}) on "
                            "multi-observation neuro/behavioral data without a subject-aware grouped splitter."
                        ),
                        file=doc.path,
                        location=doc.format_location(lineno),
                        evidence={
                            "language": "python",
                            "leakage_type": "ungrouped_cv_wrapper",
                            "wrapper": cname,
                            "splitter": splitter_desc,
                        },
                    )
                )

        # Case 4: PyTorch torch.utils.data.random_split on EEG/fMRI/window dataset
        elif cname == "random_split" and has_npe_context:
            if n.args and _expr_is_unique_group_collection(n.args[0], unique_group_vars):
                continue
            seen_lines.add(lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if has_subject_marker else "HIGH",
                    priority="P0" if has_subject_marker else "P1",
                    title="PyTorch `random_split` leaks windows/epochs from the same subject across splits",
                    message=(
                        f"`random_split` at {doc.format_location(lineno)} randomly partitions a neuro/EEG/fMRI "
                        "dataset at the window/trial level rather than holding out entire subjects."
                    ),
                    file=doc.path,
                    location=doc.format_location(lineno),
                    evidence={
                        "language": "python",
                        "leakage_type": "torch_random_split",
                        "splitter": "random_split",
                    },
                )
            )

    return alerts


# --- NPE-001 R ---

_R_NPE_MULTI_OBS_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9])(?:eegUtils|erpR|neurobase|oro\.nifti|fslr|ANTsR|"
    r"eeg|meg|fmri|bold_?(?:signal|fmri|df|trs)|erp|eeg_?epochs|epoch_?id|window_?id|fmri_?tr|"
    r"session_?id|run_?id|trial_?id|recording_?id|bids_?id|electrodes?|montage|bandpower|connectome|parcellation)(?:$|[^a-zA-Z0-9])",
    re.IGNORECASE,
)
# Explicit multi-observation / repeated-measurement evidence for R CV wrappers (xgb.cv / cv.glmnet / trainControl)
# Prevents false alarms on 1-row-per-subject cross-sectional biomarker or questionnaire tables.
_R_MULTI_OBS_CV_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9])(?:eegUtils|erpR|eeg_?epochs?|epochs?_?df|epoch_?id|epochs|"
    r"trial_?id|trials?_?df|trials|window_?id|windows?_?df|windows|"
    r"fmri_?tr|tr_?idx|bold_?trs|fmri_?trs|session_?id|run_?id|recording_?id|"
    r"timepoints?|visits?|waves?|longitudinal|repeated_?measures|within_?subject|"
    r"erp|erp_?df|erp_?trials|bci|motor_?imagery|sleep_?stage|"
    r"X_?eeg|eeg_?df|eeg_?data|eeg_?mat|X_?fmri|fmri_?df|fmri_?data|fmri_?mat|"
    r"X_?bold|bold_?df|bold_?signal|bold_?fmri|meg_?data|meg_?df|roi_?ts)(?:$|[^a-zA-Z0-9])",
    re.IGNORECASE,
)
_R_STRUCTURAL_MRI_ONLY_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9])(?:smri|structural_?mri|t1w|t1_?weighted|vbm|cortical_?thickness|"
    r"brain_?age|freesurfer|aseg|aparc)(?:$|[^a-zA-Z0-9])",
    re.IGNORECASE,
)
_R_CROSS_SECTIONAL_HINT_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9])(?:cross_?sectional|one_?row_?per_?subject|1_?row_?per_?subject|"
    r"per_?subject_?summary|subject_?level|subj_?summary|subj_?agg|subj_?mean)(?:$|[^a-zA-Z0-9])",
    re.IGNORECASE,
)
_R_SUBJ_AGG_EXPR_RE = re.compile(
    r"(?:group_by\s*\([^)]*(?:subject|sub_?id|participant|bids_?id)[^)]*\).*?(?:summari[sz]e|slice\s*\(\s*1\s*\))|"
    r"aggregate\s*\([^)]*~\s*(?:subject|sub_?id|participant)|"
    r"distinct\s*\([^)]*(?:subject|sub_?id|participant))",
    re.IGNORECASE,
)
_R_NPE_SUBJ_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9])(?:subject_?id|sub_?id|subj_?id|participant_?id|bids_?id|recording_?id)(?:$|[^a-zA-Z0-9])",
    re.IGNORECASE,
)
_R_SUPERVISED_HINT_RE = re.compile(
    r"\b(?:train|trainControl|glmnet|cv\.glmnet|randomForest|ranger|xgboost|xgb\.train|xgb\.cv|lightgbm|"
    r"svm|e1071|nnet|keras|fit|predict|workflow|parsnip|tidymodels|caret|rsample|caTools|sample\.split|"
    r"glm|lda|qda|naiveBayes|train_?df|test_?df|X_?train|X_?test|tr_?idx|train_?idx|test_?idx)\b",
    re.IGNORECASE,
)
_R_GROUPED_SPLIT_RE = re.compile(
    r"\b(?:groupKFold|group_initial_split|group_vfold_cv|group_mc_cv|createGroupFolds|"
    r"leave_one_subject|loso)\b",
    re.IGNORECASE,
)
_R_RANDOM_SPLIT_RE = re.compile(
    r"\b(createDataPartition|createFolds|createMultiFolds|initial_split|vfold_cv|mc_cv|sample\.split)\s*\(",
    re.IGNORECASE,
)
_R_ROW_SAMPLE_SPLIT_RE = re.compile(
    r"\b(?:train_?idx|tr_?idx|test_?idx|te_?idx|idx|split_?idx|train_?rows)\s*(?:<-|=)\s*"
    r"sample(?:\.int)?\s*\(\s*(?:1\s*:\s*)?(?:nrow|seq_len\s*\(\s*nrow|NROW)\s*\(",
    re.IGNORECASE,
)
_R_XGB_CV_RE = re.compile(r"\b(?:xgboost::)?xgb\.cv\s*\(", re.IGNORECASE)
_R_CV_GLMNET_RE = re.compile(r"\b(?:glmnet::)?cv\.glmnet\s*\(", re.IGNORECASE)
_R_TRAIN_CONTROL_CV_RE = re.compile(
    r"\b(?:caret::)?trainControl\s*\([^)]*\bmethod\s*=\s*['\"](cv|repeatedcv)['\"]",
    re.IGNORECASE,
)
_R_UNIQUE_SUBJ_HOLD_RE = re.compile(
    r"unique\s*\([^)]*(?:subject|sub_?id|participant|session|run|recording)[^)]*\)",
    re.IGNORECASE,
)


def check_npe001_r(doc: CodeDocument) -> list[Alert]:
    """NPE-001 R: ungrouped random splits & CV wrappers on multi-window/epoch/subject neuro/psych data."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)

    if not _R_NPE_MULTI_OBS_RE.search(full_live):
        return []
    if not _R_SUPERVISED_HINT_RE.search(full_live):
        return []

    # Cross-sectional 1-scan-per-subject structural MRI guard (when no functional/EEG/epoch/trial markers)
    if _R_STRUCTURAL_MRI_ONLY_RE.search(full_live) and not _R_MULTI_OBS_CV_RE.search(full_live):
        return []

    # Track unique subject/run variables, subject-aggregated frames, and trainControl objects assigned $index or used strictly on aggregated frames
    unique_vars: set[str] = set()
    subj_agg_vars: set[str] = set()
    ctrl_vars_with_index: set[str] = set()
    ctrl_vars_on_subj_agg: set[str] = set()
    for st in stmts:
        m_u = re.match(r"^\s*([A-Za-z][A-Za-z0-9_.]*)\s*(?:<-|=)\s*(.+)$", st.text)
        if m_u:
            lhs_v, rhs_v = m_u.group(1), m_u.group(2)
            if _R_UNIQUE_SUBJ_HOLD_RE.search(rhs_v):
                unique_vars.add(lhs_v)
            if _R_SUBJ_AGG_EXPR_RE.search(rhs_v):
                subj_agg_vars.add(lhs_v)
            elif subj_agg_vars and any(re.search(rf"\b{re.escape(av)}\b", rhs_v) for av in subj_agg_vars):
                subj_agg_vars.add(lhs_v)
        m_idx_set = re.match(r"^\s*([A-Za-z][A-Za-z0-9_.]*)\$(?:index|indexOut)\s*(?:<-|=)", st.text)
        if m_idx_set:
            ctrl_vars_with_index.add(m_idx_set.group(1))
    if subj_agg_vars:
        ctrl_uses: dict[str, list[bool]] = {}
        for st in stmts:
            if re.search(r"\b(?:caret::)?train\s*\(", st.text):
                m_trc = re.search(r"\btrControl\s*=\s*([A-Za-z][A-Za-z0-9_.]*)", st.text)
                if m_trc:
                    cv_name = m_trc.group(1)
                    uses_agg = any(re.search(rf"\b{re.escape(av)}\b", st.text) for av in subj_agg_vars)
                    ctrl_uses.setdefault(cv_name, []).append(uses_agg)
        for cv_name, flags in ctrl_uses.items():
            if flags and all(flags):
                ctrl_vars_on_subj_agg.add(cv_name)

    has_multi_obs_cv_ctx = bool(_R_MULTI_OBS_CV_RE.search(full_live))
    is_explicit_cross_sectional = bool(_R_CROSS_SECTIONAL_HINT_RE.search(full_live)) and not bool(
        re.search(r"\b(?:epoch_?id|eeg_?epochs|trial_?id|window_?id|fmri_?tr|session_?id|run_?id|longitudinal)\b", full_live, re.I)
    )

    alerts: list[Alert] = []
    seen_lines: set[int] = set()
    has_subj = bool(_R_NPE_SUBJ_RE.search(full_live))

    for st in stmts:
        if st.lineno in seen_lines:
            continue
        if _R_GROUPED_SPLIT_RE.search(st.text):
            continue
        # Guard: splitting unique subjects/participants/runs or subject-aggregated 1-row/subject data
        if _R_UNIQUE_SUBJ_HOLD_RE.search(st.text):
            continue
        if unique_vars and any(re.search(rf"\b{re.escape(uv)}\b", st.text) for uv in unique_vars):
            continue
        if subj_agg_vars and any(re.search(rf"\b{re.escape(av)}\b", st.text) for av in subj_agg_vars):
            continue

        splitter: str | None = None
        leak_type = "ungrouped_random_split_r"
        m_r = _R_RANDOM_SPLIT_RE.search(st.text)
        if m_r:
            splitter = m_r.group(1)
        elif _R_ROW_SAMPLE_SPLIT_RE.search(st.text):
            splitter = "sample(nrow(...))"
        elif has_multi_obs_cv_ctx and not is_explicit_cross_sectional:
            # 1. xgboost::xgb.cv(..., nfold=...) without grouped folds=
            if _R_XGB_CV_RE.search(st.text) and re.search(r"\bnfolds?\s*=", st.text, re.I):
                if not re.search(r"\bfolds\s*=", st.text, re.I):
                    splitter = "xgb.cv(nfold=...)"
                    leak_type = "ungrouped_cv_r"
            # 2. glmnet::cv.glmnet(...) without subject-grouped foldid=
            elif _R_CV_GLMNET_RE.search(st.text):
                if not re.search(r"\bfoldid\s*=", st.text, re.I):
                    splitter = "cv.glmnet"
                    leak_type = "ungrouped_cv_r"
            # 3. caret::trainControl(method='cv'|'repeatedcv') without grouped index=/indexOut=
            else:
                m_tc = _R_TRAIN_CONTROL_CV_RE.search(st.text)
                if m_tc and not re.search(r"\b(?:index|indexOut)\s*=", st.text, re.I):
                    m_lhs = re.match(r"^\s*([A-Za-z][A-Za-z0-9_.]*)\s*(?:<-|=)", st.text)
                    lhs_ctrl = m_lhs.group(1) if m_lhs else ""
                    if not (lhs_ctrl and (lhs_ctrl in ctrl_vars_with_index or lhs_ctrl in ctrl_vars_on_subj_agg)):
                        splitter = f"trainControl(method='{m_tc.group(1)}')"
                        leak_type = "ungrouped_cv_r"

        if splitter is not None:
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if has_subj else "HIGH",
                    priority="P0" if has_subj else "P1",
                    title=f"Ungrouped R {'CV' if leak_type == 'ungrouped_cv_r' else 'random split'} (`{splitter}`) on neuro/behavioral repeated observations",
                    message=(
                        f"R {'CV call' if leak_type == 'ungrouped_cv_r' else 'splitter'} `{splitter}` at {doc.format_location(st.lineno)} partitions trials/epochs/windows "
                        "without subject/participant group isolation (use groupKFold, group_initial_split, or subject-grouped folds/foldid/index)."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={
                        "language": "r",
                        "leakage_type": leak_type,
                        "splitter": splitter,
                    },
                )
            )
    return alerts


# --- NPE-001 MATLAB ---

_MATLAB_NEURO_CTX_RE = re.compile(
    r"\b(?:eeglab|fieldtrip|erplab|spm|spm12|spm_vol|spm_read_vols|spm_jobman|pop_loadset|pop_eegfiltnew|pop_epoch|eeg_checkset|"
    r"ft_preprocessing|ft_timelockanalysis|ft_freqanalysis|cosmo_\w+|PsychDefaultSetup|psychtoolbox|"
    r"eeg|meg|ieeg|ecog|seeg|fmri|rsfmri|bold_?(?:signal|mat|fmri)|y_?bold|X_?bold|erp|bci|motor_?imagery|"
    r"eeg_?epochs|epoch_?id|window_?id|fmri_?tr|subject_?id|sub_?id|participant_?id|recording_?id|roi_?ts|connectome|fmriprep|freesurfer)\b",
    re.IGNORECASE,
)
_MATLAB_MULTI_OBS_RE = re.compile(
    r"\b(?:eeglab|fieldtrip|erplab|pop_loadset|pop_eegfiltnew|pop_epoch|eeg_checkset|"
    r"ft_preprocessing|ft_timelockanalysis|ft_freqanalysis|cosmo_\w+|"
    r"eeg|meg|ieeg|ecog|seeg|fmri|rsfmri|bold_?(?:signal|mat|fmri)|y_?bold|X_?bold|erp|bci|motor_?imagery|"
    r"eeg_?epochs?|epochs?|epoch_?id|trials?|trial_?id|windows?|window_?id|fmri_?tr|n_?trs?|n_?trials?|n_?epochs?|"
    r"X_?eeg|X_?meg|X_?fmri|X_?erp|X_?trials?|X_?epochs?|X_?windows?|roi_?ts)\b",
    re.IGNORECASE,
)
_MATLAB_STRUCTURAL_ONLY_RE = re.compile(
    r"\b(?:smri|structural_?mri|t1w|t1_?weighted|vbm|cortical_?thickness|brain_?age|freesurfer|aseg|aparc)\b",
    re.IGNORECASE,
)
_MATLAB_CROSS_SECTIONAL_RE = re.compile(
    r"\b(?:cross_?sectional|one_?row_?per_?subject|1_?row_?per_?subject|subj_?mean|subject_?level|subj_?features|subj_?table)\b",
    re.IGNORECASE,
)
_MATLAB_SUPERVISED_RE = re.compile(
    r"\b(?:cvpartition|crossval|crossvalind|fitcecoc|fitcsvm|fitcdiscr|fitcensemble|fitclinear|fitcknn|"
    r"fitctree|fitcnb|fitrsvm|fitrensemble|fitrlinear|trainNetwork|patternnet|svmtrain|classify|"
    r"predict|dividerand|kfoldLoss)\b",
    re.IGNORECASE,
)
_MATLAB_CVPART_RE = re.compile(
    r"\bcvpartition\s*\(\s*((?:[^,()]|\([^)]*\))+)\s*,\s*['\"](HoldOut|KFold|LeaveOut)['\"]",
    re.IGNORECASE,
)
_MATLAB_CROSSVALIND_RE = re.compile(
    r"\bcrossvalind\s*\(\s*['\"](Kfold|HoldOut)['\"]",
    re.IGNORECASE,
)
_MATLAB_RANDPERM_SPLIT_RE = re.compile(
    r"\b(?:idx|perm|order|rand_?idx|train_?idx|test_?idx)\s*=\s*randperm\s*\(\s*(?:size\s*\(|length\s*\(|n_?(?:epochs|trials|windows|samples)|N\b)",
    re.IGNORECASE,
)
_MATLAB_FIT_INLINE_CV_RE = re.compile(
    r"\b(fitcecoc|fitcsvm|fitcdiscr|fitcnb|fitctree|fitcensemble|fitrensemble)\s*\(\s*([^,)]+)",
    re.IGNORECASE,
)
_MATLAB_INLINE_CV_OPT_RE = re.compile(
    r"(['\"]CrossVal['\"]\s*,\s*['\"]on['\"]|['\"]KFold['\"]\s*,\s*(?:\d+|[A-Za-z_]\w*))",
    re.IGNORECASE,
)
_MATLAB_CVPART_OPT_RE = re.compile(r"['\"]CVPartition['\"]", re.IGNORECASE)
_MATLAB_UNIQUE_SUBJ_RE = re.compile(
    r"unique\s*\([^)]*(?:sub|subj|subject|participant|run|session)[^)]*\)|"
    r"\b(?:n_?subjects?|nSubj?|numSubjects|unique_?subs?)\b",
    re.IGNORECASE,
)


def check_npe001_matlab(doc: CodeDocument) -> list[Alert]:
    """NPE-001 MATLAB `.m`: ungrouped cvpartition/crossvalind/randperm/fit*(CrossVal|KFold) on EEG/fMRI epochs/trials."""
    if doc.language != "matlab":
        return []
    stmts = _parse_matlab_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)

    if not _MATLAB_NEURO_CTX_RE.search(full_live):
        return []
    if not _MATLAB_SUPERVISED_RE.search(full_live):
        return []

    has_multi_obs = bool(_MATLAB_MULTI_OBS_RE.search(full_live))
    # Zero-FP guard: cross-sectional 1-scan-per-subject structural MRI without EEG/MEG/fMRI/epoch/trial markers
    if _MATLAB_STRUCTURAL_ONLY_RE.search(full_live) and not has_multi_obs:
        return []
    is_explicit_cross_sectional = bool(_MATLAB_CROSS_SECTIONAL_RE.search(full_live)) and not bool(
        re.search(r"\b(?:eeg_?epochs?|epochs?|epoch_?id|trials?|trial_?id|windows?|window_?id|fmri_?tr|pop_epoch)\b", full_live, re.I)
    )

    # Track subject-level variables & explicit LOSO / ismember subject holdout
    unique_subj_vars: set[str] = set()
    has_ismember_subj = bool(
        re.search(r"\bismember\s*\([^)]*(?:sub|subj|subject|participant|run)", full_live, re.I)
    )
    for st in stmts:
        m_u = re.match(r"^\s*([A-Za-z]\w*)\s*=\s*(.+)$", st.text)
        if m_u and (_MATLAB_UNIQUE_SUBJ_RE.search(m_u.group(2)) or _MATLAB_CROSS_SECTIONAL_RE.search(m_u.group(2))):
            unique_subj_vars.add(m_u.group(1))

    has_subj = bool(re.search(r"\b(?:subject_?id|sub_?id|subjects?|participants?)\b", full_live, re.I))
    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    for st in stmts:
        if st.lineno in seen_lines:
            continue
        if st.in_subject_loop and not re.search(r"\bcvpartition\b", st.text, re.I):
            continue

        m_cvp = _MATLAB_CVPART_RE.search(st.text)
        if m_cvp:
            arg1 = m_cvp.group(1).strip()
            mode = m_cvp.group(2)
            # Zero-FP guard: splitting unique subjects or nSubjects or 1-row/subject cross-sectional data!
            if is_explicit_cross_sectional:
                continue
            if _MATLAB_UNIQUE_SUBJ_RE.search(arg1) or _MATLAB_CROSS_SECTIONAL_RE.search(arg1) or any(
                re.search(rf"\b{re.escape(uv)}\b", arg1) for uv in unique_subj_vars
            ):
                continue
            if has_ismember_subj and re.search(r"length\s*\(|numel\s*\(", arg1, re.I):
                if re.search(r"sub|part|run", arg1, re.I):
                    continue
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if has_subj else "HIGH",
                    priority="P0" if has_subj else "P1",
                    title=f"Ungrouped MATLAB `cvpartition(..., '{mode}')` on neuro/EEG/fMRI trials",
                    message=(
                        f"`cvpartition(..., '{mode}')` at {doc.format_location(st.lineno)} splits EEG/fMRI epochs "
                        "or trials randomly without subject/session group isolation."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={
                        "language": "matlab",
                        "leakage_type": "matlab_ungrouped_cvpartition",
                        "splitter": f"cvpartition({mode})",
                    },
                )
            )
            continue

        m_cvi = _MATLAB_CROSSVALIND_RE.search(st.text)
        if m_cvi:
            if _MATLAB_UNIQUE_SUBJ_RE.search(st.text) or is_explicit_cross_sectional:
                continue
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if has_subj else "HIGH",
                    priority="P0" if has_subj else "P1",
                    title=f"Ungrouped MATLAB `crossvalind('{m_cvi.group(1)}')` on neuro/EEG/fMRI trials",
                    message=(
                        f"`crossvalind` at {doc.format_location(st.lineno)} randomly partitions observations "
                        "without subject-level grouping."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={
                        "language": "matlab",
                        "leakage_type": "matlab_ungrouped_crossvalind",
                        "splitter": f"crossvalind({m_cvi.group(1)})",
                    },
                )
            )
            continue

        if _MATLAB_RANDPERM_SPLIT_RE.search(st.text):
            if _MATLAB_UNIQUE_SUBJ_RE.search(st.text) or has_ismember_subj or is_explicit_cross_sectional:
                continue
            if re.search(r"\b(?:train|test|X_?train|X_?test|tr_?idx|te_?idx)\b", full_live, re.I):
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-001",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL" if has_subj else "HIGH",
                        priority="P0" if has_subj else "P1",
                        title="Ungrouped MATLAB `randperm` trial/window split on neuro/EEG/fMRI data",
                        message=(
                            f"`randperm` at {doc.format_location(st.lineno)} randomly splits trials/windows "
                            "without holding out complete subjects."
                        ),
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={
                            "language": "matlab",
                            "leakage_type": "matlab_ungrouped_randperm",
                            "splitter": "randperm",
                        },
                    )
                )
                continue

        # Inline classifier CV: fitcecoc/fitcsvm/fitcdiscr/fitcnb/fitctree/fitcensemble/fitrensemble
        # with 'CrossVal','on' or 'KFold',k (WITHOUT a subject-grouped 'CVPartition')!
        m_fit = _MATLAB_FIT_INLINE_CV_RE.search(st.text)
        if m_fit and has_multi_obs and not is_explicit_cross_sectional:
            m_cvopt = _MATLAB_INLINE_CV_OPT_RE.search(st.text)
            if m_cvopt and not _MATLAB_CVPART_OPT_RE.search(st.text):
                fit_fn = m_fit.group(1)
                x_arg = m_fit.group(2).strip()
                # Strict 0-FP guard: 1-row-per-subject aggregated / unique-subject matrix
                if _MATLAB_UNIQUE_SUBJ_RE.search(x_arg) or _MATLAB_CROSS_SECTIONAL_RE.search(x_arg) or any(
                    re.search(rf"\b{re.escape(uv)}\b", x_arg) for uv in unique_subj_vars
                ):
                    continue
                seen_lines.add(st.lineno)
                cv_opt_str = re.sub(r"\s+", " ", m_cvopt.group(1)).strip()
                alerts.append(
                    Alert(
                        rule_id="NPE-001",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL" if has_subj else "HIGH",
                        priority="P0" if has_subj else "P1",
                        title=f"Ungrouped MATLAB `{fit_fn}(..., {cv_opt_str})` on neuro/EEG/fMRI epochs or trials",
                        message=(
                            f"`{fit_fn}` at {doc.format_location(st.lineno)} runs ungrouped inline CV ({cv_opt_str}) "
                            "without a subject-grouped `'CVPartition'` on multi-trial/epoch EEG/MEG/fMRI data."
                        ),
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={
                            "language": "matlab",
                            "leakage_type": "matlab_ungrouped_fit_cv",
                            "splitter": f"{fit_fn}({cv_opt_str})",
                        },
                    )
                )

    return alerts


def check_npe001_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "python":
        return check_npe001_python(doc)
    if doc.language == "r":
        return check_npe001_r(doc)
    if doc.language == "matlab":
        return check_npe001_matlab(doc)
    return []
