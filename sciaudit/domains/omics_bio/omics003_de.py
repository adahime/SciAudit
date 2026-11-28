"""Modular domain submodule `omics_bio.omics003_de` (SciAudit v1.0)."""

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
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    _collect_names,
    _direct_calls_in_stmt,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _is_inside_pipeline,
    _parse_r_statements,
    _walk_live_nodes,
    ast,
    re,
)
from .omics001_splits import (
    _R_SUPERVISED_ML_HINT_RE,
)
from .omics002_batch import (
    _PY_ALL_SPLIT_FUNCS,
    _R_TEST_ARG_RE,
    _R_TRAIN_ARG_RE,
    _SPLITTER_VAR_RE,
    _TEST_VAR_RE,
    _TRAIN_VAR_RE,
    _is_cv_for_loop,
    _python_has_supervised_split_or_test,
)


# =============================================================================
# 6. OMICS-003: CV-External Differential Expression / Supervised FS (P0 CRITICAL)
# =============================================================================

_PY_DEG_OR_FS_CALLS: frozenset[str] = frozenset(
    {
        "DeseqDataSet",
        "DeseqStats",
        "rank_genes_groups",
        "ttest_ind",
        "ttest_rel",
        "mannwhitneyu",
        "ranksums",
        "wilcoxon",
        "kruskal",
        "f_oneway",
        "f_classif",
        "f_regression",
        "mutual_info_classif",
        "mutual_info_regression",
        "chi2",
        "fisher_exact",
        "SelectKBest",
        "SelectPercentile",
        "SelectFpr",
        "SelectFdr",
        "SelectFwe",
        "GenericUnivariateSelect",
        "RFE",
        "RFECV",
        "SelectFromModel",
        "LassoCV",
        "ElasticNetCV",
        "BorutaPy",
        "SequentialFeatureSelector",
        "mrmr_classif",
        "mrmr_regression",
    }
)
_PY_SELECTOR_CLASSES: frozenset[str] = frozenset(
    {
        "SelectKBest",
        "SelectPercentile",
        "SelectFpr",
        "SelectFdr",
        "SelectFwe",
        "GenericUnivariateSelect",
        "RFE",
        "RFECV",
        "SelectFromModel",
        "LassoCV",
        "ElasticNetCV",
        "BorutaPy",
        "SequentialFeatureSelector",
    }
)


def check_omics003_python(doc: CodeDocument) -> list[Alert]:
    """OMICS-003 Python AST (P0 CRITICAL): CV-external DEG / supervised feature selection before split/CV."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    # v0.3.1 Guard: Pure exploratory DEG / marker / volcano scripts with NO downstream split/CV -> 0 FP!
    if not _python_has_supervised_split_or_test(tree, live_nodes):
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    splitter_vars: set[str] = set()
    for node in live_nodes:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _get_call_name(node.value) in _PY_ALL_SPLIT_FUNCS:
                splitter_vars.update(_extract_assign_targets(list(node.targets)))

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    def _emit(op_name: str, deg_line: int, split_func: str, split_line: int) -> None:
        if split_line in seen_lines:
            return
        seen_lines.add(split_line)
        alerts.append(
            Alert(
                rule_id="OMICS-003",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title="CV-external differential expression / supervised feature selection leakage",
                message=(
                    f"Supervised DEG / feature selector `{op_name}` at {doc.format_location(deg_line)} was run on "
                    f"full labeled data BEFORE `{split_func}()` at {doc.format_location(split_line)}, leaking test "
                    "outcome labels into feature selection (Ambroise-McLachlan selection bias)."
                ),
                file=doc.path,
                location=doc.format_location(split_line),
                evidence={
                    "leakage_type": "cv_external_supervised_feature_selection",
                    "selector": op_name,
                    "selector_line": deg_line,
                    "split_func": split_func,
                    "split_line": split_line,
                },
            )
        )

    def _analyze_block(
        stmts: list[ast.stmt],
        *,
        selector_objs: dict[str, str],
        pending_deg_ops: list[tuple[str, int]],
        train_vars: set[str],
        test_vars: set[str],
        split_seen: bool,
        in_cv_loop: bool,
    ) -> bool:
        def _is_train(expr: ast.AST) -> bool:
            return any(n in train_vars or _TRAIN_VAR_RE.search(n) for n in _collect_names(expr))

        def _is_test(expr: ast.AST) -> bool:
            return any(n in test_vars or _TEST_VAR_RE.search(n) for n in _collect_names(expr))

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    split_seen = _analyze_block(
                        stmt.orelse,
                        selector_objs=selector_objs,
                        pending_deg_ops=pending_deg_ops,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        split_seen=split_seen,
                        in_cv_loop=in_cv_loop,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    split_seen = _analyze_block(
                        stmt.body,
                        selector_objs=selector_objs,
                        pending_deg_ops=pending_deg_ops,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        split_seen=split_seen,
                        in_cv_loop=in_cv_loop,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_tr = set(train_vars)
                fn_te = set(test_vars)
                for a in stmt.args.args:
                    if _TRAIN_VAR_RE.search(a.arg):
                        fn_tr.add(a.arg)
                    elif _TEST_VAR_RE.search(a.arg):
                        fn_te.add(a.arg)
                _analyze_block(
                    stmt.body,
                    selector_objs=dict(selector_objs),
                    pending_deg_ops=[],
                    train_vars=fn_tr,
                    test_vars=fn_te,
                    split_seen=False,
                    in_cv_loop=False,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    selector_objs=dict(selector_objs),
                    pending_deg_ops=[],
                    train_vars=set(train_vars),
                    test_vars=set(test_vars),
                    split_seen=False,
                    in_cv_loop=False,
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            # Track selector instantiation & explicit train/test subset assignments
            if isinstance(stmt, ast.Assign):
                targets = _extract_assign_targets(list(stmt.targets))
                if isinstance(stmt.value, ast.Call):
                    vc = _get_call_name(stmt.value)
                    if vc in _PY_SELECTOR_CLASSES and not _is_inside_pipeline(parent_map, stmt.value):
                        for t in targets:
                            selector_objs[t] = vc
                if any(_TRAIN_VAR_RE.search(t) for t in targets) or any(_TEST_VAR_RE.search(t) for t in targets):
                    is_slice = isinstance(stmt.value, (ast.Subscript, ast.Call, ast.Attribute)) and not (
                        isinstance(stmt.value, ast.Call) and _get_call_name(stmt.value) in ("read_h5ad", "read_csv", "read_table")
                    )
                    if is_slice and pending_deg_ops and not in_cv_loop and not split_seen:
                        op_name, op_line = pending_deg_ops[0]
                        _emit(op_name, op_line, f"subset->{targets[0]}", lineno)
                        pending_deg_ops.clear()
                    for t in targets:
                        if _TRAIN_VAR_RE.search(t):
                            train_vars.add(t)
                        elif _TEST_VAR_RE.search(t):
                            test_vars.add(t)
                    if any(_TEST_VAR_RE.search(t) for t in targets):
                        split_seen = True

            # Scan all calls directly inside this statement
            for call in _direct_calls_in_stmt(stmt):
                cname = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)

                if _is_inside_pipeline(parent_map, call):
                    continue

                # 1. Check split / CV boundary FIRST so `LassoCV()` followed by `cross_val_score` triggers properly
                is_cv_split = False
                if cname == "split" and isinstance(call.func, ast.Attribute):
                    recv_root = _get_full_attr_name(call.func.value).split(".", 1)[0]
                    if (
                        recv_root in splitter_vars
                        or _SPLITTER_VAR_RE.search(recv_root)
                        or (isinstance(call.func.value, ast.Call) and _get_call_name(call.func.value) in _PY_ALL_SPLIT_FUNCS)
                    ):
                        is_cv_split = True

                if cname in _PY_ALL_SPLIT_FUNCS or is_cv_split:
                    if not in_cv_loop and pending_deg_ops:
                        op_name, op_line = pending_deg_ops[0]
                        _emit(op_name, op_line, cname, cline)
                        pending_deg_ops.clear()
                    split_seen = True
                    continue

                # 2. Record pre-split / CV-external DEG or supervised feature selection
                if not split_seen and not in_cv_loop:
                    # Direct DEG / univariate screening call (`rank_genes_groups`, `DeseqDataSet`, `ttest_ind`, `mannwhitneyu`, `f_classif`, `mutual_info_classif`)
                    if cname in _PY_DEG_OR_FS_CALLS and cname not in _PY_SELECTOR_CLASSES:
                        arg_is_train = any(_is_train(a) for a in call.args) or any(_is_train(kw.value) for kw in call.keywords)
                        arg_is_test = any(_is_test(a) for a in call.args)
                        if not arg_is_train and not arg_is_test:
                            pending_deg_ops.append((_get_full_attr_name(call.func) or cname, cline))
                    # Fitted selector class (`SelectKBest(...).fit_transform(X, y)`, `rfe.fit(X, y)`, `lasso.fit(X, y)`, `boruta.fit(X, y)`)
                    elif cname in ("fit", "fit_transform") and isinstance(call.func, ast.Attribute):
                        recv = call.func.value
                        sel_cls = ""
                        if isinstance(recv, ast.Call) and _get_call_name(recv) in _PY_SELECTOR_CLASSES:
                            sel_cls = _get_call_name(recv)
                        elif isinstance(recv, ast.Name) and recv.id in selector_objs:
                            sel_cls = selector_objs[recv.id]
                        if sel_cls:
                            arg0 = call.args[0] if call.args else None
                            if arg0 is not None and not _is_train(arg0) and not _is_test(arg0):
                                pending_deg_ops.append((f"{sel_cls}.{cname}", cline))

            # Recurse into compound statements (crucially preserving `in_cv_loop` vs gene-screening loop!)
            if isinstance(stmt, ast.For):
                loop_is_cv = in_cv_loop or _is_cv_for_loop(stmt, splitter_vars)
                if loop_is_cv:
                    # Entering a CV loop IS itself a split boundary if pending_deg_ops exist before it!
                    if pending_deg_ops and not in_cv_loop:
                        op_name, op_line = pending_deg_ops[0]
                        _emit(op_name, op_line, "CV_loop", lineno)
                        pending_deg_ops.clear()
                    split_seen = True
                split_seen = _analyze_block(
                    stmt.body,
                    selector_objs=selector_objs,
                    pending_deg_ops=pending_deg_ops,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    split_seen=split_seen,
                    in_cv_loop=loop_is_cv,
                )
            elif isinstance(stmt, ast.While):
                split_seen = _analyze_block(
                    stmt.body,
                    selector_objs=selector_objs,
                    pending_deg_ops=pending_deg_ops,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    split_seen=split_seen,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.If):
                split_seen = _analyze_block(
                    stmt.body,
                    selector_objs=selector_objs,
                    pending_deg_ops=pending_deg_ops,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    split_seen=split_seen,
                    in_cv_loop=in_cv_loop,
                )
                split_seen = _analyze_block(
                    stmt.orelse,
                    selector_objs=selector_objs,
                    pending_deg_ops=pending_deg_ops,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    split_seen=split_seen,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.With):
                split_seen = _analyze_block(
                    stmt.body,
                    selector_objs=selector_objs,
                    pending_deg_ops=pending_deg_ops,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    split_seen=split_seen,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.Try):
                split_seen = _analyze_block(
                    stmt.body,
                    selector_objs=selector_objs,
                    pending_deg_ops=pending_deg_ops,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    split_seen=split_seen,
                    in_cv_loop=in_cv_loop,
                )
                for h in stmt.handlers:
                    split_seen = _analyze_block(
                        h.body,
                        selector_objs=selector_objs,
                        pending_deg_ops=pending_deg_ops,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        split_seen=split_seen,
                        in_cv_loop=in_cv_loop,
                    )

        return split_seen

    _analyze_block(
        tree.body,
        selector_objs={},
        pending_deg_ops=[],
        train_vars=set(),
        test_vars=set(),
        split_seen=False,
        in_cv_loop=False,
    )
    return alerts


# --- OMICS-003 R Checker ---

_R_DEG_OR_FS_RE = re.compile(
    r"\b(?:DESeq2::)?(DESeq|DESeqDataSetFromMatrix|results)\s*\(|"
    r"\b(?:edgeR::)?(glmQLFTest|glmLRT|exactTest|topTags)\s*\(|"
    r"\b(?:limma::)?(eBayes|topTable|decideTests)\s*\(|"
    r"\b(?:Seurat::)?(FindMarkers|FindAllMarkers)\s*\(|"
    r"\b(?:Boruta::)?(Boruta)\s*\(|"
    r"\b(?:caret::)?(rfe)\s*\(|"
    r"\b(?:WGCNA::)?(blockwiseModules|corPvalueStudent)\s*\(|"
    r"\b(geneTraitSignificance|moduleTraitCor)\b|"
    r"\b(wilcox\.test|t\.test|kruskal\.test)\s*\(",
    re.IGNORECASE,
)
_R_CV_GLMNET_RE = re.compile(r"\b(?:glmnet::)?(cv\.glmnet)\s*\(", re.IGNORECASE)
_R_DOWNSTREAM_ML_SPLIT_RE = re.compile(
    r"\b(?:caret::)?(?:createDataPartition|createFolds|createMultiFolds|groupKFold)\s*\(|"
    r"\b(?:rsample::)?(?:initial_split|group_initial_split|vfold_cv|group_vfold_cv|mc_cv)\s*\(|"
    r"\b(?:caTools::)?sample\.split\s*\(|"
    r"\b(?:caret::)?train\s*\(.*?(?:trControl|method\s*=)|"
    r"\b(?:rsmp)\s*\(\s*['\"](?:cv|repeated_cv|holdout)['\"]|"
    r"\b(?:train_?(?:idx|id|cells?|donors?|samples?)|tr_?idx)\s*(?:<-|=)\s*sample(?:\.int)?\s*\(|"
    r"\b(?:train_?(?:mat|expr|counts|df|data|seu|sce|x)|X_train|seu_train|sce_train)\s*(?:<-|=)",
    re.IGNORECASE,
)


def check_omics003_r(doc: CodeDocument) -> list[Alert]:
    """OMICS-003 R (`.R`/`.Rmd`) (P0 CRITICAL): CV-external DESeq2/edgeR/limma/FindMarkers/LASSO/WGCNA before split/CV."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)

    # v0.3.1 Guard: Pure exploratory R DEG/volcano/WGCNA/enrichment with NO supervised split/CV -> 0 FP!
    has_split_or_cv = (
        bool(_R_DOWNSTREAM_ML_SPLIT_RE.search(full_live))
        or bool(_R_CV_GLMNET_RE.search(full_live))
        or any(s.in_cv_loop for s in stmts)
    )
    if not has_split_or_cv:
        return []
    if not _R_SUPERVISED_ML_HINT_RE.search(full_live):
        return []

    alerts: list[Alert] = []
    seen_lines: set[int] = set()
    pending_deg: list[tuple[str, int]] = []
    pending_lasso: list[tuple[str, int]] = []
    split_seen = False

    for st in stmts:
        # Check if entering a CV loop after full-data DEG/FS
        if st.in_cv_loop and not split_seen:
            if pending_deg:
                op_name, op_line = pending_deg[0]
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-003",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="CV-external R differential expression / feature selection leakage",
                            message=(
                                f"R supervised DEG / feature selector `{op_name}` at {doc.format_location(op_line)} was "
                                f"computed on the full dataset OUTSIDE the CV loop starting at {doc.format_location(st.lineno)}."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "r", "selector": op_name, "selector_line": op_line, "split_line": st.lineno},
                        )
                    )
                pending_deg.clear()
            elif pending_lasso:
                op_name, op_line = pending_lasso[0]
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-003",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="CV-external R LASSO feature selection before cross-validation",
                            message=(
                                f"`{op_name}` at {doc.format_location(op_line)} selected features on the full dataset "
                                f"OUTSIDE the downstream CV loop at {doc.format_location(st.lineno)}."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "r", "selector": op_name, "selector_line": op_line, "split_line": st.lineno},
                        )
                    )
                pending_lasso.clear()
            split_seen = True

        # Check explicit split / CV boundary
        m_split = _R_DOWNSTREAM_ML_SPLIT_RE.search(st.text)
        m_cvg = _R_CV_GLMNET_RE.search(st.text)

        if m_split and not st.in_cv_loop:
            if re.search(r"\b(?:readRDS|read\.csv|read\.delim|read\.table|fread)\s*\(", st.text, re.I):
                split_seen = True
                continue
            if pending_deg:
                op_name, op_line = pending_deg[0]
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-003",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="CV-external R differential expression / feature selection leakage",
                            message=(
                                f"R supervised DEG / feature selector `{op_name}` at {doc.format_location(op_line)} was "
                                f"executed on full labeled data BEFORE supervised split/CV at {doc.format_location(st.lineno)}."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "r", "selector": op_name, "selector_line": op_line, "split_line": st.lineno},
                        )
                    )
                pending_deg.clear()
            elif pending_lasso:
                op_name, op_line = pending_lasso[0]
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-003",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="CV-external R LASSO feature selection before split/CV",
                            message=(
                                f"`{op_name}` at {doc.format_location(op_line)} was fitted on the full dataset to select "
                                f"features BEFORE downstream split/CV at {doc.format_location(st.lineno)}."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "r", "selector": op_name, "selector_line": op_line, "split_line": st.lineno},
                        )
                    )
                pending_lasso.clear()
            split_seen = True
            continue

        if m_cvg and not st.in_cv_loop:
            is_train_arg = bool(_R_TRAIN_ARG_RE.search(st.text))
            if pending_deg and not split_seen:
                # DESeq2/limma/WGCNA ran on full data BEFORE cv.glmnet!
                op_name, op_line = pending_deg[0]
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-003",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="CV-external R differential expression before cv.glmnet cross-validation",
                            message=(
                                f"R DEG / feature selector `{op_name}` at {doc.format_location(op_line)} was run on full "
                                f"labeled data BEFORE `cv.glmnet()` cross-validation at {doc.format_location(st.lineno)}."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "r", "selector": op_name, "selector_line": op_line, "split_line": st.lineno},
                        )
                    )
                pending_deg.clear()
                split_seen = True
            elif not split_seen and not is_train_arg:
                # Record cv.glmnet ONLY as a candidate selector — fires ONLY if a SECOND downstream split/CV follows!
                pending_lasso.append(("cv.glmnet", st.lineno))
            continue

        # Record pre-split DEG / supervised feature selection calls
        if not split_seen and not st.in_cv_loop:
            m_deg = _R_DEG_OR_FS_RE.search(st.text)
            if m_deg:
                op_name = next((g for g in m_deg.groups() if g), "DEG")
                # Ignore `t.test`/`wilcox.test` used strictly for comparing final model AUCs/scores after evaluation
                if op_name.lower() in ("wilcox.test", "t.test", "kruskal.test"):
                    if re.search(r"\b(?:auc|roc|acc|f1|rmse|mae|model_?1|model_?2|score_?a)\b", st.text, re.I):
                        continue
                # Ignore DEG run strictly on training subset (`dds_train`, `counts[, train_idx]`)
                if _R_TRAIN_ARG_RE.search(st.text) or _R_TEST_ARG_RE.search(st.text):
                    continue
                pending_deg.append((op_name, st.lineno))

    return alerts
