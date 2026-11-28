"""Modular domain submodule `materials_chem.mat002_presplit` (SciAudit v1.0)."""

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
    _ast_is_inside_pipeline,
    _collect_names,
    _collect_names_and_attrs,
    _direct_calls_in_stmt,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    ast,
    partial,
    re,
)
from .mat001_splits import (
    _CLEAN_GROUP_SPLITTERS,
    _CV_EVAL_FUNCS,
    _RANDOM_SPLITTERS,
    _TEST_VAL_TOKENS,
    _TRAIN_VAL_TOKENS,
    _VAL_VAL_TOKENS,
    _extract_assign_targets,
)


# =============================================================================
# 3. MAT-002: Pre-Split Descriptor Scaling / Imputation / Feature Selection Leakage
# =============================================================================

_MAT_STATEFUL_PREPROCESSORS: frozenset[str] = frozenset(
    {
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "SimpleImputer",
        "KNNImputer",
        "IterativeImputer",
        "PCA",
        "TruncatedSVD",
        "FastICA",
        "NMF",
        "SelectKBest",
        "SelectPercentile",
        "SelectFromModel",
        "RFE",
        "RFECV",
        "LassoCV",
        "VarianceThreshold",
        "KBinsDiscretizer",
        "OneHotEncoder",
        "OrdinalEncoder",
        "TargetEncoder",
        "SMOTE",
        "ADASYN",
        "BorderlineSMOTE",
        "SVMSMOTE",
        "RandomOverSampler",
        "TargetScaler",
        "Standardizer",
    }
)

_PIPELINE_WRAPPERS: frozenset[str] = frozenset(
    {
        "Pipeline",
        "make_pipeline",
        "ImbPipeline",
        "ColumnTransformer",
        "make_column_transformer",
        "FeatureUnion",
        "make_union",
    }
)

_ALL_SPLIT_BOUNDARIES: frozenset[str] = (
    _RANDOM_SPLITTERS
    | _CLEAN_GROUP_SPLITTERS
    | _CV_EVAL_FUNCS
    | frozenset({"train_valid_test_split", "k_fold_split"})
)

_TRAIN_NAME_TOKEN_RE = re.compile(
    r"(?:^|_)(?:x_?train|y_?train|x_?tr|y_?tr|train_?(?:x|y|df|data|dataset|ds|set|desc|descriptors|"
    r"feat|features|mat|matrix|idx|idxs|ind|index|indices|mask|loader|dl|split|smiles|mols)|"
    r"tr_?(?:x|y|df|idx|idxs|ind|index|indices|mask|data|desc|feat)|dtrain)(?:$|_)",
    re.IGNORECASE,
)

_TEST_NAME_TOKEN_RE = re.compile(
    r"(?:^|_)(?:x_?test|y_?test|x_?te|y_?te|test_?(?:x|y|df|data|dataset|ds|set|desc|descriptors|"
    r"feat|features|mat|matrix|idx|idxs|ind|index|indices|mask|loader|dl|dataloader|split|"
    r"smiles|mols|files?|paths?|mae|rmse|mse|r2|loss|auc|auroc|acc|accuracy|f1|score|prob|probs|"
    r"pred|preds|err|error|metric|metrics|res|result|results)|"
    r"te_?(?:x|y|df|idx|idxs|ind|index|indices|mask|data|desc|feat|mae|rmse|r2|loss)|"
    r"dtest|holdout_?(?:x|y|df|data|dataset|ds|set|loader|idx|desc|feat|mae|rmse|r2|loss)|"
    r"external_?(?:x|y|df|data|dataset|ds|set|loader|idx|desc|feat|mae|rmse|r2|loss))(?:$|_)",
    re.IGNORECASE,
)

_VAL_NAME_TOKEN_RE = re.compile(
    r"(?:^|_)(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|dataset|set|desc|descriptors|"
    r"feat|features|idx|idxs|ind|index|indices|mask|loader|dl|dataloader|split|files?|paths?|"
    r"mae|rmse|mse|r2|loss|auc|auroc|acc|accuracy|f1|score|pred|preds|err|metric|metrics)|"
    r"valid_?(?:x|y|df|data|dataset|set|idx|idxs|index|indices|loader|dl|mae|rmse|mse|r2|loss|auc|acc|score)|"
    r"dev_?(?:x|y|df|data|set|loader|mae|rmse|r2|loss))(?:$|_)",
    re.IGNORECASE,
)


_is_inside_pipeline = partial(_ast_is_inside_pipeline, pipeline_names=_PIPELINE_WRAPPERS)


def _is_manual_global_scaling(expr: ast.AST) -> tuple[bool, str]:
    """Detect `(X - X.mean(...)) / X.std(...)` or `(X - np.mean(X)) / np.std(X)` or min-max scaling."""
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Div):
        return False, ""
    left_attrs = {a.lower() for a in _collect_names_and_attrs(expr.left)}
    right_attrs = {a.lower() for a in _collect_names_and_attrs(expr.right)}
    if ("mean" in left_attrs or "nanmean" in left_attrs) and (
        "std" in right_attrs or "nanstd" in right_attrs
    ):
        return True, "manual_zscore_scaling"
    if ("min" in left_attrs or "nanmin" in left_attrs) and (
        ("max" in right_attrs or "nanmax" in right_attrs)
        and ("min" in right_attrs or "nanmin" in right_attrs)
    ):
        return True, "manual_minmax_scaling"
    return False, ""


def check_mat002_code(doc: CodeDocument) -> list[Alert]:
    """MAT-002 Code AST check: pre-split descriptor scaling/imputation/selection or fit_transform on test set."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit(
        severity: str,
        priority: str,
        title: str,
        message: str,
        lineno: int,
        evidence: dict[str, Any],
    ) -> None:
        key = (title, lineno)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="MAT-002",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity=severity,  # type: ignore[arg-type]
                priority=priority,  # type: ignore[arg-type]
                title=title,
                message=message,
                file=doc.path,
                location=doc.format_location(lineno),
                evidence=evidence,
            )
        )

    def _analyze_block(
        stmts: list[ast.stmt],
        *,
        preprocessors: dict[str, str],
        fitted_pre_split: dict[str, tuple[str, str, int]],
        pre_split_vars: dict[str, tuple[str, int]],
        train_vars: set[str],
        test_vars: set[str],
        val_vars: set[str],
        split_seen_line: int | None,
        in_loop: bool = False,
    ) -> int | None:
        def _expr_is_train(expr: ast.AST) -> bool:
            names = _collect_names(expr)
            return any(n in train_vars or _TRAIN_NAME_TOKEN_RE.search(n) for n in names)

        def _expr_test_hits(expr: ast.AST) -> list[str]:
            names = _collect_names(expr)
            hits = [
                n
                for n in names
                if (n in test_vars)
                or (_TEST_NAME_TOKEN_RE.search(n) and n not in train_vars and n not in val_vars)
            ]
            return sorted(set(hits))

        def _expr_val_hits(expr: ast.AST) -> list[str]:
            names = _collect_names(expr)
            hits = [
                n
                for n in names
                if (n in val_vars)
                or (_VAL_NAME_TOKEN_RE.search(n) and n not in train_vars and n not in test_vars)
            ]
            return sorted(set(hits))

        def _resolve_prep(call: ast.Call) -> str:
            if not isinstance(call.func, ast.Attribute):
                return ""
            recv = call.func.value
            if isinstance(recv, ast.Call):
                inner = _get_call_name(recv)
                if inner in _MAT_STATEFUL_PREPROCESSORS:
                    return inner
                # Handle chained `scaler.fit(X).transform(X)` or `StandardScaler().fit(X).transform(X)`
                if inner == "fit":
                    return _resolve_prep(recv)
            elif isinstance(recv, ast.Name):
                return preprocessors.get(recv.id, "")
            return ""

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.orelse,
                        preprocessors=preprocessors,
                        fitted_pre_split=fitted_pre_split,
                        pre_split_vars=pre_split_vars,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.body,
                        preprocessors=preprocessors,
                        fitted_pre_split=fitted_pre_split,
                        pre_split_vars=pre_split_vars,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_tr = set(train_vars)
                fn_te = set(test_vars)
                fn_va = set(val_vars)
                for a in stmt.args.args:
                    if _TRAIN_NAME_TOKEN_RE.search(a.arg):
                        fn_tr.add(a.arg)
                    elif _TEST_NAME_TOKEN_RE.search(a.arg):
                        fn_te.add(a.arg)
                    elif _VAL_NAME_TOKEN_RE.search(a.arg):
                        fn_va.add(a.arg)
                _analyze_block(
                    stmt.body,
                    preprocessors=dict(preprocessors),
                    fitted_pre_split=dict(fitted_pre_split),
                    pre_split_vars=dict(pre_split_vars),
                    train_vars=fn_tr,
                    test_vars=fn_te,
                    val_vars=fn_va,
                    split_seen_line=None,
                    in_loop=False,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    preprocessors=dict(preprocessors),
                    fitted_pre_split=dict(fitted_pre_split),
                    pre_split_vars=dict(pre_split_vars),
                    train_vars=set(train_vars),
                    test_vars=set(test_vars),
                    val_vars=set(val_vars),
                    split_seen_line=None,
                    in_loop=False,
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            # --- Assignments ---
            raw_targets: list[ast.expr] = []
            assign_targets: list[str] = []
            assign_value: ast.expr | None = None
            if isinstance(stmt, ast.Assign):
                raw_targets = list(stmt.targets)
                assign_targets = _extract_assign_targets(raw_targets)
                assign_value = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                raw_targets = [stmt.target]
                assign_targets = _extract_assign_targets(raw_targets)
                assign_value = stmt.value

            if assign_value is not None:
                # Track train_test_split / splitter unpacking
                if isinstance(assign_value, ast.Call):
                    cname = _get_call_name(assign_value)
                    if cname == "train_test_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        elts = raw_targets[0].elts
                        for idx_e, elt in enumerate(elts):
                            if isinstance(elt, ast.Name):
                                if idx_e % 2 == 0:
                                    train_vars.add(elt.id)
                                    test_vars.discard(elt.id)
                                elif _VAL_NAME_TOKEN_RE.search(elt.id):
                                    val_vars.add(elt.id)
                                    test_vars.discard(elt.id)
                                else:
                                    test_vars.add(elt.id)
                                    train_vars.discard(elt.id)
                    elif cname == "train_valid_test_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        elts = raw_targets[0].elts
                        if len(elts) >= 3:
                            if isinstance(elts[0], ast.Name):
                                train_vars.add(elts[0].id)
                            if isinstance(elts[1], ast.Name):
                                val_vars.add(elts[1].id)
                            if isinstance(elts[2], ast.Name):
                                test_vars.add(elts[2].id)

                    # Track stateful preprocessor instances
                    if cname in _MAT_STATEFUL_PREPROCESSORS and not _is_inside_pipeline(parent_map, assign_value):
                        for tname in assign_targets:
                            preprocessors[tname] = cname

                    # Track fit / fit_transform / fit_resample / transform
                    if cname in ("fit", "fit_transform", "fit_resample", "transform") and not _is_inside_pipeline(parent_map, assign_value):
                        t_cls = _resolve_prep(assign_value)
                        recv_name = (
                            assign_value.func.value.id
                            if isinstance(assign_value.func, ast.Attribute)
                            and isinstance(assign_value.func.value, ast.Name)
                            else ""
                        )
                        arg0 = assign_value.args[0] if assign_value.args else None
                        arg0_names = _collect_names(arg0) if arg0 is not None else set()
                        arg0_is_tr = _expr_is_train(arg0) if arg0 is not None else False
                        arg0_te = _expr_test_hits(arg0) if arg0 is not None else []
                        arg0_va = _expr_val_hits(arg0) if arg0 is not None else []

                        if t_cls and cname in ("fit", "fit_transform", "fit_resample"):
                            if arg0_te and not arg0_is_tr:
                                _emit(
                                    "CRITICAL",
                                    "P0",
                                    "Descriptor preprocessor fitted directly on held-out test data",
                                    f"`{t_cls}.{cname}()` at {doc.format_location(lineno)} is called directly "
                                    f"on test-set variable(s) {', '.join(arg0_te)}, leaking held-out descriptor "
                                    "statistics (use `.transform()` with a train-fitted preprocessor instead).",
                                    lineno,
                                    {
                                        "leakage_type": "test_fit_transform",
                                        "transformer": t_cls,
                                        "method": cname,
                                        "test_vars": arg0_te,
                                    },
                                )
                            elif arg0_va and not arg0_is_tr and (train_vars or split_seen_line is not None):
                                _emit(
                                    "HIGH",
                                    "P0",
                                    "Descriptor preprocessor refitted directly on validation data",
                                    f"`{t_cls}.{cname}()` at {doc.format_location(lineno)} refits on validation "
                                    f"variable(s) {', '.join(arg0_va)} instead of calling `.transform()` from the "
                                    "training-fitted preprocessor.",
                                    lineno,
                                    {
                                        "leakage_type": "val_fit_transform",
                                        "transformer": t_cls,
                                        "method": cname,
                                        "val_vars": arg0_va,
                                    },
                                )
                            elif split_seen_line is None and not arg0_is_tr and not in_loop:
                                for tname in assign_targets:
                                    pre_split_vars[tname] = (t_cls, lineno)
                                if cname == "fit":
                                    fit_info = (t_cls, ",".join(sorted(arg0_names)), lineno)
                                    if recv_name:
                                        fitted_pre_split[recv_name] = fit_info
                                    for tname in assign_targets:
                                        fitted_pre_split[tname] = fit_info
                                        preprocessors[tname] = t_cls
                            elif cname == "fit_transform" and arg0_is_tr:
                                # Track in case train-scaled variable is subsequently split by CV
                                for tname in assign_targets:
                                    pre_split_vars[tname] = (t_cls, lineno)
                        elif cname == "transform":
                            # Case 1: transform on a previously pre-split fitted object
                            if recv_name in fitted_pre_split:
                                f_cls, f_arg, f_line = fitted_pre_split[recv_name]
                                if arg0_is_tr or arg0_te or arg0_va:
                                    _emit(
                                        "CRITICAL",
                                        "P0",
                                        "Pre-split descriptor preprocessor fit on full dataset before splitting",
                                        f"`{f_cls}.fit({f_arg})` at {doc.format_location(f_line)} was fitted on the "
                                        f"full descriptor matrix before splitting and applied via `.transform()` at "
                                        f"{doc.format_location(lineno)}.",
                                        lineno,
                                        {
                                            "leakage_type": "pre_split_fit_then_transform",
                                            "transformer": f_cls,
                                            "fit_line": f_line,
                                            "fit_arg": f_arg,
                                        },
                                    )
                                else:
                                    for tname in assign_targets:
                                        pre_split_vars[tname] = (f_cls, f_line)
                            # Case 2: chained `scaler.fit(X).transform(X)` before split
                            elif (
                                t_cls
                                and isinstance(assign_value.func, ast.Attribute)
                                and isinstance(assign_value.func.value, ast.Call)
                                and _get_call_name(assign_value.func.value) == "fit"
                            ):
                                fit_call = assign_value.func.value
                                fit_arg0 = fit_call.args[0] if fit_call.args else None
                                fit_is_tr = _expr_is_train(fit_arg0) if fit_arg0 is not None else False
                                fit_te = _expr_test_hits(fit_arg0) if fit_arg0 is not None else []
                                if fit_te and not fit_is_tr:
                                    _emit(
                                        "CRITICAL",
                                        "P0",
                                        "Descriptor preprocessor fitted directly on held-out test data",
                                        f"`{t_cls}.fit().transform()` at {doc.format_location(lineno)} fits "
                                        f"directly on test-set variable(s) {', '.join(fit_te)}.",
                                        lineno,
                                        {
                                            "leakage_type": "test_fit_transform",
                                            "transformer": t_cls,
                                            "method": "fit().transform",
                                            "test_vars": fit_te,
                                        },
                                    )
                                elif split_seen_line is None and not fit_is_tr and not in_loop:
                                    for tname in assign_targets:
                                        pre_split_vars[tname] = (t_cls, lineno)

                    # DataFrame full-dataset fillna(mean/median) before split
                    if cname == "fillna" and split_seen_line is None and not in_loop:
                        call_attrs = {a.lower() for a in _collect_names_and_attrs(assign_value)}
                        if call_attrs & {"mean", "median", "mode"}:
                            recv_is_tr = (
                                _expr_is_train(assign_value.func.value)
                                if isinstance(assign_value.func, ast.Attribute)
                                else False
                            )
                            if not recv_is_tr:
                                for tname in assign_targets:
                                    pre_split_vars[tname] = ("DataFrame.fillna(mean/median)", lineno)

                # Manual pre-split Z-score / min-max scaling: `(X - X.mean(0)) / X.std(0)`
                if split_seen_line is None and not in_loop:
                    is_man_scale, scale_kind = _is_manual_global_scaling(assign_value)
                    if is_man_scale and not _expr_is_train(assign_value):
                        for tname in assign_targets:
                            pre_split_vars[tname] = (scale_kind, lineno)

                # Propagate pre_split_vars taint through simple derived wrappers (e.g. `X_arr = np.asarray(X_scaled)` or `X_df = pd.DataFrame(X_scaled)`)
                rhs_names = _collect_names(assign_value)
                is_split_rhs = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _ALL_SPLIT_BOUNDARIES
                if not is_split_rhs and split_seen_line is None:
                    inherited = [pre_split_vars[n] for n in rhs_names if n in pre_split_vars]
                    if inherited and not _expr_is_train(assign_value):
                        for tname in assign_targets:
                            pre_split_vars.setdefault(tname, inherited[0])

                # Propagate train/test split slices (e.g. `X_tr = X[train_idx]`, `X_te = X[test_idx]`, `df_train = df[df['split']=='train']`)
                if not is_split_rhs:
                    if _expr_is_train(assign_value) and not _expr_test_hits(assign_value):
                        for tname in assign_targets:
                            train_vars.add(tname)
                            test_vars.discard(tname)
                    elif _expr_test_hits(assign_value) and not _expr_is_train(assign_value):
                        for tname in assign_targets:
                            test_vars.add(tname)
                            train_vars.discard(tname)
                    elif _expr_val_hits(assign_value) and not _expr_is_train(assign_value):
                        for tname in assign_targets:
                            val_vars.add(tname)
                    elif isinstance(assign_value, ast.Subscript):
                        # Detect `df[df["split"] == "train"]` vs `"test"`
                        strs = {
                            sub.value.lower()
                            for sub in ast.walk(assign_value.slice)
                            if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                        }
                        if strs & _TRAIN_VAL_TOKENS and not (strs & _TEST_VAL_TOKENS):
                            for tname in assign_targets:
                                train_vars.add(tname)
                        elif strs & _TEST_VAL_TOKENS and not (strs & _TRAIN_VAL_TOKENS):
                            for tname in assign_targets:
                                test_vars.add(tname)
                        elif strs & _VAL_VAL_TOKENS:
                            for tname in assign_targets:
                                val_vars.add(tname)

            # --- Direct calls in statement ---
            for call in _direct_calls_in_stmt(stmt):
                cname = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)

                # Standalone preprocessor fit / fit_transform / fit_resample
                if cname in ("fit", "fit_transform", "fit_resample") and not _is_inside_pipeline(parent_map, call):
                    t_cls = _resolve_prep(call)
                    recv_name = (
                        call.func.value.id
                        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                        else ""
                    )
                    if t_cls and call.args:
                        arg0 = call.args[0]
                        arg0_names = _collect_names(arg0)
                        arg0_is_tr = _expr_is_train(arg0)
                        arg0_te = _expr_test_hits(arg0)
                        arg0_va = _expr_val_hits(arg0)
                        if arg0_te and not arg0_is_tr:
                            _emit(
                                "CRITICAL",
                                "P0",
                                "Descriptor preprocessor fitted directly on held-out test data",
                                f"`{t_cls}.{cname}()` at {doc.format_location(cline)} is called directly "
                                f"on test-set variable(s) {', '.join(arg0_te)}.",
                                cline,
                                {
                                    "leakage_type": "test_fit_transform",
                                    "transformer": t_cls,
                                    "method": cname,
                                    "test_vars": arg0_te,
                                },
                            )
                        elif arg0_va and not arg0_is_tr and (train_vars or split_seen_line is not None):
                            _emit(
                                "HIGH",
                                "P0",
                                "Descriptor preprocessor refitted directly on validation data",
                                f"`{t_cls}.{cname}()` at {doc.format_location(cline)} refits on validation "
                                f"variable(s) {', '.join(arg0_va)}.",
                                cline,
                                {
                                    "leakage_type": "val_fit_transform",
                                    "transformer": t_cls,
                                    "method": cname,
                                    "val_vars": arg0_va,
                                },
                            )
                        elif cname == "fit" and split_seen_line is None and not arg0_is_tr and not in_loop and recv_name:
                            fitted_pre_split[recv_name] = (
                                t_cls,
                                ",".join(sorted(arg0_names)),
                                cline,
                            )

                # Split boundary check for pre-split transformed descriptor matrices
                is_split_call = cname in _ALL_SPLIT_BOUNDARIES or (
                    cname == "split" and isinstance(call.func, ast.Attribute)
                )
                if is_split_call:
                    # Exclude plain str.split() calls!
                    if cname == "split" and isinstance(call.func, ast.Attribute):
                        recv_n = _get_full_attr_name(call.func.value).lower()
                        if any(k in recv_n for k in ("line", "text", "str", "path", "name", "smiles", "formula", "header")):
                            is_split_call = False
                        elif not call.args:
                            is_split_call = False
                if is_split_call:
                    if split_seen_line is None:
                        split_seen_line = cline
                    used_names: set[str] = set()
                    for a in call.args:
                        used_names |= _collect_names(a)
                    for kw in call.keywords:
                        used_names |= _collect_names(kw.value)
                    leaked = [
                        (v, pre_split_vars[v])
                        for v in sorted(used_names)
                        if v in pre_split_vars
                    ]
                    if leaked:
                        vname, (tname, tline) = leaked[0]
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Pre-split descriptor scaling/imputation/selection before split boundary",
                            f"`{tname}` was fitted on full descriptor variable `{vname}` at "
                            f"{doc.format_location(tline)} BEFORE `{cname}()` at "
                            f"{doc.format_location(cline)}, leaking test distribution statistics into training.",
                            cline,
                            {
                                "leakage_type": "pre_split_descriptor_preprocessing",
                                "transformer": tname,
                                "variable": vname,
                                "transform_line": tline,
                                "split_func": cname,
                                "split_line": cline,
                            },
                        )

            # --- Recurse into compound statements ---
            if isinstance(stmt, ast.For):
                loop_targets = _extract_assign_targets([stmt.target])
                # In CV loop `for tr, te in kf.split(X):` or `for fold, (tr, te) in enumerate(kf.split(X)):`
                iter_calls = [
                    sub for sub in ast.walk(stmt.iter) if isinstance(sub, ast.Call)
                ]
                is_cv_split_iter = any(_get_call_name(c) == "split" for c in iter_calls)
                if is_cv_split_iter and len(loop_targets) >= 2:
                    # Positional last two targets are `(train_idx, test_idx)` even if named `tr, te`!
                    t_tr, t_te = loop_targets[-2], loop_targets[-1]
                    train_vars.add(t_tr)
                    if _VAL_NAME_TOKEN_RE.search(t_te):
                        val_vars.add(t_te)
                    else:
                        test_vars.add(t_te)
                for lt in loop_targets:
                    if _TRAIN_NAME_TOKEN_RE.search(lt):
                        train_vars.add(lt)
                    elif _TEST_NAME_TOKEN_RE.search(lt):
                        test_vars.add(lt)
                    elif _VAL_NAME_TOKEN_RE.search(lt):
                        val_vars.add(lt)
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_loop=True,
                )
            elif isinstance(stmt, ast.While):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_loop=True,
                )
            elif isinstance(stmt, ast.If):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                )
                split_seen_line = _analyze_block(
                    stmt.orelse,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                )
            elif isinstance(stmt, ast.With):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                )
            elif isinstance(stmt, ast.Try):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                )
                for h in stmt.handlers:
                    split_seen_line = _analyze_block(
                        h.body,
                        preprocessors=preprocessors,
                        fitted_pre_split=fitted_pre_split,
                        pre_split_vars=pre_split_vars,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                    )
                split_seen_line = _analyze_block(
                    stmt.finalbody,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                )

            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break

        return split_seen_line

    _analyze_block(
        tree.body,
        preprocessors={},
        fitted_pre_split={},
        pre_split_vars={},
        train_vars=set(),
        test_vars=set(),
        val_vars=set(),
        split_seen_line=None,
    )

    return alerts
