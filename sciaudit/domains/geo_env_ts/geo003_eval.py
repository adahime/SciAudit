"""Modular domain submodule `geo_env_ts.geo003_eval` (SciAudit v1.0)."""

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
    ScriptStatement,
    _collect_names,
    _collect_names_and_attrs,
    _direct_calls_in_stmt,
    _extract_assign_targets,
    _extract_r_call_args,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _parse_matlab_statements,
    _parse_r_statements,
    _split_r_assignment,
    _split_top_level_commas,
    ast,
    re,
)
from .geo002_temporal import (
    _TEST_VAR_RE,
    _TRAIN_VAR_RE,
    _VAL_VAR_RE,
)


# =============================================================================
# 5. GEO-003 (P0 CRITICAL): Test-Set Early Stopping, Checkpointing & HPO Leakage
# =============================================================================

_EVAL_SET_KEYWORDS: frozenset[str] = frozenset(
    {
        "eval_set",
        "validation_data",
        "valid_sets",
        "val_dataloaders",
        "val_dataloader",
        "val_loader",
        "val_dataset",
        "val_data",
        "val_series",
        "eval_dataset",
        "eval_data",
        "test_set",
    }
)
_VAL_ALIAS_RE = re.compile(
    r"^(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|ts|series|set|ds|loader|dl|files?|paths?|idx)|"
    r"valid_?(?:x|y|df|data|ts|series|set|ds|loader|dl)|dval|dev_?(?:x|y|data|loader|set))$",
    re.IGNORECASE,
)
_BEST_GEO_METRIC_VAR_RE = re.compile(
    r"(?:^|_)(?:best_?(?:loss|err|error|rmse|mae|mse|r2|nse|kge|pbias|mape|nrmse|crps|iou|miou|dice|oa|kappa|"
    r"auc|acc|f1|score|val|test|metric|model|weights?|state|ckpt|checkpoint|epoch|params?)|"
    r"min_?(?:loss|err|error|rmse|mae|mse|mape|nrmse|crps)|"
    r"max_?(?:r2|nse|kge|auc|acc|f1|iou|miou|oa|kappa|score|skill)|"
    r"lowest_?(?:loss|rmse|mae|err)|highest_?(?:nse|kge|r2|acc|f1|iou|score))(?:$|_)",
    re.IGNORECASE,
)
_CKPT_SAVE_FUNCS: frozenset[str] = frozenset(
    {"save", "save_weights", "save_model", "save_checkpoint", "dump", "deepcopy", "state_dict"}
)


def check_geo003_python(doc: CodeDocument) -> list[Alert]:
    """GEO-003 Python AST check: test-set early stopping, val=test aliasing, test-gated checkpoints & HPO."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit(title: str, message: str, lineno: int, evidence: dict[str, Any]) -> None:
        key = (evidence.get("pattern", title), lineno)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="GEO-003",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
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
        test_tainted: dict[str, str],
        val_tainted: set[str],
        train_tainted: set[str],
        in_loop: bool = False,
        in_hpo_objective: bool = False,
    ) -> None:
        def _expr_test_hits(expr: ast.AST) -> list[str]:
            names = _collect_names(expr)
            hits = [
                n
                for n in names
                if (n in test_tainted)
                or (_TEST_VAR_RE.search(n) and n not in train_tainted and n not in val_tainted)
            ]
            return sorted(set(hits))

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    _analyze_block(
                        stmt.orelse,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        in_loop=in_loop,
                        in_hpo_objective=in_hpo_objective,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    _analyze_block(
                        stmt.body,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        in_loop=in_loop,
                        in_hpo_objective=in_hpo_objective,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arg_names = [a.arg.lower() for a in stmt.args.args]
                is_obj = (
                    "trial" in arg_names
                    or stmt.name.lower() in ("objective", "hp_objective", "hpo_objective", "tune_objective")
                    or any(k in stmt.name.lower() for k in ("objective", "optuna", "hyperopt"))
                )
                fn_te = dict(test_tainted)
                fn_va = set(val_tainted)
                fn_tr = set(train_tainted)
                for a in stmt.args.args:
                    if _VAL_VAR_RE.search(a.arg):
                        fn_va.add(a.arg)
                        fn_te.pop(a.arg, None)
                    elif _TRAIN_VAR_RE.search(a.arg):
                        fn_tr.add(a.arg)
                        fn_te.pop(a.arg, None)
                    elif _TEST_VAR_RE.search(a.arg):
                        fn_te[a.arg] = f"arg:{a.arg}"
                _analyze_block(
                    stmt.body,
                    test_tainted=fn_te,
                    val_tainted=fn_va,
                    train_tainted=fn_tr,
                    in_loop=False,
                    in_hpo_objective=is_obj,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    in_loop=False,
                    in_hpo_objective=False,
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            # Optuna/Hyperopt objective returning test metric
            if in_hpo_objective and isinstance(stmt, ast.Return) and stmt.value is not None:
                te_hits = _expr_test_hits(stmt.value)
                va_hits = [n for n in _collect_names(stmt.value) if n in val_tainted or _VAL_VAR_RE.search(n)]
                if te_hits and not va_hits:
                    _emit(
                        "Hyperparameter optimization objective optimizes held-out test metric",
                        f"HPO objective return at {doc.format_location(lineno)} returns test-tainted "
                        f"expression ({', '.join(te_hits)}) instead of validation score.",
                        lineno,
                        {"language": "python", "pattern": "hpo_objective_test_leakage", "test_vars": te_hits},
                    )

            # Assignments: val=test alias + split unpacking + taint propagation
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
                # 1. Direct `val = test` aliasing (supports tuple unpacking `X_val, y_val = X_test, y_test`)
                is_val_alias_target = any(_VAL_ALIAS_RE.match(t) for t in assign_targets)
                if is_val_alias_target:
                    rhs_te = _expr_test_hits(assign_value)
                    rhs_va = [n for n in _collect_names(assign_value) if _VAL_VAR_RE.search(n)]
                    is_split_rhs = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in (
                        "train_test_split",
                        "random_split",
                        "split_before",
                        "split_after",
                    )
                    if rhs_te and not rhs_va and not is_split_rhs:
                        _emit(
                            "Validation split aliased directly to held-out test split",
                            f"Validation variable(s) {', '.join(assign_targets)} assigned directly from "
                            f"test variable(s) {', '.join(rhs_te)} at {doc.format_location(lineno)}.",
                            lineno,
                            {
                                "language": "python",
                                "pattern": "val_equals_test_alias",
                                "targets": assign_targets,
                                "test_vars": rhs_te,
                            },
                        )

                # 2. Split unpacking
                is_split_call = False
                if isinstance(assign_value, ast.Call):
                    cname = _get_call_name(assign_value)
                    if cname == "train_test_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        is_split_call = True
                        for idx_e, elt in enumerate(raw_targets[0].elts):
                            if isinstance(elt, ast.Name):
                                if idx_e % 2 == 0:
                                    train_tainted.add(elt.id)
                                    test_tainted.pop(elt.id, None)
                                elif _VAL_ALIAS_RE.match(elt.id) or _VAL_VAR_RE.search(elt.id):
                                    val_tainted.add(elt.id)
                                    test_tainted.pop(elt.id, None)
                                else:
                                    test_tainted[elt.id] = f"train_test_split@{lineno}"
                                    val_tainted.discard(elt.id)
                    elif cname in ("random_split", "split_before", "split_after") and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        is_split_call = True
                        elts = raw_targets[0].elts
                        if len(elts) == 2 and isinstance(elts[0], ast.Name) and isinstance(elts[1], ast.Name):
                            train_tainted.add(elts[0].id)
                            if _VAL_VAR_RE.search(elts[1].id):
                                val_tainted.add(elts[1].id)
                            else:
                                test_tainted[elts[1].id] = f"{cname}@{lineno}"
                        elif len(elts) >= 3:
                            if isinstance(elts[0], ast.Name):
                                train_tainted.add(elts[0].id)
                            if isinstance(elts[1], ast.Name):
                                val_tainted.add(elts[1].id)
                                test_tainted.pop(elts[1].id, None)
                            if isinstance(elts[-1], ast.Name):
                                test_tainted[elts[-1].id] = f"{cname}@{lineno}"

                # 3. Taint propagation (do not taint trained model objects as train_tainted)
                if not is_split_call:
                    rhs_names = _collect_names(assign_value)
                    rhs_te = _expr_test_hits(assign_value)
                    rhs_tr = any(n in train_tainted or _TRAIN_VAR_RE.search(n) for n in rhs_names)
                    rhs_va = any(n in val_tainted or _VAL_VAR_RE.search(n) for n in rhs_names)
                    is_model_fit = isinstance(assign_value, ast.Call) and (
                        _get_call_name(assign_value) == "fit"
                        or any(k in _get_call_name(assign_value).lower() for k in ("train_", "fit_", "build_model"))
                    )
                    if rhs_te and not rhs_va:
                        for tname in assign_targets:
                            if not _VAL_VAR_RE.search(tname) and not _TRAIN_VAR_RE.search(tname):
                                test_tainted[tname] = f"derived:{rhs_te[0]}"
                    elif rhs_va and not rhs_te:
                        for tname in assign_targets:
                            test_tainted.pop(tname, None)
                            val_tainted.add(tname)
                    elif rhs_tr and not rhs_te and not is_model_fit:
                        for tname in assign_targets:
                            test_tainted.pop(tname, None)
                            train_tainted.add(tname)

            # Direct calls in statement
            for call in _direct_calls_in_stmt(stmt):
                cname = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)

                # (a) eval_set / validation_data / valid_sets / val_series / val_dataloaders
                for kw in call.keywords:
                    if kw.arg in _EVAL_SET_KEYWORDS:
                        te_hits = _expr_test_hits(kw.value)
                        if te_hits:
                            _emit(
                                "Test set passed into early stopping / validation monitoring",
                                f"Keyword `{kw.arg}` in `{cname}()` at {doc.format_location(cline)} receives "
                                f"test-tainted variable(s) {', '.join(te_hits)}, leaking test feedback into training.",
                                cline,
                                {
                                    "language": "python",
                                    "pattern": "eval_set_test_leakage",
                                    "func": cname,
                                    "keyword": kw.arg,
                                    "test_vars": te_hits,
                                },
                            )
                    elif kw.arg == "monitor" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        if re.search(r"(?:^|_)test(?:_|$)", kw.value.value, re.I):
                            _emit(
                                "EarlyStopping / ModelCheckpoint monitors test metric directly",
                                f"`{cname}(monitor='{kw.value.value}')` at {doc.format_location(cline)} "
                                "gates stopping or checkpointing on a test-set metric.",
                                cline,
                                {
                                    "language": "python",
                                    "pattern": "monitor_test_metric",
                                    "func": cname,
                                    "monitor": kw.value.value,
                                },
                            )

                # (b) PyTorch Lightning trainer.fit(model, train_loader, test_loader)
                if cname == "fit" and isinstance(call.func, ast.Attribute) and len(call.args) >= 3:
                    recv_low = _get_full_attr_name(call.func.value).lower()
                    if "trainer" in recv_low:
                        te_hits = _expr_test_hits(call.args[2])
                        if te_hits:
                            _emit(
                                "Test DataLoader passed as validation loader to trainer.fit()",
                                f"`{recv_low}.fit()` receives test-tainted loader {', '.join(te_hits)} at {doc.format_location(cline)}.",
                                cline,
                                {"language": "python", "pattern": "trainer_val_loader_test_leakage", "test_vars": te_hits},
                            )

                # (c) EarlyStopping / early_stopping(test_rmse, model)
                if "early_stop" in cname.lower() or "earlystop" in cname.lower():
                    es_hits: list[str] = []
                    for a in call.args:
                        es_hits.extend(_expr_test_hits(a))
                    for kw in call.keywords:
                        es_hits.extend(_expr_test_hits(kw.value))
                    es_hits = sorted(set(es_hits))
                    if es_hits:
                        _emit(
                            "Test metric drives early stopping routine",
                            f"`{cname}()` at {doc.format_location(cline)} receives test-tainted metric(s) {', '.join(es_hits)}.",
                            cline,
                            {"language": "python", "pattern": "early_stopping_test_metric", "test_vars": es_hits},
                        )

                # (d) LR scheduler stepped on test metric: `scheduler.step(test_rmse)`
                if cname == "step" and isinstance(call.func, ast.Attribute) and call.args:
                    recv_low = _get_full_attr_name(call.func.value).lower()
                    if any(k in recv_low for k in ("sched", "lr_", "plateau")):
                        te_hits = _expr_test_hits(call.args[0])
                        if te_hits:
                            _emit(
                                "Learning-rate scheduler stepped on test-set metric",
                                f"`{recv_low}.step()` at {doc.format_location(cline)} uses test-tainted metric {', '.join(te_hits)}.",
                                cline,
                                {"language": "python", "pattern": "lr_scheduler_test_leakage", "test_vars": te_hits},
                            )

                # (e) GridSearchCV / RandomizedSearchCV / BayesSearchCV fitted on test data
                if cname == "fit" and isinstance(call.func, ast.Attribute):
                    recv_low = _get_full_attr_name(call.func.value).lower()
                    if any(k in recv_low for k in ("grid", "random_search", "rand_search", "search", "tuner", "bayes", "hyperopt")):
                        te_hits = sorted({h for a in call.args for h in _expr_test_hits(a)})
                        if te_hits:
                            _emit(
                                "Hyperparameter search fitted directly on test data",
                                f"`{recv_low}.fit()` at {doc.format_location(cline)} receives test-tainted variable(s) {', '.join(te_hits)}.",
                                cline,
                                {"language": "python", "pattern": "grid_search_test_leakage", "test_vars": te_hits},
                            )

            # Compound statements
            if isinstance(stmt, (ast.For, ast.While)):
                # Propagate taint from `for xb, yb in test_loader:`!
                if isinstance(stmt, ast.For):
                    iter_te = _expr_test_hits(stmt.iter)
                    iter_va = [n for n in _collect_names(stmt.iter) if n in val_tainted or _VAL_VAR_RE.search(n)]
                    iter_tr = [n for n in _collect_names(stmt.iter) if n in train_tainted or _TRAIN_VAR_RE.search(n)]
                    tgt_names = _extract_assign_targets([stmt.target])
                    if iter_te and not iter_va:
                        for t in tgt_names:
                            test_tainted[t] = f"iter:{iter_te[0]}"
                    elif iter_va and not iter_te:
                        for t in tgt_names:
                            test_tainted.pop(t, None)
                            val_tainted.add(t)
                    elif iter_tr and not iter_te:
                        for t in tgt_names:
                            test_tainted.pop(t, None)
                            train_tainted.add(t)
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=True,
                    in_hpo_objective=in_hpo_objective,
                )
            elif isinstance(stmt, ast.If):
                # CRITICAL ZERO-FP GUARD: inspect ONLY `stmt.test` (condition)!
                # Clean code doing `if val_nse > best_val_nse: best_test_nse = test_nse; torch.save(...)`
                # has ZERO test variables in `stmt.test` -> ZERO FP!
                if in_loop:
                    cond_te = _expr_test_hits(stmt.test)
                    if cond_te:
                        cond_names = _collect_names(stmt.test)
                        cond_has_order = any(
                            isinstance(n, ast.Compare)
                            and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in n.ops)
                            for n in ast.walk(stmt.test)
                        )
                        cond_has_best = any(_BEST_GEO_METRIC_VAR_RE.search(n) for n in cond_names)
                        body_mod = ast.Module(body=stmt.body, type_ignores=[])
                        body_names = _collect_names_and_attrs(body_mod)
                        body_has_break = any(isinstance(n, ast.Break) for n in ast.walk(body_mod))
                        body_gates = body_has_break or any(
                            n in _CKPT_SAVE_FUNCS
                            or _BEST_GEO_METRIC_VAR_RE.search(n)
                            or "patience" in n.lower()
                            or "counter" in n.lower()
                            for n in body_names
                        )
                        if cond_has_best or (cond_has_order and body_gates):
                            _emit(
                                "Test-set metric gates checkpointing, early stopping, or model selection",
                                f"Loop conditional at {doc.format_location(lineno)} compares test-tainted "
                                f"metric(s) {', '.join(cond_te)} to gate checkpoint saving, early stopping, "
                                "or best-model selection without a separate validation split.",
                                lineno,
                                {
                                    "language": "python",
                                    "pattern": "loop_test_metric_gating",
                                    "test_vars": cond_te,
                                    "condition_vars": sorted(cond_names),
                                },
                            )
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=in_loop,
                    in_hpo_objective=in_hpo_objective,
                )
                _analyze_block(
                    stmt.orelse,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=in_loop,
                    in_hpo_objective=in_hpo_objective,
                )
            elif isinstance(stmt, ast.With):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=in_loop,
                    in_hpo_objective=in_hpo_objective,
                )
            elif isinstance(stmt, ast.Try):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=in_loop,
                    in_hpo_objective=in_hpo_objective,
                )

    _analyze_block(tree.body, test_tainted={}, val_tainted=set(), train_tainted=set(), in_loop=False)
    return alerts


_R_GEO_VAL_EQ_TEST_RE = re.compile(
    r"^\s*(?:X_?val|y_?val|val_?(?:data|df|ts|mat|x|y|set|series))\s*(?:<-|=)\s*"
    r"(?:X_?test|y_?test|test_?(?:data|df|ts|mat|x|y|set|series))\b",
    re.IGNORECASE,
)
_R_GEO_WATCHLIST_RE = re.compile(
    r"\b(?:watchlist|valids)\s*=\s*list\s*\([^)]*(?:test|dtest|holdout)[^)]*\)|"
    r"\bvalidation_data\s*=\s*(?:list\s*\([^)]*(?:test|X_test|y_test)|test_?(?:data|df|ds|ts))",
    re.IGNORECASE,
)
_R_GEO_TEST_IF_RE = re.compile(
    r"\bif\s*\([^)]*(?:"
    r"\b(?:test_?(?:rmse|mae|mse|nse|kge|r2|loss|err|score|auc|f1)|te_?(?:rmse|mae|nse|kge|r2|loss))\b[^)]*[<>]=?[^)]*\b(?:best_?\w*|min_?\w*|max_?\w*)\b|"
    r"\b(?:best_?\w*|min_?\w*|max_?\w*)\b[^)]*[<>]=?[^)]*\b(?:test_?(?:rmse|mae|mse|nse|kge|r2|loss|err|score|auc|f1)|te_?(?:rmse|mae|nse|kge|r2|loss))\b"
    r")",
    re.IGNORECASE,
)
_R_HPO_MODEL_FIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(randomForest|ranger|xgboost|xgb\.train|svm|ksvm|gbm|glmnet|nnet|rpart|lgb\.train)\s*\(",
    re.IGNORECASE,
)
_R_PREDICT_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.])(predict)\s*\(", re.IGNORECASE)
_R_WHICH_OPT_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.])(which\.max|which\.min)\s*\(", re.IGNORECASE)
_R_IF_COND_RE = re.compile(r"\b(if)\s*\(", re.IGNORECASE)
_R_HPO_TEST_ARG_RE = re.compile(
    r"\b(?:test_?(?:data|df|x|mat|matrix|set|tbl|features|feat|pred|in)|"
    r"testdata|testdf|testx|x_?test|dtest|holdout_?(?:data|df|x|set)|test)\b",
    re.IGNORECASE,
)
_R_HPO_TEST_LHS_RE = re.compile(
    r"^(?:test_?(?:data|df|x|mat|matrix|set|tbl)|testdata|testdf|testx|x_?test|dtest|test)$",
    re.IGNORECASE,
)
_R_HPO_VAL_OOB_RE = re.compile(
    r"\b(?:val_?(?:data|df|x|y|mat|set|tbl|fold|rmse|mae|mse|r2|nse|kge|acc|auc|loss|err|score|scores)|"
    r"valid(?:ation)?_?(?:data|df|x|y|mat|set|tbl|fold|rmse|mae|mse|r2|nse|kge|acc|auc|loss|err|score|scores)?|"
    r"valdata|validdata|x_?val|y_?val|x_?valid|y_?valid|dval|dev_?(?:data|df|x|set)|"
    r"oob|oob_?\w*|err\.rate|prediction\.error|evaluation_log|"
    r"cv_?(?:rmse|mae|mse|r2|nse|kge|loss|err|score|scores|fold|folds)|folds?\[\[|fold_?idx)\b",
    re.IGNORECASE,
)
_R_CV_FOLD_LOOP_GUARD_RE = re.compile(
    r"\b(?:folds?\[\[|folds?\s*==|fold_?id\s*==|cv_?fold|createFolds|vfold_cv|"
    r"spatial_block_cv|cv_spatial|analysis\s*\(|assessment\s*\()",
    re.IGNORECASE,
)
_R_IDENT_TOK_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*\b")
_R_DF_COL_TOK_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*\$[A-Za-z_][A-Za-z0-9_.]*\b")


def _r_predict_target_kind(rhs: str) -> str | None:
    """Return `'test'` if `rhs` calls `predict(model, test_data...)`, `'val'` if on val/oob, else None."""
    saw_val = False
    saw_test = False
    for _, inner in _extract_r_call_args(rhs, _R_PREDICT_CALL_RE):
        parts = _split_top_level_commas(inner)
        if len(parts) < 2:
            continue
        data_args = " , ".join(parts[1:])
        if _R_HPO_VAL_OOB_RE.search(data_args):
            saw_val = True
        elif _R_HPO_TEST_ARG_RE.search(data_args):
            saw_test = True
    if saw_val and not saw_test:
        return "val"
    if saw_test:
        return "test"
    return None


def _check_geo003_r_hpo_loops(doc: CodeDocument, stmts: list[ScriptStatement]) -> list[Alert]:
    """Detect bare R `for (...)` HPO loops fitting models, predicting on held-out test data,
    storing test scores, and selecting hyperparameters via `which.max`/`which.min` (or test-gated `if`)."""
    alerts: list[Alert] = []
    if not stmts:
        return alerts

    # Partition contiguous top-level loop blocks `(start_idx, end_idx)`
    loop_blocks: list[tuple[int, int]] = []
    idx = 0
    n_stmts = len(stmts)
    while idx < n_stmts:
        if stmts[idx].in_any_loop:
            start = idx
            idx += 1
            while idx < n_stmts and stmts[idx].in_any_loop:
                # Split back-to-back top-level `for`/`while` loops cleanly
                if (
                    re.match(r"^\s*(?:for|while)\s*\(", stmts[idx].text, re.IGNORECASE)
                    and len(stmts[idx].loop_vars) <= 1
                ):
                    break
                idx += 1
            loop_blocks.append((start, idx))
        else:
            idx += 1

    emitted_lines: set[int] = set()

    for start_idx, end_idx in loop_blocks:
        loop_stmts = stmts[start_idx:end_idx]
        loop_text = "\n".join(s.text for s in loop_stmts)
        # Only analyze bare `for (...)` HPO loops (never CV fold loops!)
        if not re.match(r"^\s*for\s*\(", loop_stmts[0].text, re.IGNORECASE):
            continue
        if _R_CV_FOLD_LOOP_GUARD_RE.search(loop_text):
            continue

        m_fit = _R_HPO_MODEL_FIT_RE.search(loop_text)
        if not m_fit:
            continue
        fit_model_name = m_fit.group(1)

        # If `test_data`/`test_df`/`X_test` is reassigned inside the loop (e.g. per-fold slice), it is CV, not held-out HPO!
        reassigns_test_data = False
        predict_test_line: int | None = None
        test_tainted_vars: set[str] = set()
        val_tainted_vars: set[str] = set()
        test_score_vectors: dict[str, int] = {}
        val_score_vectors: set[str] = set()

        for st in loop_stmts:
            assigned = _split_r_assignment(st.text)
            if assigned is not None:
                lhs, rhs = assigned
                m_lhs = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*(?:\$[A-Za-z_][A-Za-z0-9_.]*)?)", lhs)
                if not m_lhs:
                    continue
                lhs_key = m_lhs.group(1)
                lhs_root = lhs_key.split("$", 1)[0]
                is_indexed = "[" in lhs

                if not is_indexed and _R_HPO_TEST_LHS_RE.match(lhs_root):
                    reassigns_test_data = True
                    break

                pred_kind = _r_predict_target_kind(rhs)
                rhs_idents = set(_R_IDENT_TOK_RE.findall(rhs))
                rhs_df_cols = set(_R_DF_COL_TOK_RE.findall(rhs))
                rhs_all_refs = rhs_idents | rhs_df_cols

                is_append_or_rbind = bool(
                    re.match(rf"^(?:c|append|rbind)\s*\(\s*{re.escape(lhs_key)}\s*,", rhs)
                    or re.match(rf"^(?:c|append|rbind)\s*\(\s*{re.escape(lhs_root)}\s*,", rhs)
                )
                is_vec_store = is_indexed or is_append_or_rbind

                if pred_kind == "val":
                    val_tainted_vars.add(lhs_key)
                    val_tainted_vars.add(lhs_root)
                    test_tainted_vars.discard(lhs_key)
                    if is_vec_store:
                        val_score_vectors.add(lhs_key)
                        test_score_vectors.pop(lhs_key, None)
                    continue

                if pred_kind == "test":
                    if predict_test_line is None:
                        predict_test_line = st.lineno
                    test_tainted_vars.add(lhs_key)
                    if "$" not in lhs_key:
                        test_tainted_vars.add(lhs_root)
                    val_tainted_vars.discard(lhs_key)
                    if is_vec_store:
                        test_score_vectors[lhs_key] = st.lineno
                        if "$" not in lhs_key:
                            test_score_vectors[lhs_root] = st.lineno
                    continue

                rhs_is_val = bool(rhs_all_refs & val_tainted_vars) or bool(_R_HPO_VAL_OOB_RE.search(rhs))
                rhs_is_test = bool(rhs_all_refs & test_tainted_vars)

                if rhs_is_val and not rhs_is_test:
                    val_tainted_vars.add(lhs_key)
                    if "$" not in lhs_key:
                        val_tainted_vars.add(lhs_root)
                    test_tainted_vars.discard(lhs_key)
                    if is_vec_store:
                        val_score_vectors.add(lhs_key)
                        test_score_vectors.pop(lhs_key, None)
                elif rhs_is_test and not rhs_is_val:
                    test_tainted_vars.add(lhs_key)
                    if "$" not in lhs_key:
                        test_tainted_vars.add(lhs_root)
                    val_tainted_vars.discard(lhs_key)
                    if is_vec_store:
                        test_score_vectors[lhs_key] = st.lineno
                        if "$" not in lhs_key:
                            test_score_vectors[lhs_root] = st.lineno
                continue

            # Also detect in-loop `if (score > best_score)` gating on derived test-tainted metric
            if predict_test_line is not None and test_tainted_vars and re.match(r"^\s*if\s*\(", st.text, re.IGNORECASE):
                if _R_GEO_TEST_IF_RE.search(st.text):
                    continue
                for _, cond_str in _extract_r_call_args(st.text, _R_IF_COND_RE):
                    if _R_HPO_VAL_OOB_RE.search(cond_str):
                        continue
                    cond_toks = set(_R_IDENT_TOK_RE.findall(cond_str)) | set(_R_DF_COL_TOK_RE.findall(cond_str))
                    if (
                        (cond_toks & test_tainted_vars)
                        and not (cond_toks & val_tainted_vars)
                        and re.search(r"[<>]=?", cond_str)
                        and any(_BEST_GEO_METRIC_VAR_RE.search(t) for t in cond_toks)
                    ):
                        if st.lineno not in emitted_lines:
                            emitted_lines.add(st.lineno)
                            alerts.append(
                                Alert(
                                    rule_id="GEO-003",
                                    domain=DOMAIN_NAME,
                                    module=MODULE_NAME,
                                    severity="CRITICAL",
                                    priority="P0",
                                    title="R hyperparameter search loop selects model directly on held-out test metric",
                                    message=(
                                        f"R `for` loop starting at {doc.format_location(loop_stmts[0].lineno)} fits "
                                        f"`{fit_model_name}()`, predicts on held-out test data at "
                                        f"{doc.format_location(predict_test_line)}, and gates best-model selection "
                                        f"at {doc.format_location(st.lineno)} without a validation split."
                                    ),
                                    file=doc.path,
                                    location=doc.format_location(st.lineno),
                                    evidence={
                                        "language": "r",
                                        "pattern": "r_hpo_loop_test_selection",
                                        "model_fit": fit_model_name,
                                        "loop_line": loop_stmts[0].lineno,
                                        "predict_test_line": predict_test_line,
                                    },
                                )
                            )
                        break

        if reassigns_test_data or predict_test_line is None or not test_score_vectors:
            continue

        # Scan statements after the loop for `which.max(...)` / `which.min(...)` on stored test-score vector
        for post_st in stmts[end_idx:]:
            for sel_fn, sel_arg in _extract_r_call_args(post_st.text, _R_WHICH_OPT_CALL_RE):
                if _R_HPO_VAL_OOB_RE.search(sel_arg):
                    continue
                df_col_toks = _R_DF_COL_TOK_RE.findall(sel_arg)
                if any(tok in val_score_vectors for tok in df_col_toks):
                    continue
                matched_vec: str | None = None
                for tok in df_col_toks:
                    if tok in test_score_vectors:
                        matched_vec = tok
                        break
                if matched_vec is None:
                    plain_toks = _R_IDENT_TOK_RE.findall(sel_arg)
                    if any(tok in val_score_vectors for tok in plain_toks):
                        continue
                    for tok in plain_toks:
                        if tok in test_score_vectors:
                            matched_vec = tok
                            break
                if matched_vec is not None and post_st.lineno not in emitted_lines:
                    emitted_lines.add(post_st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="GEO-003",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="R hyperparameter tuning selects optimal model on held-out test-set scores",
                            message=(
                                f"R `{sel_fn}()` at {doc.format_location(post_st.lineno)} selects optimal "
                                f"hyperparameters from `{matched_vec}` populated by `{fit_model_name}()` "
                                f"predictions on held-out test data inside the `for` loop at "
                                f"{doc.format_location(loop_stmts[0].lineno)} (predict at "
                                f"{doc.format_location(predict_test_line)}), causing direct test-set HPO leakage."
                            ),
                            file=doc.path,
                            location=doc.format_location(post_st.lineno),
                            evidence={
                                "language": "r",
                                "pattern": "r_hpo_loop_test_selection",
                                "selector": sel_fn,
                                "score_var": matched_vec,
                                "model_fit": fit_model_name,
                                "loop_line": loop_stmts[0].lineno,
                                "predict_test_line": predict_test_line,
                                "score_store_line": test_score_vectors[matched_vec],
                            },
                        )
                    )
                    break

    return alerts


def check_geo003_r(doc: CodeDocument) -> list[Alert]:
    """GEO-003 R check: test-set early stopping, val=test aliasing, test-gated checkpointing & bare-loop HPO."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    alerts: list[Alert] = []
    for st in stmts:
        if _R_GEO_VAL_EQ_TEST_RE.search(st.text):
            alerts.append(
                Alert(
                    rule_id="GEO-003",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Validation split aliased directly to test split in R",
                    message=f"R validation object assigned from held-out test data at {doc.format_location(st.lineno)}.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "pattern": "val_equals_test_alias"},
                )
            )
        elif _R_GEO_WATCHLIST_RE.search(st.text) and re.search(r"validation_data|early_stopping_rounds", st.text, re.I):
            alerts.append(
                Alert(
                    rule_id="GEO-003",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Test set passed to R early stopping / validation monitoring",
                    message=f"Held-out test set passed to validation monitoring at {doc.format_location(st.lineno)}.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "pattern": "eval_set_test_leakage"},
                )
            )
        elif st.in_any_loop and _R_GEO_TEST_IF_RE.search(st.text):
            alerts.append(
                Alert(
                    rule_id="GEO-003",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Test-set metric gates R model checkpointing / early stopping",
                    message=f"R loop conditional at {doc.format_location(st.lineno)} selects best model on a held-out test metric.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "pattern": "loop_test_metric_gating"},
                )
            )
    alerts.extend(_check_geo003_r_hpo_loops(doc, stmts))
    return alerts


_M_VAL_EQ_TEST_RE = re.compile(
    r"^\s*(?:XVal|YVal|X_?val|y_?val|valData|val_?(?:data|tbl|ts|ds|set)|TVal)\s*=\s*"
    r"(?:XTest|YTest|X_?test|y_?test|testData|test_?(?:data|tbl|ts|ds|set)|TTest)\b",
    re.IGNORECASE,
)
_M_VALDATA_TEST_RE = re.compile(
    r"['\"]ValidationData['\"]\s*,\s*(?:\{[^}]*(?:XTest|YTest|X_?test|y_?test|testData|test_?data|dataTest)[^}]*\}|"
    r"(?:testData|test_?data|testTbl|dsTest|imdsTest|dataTest|XTest)\b)",
    re.IGNORECASE,
)
_M_TEST_IF_RE = re.compile(
    r"^\s*if\b[^;]*(?:"
    r"\b(?:test_?(?:rmse|mae|mse|nse|kge|r2|loss|err|score)|te_?(?:rmse|mae|nse|kge|r2|loss)|rmse_?test|nse_?test|mae_?test)\b[^;]*[<>]=?[^;]*\b(?:best_?\w*|min_?\w*|max_?\w*)\b|"
    r"\b(?:best_?\w*|min_?\w*|max_?\w*)\b[^;]*[<>]=?[^;]*\b(?:test_?(?:rmse|mae|mse|nse|kge|r2|loss|err|score)|te_?(?:rmse|mae|nse|kge|r2|loss)|rmse_?test|nse_?test|mae_?test)\b"
    r")",
    re.IGNORECASE,
)


def check_geo003_matlab(doc: CodeDocument) -> list[Alert]:
    """GEO-003 MATLAB check: ValidationData using XTest/testData, val=test aliasing, and test-gated checkpoints."""
    if doc.language != "matlab":
        return []
    stmts = _parse_matlab_statements(doc.source)
    alerts: list[Alert] = []
    for st in stmts:
        if _M_VAL_EQ_TEST_RE.search(st.text):
            alerts.append(
                Alert(
                    rule_id="GEO-003",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Validation split aliased directly to test split in MATLAB",
                    message=f"MATLAB validation variable assigned from test split at {doc.format_location(st.lineno)}.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "matlab", "pattern": "val_equals_test_alias"},
                )
            )
        elif _M_VALDATA_TEST_RE.search(st.text):
            alerts.append(
                Alert(
                    rule_id="GEO-003",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Test set passed as `ValidationData` in MATLAB trainingOptions",
                    message=f"Held-out test set passed to `ValidationData` at {doc.format_location(st.lineno)}.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "matlab", "pattern": "eval_set_test_leakage"},
                )
            )
        elif st.in_any_loop and _M_TEST_IF_RE.search(st.text):
            alerts.append(
                Alert(
                    rule_id="GEO-003",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Test-set metric gates MATLAB checkpointing / best-model selection",
                    message=f"MATLAB loop conditional at {doc.format_location(st.lineno)} gates best-model selection on a test metric.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "matlab", "pattern": "loop_test_metric_gating"},
                )
            )
    return alerts


def check_geo003_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "python":
        return check_geo003_python(doc)
    if doc.language == "r":
        return check_geo003_r(doc)
    if doc.language == "matlab":
        return check_geo003_matlab(doc)
    return []
