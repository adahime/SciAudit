"""Modular domain submodule `materials_chem.mat003_eval` (SciAudit v1.0)."""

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
    is_boolean_or_filter_expr as _is_boolean_or_filter_expr,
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
    _collect_names,
    _collect_names_and_attrs,
    _direct_calls_in_stmt,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _walk_live_nodes,
    ast,
    re,
)
from .mat001_splits import (
    _extract_assign_targets,
)
from .mat002_presplit import (
    _TEST_NAME_TOKEN_RE,
    _TRAIN_NAME_TOKEN_RE,
    _VAL_NAME_TOKEN_RE,
)


# =============================================================================
# 4. MAT-003: Test-Set Early Stopping / Checkpoint & Hyperparameter Selection
# =============================================================================

_VAL_ALIAS_RE = re.compile(
    r"^(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|dataset|ds|set|files?|paths?|"
    r"split|loader|dl|dataloader|idx|indices|labels?|targets?|ids?|smiles|mols|graphs?)|"
    r"valid_?(?:x|y|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader|idx|indices|labels?|targets?|ids?)|"
    r"dev_?(?:x|y|df|data|dataset|set|loader|labels?|targets?|ids?))$",
    re.IGNORECASE,
)

_TEST_ALIAS_RE = re.compile(
    r"^(?:x_?test|y_?test|x_?te|y_?te|test_?(?:x|y|df|data|dataset|ds|set|files?|paths?|"
    r"split|loader|dl|dataloader|idx|indices|smiles|mols|graphs?)|"
    r"holdout_?(?:x|y|df|data|dataset|set|loader|files?)|"
    r"external_?(?:x|y|df|data|dataset|set|loader|files?))$",
    re.IGNORECASE,
)

_BEST_METRIC_VAR_RE = re.compile(
    r"(?:^|_)(?:best_?(?:test_?)?(?:mae|rmse|mse|r2|r2_score|loss|err|error|score|auc|auroc|"
    r"acc|accuracy|f1|metric|model|params|param|lr|hp|hyperparams?|config|weights|state|"
    r"ckpt|checkpoint|epoch|val|perf)|min_?(?:test_?)?(?:mae|rmse|mse|loss|err|error)|"
    r"max_?(?:test_?)?(?:r2|auc|acc|f1|score)|opt_?(?:params|lr|model|epoch|config))(?:$|_)",
    re.IGNORECASE,
)

_CKPT_SAVE_FUNCS: frozenset[str] = frozenset(
    {
        "save",
        "save_weights",
        "save_model",
        "save_checkpoint",
        "dump",
        "deepcopy",
        "state_dict",
        "clone",
    }
)

_EVAL_SET_KEYWORDS: frozenset[str] = frozenset(
    {
        "eval_set",
        "validation_data",
        "valid_sets",
        "eval_data",
        "val_dataloaders",
        "val_loader",
        "valid_loader",
        "eval_dataset",
        "eval_datasets",
    }
)


def check_mat003_code(doc: CodeDocument) -> list[Alert]:
    """MAT-003 Code AST check: test-set early stopping, checkpointing, LR schedule, or HP tuning."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit(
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
                rule_id="MAT-003",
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
    ) -> None:
        def _expr_test_hits(expr: ast.AST) -> list[str]:
            hits: list[str] = []
            stack: list[ast.AST] = [expr]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _get_call_name(sub) == "len":
                    continue
                if isinstance(sub, ast.Name):
                    n = sub.id
                    if re.search(r"(?:train.*test|test.*train)", n, re.I):
                        continue
                    if n in test_tainted:
                        hits.append(n)
                    elif (
                        _TEST_NAME_TOKEN_RE.search(n)
                        and n not in train_tainted
                        and n not in val_tainted
                        and not _BEST_METRIC_VAR_RE.search(n)
                    ):
                        hits.append(n)
                    elif re.search(r"best_?test_?(?:mae|rmse|mse|r2|loss|auc|acc|f1|score|err)", n, re.I):
                        hits.append(n)
                stack.extend(ast.iter_child_nodes(sub))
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
                    )
                    continue
                if _is_constant_true(stmt.test):
                    _analyze_block(
                        stmt.body,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        in_loop=in_loop,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_test = dict(test_tainted)
                fn_val = set(val_tainted)
                fn_train = set(train_tainted)
                for arg in stmt.args.args:
                    aname = arg.arg
                    if _TEST_NAME_TOKEN_RE.search(aname):
                        fn_test[aname] = f"arg:{aname}"
                    elif _TRAIN_NAME_TOKEN_RE.search(aname):
                        fn_train.add(aname)
                    elif _VAL_NAME_TOKEN_RE.search(aname):
                        fn_val.add(aname)

                # Detect Optuna / hyperopt objective(trial) evaluating on X_test / test_loader.
                # Require genuine HPO context when only generic `params`/`space` arg names appear
                # (avoiding false alarms on JAX/GNN helper functions like `def single_graph(params, ...)`).
                has_trial_arg = any(a.arg == "trial" for a in stmt.args.args)
                has_params_arg = any(a.arg in ("params", "space") for a in stmt.args.args)
                has_hpo_name = any(k in stmt.name.lower() for k in ("objective", "optuna", "tune_hp", "hpo_"))
                has_hpo_lib_ctx = bool(
                    re.search(r"\b(?:optuna|hyperopt|fmin|skopt|gp_minimize|bayes_opt|ray\.tune|create_study|study\.optimize|Trials)\b", doc.source)
                )
                is_hpo_obj = has_trial_arg or has_hpo_name or (has_params_arg and has_hpo_lib_ctx)
                if is_hpo_obj:
                    _scalar_test_re = re.compile(
                        r"^(?:len|n|num|cnt|count|size|shape|dim|idx|index|indices|ratio|frac|split|batch)_?test"
                        r"|^test_?(?:len|length|size|count|cnt|num|ratio|frac|dim|shape|idx|indices|ids|start|end)$",
                        re.IGNORECASE,
                    )
                    fn_live = _walk_live_nodes(stmt)
                    fn_test_vars: set[str] = set()
                    for sub in fn_live:
                        if isinstance(sub, ast.Name):
                            if _scalar_test_re.search(sub.id):
                                continue
                            if sub.id in fn_test or (
                                _TEST_NAME_TOKEN_RE.search(sub.id)
                                and sub.id not in fn_val
                                and sub.id not in fn_train
                            ):
                                fn_test_vars.add(sub.id)
                    if fn_test_vars:
                        _emit(
                            "Test set evaluated inside hyperparameter optimization objective",
                            f"Hyperparameter objective `{stmt.name}()` at {doc.format_location(stmt.lineno)} "
                            f"references test-set variable(s) {', '.join(sorted(fn_test_vars))}, "
                            "leaking test labels into model selection.",
                            stmt.lineno,
                            {
                                "pattern": "hpo_objective_test_leakage",
                                "function": stmt.name,
                                "test_vars": sorted(fn_test_vars),
                            },
                        )

                _analyze_block(
                    stmt.body,
                    test_tainted=fn_test,
                    val_tainted=fn_val,
                    train_tainted=fn_train,
                    in_loop=False,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    in_loop=False,
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            # --- Assignments & taint propagation ---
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
                # 1. Direct `val = test` aliasing
                if (
                    len(raw_targets) == 1
                    and isinstance(raw_targets[0], ast.Name)
                    and not _is_boolean_or_filter_expr(assign_value)
                ):
                    tname = raw_targets[0].id
                    src_names = _collect_names(assign_value)
                    ctor_name = (
                        assign_value.func.id
                        if isinstance(assign_value, ast.Call)
                        and isinstance(assign_value.func, ast.Name)
                        and re.match(r"^[A-Z][a-z]+[A-Z][A-Za-z0-9]*$", assign_value.func.id)
                        else ""
                    )
                    if _VAL_ALIAS_RE.match(tname) and not (
                        tname.lower() == "valid" and not isinstance(assign_value, (ast.Name, ast.Subscript))
                    ):
                        direct_te = [
                            n
                            for n in src_names
                            if n != ctor_name
                            and (
                                n in test_tainted
                                or (not re.match(r"^[A-Z][a-z]+[A-Z][A-Za-z0-9]*$", n) and _TEST_ALIAS_RE.match(n))
                            )
                        ]
                        if direct_te and not any(_TRAIN_NAME_TOKEN_RE.search(n) for n in src_names):
                            test_tainted[tname] = f"alias_of:{direct_te[0]}"
                            val_tainted.discard(tname)
                            _emit(
                                "Validation split aliased directly to test split",
                                f"Validation variable `{tname}` is assigned directly from test variable "
                                f"`{direct_te[0]}` at {doc.format_location(lineno)}, collapsing validation and test.",
                                lineno,
                                {
                                    "pattern": "val_equals_test_alias",
                                    "target": tname,
                                    "source": direct_te[0],
                                },
                            )
                elif (
                    len(raw_targets) == 1
                    and isinstance(raw_targets[0], (ast.Tuple, ast.List))
                    and isinstance(assign_value, (ast.Tuple, ast.List))
                ):
                    for t_elt, v_elt in zip(raw_targets[0].elts, assign_value.elts):
                        if isinstance(t_elt, ast.Name) and _VAL_ALIAS_RE.match(t_elt.id):
                            v_names = _collect_names(v_elt)
                            v_ctor = (
                                v_elt.func.id
                                if isinstance(v_elt, ast.Call)
                                and isinstance(v_elt.func, ast.Name)
                                and re.match(r"^[A-Z][a-z]+[A-Z][A-Za-z0-9]*$", v_elt.func.id)
                                else ""
                            )
                            direct_te = [
                                n
                                for n in v_names
                                if n != v_ctor and (n in test_tainted or _TEST_ALIAS_RE.match(n))
                            ]
                            if direct_te:
                                test_tainted[t_elt.id] = f"alias_of:{direct_te[0]}"
                                val_tainted.discard(t_elt.id)
                                _emit(
                                    "Validation split aliased directly to test split",
                                    f"Validation variable `{t_elt.id}` is unpacked directly from test variable "
                                    f"`{direct_te[0]}` at {doc.format_location(lineno)}.",
                                    lineno,
                                    {
                                        "pattern": "val_equals_test_alias",
                                        "target": t_elt.id,
                                        "source": direct_te[0],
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
                                elif _VAL_ALIAS_RE.match(elt.id) or _VAL_NAME_TOKEN_RE.search(elt.id):
                                    val_tainted.add(elt.id)
                                    test_tainted.pop(elt.id, None)
                                else:
                                    test_tainted[elt.id] = f"train_test_split@{lineno}"
                                    val_tainted.discard(elt.id)
                    elif cname in ("random_split", "train_valid_test_split") and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        is_split_call = True
                        elts = raw_targets[0].elts
                        if len(elts) == 2 and isinstance(elts[0], ast.Name) and isinstance(elts[1], ast.Name):
                            train_tainted.add(elts[0].id)
                            if _VAL_NAME_TOKEN_RE.search(elts[1].id):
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

                # 3. Propagate test/val/train taint cleanly (resetting reused vars like `loss`!)
                # IMPORTANT: do NOT taint trained model objects (e.g. `m = Model().fit(X_train, y_train)`
                # or `m = train_gnn(X_train, y_train)`) as `train_tainted`, otherwise `m.predict(X_test)`
                # would see `m` in `train_tainted` and suppress test-taint propagation!
                if not is_split_call:
                    rhs_names = _collect_names(assign_value)
                    rhs_te = _expr_test_hits(assign_value)
                    rhs_tr = any(n in train_tainted or _TRAIN_NAME_TOKEN_RE.search(n) for n in rhs_names)
                    rhs_va = any(n in val_tainted or _VAL_NAME_TOKEN_RE.search(n) for n in rhs_names)
                    is_model_fit_or_train = isinstance(assign_value, ast.Call) and (
                        _get_call_name(assign_value) == "fit"
                        or any(k in _get_call_name(assign_value).lower() for k in ("train_", "fit_", "build_model", "create_model"))
                    )

                    if rhs_te and not rhs_va:
                        for tname in assign_targets:
                            if not _VAL_NAME_TOKEN_RE.search(tname) and not _TRAIN_NAME_TOKEN_RE.search(tname):
                                test_tainted[tname] = f"derived:{rhs_te[0]}"
                    elif rhs_va and not rhs_te:
                        for tname in assign_targets:
                            test_tainted.pop(tname, None)
                            val_tainted.add(tname)
                    elif rhs_tr and not rhs_te and not is_model_fit_or_train:
                        for tname in assign_targets:
                            test_tainted.pop(tname, None)
                            train_tainted.add(tname)

            # --- Direct calls in statement ---
            for call in _direct_calls_in_stmt(stmt):
                cname = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)

                # (a) eval_set / validation_data / valid_sets / val_loader receiving test-tainted data
                for kw in call.keywords:
                    if kw.arg in _EVAL_SET_KEYWORDS:
                        if kw.arg in ("eval_dataset", "eval_datasets", "eval_data") and cname.lower() in (
                            "evaluate", "eval", "test", "predict", "score", "infer", "inference"
                        ):
                            continue
                        te_hits = _expr_test_hits(kw.value)
                        if te_hits:
                            _emit(
                                "Test set passed into early stopping / validation monitoring",
                                f"Keyword `{kw.arg}` in `{cname}()` at {doc.format_location(cline)} "
                                f"receives test-tainted variable(s) {', '.join(te_hits)}, leaking test "
                                "performance into early stopping or epoch selection.",
                                cline,
                                {
                                    "pattern": "eval_set_test_leakage",
                                    "func": cname,
                                    "keyword": kw.arg,
                                    "test_vars": te_hits,
                                },
                            )

                # (b) PyTorch Lightning `trainer.fit(model, train_loader, test_loader)` positional 3rd arg
                if cname == "fit" and isinstance(call.func, ast.Attribute) and len(call.args) >= 3:
                    recv_low = _get_full_attr_name(call.func.value).lower()
                    if "trainer" in recv_low:
                        te_hits = _expr_test_hits(call.args[2])
                        if te_hits:
                            _emit(
                                "Test DataLoader passed as validation loader to trainer.fit()",
                                f"`{recv_low}.fit()` receives test-tainted loader {', '.join(te_hits)} "
                                f"as its validation argument at {doc.format_location(cline)}.",
                                cline,
                                {
                                    "pattern": "trainer_val_loader_test_leakage",
                                    "receiver": recv_low,
                                    "test_vars": te_hits,
                                },
                            )

                # (c) EarlyStopping(...) / early_stopping(test_mae, model)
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
                            f"`{cname}()` at {doc.format_location(cline)} receives test-tainted "
                            f"metric(s) {', '.join(es_hits)}.",
                            cline,
                            {
                                "pattern": "early_stopping_test_metric",
                                "func": cname,
                                "test_vars": es_hits,
                            },
                        )

                # (d) LR scheduler (ReduceLROnPlateau) stepped on test metric: `scheduler.step(test_mae)`
                if cname == "step" and isinstance(call.func, ast.Attribute) and call.args:
                    recv_low = _get_full_attr_name(call.func.value).lower()
                    if any(k in recv_low for k in ("sched", "lr_", "plateau")):
                        te_hits = _expr_test_hits(call.args[0])
                        if te_hits:
                            _emit(
                                "Learning-rate scheduler stepped on test-set metric",
                                f"`{recv_low}.step()` at {doc.format_location(cline)} uses test-tainted "
                                f"metric {', '.join(te_hits)}, leaking held-out test feedback into training.",
                                cline,
                                {
                                    "pattern": "lr_scheduler_test_leakage",
                                    "receiver": recv_low,
                                    "test_vars": te_hits,
                                },
                            )

                # (e) GridSearchCV / RandomizedSearchCV / BayesSearchCV fitted on test data
                if cname == "fit" and isinstance(call.func, ast.Attribute):
                    recv_low = _get_full_attr_name(call.func.value).lower()
                    if any(k in recv_low for k in ("grid", "random_search", "rand_search", "search", "tuner", "bayes", "hyperopt")):
                        te_hits = []
                        for a in call.args:
                            te_hits.extend(_expr_test_hits(a))
                        te_hits = sorted(set(te_hits))
                        if te_hits:
                            _emit(
                                "Hyperparameter search fitted directly on test data",
                                f"`{recv_low}.fit()` at {doc.format_location(cline)} receives test-tainted "
                                f"variable(s) {', '.join(te_hits)}.",
                                cline,
                                {
                                    "pattern": "grid_search_test_leakage",
                                    "receiver": recv_low,
                                    "test_vars": te_hits,
                                },
                            )

            # --- Compound statements ---
            if isinstance(stmt, (ast.For, ast.While)):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=True,
                )
            elif isinstance(stmt, ast.If):
                # Inside training/HP loop: test-tainted metric in `if` CONDITION gating save / best / patience / break!
                # CRITICAL: Inspecting ONLY `stmt.test` guarantees that clean code doing
                #   `if val_mae < best_val_mae: best_test_mae = test_mae; torch.save(...)`
                # produces ZERO false positives!
                if in_loop:
                    cond_te = _expr_test_hits(stmt.test)
                    if cond_te:
                        cond_names = _collect_names(stmt.test)
                        # Make sure condition isn't solely checking a clean val variable
                        cond_has_order = any(
                            isinstance(n, ast.Compare)
                            and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in n.ops)
                            for n in ast.walk(stmt.test)
                        )
                        cond_has_best = any(_BEST_METRIC_VAR_RE.search(n) for n in cond_names)
                        body_mod = ast.Module(body=stmt.body, type_ignores=[])
                        body_names = _collect_names_and_attrs(body_mod)
                        body_has_break = any(isinstance(n, ast.Break) for n in ast.walk(body_mod))
                        body_gates_selection = (
                            body_has_break
                            or any(
                                n in _CKPT_SAVE_FUNCS
                                or _BEST_METRIC_VAR_RE.search(n)
                                or "patience" in n.lower()
                                or "counter" in n.lower()
                                for n in body_names
                            )
                        )
                        if cond_has_best or (cond_has_order and body_gates_selection):
                            _emit(
                                "Test-set metric gates checkpointing, early stopping, or model selection",
                                f"Loop conditional at {doc.format_location(lineno)} compares test-tainted "
                                f"metric(s) {', '.join(cond_te)} to gate checkpoint saving, early stopping, "
                                "or best-model/hyperparameter selection.",
                                lineno,
                                {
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
                )
                _analyze_block(
                    stmt.orelse,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=in_loop,
                )
            elif isinstance(stmt, ast.With):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=in_loop,
                )
            elif isinstance(stmt, ast.Try):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=in_loop,
                )
                for h in stmt.handlers:
                    _analyze_block(
                        h.body,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        in_loop=in_loop,
                    )
                _analyze_block(
                    stmt.finalbody,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    in_loop=in_loop,
                )

            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break

    _analyze_block(
        tree.body,
        test_tainted={},
        val_tainted=set(),
        train_tainted=set(),
        in_loop=False,
    )

    return alerts
