"""Modular domain submodule `physics_compmath.phy002_pinn` (SciAudit v1.0)."""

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
    split_single_table as _ast_split_single_table,
    stem_key as _ast_stem_key,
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
    Sequence,
    _ALL_SPLIT_FUNCS,
    _collect_attrs,
    _collect_names,
    _collect_names_and_attrs,
    _collect_names_outside_slices,
    _direct_calls_in_stmt,
    _eval_real_literal,
    _extract_assign_target_labels,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _get_self_attr_key,
    _is_constant_false,
    _is_constant_true,
    _is_inside_pipeline,
    _walk_live_nodes,
    ast,
    dataclass,
    re,
)

from .phy002_helpers import (
    _PHYS_TEST_VAR_RE,
    _PHYS_TEST_EXCLUDE_RE,
    _PHYS_VAL_VAR_RE,
    _PHYS_TRAIN_VAR_RE,
    _VAL_ALIAS_TARGET_RE,
    _TEST_ALIAS_SOURCE_RE,
    _EVAL_SPLIT_CALL_NAME_RE,
    _SPLIT_KW_NAMES,
    _TEST_SPLIT_LITERALS,
    _VAL_SPLIT_LITERALS,
    _TRAIN_SPLIT_LITERALS,
    _EXPLICIT_CKPT_SAVE_CALLS,
    _SAVE_CALLS,
    _NON_CKPT_SAVE_RECEIVERS,
    _CKPT_SAVE_RECEIVERS,
    _CKPT_ARG_HINT_RE,
    _IS_BEST_VAR_RE,
    _IS_BEST_KW_RE,
    _BEST_MODEL_TARGET_RE,
    _PINN_LOSS_WEIGHT_RE,
    _BEST_SCALAR_TARGET_RE,
    _BEST_SCALAR_DISQUALIFY_RE,
    _MAX_MIN_FUNCS,
    _SCHEDULER_OBJ_RE,
    _EARLY_STOP_CALL_RE,
    _TRAIN_CALL_RE,
    _NON_METRIC_COND_VAR_RE,
    _DICT_KEY_LOOP_VAR_RE,
    _call_eval_split,
    _NON_DATA_SUBSCRIPT_BASE_RE,
    _expr_has_split_subscript,
    _is_string_format_expr,
    _expr_refs_train,
    _expr_refs_val,
    _expr_refs_test,
    _is_ckpt_save_call,
    _is_best_scalar_target,
    _non_best_test_refs,
    _cond_is_numeric_metric_cmp,
    _stmts_have_training_activity,
    _body_does_model_or_weight_selection,
    _PHYS_STATEFUL_PREPROCS,
    _SVD_FUNCS,
    _BG_SUB_FUNCS,
    _FIT_GUARD_VAR_RE,
    _call_is_per_sample_axis,
    _is_global_stat_call,
    _detect_manual_global_physics_norm,
    _PresplitCallableLeak,
    _scan_callable_for_presplit_phys_leak,
    _collect_presplit_callables,
    _call_site_is_train_scoped,
    _INVERSE_SCRIPT_CTX_RE,
    _INVERSE_EXEMPT_RE,
    _NOISE_PRESENT_RE,
    _DIFF_GRID_OR_OP_RE,
    _FORWARD_OP_NAME_RE,
    _TRUE_STATE_VAR_RE,
    _INVERSE_SOLVER_NAME_RE,
    _check_narrow_inverse_crime,
)


def _phy002_handle_assign(
    stmt: ast.stmt,
    lineno: int,
    *,
    doc: CodeDocument,
    _emit: Any,
    parent_map: dict[ast.AST, ast.AST],
    presplit_callables: dict[str, Any],
    test_tainted: dict[str, str],
    val_tainted: set[str],
    train_tainted: set[str],
    test_best_flags: set[str],
    preprocessors: dict[str, str],
    presplit_vars: dict[str, tuple[str, int]],
    global_stat_vars: dict[str, tuple[str, int]],
    split_seen_line: int | None,
    in_loop: bool,
    in_train_epoch_loop: bool,
    in_val_gated_if: bool,
    in_dict_key_loop: bool,
    scope_id: int,
) -> tuple[list[str], int | None]:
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
        # Part A1: `val = test` / `u_val = u_test` / `val_loader = test_loader` aliasing
        def _check_val_alias(tgt_name: str, rhs: ast.expr) -> None:
            if _is_string_format_expr(rhs):
                return
            src_names = _collect_names_outside_slices(rhs)
            if _expr_refs_train(rhs, train_tainted):
                return
            src_te = [
                n
                for n in src_names
                if not _PHYS_TEST_EXCLUDE_RE.match(n)
                and (n in test_tainted or _TEST_ALIAS_SOURCE_RE.match(n))
            ]
            if _expr_has_split_subscript(rhs, "test"):
                src_te.append("data['test']")
            if not src_te:
                return
            if tgt_name.lower() == "val":
                if in_dict_key_loop:
                    return
                is_direct = (
                    (isinstance(rhs, ast.Name) and (rhs.id in test_tainted or bool(_TEST_ALIAS_SOURCE_RE.match(rhs.id))))
                    or _expr_has_split_subscript(rhs, "test")
                )
                if not is_direct:
                    return
            test_tainted[tgt_name] = f"alias_of:{src_te[0]}"
            val_tainted.discard(tgt_name)
            _emit(
                "CRITICAL",
                "P0",
                "Validation split aliased directly to test split (`val = test`)",
                (
                    f"Validation variable `{tgt_name}` is assigned directly from test split "
                    f"`{src_te[0]}` at {doc.format_location(lineno)}, collapsing validation and test."
                ),
                lineno,
                {"pattern": "val_equals_test_alias", "target": tgt_name, "source": src_te[0]},
            )

        if len(raw_targets) == 1 and isinstance(raw_targets[0], ast.Name):
            if _VAL_ALIAS_TARGET_RE.match(raw_targets[0].id):
                _check_val_alias(raw_targets[0].id, assign_value)
        elif (
            len(raw_targets) == 1
            and isinstance(raw_targets[0], (ast.Tuple, ast.List))
            and isinstance(assign_value, (ast.Tuple, ast.List))
        ):
            for te_n, ve_n in zip(raw_targets[0].elts, assign_value.elts):
                if isinstance(te_n, ast.Name) and _VAL_ALIAS_TARGET_RE.match(te_n.id):
                    _check_val_alias(te_n.id, ve_n)

        # Part B1: Manual train/test slicing of a pre-split normalized/SVD variable (`u_train = u_norm[:n]; u_test = u_norm[n:]`)
        if any(_PHYS_TRAIN_VAR_RE.search(t) or _PHYS_TEST_VAR_RE.search(t) for t in assign_targets):
            has_slice = any(isinstance(sub, ast.Slice) for sub in ast.walk(assign_value))
            if has_slice:
                rhs_names = _collect_names_outside_slices(assign_value)
                for pv in sorted(rhs_names & set(presplit_vars.keys())):
                    mech, pline = presplit_vars[pv]
                    _emit(
                        "CRITICAL",
                        "P0",
                        f"Pre-split physics preprocessing (`{mech}`) leaks into train/test slice",
                        (
                            f"Globally processed `{pv}` (from `{mech}` at {doc.format_location(pline)}) "
                            f"is sliced into `{', '.join(assign_targets)}` at {doc.format_location(lineno)}, "
                            "leaking test statistics/modes into training."
                        ),
                        lineno,
                        {"pattern": "presplit_physics_preprocessing", "mechanism": mech, "var": pv, "fit_line": pline},
                    )
                if split_seen_line is None:
                    split_seen_line = lineno

        # Part B2: Track preprocessors, global stats, SVD/POD, background norm, Dataset.__init__
        if isinstance(assign_value, ast.Call):
            vc = _get_call_name(assign_value)
            if vc in _PHYS_STATEFUL_PREPROCS and not _is_inside_pipeline(parent_map, assign_value):
                for t in assign_targets:
                    preprocessors[t] = vc
            elif vc in presplit_callables and split_seen_line is None and not in_loop and not _call_site_is_train_scoped(assign_value, train_tainted):
                fc = presplit_callables[vc]
                for t in assign_targets:
                    presplit_vars[t] = (f"{fc.name}.__init__ ({fc.mechanism})" if fc.kind == "class" else f"{fc.name}() ({fc.mechanism})", lineno)
            elif vc in _SVD_FUNCS and split_seen_line is None and not in_loop and assign_value.args:
                a0 = assign_value.args[0]
                if not _expr_refs_train(a0, train_tainted):
                    for t in assign_targets:
                        presplit_vars[t] = (f"SVD/POD ({vc})", lineno)
                    for base_n in _collect_names(a0):
                        if not _PHYS_TRAIN_VAR_RE.search(base_n):
                            presplit_vars.setdefault(base_n, (f"SVD/POD ({vc})", lineno))
            elif vc in _BG_SUB_FUNCS and split_seen_line is None and not in_loop and assign_value.args:
                if not _expr_refs_train(assign_value.args[0], train_tainted):
                    for t in assign_targets:
                        presplit_vars[t] = (vc, lineno)
            elif split_seen_line is None and not in_loop:
                if _is_global_stat_call(assign_value, frozenset({"mean", "nanmean"})) and not _expr_refs_train(assign_value, train_tainted):
                    for t in assign_targets:
                        global_stat_vars[t] = ("mean", lineno)
                elif _is_global_stat_call(assign_value, frozenset({"median", "nanmedian"})) and not _expr_refs_train(assign_value, train_tainted):
                    for t in assign_targets:
                        global_stat_vars[t] = ("median", lineno)
                elif _is_global_stat_call(assign_value, frozenset({"std", "nanstd"})) and not _expr_refs_train(assign_value, train_tainted):
                    for t in assign_targets:
                        global_stat_vars[t] = ("std", lineno)
                elif _is_global_stat_call(assign_value, frozenset({"min", "nanmin"})) and not _expr_refs_train(assign_value, train_tainted):
                    for t in assign_targets:
                        global_stat_vars[t] = ("min", lineno)
                elif _is_global_stat_call(assign_value, frozenset({"max", "nanmax"})) and not _expr_refs_train(assign_value, train_tainted):
                    for t in assign_targets:
                        global_stat_vars[t] = ("max", lineno)

        # Track `range = u_max - u_min` for two-step min-max
        if isinstance(assign_value, ast.BinOp) and isinstance(assign_value.op, ast.Sub) and split_seen_line is None:
            rnames = _collect_names(assign_value)
            if any(global_stat_vars.get(n, ("", 0))[0] == "max" for n in rnames) and any(
                global_stat_vars.get(n, ("", 0))[0] == "min" for n in rnames
            ):
                for t in assign_targets:
                    global_stat_vars[t] = ("range", lineno)

        # Track manual global scaling / background subtraction before split
        if split_seen_line is None and not in_loop:
            is_mn, mech, used_names = _detect_manual_global_physics_norm(assign_value, global_stat_vars)
            if is_mn and not any(_PHYS_TRAIN_VAR_RE.search(n) or n in train_tainted for n in used_names):
                for t in assign_targets:
                    presplit_vars[t] = (mech, lineno)

        # Propagate `presplit_vars` through projections/wrappers (`coeffs = U @ Vh`, `ds = TensorDataset(u_norm, y)`)
        if split_seen_line is None and presplit_vars:
            rhs_n = _collect_names(assign_value)
            for pv in rhs_n & set(presplit_vars.keys()):
                for t in assign_targets:
                    if not _PHYS_TRAIN_VAR_RE.search(t) and not _PHYS_TEST_VAR_RE.search(t):
                        presplit_vars.setdefault(t, presplit_vars[pv])
                break

        # Part A2: Pure best-epoch test error cherry-picking via `best_test_l2 = min(best_test_l2, test_l2)`
        if (
            in_train_epoch_loop
            and not in_val_gated_if
            and isinstance(assign_value, ast.Call)
            and _get_call_name(assign_value) in _MAX_MIN_FUNCS
        ):
            t_labels = _extract_assign_target_labels(raw_targets)
            best_tgts = [t for t in t_labels if _is_best_scalar_target(t)]
            if best_tgts:
                if not _expr_refs_val(assign_value, val_tainted, test_tainted, ignore_slice_bounds=True) and not _expr_refs_train(assign_value, train_tainted):
                    nb_te = _non_best_test_refs(
                        assign_value,
                        test_tainted,
                        train_tainted,
                        val_tainted,
                        test_best_flags,
                        exclude_targets=set(best_tgts),
                    )
                    if nb_te:
                        fn_lbl = _get_full_attr_name(assign_value.func) or _get_call_name(assign_value)
                        _emit(
                            "HIGH",
                            "P1",
                            "Best-epoch test error cherry-picked inside physics training loop",
                            (
                                f"`{best_tgts[0]} = {fn_lbl}(...)` at {doc.format_location(lineno)} "
                                f"tracks the best epoch directly on test error/metric ({', '.join(nb_te)}) "
                                "without validation gating."
                            ),
                            lineno,
                            {
                                "pattern": "best_epoch_test_cherry_pick",
                                "target": best_tgts[0],
                                "test_vars": nb_te,
                                "scope_id": scope_id,
                            },
                        )

        # Part A3: Propagate test / val / train taint and two-step `is_best` flags
        is_split_rhs = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _ALL_SPLIT_FUNCS
        if isinstance(assign_value, ast.Constant):
            for t in assign_targets:
                if t in test_best_flags:
                    test_best_flags.discard(t)
                    test_tainted.pop(t, None)
        elif not is_split_rhs and not _is_string_format_expr(assign_value):
            rhs_te = _expr_refs_test(assign_value, test_tainted, train_tainted, val_tainted, ignore_slice_bounds=True)
            rhs_tr = _expr_refs_train(assign_value, train_tainted)
            rhs_va = _expr_refs_val(assign_value, val_tainted, test_tainted, ignore_slice_bounds=True)
            is_cmp_flag = isinstance(assign_value, (ast.Compare, ast.BoolOp, ast.IfExp)) or (
                isinstance(assign_value, ast.Name) and assign_value.id in test_best_flags
            )
            if rhs_te and not rhs_tr and not rhs_va:
                eff_te = (
                    _non_best_test_refs(assign_value, test_tainted, train_tainted, val_tainted, test_best_flags)
                    if is_cmp_flag
                    else rhs_te
                )
                if eff_te:
                    for t in assign_targets:
                        if not _PHYS_TRAIN_VAR_RE.search(t) and not _PHYS_VAL_VAR_RE.search(t) and not _PHYS_TEST_EXCLUDE_RE.match(t):
                            if is_cmp_flag or _IS_BEST_VAR_RE.match(t):
                                test_tainted[t] = f"best_flag_from:{eff_te[0]}"
                                test_best_flags.add(t)
                            else:
                                test_tainted[t] = f"derived_from:{rhs_te[0]}"
                                test_best_flags.discard(t)
                            val_tainted.discard(t)
            elif rhs_va:
                for t in assign_targets:
                    test_tainted.pop(t, None)
                    test_best_flags.discard(t)
                    if not rhs_te:
                        val_tainted.add(t)
            elif rhs_tr and not rhs_te:
                for t in assign_targets:
                    test_tainted.pop(t, None)
                    test_best_flags.discard(t)
                    train_tainted.add(t)

    return assign_targets, split_seen_line


def _phy002_inspect_direct_calls(
    stmt: ast.stmt,
    lineno: int,
    assign_targets: list[str],
    *,
    doc: CodeDocument,
    _emit: Any,
    parent_map: dict[ast.AST, ast.AST],
    _resolve_preproc: Any,
    _is_actual_split_call: Any,
    p0_ckpt_scopes: set[int],
    test_tainted: dict[str, str],
    val_tainted: set[str],
    train_tainted: set[str],
    test_best_flags: set[str],
    fitted_presplit_objs: dict[str, tuple[str, int]],
    presplit_vars: dict[str, tuple[str, int]],
    split_seen_line: int | None,
    in_loop: bool,
    in_flagged_test_if: bool,
    in_val_gated_if: bool,
    scope_id: int,
) -> int | None:
    # --- Inspect direct calls in statement ---
    for call in _direct_calls_in_stmt(stmt):
        cn = _get_call_name(call)
        cline = getattr(call, "lineno", lineno)

        # B3. Stateful preprocessor `.fit` / `.fit_transform` / `.transform`
        if cn in ("fit", "fit_transform", "transform") and not _is_inside_pipeline(parent_map, call):
            t_cls = _resolve_preproc(call)
            recv_key = ""
            if isinstance(call.func, ast.Attribute):
                if isinstance(call.func.value, ast.Name):
                    recv_key = call.func.value.id
                else:
                    recv_key = _get_self_attr_key(call.func.value)
            arg0 = call.args[0] if call.args else None
            arg0_tr = _expr_refs_train(arg0, train_tainted) if arg0 is not None else False
            arg0_te = _expr_refs_test(arg0, test_tainted, train_tainted, val_tainted) if arg0 is not None else []

            if t_cls and cn in ("fit", "fit_transform"):
                if arg0_te and not arg0_tr:
                    _emit(
                        "CRITICAL",
                        "P0",
                        f"Preprocessor `{t_cls}` fitted directly on test data",
                        f"`{t_cls}.{cn}()` at {doc.format_location(cline)} fits on test-tainted {', '.join(arg0_te)}.",
                        cline,
                        {"pattern": "direct_test_fit", "transformer": t_cls, "test_vars": arg0_te},
                    )
                elif split_seen_line is None and not arg0_tr and not in_loop:
                    for t in assign_targets:
                        presplit_vars[t] = (t_cls, cline)
                        if cn == "fit":
                            fitted_presplit_objs[t] = (t_cls, cline)
                    if cn == "fit" and recv_key:
                        fitted_presplit_objs[recv_key] = (t_cls, cline)
            elif cn == "transform" and recv_key in fitted_presplit_objs and (arg0_tr or arg0_te):
                f_cls, f_line = fitted_presplit_objs[recv_key]
                _emit(
                    "CRITICAL",
                    "P0",
                    f"Pre-split `{f_cls}` fitted on full dataset before train/test split",
                    (
                        f"`{f_cls}.fit()` at {doc.format_location(f_line)} was fitted on the full dataset "
                        f"prior to splitting and then applied to split data at {doc.format_location(cline)}."
                    ),
                    cline,
                    {"pattern": "presplit_physics_preprocessing", "mechanism": f_cls, "fit_line": f_line},
                )

        # B4. Actual split boundary check against `presplit_vars`!
        if _is_actual_split_call(call):
            if split_seen_line is None:
                split_seen_line = cline
            call_names = _collect_names(call)
            for pv in sorted(call_names & set(presplit_vars.keys())):
                mech, pline = presplit_vars[pv]
                _emit(
                    "CRITICAL",
                    "P0",
                    f"Pre-split physics preprocessing (`{mech}`) leaks across `{cn}()`",
                    (
                        f"Variable `{pv}` underwent global `{mech}` at {doc.format_location(pline)} "
                        f"BEFORE `{cn}()` at {doc.format_location(cline)}, leaking test statistics/modes into training."
                    ),
                    cline,
                    {"pattern": "presplit_physics_preprocessing", "mechanism": mech, "var": pv, "fit_line": pline, "splitter": cn},
                )

        # A4. ConcatDataset mixing train & test
        if cn in ("ConcatDataset", "ChainDataset", "concatenate_datasets"):
            if _expr_refs_train(call, train_tainted):
                te_h = _expr_refs_test(call, test_tainted, train_tainted, val_tainted)
                if te_h:
                    _emit(
                        "CRITICAL",
                        "P0",
                        f"`{cn}` mixes test dataset into training dataset",
                        f"`{cn}()` at {doc.format_location(cline)} combines train and test splits ({', '.join(te_h)}).",
                        cline,
                        {"pattern": "concat_dataset_train_test", "test_vars": te_h},
                    )

        # A5. `.fit(..., eval_set/validation_data/val_dataloaders=test)` / Lightning callbacks
        if cn == "fit":
            for kw in call.keywords:
                if kw.arg in ("val_dataloaders", "eval_set", "validation_data", "valid_sets"):
                    te_h = _expr_refs_test(kw.value, test_tainted, train_tainted, val_tainted)
                    if te_h:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Test split passed to `{kw.arg}` in `.fit()`",
                            f"Test-tainted {', '.join(te_h)} passed to `{kw.arg}=` at {doc.format_location(cline)}.",
                            cline,
                            {"pattern": f"fit_{kw.arg}_test", "test_vars": te_h},
                        )
        elif cn in ("ModelCheckpoint", "EarlyStopping"):
            for kw in call.keywords:
                if kw.arg == "monitor" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    mon = kw.value.value.strip().lower()
                    if re.match(r"^test(?:[/_.\-]|$)", mon) or "/test" in mon or "_test" in mon:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"`{cn}` monitors test metric `{kw.value.value}`",
                            f"`{cn}(monitor='{kw.value.value}')` at {doc.format_location(cline)} selects models on test.",
                            cline,
                            {"pattern": "monitor_test_metric", "monitor": kw.value.value},
                        )
        elif cn == "step" and isinstance(call.func, ast.Attribute) and call.args:
            rv = _get_full_attr_name(call.func.value)
            if _SCHEDULER_OBJ_RE.search(rv):
                te_h = _expr_refs_test(call.args[0], test_tainted, train_tainted, val_tainted)
                if te_h:
                    _emit(
                        "CRITICAL",
                        "P0",
                        f"LR scheduler stepped on test metric (`{rv}.step()`)",
                        f"`{rv}.step()` uses test-tainted {', '.join(te_h)} at {doc.format_location(cline)}.",
                        cline,
                        {"pattern": "scheduler_step_test", "test_vars": te_h},
                    )
        elif _EARLY_STOP_CALL_RE.search(cn) and (call.args or call.keywords):
            te_h = _expr_refs_test(call, test_tainted, train_tainted, val_tainted)
            if te_h:
                _emit(
                    "CRITICAL",
                    "P0",
                    f"Early stopping driven by test metric (`{cn}()`)",
                    f"`{cn}()` receives test-tainted {', '.join(te_h)} at {doc.format_location(cline)}.",
                    cline,
                    {"pattern": "early_stopping_test", "test_vars": te_h},
                )

        # A6. Direct optimization (`minimize(..., args=(X_test, ...))`, `opt.step(lambda p: loss(p, u_test), p)`, `value_and_grad`)
        if cn in ("minimize", "least_squares", "step_and_cost") or (
            cn == "step"
            and isinstance(call.func, ast.Attribute)
            and call.args
            and not _SCHEDULER_OBJ_RE.search(_get_full_attr_name(call.func.value))
            and any(k in _get_full_attr_name(call.func.value).lower() for k in ("opt", "optimizer", "adam", "gd", "qng", "spsa"))
        ):
            te_h = _expr_refs_test(call, test_tainted, train_tainted, val_tainted)
            if te_h and not _expr_refs_train(call, train_tainted) and not _expr_refs_val(call, val_tainted, test_tainted):
                _emit(
                    "CRITICAL",
                    "P0",
                    f"Optimizer `{cn}()` optimizes parameters directly on test split",
                    f"`{cn}()` at {doc.format_location(cline)} directly evaluates test-tainted {', '.join(te_h)} during parameter optimization.",
                    cline,
                    {"pattern": "direct_optimize_on_test", "func": cn, "test_vars": te_h},
                )

        # A7. Unwrapped `save_checkpoint(..., is_best=is_best)` / `save_checkpoint(state, is_best)`
        if not in_flagged_test_if and not in_val_gated_if and _is_ckpt_save_call(call):
            sel_hits: list[str] = []
            sel_desc = ""
            for kw in call.keywords:
                if kw.arg and _IS_BEST_KW_RE.match(kw.arg):
                    if not _expr_refs_val(kw.value, val_tainted, test_tainted, ignore_slice_bounds=True):
                        kw_te = _non_best_test_refs(kw.value, test_tainted, train_tainted, val_tainted, test_best_flags)
                        if kw_te:
                            sel_hits = kw_te
                            sel_desc = f"{kw.arg}={_get_full_attr_name(kw.value) or 'test_cmp'}"
                            break
            if not sel_hits:
                for arg in call.args:
                    is_fl = (
                        (isinstance(arg, ast.Name) and arg.id in test_best_flags)
                        or (isinstance(arg, ast.Attribute) and _get_full_attr_name(arg) in test_best_flags)
                        or isinstance(arg, ast.Compare)
                    )
                    if is_fl and not _expr_refs_val(arg, val_tainted, test_tainted, ignore_slice_bounds=True):
                        arg_te = _non_best_test_refs(arg, test_tainted, train_tainted, val_tainted, test_best_flags)
                        if arg_te:
                            sel_hits = arg_te
                            sel_desc = _get_full_attr_name(arg) or "test_cmp"
                            break
            if sel_hits:
                p0_ckpt_scopes.add(scope_id)
                clbl = _get_full_attr_name(call.func) or cn
                _emit(
                    "CRITICAL",
                    "P0",
                    "Test metric gates checkpoint saving / model selection",
                    (
                        f"`{clbl}({sel_desc})` at {doc.format_location(cline)} saves best "
                        f"model/parameters using test-tainted selection flag ({', '.join(sel_hits)})."
                    ),
                    cline,
                    {"pattern": "test_gated_checkpoint", "test_vars": sel_hits, "selection_action": f"{clbl}({sel_desc})"},
                )

    return split_seen_line


def _phy002_handle_if_stmt(
    stmt: ast.If,
    lineno: int,
    *,
    doc: CodeDocument,
    _emit: Any,
    _analyze_block: Any,
    p0_ckpt_scopes: set[int],
    test_tainted: dict[str, str],
    val_tainted: set[str],
    train_tainted: set[str],
    test_best_flags: set[str],
    preprocessors: dict[str, str],
    fitted_presplit_objs: dict[str, tuple[str, int]],
    presplit_vars: dict[str, tuple[str, int]],
    global_stat_vars: dict[str, tuple[str, int]],
    split_seen_line: int | None,
    in_loop: bool,
    in_train_epoch_loop: bool,
    in_val_gated_if: bool,
    in_flagged_test_if: bool,
    in_dict_key_loop: bool,
    scope_id: int,
) -> None:
    cond_te = _expr_refs_test(stmt.test, test_tainted, train_tainted, val_tainted)
    cond_va = _expr_refs_val(stmt.test, val_tainted, test_tainted)
    does_sel = False
    if cond_te and not cond_va:
        does_sel, sel_reason = _body_does_model_or_weight_selection(
            stmt.body, cond_node=stmt.test, cond_test_vars=cond_te
        )
        if does_sel:
            p0_ckpt_scopes.add(scope_id)
            _emit(
                "CRITICAL",
                "P0",
                "Test metric gates model/checkpoint selection or PINN loss-weight tuning",
                (
                    f"Conditional at {doc.format_location(lineno)} evaluates test-tainted "
                    f"metric(s) ({', '.join(cond_te)}) to trigger `{sel_reason}`."
                ),
                lineno,
                {"pattern": "test_gated_checkpoint", "test_vars": cond_te, "selection_action": sel_reason},
            )
        else:
            nb_cond = _non_best_test_refs(stmt.test, test_tainted, train_tainted, val_tainted, test_best_flags)
            is_valid_cmp = bool(nb_cond) and (
                any(v in test_best_flags for v in nb_cond) or _cond_is_numeric_metric_cmp(stmt.test, nb_cond)
            )
            if is_valid_cmp:
                # Propagate conditional `if test_l2 < best_l2: is_best = True`
                for bs in stmt.body:
                    if isinstance(bs, ast.Assign) and _is_constant_true(bs.value):
                        for bt in _extract_assign_targets(list(bs.targets)):
                            if _IS_BEST_VAR_RE.match(bt):
                                test_tainted[bt] = f"cond_best_flag:{nb_cond[0]}"
                                test_best_flags.add(bt)
                # Pure best-epoch test error cherry-picking inside training loop (P1 HIGH)
                if in_train_epoch_loop and not in_val_gated_if:
                    cherry_tgt = ""
                    cherry_rhs: list[str] = []
                    for bs in stmt.body:
                        b_tgts: list[str] = []
                        b_val: ast.expr | None = None
                        if isinstance(bs, ast.Assign):
                            b_tgts = _extract_assign_target_labels(list(bs.targets))
                            b_val = bs.value
                        elif isinstance(bs, ast.AnnAssign) and bs.value is not None:
                            b_tgts = _extract_assign_target_labels([bs.target])
                            b_val = bs.value
                        if b_val is None:
                            continue
                        best_bt = [t for t in b_tgts if _is_best_scalar_target(t)]
                        if not best_bt or _expr_refs_val(b_val, val_tainted, test_tainted, ignore_slice_bounds=True):
                            continue
                        rhs_t = _non_best_test_refs(
                            b_val,
                            test_tainted,
                            train_tainted,
                            val_tainted,
                            test_best_flags,
                            exclude_targets=set(best_bt),
                        )
                        if rhs_t:
                            cherry_tgt = best_bt[0]
                            cherry_rhs = rhs_t
                            break
                    if cherry_tgt:
                        _emit(
                            "HIGH",
                            "P1",
                            "Best-epoch test error cherry-picked inside physics training loop",
                            (
                                f"Conditional at {doc.format_location(lineno)} evaluates test-tainted "
                                f"metric(s) ({', '.join(nb_cond)}) to update `{cherry_tgt}` without validation gating."
                            ),
                            lineno,
                            {
                                "pattern": "best_epoch_test_cherry_pick",
                                "target": cherry_tgt,
                                "test_vars": sorted(set(nb_cond) | set(cherry_rhs)),
                                "scope_id": scope_id,
                            },
                        )

    body_val_gated = in_val_gated_if or (cond_va and not cond_te)
    body_flagged = in_flagged_test_if or (bool(cond_te) and not cond_va and does_sel)
    _analyze_block(
        stmt.body,
        test_tainted=dict(test_tainted),
        val_tainted=set(val_tainted),
        train_tainted=set(train_tainted),
        test_best_flags=set(test_best_flags),
        preprocessors=dict(preprocessors),
        fitted_presplit_objs=dict(fitted_presplit_objs),
        presplit_vars=dict(presplit_vars),
        global_stat_vars=dict(global_stat_vars),
        split_seen_line=split_seen_line,
        in_loop=in_loop,
        in_train_epoch_loop=in_train_epoch_loop,
        in_val_gated_if=body_val_gated,
        in_flagged_test_if=body_flagged,
        in_dict_key_loop=in_dict_key_loop,
        scope_id=scope_id,
    )
    _analyze_block(
        stmt.orelse,
        test_tainted=dict(test_tainted),
        val_tainted=set(val_tainted),
        train_tainted=set(train_tainted),
        test_best_flags=set(test_best_flags),
        preprocessors=dict(preprocessors),
        fitted_presplit_objs=dict(fitted_presplit_objs),
        presplit_vars=dict(presplit_vars),
        global_stat_vars=dict(global_stat_vars),
        split_seen_line=split_seen_line,
        in_loop=in_loop,
        in_train_epoch_loop=in_train_epoch_loop,
        in_val_gated_if=in_val_gated_if,
        in_flagged_test_if=in_flagged_test_if,
        in_dict_key_loop=in_dict_key_loop,
        scope_id=scope_id,
    )


def check_phy002_code(doc: CodeDocument) -> list[Alert]:
    """PHY-002 Code AST check:
      - Part A: PINN / Neural Operator / QML test-set model/checkpoint/weight selection & cherry-picking
      - Part B: Pre-split global scaling, background subtraction, SVD/PCA/POD, and Dataset.__init__ leakage
      - Part C: Narrow, strict 0-FP Inverse Crime
    """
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
    seen_keys: set[tuple[str, int, str]] = set()

    def _emit(
        severity: str,
        priority: str,
        title: str,
        message: str,
        lineno: int,
        evidence: dict[str, Any],
    ) -> None:
        pat = str(evidence.get("pattern", ""))
        key = ("PHY-002", lineno, pat)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="PHY-002",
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

    presplit_callables = _collect_presplit_callables(tree, parent_map)
    live_nodes_all = _walk_live_nodes(tree)
    splitter_vars: set[str] = set()
    has_rl_env_reset = False
    has_rl_env_step = False
    has_rl_agent_cue = False
    has_supervised_split_or_loader = False

    for n in live_nodes_all:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
            if _get_call_name(n.value) in _ALL_SPLIT_FUNCS:
                splitter_vars.update(_extract_assign_targets(list(n.targets)))
        if isinstance(n, ast.Call):
            cn = _get_call_name(n)
            full_c = _get_full_attr_name(n.func).lower()
            if cn in _ALL_SPLIT_FUNCS or cn in ("DataLoader", "TensorDataset", "ConcatDataset", "Subset"):
                has_supervised_split_or_loader = True
            if cn == "reset" and ("env" in full_c):
                has_rl_env_reset = True
            elif cn == "step" and ("env" in full_c):
                has_rl_env_step = True
            elif cn in ("act", "select_action", "choose_action", "remember", "replay") and any(
                k in full_c for k in ("agent", "policy", "dqn", "ppo", "buffer", "memory")
            ):
                has_rl_agent_cue = True
        elif isinstance(n, ast.Name):
            if re.match(
                r"^(?:x_?test|y_?test|u_?test|test_?(?:loader|dataloader|dl|dataset|ds|data|set|x|y|u)|val_?loader|train_?loader)$",
                n.id,
                re.IGNORECASE,
            ):
                has_supervised_split_or_loader = True
        elif isinstance(n, ast.Attribute) and n.attr in ("epsilon", "replay_buffer", "action_space", "observation_space"):
            has_rl_agent_cue = True

    # Pure RL environment rollout script (e.g. RL-QAS / VQSD / SYK optimizing a fixed Hamiltonian
    # via env.reset()/env.step() with NO supervised dataset/DataLoader/split) -> shield Part A!
    is_pure_rl_env_rollout = (
        has_rl_env_reset
        and has_rl_env_step
        and (has_rl_agent_cue or bool(re.search(r"\b(?:gym|gymnasium|dqn|ppo|reinforce|q_?learning|replay_?buffer|agent_?test)\b", doc.source, re.IGNORECASE)))
        and not has_supervised_split_or_loader
    )

    # Track whether P0 checkpoint selection fired inside a given scope so we can collapse redundant P1 cherry-picks
    p0_ckpt_scopes: set[int] = set()

    def _is_actual_split_call(call: ast.Call) -> bool:
        cn = _get_call_name(call)
        if cn in ("train_test_split", "random_split", "cross_val_score", "cross_validate", "cross_val_predict", "train_valid_test_split"):
            return True
        if cn == "split" and isinstance(call.func, ast.Attribute):
            rv = _get_full_attr_name(call.func.value).split(".", 1)[0]
            if rv in splitter_vars or re.search(r"(?:kf|kfold|skf|gkf|cv|splitter|gss|sss|tscv)", rv, re.IGNORECASE):
                return True
        return False

    def _analyze_block(
        stmts: list[ast.stmt],
        *,
        test_tainted: dict[str, str],
        val_tainted: set[str],
        train_tainted: set[str],
        test_best_flags: set[str],
        preprocessors: dict[str, str],
        fitted_presplit_objs: dict[str, tuple[str, int]],
        presplit_vars: dict[str, tuple[str, int]],
        global_stat_vars: dict[str, tuple[str, int]],
        split_seen_line: int | None,
        in_loop: bool = False,
        in_train_epoch_loop: bool = False,
        in_val_gated_if: bool = False,
        in_flagged_test_if: bool = False,
        in_dict_key_loop: bool = False,
        scope_id: int = 0,
    ) -> int | None:
        def _resolve_preproc(call: ast.Call) -> str:
            if not isinstance(call.func, ast.Attribute):
                return ""
            recv = call.func.value
            if isinstance(recv, ast.Call) and _get_call_name(recv) in _PHYS_STATEFUL_PREPROCS:
                return _get_call_name(recv)
            if isinstance(recv, ast.Name):
                return preprocessors.get(recv.id, "")
            return preprocessors.get(_get_self_attr_key(recv), "")

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.orelse,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        test_best_flags=test_best_flags,
                        preprocessors=preprocessors,
                        fitted_presplit_objs=fitted_presplit_objs,
                        presplit_vars=presplit_vars,
                        global_stat_vars=global_stat_vars,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        in_train_epoch_loop=in_train_epoch_loop,
                        in_val_gated_if=in_val_gated_if,
                        in_flagged_test_if=in_flagged_test_if,
                        in_dict_key_loop=in_dict_key_loop,
                        scope_id=scope_id,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.body,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        test_best_flags=test_best_flags,
                        preprocessors=preprocessors,
                        fitted_presplit_objs=fitted_presplit_objs,
                        presplit_vars=presplit_vars,
                        global_stat_vars=global_stat_vars,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        in_train_epoch_loop=in_train_epoch_loop,
                        in_val_gated_if=in_val_gated_if,
                        in_flagged_test_if=in_flagged_test_if,
                        in_dict_key_loop=in_dict_key_loop,
                        scope_id=scope_id,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_low = stmt.name.lower()
                fn_test = dict(test_tainted)
                fn_val = set(val_tainted)
                fn_train = set(train_tainted)
                for a in stmt.args.args:
                    if _PHYS_TEST_VAR_RE.search(a.arg) and not _PHYS_TEST_EXCLUDE_RE.match(a.arg):
                        fn_test[a.arg] = f"arg:{a.arg}"
                    elif _PHYS_TRAIN_VAR_RE.search(a.arg):
                        fn_train.add(a.arg)
                    elif _PHYS_VAL_VAR_RE.search(a.arg):
                        fn_val.add(a.arg)

                # HPO / PINN weight-tuning / Optuna objective evaluating test split
                is_hpo = any(a.arg == "trial" for a in stmt.args.args) or fn_low in (
                    "objective",
                    "hpo_objective",
                    "tune_objective",
                    "tune_pinn",
                    "loss_weight_objective",
                )
                if is_hpo:
                    fn_hits = _expr_refs_test(stmt, fn_test, fn_train, fn_val)
                    if fn_hits:
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Test split evaluated inside hyperparameter / PINN weight optimization objective",
                            (
                                f"Optimization objective `{stmt.name}()` at {doc.format_location(stmt.lineno)} "
                                f"evaluates test-tainted variable(s) ({', '.join(fn_hits)}), leaking test data into tuning."
                            ),
                            stmt.lineno,
                            {"pattern": "hpo_test_leakage", "function": stmt.name, "test_vars": fn_hits},
                        )

                _analyze_block(
                    stmt.body,
                    test_tainted=fn_test,
                    val_tainted=fn_val,
                    train_tainted=fn_train,
                    test_best_flags=set(),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=None,
                    in_loop=False,
                    in_train_epoch_loop=False,
                    in_val_gated_if=False,
                    in_flagged_test_if=False,
                    in_dict_key_loop=False,
                    scope_id=id(stmt),
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    test_best_flags=set(),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=None,
                    in_loop=False,
                    in_train_epoch_loop=False,
                    in_val_gated_if=False,
                    in_flagged_test_if=False,
                    in_dict_key_loop=False,
                    scope_id=id(stmt),
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            assign_targets, split_seen_line = _phy002_handle_assign(
                stmt,
                lineno,
                doc=doc,
                _emit=_emit,
                parent_map=parent_map,
                presplit_callables=presplit_callables,
                test_tainted=test_tainted,
                val_tainted=val_tainted,
                train_tainted=train_tainted,
                test_best_flags=test_best_flags,
                preprocessors=preprocessors,
                presplit_vars=presplit_vars,
                global_stat_vars=global_stat_vars,
                split_seen_line=split_seen_line,
                in_loop=in_loop,
                in_train_epoch_loop=in_train_epoch_loop,
                in_val_gated_if=in_val_gated_if,
                in_dict_key_loop=in_dict_key_loop,
                scope_id=scope_id,
            )
            split_seen_line = _phy002_inspect_direct_calls(
                stmt,
                lineno,
                assign_targets,
                doc=doc,
                _emit=_emit,
                parent_map=parent_map,
                _resolve_preproc=_resolve_preproc,
                _is_actual_split_call=_is_actual_split_call,
                p0_ckpt_scopes=p0_ckpt_scopes,
                test_tainted=test_tainted,
                val_tainted=val_tainted,
                train_tainted=train_tainted,
                test_best_flags=test_best_flags,
                fitted_presplit_objs=fitted_presplit_objs,
                presplit_vars=presplit_vars,
                split_seen_line=split_seen_line,
                in_loop=in_loop,
                in_flagged_test_if=in_flagged_test_if,
                in_val_gated_if=in_val_gated_if,
                scope_id=scope_id,
            )
            if isinstance(stmt, ast.If):
                _phy002_handle_if_stmt(
                    stmt,
                    lineno,
                    doc=doc,
                    _emit=_emit,
                    _analyze_block=_analyze_block,
                    p0_ckpt_scopes=p0_ckpt_scopes,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    test_best_flags=test_best_flags,
                    preprocessors=preprocessors,
                    fitted_presplit_objs=fitted_presplit_objs,
                    presplit_vars=presplit_vars,
                    global_stat_vars=global_stat_vars,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                    in_dict_key_loop=in_dict_key_loop,
                    scope_id=scope_id,
                )
                continue

            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                is_train_loop = in_train_epoch_loop or _stmts_have_training_activity(stmt.body)
                tgt_names = _collect_names(stmt.target)
                is_dk_loop = in_dict_key_loop or (len(tgt_names) == 1 and bool(_DICT_KEY_LOOP_VAR_RE.match(next(iter(tgt_names)))))
                loop_test = dict(test_tainted)
                iter_te = _expr_refs_test(stmt.iter, test_tainted, train_tainted, val_tainted)
                if iter_te and not _expr_refs_train(stmt.iter, train_tainted) and not _expr_refs_val(stmt.iter, val_tainted, test_tainted):
                    for tn in tgt_names:
                        if not _NON_METRIC_COND_VAR_RE.match(tn) and not _DICT_KEY_LOOP_VAR_RE.match(tn):
                            loop_test[tn] = f"iter:{iter_te[0]}"
                _analyze_block(
                    stmt.body,
                    test_tainted=loop_test,
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    test_best_flags=set(test_best_flags),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=split_seen_line,
                    in_loop=True,
                    in_train_epoch_loop=is_train_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                    in_dict_key_loop=is_dk_loop,
                    scope_id=id(stmt) if is_train_loop else scope_id,
                )
                continue

            if isinstance(stmt, (ast.While, ast.With, ast.AsyncWith)):
                is_tl = in_train_epoch_loop or (isinstance(stmt, ast.While) and _stmts_have_training_activity(stmt.body))
                _analyze_block(
                    stmt.body,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    test_best_flags=set(test_best_flags),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=split_seen_line,
                    in_loop=in_loop or isinstance(stmt, ast.While),
                    in_train_epoch_loop=is_tl,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                    in_dict_key_loop=in_dict_key_loop,
                    scope_id=id(stmt) if isinstance(stmt, ast.While) and is_tl else scope_id,
                )
                continue

            if isinstance(stmt, ast.Try):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    test_best_flags=test_best_flags,
                    preprocessors=preprocessors,
                    fitted_presplit_objs=fitted_presplit_objs,
                    presplit_vars=presplit_vars,
                    global_stat_vars=global_stat_vars,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                    in_dict_key_loop=in_dict_key_loop,
                    scope_id=scope_id,
                )
                continue

        return split_seen_line

    _analyze_block(
        tree.body,
        test_tainted={},
        val_tainted=set(),
        train_tainted=set(),
        test_best_flags=set(),
        preprocessors={},
        fitted_presplit_objs={},
        presplit_vars={},
        global_stat_vars={},
        split_seen_line=None,
        scope_id=0,
    )

    # Collapse redundant P1 cherry-pick when P0 checkpoint selection already fired in the same training loop scope
    if p0_ckpt_scopes:
        alerts = [
            a
            for a in alerts
            if not (
                a.evidence.get("pattern") == "best_epoch_test_cherry_pick"
                and a.evidence.get("scope_id") in p0_ckpt_scopes
            )
        ]

    # Shield pure RL environment rollout scripts (no supervised dataset/DataLoader/split) from Part A test-selection FPs
    if is_pure_rl_env_rollout:
        rl_part_a_patterns = {
            "test_gated_checkpoint",
            "best_epoch_test_cherry_pick",
            "val_equals_test_alias",
            "scheduler_step_test",
            "early_stopping_test",
            "hpo_test_leakage",
        }
        alerts = [a for a in alerts if a.evidence.get("pattern") not in rl_part_a_patterns]

    # Part C: Narrow, strict 0-FP Inverse Crime
    _check_narrow_inverse_crime(tree, doc, _emit)

    return alerts
