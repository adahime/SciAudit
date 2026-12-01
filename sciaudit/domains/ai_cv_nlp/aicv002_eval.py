"""Modular domain submodule `ai_cv_nlp.aicv002_eval` (SciAudit v1.0)."""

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
    is_boolean_or_filter_expr as _is_boolean_or_filter_expr,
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
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    Path,
    Sequence,
    _CKPT_ARG_HINT_RE,
    _CKPT_SAVE_RECEIVERS,
    _DICT_KEY_LOOP_VAR_RE,
    _EVAL_ALIAS_TARGET_RE,
    _NON_CKPT_SAVE_RECEIVERS,
    _NON_METRIC_COND_VAR_RE,
    _PURE_TEST_FN_NAME_RE,
    _SPLIT_FUNCS,
    _TEST_ALIAS_SOURCE_RE,
    _TEST_COUNT_OR_INDEX_RE,
    _TEST_END_HOOK_RE,
    _TEST_LOADER_RE,
    _TEST_VAR_RE,
    _TRAIN_VAR_RE,
    _VAL_ALIAS_TARGET_RE,
    _VAL_VAR_RE,
    _collect_names,
    _collect_names_and_attrs,
    _collect_names_outside_slices,
    _direct_calls_in_stmt,
    _expr_has_split_subscript,
    _expr_references_test,
    _expr_references_train,
    _expr_references_val,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _walk_live_nodes,
    ast,
    re,
)

from .aicv002_helpers import (
    _EXPLICIT_CKPT_SAVE_CALLS,
    _SAVE_CALLS,
    _IS_BEST_VAR_RE,
    _IS_BEST_KW_RE,
    _TRAIN_CALL_RE,
    _BEST_SCALAR_TARGET_RE,
    _BEST_SCALAR_DISQUALIFY_RE,
    _MAX_MIN_FUNCS,
    _BEST_TARGET_RE,
    _SCHEDULER_OBJ_RE,
    _EARLY_STOP_CALL_RE,
    _HF_TRAINER_CLASSES,
    _HF_ARGS_CLASSES,
    _CONCAT_DATASET_FUNCS,
    _BN_DROPOUT_RE,
    _TTA_OR_GRAD_NEEDED_RE,
    _MODEL_CALL_NAME_RE,
    _doc_has_bn_or_dropout,
    _is_tta_or_grad_script,
    _cond_allows_early_stop_break,
    _is_string_format_expr,
    _is_checkpoint_save_call,
    _is_best_scalar_target,
    _extract_assign_target_labels,
    _is_best_flag_expr,
    _cond_is_metric_cmp_or_flag,
    _stmts_have_training_activity,
    _non_best_test_refs,
    _body_does_model_selection,
    _has_no_grad_context,
    _calls_eval_mode,
    _CAMEL_CLASS_RE,
    _FILE_TRAIN_OR_LOADER_CTX_RE,
    _HPO_LIB_OR_TRIAL_RE,
    _is_disabled_branch_cond,
)


def _aicv002_handle_assign(
    stmt: ast.stmt,
    lineno: int,
    *,
    doc: CodeDocument,
    _emit: Any,
    test_tainted: dict[str, str],
    val_tainted: set[str],
    train_tainted: set[str],
    hf_train_carved: set[str],
    test_best_flags: set[str],
    yaml_val_keys: set[str],
    file_has_train_or_loader_ctx: bool,
    in_test_hook: bool,
    in_dict_key_loop: bool,
    in_pure_test_fn: bool,
    in_no_grad: bool,
    in_test_loader_loop: bool,
    in_train_epoch_loop: bool,
    in_val_gated_if: bool,
) -> None:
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
        # Guard 6: Track HF `ds = train_dataset.train_test_split(...)` carving val from train
        if (
            isinstance(assign_value, ast.Call)
            and _get_call_name(assign_value) == "train_test_split"
            and isinstance(assign_value.func, ast.Attribute)
        ):
            recv_te = _expr_references_test(
                assign_value.func.value,
                test_tainted,
                train_tainted,
                val_tainted,
                ignore_split_bases=hf_train_carved,
            )
            if not recv_te:
                for t in assign_targets:
                    hf_train_carved.add(t)

        # Helper to check whether a single `(tgt_name, rhs_expr)` is a genuine `val = test` alias
        def _maybe_flag_val_alias(tgt_name: str, rhs_expr: ast.expr, is_unpack: bool = False) -> None:
            # Guard 4: f-strings / string formatting and boolean validity masks are never dataset split aliases
            if _is_string_format_expr(rhs_expr) or _is_boolean_or_filter_expr(rhs_expr):
                return
            if tgt_name.lower() == "valid" and not (
                isinstance(rhs_expr, ast.Name)
                or _expr_has_split_subscript(rhs_expr, "test", ignore_bases=hf_train_carved)
            ):
                return
            # Guard 3: ignore integer slice bounds (`X[val_split:test_split]`, `data[N - num_test:]`)
            src_names = _collect_names_outside_slices(rhs_expr)
            ctor_name = (
                rhs_expr.func.id
                if isinstance(rhs_expr, ast.Call)
                and isinstance(rhs_expr.func, ast.Name)
                and _CAMEL_CLASS_RE.match(rhs_expr.func.id)
                else ""
            )
            src_has_train = _expr_references_train(rhs_expr, train_tainted)
            src_is_test = [
                n
                for n in src_names
                if n != ctor_name
                and n not in val_tainted
                and n.lower() not in yaml_val_keys
                and not _TEST_COUNT_OR_INDEX_RE.match(n)
                and (n in test_tainted or (not _CAMEL_CLASS_RE.match(n) and _TEST_ALIAS_SOURCE_RE.match(n)))
            ]
            if _expr_has_split_subscript(rhs_expr, "test", ignore_bases=hf_train_carved):
                src_is_test.append("dataset['test']")
            if not src_is_test or src_has_train:
                return
            # Guard 5: bare `val = ...` in `on_test_end` / dict-key loop or non-direct call is a dict value, not split alias
            if tgt_name.lower() == "val":
                if in_test_hook or in_dict_key_loop:
                    return
                is_direct_split_rhs = (
                    (isinstance(rhs_expr, ast.Name) and (rhs_expr.id in test_tainted or bool(_TEST_ALIAS_SOURCE_RE.match(rhs_expr.id))))
                    or _expr_has_split_subscript(rhs_expr, "test", ignore_bases=hf_train_carved)
                )
                if not is_direct_split_rhs:
                    return
            # Guard 7: inside pure test eval fn / `with torch.no_grad():` iterating `test_dataloader`, batch local vars are not val=test
            if (in_pure_test_fn or in_no_grad) and in_test_loader_loop:
                test_tainted[tgt_name] = f"test_batch:{src_is_test[0]}"
                return

            test_tainted[tgt_name] = f"alias_of:{src_is_test[0]}"
            val_tainted.discard(tgt_name)
            title = (
                "Validation split unpacked directly from test split"
                if is_unpack
                else "Validation split aliased directly to test split (`val = test`)"
            )
            _emit(
                "CRITICAL",
                "P0",
                title,
                (
                    f"Validation variable `{tgt_name}` is assigned directly from test split "
                    f"`{src_is_test[0]}` at {doc.format_location(lineno)}, collapsing validation and test."
                ),
                lineno,
                {"pattern": "val_equals_test_alias", "target": tgt_name, "source": src_is_test[0]},
            )

        # 1. `val = test` / `val_loader = test_loader` / `val_dataset = dataset['test']`
        if len(raw_targets) == 1 and isinstance(raw_targets[0], ast.Name):
            tgt = raw_targets[0].id
            if _VAL_ALIAS_TARGET_RE.match(tgt):
                _maybe_flag_val_alias(tgt, assign_value, is_unpack=False)
            elif _EVAL_ALIAS_TARGET_RE.match(tgt) and not _is_string_format_expr(assign_value):
                src_names = _collect_names_outside_slices(assign_value)
                src_is_test = [
                    n
                    for n in src_names
                    if not _TEST_COUNT_OR_INDEX_RE.match(n)
                    and (n in test_tainted or _TEST_ALIAS_SOURCE_RE.match(n))
                ]
                if _expr_has_split_subscript(assign_value, "test", ignore_bases=hf_train_carved):
                    src_is_test.append("dataset['test']")
                if src_is_test and not _expr_references_train(assign_value, train_tainted):
                    # Only propagate taint quietly (flag ONLY if used for model selection!)
                    test_tainted[tgt] = f"eval_alias_of:{src_is_test[0]}"
        elif (
            len(raw_targets) == 1
            and isinstance(raw_targets[0], (ast.Tuple, ast.List))
            and isinstance(assign_value, (ast.Tuple, ast.List))
        ):
            for t_elt, v_elt in zip(raw_targets[0].elts, assign_value.elts):
                if isinstance(t_elt, ast.Name) and _VAL_ALIAS_TARGET_RE.match(t_elt.id):
                    _maybe_flag_val_alias(t_elt.id, v_elt, is_unpack=True)

        # 2. `train_dataset = train_dataset + test_dataset` (PyTorch Dataset.__add__ -> ConcatDataset!)
        if isinstance(assign_value, ast.BinOp) and isinstance(assign_value.op, ast.Add):
            has_tr = _expr_references_train(assign_value, train_tainted)
            te_hits = _expr_references_test(
                assign_value,
                test_tainted,
                train_tainted,
                val_tainted,
                ignore_slice_bounds=True,
                ignore_split_bases=hf_train_carved,
            )
            has_explicit_train_tgt = any(_TRAIN_VAR_RE.search(t) for t in assign_targets)
            has_generic_ds_tgt = any("dataset" in t.lower() or "ds" in t.lower() for t in assign_targets)
            if has_tr and te_hits and (has_explicit_train_tgt or (has_generic_ds_tgt and file_has_train_or_loader_ctx)):
                _emit(
                    "CRITICAL",
                    "P0",
                    "Test dataset concatenated into training dataset (`+`)",
                    (
                        f"Test dataset ({', '.join(te_hits)}) is concatenated with training data "
                        f"into `{', '.join(assign_targets)}` at {doc.format_location(lineno)}."
                    ),
                    lineno,
                    {"pattern": "concat_dataset_train_test", "targets": assign_targets, "test_vars": te_hits},
                )

        # 3. Pure best-epoch test-metric cherry-picking via `best_* = max(best_*, test_acc)` inside training loop
        if (
            in_train_epoch_loop
            and not in_val_gated_if
            and isinstance(assign_value, ast.Call)
            and _get_call_name(assign_value) in _MAX_MIN_FUNCS
        ):
            target_labels = _extract_assign_target_labels(raw_targets)
            best_tgts = [t for t in target_labels if _is_best_scalar_target(t)]
            if best_tgts:
                call_has_val = _expr_references_val(assign_value, val_tainted, test_tainted, ignore_slice_bounds=True)
                call_has_train = _expr_references_train(assign_value, train_tainted)
                if not call_has_val and not call_has_train:
                    non_best_te = _non_best_test_refs(
                        assign_value,
                        test_tainted,
                        train_tainted,
                        val_tainted,
                        hf_train_carved,
                        test_best_flags,
                        exclude_targets=set(best_tgts),
                    )
                    if non_best_te:
                        fn_lbl = _get_full_attr_name(assign_value.func) or _get_call_name(assign_value)
                        _emit(
                            "HIGH",
                            "P1",
                            "Best-epoch test metric cherry-picked inside training loop",
                            (
                                f"`{best_tgts[0]} = {fn_lbl}(...)` at {doc.format_location(lineno)} "
                                f"tracks the best epoch directly on test metric(s) ({', '.join(non_best_te)}) "
                                f"without validation gating."
                            ),
                            lineno,
                            {
                                "pattern": "best_epoch_test_cherry_pick",
                                "target": best_tgts[0],
                                "test_vars": non_best_te,
                                "mechanism": f"{fn_lbl}()",
                            },
                        )

        # 4. Propagate test / val / train taint across assignments (including two-step `is_best` flags)
        is_split_rhs = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _SPLIT_FUNCS
        if isinstance(assign_value, ast.Constant):
            for t in assign_targets:
                if t in test_best_flags:
                    test_best_flags.discard(t)
                    test_tainted.pop(t, None)
        elif not is_split_rhs and not _is_string_format_expr(assign_value):
            rhs_test = _expr_references_test(
                assign_value,
                test_tainted,
                train_tainted,
                val_tainted,
                ignore_slice_bounds=True,
                ignore_split_bases=hf_train_carved,
            )
            rhs_train = _expr_references_train(assign_value, train_tainted)
            rhs_val = _expr_references_val(assign_value, val_tainted, test_tainted, ignore_slice_bounds=True)
            is_flag_rhs = _is_best_flag_expr(assign_value, test_best_flags)
            if rhs_test and not rhs_train and not rhs_val:
                # Exclude `best_*` scalar tracker names as sole test source on boolean comparisons
                effective_flag_test = (
                    _non_best_test_refs(
                        assign_value,
                        test_tainted,
                        train_tainted,
                        val_tainted,
                        hf_train_carved,
                        test_best_flags,
                    )
                    if is_flag_rhs
                    else rhs_test
                )
                if effective_flag_test:
                    for t in assign_targets:
                        if not _TRAIN_VAR_RE.search(t) and not _VAL_VAR_RE.search(t) and not _TEST_COUNT_OR_INDEX_RE.match(t):
                            if is_flag_rhs or _IS_BEST_VAR_RE.match(t):
                                test_tainted[t] = f"best_flag_from:{effective_flag_test[0]}"
                                test_best_flags.add(t)
                            else:
                                test_tainted[t] = f"derived_from:{rhs_test[0]}"
                                test_best_flags.discard(t)
                            val_tainted.discard(t)
                else:
                    for t in assign_targets:
                        test_best_flags.discard(t)
            elif rhs_val:
                for t in assign_targets:
                    test_tainted.pop(t, None)
                    test_best_flags.discard(t)
                    if not rhs_test:
                        val_tainted.add(t)
            elif rhs_train and not rhs_test:
                for t in assign_targets:
                    test_tainted.pop(t, None)
                    test_best_flags.discard(t)
                    train_tainted.add(t)



def _aicv002_inspect_direct_calls(
    stmt: ast.stmt,
    lineno: int,
    *,
    doc: CodeDocument,
    _emit: Any,
    test_tainted: dict[str, str],
    val_tainted: set[str],
    train_tainted: set[str],
    hf_train_carved: set[str],
    test_best_flags: set[str],
    hf_args_info: dict[str, dict[str, Any]],
    any_hf_best_model: bool,
    any_hf_early_stop: bool,
    file_calls_train: bool,
    in_test_step: bool,
    in_flagged_test_if: bool,
    in_val_gated_if: bool,
) -> None:
    # Inspect all direct calls in this statement
    for call in _direct_calls_in_stmt(stmt):
        cname = _get_call_name(call)
        cline = getattr(call, "lineno", lineno)

        # A. `ConcatDataset` / `ChainDataset` / `concatenate_datasets` mixing train + test (P0 CRITICAL!)
        if cname in _CONCAT_DATASET_FUNCS:
            has_tr = _expr_references_train(call, train_tainted)
            te_hits = _expr_references_test(call, test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
            if has_tr and te_hits:
                _emit(
                    "CRITICAL",
                    "P0",
                    f"`{cname}` mixes test dataset into training dataset",
                    (
                        f"`{cname}()` at {doc.format_location(cline)} combines training data with "
                        f"test-tainted split ({', '.join(te_hits)}), contaminating training with test samples."
                    ),
                    cline,
                    {"pattern": "concat_dataset_train_test", "func": cname, "test_vars": te_hits},
                )

        # B. PyTorch Lightning `trainer.fit(..., val_dataloaders=test_loader)`
        if cname == "fit":
            for kw in call.keywords:
                if kw.arg in ("val_dataloaders", "eval_set", "validation_data", "valid_sets"):
                    te_hits = _expr_references_test(kw.value, test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
                    if te_hits:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Test split passed to `{kw.arg}` in `.fit()`",
                            (
                                f"Test-tainted variable(s) {', '.join(te_hits)} passed to `{kw.arg}=` "
                                f"at {doc.format_location(cline)}, driving validation/early stopping on test."
                            ),
                            cline,
                            {"pattern": f"fit_{kw.arg}_test", "kwarg": kw.arg, "test_vars": te_hits},
                        )
            # Positional 3rd arg of Lightning `trainer.fit(model, train_loader, test_loader)`
            if isinstance(call.func, ast.Attribute) and "trainer" in _get_full_attr_name(call.func.value).lower():
                if len(call.args) >= 3:
                    te_hits = _expr_references_test(call.args[2], test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
                    if te_hits:
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Test dataloader passed as `val_dataloaders` to Lightning `trainer.fit()`",
                            (
                                f"`trainer.fit()` passes test-tainted `{', '.join(te_hits)}` as positional "
                                f"validation dataloader at {doc.format_location(cline)}."
                            ),
                            cline,
                            {"pattern": "lightning_fit_val_test", "test_vars": te_hits},
                        )

        # C. PyTorch Lightning `ModelCheckpoint(monitor='test_...')` / `EarlyStopping(monitor='test_...')`
        if cname in ("ModelCheckpoint", "EarlyStopping"):
            for kw in call.keywords:
                if kw.arg == "monitor" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    mon = kw.value.value.strip().lower()
                    if re.match(r"^test(?:[/_.\-]|$)", mon) or "/test" in mon or "_test" in mon:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Lightning `{cname}` monitors test metric `{kw.value.value}`",
                            (
                                f"`{cname}(monitor='{kw.value.value}')` at {doc.format_location(cline)} "
                                f"selects checkpoints or triggers early stopping directly on test metrics."
                            ),
                            cline,
                            {"pattern": "lightning_monitor_test", "callback": cname, "monitor": kw.value.value},
                        )

        # D. PyTorch Lightning `test_step` saving model checkpoints or logging `val_*` metrics (Guard 2!)
        if in_test_step:
            if _is_checkpoint_save_call(call):
                _emit(
                    "CRITICAL",
                    "P0",
                    f"Checkpoint saved inside Lightning `test_step` (`{cname}()`)",
                    f"Lightning `test_step` calls `{_get_full_attr_name(call.func) or cname}()` at {doc.format_location(cline)}, saving model during testing.",
                    cline,
                    {"pattern": "lightning_test_step_save", "func": cname},
                )
            elif cname in ("log", "log_dict"):
                if cname == "log" and call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                    mkey = call.args[0].value.strip().lower()
                    if re.match(r"^val(?:[/_.\-]|$)", mkey):
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Lightning `test_step` logs test metric under validation key `{call.args[0].value}`",
                            (
                                f"`test_step` calls `self.log('{call.args[0].value}', ...)` at "
                                f"{doc.format_location(cline)}, aliasing test metrics into validation monitors."
                            ),
                            cline,
                            {"pattern": "lightning_test_step_log_val", "metric_key": call.args[0].value},
                        )
                elif cname == "log_dict" and call.args and isinstance(call.args[0], ast.Dict):
                    for k_node in call.args[0].keys:
                        if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                            if re.match(r"^val(?:[/_.\-]|$)", k_node.value.strip().lower()):
                                _emit(
                                    "CRITICAL",
                                    "P0",
                                    f"Lightning `test_step` logs test metric under validation key `{k_node.value}`",
                                    f"`test_step` logs validation key `{k_node.value}` at {doc.format_location(cline)}.",
                                    cline,
                                    {"pattern": "lightning_test_step_log_val", "metric_key": k_node.value},
                                )

        # E. HuggingFace `Trainer(eval_dataset=test_dataset, ...)` with best-model selection / early stopping
        if cname in _HF_TRAINER_CLASSES:
            eval_ds_node: ast.expr | None = None
            args_node: ast.expr | None = None
            has_inline_best = False
            has_inline_es = False
            for kw in call.keywords:
                if kw.arg == "eval_dataset":
                    eval_ds_node = kw.value
                elif kw.arg == "args":
                    args_node = kw.value
                elif kw.arg == "load_best_model_at_end" and _is_constant_true(kw.value):
                    has_inline_best = True
                elif kw.arg == "metric_for_best_model" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                    has_inline_best = True
                elif kw.arg == "callbacks":
                    if "EarlyStoppingCallback" in _collect_names_and_attrs(kw.value):
                        has_inline_es = True
            if eval_ds_node is not None:
                te_hits = _expr_references_test(eval_ds_node, test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
                if te_hits:
                    args_best = False
                    do_train_false = False
                    if isinstance(args_node, ast.Name) and args_node.id in hf_args_info:
                        ainfo = hf_args_info[args_node.id]
                        args_best = bool(ainfo["load_best"] or ainfo["metric_for_best"])
                        do_train_false = bool(ainfo["do_train_false"])
                    elif isinstance(args_node, ast.Call) and _get_call_name(args_node) in _HF_ARGS_CLASSES:
                        ainfo = _extract_hf_args(args_node)
                        args_best = bool(ainfo["load_best"] or ainfo["metric_for_best"])
                        do_train_false = bool(ainfo["do_train_false"])
                    else:
                        args_best = any_hf_best_model

                    if (has_inline_best or args_best or has_inline_es or (any_hf_early_stop and file_calls_train)) and not do_train_false:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"HuggingFace `{cname}` uses test split as `eval_dataset` for model selection",
                            (
                                f"`{cname}(eval_dataset=...)` at {doc.format_location(cline)} evaluates on "
                                f"test split ({', '.join(te_hits)}) with `load_best_model_at_end` / "
                                f"`metric_for_best_model` / `EarlyStoppingCallback` enabled."
                            ),
                            cline,
                            {"pattern": "hf_trainer_eval_test", "trainer": cname, "test_vars": te_hits},
                        )

        # F. `scheduler.step(test_loss)` / `early_stopping(test_loss, model)` / `tune.report(loss=test_loss)`
        if cname == "step" and isinstance(call.func, ast.Attribute) and call.args:
            rv = _get_full_attr_name(call.func.value)
            if _SCHEDULER_OBJ_RE.search(rv):
                te_hits = _expr_references_test(call.args[0], test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
                if te_hits:
                    _emit(
                        "CRITICAL",
                        "P0",
                        f"LR scheduler stepped on test metric (`{rv}.step()`)",
                        (
                            f"`{rv}.step()` receives test-tainted metric {', '.join(te_hits)} at "
                            f"{doc.format_location(cline)}, adapting learning rate to test performance."
                        ),
                        cline,
                        {"pattern": "scheduler_step_test", "scheduler": rv, "test_vars": te_hits},
                    )
        elif _EARLY_STOP_CALL_RE.search(cname) and (call.args or call.keywords):
            te_hits = _expr_references_test(call, test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
            if te_hits:
                _emit(
                    "CRITICAL",
                    "P0",
                    f"Early stopping driven by test metric (`{cname}()`)",
                    f"`{cname}()` receives test-tainted metric {', '.join(te_hits)} at {doc.format_location(cline)}.",
                    cline,
                    {"pattern": "early_stopping_test", "func": cname, "test_vars": te_hits},
                )
        elif cname == "report" and isinstance(call.func, ast.Attribute):
            rv = _get_full_attr_name(call.func.value).lower()
            if any(k in rv for k in ("tune", "session", "train")):
                te_hits = _expr_references_test(call, test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
                if te_hits:
                    _emit(
                        "CRITICAL",
                        "P0",
                        "HPO report (`tune.report`) driven by test metric",
                        f"`{rv}.report()` reports test-tainted metric {', '.join(te_hits)} at {doc.format_location(cline)}.",
                        cline,
                        {"pattern": "hpo_test_leakage", "test_vars": te_hits},
                    )

        # G. LightGBM / XGBoost `valid_sets=[dtest]` / `evals=[(dtest, 'test')]`
        if cname == "train":
            for kw in call.keywords:
                if kw.arg in ("valid_sets", "evals", "watchlist"):
                    te_hits = _expr_references_test(kw.value, test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
                    if te_hits:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Test set passed to `{kw.arg}` in `.train()`",
                            f"Test-tainted variable(s) {', '.join(te_hits)} passed to `{kw.arg}=` at {doc.format_location(cline)}.",
                            cline,
                            {"pattern": f"train_{kw.arg}_test", "test_vars": te_hits},
                        )

        # H. Unwrapped `save_checkpoint(..., is_best=is_best)` / `save_checkpoint(state, is_best)` (P0 CRITICAL!)
        # Strictly ignores unconditional `torch.save(ckpt, path)` without an `is_best` flag/kwarg!
        if not in_flagged_test_if and not in_val_gated_if and _is_checkpoint_save_call(call):
            sel_test_hits: list[str] = []
            sel_arg_desc = ""
            for kw in call.keywords:
                if kw.arg and _IS_BEST_KW_RE.match(kw.arg):
                    kw_val = _expr_references_val(kw.value, val_tainted, test_tainted, ignore_slice_bounds=True)
                    if not kw_val:
                        kw_te = _non_best_test_refs(
                            kw.value,
                            test_tainted,
                            train_tainted,
                            val_tainted,
                            hf_train_carved,
                            test_best_flags,
                        )
                        if kw_te:
                            sel_test_hits = kw_te
                            sel_arg_desc = f"{kw.arg}={_get_full_attr_name(kw.value) or 'test_cmp'}"
                            break
            if not sel_test_hits:
                for arg in call.args:
                    arg_is_flag = (
                        (isinstance(arg, ast.Name) and arg.id in test_best_flags)
                        or (isinstance(arg, ast.Attribute) and _get_full_attr_name(arg) in test_best_flags)
                        or isinstance(arg, ast.Compare)
                    )
                    if not arg_is_flag:
                        continue
                    if _expr_references_val(arg, val_tainted, test_tainted, ignore_slice_bounds=True):
                        continue
                    arg_te = _non_best_test_refs(
                        arg,
                        test_tainted,
                        train_tainted,
                        val_tainted,
                        hf_train_carved,
                        test_best_flags,
                    )
                    if arg_te:
                        sel_test_hits = arg_te
                        sel_arg_desc = _get_full_attr_name(arg) or "test_cmp"
                        break
            if sel_test_hits:
                call_lbl = _get_full_attr_name(call.func) or cname
                _emit(
                    "CRITICAL",
                    "P0",
                    "Test metric gates checkpoint saving / model selection",
                    (
                        f"`{call_lbl}({sel_arg_desc})` at {doc.format_location(cline)} uses "
                        f"test-tainted selection flag ({', '.join(sel_test_hits)}) to save the best "
                        f"checkpoint directly on the test split."
                    ),
                    cline,
                    {
                        "pattern": "test_gated_checkpoint",
                        "test_vars": sel_test_hits,
                        "selection_action": f"{call_lbl}({sel_arg_desc})",
                    },
                )



def _aicv002_handle_if_stmt(
    stmt: ast.If,
    lineno: int,
    *,
    doc: CodeDocument,
    _emit: Any,
    _analyze_block: Any,
    test_tainted: dict[str, str],
    val_tainted: set[str],
    train_tainted: set[str],
    hf_train_carved: set[str],
    test_best_flags: set[str],
    always_false_params: set[str],
    in_test_step: bool,
    in_test_hook: bool,
    in_pure_test_fn: bool,
    in_no_grad: bool,
    in_test_loader_loop: bool,
    in_dict_key_loop: bool,
    in_train_epoch_loop: bool,
    in_val_gated_if: bool,
    in_flagged_test_if: bool,
) -> None:
    cond_test = _expr_references_test(stmt.test, test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
    cond_val = _expr_references_val(stmt.test, val_tainted, test_tainted)
    does_sel = False
    if cond_test and not cond_val:
        does_sel, sel_reason = _body_does_model_selection(
            stmt.body,
            cond_node=stmt.test,
            cond_test_vars=cond_test,
        )
        if does_sel:
            _emit(
                "CRITICAL",
                "P0",
                "Test metric gates checkpoint saving / model selection",
                (
                    f"Conditional at {doc.format_location(lineno)} evaluates test-tainted "
                    f"metric(s) ({', '.join(cond_test)}) to trigger `{sel_reason}`, selecting "
                    f"models directly on the test split."
                ),
                lineno,
                {
                    "pattern": "test_gated_checkpoint",
                    "test_vars": cond_test,
                    "selection_action": sel_reason,
                },
            )
        else:
            non_best_cond = _non_best_test_refs(
                stmt.test,
                test_tainted,
                train_tainted,
                val_tainted,
                hf_train_carved,
                test_best_flags,
            )
            is_valid_cmp_or_flag = bool(non_best_cond) and _cond_is_metric_cmp_or_flag(
                stmt.test,
                non_best_cond,
                test_best_flags,
            )
            if is_valid_cmp_or_flag:
                # Propagate conditional `if test_acc > best_acc: is_best = True` into enclosing scope!
                for body_st in stmt.body:
                    if isinstance(body_st, ast.Assign) and _is_constant_true(body_st.value):
                        for bt in _extract_assign_targets(body_st.targets):
                            if _IS_BEST_VAR_RE.match(bt):
                                test_tainted[bt] = f"cond_best_flag:{non_best_cond[0]}"
                                test_best_flags.add(bt)
                # Pure best-epoch test-metric cherry-picking inside training loop (P1 HIGH, no save!)
                if in_train_epoch_loop and not in_val_gated_if:
                    cherry_target = ""
                    cherry_rhs_vars: list[str] = []
                    for body_st in stmt.body:
                        b_tgts: list[str] = []
                        b_val: ast.expr | None = None
                        if isinstance(body_st, ast.Assign):
                            b_tgts = _extract_assign_target_labels(list(body_st.targets))
                            b_val = body_st.value
                        elif isinstance(body_st, ast.AnnAssign) and body_st.value is not None:
                            b_tgts = _extract_assign_target_labels([body_st.target])
                            b_val = body_st.value
                        if b_val is None:
                            continue
                        best_b_tgts = [t for t in b_tgts if _is_best_scalar_target(t)]
                        if not best_b_tgts:
                            continue
                        if _expr_references_val(b_val, val_tainted, test_tainted, ignore_slice_bounds=True):
                            continue
                        rhs_te = _non_best_test_refs(
                            b_val,
                            test_tainted,
                            train_tainted,
                            val_tainted,
                            hf_train_carved,
                            test_best_flags,
                            exclude_targets=set(best_b_tgts),
                        )
                        if rhs_te:
                            cherry_target = best_b_tgts[0]
                            cherry_rhs_vars = rhs_te
                            break
                    if cherry_target:
                        _emit(
                            "HIGH",
                            "P1",
                            "Best-epoch test metric cherry-picked inside training loop",
                            (
                                f"Conditional at {doc.format_location(lineno)} evaluates test-tainted "
                                f"metric(s) ({', '.join(non_best_cond)}) to update `{cherry_target}` "
                                f"without validation gating."
                            ),
                            lineno,
                            {
                                "pattern": "best_epoch_test_cherry_pick",
                                "target": cherry_target,
                                "test_vars": sorted(set(non_best_cond) | set(cherry_rhs_vars)),
                                "mechanism": "if_best_update",
                            },
                        )
    body_val_gated = in_val_gated_if or (cond_val and not cond_test)
    body_flagged_if = in_flagged_test_if or (bool(cond_test) and not cond_val and does_sel)
    _analyze_block(
        stmt.body,
        test_tainted=dict(test_tainted),
        val_tainted=set(val_tainted),
        train_tainted=set(train_tainted),
        hf_train_carved=set(hf_train_carved),
        test_best_flags=set(test_best_flags),
        always_false_params=always_false_params,
        in_test_step=in_test_step,
        in_test_hook=in_test_hook,
        in_pure_test_fn=in_pure_test_fn,
        in_no_grad=in_no_grad,
        in_test_loader_loop=in_test_loader_loop,
        in_dict_key_loop=in_dict_key_loop,
        in_train_epoch_loop=in_train_epoch_loop,
        in_val_gated_if=body_val_gated,
        in_flagged_test_if=body_flagged_if,
    )
    _analyze_block(
        stmt.orelse,
        test_tainted=dict(test_tainted),
        val_tainted=set(val_tainted),
        train_tainted=set(train_tainted),
        hf_train_carved=set(hf_train_carved),
        test_best_flags=set(test_best_flags),
        always_false_params=always_false_params,
        in_test_step=in_test_step,
        in_test_hook=in_test_hook,
        in_pure_test_fn=in_pure_test_fn,
        in_no_grad=in_no_grad,
        in_test_loader_loop=in_test_loader_loop,
        in_dict_key_loop=in_dict_key_loop,
        in_train_epoch_loop=in_train_epoch_loop,
        in_val_gated_if=in_val_gated_if,
        in_flagged_test_if=in_flagged_test_if,
    )


def check_aicv002_code(
    doc: CodeDocument,
    *,
    repo_has_bn_or_dropout: bool = False,
    symbol_table: Any = None,
) -> list[Alert]:
    """Detect AICV-002: test-gated checkpointing/HPO/HF/Lightning, val=test, dataset mixing, missing eval()/no_grad()."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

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
        sub_k = str(evidence.get("pattern", ""))
        key = ("AICV-002", lineno, sub_k)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="AICV-002",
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

    live_nodes = _walk_live_nodes(tree)

    # Pre-scan file for HuggingFace TrainingArguments & trainer.train() calls
    hf_args_info: dict[str, dict[str, Any]] = {}
    any_hf_best_model = False
    any_hf_early_stop = False
    file_calls_train = False

    for n in live_nodes:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
            cn = _get_call_name(n.value)
            if cn in _HF_ARGS_CLASSES:
                info = _extract_hf_args(n.value)
                for t in _extract_assign_targets(n.targets):
                    hf_args_info[t] = info
                if info["load_best"] or info["metric_for_best"]:
                    any_hf_best_model = True
        elif isinstance(n, ast.Call):
            cn = _get_call_name(n)
            if cn == "EarlyStoppingCallback":
                any_hf_early_stop = True
            elif cn == "train" and isinstance(n.func, ast.Attribute):
                rv = _get_full_attr_name(n.func.value).lower()
                if "trainer" in rv:
                    file_calls_train = True

    def _fn_is_pure_test_eval(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        if not _PURE_TEST_FN_NAME_RE.search(fn_node.name):
            return False
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Call):
                cn = _get_call_name(sub)
                if cn in ("backward", "fit", "train_model", "deepcopy") or cn in _HF_TRAINER_CLASSES:
                    return False
                if _is_checkpoint_save_call(sub):
                    return False
                if cn == "step" and isinstance(sub.func, ast.Attribute):
                    rv = _get_full_attr_name(sub.func.value).lower()
                    if any(k in rv for k in ("opt", "optimizer", "scaler", "sched")):
                        return False
        return True

    yaml_val_keys: set[str] = (
        set(getattr(symbol_table, "yaml_val_backed_test_keys", set()))
        if symbol_table is not None
        else set()
    )
    file_has_train_or_loader_ctx = bool(_FILE_TRAIN_OR_LOADER_CTX_RE.search(doc.source))
    file_has_hpo_ctx = bool(_HPO_LIB_OR_TRIAL_RE.search(doc.source))

    def _analyze_block(
        stmts: list[ast.stmt],
        *,
        test_tainted: dict[str, str],
        val_tainted: set[str],
        train_tainted: set[str],
        hf_train_carved: set[str],
        test_best_flags: set[str] | None = None,
        always_false_params: set[str] | None = None,
        in_test_step: bool = False,
        in_test_hook: bool = False,
        in_pure_test_fn: bool = False,
        in_no_grad: bool = False,
        in_test_loader_loop: bool = False,
        in_dict_key_loop: bool = False,
        in_train_epoch_loop: bool = False,
        in_val_gated_if: bool = False,
        in_flagged_test_if: bool = False,
    ) -> None:
        if test_best_flags is None:
            test_best_flags = set()
        if always_false_params is None:
            always_false_params = set()
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test) or _is_disabled_branch_cond(
                    stmt.test, symbol_table, always_false_params
                ):
                    _analyze_block(
                        stmt.orelse,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        hf_train_carved=hf_train_carved,
                        test_best_flags=test_best_flags,
                        always_false_params=always_false_params,
                        in_test_step=in_test_step,
                        in_test_hook=in_test_hook,
                        in_pure_test_fn=in_pure_test_fn,
                        in_no_grad=in_no_grad,
                        in_test_loader_loop=in_test_loader_loop,
                        in_dict_key_loop=in_dict_key_loop,
                        in_train_epoch_loop=in_train_epoch_loop,
                        in_val_gated_if=in_val_gated_if,
                        in_flagged_test_if=in_flagged_test_if,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    _analyze_block(
                        stmt.body,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        hf_train_carved=hf_train_carved,
                        test_best_flags=test_best_flags,
                        always_false_params=always_false_params,
                        in_test_step=in_test_step,
                        in_test_hook=in_test_hook,
                        in_pure_test_fn=in_pure_test_fn,
                        in_no_grad=in_no_grad,
                        in_test_loader_loop=in_test_loader_loop,
                        in_dict_key_loop=in_dict_key_loop,
                        in_train_epoch_loop=in_train_epoch_loop,
                        in_val_gated_if=in_val_gated_if,
                        in_flagged_test_if=in_flagged_test_if,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_low = stmt.name.lower()
                fn_test = dict(test_tainted)
                fn_val = set(val_tainted)
                fn_train = set(train_tainted)
                fn_best_flags = set(test_best_flags)
                fn_always_false: set[str] = set()
                for a in stmt.args.args:
                    fn_best_flags.discard(a.arg)
                    role = (
                        symbol_table.get_param_role(doc.path, stmt.name, a.arg)
                        if symbol_table is not None
                        else None
                    )
                    if symbol_table is not None and symbol_table.is_always_false_param(doc.path, stmt.name, a.arg):
                        fn_always_false.add(a.arg)
                    if role == "PROVEN_VAL" or a.arg.lower() in yaml_val_keys:
                        fn_val.add(a.arg)
                        fn_test.pop(a.arg, None)
                    elif role == "PROVEN_TEST":
                        fn_test[a.arg] = f"proven_test_arg:{a.arg}"
                        fn_val.discard(a.arg)
                    elif _TEST_VAR_RE.search(a.arg) and not _TEST_COUNT_OR_INDEX_RE.match(a.arg):
                        fn_test[a.arg] = f"arg:{a.arg}"
                    elif _TRAIN_VAR_RE.search(a.arg):
                        fn_train.add(a.arg)
                    elif _VAL_VAR_RE.search(a.arg):
                        fn_val.add(a.arg)

                # Optuna / Hyperopt objective(trial) leaking test set
                has_trial_arg = any(a.arg == "trial" for a in stmt.args.args)
                is_optuna = (
                    has_trial_arg
                    or fn_low in ("hpo_objective", "tune_objective")
                    or (fn_low == "objective" and file_has_hpo_ctx)
                )
                if is_optuna:
                    fn_hits = _expr_references_test(stmt, fn_test, fn_train, fn_val, ignore_split_bases=hf_train_carved)
                    if fn_hits:
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Test split evaluated inside hyperparameter optimization objective",
                            (
                                f"HPO objective `{stmt.name}()` references test-set variable(s) "
                                f"{', '.join(fn_hits)}, leaking test data into hyperparameter tuning."
                            ),
                            stmt.lineno,
                            {"pattern": "hpo_test_leakage", "function": stmt.name, "test_vars": fn_hits},
                        )

                _analyze_block(
                    stmt.body,
                    test_tainted=fn_test,
                    val_tainted=fn_val,
                    train_tainted=fn_train,
                    hf_train_carved=set(hf_train_carved),
                    test_best_flags=fn_best_flags,
                    always_false_params=fn_always_false,
                    in_test_step=(fn_low == "test_step"),
                    in_test_hook=bool(_TEST_END_HOOK_RE.search(fn_low)),
                    in_pure_test_fn=_fn_is_pure_test_eval(stmt),
                    in_no_grad=_has_no_grad_context(stmt),
                    in_test_loader_loop=False,
                    in_dict_key_loop=False,
                    in_train_epoch_loop=False,
                    in_val_gated_if=False,
                    in_flagged_test_if=False,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    hf_train_carved=set(hf_train_carved),
                    test_best_flags=set(test_best_flags),
                    in_test_step=False,
                    in_test_hook=False,
                    in_pure_test_fn=False,
                    in_no_grad=False,
                    in_test_loader_loop=False,
                    in_dict_key_loop=False,
                    in_train_epoch_loop=False,
                    in_val_gated_if=False,
                    in_flagged_test_if=False,
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            # Check assignments
            _aicv002_handle_assign(
                stmt,
                lineno,
                doc=doc,
                _emit=_emit,
                test_tainted=test_tainted,
                val_tainted=val_tainted,
                train_tainted=train_tainted,
                hf_train_carved=hf_train_carved,
                test_best_flags=test_best_flags,
                yaml_val_keys=yaml_val_keys,
                file_has_train_or_loader_ctx=file_has_train_or_loader_ctx,
                in_test_hook=in_test_hook,
                in_dict_key_loop=in_dict_key_loop,
                in_pure_test_fn=in_pure_test_fn,
                in_no_grad=in_no_grad,
                in_test_loader_loop=in_test_loader_loop,
                in_train_epoch_loop=in_train_epoch_loop,
                in_val_gated_if=in_val_gated_if,
            )
            _aicv002_inspect_direct_calls(
                stmt,
                lineno,
                doc=doc,
                _emit=_emit,
                test_tainted=test_tainted,
                val_tainted=val_tainted,
                train_tainted=train_tainted,
                hf_train_carved=hf_train_carved,
                test_best_flags=test_best_flags,
                hf_args_info=hf_args_info,
                any_hf_best_model=any_hf_best_model,
                any_hf_early_stop=any_hf_early_stop,
                file_calls_train=file_calls_train,
                in_test_step=in_test_step,
                in_flagged_test_if=in_flagged_test_if,
                in_val_gated_if=in_val_gated_if,
            )
            if isinstance(stmt, ast.If):
                _aicv002_handle_if_stmt(
                    stmt,
                    lineno,
                    doc=doc,
                    _emit=_emit,
                    _analyze_block=_analyze_block,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    hf_train_carved=hf_train_carved,
                    test_best_flags=test_best_flags,
                    always_false_params=always_false_params,
                    in_test_step=in_test_step,
                    in_test_hook=in_test_hook,
                    in_pure_test_fn=in_pure_test_fn,
                    in_no_grad=in_no_grad,
                    in_test_loader_loop=in_test_loader_loop,
                    in_dict_key_loop=in_dict_key_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                )
                continue

            if isinstance(stmt, ast.For):
                loop_test = dict(test_tainted)
                loop_val = set(val_tainted)
                loop_train = set(train_tainted)
                loop_best_flags = set(test_best_flags)
                iter_test = _expr_references_test(stmt.iter, test_tainted, train_tainted, val_tainted, ignore_split_bases=hf_train_carved)
                iter_val = _expr_references_val(stmt.iter, val_tainted, test_tainted)
                iter_train = _expr_references_train(stmt.iter, train_tainted)
                iter_is_test_loader = bool(
                    any(_TEST_LOADER_RE.search(nm) for nm in _collect_names_and_attrs(stmt.iter))
                )
                tgt_names_all = _collect_names(stmt.target)
                loop_is_dict_key = in_dict_key_loop or (
                    any(_DICT_KEY_LOOP_VAR_RE.match(tn) for tn in tgt_names_all)
                    or (isinstance(stmt.iter, ast.Call) and _get_call_name(stmt.iter) in ("keys", "items"))
                )
                loop_is_train_epoch = in_train_epoch_loop or (
                    not iter_is_test_loader
                    and not iter_test
                    and _stmts_have_training_activity(stmt.body)
                )
                if iter_test and not iter_val and not iter_train:
                    # Guard 1: never taint the integer index of `for idx, batch in enumerate(test_loader):`!
                    is_enum = isinstance(stmt.iter, ast.Call) and _get_call_name(stmt.iter) == "enumerate"
                    if is_enum and isinstance(stmt.target, (ast.Tuple, ast.List)) and len(stmt.target.elts) >= 2:
                        for elt in stmt.target.elts[1:]:
                            for tn in _collect_names(elt):
                                loop_test[tn] = f"iter_of:{iter_test[0]}"
                    else:
                        for tn in tgt_names_all:
                            if not _DICT_KEY_LOOP_VAR_RE.match(tn):
                                loop_test[tn] = f"iter_of:{iter_test[0]}"
                start_alert_idx = len(alerts)
                _analyze_block(
                    stmt.body,
                    test_tainted=loop_test,
                    val_tainted=loop_val,
                    train_tainted=loop_train,
                    hf_train_carved=set(hf_train_carved),
                    test_best_flags=loop_best_flags,
                    always_false_params=always_false_params,
                    in_test_step=in_test_step,
                    in_test_hook=in_test_hook,
                    in_pure_test_fn=in_pure_test_fn,
                    in_no_grad=in_no_grad,
                    in_test_loader_loop=(in_test_loader_loop or iter_is_test_loader),
                    in_dict_key_loop=loop_is_dict_key,
                    in_train_epoch_loop=loop_is_train_epoch,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                )
                # If a P0 checkpoint/model selection alert fired inside this training loop,
                # drop redundant P1 `best_epoch_test_cherry_pick` alerts from the same loop.
                if loop_is_train_epoch and not in_train_epoch_loop:
                    has_p0_ckpt = any(
                        a.priority == "P0"
                        and a.evidence.get("pattern")
                        in ("test_gated_checkpoint", "scheduler_step_test", "early_stopping_test")
                        for a in alerts[start_alert_idx:]
                    )
                    if has_p0_ckpt:
                        alerts[start_alert_idx:] = [
                            a
                            for a in alerts[start_alert_idx:]
                            if a.evidence.get("pattern") != "best_epoch_test_cherry_pick"
                        ]
                # Propagate test-tainted accumulator variables assigned inside `for ... in test_loader:`!
                if iter_test and not iter_val and not iter_train and not loop_is_dict_key:
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Assign):
                            for tn in _extract_assign_targets(sub.targets):
                                if not _TRAIN_VAR_RE.search(tn) and not _VAL_VAR_RE.search(tn) and not _NON_METRIC_COND_VAR_RE.match(tn):
                                    test_tainted[tn] = f"from_loop:{iter_test[0]}"
                        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                            tn = sub.target.id
                            if not _TRAIN_VAR_RE.search(tn) and not _VAL_VAR_RE.search(tn) and not _NON_METRIC_COND_VAR_RE.match(tn):
                                test_tainted[tn] = f"from_loop:{iter_test[0]}"
                continue

            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    hf_train_carved=hf_train_carved,
                    test_best_flags=test_best_flags,
                    always_false_params=always_false_params,
                    in_test_step=in_test_step,
                    in_test_hook=in_test_hook,
                    in_pure_test_fn=in_pure_test_fn,
                    in_no_grad=(in_no_grad or _has_no_grad_context(stmt)),
                    in_test_loader_loop=in_test_loader_loop,
                    in_dict_key_loop=in_dict_key_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                )
            elif isinstance(stmt, ast.While):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    hf_train_carved=hf_train_carved,
                    test_best_flags=test_best_flags,
                    always_false_params=always_false_params,
                    in_test_step=in_test_step,
                    in_test_hook=in_test_hook,
                    in_pure_test_fn=in_pure_test_fn,
                    in_no_grad=in_no_grad,
                    in_test_loader_loop=in_test_loader_loop,
                    in_dict_key_loop=in_dict_key_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                )
            elif isinstance(stmt, ast.Try):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    hf_train_carved=hf_train_carved,
                    test_best_flags=test_best_flags,
                    always_false_params=always_false_params,
                    in_test_step=in_test_step,
                    in_test_hook=in_test_hook,
                    in_pure_test_fn=in_pure_test_fn,
                    in_no_grad=in_no_grad,
                    in_test_loader_loop=in_test_loader_loop,
                    in_dict_key_loop=in_dict_key_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                )

    _analyze_block(
        tree.body,
        test_tainted={},
        val_tainted=set(yaml_val_keys),
        train_tainted=set(),
        hf_train_carved=set(),
    )

    # --- Sub-check: Missing `model.eval()` AND missing `torch.no_grad()`/`inference_mode()` on test_loader ---
    has_bn_drop = repo_has_bn_or_dropout or _doc_has_bn_or_dropout(doc)
    if has_bn_drop and not _is_tta_or_grad_script(doc):
        _check_missing_eval_and_no_grad(tree, doc, _emit)

    return alerts


def _extract_hf_args(call: ast.Call) -> dict[str, bool]:
    load_best = False
    metric_for_best = False
    do_train_false = False
    for kw in call.keywords:
        if kw.arg == "load_best_model_at_end" and _is_constant_true(kw.value):
            load_best = True
        elif kw.arg == "metric_for_best_model":
            if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                metric_for_best = True
        elif kw.arg == "do_train" and _is_constant_false(kw.value):
            do_train_false = True
    return {
        "load_best": load_best,
        "metric_for_best": metric_for_best,
        "do_train_false": do_train_false,
    }


def _check_missing_eval_and_no_grad(
    tree: ast.Module,
    doc: CodeDocument,
    emit_fn: Any,
) -> None:
    """Detect eval functions/loops iterating over `test_loader` lacking BOTH `model.eval()` AND `no_grad()`/`inference_mode()`."""
    live_nodes = _walk_live_nodes(tree)

    # 1. Identify helper functions that set eval mode (e.g. `def set_eval(m): m.eval()`)
    eval_helpers: set[str] = set()
    for n in live_nodes:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(n):
                if isinstance(sub, ast.Call):
                    cn = _get_call_name(sub)
                    if cn == "eval" or (cn == "train" and sub.args and _is_constant_false(sub.args[0])):
                        eval_helpers.add(n.name)
                        break

    # 2. Identify LightningModule class bodies (Lightning automatically handles eval() & no_grad())
    lightning_methods: set[int] = set()
    for n in live_nodes:
        if isinstance(n, ast.ClassDef):
            is_pl = any("lightning" in _get_full_attr_name(b).lower() for b in n.bases)
            if is_pl:
                for sub in n.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        lightning_methods.add(id(sub))

    # 3. Map callers of each function name to check if caller sets `.eval()` or wraps in `no_grad()`
    called_with_eval_or_nograd: set[str] = set()

    def _scan_callers(stmts: list[ast.stmt], has_eval_in_scope: bool, in_nograd: bool) -> None:
        local_eval = has_eval_in_scope
        for st in stmts:
            if isinstance(st, ast.If) and _is_constant_false(st.test):
                continue
            for c in _direct_calls_in_stmt(st):
                cn = _get_call_name(c)
                if cn == "eval" or (cn == "train" and c.args and _is_constant_false(c.args[0])) or cn in eval_helpers:
                    local_eval = True
                if local_eval or in_nograd:
                    called_with_eval_or_nograd.add(cn)
            if isinstance(st, (ast.With, ast.AsyncWith)):
                w_ng = in_nograd or _has_no_grad_context(st)
                _scan_callers(st.body, local_eval, w_ng)
            elif isinstance(st, (ast.For, ast.While)):
                _scan_callers(st.body, local_eval, in_nograd)
            elif isinstance(st, ast.If):
                _scan_callers(st.body, local_eval, in_nograd)
                _scan_callers(st.orelse, local_eval, in_nograd)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                f_ng = _has_no_grad_context(st)
                _scan_callers(st.body, False, f_ng)

    _scan_callers(tree.body, False, False)

    def _loop_runs_model_without_train(loop_node: ast.For) -> bool:
        has_model_fwd = False
        for sub in ast.walk(loop_node):
            if isinstance(sub, ast.Call):
                cn = _get_call_name(sub)
                if cn in ("backward", "zero_grad"):
                    return False
                if cn == "step" and isinstance(sub.func, ast.Attribute):
                    rv = _get_full_attr_name(sub.func.value).lower()
                    if any(k in rv for k in ("opt", "optimizer", "scaler")):
                        return False
                # Detect model forward call (`model(x)`, `self.net(x)`, `model.forward(x)`)
                full = _get_full_attr_name(sub.func)
                if cn == "forward" or _MODEL_CALL_NAME_RE.search(cn) or _MODEL_CALL_NAME_RE.search(full.split(".")[-1]):
                    if sub.args or sub.keywords:
                        has_model_fwd = True
        return has_model_fwd

    # 4. Inspect functions iterating over `test_loader` / `test_dataloader` / `test_dl`
    for n in live_nodes:
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if id(n) in lightning_methods:
            continue
        if n.name.lower() in ("test_step", "validation_step", "predict_step", "training_step"):
            continue
        if _TTA_OR_GRAD_NEEDED_RE.search(n.name):
            continue
        if n.name in called_with_eval_or_nograd:
            continue
        if _calls_eval_mode(n, eval_helpers) or _has_no_grad_context(n):
            continue

        # Does this function iterate over a `test_loader`?
        for sub in _walk_live_nodes(n):
            if isinstance(sub, ast.For):
                iter_names = _collect_names_and_attrs(sub.iter)
                loader_hits = [nm for nm in iter_names if _TEST_LOADER_RE.search(nm)]
                if loader_hits and _loop_runs_model_without_train(sub):
                    emit_fn(
                        "HIGH",
                        "P1",
                        f"Test evaluation `{n.name}()` missing both `model.eval()` and `torch.no_grad()`",
                        (
                            f"Function `{n.name}()` iterates over `{loader_hits[0]}` while BatchNorm/Dropout "
                            f"layers are present, without calling `model.eval()` or entering "
                            f"`torch.no_grad()` / `torch.inference_mode()`."
                        ),
                        n.lineno,
                        {
                            "pattern": "missing_eval_and_no_grad",
                            "function": n.name,
                            "loader": loader_hits[0],
                        },
                    )
                    break

    # 5. Also check top-level `for ... in test_loader:` loops (outside functions)
    top_eval_seen = False
    for stmt in tree.body:
        if isinstance(stmt, ast.If) and _is_constant_false(stmt.test):
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, (ast.With, ast.AsyncWith)) and _has_no_grad_context(stmt):
            continue
        if _calls_eval_mode(stmt, eval_helpers):
            top_eval_seen = True
        if isinstance(stmt, ast.For) and not top_eval_seen and not _has_no_grad_context(stmt):
            iter_names = _collect_names_and_attrs(stmt.iter)
            loader_hits = [nm for nm in iter_names if _TEST_LOADER_RE.search(nm)]
            if loader_hits and _loop_runs_model_without_train(stmt):
                emit_fn(
                    "HIGH",
                    "P1",
                    f"Top-level test loop on `{loader_hits[0]}` missing both `model.eval()` and `torch.no_grad()`",
                    (
                        f"Test loop at {doc.format_location(stmt.lineno)} iterates over `{loader_hits[0]}` "
                        f"with BatchNorm/Dropout present, without calling `model.eval()` or `torch.no_grad()`."
                    ),
                    stmt.lineno,
                    {"pattern": "missing_eval_and_no_grad", "loader": loader_hits[0]},
                )
