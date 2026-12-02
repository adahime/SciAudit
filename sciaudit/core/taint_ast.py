"""Universal Python AST Dataflow & Taint Analyzer (sciaudit.core.taint_ast).

Tracks train/val/test split boundaries and data provenance across Python scripts
and Jupyter notebooks (.ipynb), detecting 5 high-precision ML integrity defects
while automatically ignoring comments, dead code (`if False:`), and Pipeline-wrapped
transformers:

  - CORE-TAINT-001: Pre-split fit / fit_transform / fit_resample on full dataset X
  - CORE-TAINT-002: Direct fit / fit_transform / fit_resample on X_test / test data
  - CORE-TAINT-003: X_test / test_loader (or val=test alias) flowing into eval_set,
                    validation_data, early_stopping, hyperparameter search, or gating
                    torch.save / checkpoint / best-metric selection
  - CORE-TAINT-004: np.delete(permuted_indices, test_indices) positional-deletion bug
  - CORE-TAINT-005: Fixed-seed bootstrap / resampling loop resetting RNG to a constant
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import re
from typing import Any

from ..types import Alert, CodeDocument
from .ast_utils import is_boolean_or_filter_expr

from .taint_helpers import (
    _STATEFUL_PREPROCESSORS,
    _SPLIT_FUNCS,
    _GROUP_OR_SCAFFOLD_SPLITTERS,
    _TEMPORAL_SPLITTERS,
    _ACTUAL_SPLIT_EXEC_FUNCS,
    _PIPELINE_CONTAINERS,
    _TEST_VAR_RE,
    _VAL_ALIAS_TARGET_RE,
    _TEST_ALIAS_SOURCE_RE,
    _VAL_VAR_RE,
    _SCALAR_SIZE_TEST_RE,
    _SPLIT_FACTORY_FN_RE,
    _POST_TRAIN_EVAL_FUNCS,
    _TRAIN_VAR_RE,
    _CALL_TRAIN_ARG_RE,
    _FIT_GUARD_VAR_RE,
    _SCALER_PARAM_RE,
    _SPLIT_GUARD_LITERALS,
    _EVAL_HELPER_TOKENS,
    _NON_EVAL_PREFIXES,
    _SPLIT_KW_NAMES,
    _TEST_SPLIT_LITERAL_RE,
    _VAL_SPLIT_LITERAL_RE,
    _TRAIN_SPLIT_LITERAL_RE,
    _BEST_VAR_RE,
    _CHECKPOINT_SINK_FUNCS,
    _SAVE_FUNCS,
    _BEST_FLAG_KW_NAMES,
    _SEED_CALLS,
    _RESAMPLE_OR_RAND_CALLS,
    _LOOP_MODEL_ITER_RE,
    _LOOP_BOOT_RE,
    _PERMUTED_IDX_VAR_RE,
    _SPLITTER_OBJ_RE,
    TaintAnalysisFacts,
    _get_call_name,
    _get_full_attr_name,
    _collect_names,
    _collect_names_and_attrs,
    _extract_assign_targets,
    _is_constant_false,
    _is_constant_true,
    _is_constant_expr,
    _is_inside_pipeline,
    _is_positional_index_expr,
    _is_permutation_call,
    _get_self_attr_key,
    _extract_assign_target_keys,
    _collect_names_and_self_attrs,
    _split_ident_tokens,
    _classify_split_literal,
    _get_eval_split_kind,
    _eval_split_in_assign_rhs,
    _is_checkpoint_sink_call,
    _collect_non_negated_flag_refs,
    _block_checkpoint_sink_status,
    _is_size_or_shape_context,
    _FittingCallableInfo,
    _branch_fit_vs_transform,
    _is_fit_guard_if,
    _is_actual_split_call,
    _scan_callable_for_presplit_fit,
    _collect_fitting_callables,
    _call_site_is_train_or_disabled,
    _is_camel_class_name,
    _direct_calls_in_stmt,
    _check_fixed_seed_loop,
)
from .taint_column_flow import (
    _collect_splitting_callables,
    _expr_reduction_sources,
    _extract_container_target_keys,
    apply_column_and_concat_assignment_rules,
)


@dataclass
class _TaintState:
    """Mutable intra-procedural taint & split-boundary dataflow state."""

    preprocessors: dict[str, str] = field(default_factory=dict)
    fitted_pre_split_objs: dict[str, tuple[str, str, int]] = field(default_factory=dict)
    pre_split_vars: dict[str, tuple[str, int]] = field(default_factory=dict)
    pre_split_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    test_tainted: dict[str, str] = field(default_factory=dict)
    val_tainted: set[str] = field(default_factory=set)
    train_tainted: set[str] = field(default_factory=set)
    best_flag_test_tainted: dict[str, tuple[list[str], int]] = field(default_factory=dict)
    permuted_vars: dict[str, int] = field(default_factory=dict)
    permuted_subsets: dict[str, tuple[str, int]] = field(default_factory=dict)
    pipeline_objs: dict[str, str] = field(default_factory=dict)
    search_cv_objs: set[str] = field(default_factory=set)
    custom_class_objs: dict[str, str] = field(default_factory=dict)
    split_source_vars: set[str] = field(default_factory=set)
    train_fitted_vars: dict[str, tuple[str, int]] = field(default_factory=dict)
    reduction_stats: dict[str, tuple[str, set[str], int]] = field(default_factory=dict)
    file_test_vars: set[str] = field(default_factory=set)
    combined_train_test_vars: set[str] = field(default_factory=set)
    contaminated_combined_vars: dict[str, tuple[str, int]] = field(default_factory=dict)
    cv_fold_idx_vars: set[str] = field(default_factory=set)
    split_seen_line: int | None = None
    in_loop: bool = False
    loop_depth: int = 0
    enclosing_test_cmp_vars: tuple[str, ...] = ()
    enclosing_func_name: str = ""

    def clone_for_nested_def(
        self,
        *,
        test_tainted: dict[str, str] | None = None,
        val_tainted: set[str] | None = None,
        train_tainted: set[str] | None = None,
        enclosing_func_name: str = "",
    ) -> _TaintState:
        return _TaintState(
            preprocessors=dict(self.preprocessors),
            fitted_pre_split_objs=dict(self.fitted_pre_split_objs),
            pre_split_vars=dict(self.pre_split_vars),
            pre_split_meta=dict(self.pre_split_meta),
            test_tainted=test_tainted if test_tainted is not None else dict(self.test_tainted),
            val_tainted=val_tainted if val_tainted is not None else set(self.val_tainted),
            train_tainted=train_tainted if train_tainted is not None else set(self.train_tainted),
            best_flag_test_tainted={},
            permuted_vars=dict(self.permuted_vars),
            permuted_subsets=dict(self.permuted_subsets),
            pipeline_objs=dict(self.pipeline_objs),
            search_cv_objs=set(self.search_cv_objs),
            custom_class_objs=dict(self.custom_class_objs),
            split_source_vars=set(self.split_source_vars),
            train_fitted_vars=dict(self.train_fitted_vars),
            reduction_stats=dict(self.reduction_stats),
            file_test_vars=set(self.file_test_vars),
            combined_train_test_vars=set(self.combined_train_test_vars),
            contaminated_combined_vars=dict(self.contaminated_combined_vars),
            cv_fold_idx_vars=set(),
            split_seen_line=None,
            in_loop=False,
            loop_depth=0,
            enclosing_test_cmp_vars=(),
            enclosing_func_name=enclosing_func_name,
        )

    def share_for_child_block(
        self,
        *,
        best_flag_test_tainted: dict[str, tuple[list[str], int]] | None = None,
        in_loop: bool | None = None,
        loop_depth: int | None = None,
        enclosing_test_cmp_vars: tuple[str, ...] | None = None,
        enclosing_func_name: str = "",
    ) -> _TaintState:
        return _TaintState(
            preprocessors=self.preprocessors,
            fitted_pre_split_objs=self.fitted_pre_split_objs,
            pre_split_vars=self.pre_split_vars,
            pre_split_meta=self.pre_split_meta,
            test_tainted=self.test_tainted,
            val_tainted=self.val_tainted,
            train_tainted=self.train_tainted,
            best_flag_test_tainted=(
                best_flag_test_tainted if best_flag_test_tainted is not None else self.best_flag_test_tainted
            ),
            permuted_vars=self.permuted_vars,
            permuted_subsets=self.permuted_subsets,
            pipeline_objs=self.pipeline_objs,
            search_cv_objs=self.search_cv_objs,
            custom_class_objs=self.custom_class_objs,
            split_source_vars=self.split_source_vars,
            train_fitted_vars=self.train_fitted_vars,
            reduction_stats=self.reduction_stats,
            file_test_vars=self.file_test_vars,
            combined_train_test_vars=self.combined_train_test_vars,
            contaminated_combined_vars=self.contaminated_combined_vars,
            cv_fold_idx_vars=self.cv_fold_idx_vars,
            split_seen_line=self.split_seen_line,
            in_loop=self.in_loop if in_loop is None else in_loop,
            loop_depth=self.loop_depth if loop_depth is None else loop_depth,
            enclosing_test_cmp_vars=(
                self.enclosing_test_cmp_vars if enclosing_test_cmp_vars is None else enclosing_test_cmp_vars
            ),
            enclosing_func_name=enclosing_func_name,
        )


class _TaintScanner:
    """Flow-sensitive AST & inter-procedural taint analyzer for a single Python CodeDocument."""

    def __init__(
        self,
        doc: CodeDocument,
        tree: ast.AST,
        parent_map: dict[ast.AST, ast.AST],
        symbol_table: Any | None = None,
    ) -> None:
        self.doc = doc
        self.tree = tree
        self.parent_map = parent_map
        self.symbol_table = symbol_table
        self.facts = TaintAnalysisFacts()
        self.alerts: list[Alert] = []
        self._seen_keys: set[tuple[str, int]] = set()
        self.yaml_val_keys: set[str] = (
            set(symbol_table.yaml_val_backed_test_keys) if symbol_table is not None else set()
        )
        self.yaml_disabled: set[str] = (
            set(symbol_table.yaml_disabled_flags) if symbol_table is not None else set()
        )
        self.splitter_vars = self._collect_module_facts()
        self.fitting_callables = _collect_fitting_callables(tree, parent_map, self.splitter_vars)
        self.splitting_funcs, self.splitting_methods = _collect_splitting_callables(tree, self.splitter_vars)
        self.splitting_classes = {cls_name for (cls_name, _) in self.splitting_methods}

    def _emit(
        self,
        rule_id: str,
        severity: str,
        priority: str,
        title: str,
        message: str,
        lineno: int,
        evidence: dict[str, Any],
    ) -> None:
        key = (rule_id, lineno)
        if key in self._seen_keys:
            return
        self._seen_keys.add(key)
        self.alerts.append(
            Alert(
                rule_id=rule_id,
                severity=severity,  # type: ignore[arg-type]
                priority=priority,  # type: ignore[arg-type]
                domain="core",
                module="taint_ast",
                title=title,
                message=message,
                file=self.doc.path,
                location=self.doc.format_location(lineno),
                evidence=evidence,
            )
        )

    def _collect_module_facts(self) -> set[str]:
        splitter_vars: set[str] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                vcname = _get_call_name(node.value)
                if vcname in _SPLIT_FUNCS or vcname in _GROUP_OR_SCAFFOLD_SPLITTERS:
                    splitter_vars.update(_extract_assign_targets(node.targets))
            if isinstance(node, ast.Call):
                cname = _get_call_name(node)
                if cname in _PIPELINE_CONTAINERS:
                    self.facts.has_pipeline = True
                if cname in _STATEFUL_PREPROCESSORS:
                    self.facts.preprocessors_used.add(cname)
                if cname in _SPLIT_FUNCS:
                    self.facts.splitters_used.add(cname)
                    if cname in _GROUP_OR_SCAFFOLD_SPLITTERS:
                        self.facts.has_group_or_scaffold_split = True
                    elif cname in _TEMPORAL_SPLITTERS:
                        self.facts.has_temporal_split = True
                    elif cname == "train_test_split":
                        shuffle_false = any(
                            kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                            for kw in node.keywords
                        )
                        if shuffle_false:
                            self.facts.has_temporal_split = True
                        else:
                            self.facts.has_random_split = True
                    elif cname in (
                        "KFold",
                        "StratifiedKFold",
                        "ShuffleSplit",
                        "StratifiedShuffleSplit",
                        "RepeatedKFold",
                        "RepeatedStratifiedKFold",
                        "RandomSplitter",
                        "random_split",
                    ):
                        self.facts.has_random_split = True
                elif cname in _GROUP_OR_SCAFFOLD_SPLITTERS:
                    self.facts.splitters_used.add(cname)
                    self.facts.has_group_or_scaffold_split = True
            elif isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    if alias.name in _GROUP_OR_SCAFFOLD_SPLITTERS:
                        self.facts.has_group_or_scaffold_split = True
        return splitter_vars

    def _is_disabled_guard_expr(self, test_expr: ast.AST, enclosing_func_name: str) -> bool:
        if self.symbol_table is None:
            return False
        if self.yaml_disabled:
            attr_path = _get_full_attr_name(test_expr)
            if attr_path:
                parts = attr_path.split(".")
                for i in range(len(parts) - 1):
                    if ".".join(parts[i:]) in self.yaml_disabled:
                        return True
        if enclosing_func_name and isinstance(test_expr, ast.Name):
            if self.symbol_table.is_always_false_param(self.doc.path, enclosing_func_name, test_expr.id):
                return True
        return False

    @staticmethod
    def _expr_has_val(expr: ast.AST, state: _TaintState) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name):
                if sub.id in state.test_tainted:
                    continue
                if sub.id in state.val_tainted or _VAL_VAR_RE.search(sub.id):
                    return True
            elif isinstance(sub, ast.Attribute):
                skey = _get_self_attr_key(sub)
                if skey and skey in state.test_tainted:
                    continue
                if (skey and skey in state.val_tainted) or _VAL_VAR_RE.search(sub.attr):
                    return True
        return False

    @staticmethod
    def _expr_is_test_tainted(expr: ast.AST, state: _TaintState) -> list[str]:
        hits: list[str] = []
        stack: list[ast.AST] = [expr]
        while stack:
            sub = stack.pop()
            if isinstance(sub, ast.Call) and _get_call_name(sub) == "len":
                continue
            if isinstance(sub, ast.Name):
                n = sub.id
                if _SCALAR_SIZE_TEST_RE.match(n) or _SPLIT_FACTORY_FN_RE.search(n):
                    continue
                if n in state.test_tainted:
                    hits.append(n)
                elif _TEST_VAR_RE.search(n) and n not in state.train_tainted and n not in state.val_tainted:
                    hits.append(n)
            elif isinstance(sub, ast.Attribute):
                skey = _get_self_attr_key(sub)
                if skey:
                    if _SCALAR_SIZE_TEST_RE.match(sub.attr) or _SPLIT_FACTORY_FN_RE.search(sub.attr):
                        pass
                    elif skey in state.test_tainted:
                        hits.append(skey)
                    elif (
                        _TEST_VAR_RE.search(sub.attr)
                        and skey not in state.train_tainted
                        and skey not in state.val_tainted
                        and sub.attr not in state.train_tainted
                        and sub.attr not in state.val_tainted
                    ):
                        hits.append(skey)
            stack.extend(ast.iter_child_nodes(sub))
        return sorted(set(hits))

    def _extract_test_tainted_comparison(self, expr: ast.AST, state: _TaintState) -> list[str]:
        if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
            or_hits: list[str] = []
            for br in expr.values:
                or_hits.extend(self._extract_test_tainted_comparison(br, state))
            return sorted(set(or_hits))

        def _single_cmp_hits(sub: ast.Compare) -> list[str]:
            if not any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in sub.ops):
                return []
            local_hits: list[str] = []
            for leaf in ast.walk(sub):
                if _is_size_or_shape_context(leaf, self.parent_map, sub):
                    continue
                if isinstance(leaf, ast.Name):
                    n = leaf.id
                    if _SCALAR_SIZE_TEST_RE.match(n) or _SPLIT_FACTORY_FN_RE.search(n):
                        continue
                    if n in state.test_tainted:
                        local_hits.append(n)
                    elif _TEST_VAR_RE.search(n) and n not in state.train_tainted and n not in state.val_tainted:
                        local_hits.append(n)
                elif isinstance(leaf, ast.Attribute):
                    skey = _get_self_attr_key(leaf)
                    if skey:
                        if _SCALAR_SIZE_TEST_RE.match(leaf.attr) or _SPLIT_FACTORY_FN_RE.search(leaf.attr):
                            continue
                        if skey in state.test_tainted:
                            local_hits.append(skey)
                        elif (
                            _TEST_VAR_RE.search(leaf.attr)
                            and skey not in state.train_tainted
                            and skey not in state.val_tainted
                            and leaf.attr not in state.train_tainted
                            and leaf.attr not in state.val_tainted
                        ):
                            local_hits.append(skey)
            return local_hits

        if self._expr_has_val(expr, state):
            if isinstance(expr, ast.Compare):
                cmp_names = _collect_names(expr)
                val_like = [
                    n for n in cmp_names
                    if n not in state.test_tainted and (n in state.val_tainted or _VAL_VAR_RE.search(n))
                ]
                if val_like and all(re.match(r"^(?:min|max|best)_", n, re.I) for n in val_like):
                    return sorted(set(_single_cmp_hits(expr)))
            return []

        hits: list[str] = []
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Compare):
                hits.extend(_single_cmp_hits(sub))
        return sorted(set(hits))

    @staticmethod
    def _resolve_preprocessor(call_node: ast.Call, state: _TaintState) -> str:
        if not isinstance(call_node.func, ast.Attribute):
            return ""
        recv = call_node.func.value
        if isinstance(recv, ast.Call):
            inner = _get_call_name(recv)
            if inner in _STATEFUL_PREPROCESSORS:
                return inner
        elif isinstance(recv, ast.Name):
            return state.preprocessors.get(recv.id, "")
        else:
            skey = _get_self_attr_key(recv)
            if skey:
                return state.preprocessors.get(skey, "")
        return ""

    def _handle_function_def(self, stmt: ast.FunctionDef | ast.AsyncFunctionDef, state: _TaintState) -> None:
        fn_test = dict(state.test_tainted)
        fn_train = set(state.train_tainted)
        fn_val = set(state.val_tainted)
        for arg in stmt.args.args:
            aname = arg.arg
            prov = (
                self.symbol_table.get_param_role(self.doc.path, stmt.name, aname)
                if self.symbol_table is not None
                else None
            )
            if prov == "PROVEN_VAL" or aname.lower() in self.yaml_val_keys:
                fn_val.add(aname)
                fn_test.pop(aname, None)
            elif prov == "PROVEN_TEST":
                fn_test[aname] = f"interproc_callsite:{aname}"
                fn_val.discard(aname)
            elif _TEST_VAR_RE.search(aname):
                fn_test[aname] = f"arg:{aname}"
            elif _TRAIN_VAR_RE.search(aname):
                fn_train.add(aname)
            elif _VAL_ALIAS_TARGET_RE.match(aname) or _VAL_VAR_RE.search(aname):
                fn_val.add(aname)

        has_trial_arg = any(a.arg == "trial" for a in stmt.args.args)
        has_hpo_ctx = bool(
            re.search(
                r"\b(?:optuna|hyperopt|skopt|fmin|create_study|study\.optimize|trial\.suggest_)\b",
                self.doc.source,
            )
        )
        is_optuna_obj = (has_trial_arg and (has_hpo_ctx or "suggest_" in ast.dump(stmt))) or (
            "objective" in stmt.name.lower() and (has_trial_arg or has_hpo_ctx)
        )
        if is_optuna_obj:
            scalar_size_re = re.compile(
                r"^(?:len|n|num|cnt|count|size|shape|dim|idx|index|indices|ratio|frac|split|batch)_?test"
                r"|^test_?(?:len|length|size|count|cnt|num|ratio|frac|dim|shape|idx|indices|ids|start|end)$",
                re.IGNORECASE,
            )
            fn_names = _collect_names(stmt)
            test_hits = sorted(
                n for n in fn_names
                if _TEST_VAR_RE.search(n) and not scalar_size_re.search(n) and n not in fn_val
            )
            if test_hits:
                self._emit(
                    "CORE-TAINT-003",
                    "CRITICAL",
                    "P0",
                    "Test set evaluated inside hyperparameter optimization objective",
                    f"Hyperparameter objective `{stmt.name}()` references test-set variable(s) "
                    f"{', '.join(test_hits)}, leaking test labels into tuning.",
                    stmt.lineno,
                    {"function": stmt.name, "test_vars": test_hits},
                )

        self._analyze_block(
            stmt.body,
            state.clone_for_nested_def(
                test_tainted=fn_test,
                val_tainted=fn_val,
                train_tainted=fn_train,
                enclosing_func_name=stmt.name,
            ),
        )

    def _handle_val_alias_and_split_unpack(
        self,
        raw_targets: list[ast.expr],
        assign_target_keys: list[str],
        assign_value: ast.expr,
        lineno: int,
        state: _TaintState,
    ) -> None:
        if (
            len(raw_targets) == 1
            and isinstance(raw_targets[0], ast.Name)
            and not is_boolean_or_filter_expr(assign_value)
        ):
            tgt_name = raw_targets[0].id
            src_names = _collect_names(assign_value)
            call_ctor_name = (
                assign_value.func.id
                if isinstance(assign_value, ast.Call)
                and isinstance(assign_value.func, ast.Name)
                and _is_camel_class_name(assign_value.func.id)
                else ""
            )
            is_mask_filtered_valid = (
                tgt_name.lower().startswith("valid_")
                and isinstance(assign_value, ast.Subscript)
                and any(
                    tok in n.lower()
                    for n in _collect_names(assign_value.slice)
                    for tok in ("mask", "isnan", "isfinite", "finite", "nonpad", "non_pad")
                )
            )
            if _VAL_ALIAS_TARGET_RE.match(tgt_name) and not is_mask_filtered_valid and not (
                tgt_name.lower() == "valid" and not isinstance(assign_value, (ast.Name, ast.Subscript))
            ):
                direct_test_src = [
                    n
                    for n in src_names
                    if n != call_ctor_name
                    and (n in state.test_tainted or (not _is_camel_class_name(n) and _TEST_ALIAS_SOURCE_RE.match(n)))
                    and n not in state.val_tainted
                    and n.lower() not in self.yaml_val_keys
                ]
                if direct_test_src and not any(_TRAIN_VAR_RE.search(n) for n in src_names):
                    state.test_tainted[tgt_name] = f"alias_of:{direct_test_src[0]}"
                    state.val_tainted.discard(tgt_name)
                    self._emit(
                        "CORE-TAINT-003",
                        "CRITICAL",
                        "P0",
                        "Validation split aliased directly to test split",
                        f"Validation variable `{tgt_name}` is assigned directly from test variable "
                        f"`{direct_test_src[0]}` at {self.doc.format_location(lineno)}, collapsing test and validation.",
                        lineno,
                        {"target": tgt_name, "source": direct_test_src[0], "pattern": "val_equals_test_alias"},
                    )
        elif (
            len(raw_targets) == 1
            and isinstance(raw_targets[0], (ast.Tuple, ast.List))
            and isinstance(assign_value, (ast.Tuple, ast.List))
        ):
            for t_elt, v_elt in zip(raw_targets[0].elts, assign_value.elts):
                if isinstance(t_elt, ast.Name) and _VAL_ALIAS_TARGET_RE.match(t_elt.id):
                    v_names = _collect_names(v_elt)
                    direct_test_src = [
                        n for n in v_names if n in state.test_tainted or _TEST_ALIAS_SOURCE_RE.match(n)
                    ]
                    if direct_test_src:
                        state.test_tainted[t_elt.id] = f"alias_of:{direct_test_src[0]}"
                        state.val_tainted.discard(t_elt.id)
                        self._emit(
                            "CORE-TAINT-003",
                            "CRITICAL",
                            "P0",
                            "Validation split aliased directly to test split",
                            f"Validation variable `{t_elt.id}` is unpacked directly from test variable "
                            f"`{direct_test_src[0]}` at {self.doc.format_location(lineno)}.",
                            lineno,
                            {"target": t_elt.id, "source": direct_test_src[0], "pattern": "val_equals_test_alias"},
                        )

        if not isinstance(assign_value, ast.Call):
            return
        cname = _get_call_name(assign_value)
        if cname == "train_test_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
            for idx_e, elt in enumerate(raw_targets[0].elts):
                if isinstance(elt, ast.Name):
                    if idx_e % 2 == 0:
                        state.train_tainted.add(elt.id)
                        state.test_tainted.pop(elt.id, None)
                    elif _VAL_ALIAS_TARGET_RE.match(elt.id) or _VAL_VAR_RE.search(elt.id):
                        state.val_tainted.add(elt.id)
                        state.test_tainted.pop(elt.id, None)
                    else:
                        state.test_tainted[elt.id] = f"train_test_split@line{lineno}"
        elif cname == "random_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
            elts = raw_targets[0].elts
            if len(elts) == 2 and isinstance(elts[0], ast.Name) and isinstance(elts[1], ast.Name):
                state.train_tainted.add(elts[0].id)
                if _VAL_ALIAS_TARGET_RE.match(elts[1].id):
                    state.val_tainted.add(elts[1].id)
                else:
                    state.test_tainted[elts[1].id] = f"random_split@line{lineno}"
            elif len(elts) >= 3:
                if isinstance(elts[0], ast.Name):
                    state.train_tainted.add(elts[0].id)
                if isinstance(elts[1], ast.Name):
                    state.val_tainted.add(elts[1].id)
                if isinstance(elts[-1], ast.Name):
                    state.test_tainted[elts[-1].id] = f"random_split@line{lineno}"
        elif (
            isinstance(assign_value.func, ast.Attribute)
            and isinstance(assign_value.func.value, ast.Name)
            and assign_value.func.value.id in state.custom_class_objs
        ):
            c_cls = state.custom_class_objs[assign_value.func.value.id]
            minfo = self.splitting_methods.get((c_cls, cname))
            if minfo is not None and minfo.returns_split and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                elts = raw_targets[0].elts
                if len(elts) >= 2 and isinstance(elts[0], ast.Name) and isinstance(elts[-1], ast.Name):
                    state.train_tainted.add(elts[0].id)
                    if _VAL_ALIAS_TARGET_RE.match(elts[-1].id):
                        state.val_tainted.add(elts[-1].id)
                    else:
                        state.test_tainted[elts[-1].id] = f"{c_cls}.{cname}@line{lineno}"
        if self.symbol_table is not None and cname not in ("train_test_split", "random_split"):
            fsum = self.symbol_table.lookup_summary(self.doc.path, assign_value)
            if fsum is not None:
                if (
                    fsum.returns_presplit_scaled
                    and not _is_inside_pipeline(self.parent_map, assign_value)
                    and not _call_site_is_train_or_disabled(assign_value, state.train_tainted)
                ):
                    for tkey in (assign_target_keys or _extract_container_target_keys(raw_targets)):
                        state.pre_split_vars[tkey] = (
                            f"{fsum.name}() ({fsum.returns_presplit_scaled})",
                            lineno,
                        )
                if (
                    fsum.returns_split_tuple
                    and len(raw_targets) == 1
                    and isinstance(raw_targets[0], (ast.Tuple, ast.List))
                ):
                    for idx_e, elt in enumerate(raw_targets[0].elts):
                        if isinstance(elt, ast.Name):
                            if idx_e % 2 == 0:
                                state.train_tainted.add(elt.id)
                                state.test_tainted.pop(elt.id, None)
                            elif _VAL_ALIAS_TARGET_RE.match(elt.id) or _VAL_VAR_RE.search(elt.id):
                                state.val_tainted.add(elt.id)
                                state.test_tainted.pop(elt.id, None)
                            else:
                                state.test_tainted[elt.id] = f"interproc_split:{fsum.name}@line{lineno}"

    def _handle_assignment(self, stmt: ast.stmt, lineno: int, state: _TaintState) -> None:
        assign_targets: list[str] = []
        assign_target_keys: list[str] = []
        assign_value: ast.expr | None = None
        raw_targets: list[ast.expr] = []

        if isinstance(stmt, ast.Assign):
            raw_targets = list(stmt.targets)
            assign_targets = _extract_assign_targets(raw_targets)
            assign_target_keys = _extract_assign_target_keys(raw_targets)
            assign_value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            raw_targets = [stmt.target]
            assign_targets = _extract_assign_targets(raw_targets)
            assign_target_keys = _extract_assign_target_keys(raw_targets)
            assign_value = stmt.value
        elif isinstance(stmt, ast.AugAssign):
            aug_key = (
                stmt.target.id
                if isinstance(stmt.target, ast.Name)
                else _get_self_attr_key(stmt.target)
            )
            if aug_key and not _TRAIN_VAR_RE.search(aug_key):
                aug_test = self._expr_is_test_tainted(stmt.value, state)
                if aug_test and not self._expr_has_val(stmt.value, state):
                    state.test_tainted[aug_key] = f"derived_from:{aug_test[0]}"
                    state.val_tainted.discard(aug_key)

        if assign_value is None:
            return

        container_target_keys = _extract_container_target_keys(raw_targets)
        effective_targets = assign_target_keys or container_target_keys
        rhs_all_refs = _collect_names_and_self_attrs(assign_value)
        is_actual_split_rhs = isinstance(assign_value, ast.Call) and _is_actual_split_call(
            assign_value, self.splitter_vars
        )
        if assign_target_keys and not container_target_keys and not is_actual_split_rhs:
            has_pre_ref = any(r in state.pre_split_vars for r in rhs_all_refs)
            has_tr_fit_ref = any(r in state.train_fitted_vars for r in rhs_all_refs)
            has_comb_ref = any(r in state.contaminated_combined_vars for r in rhs_all_refs)
            for tkey in assign_target_keys:
                if tkey not in rhs_all_refs:
                    if not has_pre_ref:
                        state.pre_split_vars.pop(tkey, None)
                        state.pre_split_meta.pop(tkey, None)
                    if not has_tr_fit_ref:
                        state.train_fitted_vars.pop(tkey, None)
                    if not has_comb_ref:
                        state.contaminated_combined_vars.pop(tkey, None)
                        state.combined_train_test_vars.discard(tkey)

        self._handle_val_alias_and_split_unpack(
            raw_targets, assign_target_keys, assign_value, lineno, state
        )

        if isinstance(assign_value, ast.Call):
            cname = _get_call_name(assign_value)
            if cname in _STATEFUL_PREPROCESSORS and not _is_inside_pipeline(self.parent_map, assign_value):
                for tkey in assign_target_keys:
                    state.preprocessors[tkey] = cname
                    state.fitted_pre_split_objs.pop(tkey, None)

            if (
                isinstance(assign_value.func, ast.Name)
                and cname in self.fitting_callables
                and not _is_inside_pipeline(self.parent_map, assign_value)
                and not _call_site_is_train_or_disabled(assign_value, state.train_tainted)
            ):
                arg_refs = _collect_names(assign_value) - {cname}
                if not any(
                    n in state.train_tainted or n in state.cv_fold_idx_vars or _TRAIN_VAR_RE.search(n)
                    for n in arg_refs
                ):
                    fc = self.fitting_callables[cname]
                    label = (
                        f"{fc.name}.__init__ ({fc.transformer})"
                        if fc.kind == "class"
                        else f"{fc.name}() ({fc.transformer})"
                    )
                    meta = {
                        "callable": fc.name,
                        "callable_kind": fc.kind,
                        "callable_fit_line": fc.fit_line,
                        "inner_transformer": fc.transformer,
                    }
                    for tkey in effective_targets:
                        state.pre_split_vars[tkey] = (label, lineno)
                        state.pre_split_meta[tkey] = meta

            if _is_permutation_call(assign_value):
                for tname in assign_targets:
                    state.permuted_vars[tname] = lineno

            if cname in ("fit_transform", "fit_resample", "fit_sample", "fit", "transform") and not _is_inside_pipeline(
                self.parent_map, assign_value
            ):
                t_cls = self._resolve_preprocessor(assign_value, state)
                is_pipe_obj = False
                recv_name = ""
                if isinstance(assign_value.func, ast.Attribute):
                    if isinstance(assign_value.func.value, ast.Name):
                        recv_name = assign_value.func.value.id
                    else:
                        recv_name = _get_self_attr_key(assign_value.func.value)
                if not t_cls and recv_name in state.pipeline_objs and cname == "fit_transform":
                    t_cls = state.pipeline_objs[recv_name]
                    is_pipe_obj = True
                arg0 = assign_value.args[0] if assign_value.args else None
                arg0_names = _collect_names(arg0) if arg0 is not None else set()
                arg0_test = self._expr_is_test_tainted(arg0, state) if arg0 is not None else []
                arg0_is_train = any(
                    n in state.train_tainted or n in state.cv_fold_idx_vars or _TRAIN_VAR_RE.search(n)
                    for n in arg0_names
                )
                arg0_is_comb = any(
                    n in state.combined_train_test_vars or n in state.contaminated_combined_vars
                    for n in arg0_names
                )

                if t_cls and cname in ("fit_transform", "fit_resample", "fit_sample", "fit"):
                    if arg0_is_comb:
                        for tkey in effective_targets:
                            state.contaminated_combined_vars[tkey] = (f"{t_cls}.{cname}", lineno)
                    elif arg0_test and not arg0_is_train:
                        self._emit(
                            "CORE-TAINT-002",
                            "CRITICAL",
                            "P0",
                            "Stateful preprocessor fitted directly on test data",
                            f"`{t_cls}.{cname}()` is called directly on test-tainted variable(s) "
                            f"{', '.join(arg0_test)}, leaking test distribution parameters.",
                            lineno,
                            {"transformer": t_cls, "method": cname, "test_vars": arg0_test},
                        )
                    elif not arg0_is_train:
                        for tkey in effective_targets:
                            state.pre_split_vars[tkey] = (t_cls, lineno)
                        if cname == "fit" and recv_name and not is_pipe_obj:
                            state.fitted_pre_split_objs[recv_name] = (t_cls, ",".join(sorted(arg0_names)), lineno)
                    elif arg0_is_train:
                        if recv_name:
                            state.fitted_pre_split_objs.pop(recv_name, None)
                        if cname in ("fit_transform", "fit_resample", "fit_sample") and not (arg0_names & state.cv_fold_idx_vars):
                            for tkey in effective_targets:
                                state.train_fitted_vars[tkey] = (t_cls, lineno)
                elif cname == "transform" and recv_name in state.fitted_pre_split_objs:
                    f_cls, f_arg, f_line = state.fitted_pre_split_objs[recv_name]
                    if arg0_is_train or arg0_test:
                        self._emit(
                            "CORE-TAINT-001",
                            "CRITICAL",
                            "P0",
                            "Pre-split preprocessor fit on full dataset before train/test split",
                            f"`{f_cls}.fit({f_arg})` at {self.doc.format_location(f_line)} was fitted on full data "
                            f"before splitting and applied via `.transform()` at {self.doc.format_location(lineno)}.",
                            lineno,
                            {"transformer": f_cls, "fit_line": f_line, "fit_arg": f_arg},
                        )
                    else:
                        for tkey in effective_targets:
                            state.pre_split_vars[tkey] = (f_cls, f_line)

        apply_column_and_concat_assignment_rules(
            self, raw_targets, assign_target_keys, effective_targets, assign_value, lineno, state, is_actual_split_rhs
        )

        if not is_actual_split_rhs and effective_targets and state.pre_split_vars:
            rhs_has_real_train = any(k in state.train_tainted for k in rhs_all_refs)
            if not rhs_has_real_train:
                pre_hits = [k for k in sorted(rhs_all_refs) if k in state.pre_split_vars]
                if pre_hits:
                    src_k = pre_hits[0]
                    is_ds_wrap = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in self.splitting_classes
                    for tkey in effective_targets:
                        if (
                            tkey not in state.pre_split_vars
                            and (is_ds_wrap or not _TRAIN_VAR_RE.search(tkey))
                            and not _TEST_VAR_RE.search(tkey)
                        ):
                            state.pre_split_vars[tkey] = state.pre_split_vars[src_k]
                            if src_k in state.pre_split_meta:
                                state.pre_split_meta[tkey] = state.pre_split_meta[src_k]

        if isinstance(assign_value, ast.Subscript) and isinstance(assign_value.value, ast.Name):
            base_name = assign_value.value.id
            if base_name in state.permuted_vars:
                for tname in assign_targets:
                    state.permuted_subsets[tname] = (base_name, lineno)

        eval_split_info = _eval_split_in_assign_rhs(assign_value)
        if eval_split_info is not None:
            sp_kind, sp_fn = eval_split_info
            if sp_kind == "test":
                for tkey in assign_target_keys:
                    if not _TRAIN_VAR_RE.search(tkey):
                        state.test_tainted[tkey] = f"eval_split_test:{sp_fn}@line{lineno}"
                        state.val_tainted.discard(tkey)
                        state.train_tainted.discard(tkey)
                        state.best_flag_test_tainted.pop(tkey, None)
            elif sp_kind == "val":
                for tkey in assign_target_keys:
                    state.val_tainted.add(tkey)
                    state.test_tainted.pop(tkey, None)
                    state.train_tainted.discard(tkey)
                    state.best_flag_test_tainted.pop(tkey, None)
            elif sp_kind == "train":
                for tkey in assign_target_keys:
                    state.train_tainted.add(tkey)
                    state.test_tainted.pop(tkey, None)
                    state.val_tainted.discard(tkey)
                    state.best_flag_test_tainted.pop(tkey, None)

        is_best_flag_assigned = False
        if eval_split_info is None:
            cmp_test_hits = self._extract_test_tainted_comparison(assign_value, state)
            flag_refs = (
                _collect_non_negated_flag_refs(assign_value, set(state.best_flag_test_tainted))
                if not self._expr_has_val(assign_value, state)
                else []
            )
            if cmp_test_hits:
                for tkey in assign_target_keys:
                    state.best_flag_test_tainted[tkey] = (cmp_test_hits, lineno)
                is_best_flag_assigned = True
            elif flag_refs:
                src_vars = sorted({v for f in flag_refs for v in state.best_flag_test_tainted[f][0]})
                for tkey in assign_target_keys:
                    state.best_flag_test_tainted[tkey] = (src_vars, lineno)
                is_best_flag_assigned = True
            elif state.enclosing_test_cmp_vars and _is_constant_true(assign_value):
                for tkey in assign_target_keys:
                    state.best_flag_test_tainted[tkey] = (list(state.enclosing_test_cmp_vars), lineno)
                is_best_flag_assigned = True
            else:
                for tkey in assign_target_keys:
                    state.best_flag_test_tainted.pop(tkey, None)

        if eval_split_info is None and not is_best_flag_assigned:
            rhs_test_hits = self._expr_is_test_tainted(assign_value, state)
            rhs_names = _collect_names_and_self_attrs(assign_value)
            rhs_uses_train = any(n in state.train_tainted or _TRAIN_VAR_RE.search(n) for n in rhs_names)
            rhs_uses_val = self._expr_has_val(assign_value, state)
            is_split_call = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _SPLIT_FUNCS
            if rhs_test_hits and not is_split_call and not rhs_uses_train and not rhs_uses_val:
                is_multi_unpack = len(assign_target_keys) >= 2
                for tkey in assign_target_keys:
                    if _TRAIN_VAR_RE.search(tkey):
                        continue
                    if is_multi_unpack and (_VAL_VAR_RE.search(tkey) or _VAL_ALIAS_TARGET_RE.match(tkey)):
                        state.val_tainted.add(tkey)
                        state.test_tainted.pop(tkey, None)
                        continue
                    if not _TRAIN_VAR_RE.search(tkey):
                        state.test_tainted[tkey] = f"derived_from:{rhs_test_hits[0]}"
                        state.val_tainted.discard(tkey)
            elif rhs_uses_val and not rhs_test_hits:
                for tkey in assign_target_keys:
                    if _TEST_VAR_RE.search(tkey):
                        continue
                    state.test_tainted.pop(tkey, None)
                    state.val_tainted.add(tkey)
            elif rhs_uses_train and not rhs_test_hits:
                for tkey in assign_target_keys:
                    state.test_tainted.pop(tkey, None)
                    state.train_tainted.add(tkey)

    def _inspect_direct_calls(self, stmt: ast.stmt, lineno: int, state: _TaintState) -> None:
        for call in _direct_calls_in_stmt(stmt):
            cname = _get_call_name(call)
            cline = getattr(call, "lineno", lineno)

            if cname == "shuffle" and call.args and isinstance(call.args[0], ast.Name):
                state.permuted_vars[call.args[0].id] = cline

            if cname in ("append", "extend") and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                arg_refs = set()
                for a in call.args:
                    arg_refs |= _collect_names_and_self_attrs(a)
                pre_in_arg = [k for k in sorted(arg_refs) if k in state.pre_split_vars]
                if pre_in_arg:
                    state.pre_split_vars[call.func.value.id] = state.pre_split_vars[pre_in_arg[0]]

            if cname == "fillna" and any(kw.arg == "inplace" and _is_constant_true(kw.value) for kw in call.keywords):
                if isinstance(call.func, ast.Attribute):
                    inplace_tgts = _extract_assign_target_keys([call.func.value]) or _extract_container_target_keys([call.func.value])
                    red_in = _expr_reduction_sources(call)
                    stat_in = [n for n in _collect_names(call) if n in state.reduction_stats]
                    if inplace_tgts and (red_in is not None or stat_in):
                        for tkey in inplace_tgts:
                            if tkey in state.combined_train_test_vars:
                                state.contaminated_combined_vars[tkey] = ("DataFrame.fillna(inplace_combined_stat)", cline)
                            elif tkey not in state.train_tainted and tkey not in state.test_tainted:
                                state.pre_split_vars[tkey] = ("DataFrame.fillna(inplace_stat)", cline)

            if cname in ("fit", "fit_transform", "fit_resample", "fit_sample") and not _is_inside_pipeline(self.parent_map, call):
                t_cls = self._resolve_preprocessor(call, state)
                recv_name = ""
                if isinstance(call.func, ast.Attribute):
                    if isinstance(call.func.value, ast.Name):
                        recv_name = call.func.value.id
                    else:
                        recv_name = _get_self_attr_key(call.func.value)
                if t_cls and call.args:
                    arg0 = call.args[0]
                    arg0_names = _collect_names(arg0)
                    arg0_test = self._expr_is_test_tainted(arg0, state)
                    arg0_is_train = any(
                        n in state.train_tainted or _TRAIN_VAR_RE.search(n) for n in arg0_names
                    )
                    if arg0_test and not arg0_is_train:
                        self._emit(
                            "CORE-TAINT-002",
                            "CRITICAL",
                            "P0",
                            "Stateful preprocessor fitted directly on test data",
                            f"`{t_cls}.{cname}()` is called directly on test-tainted variable(s) "
                            f"{', '.join(arg0_test)}, leaking test distribution parameters.",
                            cline,
                            {"transformer": t_cls, "method": cname, "test_vars": arg0_test},
                        )
                    elif cname == "fit" and not arg0_is_train and not state.in_loop and recv_name:
                        state.fitted_pre_split_objs[recv_name] = (t_cls, ",".join(sorted(arg0_names)), cline)
                    elif cname == "fit" and arg0_is_train and recv_name:
                        state.fitted_pre_split_objs.pop(recv_name, None)

            if cname == "delete" and len(call.args) >= 2:
                full_fn = _get_full_attr_name(call.func).lower()
                if full_fn.endswith("delete") and ("np." in full_fn or "numpy." in full_fn or full_fn == "delete"):
                    arr_arg, obj_arg = call.args[0], call.args[1]
                    if not _is_positional_index_expr(obj_arg):
                        arr_name = arr_arg.id if isinstance(arr_arg, ast.Name) else ""
                        is_arr_perm = arr_name in state.permuted_vars
                        obj_bug = False
                        obj_desc = ""
                        if is_arr_perm:
                            if isinstance(obj_arg, ast.Name) and obj_arg.id in state.permuted_subsets:
                                obj_bug = True
                                obj_desc = obj_arg.id
                            elif (
                                isinstance(obj_arg, ast.Subscript)
                                and isinstance(obj_arg.value, ast.Name)
                                and obj_arg.value.id == arr_name
                            ):
                                obj_bug = True
                                obj_desc = ast.unparse(obj_arg) if hasattr(ast, "unparse") else f"{arr_name}[...]"
                            elif isinstance(obj_arg, ast.Name) and _PERMUTED_IDX_VAR_RE.search(obj_arg.id):
                                obj_bug = True
                                obj_desc = obj_arg.id
                        if obj_bug:
                            self._emit(
                                "CORE-TAINT-004",
                                "CRITICAL",
                                "P0",
                                "Positional np.delete() on permuted split indices causes train/test overlap",
                                f"`np.delete({arr_name}, {obj_desc})` deletes elements by POSITION rather than "
                                f"by VALUE from shuffled index array `{arr_name}` (created at "
                                f"{self.doc.format_location(state.permuted_vars[arr_name])}), leaving most test indices inside "
                                "the training split! Use `np.setdiff1d()` or slice positional deletion instead.",
                                cline,
                                {
                                    "permuted_array": arr_name,
                                    "permuted_line": state.permuted_vars[arr_name],
                                    "deleted_arg": obj_desc,
                                },
                            )

            if cname in ("cross_val_score", "cross_validate", "cross_val_predict") and len(call.args) >= 2:
                cv_data_test = self._expr_is_test_tainted(call.args[1], state)
                if cv_data_test:
                    self._emit(
                        "CORE-TAINT-002",
                        "HIGH",
                        "P1",
                        "Cross-validation fitted directly on held-out test split",
                        f"`{cname}()` at {self.doc.format_location(cline)} fits cross-validation folds directly "
                        f"on test-tainted data {', '.join(cv_data_test)}.",
                        cline,
                        {"func": cname, "test_vars": cv_data_test},
                    )

            is_actual_split = _is_actual_split_call(call, self.splitter_vars)
            is_helper_split = False
            if not is_actual_split:
                if isinstance(call.func, ast.Name) and cname in self.splitting_funcs:
                    is_actual_split = True
                    is_helper_split = True
                elif (
                    isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in state.custom_class_objs
                ):
                    c_cls = state.custom_class_objs[call.func.value.id]
                    if (c_cls, cname) in self.splitting_methods:
                        is_actual_split = True
                        is_helper_split = True
                elif self.symbol_table is not None:
                    fsum_sp = self.symbol_table.lookup_summary(self.doc.path, call)
                    if fsum_sp is not None and fsum_sp.returns_split_tuple:
                        is_actual_split = True
            if is_actual_split:
                if state.split_seen_line is None:
                    state.split_seen_line = cline
                used_keys: set[str] = set()
                for a in call.args:
                    used_keys |= _collect_names_and_self_attrs(a)
                for kw in call.keywords:
                    used_keys |= _collect_names_and_self_attrs(kw.value)
                if is_helper_split and isinstance(call.func, ast.Attribute):
                    used_keys |= _collect_names_and_self_attrs(call.func.value)
                if cname == "train_test_split":
                    for a in call.args:
                        if isinstance(a, ast.Name):
                            state.split_source_vars.add(a.id)
                leaked = [(v, state.pre_split_vars[v]) for v in sorted(used_keys) if v in state.pre_split_vars]
                if not leaked and (cname in ("train_test_split", "random_split") or is_helper_split):
                    leaked = [(v, state.train_fitted_vars[v]) for v in sorted(used_keys) if v in state.train_fitted_vars]
                if leaked:
                    vname, (tname, tline) = leaked[0]
                    ev: dict[str, Any] = {
                        "transformer": tname,
                        "variable": vname,
                        "transform_line": tline,
                        "split_func": cname,
                        "split_line": cline,
                    }
                    if vname in state.pre_split_meta:
                        ev.update(state.pre_split_meta[vname])
                    self._emit(
                        "CORE-TAINT-001",
                        "CRITICAL",
                        "P0",
                        "Pre-split preprocessing/resampling leakage before split boundary",
                        f"`{tname}` was fitted/applied to `{vname}` at {self.doc.format_location(tline)} "
                        f"BEFORE `{cname}()` at {self.doc.format_location(cline)}, leaking held-out statistics into training.",
                        cline,
                        ev,
                    )

            for kw in call.keywords:
                if kw.arg in (
                    "eval_set",
                    "validation_data",
                    "valid_sets",
                    "eval_data",
                    "val_dataloaders",
                    "val_loader",
                    "valid_loader",
                    "eval_dataset",
                ):
                    if kw.arg in ("eval_dataset", "eval_data") and cname.lower() in _POST_TRAIN_EVAL_FUNCS:
                        continue
                    test_hits = self._expr_is_test_tainted(kw.value, state)
                    if test_hits:
                        self._emit(
                            "CORE-TAINT-003",
                            "CRITICAL",
                            "P0",
                            "Test set passed into early stopping / validation monitoring",
                            f"Keyword `{kw.arg}` in `{cname}()` receives test-tainted variable(s) "
                            f"{', '.join(test_hits)}, causing test-set model selection leakage.",
                            cline,
                            {"func": cname, "keyword": kw.arg, "test_vars": test_hits},
                        )

            if cname == "fit" and isinstance(call.func, ast.Attribute) and call.args:
                arg0_fit = call.args[0]
                fit_names = _collect_names_and_self_attrs(arg0_fit)
                comb_fit = [n for n in sorted(fit_names) if n in state.contaminated_combined_vars]
                if comb_fit and not self._resolve_preprocessor(call, state):
                    c_var = comb_fit[0]
                    c_reason, c_line = state.contaminated_combined_vars[c_var]
                    self._emit(
                        "CORE-TAINT-001",
                        "HIGH",
                        "P1",
                        "Model trained on slice of jointly preprocessed train+test concatenation",
                        f"`{c_reason}` at {self.doc.format_location(c_line)} computed statistics across concatenated "
                        f"train+test data before slicing `{c_var}` for `.fit()` at {self.doc.format_location(cline)}.",
                        cline,
                        {"transformer": c_reason, "variable": c_var, "transform_line": c_line},
                    )
                if state.in_loop and isinstance(arg0_fit, ast.Subscript) and isinstance(arg0_fit.value, ast.Name):
                    base_mat = arg0_fit.value.id
                    if base_mat in state.train_fitted_vars and (_collect_names(arg0_fit.slice) & state.cv_fold_idx_vars):
                        tf_cls, tf_line = state.train_fitted_vars[base_mat]
                        self._emit(
                            "CORE-TAINT-001",
                            "HIGH",
                            "P1",
                            "Preprocessor fitted on full training matrix before inner CV fold split",
                            f"`{tf_cls}` was fitted on `{base_mat}` at {self.doc.format_location(tf_line)} "
                            f"before inner cross-validation fold indexing at {self.doc.format_location(cline)}.",
                            cline,
                            {"transformer": tf_cls, "variable": base_mat, "transform_line": tf_line},
                        )

            if cname == "fit" and isinstance(call.func, ast.Attribute):
                recv_raw = _get_full_attr_name(call.func.value)
                recv = recv_raw.lower()
                if recv_raw in state.search_cv_objs or any(k in recv for k in ("grid", "random", "search", "tuner", "bayes", "optuna")):
                    if call.args and isinstance(call.args[0], ast.Name) and call.args[0].id in state.split_source_vars:
                        sp_parent = call.args[0].id
                        self._emit(
                            "CORE-TAINT-001",
                            "HIGH",
                            "P1",
                            "Hyperparameter search fitted on unsplit full dataset alongside train/test split",
                            f"`{recv_raw}.fit({sp_parent})` at {self.doc.format_location(cline)} tunes hyperparameters "
                            f"on full dataset `{sp_parent}` alongside a train/test split.",
                            cline,
                            {"receiver": recv_raw, "variable": sp_parent},
                        )
                    test_hits = []
                    for a in call.args:
                        test_hits.extend(self._expr_is_test_tainted(a, state))
                    test_hits = sorted(set(test_hits))
                    if test_hits:
                        self._emit(
                            "CORE-TAINT-003",
                            "CRITICAL",
                            "P0",
                            "Hyperparameter search fitted directly on test data",
                            f"`{recv}.fit()` receives test-tainted variable(s) {', '.join(test_hits)}.",
                            cline,
                            {"receiver": recv, "test_vars": test_hits},
                        )

            if "early_stop" in cname.lower() or (
                isinstance(call.func, ast.Name) and "early_stop" in call.func.id.lower()
            ):
                es_test_hits: list[str] = []
                for a in call.args:
                    es_test_hits.extend(self._expr_is_test_tainted(a, state))
                for kw in call.keywords:
                    es_test_hits.extend(self._expr_is_test_tainted(kw.value, state))
                es_test_hits = sorted(set(es_test_hits))
                if es_test_hits:
                    self._emit(
                        "CORE-TAINT-003",
                        "CRITICAL",
                        "P0",
                        "Test metric drives early stopping routine",
                        f"`{cname}()` receives test-tainted variable(s) {', '.join(es_test_hits)}.",
                        cline,
                        {"func": cname, "test_vars": es_test_hits},
                    )

            if _is_checkpoint_sink_call(call):
                sink_flag_hits: list[str] = []
                sink_test_sources: list[str] = []
                flag_key_set = set(state.best_flag_test_tainted)
                for kw in call.keywords:
                    if self._expr_has_val(kw.value, state):
                        continue
                    frefs = _collect_non_negated_flag_refs(kw.value, flag_key_set)
                    if frefs:
                        sink_flag_hits.extend(frefs)
                        for f in frefs:
                            sink_test_sources.extend(state.best_flag_test_tainted[f][0])
                    elif (kw.arg or "").lower() in _BEST_FLAG_KW_NAMES:
                        inline_cmp = self._extract_test_tainted_comparison(kw.value, state)
                        if inline_cmp:
                            sink_flag_hits.append(kw.arg or "is_best")
                            sink_test_sources.extend(inline_cmp)
                for arg in call.args:
                    if self._expr_has_val(arg, state):
                        continue
                    frefs = _collect_non_negated_flag_refs(arg, flag_key_set)
                    if frefs:
                        sink_flag_hits.extend(frefs)
                        for f in frefs:
                            sink_test_sources.extend(state.best_flag_test_tainted[f][0])
                    else:
                        inline_cmp = self._extract_test_tainted_comparison(arg, state)
                        if inline_cmp:
                            sink_test_sources.extend(inline_cmp)
                sink_flag_hits = sorted(set(sink_flag_hits))
                sink_test_sources = sorted(set(sink_test_sources))
                if sink_test_sources:
                    self._emit(
                        "CORE-TAINT-003",
                        "CRITICAL",
                        "P0",
                        "Test-set metric gates model checkpointing / best-model selection",
                        f"Checkpoint sink `{cname}()` at {self.doc.format_location(cline)} receives test-derived "
                        f"best-selection flag(s) {', '.join(sink_flag_hits or sink_test_sources)} "
                        f"(from {', '.join(sink_test_sources)}), causing test-set model selection leakage.",
                        cline,
                        {
                            "func": cname,
                            "flag_vars": sink_flag_hits,
                            "test_vars": sink_test_sources,
                            "pattern": "test_tainted_best_flag_checkpoint",
                        },
                    )

    def _handle_compound_stmt(self, stmt: ast.stmt, lineno: int, state: _TaintState) -> None:
        if isinstance(stmt, (ast.For, ast.While)):
            if isinstance(stmt, ast.For):
                _check_fixed_seed_loop(stmt, self._emit, self.doc)
                iter_test_hits = self._expr_is_test_tainted(stmt.iter, state)
                iter_names = _collect_names_and_self_attrs(stmt.iter)
                for_targets = _extract_assign_targets([stmt.target])
                if (
                    isinstance(stmt.target, (ast.Tuple, ast.List))
                    and len(for_targets) in (2, 3)
                    and (
                        bool(iter_names & self.splitter_vars)
                        or (isinstance(stmt.iter, ast.Call) and _is_actual_split_call(stmt.iter, self.splitter_vars))
                        or (isinstance(stmt.iter, ast.Call) and _get_call_name(stmt.iter) in _SPLIT_FUNCS)
                    )
                ):
                    state.cv_fold_idx_vars.update(for_targets)
                if iter_test_hits:
                    for tname in for_targets:
                        state.test_tainted[tname] = f"iter_of:{iter_test_hits[0]}"
                        state.val_tainted.discard(tname)
                elif self._expr_has_val(stmt.iter, state):
                    for tname in for_targets:
                        state.val_tainted.add(tname)
                        state.test_tainted.pop(tname, None)
                elif any(n in state.train_tainted or _TRAIN_VAR_RE.search(n) for n in iter_names):
                    for tname in for_targets:
                        state.train_tainted.add(tname)
                        state.test_tainted.pop(tname, None)

            state.split_seen_line = self._analyze_block(
                stmt.body,
                state.share_for_child_block(in_loop=True, loop_depth=state.loop_depth + 1),
            )
        elif isinstance(stmt, ast.If):
            cond_has_val = self._expr_has_val(stmt.test, state)
            cond_cmp_test_hits = self._extract_test_tainted_comparison(stmt.test, state)

            if state.in_loop and (not cond_has_val or bool(cond_cmp_test_hits)):
                is_nullness_check = (
                    isinstance(stmt.test, ast.Compare)
                    and all(isinstance(op, (ast.Is, ast.IsNot)) for op in stmt.test.ops)
                )
                cond_test_hits = (
                    []
                    if is_nullness_check
                    else (
                        cond_cmp_test_hits
                        if cond_has_val
                        else (cond_cmp_test_hits or self._expr_is_test_tainted(stmt.test, state))
                    )
                )
                if cond_test_hits:
                    cond_names = _collect_names(stmt.test)
                    cond_names_and_attrs = _collect_names_and_attrs(stmt.test)
                    body_mod = ast.Module(body=stmt.body, type_ignores=[])
                    body_names = _collect_names_and_attrs(body_mod)
                    cond_has_best = any(_BEST_VAR_RE.search(n) for n in cond_names_and_attrs)
                    cond_has_order = bool(cond_cmp_test_hits)
                    body_has_real_ckpt = any(
                        n in _SAVE_FUNCS
                        or n in ("break", "early_stop", "patience", "best_model", "best_weights", "best_state")
                        for n in body_names
                    )
                    body_saves = body_has_real_ckpt or any(_BEST_VAR_RE.search(n) for n in body_names)
                    file_has_training_ops = bool(
                        re.search(
                            r"\b(?:backward|optimizer|torch\.save|save_checkpoint|\.fit\s*\(|state_dict|early_stop)\b",
                            self.doc.source,
                        )
                    )
                    if cond_has_order and (
                        body_has_real_ckpt
                        or (body_saves and file_has_training_ops)
                        or (cond_has_best and file_has_training_ops)
                    ):
                        self._emit(
                            "CORE-TAINT-003",
                            "CRITICAL",
                            "P0",
                            "Test-set metric gates model checkpointing / best-model selection",
                            f"Conditional at {self.doc.format_location(lineno)} compares test-tainted metric(s) "
                            f"{', '.join(cond_test_hits)} to gate model saving or best-checkpoint tracking.",
                            lineno,
                            {"test_vars": cond_test_hits, "condition_vars": sorted(cond_names)},
                        )

            if not cond_has_val and state.best_flag_test_tainted:
                cond_flag_hits = _collect_non_negated_flag_refs(stmt.test, set(state.best_flag_test_tainted))
                if cond_flag_hits:
                    has_sink, has_sink_passing_flag = _block_checkpoint_sink_status(
                        stmt.body, set(cond_flag_hits)
                    )
                    if has_sink and not has_sink_passing_flag:
                        src_vars = sorted({v for f in cond_flag_hits for v in state.best_flag_test_tainted[f][0]})
                        self._emit(
                            "CORE-TAINT-003",
                            "CRITICAL",
                            "P0",
                            "Test-set metric gates model checkpointing / best-model selection",
                            f"Conditional at {self.doc.format_location(lineno)} uses test-derived best flag(s) "
                            f"{', '.join(cond_flag_hits)} (from {', '.join(src_vars)}) to gate model checkpointing.",
                            lineno,
                            {
                                "flag_vars": cond_flag_hits,
                                "test_vars": src_vars,
                                "pattern": "test_tainted_best_flag_branch",
                            },
                        )

            child_enclosing_cmp = (
                tuple(cond_cmp_test_hits) if cond_cmp_test_hits else state.enclosing_test_cmp_vars
            )
            if stmt.orelse:
                orig_pre = dict(state.pre_split_vars)
                orig_meta = dict(state.pre_split_meta)
                body_flags = dict(state.best_flag_test_tainted)
                else_flags = dict(state.best_flag_test_tainted)
                state.split_seen_line = self._analyze_block(
                    stmt.body,
                    state.share_for_child_block(
                        best_flag_test_tainted=body_flags,
                        enclosing_test_cmp_vars=child_enclosing_cmp,
                    ),
                )
                body_pre = dict(state.pre_split_vars)
                body_meta = dict(state.pre_split_meta)
                state.pre_split_vars.clear()
                state.pre_split_vars.update(orig_pre)
                state.pre_split_meta.clear()
                state.pre_split_meta.update(orig_meta)
                state.split_seen_line = self._analyze_block(
                    stmt.orelse,
                    state.share_for_child_block(best_flag_test_tainted=else_flags),
                )
                state.pre_split_vars.update(body_pre)
                state.pre_split_meta.update(body_meta)
                joined_flags: dict[str, tuple[list[str], int]] = {}
                for fk in set(body_flags) | set(else_flags):
                    if fk in body_flags and fk in else_flags:
                        merged_vars = sorted(set(body_flags[fk][0]) | set(else_flags[fk][0]))
                        joined_flags[fk] = (merged_vars, body_flags[fk][1])
                    elif fk in body_flags:
                        joined_flags[fk] = body_flags[fk]
                    else:
                        joined_flags[fk] = else_flags[fk]
                state.best_flag_test_tainted.clear()
                state.best_flag_test_tainted.update(joined_flags)
            else:
                state.split_seen_line = self._analyze_block(
                    stmt.body,
                    state.share_for_child_block(enclosing_test_cmp_vars=child_enclosing_cmp),
                )
        elif isinstance(stmt, ast.With):
            state.split_seen_line = self._analyze_block(
                stmt.body, state.share_for_child_block()
            )
        elif isinstance(stmt, ast.Try):
            state.split_seen_line = self._analyze_block(
                stmt.body, state.share_for_child_block()
            )
            for h in stmt.handlers:
                state.split_seen_line = self._analyze_block(
                    h.body, state.share_for_child_block()
                )
            state.split_seen_line = self._analyze_block(
                stmt.finalbody, state.share_for_child_block()
            )

    def _analyze_block(self, stmts: list[ast.stmt], state: _TaintState) -> int | None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test) or self._is_disabled_guard_expr(
                    stmt.test, state.enclosing_func_name
                ):
                    state.split_seen_line = self._analyze_block(
                        stmt.orelse,
                        state.share_for_child_block(enclosing_func_name=state.enclosing_func_name),
                    )
                    continue
                if _is_constant_true(stmt.test):
                    state.split_seen_line = self._analyze_block(
                        stmt.body,
                        state.share_for_child_block(enclosing_func_name=state.enclosing_func_name),
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._handle_function_def(stmt, state)
                continue

            if isinstance(stmt, ast.ClassDef):
                self._analyze_block(stmt.body, state.clone_for_nested_def())
                continue

            lineno = getattr(stmt, "lineno", 1)
            self._handle_assignment(stmt, lineno, state)
            self._inspect_direct_calls(stmt, lineno, state)
            self._handle_compound_stmt(stmt, lineno, state)

            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break

        return state.split_seen_line


def scan_python_taint(
    doc: CodeDocument,
    symbol_table: Any | None = None,
) -> tuple[list[Alert], TaintAnalysisFacts]:
    """Run real Python AST & inter-procedural dataflow/taint analysis on a CodeDocument."""
    if doc.language != "python":
        return [], TaintAnalysisFacts()

    tree = doc.parsed_ast()
    if tree is None:
        return [], TaintAnalysisFacts()

    scanner = _TaintScanner(doc, tree, doc.parent_map(), symbol_table=symbol_table)
    scanner._analyze_block(tree.body, _TaintState())
    return scanner.alerts, scanner.facts
